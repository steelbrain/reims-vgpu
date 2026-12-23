//! The stage-3 Metal-call decoder: it reads the guest bundle's serialised Metal
//! calls off a command queue's ring and drives the library's `Platform`
//! (docs/graphics-kext/design.md, "Stage 3 wire protocol"). It is generic over
//! the platform: the Vulkan platform in the library, the testkit's fake one in tests.
//!
//! The decoder keeps an `obj_id` → handle table: a create ([`GpuDevice`] and the
//! resource creators) inserts the new handle, a destroy drops it (handles are
//! refcounted, so the drop releases the object). Everything the decoder drives is
//! the library's `Platform` directly, with no resource manager between them: the
//! handle table is the whole of an object's host lifetime.
//!
//! What this covers:
//! - the descriptor-free **state objects** (events, fences, shared events,
//!   command queues) and the descriptor creates (samplers, depth/stencil,
//!   libraries) and **memory resources** (buffers, heaps, textures), each on the
//!   `decode` message dispatch;
//! - the **command buffer** op stream ([`cmdbuf`]): a
//!   [`RGFX_CMD_COMMAND_BUFFER`] opens a `Platform` command buffer on its queue,
//!   walks the encoder ops (the render group in [`render`], the compute and blit
//!   groups stubbed in [`compute`] and [`blit`]), commits, and registers the
//!   completion path;
//! - the **object-resolution API** (the `require_*`/`get_*` methods below) the
//!   encoder-op decoders call to turn a wire `obj_id` into a host handle.
//!
//! The decoder runs under a live raise handler: a platform raise propagates out
//! of [`GraphicsDecoder::decode`] for the caller to catch. An op-stream
//! reference the host cannot honour faults the exec the same way
//! ([`bad_reference`], [`op_fault`]), but for one of an object whose posted
//! create the host refused, whose uses are dropped and whose command buffers go
//! on ([`refused`]).
//!
//! [`super::GraphicsControl`] drives it from the device's threads: ring 0's messages on their
//! context's lane (the presents on the presents' lane, a block's pages and downloads on the
//! block's), each
//! queue's command buffers on the queue's service thread (or a doorbell's),
//! and the compiles' ends on the compile pool. Each message is carried out through a
//! [`GraphicsDecoder`] of its own, a handle on the state the decoder keeps for every context
//! ([`Shared`]) with the message's sender and the sinks its records go to; no lock is held across a
//! message by any of them, so one context's command buffer never holds up another's, nor ring 0.
//! The object-resolution API below ([`GraphicsDecoder::require_buffer`] and the rest) is the whole
//! contract the encoder-op decoders call; some of its resolvers are for ops the first op slice
//! does not emit yet, and so are not reached, but they are kept whole (project rule "Unread is not
//! dead").
//!
//! **The locks** (each held only for what it guards, never across a command buffer's walk, a
//! platform call that waits, a wait of another kind, or a post, but where said):
//! - `GraphicsControl`'s reset gate, outside every lock here: held shared by each message carried
//!   out off ring 0's threads, from before its staleness check to its end, and alone by the
//!   device's reset ([`GraphicsDecoder::reset`]), which so finds no message in flight (ring 0's
//!   own have returned by then: the device tells the host of a reset once its lanes' have).
//! - `contexts`: which contexts have state ([`tables::Context`]), to find, make or drop one.
//! - each context's table ([`tables`]): read at a message's first naming of an object, and
//!   written to take or close a view and at each make and removal. A message sees the table as of
//!   its view ([`tables::View`]).
//! - each context's drain: a command buffer joins it as it is begun. A destroy of an object at
//!   the platform's own address takes it alone, holding no other, to read its holds ([`unkept`]).
//! - `surfaces`: the IOSurfaces' names (the textures over each one's plane 0, and their copies'
//!   writers), which presents read.
//! - `libraries`: the library chunks, makes and cache, on ring 0 and the compile pool. Held across
//!   a library's store in its context's table, so a destroy never comes between.
//! - `id_chunks`: the texture resource ids' chunks, on ring 0.
//! - `surface_views`, then `surface_caches` ([`surface_cache::Caches`]), the blocks' views of
//!   their surfaces' pages and their device caches. A command buffer that uses a cache holds the
//!   caches' lock for its end's signal, never across its walk or its commit, and counts among the
//!   caches' users until its commit returns; a download with nothing to copy is answered under
//!   it. A view's mapping and import are made with
//!   neither held ([`surface_pages::SurfaceViews::surface_pages`]).
//! - `unsettled` ([`worker::Unsettled`]), the blocks whose `SURFACE_PAGES` the surface
//!   worker has yet to carry out, or whose view, made after its answer, the views worker has yet
//!   to make, taken alone; a message that names one waits for it holding no
//!   lock here, nor the reset gate alone (the worker takes the gate shared, recursively).
//! - the commit order ([`sequencer`]), and the contexts closed ([`ClosedContexts`]).
//! - `surface_order` ([`surface_order::SurfaceOrder`]), the queues' surface timelines: a leaf,
//!   taken under no other lock (but `surface_caches`, by a release's answer, below) and holding
//!   none, by a command buffer that holds `SURFACE_ORDER` (or is waited for) while its waits and
//!   its signal are encoded, and at a queue's make and end.
//! - `completed_ahead` ([`surface_order::CompletedAhead`]), the decodes completed ahead of their
//!   ends, by block: a leaf, taken alone where a decode's command buffer enters it and leaves it,
//!   and by a command buffer that uses a block, before its waits are encoded, where it holds any.
//! - each queue's completion turns ([`completions::Completions`]): a leaf, never held across a
//!   post.
//!
//! Where two are held at once, they are taken in this order: the Shared pool's ([`PoolLedger`],
//! held while a heap over a block of it is made and stored, and while a `POOL_GIVE` asks whether
//! an object lies in the block), `libraries`, `contexts`, a context's table, then the compiles'
//! pending set (`super::compile`, asked under the table's lock as a compiled pipeline is stored);
//! and `surface_views` before `surface_caches`. The contexts' Private blocks' ledger
//! ([`PrivateBlocks`]) comes before `contexts`: a `PRIVATE_GIVE` holds it while it asks whether an
//! object lies in the block, and a make that looks up the block its pin lies in takes it alone
//! (`GraphicsDecoder::pin_block`).
//!
//! A release's answer reads what was in flight ([`InFlightRead`]) on the thread that gives it,
//! where a drain's last hold goes: no lock here is held there, but `surface_caches`' where a
//! `BLOCK_RELEASE`'s write-back that copies nothing ends under it holding the drain last. The
//! read takes `contexts`, each context's drain under it in turn (as a drain's begin and a command
//! buffer's take of its drain do), and `closing` under it (as a close does), lets go of them, then
//! takes `surface_order` alone. So `surface_caches` comes before `contexts` there, and nothing
//! that holds `contexts`, a drain's lock or `closing` takes `surface_caches`, `surface_order` or
//! the trail's; and a drain's answers never run under those three, as a drain is handed back for
//! the caller to drop with no lock held ([`GraphicsDecoder::drain_context`]).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use crate::pool::{PoolLedger, PrivateBlocks};
use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::wire::{
    RGFX_CMD_BUFFER_AT_OFFSET, RGFX_CMD_BUFFER_CREATE, RGFX_CMD_BUFFER_DID_MODIFY_RANGE,
    RGFX_CMD_BUFFER_ESCAPED, RGFX_CMD_BUFFER_MANAGED_AT_OFFSET, RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
    RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, RGFX_CMD_COMMAND_BUFFER,
    RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_DEPTH_STENCIL_CREATE, RGFX_CMD_EVENT_CREATE,
    RGFX_CMD_FENCE_CREATE, RGFX_CMD_FUNCTION_TABLE_SET, RGFX_CMD_HEAP_CREATE,
    RGFX_CMD_HEAP_OVER_HOST_MEMORY, RGFX_CMD_HEAP_OVER_PAGES, RGFX_CMD_HEAP_OVER_POOL,
    RGFX_CMD_ICB_CREATE, RGFX_CMD_ICB_SLOTS, RGFX_CMD_ICB_SLOTS_IN_PAGES, RGFX_CMD_ICB_WRITE,
    RGFX_CMD_LIBRARY_CREATE, RGFX_CMD_LIBRARY_FROM_REGION, RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER,
    RGFX_CMD_MANAGED_BUFFER_CREATE, RGFX_CMD_MANAGED_TEXTURE_CREATE,
    RGFX_CMD_MESH_RENDER_PIPELINE_CREATE, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE,
    RGFX_CMD_RENDER_PIPELINE_CREATE, RGFX_CMD_RESOURCE_ID_CHUNK, RGFX_CMD_RESOURCE_ID_SMALL_CHUNK,
    RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_SHARED_EVENT_CREATE, RGFX_CMD_SHARED_EVENT_SET_VALUE,
    RGFX_CMD_SHARED_TEXTURE_CREATE, RGFX_CMD_TEXTURE_CREATE, RGFX_CMD_TEXTURE_DID_MODIFY_DATA,
    RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_CMD_TEXTURE_FROM_IOSURFACE, RGFX_CMD_TEXTURE_REPLACE_REGION,
    RGFX_CMD_TEXTURE_VIEW, RGFX_CMD_VIDEO_SESSION_CREATE, RGFX_COMPUTE_PIPELINE_OPENCL_MODE,
    RGFX_COMPUTE_PIPELINE_SUPPORT_ICB, RGFX_COMPUTE_PIPELINE_TG_MULTIPLE_OF_EXEC_WIDTH,
    RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CONTEXT_OBJ_ID_SHIFT, RGFX_CURSOR_SPAN,
    RGFX_EVT_PIPELINE_REFLECTION, RGFX_EVT_SAMPLER_STATE, RGFX_EVT_SIZE_AND_ALIGN,
    RGFX_LINKED_BINARY_FUNCTIONS, RGFX_LINKED_FUNCTIONS, RGFX_LINKED_GROUP,
    RGFX_LINKED_PRIVATE_FUNCTIONS, RGFX_MESH_PIPELINE_MESH_TG_MULTIPLE_OF_EXEC_WIDTH,
    RGFX_MESH_PIPELINE_OBJECT_TG_MULTIPLE_OF_EXEC_WIDTH, RGFX_PAGE_RUN_ZEROS,
    RGFX_PIPELINE_KIND_COMPUTE, RGFX_PIPELINE_KIND_MESH, RGFX_PIPELINE_KIND_RENDER,
    RGFX_PIPELINE_OK, RGFX_PIPELINE_REFLECT_KEYED, RGFX_PIPELINE_REFLECT_SUPPORT_ICB,
    RGFX_PIPELINE_REFLECT_THREADGROUP_MATCHES_TILE, RGFX_PIPELINE_REFUSED,
    RGFX_PRIVATE_RENDER_DEPTH_STENCIL_WRITE_DISABLED, RGFX_PRIVATE_RENDER_LOGIC_OPERATION,
    RGFX_PRIVATE_RENDER_OPENGL_MODE, RGFX_PRIVATE_RENDER_SAMPLE_COVERAGE_INVERT, RGFX_QUEUE_COUNT,
    RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE, RGFX_RENDER_PIPELINE_ALPHA_TO_ONE,
    RGFX_RENDER_PIPELINE_PRIVATE_STATE, RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED,
    RGFX_RENDER_PIPELINE_SUPPORT_ICB, RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE,
    RGFX_RESOURCE_ID_CHUNK, RGFX_RESOURCE_ID_LIMIT, RGFX_RESOURCE_ID_SMALL_CHUNK,
    RGFX_RESOURCE_ID_SMALL_CHUNKS, RGFX_SAMPLER_CREATE_EXT_OFFSET, RGFX_STATUS_CACHE,
    RGFX_STATUS_INVALID_ARGUMENT, RGFX_STATUS_OK, RGFX_STATUS_REFUSED, RGFX_SURFACE_FACTS_OFFSET,
    RGFX_SURFACE_NO_WRITERS, RGFX_SURFACE_PAGES_ASK_CACHE, RGFX_SURFACE_PAGES_ATTACH,
    RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_COPY_ON_WRITE, RGFX_SURFACE_PAGES_DEFERRED,
    RGFX_SURFACE_PAGES_PRIVATE, RGFX_SURFACE_PAGES_READ_ONLY, RGFX_SURFACE_PAGES_UNCHANGING,
    RGFX_YCBCR_MATRIX_DCI_P3, RGFX_YCBCR_MATRIX_ITU_R_601_4, RGFX_YCBCR_MATRIX_ITU_R_709_2,
    RGFX_YCBCR_MATRIX_ITU_R_2020, RGFX_YCBCR_MATRIX_NONE, RGFX_YCBCR_MATRIX_OTHER,
    RGFX_YCBCR_MATRIX_P3_D65, RGFX_YCBCR_MATRIX_SMPTE_240M_1995, RgfxBufferAtOffset,
    RgfxBufferCreate, RgfxBufferOverHostMemory, RgfxBufferOverPages, RgfxCbComplete,
    RgfxCbScheduled, RgfxCbSubmitted, RgfxColorAttachmentDesc, RgfxComputePipelineCreate,
    RgfxDepthStencilCreate, RgfxEventSignalled, RgfxFunctionConstant, RgfxHeapCreate,
    RgfxHeapOverHostMemory, RgfxHeapOverPages, RgfxHeapTextureSizeAndAlign,
    RgfxLinearTextureFromBuffer, RgfxLinkedFunction, RgfxMeshPipelineReflection,
    RgfxMeshRenderPipelineCreate, RgfxMsgHeader, RgfxObjectCreate, RgfxObjectDestroy, RgfxPageRun,
    RgfxPipelineReflection, RgfxQueueCreate, RgfxQueueCreateFlags, RgfxRenderPipelineCreate,
    RgfxRenderPipelinePrivateState, RgfxResourceIdChunk, RgfxSamplerCreate, RgfxSamplerCreateExt,
    RgfxSamplerState, RgfxSharedEventCreate, RgfxSharedEventSetValue, RgfxSizeAndAlign,
    RgfxStencilDescriptor, RgfxSurfaceFacts, RgfxSurfacePages, RgfxSurfacePagesLayout,
    RgfxSurfaceWriter, RgfxSurfaceWriters, RgfxTextureCreate, RgfxTextureDescriptor,
    RgfxTextureDidModifyData, RgfxTextureFromBuffer, RgfxTextureFromIOSurface, RgfxVertexAttribute,
    RgfxVertexBufferLayout, RgfxVideoSessionCreate,
};
use reims_vgpu_video::core::device_memory::{DeviceMemory, MemoryLife};
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::memory::map::MemoryMap;
use reims_vgpu_vulkan::core::platform::command::{
    CommandBuffer as _, CommandQueue as _, WorkNames,
};
use reims_vgpu_vulkan::core::platform::device::{
    GpuDevice, METAL_MAX_COMMAND_BUFFER_COUNT, NoCopyDeallocator,
};
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent};
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::platform::resource::{
    Buffer, ComputePipeline, ConstantLane, FunctionConstant, Heap, Library, RenderFunction,
    RenderPipeline, SamplerState, Texture as _,
};
use reims_vgpu_vulkan::core::platform::types::MtlSize;
use reims_vgpu_vulkan::core::platform::values::{
    AttributeDesc, BufferDesc, BufferLayoutDesc, ColorAttachmentDesc, DepthStencilDesc,
    DynamicLibrariesDesc, FullComputePipelineDesc, FullMeshRenderPipelineDesc,
    FullRenderPipelineDesc, HeapDesc, LinkedFunctionsDesc, NilCause, OptionSet, PagesAccess,
    PagesInPlace, PagesPlane, PrivateRenderDesc, SamplerDesc, StageInputDesc, StencilDesc,
    SurfaceFacts, SurfaceMatrix, SurfacePlane, TessellationDesc, TextureDesc, VertexDesc,
};
use reims_vgpu_vulkan::core::platform::{Handle, HostRange, Platform};
use reims_vgpu_vulkan::core::raise::{OnFault, Raise, RaiseResult, refusals};
use reims_vgpu_vulkan::core::sync::Mutex;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// Metal's page on Apple silicon, to which a Shared heap's memory is rounded up: the guest's
/// block holds it whole ([`RGFX_CMD_HEAP_OVER_HOST_MEMORY`]).
const HEAP_PAGE: u64 = 0x4000;

/// Where a heap over a block of the Shared pool lies, as its entry's span names it: this plus its
/// offset in the pool ([`RGFX_CMD_HEAP_OVER_POOL`]). Past any offset in the region, so no region
/// block's release finds it, and a `POOL_GIVE` finds it where it asks for the block's span.
pub(crate) const POOL_SPANS: u64 = 1 << 62;

mod argument;
mod blit;
mod census;
#[cfg(test)]
#[cfg(target_os = "macos")]
mod churn;
#[cfg(test)]
mod close_cost;
mod cmdbuf;
mod commit_order;
mod completions;
#[cfg(test)]
mod composite_cost;
mod compute;
mod creator;
#[cfg(test)]
mod dealt_kinds;
mod describe;
#[cfg(test)]
mod dispatch_cost;
#[cfg(test)]
pub(super) mod draw_cost;
mod dynamic_library;
mod early_copy;
mod escape;
mod function_table;
#[cfg(test)]
mod fuzz;
#[cfg(test)]
mod handler_cost;
mod helpers;
mod icb;
mod imports;
mod lane;
mod library;
mod managed;
pub(crate) mod object_blocks;
mod op_body;
mod pipeline_key;
pub(crate) mod prepass;
mod rate_map;
pub(crate) mod record;
pub(crate) mod refused;
mod render;
mod sequencer;
pub(crate) mod shared_textures;
pub(crate) mod shares;
mod split;
mod surface_cache;
mod surface_order;
pub(in crate::graphics) mod surface_pages;
mod surface_shapes;
mod tables;
pub(crate) mod unkept;
mod video;
mod view;
mod views_let_go;
mod waits;
mod work;
pub(crate) mod worker;

pub use video::SurfaceTarget;
pub(crate) use video::rate_past_first_frame;
#[cfg(any(target_os = "linux", windows))]
pub(crate) use video::same_rate_mode;
pub use video::{
    Decoded, GraphicsVideo, GraphicsVideoSession, GuestDecoder, GuestEncoder, GuestOutput,
    GuestSource, Landed, PlanePages, VideoDecode, VideoEncode, VideoPlane,
};

pub(crate) use census::Census;
pub(crate) use cmdbuf::Begun;
pub(crate) use function_table::named_pipeline as function_table_pipeline;
#[cfg(test)]
pub(crate) use lane::{DEFAULT_LANE_MOST, LANE_THREADS};
use lane::{Lane, Turn};
#[cfg(test)]
pub(crate) use library::KEY_BESIDE_MIN as TEST_KEY_BESIDE_MIN;
pub(crate) use library::LibraryKey;
#[cfg(test)]
pub(crate) use library::tests::{metallib as test_metallib, sha as test_sha};
#[cfg(test)]
pub(crate) use library::verified_key as test_key;
#[cfg(test)]
pub(crate) use library::whole_key as test_whole_key;
use library::{Libraries, LibraryRef};
pub(crate) use library::{LibraryJob, LibraryStart, MadeLibrary, complete, make_library};
use managed::{STORAGE_MODE_MANAGED, storage_mode};
pub(crate) use pipeline_key::PipelineKey;
use sequencer::Sequencer;
pub(crate) use sequencer::Ticket;
#[cfg(test)]
pub(crate) use surface_cache::LARGEST as surface_cache_largest;
pub(crate) use surface_cache::shapes::ShapesLive;
pub(crate) use surface_cache::{CacheLive, CachesLive, FillHook, FillWait};
// The VA-API arm's test of a tile in a video cache makes the cache as long as the caches do.
#[cfg(all(test, target_os = "linux"))]
pub(crate) use surface_cache::video_cache_length;
use surface_cache::{Caches, Failure, MemoryOf};
pub(crate) use surface_pages::count_create_answered;
#[cfg(test)]
pub(crate) use surface_pages::{CREATES_ANSWERED, CREATES_ANSWERED_REFUSED};
pub(crate) use tables::TableCounts;
use tables::{BytesKeep, Context, Entry, GuestBytes, LaidUse, QueueCounts, View};

/// What follows a record handed to a [`CompletionSink`] or a [`SignalSink`], which the sink runs
/// once the record is on the ring, or dropped, on the thread that posted it.
pub(crate) type Then = reims_vgpu_graphics::Then;

/// A sink the decoder calls with each command buffer's completion record once its
/// work finishes (the handler the stream's close registers), and what follows it ([`Then`]). The
/// ring loop sets one that writes the record to the queue's completion ring, waiting for nothing
/// (`reims_vgpu_graphics::CompletionPoster::post_unwaiting`); until it is set, a
/// completion is built and dropped.
pub(crate) type CompletionSink = Arc<dyn Fn(RgfxCbComplete, Then) + Send + Sync>;

/// A sink the decoder calls with each shared event a command buffer signalled
/// (`encodeSignalEvent:value:`), once the buffer's work finishes and before its completion record
/// goes to the [`CompletionSink`], and what follows it ([`Then`]). The ring loop sets one that
/// writes it to the queue's completion ring, waiting for nothing; until it is set, it is built and
/// dropped.
pub(crate) type SignalSink = Arc<dyn Fn(RgfxEventSignalled, Then) + Send + Sync>;

/// A sink the decoder calls with each command buffer's `CB_SCHEDULED` record once the buffer is
/// scheduled (its platform command buffer's scheduled handler), ahead of its completion record.
/// The ring loop sets one that writes it to the queue's completion ring; until it is set, a
/// command buffer gets no scheduled handler.
pub(crate) type ScheduledSink = Arc<dyn Fn(RgfxCbScheduled) + Send + Sync>;

/// A sink the decoder calls with the submission seqno of each command buffer that holds
/// `SCHEDULED_WANTED`, before the buffer's `CB_SCHEDULED` can be posted: on a quiet queue's ring
/// the record then raises the ring's vector (`CompletionPoster::want_scheduled`).
pub(crate) type WantedSink = Arc<dyn Fn(u64) + Send + Sync>;

/// A sink the decoder calls with the `CB_SUBMITTED` record of each command buffer that asks for it
/// (`RGFX_OP_SUBMITTED`) once the buffer is submitted, ahead of its scheduled and completion
/// records. The ring loop sets one that writes it to the queue's completion ring; until it is set,
/// no buffer's ask is answered.
pub(crate) type SubmittedSink = Arc<dyn Fn(RgfxCbSubmitted) + Send + Sync>;

/// A sink the decoder calls with a pipeline create's reflection reply once the
/// pipeline is made (or refused). The ring loop sets one that writes the reply to
/// the queue's completion ring, keyed to the create by its `seqno`; until it is
/// set, the reply is built and dropped.
pub(crate) type ReflectionSink = Arc<dyn Fn(PipelineReply) + Send + Sync>;

/// A `PIPELINE_REFLECTION` reply: its record, and, after it, a made mesh render pipeline's
/// limits ([`RgfxMeshPipelineReflection`], at [`RGFX_PIPELINE_REFLECTION_MESH_OFFSET`]), which
/// no other reply carries, or a keyed create's pipeline key (at
/// [`RGFX_PIPELINE_REFLECTION_KEY_OFFSET`]).
///
/// [`RGFX_PIPELINE_REFLECTION_MESH_OFFSET`]: reims_vgpu_graphics::wire::RGFX_PIPELINE_REFLECTION_MESH_OFFSET
/// [`RGFX_PIPELINE_REFLECTION_KEY_OFFSET`]: reims_vgpu_graphics::wire::RGFX_PIPELINE_REFLECTION_KEY_OFFSET
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PipelineReply {
    /// The record.
    pub(crate) reflection: RgfxPipelineReflection,
    /// A made mesh render pipeline's limits.
    pub(crate) mesh: Option<RgfxMeshPipelineReflection>,
    /// A made pipeline's key, where its create asked for one and could be keyed
    /// ([`RGFX_PIPELINE_REFLECT_KEYED`] is then set in the record's flags).
    pub(crate) key: Option<PipelineKey>,
}

impl PipelineReply {
    /// A reply of `reflection` alone.
    pub(crate) fn of(reflection: RgfxPipelineReflection) -> Self {
        PipelineReply {
            reflection,
            mesh: None,
            key: None,
        }
    }

    /// The reply's bytes: the record, its header's size counting the mesh limits or the key
    /// after it where it carries them.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut reflection = self.reflection;
        let mut out = Vec::with_capacity(size_of::<RgfxPipelineReflection>() + 32);
        if let Some(mesh) = &self.mesh {
            reflection.header.size = (size_of::<RgfxPipelineReflection>()
                + size_of::<RgfxMeshPipelineReflection>())
                as u32;
            out.extend_from_slice(reflection.as_bytes());
            out.extend_from_slice(mesh.as_bytes());
        } else if let Some(key) = &self.key {
            reflection.header.size = (size_of::<RgfxPipelineReflection>() + key.len()) as u32;
            reflection.flags |= RGFX_PIPELINE_REFLECT_KEYED;
            out.extend_from_slice(reflection.as_bytes());
            out.extend_from_slice(key);
        } else {
            out.extend_from_slice(reflection.as_bytes());
        }
        out
    }
}

/// The sinks a message's records go to: those of the ring it came from. A sink not set builds and
/// drops its records, and a command buffer gets no scheduled handler or `CB_SUBMITTED` without
/// one.
#[derive(Clone, Default)]
pub(crate) struct Sinks {
    pub(crate) completion: Option<CompletionSink>,
    pub(crate) signal: Option<SignalSink>,
    pub(crate) scheduled: Option<ScheduledSink>,
    pub(crate) wanted: Option<WantedSink>,
    pub(crate) submitted: Option<SubmittedSink>,
    pub(crate) reflection: Option<ReflectionSink>,
    /// Where a command buffer's completion may be posted at its decode ([`AheadSinks`]).
    pub(crate) ahead: Option<AheadSinks>,
}

/// The sinks of a command buffer's `CB_COMPLETE` posted at its decode, ahead of its platform end
/// ([`video::Landed`]; the module docs of [`video`], "Completed at the decode"): `post` writes
/// the record to the queue's completion ring as [`CompletionSink`] does, telling nothing that
/// waits for the buffer's end, and `finished` tells that, at its end, with its seqno, once the
/// record is on the ring: the host's presents waiting for the buffer are shown then
/// (`present::PresentQueue::finished`), after the decode's copy into its output's device caches.
#[derive(Clone)]
pub(crate) struct AheadSinks {
    pub(crate) post: CompletionSink,
    pub(crate) finished: FinishedSink,
}

/// [`AheadSinks::finished`].
pub(crate) type FinishedSink = Arc<dyn Fn(u64) + Send + Sync>;

/// An answer the host gives once a context's command buffers have finished (a `CONTEXT_CLOSE`'s,
/// a `BLOCK_RELEASE`'s).
pub(crate) type DrainAnswer = Box<dyn FnOnce() + Send>;

/// The command buffers of one context the decoder began since its last drain began: each takes a
/// clone as its message is decoded and holds it until its completion handler has run, and the
/// answers waiting on them are given when the last clone goes
/// ([`GraphicsDecoder::drain_context`]). A drain holds the one begun after it, so a later drain
/// ends only after every earlier one: its answers wait for every buffer begun before it, those of
/// the drains before it too. A command buffer posted on a ring and not yet begun holds none.
#[derive(Default)]
pub(crate) struct Drain {
    /// Given when the drain drops.
    answers: Mutex<Vec<DrainAnswer>>,
    /// The drain begun after this one, which ends no sooner.
    later: Mutex<Option<Arc<Drain>>>,
}

impl Drop for Drain {
    fn drop(&mut self) {
        for answer in self.answers.get_mut().drain(..) {
            answer();
        }
        // The later drains this one held, each ended here where this was its last hold, in turn
        // rather than by recursion: a buffer that runs long may hold up many.
        let mut later = self.later.get_mut().take();
        while let Some(next) = later {
            let Some(mut next) = Arc::into_inner(next) else {
                break;
            };
            for answer in next.answers.get_mut().drain(..) {
                answer();
            }
            later = next.later.get_mut().take();
        }
    }
}

/// A block's release waiting for the command buffers its context's queues published
/// before it ([`GraphicsDecoder::drain_context_after_published`]): each such queue's highest
/// published seqno then, until its commit mark reaches it or the queue ends, and what begins the
/// release's drain once none is left.
pub(crate) struct HeldRelease {
    /// The buffers still waited for, one a queue.
    pending: Vec<tables::Pending>,
    /// Begins the drain: taken once `pending` is empty.
    then: Option<DrainAnswer>,
}

/// The contexts closed since the device's reset, and the resets so far. What comes to the
/// decoder for a closed context makes it no state (a command buffer taken off its ring before
/// the close and handed over after it, a release the kext posted behind the close), but a create
/// of its own, as of a process given its number again, which opens it again ([`Self::reopen`]).
/// The resets tell an answer given on a doorbell's thread before a reset from one after it
/// ([`cmdbuf::Answered`]): the rebooted guest's processes take the same context numbers again,
/// from 1.
///
/// No context is failed for a failure of its work: a command buffer whose completion the
/// platform refused on its own thread ([`CompletedInfo::refused`]), which outside a refusal scope
/// ends the process, fails alone, as a buffer Metal could not run does, and its process's later work
/// is carried out (docs/graphics-kext/design.md, "Guest input the host refuses").
///
/// [`CompletedInfo::refused`]: reims_vgpu_vulkan::core::platform::command::CompletedInfo::refused
#[derive(Default)]
pub(crate) struct ClosedContexts {
    /// The contexts closed since the device's reset.
    closed: Mutex<Runs>,
    /// The device's resets so far ([`Self::forget_all`]), changed under `closed`'s lock.
    resets: AtomicU64,
}

impl ClosedContexts {
    /// The device's resets so far.
    pub(crate) fn resets(&self) -> u64 {
        self.resets.load(Ordering::Acquire)
    }

    /// `context` closed (its `CONTEXT_CLOSE`): kept closed until the device's reset.
    fn close(&self, context: u32) {
        self.closed.lock().insert(context);
    }

    /// Whether `context` closed since the device's reset, and was not opened again since.
    fn closed(&self, context: u32) -> bool {
        self.closed.lock().contains(context)
    }

    /// `context`, closed before, is opened again: a create of its own came (a process given its
    /// number again).
    fn reopen(&self, context: u32) {
        self.closed.lock().remove(context);
    }

    /// Forgets every close at the device's reset, and counts the reset.
    fn forget_all(&self) {
        let mut closed = self.closed.lock();
        closed.clear();
        self.resets.fetch_add(1, Ordering::AcqRel);
    }
}

/// A set of context numbers, kept as the runs of consecutive numbers it holds, each by its first
/// and its last: the kext numbers contexts in the order of their opens, and the closed ones then
/// make about one run for each context still open between them.
#[derive(Debug, Default)]
struct Runs(BTreeMap<u32, u32>);

impl Runs {
    /// Whether `n` is held.
    fn contains(&self, n: u32) -> bool {
        (self.0.range(..=n).next_back()).is_some_and(|(_, &last)| n <= last)
    }

    /// Holds `n`, joining it to the runs it is next to.
    fn insert(&mut self, n: u32) {
        if self.contains(n) {
            return;
        }
        let before = (self.0.range(..n).next_back())
            .filter(|&(_, &last)| last.checked_add(1) == Some(n))
            .map(|(&first, _)| first);
        let after = n.checked_add(1).and_then(|next| self.0.remove(&next));
        let first = before.unwrap_or(n);
        self.0.insert(first, after.unwrap_or(n));
    }

    /// Holds `n` no longer, splitting its run.
    fn remove(&mut self, n: u32) {
        let Some((&first, &last)) = self.0.range(..=n).next_back() else {
            return;
        };
        if n > last {
            return;
        }
        self.0.remove(&first);
        if first < n {
            self.0.insert(first, n - 1);
        }
        if n < last {
            self.0.insert(n + 1, last);
        }
    }

    /// Holds nothing.
    fn clear(&mut self) {
        self.0.clear();
    }
}

/// A `SAMPLER_CREATE`'s answer (`SAMPLER_STATE`): the sampler made, handed to `keep` with the
/// message's id, and its `gpuResourceID`, the id the platform numbers it by, which the guest's
/// sampler answers and its argument buffers hold; [`RGFX_STATUS_REFUSED`] with 0 where the
/// platform makes none, and [`RGFX_STATUS_INVALID_ARGUMENT`] for a short create. `None` for a
/// message too short to carry its seqno, which no one can be answered by.
fn sampler_answer<P: Platform>(
    device: &P::Device,
    message: &[u8],
    keep: impl FnOnce(u64, P::SamplerState),
) -> RaiseResult<Option<RgfxSamplerState>> {
    let Some(header) = read::<RgfxMsgHeader>(message) else {
        return Ok(None);
    };
    let answer = |status, gpu_resource_id| RgfxSamplerState {
        header: RgfxMsgHeader {
            r#type: RGFX_EVT_SAMPLER_STATE,
            size: size_of::<RgfxSamplerState>() as u32,
            seqno: header.seqno,
        },
        status,
        reserved_14: 0,
        gpu_resource_id,
    };
    Ok(Some(match new_sampler::<P>(device, message)? {
        Ok((obj_id, sampler)) => {
            let id = sampler.gpu_resource_id();
            keep(obj_id, sampler);
            answer(RGFX_STATUS_OK, id)
        }
        Err(DecodeError::Malformed) => answer(RGFX_STATUS_INVALID_ARGUMENT, 0),
        Err(_) => answer(RGFX_STATUS_REFUSED, 0),
    }))
}

/// The sampler a `SAMPLER_CREATE` describes, made on `device`, with the id it is stored under.
fn new_sampler<P: Platform>(
    device: &P::Device,
    message: &[u8],
) -> RaiseResult<Result<(u64, P::SamplerState), DecodeError>> {
    let Some(m) = read::<RgfxSamplerCreate>(message) else {
        return Ok(Err(DecodeError::Malformed));
    };
    // Our wire sends the whole descriptor, so every field is set; the LOD clamps and bias travel
    // as `f32` bits, and `flags` packs the booleans. The reduction mode and the bias are the
    // create's extension ([`RGFX_SAMPLER_CREATE_EXT_OFFSET`]); a create without one leaves both
    // unset, Metal's defaults.
    let ext = message
        .get(RGFX_SAMPLER_CREATE_EXT_OFFSET as usize..)
        .and_then(read::<RgfxSamplerCreateExt>);
    let desc = SamplerDesc {
        min_filter: Some(m.min_filter.into()),
        mag_filter: Some(m.mag_filter.into()),
        mip_filter: Some(m.mip_filter.into()),
        s_address_mode: Some(m.s_address_mode.into()),
        t_address_mode: Some(m.t_address_mode.into()),
        r_address_mode: Some(m.r_address_mode.into()),
        border_color: Some(m.border_color.into()),
        compare_function: Some(m.compare_function.into()),
        max_anisotropy: Some(m.max_anisotropy.into()),
        lod_min_clamp: Some(f32::from_bits(m.lod_min_clamp_bits)),
        lod_max_clamp: Some(f32::from_bits(m.lod_max_clamp_bits)),
        normalized_coordinates: Some((m.flags & 1) != 0),
        lod_average: Some((m.flags & 2) != 0),
        support_argument_buffers: Some((m.flags & 4) != 0),
        reduction_mode: ext.map(|e| e.reduction_mode.into()),
        lod_bias: ext.map(|e| f32::from_bits(e.lod_bias_bits)),
        resource_index: None,
    };
    Ok(match device.new_sampler_state(&desc)? {
        Some(sampler) => Ok((m.obj_id, sampler)),
        None => Err(DecodeError::Refused),
    })
}

/// Live dynamic values captured from active GPU objects during a snapshot.
#[derive(Clone, Debug, Default)]
pub(crate) struct LiveValues {
    pub(crate) events: Vec<(u64, u64)>,
    pub(crate) shared_events: Vec<(u64, u64)>,
    pub(crate) buffers: Vec<(u64, Vec<u8>)>,
    pub(crate) surface_caches: Vec<(u64, Vec<u8>)>,
    /// What each video session goes on from ([`GraphicsVideoSession::saved`]).
    pub(crate) video_sessions: Vec<(u64, Vec<u8>)>,
}

/// A host handle for one guest object, by kind. Later increments read these to
/// bind resources into command buffers; this slice only inserts them on a create
/// and drops them on a destroy.
enum ObjHandle<P: Platform> {
    Event(P::Event),
    Fence(P::Fence),
    SharedEvent(P::SharedEvent),
    CommandQueue(P::CommandQueue),
    Library(P::Library),
    Sampler(P::SamplerState),
    DepthStencil(P::DepthStencilState),
    Buffer(P::Buffer),
    Texture(P::Texture),
    Heap(P::Heap),
    RenderPipeline(P::RenderPipeline),
    ComputePipeline(P::ComputePipeline),
    /// An indirect command buffer ([`RGFX_CMD_ICB_CREATE`]), which `ICB_WRITE`s encode into and
    /// command buffers execute, copy, optimize and reset.
    Icb(P::Icb),
    /// A video session ([`RGFX_CMD_VIDEO_SESSION_CREATE`]), which its command buffers' video
    /// encoders name, let go of on the video worker ([`video::SessionHold`]).
    VideoSession(video::SessionHold<P>),
    /// A rasterization rate map
    /// ([`RGFX_CMD_RATE_MAP_CREATE`](reims_vgpu_graphics::wire::RGFX_CMD_RATE_MAP_CREATE)), which
    /// render passes name ([`rate_map`]).
    RateMap(P::RateMap),
    /// A compute pipeline state's handle of a function it links
    /// ([`RGFX_CMD_FUNCTION_HANDLE_CREATE`](reims_vgpu_graphics::wire::RGFX_CMD_FUNCTION_HANDLE_CREATE)),
    /// which its tables' entries name ([`function_table`]).
    FunctionHandle(P::FunctionHandle),
    /// A visible function table
    /// ([`RGFX_CMD_FUNCTION_TABLE_CREATE`](reims_vgpu_graphics::wire::RGFX_CMD_FUNCTION_TABLE_CREATE)),
    /// which compute encoders bind ([`function_table`]).
    FunctionTable(P::VisibleFunctionTable),
    /// A dynamic library
    /// ([`RGFX_CMD_DYNAMIC_LIBRARY_CREATE`](reims_vgpu_graphics::wire::RGFX_CMD_DYNAMIC_LIBRARY_CREATE)),
    /// which compute pipeline creates name ([`dynamic_library`]).
    DynamicLibrary(P::DynamicLibrary),
    /// What an id stands for whose posted create the host refused ([`refused`]): what names it
    /// is dropped, not the command buffer that names it.
    Refused(refused::Refused),
}

impl<P: Platform> ObjHandle<P> {
    /// The kind's name (for the tests' failure messages).
    #[cfg(test)]
    fn kind_name(&self) -> &'static str {
        match self {
            ObjHandle::Event(_) => "Event",
            ObjHandle::Fence(_) => "Fence",
            ObjHandle::SharedEvent(_) => "SharedEvent",
            ObjHandle::CommandQueue(_) => "CommandQueue",
            ObjHandle::Library(_) => "Library",
            ObjHandle::Sampler(_) => "Sampler",
            ObjHandle::DepthStencil(_) => "DepthStencil",
            ObjHandle::Buffer(_) => "Buffer",
            ObjHandle::Texture(_) => "Texture",
            ObjHandle::Heap(_) => "Heap",
            ObjHandle::RenderPipeline(_) => "RenderPipeline",
            ObjHandle::ComputePipeline(_) => "ComputePipeline",
            ObjHandle::Icb(_) => "Icb",
            ObjHandle::VideoSession(_) => "VideoSession",
            ObjHandle::RateMap(_) => "RateMap",
            ObjHandle::FunctionHandle(_) => "FunctionHandle",
            ObjHandle::FunctionTable(_) => "FunctionTable",
            ObjHandle::DynamicLibrary(_) => "DynamicLibrary",
            ObjHandle::Refused(_) => "Refused",
        }
    }
}

/// Why a message was not carried out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The message was shorter than its command, or unreadable.
    Malformed,
    /// The device has no command of that type.
    UnknownCommand,
    /// The platform made no object.
    Refused,
    /// The platform made no object for want of memory ([`NilCause::Memory`]): its device's or
    /// the host's memory ran out, or it refused an import of the host's memory. Counted as
    /// [`DecodeError::Refused`] is.
    OutOfMemory,
    /// The message named an object the host does not hold, or of the wrong kind.
    BadReference,
    /// A texture create's resource id lies in no chunk its context holds
    /// (`RESOURCE_ID_CHUNK`, `RESOURCE_ID_SMALL_CHUNK`): 0, at or past
    /// [`RGFX_RESOURCE_ID_LIMIT`], or another context's. The platform is not called, so no id the host's Metal ends the
    /// process for reaches it.
    BadResourceId,
    /// A render pipeline create named no vertex function, or a compute pipeline create no
    /// kernel: library 0 and no name, which the bundle sends for a nil function, as a program
    /// holds where the device refused the library its functions were to come from. Answered
    /// refused, as any create not carried out is; not a guest protocol error.
    NoFunction,
    /// The command buffer's context was closed before the buffer came to the decoder (taken off
    /// its queue's ring before the close, handed over after it): nothing of it is carried out,
    /// and nothing is owed, its queue having ended at the close.
    ContextClosed,
}

/// The code of a message a raise kept from being carried out, in the degradation counts
/// (docs/conventions.md), counted as [`DecodeError::code`]'s are.
pub const FAULTED: &str = "decode-faulted";

impl DecodeError {
    /// The code a message not carried out for this is counted by in the degradation counts
    /// (docs/conventions.md), each time, where its line is logged once a kind: `None` for a
    /// [`DecodeError::ContextClosed`], which is owed nothing.
    pub fn code(self) -> Option<&'static str> {
        match self {
            DecodeError::Malformed => Some("decode-malformed"),
            DecodeError::UnknownCommand => Some("decode-unknown-command"),
            DecodeError::Refused | DecodeError::OutOfMemory => Some("decode-refused"),
            DecodeError::BadReference => Some("decode-bad-reference"),
            DecodeError::BadResourceId => Some("decode-bad-resource-id"),
            DecodeError::NoFunction => Some("decode-no-function"),
            DecodeError::ContextClosed => None,
        }
    }

    /// Counts a message not carried out for this in the degradation counts ([`Self::code`]).
    pub fn count(self) {
        if let Some(code) = self.code() {
            reims_vgpu_vulkan::answer::count_kind(code);
        }
    }

    /// The refusal of a create the platform answered nil for `cause`.
    pub(crate) fn refused_for(cause: NilCause) -> Self {
        match cause {
            NilCause::Memory => DecodeError::OutOfMemory,
            NilCause::Other => DecodeError::Refused,
        }
    }
}

/// Where the caches' copies are staged, the `SURFACE_PAGES` answered, the nanoseconds from
/// each's begin on ring 0 to its answer in all, the longest, and how many took longer than each
/// of [`SURFACE_PAGES_OVER`]'s bounds ([`GraphicsDecoder::surface_pages_answered`]): the
/// guest's wait for its surface's pages, as a distribution.
const SURFACE_PAGES_ANSWERS: &str = "rt-surface-pages-answers";
const SURFACE_PAGES_ANSWER_NS: &str = "rt-surface-pages-answer-ns";
const SURFACE_PAGES_ANSWER_MAX_NS: &str = "rt-surface-pages-answer-max-ns";

/// The pages blocks' `SURFACE_PAGES` answered once the block's view and its import were made,
/// where the platform imports the views and the guest did not take `IMPORT_ADDRESSES_LATER`, the
/// nanoseconds their answers waited for both in all, and the longest
/// ([`GraphicsDecoder::pages_address_told`]): what a guest's `newBufferWithBytesNoCopy:` takes
/// longer so.
const PAGES_IMPORT_WAITS: &str = "rt-pages-import-waits";
const PAGES_IMPORT_WAIT_NS: &str = "rt-pages-import-wait-ns";
const PAGES_IMPORT_WAIT_MAX_NS: &str = "rt-pages-import-wait-max-ns";

/// How long a pages block's `SURFACE_PAGES` waits at most, where an import may write its pages, for
/// the GPU work that may write them through an earlier import
/// ([`surface_pages`], "An import over pages imported already").
pub(crate) const IMPORT_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

/// The pages blocks' views imported though GPU work that may write their pages through an earlier
/// import had not ended within the bound ([`IMPORT_WAIT`]), on a platform whose imports write
/// their pages: a GPU write to the first byte of a page while the import was made is lost.
const IMPORT_OVER_WORK: &str = "rt-pages-import-over-work";

/// Whether a view was so imported: its line is logged the first time alone, the rest counted
/// (docs/conventions.md).
static OVER_WORK_LOGGED: AtomicBool = AtomicBool::new(false);

/// A pages block's view is about to be imported over GPU work that may write its pages, `work`
/// ([`IMPORT_OVER_WORK`]).
pub(crate) fn import_over_work(work: &str) {
    reims_vgpu_vulkan::answer::count_kind(IMPORT_OVER_WORK);
    if !OVER_WORK_LOGGED.swap(true, Ordering::Relaxed) {
        log::warn!(
            target: "reims_vgpu::graphics", kind:% = IMPORT_OVER_WORK;
            "a no-copy buffer's pages are imported after {IMPORT_WAIT:?} though {work} may still \
             write them; a GPU write to the first byte of a page meanwhile is lost \
             ({IMPORT_OVER_WORK}; the rest are counted)"
        );
    }
}

/// The longest such wait so far, which [`PAGES_IMPORT_WAIT_MAX_NS`]'s count rises to.
static PAGES_IMPORT_WAIT_MOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A pages block's answer waited `took` nanoseconds for its view's import
/// ([`PAGES_IMPORT_WAITS`]).
fn pages_import_waited(took: u64) {
    reims_vgpu_vulkan::answer::count_kind(PAGES_IMPORT_WAITS);
    reims_vgpu_vulkan::answer::count_kind_by(PAGES_IMPORT_WAIT_NS, took);
    let was = PAGES_IMPORT_WAIT_MOST.fetch_max(took, std::sync::atomic::Ordering::Relaxed);
    reims_vgpu_vulkan::answer::count_kind_by(PAGES_IMPORT_WAIT_MAX_NS, took.saturating_sub(was));
}

/// A deferred block's `SURFACE_PAGES` that carried runs that are not whole guest pages summing
/// to its surface's bytes in the guest's RAM the host maps, or that carry no page: answered
/// [`RGFX_STATUS_INVALID_ARGUMENT`] with nothing made
/// ([`GraphicsDecoder::deferred_surface_pages`]), and counted at each, with its surface's bytes
/// as [`CARRY_REFUSED_BYTES`].
const CARRY_REFUSED: &str = "surface-carry-refused";
/// The bytes of the surfaces whose deferral [`CARRY_REFUSED`] counts, summed.
const CARRY_REFUSED_BYTES: &str = "surface-carry-refused-bytes";

/// The bounds a `SURFACE_PAGES`' time to its answer is counted past, in microseconds, each with
/// its code ([`SURFACE_PAGES_ANSWERS`]).
const SURFACE_PAGES_OVER: [(u64, &str); 9] = [
    (100, "rt-surface-pages-answers-over-100us"),
    (250, "rt-surface-pages-answers-over-250us"),
    (500, "rt-surface-pages-answers-over-500us"),
    (1_000, "rt-surface-pages-answers-over-1ms"),
    (2_000, "rt-surface-pages-answers-over-2ms"),
    (5_000, "rt-surface-pages-answers-over-5ms"),
    (10_000, "rt-surface-pages-answers-over-10ms"),
    (20_000, "rt-surface-pages-answers-over-20ms"),
    (50_000, "rt-surface-pages-answers-over-50ms"),
];

/// The longest `SURFACE_PAGES`' time to its answer so far, which
/// [`SURFACE_PAGES_ANSWER_MAX_NS`]'s count rises to.
static SURFACE_PAGES_ANSWER_MOST: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// One `SURFACE_PAGES` answered `took` nanoseconds after its begin ([`SURFACE_PAGES_ANSWERS`]).
fn surface_pages_answer_took(took: u64) {
    reims_vgpu_vulkan::answer::count_kind(SURFACE_PAGES_ANSWERS);
    reims_vgpu_vulkan::answer::count_kind_by(SURFACE_PAGES_ANSWER_NS, took);
    let was = SURFACE_PAGES_ANSWER_MOST.fetch_max(took, std::sync::atomic::Ordering::Relaxed);
    reims_vgpu_vulkan::answer::count_kind_by(SURFACE_PAGES_ANSWER_MAX_NS, took.saturating_sub(was));
    for (us, code) in SURFACE_PAGES_OVER {
        if took > us.saturating_mul(1_000) {
            reims_vgpu_vulkan::answer::count_kind(code);
        }
    }
}

/// How long the logs of what the surface views did wait after the last: the first
/// `SURFACE_PAGES` after it logs them ([`views_log_due`]). A summary at info comes at most once a
/// minute, however many `SURFACE_PAGES` a desktop's churn sends (docs/conventions.md). The kext
/// logs its dormant blocks on the same interval.
const VIEWS_LOGGED_AFTER: std::time::Duration = std::time::Duration::from_secs(60);

/// How long a `SURFACE_PAGES` waits for a copy of a device cache into its pages still in flight
/// ([`GraphicsDecoder::wait_copies_into`]). The kext's new block over a surface's pages waits for
/// the release of the surface's last block with no deadline, so a copy is still in flight here
/// only where that wait ended first, at the asking thread's abort or the device's stop.
const PAGES_COPY_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// The most jobs that wait at once on the views worker
/// ([`GraphicsDecoder::hand_off_surface_pages`]), a pages block's view made after its
/// `SURFACE_PAGES`' answer and its block's later jobs: a `SURFACE_PAGES` that finds that many
/// waits for room on its surface worker's thread. The busiest 100 ms of an OpenCL benchmark's
/// boot on an RTX 3090 carried out 140 `SURFACE_PAGES` (12-02).
const VIEWS_WAITING: usize = 256;

/// How long after it was asked a `SURFACE_DOWNLOAD` or a `BLOCK_RELEASE` of a cached block is
/// answered for the answer to be counted and logged as slow ([`GraphicsDecoder::timed`]): a CPU
/// lock of the surface in the guest waits for it.
const SLOW_ANSWER: std::time::Duration = std::time::Duration::from_millis(500);

/// What a slow answer's line says of its block's device cache ([`GraphicsDecoder::timed`]): its
/// planes, where its surface's layout named them, and its bytes.
fn slow_cache(split: &surface_cache::CopySplit) -> String {
    match split.cache {
        Some((0, bytes)) => format!(" (a device cache of {bytes} bytes)"),
        Some((planes, bytes)) => format!(" (a device cache of {planes} planes, {bytes} bytes)"),
        None => " (no device cache)".to_owned(),
    }
}

/// What a slow answer's line says of its copy phase ([`surface_cache::CopySplit`]): the copy it
/// came with, its own or one in flight, how it reaches the pages, and the phase split into the
/// time before the GPU had run it, the GPU's run of it, and a staging buffer's copy after it.
fn slow_copy(split: &surface_cache::CopySplit) -> String {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let which = match (split.copies, split.users) {
        (0, _) => return String::new(),
        (_, Some(users)) => format!(
            "its own copy, by {}, after the command buffers of {users} queues that used the cache",
            split.into
        ),
        (copies, None) => format!("{copies} copies already in flight, by {}", split.into),
    };
    let times = match (split.wait, split.transfer) {
        (Some(wait), Some(transfer)) => format!(
            "{:.1} ms before the GPU had run it (the GPU's wait for those command buffers, and the \
             transfer queue's work before it), {:.1} ms on the GPU",
            ms(wait),
            ms(transfer)
        ),
        _ => "the platform gave no GPU times".to_owned(),
    };
    format!(
        " ({which}: {times}, {:.1} ms copying a staging buffer into the pages)",
        ms(split.staged)
    )
}

/// What `layout`, the layout a cached or deferred block's `SURFACE_PAGES` carries, gives the
/// block's device cache ([`surface_cache::CacheLayout::Carried`]): its surface's planes, which
/// place the cache and cut its copies into the pages to the surface's texels. A layout that does
/// not lie in the surface's `length` bytes ([`surface_pages::layout_planes`]) gives nothing
/// ([`surface_cache::CacheLayout::Unknown`]), which is logged and changes nothing else: the
/// message is answered as with no layout, the layout only making the cache.
fn carried_layout(
    block: u64,
    layout: &RgfxSurfacePagesLayout,
    length: u64,
) -> surface_cache::CacheLayout {
    match surface_pages::layout_planes(layout, length) {
        Some(planes) => surface_cache::CacheLayout::Carried(planes),
        None => {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: named cached with a layout of {} planes that \
                 does not lie in its {length:#x} bytes: its device cache is made as with none",
                layout.plane_count
            );
            surface_cache::CacheLayout::Unknown
        }
    }
}

/// What a heap lies over, as the trace lines of what is placed in it say it: the guest's pages
/// at `ram`'s address, or none of them.
fn heap_memory(ram: Option<(HostPtr, u64)>) -> String {
    ram.map_or_else(
        || "no guest pages".to_owned(),
        |(first, _)| format!("pages at {:#x}", first.addr()),
    )
}

/// Whether a `SURFACE_PAGES` logs what the surface views did at `now`, the last log having been
/// at `last`: the first [`VIEWS_LOGGED_AFTER`] or more after the last log.
fn views_log_due(now: MonoTime, last: MonoTime) -> bool {
    now.saturating_duration_since(last) >= VIEWS_LOGGED_AFTER
}

/// What a present of an IOSurface shows ([`GraphicsDecoder::surface_present`]).
pub(crate) struct SurfacePresent<P: Platform> {
    /// The latest texture a guest process made over the surface's plane 0 with
    /// `TEXTURE_FROM_IOSURFACE` and has not destroyed.
    pub(crate) texture: P::Texture,
    /// The display's view of it, which its entry keeps ([`Entry::shown_view`]), taken with the
    /// texture from the one entry.
    pub(crate) view: Arc<crate::graphics::ShownView<P>>,
    /// The region block it lies in (its buffer's): its offset and size.
    pub(crate) span: Option<(u64, u64)>,
    /// The command buffers committed that write the texture's copy, which the present waits for:
    /// the slots of its [`RgfxSurfaceWriters`] that name a buffer (a seqno not 0). Which of them
    /// name a queue the host holds the present queue decides (`present::PresentQueue::present`):
    /// it knows a queue from its create's answer, the decoder only once the queue's service
    /// thread has had it make the queue's handle.
    pub(crate) writers: Vec<RgfxSurfaceWriter>,
    /// The context that made the texture.
    pub(crate) owner: u32,
    /// Whether every write of the bytes the texture reads is the platform's work, on its queue
    /// behind each window draw scheduled before it (`DrawnPresents::after`): a texture over a
    /// block's device cache, or a view of one of its shapes' images, Private memory that only the
    /// platform's work writes (fills and copies on the caches' transfer queue, the guest's
    /// command buffers), of a cache whose memory was not made for the host's video, which writes
    /// its pictures on GPU work of its own ([`surface_cache::SurfaceCaches::identity`]). Not one
    /// over a block that has no cache (the bundle's copy of the surface in the region, or its
    /// pages), nor one over the block's view of its pages (a wide home there): the guest's CPU
    /// writes those.
    pub(crate) queued: bool,
}

/// The context an object id lies in.
pub(crate) fn context_of(obj_id: u64) -> u32 {
    (obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32
}

/// An object of a context's table, as the walk at its device's loss sees it ([`TableWalk`]).
pub(crate) enum TableObject<'a, P: Platform> {
    /// A buffer.
    Buffer(&'a P::Buffer),
    /// A texture.
    Texture(&'a P::Texture),
    /// A heap.
    Heap(&'a P::Heap),
    /// The `Shared` buffer over a two-copy `Managed` texture's CPU copy, under the texture's id.
    ManagedCopy(&'a P::Buffer),
}

/// What [`TableWalk::each`] calls with each object: its context, its id, whether it was removed
/// and is kept for an open view, and the object.
pub(crate) type EachTableObject<'a, P> = dyn for<'o> FnMut(u32, u64, bool, TableObject<'o, P>) + 'a;

/// A decoder's tables, held weakly, for the walk at its device's loss (`super::fault_walk`).
pub(crate) struct TableWalk<P: Platform>(Weak<Shared<P>>);

/// The thread a decoder's state is let go of on where a hold of it taken off the decoder's own
/// threads was the last: the walk at its device's loss ([`TableWalk::each`]), or a release
/// answer's read of what was in flight ([`InFlightRead::read`]).
pub(crate) const TABLES_LET_GO: &str = "reims-vgpu.graphics-tables-let-go";

/// That thread's stack: a std thread's, as the decoder's workers have, which let go of the same
/// objects.
const TABLES_LET_GO_STACK: usize = 2 << 20;

/// Lets go of `shared`, a hold of the decoder's state upgraded from a weak one on a thread that
/// may be rt's completion thread: where the decoder went meanwhile, so the hold is the last, the
/// state is let go of on a thread of its own ([`TABLES_LET_GO`]), not on this one, as a drop
/// there of the decoder's objects that waited for a command buffer's completion would hang it. A
/// refused thread ends the process, as the platform's threads do.
fn let_go_off_thread<P: Platform>(shared: Arc<Shared<P>>) {
    if let Some(last) = Arc::into_inner(shared) {
        let threads = last.platform.threads().handle();
        reims_vgpu_vulkan::core::rt::spawn_named(
            &*threads,
            TABLES_LET_GO,
            TABLES_LET_GO_STACK,
            Box::new(last),
            || {},
        );
    }
}

/// A read, at a release's answer, of what of the guest's work was in flight then, for the
/// trail's entry of the answer ([`crate::trail::InFlight`]): made where the release is asked
/// ([`GraphicsDecoder::in_flight_read`]), and read in the answer, once. It holds the decoder's
/// state weakly, so an answer that waits on a command buffer keeps none of it.
pub(crate) struct InFlightRead<P: Platform> {
    shared: Weak<Shared<P>>,
    /// The releasing context.
    context: u32,
}

impl<P: Platform> InFlightRead<P> {
    /// What was in flight now ([`Shared::in_flight`]); `None` where the decoder is gone.
    pub(crate) fn read(self) -> Option<crate::trail::InFlight> {
        let shared = self.shared.upgrade()?;
        let in_flight = shared.in_flight(self.context);
        let_go_off_thread(shared);
        Some(in_flight)
    }
}

impl<P: Platform> TableWalk<P> {
    /// Whether the decoder's state is still there.
    pub(crate) fn is_live(&self) -> bool {
        self.0.strong_count() > 0
    }

    /// Calls `f` with each buffer, texture, heap and `Managed` CPU-copy buffer of each context's
    /// table, its context, its id and whether it was removed and kept for an open view, waiting
    /// `bound` at most in all for the locks: the map of contexts, held through the walk, so no
    /// context is let go of here, and each table's. Answers the contexts walked, those whose
    /// table was not had in time, and whether the map was not.
    ///
    /// The walk holds the decoder's state from its start to its end. Where the decoder went
    /// meanwhile, so the walk's hold is the last, the state is let go of on a thread of its own
    /// ([`TABLES_LET_GO`]), not on the walk's: that is the thread that reads a lost device's
    /// first failed command buffer, rt's completion thread among them, and a drop of the
    /// decoder's objects there that waited for a command buffer's completion would hang it. A
    /// refused thread ends the process, as the platform's threads do.
    pub(crate) fn each(
        &self,
        bound: std::time::Duration,
        f: &mut EachTableObject<'_, P>,
    ) -> (usize, Vec<u32>, bool) {
        let Some(shared) = self.0.upgrade() else {
            return (0, Vec::new(), false);
        };
        let walked = Self::each_of(&shared, bound, f);
        let_go_off_thread(shared);
        walked
    }

    /// [`Self::each`]'s walk of `shared`.
    fn each_of(
        shared: &Shared<P>,
        bound: std::time::Duration,
        f: &mut EachTableObject<'_, P>,
    ) -> (usize, Vec<u32>, bool) {
        let clock = shared.platform.clock();
        let start = clock.now_mono().as_nanos();
        let left = || {
            let spent = clock.now_mono().as_nanos().saturating_sub(start);
            bound.saturating_sub(std::time::Duration::from_nanos(spent))
        };
        let Some(contexts) = shared.contexts.try_lock_for(left()) else {
            return (0, Vec::new(), true);
        };
        let (mut walked, mut unwalked) = (0, Vec::new());
        for context in contexts.values() {
            let cid = context.id;
            let had = context.each_object(left(), &mut |id, gone, handle, cpu| {
                if let Some(cpu) = cpu {
                    f(cid, id, gone, TableObject::ManagedCopy(cpu));
                }
                let object = match handle {
                    ObjHandle::Buffer(b) => TableObject::Buffer(b),
                    ObjHandle::Texture(t) => TableObject::Texture(t),
                    ObjHandle::Heap(h) => TableObject::Heap(h),
                    _ => return,
                };
                f(cid, id, gone, object);
            });
            if had {
                walked += 1;
            } else {
                unwalked.push(cid);
            }
        }
        (walked, unwalked, false)
    }
}

/// What the decoder keeps for every context, behind locks of its own (the module doc's list).
pub(crate) struct Shared<P: Platform> {
    /// The platform whose device the decoder drives, held for the descriptor builders
    /// ([`Platform::texture_descriptor`]) some per-device creates need.
    platform: Arc<P>,
    /// Each context's state, by id, made at its first create and dropped at its close.
    contexts: Mutex<HashMap<u32, Arc<Context<P>>>>,
    /// The last drains of the contexts closed (`CONTEXT_CLOSE`), by context, while their command
    /// buffers may still run: a later drain of such a context, a release the kext posted behind
    /// its close, ends after it ([`GraphicsDecoder::drain_context`]). Taken under `contexts`'
    /// lock.
    closing: Mutex<HashMap<u32, Weak<Drain>>>,
    /// The shared blocks a holder let go of (`BLOCK_UNSHARE`), by offset, until their release:
    /// each one's drain ends once every command buffer such a holder began before its unshare has
    /// finished, and gives the release's answer ([`GraphicsDecoder::block_unshared`]).
    unshared: Mutex<HashMap<u64, Arc<Drain>>>,
    /// The blocks' releases waiting for the command buffers their contexts' queues
    /// published before them to be committed, stood in for or failed, before their drains begin
    /// ([`GraphicsDecoder::drain_context_after_published`]).
    held_releases: Mutex<Vec<HeldRelease>>,
    /// The IOSurfaces' names.
    surfaces: Mutex<SurfaceNames>,
    /// The host's hardware video, which makes the video sessions; unset where it has none.
    video: OnceLock<Arc<dyn GraphicsVideo<P>>>,
    /// The ledger of the contexts' blocks of the guest's Shared pool, which `HEAP_OVER_POOL`
    /// makes its heaps over; unset where the device offers no pool.
    pool: OnceLock<PoolLedger>,
    /// The ledger of the contexts' Private blocks, in which a pin is a range of a block only
    /// where its sender holds the block ([`GraphicsDecoder::pin_block`]); unset in the decoder's
    /// own tests, where every pin is the guest's own pick.
    private: OnceLock<PrivateBlocks>,
    /// The blocks of the objects the guest picks no place for ([`object_blocks`]), where records
    /// are kept.
    object_blocks: OnceLock<crate::pool::ObjectBlocks>,
    /// The libraries' chunks, makes and cache (`library`).
    libraries: Mutex<Libraries<P>>,
    /// Whether each object keeps what makes it again, and the creates' order ([`record`]).
    records: record::Records,
    /// The context holding each small chunk of the texture resource ids
    /// ([`RGFX_RESOURCE_ID_SMALL_CHUNK`] ids), by small chunk, as `RESOURCE_ID_SMALL_CHUNK` gave
    /// it, or `RESOURCE_ID_CHUNK` the four of its chunk, until its `CONTEXT_CLOSE`: every
    /// process's textures share the one device's ids, so a texture create's id must lie in a
    /// chunk of its own context ([`GraphicsDecoder::holds_resource_id`]).
    id_chunks: Mutex<Box<[Option<u32>]>>,
    /// The watch over command buffers that wait on events, which logs the ones that wait long
    /// (diagnostics only: [`waits`]).
    waits: waits::WaitWatch<P>,
    /// The contexts closed since the device's reset, and the resets ([`ClosedContexts`]).
    closed: ClosedContexts,
    /// Whether the device's GPU shares the CPU's memory, where a `Managed` texture is one copy
    /// over its CPU copy ([`GraphicsDecoder::set_unified_memory`]).
    unified_memory: AtomicBool,
    /// The device's `maxBufferLength`, as its info blob answers it, past which a buffer over a
    /// process's own pages is refused ([`GraphicsDecoder::set_max_buffer_length`]); 0 where none
    /// is set.
    max_buffer_length: AtomicU64,
    /// Whether the platform places a pinned buffer or heap only inside a block it knows, where
    /// the decoder counts each pin it did not keep by the kind of object ([`unkept`],
    /// [`GraphicsDecoder::set_pins_in_blocks`]).
    pins_in_blocks: AtomicBool,
    /// Whether the Mac the device imitates for its guest makes no Shared heap, where a
    /// `HEAP_CREATE` of one is refused unmade ([`GraphicsDecoder::set_refuses_shared_heaps`]).
    refuses_shared_heaps: AtomicBool,
    /// Whether the guest's driver took `MANAGED_AT_COPY`, where a `Managed` buffer's pin is its
    /// CPU copy's address, which the platform keeps, or the buffer is kept where it made it
    /// ([`GraphicsDecoder::set_managed_at_copy`]).
    managed_at_copy: AtomicBool,
    /// Whether the guest's driver took `MANAGED_PLACE`, where the host picks how each `Managed`
    /// texture is kept ([`GraphicsDecoder::set_managed_place`]).
    managed_place: AtomicBool,
    /// The views of the IOSurfaces whose blocks name their own guest pages ([`surface_pages`]),
    /// under their lock, whose long holds are logged ([`surface_pages::ViewsLock`]).
    surface_views: surface_pages::ViewsLock<P>,
    /// The device's resets so far, the views' count ([`surface_pages::SurfaceViews::resets`]):
    /// raised under the views' lock at the reset, and read without it, Acquire, at a
    /// `SURFACE_PAGES`' begin on ring 0 ([`GraphicsDecoder::begin_surface_pages`]).
    views_resets: Arc<AtomicU64>,
    /// The guest's memory map, which the views map their pages through too, set once at the
    /// device's make ([`GraphicsDecoder::set_guest_memory`]): what a `SURFACE_PAGES` takes the
    /// host pages of its runs from, on the surface worker, with no lock held
    /// ([`GraphicsDecoder::wait_copies_into`]).
    guest_memory: OnceLock<Arc<MemoryMap<P>>>,
    /// The timer of the views' cache's age, where it runs ([`GraphicsDecoder::start_views_age`]),
    /// stopped as the decoder goes.
    views_age: OnceLock<surface_pages::age::AgeStop>,
    /// The life of each block of the region a video decode's output lay in, by its offset, as the
    /// host's video devices take its memory: made at the first such decode and ended at the
    /// block's `BLOCK_RELEASE`, at the close of the last context that held it
    /// ([`GraphicsDecoder::close_tables`]) or at the device's reset ([`video`],
    /// [`GraphicsDecoder::reset`]). Its lock is taken before the region's.
    block_lives: Mutex<HashMap<u64, MemoryLife>>,
    /// When what the surface views did was last logged, or the decoder made, in the platform
    /// clock's nanoseconds ([`views_log_due`]).
    views_logged_at: AtomicU64,
    /// The `SURFACE_DOWNLOAD`s and `BLOCK_RELEASE`s answered [`SLOW_ANSWER`] or more after they
    /// were asked ([`GraphicsDecoder::timed`]; diagnostics only).
    slow_answers: Arc<AtomicU64>,
    /// The copy phase of the last of them, as its line split it ([`surface_cache::CopySplit`]).
    last_slow_copy: Arc<Mutex<Option<surface_cache::CopySplit>>>,
    /// The blocks whose `SURFACE_PAGES` is not yet carried out ([`worker::Unsettled`]).
    unsettled: Arc<worker::Unsettled>,
    /// The threads the views are made on, a block's jobs in their order ([`worker::Worker`]).
    surface_worker: Arc<worker::Worker>,
    /// The threads a pages block's view is made on after its `SURFACE_PAGES`' answer, and its
    /// block's jobs behind it, off the surface worker's
    /// ([`GraphicsDecoder::hand_off_surface_pages`]), at most [`VIEWS_WAITING`] of them waiting.
    view_worker: Arc<worker::Worker>,
    /// The threads a block's device cache is let go of on, at its release
    /// ([`Caches::release`]) or once its block is named again without one, each block's in
    /// their order: off the surface worker's, so that no `SURFACE_PAGES` waits for a thread
    /// behind them.
    let_go_worker: Arc<worker::Worker>,
    /// The threads what holds the views is let go of on: a released block's views, a buffer over a
    /// view at its destroy, the views the cache's age lets go of and a view's mapping, each
    /// block's in their order, within a bound: off the surface worker's, so that no
    /// `SURFACE_PAGES` waits for a thread behind a burst of them ([`views_let_go`]).
    views_let_go: Arc<views_let_go::ViewsLetGo>,
    /// The thread a closed context's objects and views are let go of on, its close answered
    /// after them ([`GraphicsDecoder::let_go_later`]).
    close_worker: worker::Worker,
    /// The threads video sessions are let go of on, each session's holds in their order
    /// ([`video::SessionHold`]).
    video_worker: Arc<worker::Worker>,
    /// The device caches of the blocks the kext marked cached ([`surface_cache`]).
    surface_caches: Arc<Caches<P>>,
    /// The commit order `CB_SUBMITTED` promises ([`sequencer`]).
    sequencer: Arc<Sequencer>,
    /// The contexts with a command buffer whose parts are out, which hold the contexts' other
    /// commits and range messages until its last commit ([`split`]).
    split_gate: Arc<split::SplitGate>,
    /// The queues' surface timelines, which order command buffers of different queues over the
    /// IOSurfaces they share ([`surface_order`]).
    surface_order: Mutex<surface_order::SurfaceOrder<P>>,
    /// The decodes completed ahead of their platform ends, by their outputs' blocks, which a
    /// buffer of another queue that uses one waits for ([`surface_order::CompletedAhead`]).
    completed_ahead: Arc<surface_order::CompletedAhead>,
    /// The device's resets, which end every wait for another queue's buffers
    /// ([`commit_order`]), and a walk's end's wait for its pre-pass's makes ([`prepass`]).
    commit_cancel: commit_order::Cancel,
    /// The pre-passes whose close waits for makes still running, which a reset wakes as it begins
    /// ([`prepass::Closes`]).
    prepass_closes: prepass::Closes<P>,
    /// The decoder's own queue, which signals a gone context's plain events past every value
    /// ([`GraphicsDecoder::release_events`]): made at the first such signal, unshared, so no
    /// command buffer of the guest's, nor one waiting on another's GPU queue, holds it up; `None`
    /// where the platform made none.
    release_queue: OnceLock<Option<P::CommandQueue>>,
    /// The names of the shared events other processes made events of their own from, and their
    /// holders, which each holder's values go to ([`shares`]).
    shares: Arc<shares::Shares<P>>,
    /// The storages of the textures other processes opened from a handle, their names and
    /// holders ([`shared_textures`]).
    shared_textures: shared_textures::SharedTextures<P>,
    /// The budget of the queues' lanes' extra threads ([`lane`]).
    lanes: Arc<lane::Budget>,
    /// The threads that walk chunks of a command buffer beside the rest of its walk
    /// ([`helpers`], [`split`]'s "Two threads at once").
    helpers: Arc<helpers::Helpers>,
    /// The listener the command buffers' notifications of the values they signal run on, made at
    /// the first ([`Shared::listener`]).
    listener: OnceLock<P::SharedEventListener>,
    /// The pipelines the command buffers' dispatch pre-passes handed over, by the platform's key
    /// of each, of every compute state ([`prepass::Handed`]).
    handed: prepass::Handed<P::DispatchVariant>,
    /// Called after each op of every command buffer's walk (the tests' look inside a walk).
    #[cfg(test)]
    walk_hook: Mutex<Option<WalkHook>>,
    /// The tests' own [`split::SPLIT_AFTER`], where one is set ([`GraphicsDecoder::split_after`]).
    #[cfg(test)]
    split_after: Mutex<Option<std::time::Duration>>,
    /// The parts the walks committed before their buffers' last (for the benches).
    #[cfg(test)]
    parts_cut: std::sync::atomic::AtomicU64,
    /// The tests' own least op bytes of a command buffer dealt to two threads at once, where one
    /// is set ([`GraphicsDecoder::deal_min_bytes`]).
    #[cfg(test)]
    deal_min_bytes: Mutex<Option<usize>>,
    /// The tests' own least op bytes of a chunk dealt to a thread, where one is set
    /// ([`GraphicsDecoder::deal_chunk_bytes`]).
    #[cfg(test)]
    deal_chunk_bytes: Mutex<Option<usize>>,
    /// The walks cut and deal their buffers as though nothing their queue committed were
    /// incomplete (for the tests of the cuts themselves: [`GraphicsDecoder::set_cut_behind_work`]).
    #[cfg(test)]
    cut_behind_work: AtomicBool,
    /// The walks pace their parts on any thread, not only on their queue's lane's (for the tests
    /// and the benches, which walk on the thread that decodes: [`GraphicsDecoder::set_pace_anywhere`]).
    #[cfg(test)]
    pace_anywhere: AtomicBool,
    /// A walk dealt to two threads waits for a helper to start its chunks before it walks its
    /// own (for the tests: [`GraphicsDecoder::set_helper_first`]).
    #[cfg(test)]
    helper_first: AtomicBool,
    /// The command buffers' walks begun, each once a buffer, however many threads walk it (for
    /// the tests).
    #[cfg(test)]
    walks_begun: std::sync::atomic::AtomicU64,
    /// The helpers' chunks a dealt walk waited for at their commit, counted as each wait starts
    /// (for the tests).
    #[cfg(test)]
    deal_waits: std::sync::atomic::AtomicU64,
    /// The looks of the video ops' waits for the host's work on a cache, one after each slice of
    /// a wait the work did not end in, as the wait asks whether to go on (for the tests).
    #[cfg(test)]
    cache_wait_looks: std::sync::atomic::AtomicU64,
    /// The looks of the walks' waits after a cut while their parts run too far ahead of the GPU
    /// that went on waiting, one before each slice of a wait (for the tests).
    #[cfg(test)]
    pace_waits: std::sync::atomic::AtomicU64,
    /// The device's BAR 2 region: the host memory the over-host-memory buffers
    /// and heaps are placed over. Held so it stays mapped while the decoder's
    /// objects live; declared last so the contexts drop before it (a buffer
    /// also keeps its own clone alive in its no-copy deallocator).
    region: Arc<Region>,
}

impl<P: Platform> super::copy_counts::Source for Shared<P> {
    /// The device caches' figures so far, under their lock.
    fn caches(&self) -> super::copy_counts::CacheFigures {
        let c = self.surface_caches.lock().counts();
        super::copy_counts::CacheFigures {
            made: c.made,
            fills: c.fills,
            filled_bytes: c.filled_bytes,
            downloads: c.downloads,
            downloaded_bytes: c.downloaded_bytes,
        }
    }
}

impl<P: Platform> super::summary::kept::Source for Shared<P> {
    /// The contexts' tables, each had within [`super::summary::kept::BOUND`] (one not had is
    /// counted and left out), under the map of contexts' lock had within it too, held through
    /// them so no context is let go of here, as [`TableWalk::each`] holds it; then the caches and
    /// the pages' views, each under its own lock, one after another.
    fn kept(&self) -> super::summary::kept::Kept {
        let bound = super::summary::kept::BOUND;
        let mut kept = super::summary::kept::Kept::default();
        match self.contexts.try_lock_for(bound) {
            Some(contexts) => {
                for context in contexts.values() {
                    match context.counts(bound) {
                        Some(counts) => {
                            kept.contexts += 1;
                            kept.tables.sum(&counts);
                        }
                        None => kept.unread += 1,
                    }
                }
            }
            None => kept.unread += 1,
        }
        kept.caches = self.surface_caches.lock().live();
        kept.views = self.surface_views.lock().live();
        kept
    }
}

impl<P: Platform> Shared<P> {
    /// [`GraphicsDecoder::drain_context`].
    fn drain_context(&self, context: u32, closed: bool, answer: DrainAnswer) -> Arc<Drain> {
        let (drain, closing) = {
            let mut contexts = self.contexts.lock();
            if closed {
                let state = contexts.remove(&context);
                let drain: Arc<Drain> = state
                    .map(|state| std::mem::take(&mut *state.drain.lock()))
                    .unwrap_or_default();
                // Under the states' lock, so no state is made for it after this.
                self.closed.close(context);
                let mut closing = self.closing.lock();
                closing.retain(|_, d| d.strong_count() > 0);
                closing.insert(context, Arc::downgrade(&drain));
                (drain, None)
            } else {
                let drain = match contexts.get(&context) {
                    Some(state) => {
                        let mut current = state.drain.lock();
                        let next = Arc::new(Drain::default());
                        *current.later.lock() = Some(Arc::clone(&next));
                        std::mem::replace(&mut *current, next)
                    }
                    None => Arc::default(),
                };
                (drain, self.closing.lock().get(&context).cloned())
            }
        };
        let answer = match closing {
            // At the drain's end: where the close's drain has not ended, its end gives it.
            Some(closing) => Box::new(move || match closing.upgrade() {
                Some(close) => close.answers.lock().push(answer),
                None => answer(),
            }),
            None => answer,
        };
        drain.answers.lock().push(answer);
        drain
    }

    /// Begins the drain of each block's release whose wait for its context's published
    /// command buffers is over ([`GraphicsDecoder::drain_context_after_published`]): each buffer
    /// committed, stood in for or failed, or its queue ended. Called where a queue's commit mark
    /// rises while a wait counts on it, where a queue ends, and as a wait is listed; the drains
    /// are begun with no lock of the waits held.
    pub(crate) fn settle_held_releases(&self) {
        let ready: Vec<DrainAnswer> = {
            let mut waits = self.held_releases.lock();
            let mut ready = Vec::new();
            waits.retain_mut(|w| {
                w.pending.retain(|p| !p.committed() && !p.ended());
                if !w.pending.is_empty() {
                    return true;
                }
                ready.extend(w.then.take());
                false
            });
            ready
        };
        for then in ready {
            then();
        }
    }

    /// The device's reset: the blocks' releases still waiting go, as the closed contexts'
    /// and the unshared blocks' drains do, their answers owed to no one; each is given, to a
    /// poster the reset made stale, once the release's other holders let go of it.
    fn reset_held_releases(&self) {
        let held = std::mem::take(&mut *self.held_releases.lock());
        drop(held);
    }

    /// The device's one listener, which the notifications of the values command buffers signal
    /// their shared events to run on, one after another (`cmdbuf.rs`, `Signals`), made at the
    /// first: Metal's runs them on its dispatch queue, the Vulkan platform's on the thread of the
    /// process's one runtime listener.
    pub(crate) fn listener(&self) -> &P::SharedEventListener {
        self.listener
            .get_or_init(|| self.platform.new_shared_event_listener())
    }

    /// Whether GPU work may be writing the guest's pages `runs` lie in through a pages block's
    /// import: a context that holds one with a page among them ([`SurfaceViews::importers`]) has a
    /// command buffer committed and not completed on a queue of its own. What a buffer over the
    /// block names in its shaders is not known, so any work of the context's counts. Each lock is
    /// taken alone, and the runs are looked through only where such a context has work out.
    ///
    /// [`SurfaceViews::importers`]: surface_pages::SurfaceViews::importers
    fn may_be_written(&self, runs: &[(u64, u64)]) -> bool {
        let mut busy = self.surface_views.lock().importers(None);
        busy.retain(|&context| self.has_work_out(context));
        if busy.is_empty() {
            return false;
        }
        let pages = surface_pages::PagesOf::runs(runs);
        let over = self.surface_views.lock().importers(Some(&pages));
        over.iter().any(|context| busy.contains(context))
    }

    /// Whether a live queue of context `context` has a command buffer committed and not completed
    /// ([`tables::QueueCounts::out`]).
    fn has_work_out(&self, context: u32) -> bool {
        let queues = self.surface_order.lock().queues_of(context);
        let state = self.contexts.lock().get(&context).cloned();
        let Some(state) = state else {
            return false;
        };
        queues.into_iter().any(|queue| {
            let out = state.with_live(queue, |entry| {
                (entry.queue.as_ref()).is_some_and(|q| q.out.load(Ordering::Acquire) > 0)
            });
            out == Some(true)
        })
    }

    /// What of the guest's work is in flight as context `context`'s release is answered
    /// ([`crate::trail::InFlight`]): the holds on every other context's current drain but its
    /// state's own (each command buffer begun since its last drain began, and its earlier drains,
    /// which their buffers hold, through the one each holds of the next, [`Drain`]), and on each
    /// other closed context's last drain (`closing`); and `context`'s queues with a
    /// command buffer posted and not yet committed ([`GraphicsDecoder::uncommitted`]). Once a
    /// release, and nothing per command buffer: the states' lock, each drain's lock under it in
    /// turn and the closed contexts' under it, then the surface order's alone.
    fn in_flight(&self, context: u32) -> crate::trail::InFlight {
        use reims_vgpu_vulkan::core::num::ToU64 as _;

        let others = {
            let contexts = self.contexts.lock();
            let open: usize = (contexts.iter())
                .filter(|&(&id, _)| id != context)
                .map(|(_, state)| Arc::strong_count(&state.drain.lock()).saturating_sub(1))
                .sum();
            let closed: usize = (self.closing.lock().iter())
                .filter(|&(&id, _)| id != context)
                .map(|(_, drain)| drain.strong_count())
                .sum();
            open.saturating_add(closed)
        };
        let uncommitted = self.surface_order.lock().uncommitted(context);
        crate::trail::InFlight {
            others: others.to_u64(),
            uncommitted: uncommitted.len().to_u64(),
        }
    }
}

/// The decoder's state, shared by the threads that carry out messages, each on a decoder of its
/// own ([`Self::sender`]).
#[derive(Clone)]
pub(crate) struct Decoders<P: Platform>(Arc<Shared<P>>);

impl<P: Platform> Decoders<P> {
    /// The helpers' chunks the dealt walks waited for at their commit so far, counted as each
    /// wait starts (for the tests): read from any thread, a walk hook's among them.
    #[cfg(test)]
    pub(crate) fn deal_waits(&self) -> u64 {
        (self.0.deal_waits).load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The looks of the video ops' waits for the host's work on a cache so far, one after each
    /// slice the work did not end in (for the tests): a wait is under way once it rises.
    #[cfg(test)]
    pub(crate) fn cache_wait_looks(&self) -> u64 {
        (self.0.cache_wait_looks).load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The looks of the walks' waits after a cut that went on waiting so far (for the tests): a
    /// walk waits for its parts once it rises.
    #[cfg(test)]
    pub(crate) fn pace_waits(&self) -> u64 {
        (self.0.pace_waits).load(std::sync::atomic::Ordering::SeqCst)
    }

    /// A decoder for a message from `context` (`None`: what is no context's), its records going
    /// to `sinks`.
    pub(crate) fn sender(&self, context: Option<u32>, sinks: Sinks) -> GraphicsDecoder<P> {
        GraphicsDecoder::on(Arc::clone(&self.0), context, sinks)
    }

    /// A reset of the device is under way: every wait for another queue's buffers ends, and none
    /// waits until [`Self::reset_done`], so none holds up the reset, which waits for the work begun
    /// before it ([`commit_order`]), the commit order's waits for the buffers answered
    /// `CB_SUBMITTED` and for range messages among them ([`sequencer`]); and so does a walk's
    /// end's wait for its pre-pass's makes still running ([`prepass`], "Not across a reset").
    /// The control thread's reset and the host's settle each tell of one, and they nest: waits
    /// wait again once each has told of its end.
    pub(crate) fn resetting(&self) {
        self.0.commit_cancel.begin();
        self.0.sequencer.wake();
        self.0.prepass_closes.cut();
    }

    /// How many walks' ends wait for their pre-passes' makes still running (for the tests).
    #[cfg(test)]
    pub(crate) fn prepass_closes_waiting(&self) -> usize {
        self.0.prepass_closes.waiting_now()
    }

    /// The reset [`Self::resetting`] told of is done.
    pub(crate) fn reset_done(&self) {
        self.0.commit_cancel.end();
    }

    /// Runs `f` with the decoder's contexts' lock held (for the tests).
    #[cfg(test)]
    pub(crate) fn with_contexts_held<R>(&self, f: impl FnOnce() -> R) -> R {
        let _held = self.0.contexts.lock();
        f()
    }
}

/// The IOSurfaces' names: the textures over each one's plane 0, and where each copy keeps its
/// writers.
#[derive(Default)]
struct SurfaceNames {
    /// The textures over each IOSurface's plane 0, by the surface's global id:
    /// every `TEXTURE_FROM_IOSURFACE` naming the surface whose texture the table
    /// holds, in the order made, so a destroy of one leaves the others (another
    /// process's, or an older one's) to name the surface. A present names its
    /// surface by that id and shows the latest.
    by_surface: HashMap<u32, Vec<u64>>,
    /// The surface each of those textures names, by the texture's id: a texture's destroy, of
    /// any texture, finds here whether it named one.
    named: HashMap<u64, u32>,
    /// Where in the region each of those textures' copy keeps its
    /// [`RgfxSurfaceWriters`], by the texture's id, where its message gave one.
    writers: HashMap<u64, u64>,
}

impl SurfaceNames {
    /// Texture `obj_id`, which names no surface ([`Self::forget`]), names IOSurface
    /// `iosurface_id` from now, the latest of its textures, its copy's writers at `writers` in
    /// the region where its message gave them.
    fn name(&mut self, obj_id: u64, iosurface_id: u32, writers: Option<u64>) {
        self.by_surface
            .entry(iosurface_id)
            .or_default()
            .push(obj_id);
        self.named.insert(obj_id, iosurface_id);
        if let Some(at) = writers {
            self.writers.insert(obj_id, at);
        }
    }

    /// Texture `obj_id` names no surface from now.
    fn forget(&mut self, obj_id: u64) {
        let Some(surface) = self.named.remove(&obj_id) else {
            return;
        };
        self.writers.remove(&obj_id);
        if let Some(textures) = self.by_surface.get_mut(&surface) {
            textures.retain(|t| *t != obj_id);
            if textures.is_empty() {
                self.by_surface.remove(&surface);
            }
        }
    }
}

/// The views of guest RAM a decoder's shared state makes, as VideoToolbox's paravirtual decoders
/// take them ([`GraphicsDecoder::lent_views`]): a surface the guest lent, mapped whole.
pub(crate) struct LentViews<P: Platform> {
    shared: Arc<Shared<P>>,
    platform: Arc<P>,
}

impl<P: Platform> Clone for LentViews<P> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            platform: Arc::clone(&self.platform),
        }
    }
}

impl<P: Platform> LentViews<P> {
    /// A view of the surface of `length` bytes in the guest RAM runs `runs`
    /// ([`surface_pages::SurfaceViews::lent_view`]); `Err` says why not.
    pub(crate) fn view(&self, runs: &[(u64, u64)], length: u64) -> Result<LentView, String> {
        let view = surface_pages::SurfaceViews::lent_view(
            &self.shared.surface_views,
            &*self.platform,
            runs,
            length,
        )
        .map_err(|why| format!("no view of its pages: {why:?}"))?;
        let memory = view.memory().ok_or("a view of no bytes")?;
        Ok(LentView {
            memory,
            _view: Box::new(view),
        })
    }

    /// A Shared buffer of `device`'s over `view`'s pages, the surface's first byte its first,
    /// for the device's GPU to read them in place ([`surface_pages::buffer_over`]): it holds the
    /// view's mapping until the platform frees it. `Err` says why not: a refusal of the
    /// platform's is not raised.
    pub(crate) fn buffer_over(
        &self,
        device: &P::Device,
        view: &LentView,
    ) -> Result<P::Buffer, String> {
        let surface = view
            ._view
            .downcast_ref::<Arc<surface_pages::SurfaceView<P>>>();
        let surface = surface.ok_or("a view of another platform's")?;
        let made = refusals::refusing(|| {
            surface_pages::buffer_over(device, surface, 0, surface.length(), 0, None)
        });
        match made {
            Ok(Ok(Some(buffer))) => Ok(buffer),
            Ok(Ok(None)) => Err("the device makes no buffer over its pages".to_owned()),
            Ok(Err(raise)) => Err(format!("the device's buffer over its pages: {raise:?}")),
            Err(refusal) => Err(format!("the device's buffer over its pages: {refusal}")),
        }
    }
}

/// A view of a surface the guest lent ([`LentViews::view`]): its memory, whose identity lives as
/// long as this does, so what a device of the host's video makes of it (an import) is kept until
/// this goes.
pub(crate) struct LentView {
    memory: Arc<dyn DeviceMemory>,
    _view: Box<dyn std::any::Any + Send + Sync>,
}

impl LentView {
    /// The view's memory, the surface's first byte its first.
    pub(crate) fn memory(&self) -> &Arc<dyn DeviceMemory> {
        &self.memory
    }
}

/// The stage-3 decoder: a handle on the device's [`Shared`] state through which one message is
/// carried out, with the message's sender and the sinks its records go to. It holds what the
/// message named (its views of its contexts' tables, [`tables::View`]) until it drops, or until
/// a new message begins on it ([`Self::decode`]) or it ends ([`Self::end_message`]), and a command
/// buffer's place in the commit order ([`sequencer`]).
pub struct GraphicsDecoder<P: Platform> {
    shared: Arc<Shared<P>>,
    /// The platform, as [`Shared`]'s.
    platform: Arc<P>,
    /// The region, as [`Shared`]'s.
    region: Arc<Region>,
    /// The device caches, as [`Shared`]'s.
    surface_caches: Arc<Caches<P>>,
    /// Where the message's records go.
    sinks: Sinks,
    /// The context (the process) of the message being carried out, whose objects alone it may
    /// name ([`Self::named`]); `None` names any (the decoder's own tests).
    context: Option<u32>,
    /// Whether the message makes an object again as a snapshot loads
    /// ([`Self::making_again`]).
    making_again: bool,
    /// The message's views of the tables it named objects in, one a context.
    views: RefCell<Vec<View<P>>>,
    /// The commit order's mark at the command buffer's begin ([`Sequencer::mark`]).
    mark: Cell<Option<u64>>,
    /// The range messages of its context that came before the command buffer's begin, which it is
    /// committed after, where any was still to be carried out then ([`Sequencer::ranges_asked`]);
    /// `None` until its begin.
    ranges: Cell<Option<Option<u64>>>,
    /// The command buffer's ticket in the commit order, where it was answered at its take; given
    /// back with the handle, after its commit or its stand-in's.
    ticket: RefCell<Option<Ticket>>,
    /// The command buffer, where it owes its `CB_SCHEDULED`, which a thread that waits for it or
    /// for one behind it to be scheduled may ask for ([`cmdbuf::Askable`]), from its begin to its
    /// commit, or the handle's end.
    asked: RefCell<Option<Arc<cmdbuf::Askable>>>,
    /// The command buffer's turn in its queue's lane ([`lane`]), from its begin; it passes with
    /// the handle, once the buffer's commit, stand-in or failure is done.
    turn: RefCell<Option<Turn>>,
    /// The command buffer's `CB_SUBMITTED` was posted on a doorbell's thread before its begin
    /// ([`cmdbuf::Answered`]).
    posted_at_doorbell: Cell<bool>,
    /// The queue of the command buffer being walked, from its begin; 0 between messages: what
    /// the host's video's waits on the CPU tell apart from the other queues
    /// ([`Self::wait_for_cache`]).
    walk_queue: Cell<u64>,
    /// Whether the command buffer being begun or walked holds a video op, from its begin's parse;
    /// false between messages: what its queue's prepared mark takes ([`Self::note_prepared`]).
    walks_video: Cell<bool>,
    /// The uses of device caches counted when the command buffer being walked was begun
    /// ([`surface_cache::Begin::counted`]), from its walk's start; `u64::MAX` between messages:
    /// the host's video's waits on the CPU wait for no copy of a cache asked after it
    /// ([`Self::wait_for_cache`]).
    walk_counted: Cell<u64>,
    /// The blocks whose pages the command buffer being walked reads in its encodes, their caches'
    /// fills not made at its begin ([`surface_cache::Uses::pages_read`]), from its walk's start;
    /// empty between messages ([`Self::plane_from_pages`]).
    walk_pages: RefCell<Vec<u64>>,
    /// Its `CB_SCHEDULED` was posted there too.
    scheduled_at_doorbell: Cell<bool>,
    /// The drain of the message's context, taken at its command buffer's begin
    /// ([`Self::command_buffer_drain`]).
    drain: RefCell<Option<Arc<Drain>>>,
    /// The waits its command buffer makes for buffers of other queues, taken at its begin, for
    /// the work the host starts off it ([`Self::wait_for_order_on_cpu`]).
    order_waits: RefCell<Vec<surface_order::OrderWait<P>>>,
    /// The queues of its process its command buffer is committed after, each with the seqno its
    /// `COMMIT_ORDER` named, taken at its begin ([`commit_order`]).
    commit_after: RefCell<Vec<(Arc<surface_order::Marks>, u64)>>,
    /// Its command buffer's queue's marks and its seqno, from its begin: the queue's begun mark
    /// rises to the seqno once it takes its place among the tickets, and its commit mark as the
    /// message ends, before its turn passes ([`commit_order`]).
    committed: RefCell<Option<(Arc<surface_order::Marks>, u64)>>,
    /// The entries the message found last ([`Recent`]).
    recent: Recent<P>,
    /// What the message leaves for the record of what it makes ([`record`]).
    recording: record::Recording<P>,
    /// The uses of textures over laid-out device caches or their wide homes by the encoder its
    /// command buffer's walk is in ([`Self::note_laid`]), and the blocks the walk saw written so
    /// far ([`Self::reconcile_laid`]).
    laid_uses: RefCell<Vec<LaidUse>>,
    laid_written: RefCell<Vec<u64>>,
    /// In the per-shape form, the shapes the command buffer's walk saw written so far, each by
    /// its block and once, each held until the buffer's finish marks it dirty
    /// ([`Self::note_shape`]).
    shapes_written: RefCell<Vec<(u64, surface_cache::shapes::ShapeRef)>>,
    /// The shapes, each by its block and id, whose views the command buffer being walked named so
    /// far, written or not, each once ([`Self::note_shape`], [`Self::note_slot_shape`]): a write
    /// the walk did not see is not taken as one of these, whose access the walk judged
    /// ([`surface_cache::SurfaceCaches::unseen_writes`]).
    shapes_named: RefCell<Vec<(u64, u64)>>,
    /// The blocks whose device caches' buffers the command buffer's walk named an object over
    /// itself so far, each once ([`Self::note_over_cache`]).
    over_caches: RefCell<Vec<u64>>,
    /// How the command buffer fails at its commit for what the host did for it in the walk so
    /// far ([`Failure`]): with `MTLCommandBufferErrorOutOfMemory` where the platform refused a
    /// device cache's buffer its memory at a use the walk made ([`Self::require_buffer`],
    /// [`Self::reconcile_shapes`]; the cache's module doc, "Deferred memory"), the op that used
    /// it dropped, as Metal's fails where a resource it uses could not be made resident; with
    /// `MTLCommandBufferErrorInternal` where it refused a command the host added for itself, a
    /// copy between the caches or a writers' fence update (the cache's module doc, "Refused
    /// copies"). For one not carried out, how its stand-in fails it ([`Self::stand_in_or_wait`]).
    failed: Cell<Failure>,
    /// What the command buffer's walk so far named of objects whose posted create the host
    /// refused ([`refused`]): the cause its completion tells the guest
    /// ([`Self::note_refused_named`]), memory's over any other's. Unlike [`Self::failed`], it
    /// fails nothing of the platform's: the buffer's work, signals and staged copies all run as
    /// they would, and only its completion's status and error change.
    told: Cell<Option<refused::Cause>>,
    /// In the per-shape form, the shapes the encoder being walked may write, each by its block
    /// and once, in the order the walk last noted them ([`Self::note_shape`]): at the encoder's
    /// end each other shape of their planes takes their write ([`Self::reconcile_shapes`]).
    encoder_shapes: RefCell<Vec<(u64, surface_cache::shapes::ShapeRef)>>,
    /// In the per-shape form, the bytes of device caches' buffers, each by its block and once,
    /// that the encoder being walked may write through textures over the buffers themselves
    /// ([`Self::note_unshaped`]): at the encoder's end the shapes over them take the write
    /// ([`Self::reconcile_shapes`]).
    encoder_unshaped: RefCell<Vec<(u64, std::ops::Range<u64>)>>,
    /// In the per-shape form, the views of shapes' images bound at slots of the encoder being
    /// walked that their usage lets a shader write, each by its slot, while no pipeline bound
    /// with them may write the slot ([`Self::note_slot_shape`]); and the pipeline the encoder
    /// has bound, 0 for none ([`Self::pipeline_bound`]).
    slot_shapes: RefCell<Vec<(refused::Stage, u64, surface_cache::shapes::ShapeUse)>>,
    slot_pipeline: Cell<u64>,
    /// The encoder being walked is a blit encoder, which writes only the destinations its ops
    /// name ([`Self::texture_written`]), whatever its textures' usage.
    laid_blit: Cell<bool>,
    /// The names of the work of the command buffer the message walks, from its begin, which a
    /// lost device gives where it loses it in flight ([`WorkNames`]); none on a twin, whose
    /// walk's chunks the message's walk notes in their order.
    work_names: RefCell<Option<Arc<WorkNames>>>,
    /// The first compute and the first render pipeline state the walk set, 0 for none, since its
    /// begin or, in a dealt walk, its chunk's start ([`Self::pipeline_set`]).
    firsts: Cell<(u64, u64)>,
    /// The shapes of its command buffer's pre-pass that no compile thread took, which the walk
    /// makes at its first dispatch ([`prepass`], "The walk makes the rest").
    untaken: RefCell<Option<prepass::Untaken<P>>>,
    /// The work of its command buffer's video ops that their sessions took, in stream order, from
    /// the moment each session answered its value ([`video::HandOff`]): what a stand-in for the
    /// buffer, where its walk faulted after them, waits for at their places
    /// ([`Self::stand_in_for_failed`]), and the failure's post where none is made
    /// ([`Self::wait_for_hand_offs`]).
    handed_off: RefCell<Vec<video::HandOff<P>>>,
    /// How many of its command buffer's event ops (`WAIT_EVENT`, `SIGNAL_EVENT`) its walk has
    /// passed: where each hand-off lies among them ([`video::HandOff::events_before`]).
    events_walked: Cell<usize>,
}

/// The slice of a wait for a lock within the time `within` answers left ([`taken_within`]).
const TAKEN_WITHIN_SLICE: std::time::Duration = std::time::Duration::from_millis(10);

/// A lock `take` takes, waiting for it at most the time it is given, asked again a slice of
/// [`TAKEN_WITHIN_SLICE`] at most at a time until `within`, read on the platform's clock, answers
/// none left: `None` where it was not taken by then. The reset's settle takes its locks so, within
/// its bound (`GraphicsControl::settle_for_reset`).
pub(crate) fn taken_within<T>(
    within: &dyn Fn() -> std::time::Duration,
    mut take: impl FnMut(std::time::Duration) -> Option<T>,
) -> Option<T> {
    loop {
        let left = within();
        if let Some(taken) = take(left.min(TAKEN_WITHIN_SLICE)) {
            return Some(taken);
        }
        if left.is_zero() {
            return None;
        }
    }
}

impl<P: Platform> Drop for GraphicsDecoder<P> {
    /// As [`GraphicsDecoder::end_message`] does: a ticket an ask of its command buffer's
    /// `CB_SCHEDULED` took is given back ([`cmdbuf::Askable`]), and its queue's commit mark rises
    /// before its turn passes, which a lane's job takes out of the handle first and lets go of
    /// after ([`commit_order`]).
    fn drop(&mut self) {
        self.end_ask(false);
        self.note_committed();
    }
}

/// How many entries [`Recent`] keeps.
const RECENT: usize = 8;

/// The entries a message found last, each by its id, at a slot its id picks: a lookup of an id
/// the message found before finds its entry here, with no look into its view's map. A draw's
/// binds name the same few objects again and again (each of `draws.10k`'s 10,000 draws binds its
/// upload chunk, 256 draws a chunk), and the view's lookup was most of what naming one cost.
/// What it keeps is what the view answered, which it answers again until the message makes or
/// removes that id itself ([`GraphicsDecoder::saw`]) or ends ([`GraphicsDecoder::end_message`]),
/// which empty it; the context it may name is the message's, fixed until it ends.
struct Recent<P: Platform>([RecentSlot<P>; RECENT]);

/// A slot of [`Recent`]: an id and the entry found for it.
type RecentSlot<P> = Cell<Option<(u64, NonNull<Entry<P>>)>>;

// SAFETY: as a view's ([`View`]), which lends the entries it points to: used on one thread at a
// time (it is not `Sync`); moved to another, it moves its pointers, to entries that are
// `Send + Sync`.
unsafe impl<P: Platform> Send for Recent<P> where Entry<P>: Send + Sync {}

impl<P: Platform> Recent<P> {
    fn new() -> Recent<P> {
        Recent(std::array::from_fn(|_| Cell::new(None)))
    }

    /// `obj_id`'s slot.
    fn slot(&self, obj_id: u64) -> &RecentSlot<P> {
        &self.0[obj_id as usize % RECENT]
    }

    /// The entry the message found last for `obj_id`, where it is kept.
    fn get(&self, obj_id: u64) -> Option<NonNull<Entry<P>>> {
        self.slot(obj_id)
            .get()
            .and_then(|(id, at)| (id == obj_id).then_some(at))
    }

    /// Keeps `at`, the entry the message found for `obj_id`.
    fn put(&self, obj_id: u64, at: NonNull<Entry<P>>) {
        self.slot(obj_id).set(Some((obj_id, at)));
    }

    /// Keeps nothing.
    fn clear(&self) {
        for slot in &self.0 {
            slot.set(None);
        }
    }
}

/// What the tests call after each op of a command buffer's walk, with its index, but for the
/// render ops, which run inside their encoder's runs
/// ([`reims_vgpu_vulkan::core::platform::render::RenderEncoder::encoding`]) and are not counted.
#[cfg(test)]
pub(crate) type WalkHook = Arc<dyn Fn(usize) + Send + Sync>;

impl<P: Platform> GraphicsDecoder<P> {
    /// The decoder's tables, held weakly, for the walk at its device's loss
    /// (`super::fault_walk`).
    pub(crate) fn table_walk(&self) -> TableWalk<P> {
        TableWalk(Arc::downgrade(&self.shared))
    }

    /// The read, at the answer of context `context`'s release, of what was in flight then
    /// ([`InFlightRead`]).
    pub(crate) fn in_flight_read(&self, context: u32) -> InFlightRead<P> {
        InFlightRead {
            shared: Arc::downgrade(&self.shared),
            context,
        }
    }

    /// A new decoder for `platform` over its `region`, with no objects. The first one made turns
    /// on the contexts' counts where the log names their target ([`work`]), the host's summary
    /// where the log names its ([`super::summary`]), the trip's line where the log names its
    /// ([`super::trip`]), the command buffers' stamps where the log names theirs
    /// ([`super::cb_times`]), and the line of the copies so far where the log names its
    /// ([`super::copy_counts`]).
    pub fn new(platform: Arc<P>, region: Arc<Region>) -> Self {
        let bound = (views_let_go::MOST_WAITING, views_let_go::MOST_BYTES);
        Self::with_views_let_go_bound(platform, region, bound)
    }

    /// [`Self::new`], its views' let-go worker bounded at `most_jobs` jobs and `most_bytes` of
    /// views held, the cache's age's pieces an eighth of that (`views_let_go`, "The age's
    /// pieces"): [`Self::new`]'s [`views_let_go::MOST_WAITING`] and
    /// [`views_let_go::MOST_BYTES`], or a test's smaller bound.
    pub(crate) fn with_views_let_go_bound(
        platform: Arc<P>,
        region: Arc<Region>,
        (most_jobs, most_bytes): (usize, u64),
    ) -> Self {
        work::start(&platform);
        super::summary::start(&platform);
        super::trip::start(&platform);
        super::cb_times::start(&platform);
        super::copy_counts::start(&platform);
        let made_at = platform.clock().now_mono();
        // The views' reset count, which ring 0 reads without the views' lock.
        let views_resets = Arc::new(AtomicU64::new(0));
        let views_now: surface_cache::Now = {
            let platform = Arc::clone(&platform);
            Arc::new(move || platform.clock().now_mono())
        };
        let let_go_views =
            views_let_go::ViewsLetGo::bounded(most_jobs, most_bytes, Arc::clone(&views_now));
        let lanes = lane::Budget::of_host(platform.threads().handle());
        let helpers = helpers::Helpers::new(Some(platform.threads().handle()));
        let shared = Arc::new(Shared {
            waits: waits::WaitWatch::new(Arc::clone(&platform)),
            platform,
            contexts: Mutex::new(HashMap::new()),
            closing: Mutex::default(),
            unshared: Mutex::default(),
            held_releases: Mutex::default(),
            surfaces: Mutex::default(),
            video: OnceLock::new(),
            pool: OnceLock::new(),
            private: OnceLock::new(),
            object_blocks: OnceLock::new(),
            listener: OnceLock::new(),
            libraries: Mutex::new(Libraries::new()),
            records: record::Records::default(),
            id_chunks: Mutex::new(
                vec![None; RGFX_RESOURCE_ID_SMALL_CHUNKS as usize].into_boxed_slice(),
            ),
            closed: ClosedContexts::default(),
            unified_memory: AtomicBool::new(false),
            max_buffer_length: AtomicU64::new(0),
            pins_in_blocks: AtomicBool::new(false),
            refuses_shared_heaps: AtomicBool::new(false),
            managed_at_copy: AtomicBool::new(false),
            managed_place: AtomicBool::new(false),
            surface_views: surface_pages::ViewsLock::new(
                surface_pages::SurfaceViews::new(
                    None,
                    None,
                    Arc::clone(&views_resets),
                    Arc::clone(&views_now),
                ),
                views_now,
            ),
            views_resets,
            guest_memory: OnceLock::new(),
            views_age: OnceLock::new(),
            block_lives: Mutex::new(HashMap::new()),
            views_logged_at: AtomicU64::new(made_at.as_nanos()),
            slow_answers: Arc::default(),
            last_slow_copy: Arc::default(),
            unsettled: Arc::default(),
            surface_worker: Arc::new(worker::Worker::new("reims-vgpu.graphics-surfaces")),
            view_worker: Arc::new(worker::Worker::bounded(
                "reims-vgpu.graphics-views",
                VIEWS_WAITING,
            )),
            let_go_worker: Arc::new(worker::Worker::new("reims-vgpu.graphics-let-go")),
            views_let_go: Arc::new(let_go_views),
            close_worker: worker::Worker::new("reims-vgpu.graphics-closes"),
            video_worker: Arc::new(worker::Worker::new("reims-vgpu.graphics-video")),
            surface_caches: Arc::new(Caches::new()),
            sequencer: Arc::default(),
            split_gate: Arc::default(),
            surface_order: Mutex::new(surface_order::SurfaceOrder::new()),
            completed_ahead: Arc::default(),
            commit_cancel: commit_order::Cancel::default(),
            prepass_closes: prepass::Closes::default(),
            release_queue: OnceLock::new(),
            shares: Arc::default(),
            shared_textures: shared_textures::SharedTextures::default(),
            lanes,
            helpers,
            handed: prepass::Handed::default(),
            #[cfg(test)]
            walk_hook: Mutex::new(None),
            #[cfg(test)]
            split_after: Mutex::new(None),
            #[cfg(test)]
            parts_cut: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            deal_min_bytes: Mutex::new(None),
            #[cfg(test)]
            deal_chunk_bytes: Mutex::new(None),
            #[cfg(test)]
            cut_behind_work: AtomicBool::new(false),
            #[cfg(test)]
            pace_anywhere: AtomicBool::new(false),
            #[cfg(test)]
            helper_first: AtomicBool::new(false),
            #[cfg(test)]
            walks_begun: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            deal_waits: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            cache_wait_looks: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            pace_waits: std::sync::atomic::AtomicU64::new(0),
            region,
        });
        // What the decoder holds, in the host's summary where it is on (`summary::kept`).
        let source: Arc<dyn super::summary::kept::Source> = Arc::clone(&shared) as _;
        super::summary::kept::watch(Arc::downgrade(&source));
        // Its device caches, in the line of the copies so far where it is on (`copy_counts`).
        let source: Arc<dyn super::copy_counts::Source> = Arc::clone(&shared) as _;
        super::copy_counts::watch(Arc::downgrade(&source));
        GraphicsDecoder::on(shared, None, Sinks::default())
    }

    /// Another handle on the decoder's state, for a message of any context's with no records'
    /// sinks: a test's second thread of the host's.
    #[cfg(test)]
    pub(crate) fn sibling(&self) -> Self {
        GraphicsDecoder::on(Arc::clone(&self.shared), None, Sinks::default())
    }

    /// A handle on `shared` for a message of `context`'s, its records going to `sinks`.
    fn on(shared: Arc<Shared<P>>, context: Option<u32>, sinks: Sinks) -> Self {
        GraphicsDecoder {
            platform: Arc::clone(&shared.platform),
            region: Arc::clone(&shared.region),
            surface_caches: Arc::clone(&shared.surface_caches),
            shared,
            sinks,
            context,
            making_again: false,
            views: RefCell::new(Vec::new()),
            mark: Cell::new(None),
            ranges: Cell::new(None),
            ticket: RefCell::new(None),
            asked: RefCell::new(None),
            turn: RefCell::new(None),
            posted_at_doorbell: Cell::new(false),
            walk_queue: Cell::new(0),
            walks_video: Cell::new(false),
            walk_counted: Cell::new(u64::MAX),
            walk_pages: RefCell::new(Vec::new()),
            scheduled_at_doorbell: Cell::new(false),
            drain: RefCell::new(None),
            order_waits: RefCell::new(Vec::new()),
            commit_after: RefCell::new(Vec::new()),
            committed: RefCell::new(None),
            recent: Recent::new(),
            recording: record::Recording::default(),
            laid_uses: RefCell::new(Vec::new()),
            laid_written: RefCell::new(Vec::new()),
            shapes_written: RefCell::new(Vec::new()),
            shapes_named: RefCell::new(Vec::new()),
            over_caches: RefCell::new(Vec::new()),
            failed: Cell::new(Failure::None),
            told: Cell::new(None),
            encoder_shapes: RefCell::new(Vec::new()),
            encoder_unshaped: RefCell::new(Vec::new()),
            slot_shapes: RefCell::new(Vec::new()),
            slot_pipeline: Cell::new(0),
            laid_blit: Cell::new(false),
            work_names: RefCell::new(None),
            firsts: Cell::new((0, 0)),
            untaken: RefCell::new(None),
            handed_off: RefCell::new(Vec::new()),
            events_walked: Cell::new(0),
        }
    }

    /// The handle, for the messages that made a guest's objects, carried out again as a snapshot
    /// loads: the blocks one names were its process's as it first came, and the process may have
    /// given them back since, with the object still in them.
    pub(crate) fn making_again(mut self) -> Self {
        self.making_again = true;
        self
    }

    /// The process whose blocks alone the message may name; `None` for any's.
    fn holder(&self) -> Option<u32> {
        self.context.filter(|_| !self.making_again)
    }

    /// A handle on this decoder's state for chunks of its message's command buffer walked on
    /// another thread beside the rest ([`split`], "Two threads at once"): of the message's context,
    /// its records going to the message's sinks, and its views twins of the message's
    /// ([`View::twin`]), so it names what the message names; with nothing else of the message's
    /// (no turn, ticket or mark: it commits nothing).
    pub(crate) fn twin(&self) -> Self {
        let twin = GraphicsDecoder::on(Arc::clone(&self.shared), self.context, self.sinks.clone());
        *twin.views.borrow_mut() = self.views.borrow().iter().map(View::twin).collect();
        twin
    }

    /// A handle on this decoder's state for a message from `context`, its records going to
    /// `sinks`.
    #[cfg(test)]
    pub(crate) fn sender(&self, context: Option<u32>, sinks: Sinks) -> Self {
        GraphicsDecoder::on(Arc::clone(&self.shared), context, sinks)
    }

    /// This decoder's state, shared ([`Decoders`]).
    pub(crate) fn decoders(&self) -> Decoders<P> {
        Decoders(Arc::clone(&self.shared))
    }

    /// Ends the message carried out on this handle: what it named is let go of, and its place in
    /// the commit order given back.
    pub(crate) fn end_message(&mut self) {
        self.recording.end();
        self.recent.clear();
        self.views.get_mut().clear();
        self.mark.set(None);
        self.ranges.set(None);
        self.ticket.get_mut().take();
        self.end_ask(false);
        // Its queue's commit mark rises before its turn passes, so a queue's buffers raise it in
        // its ring's order ([`commit_order`]).
        self.note_committed();
        self.commit_after.get_mut().clear();
        self.turn.get_mut().take();
        self.posted_at_doorbell.set(false);
        self.walk_queue.set(0);
        self.walks_video.set(false);
        self.walk_counted.set(u64::MAX);
        self.walk_pages.get_mut().clear();
        self.scheduled_at_doorbell.set(false);
        self.drain.get_mut().take();
        self.order_waits.get_mut().clear();
        self.work_names.get_mut().take();
        self.untaken.get_mut().take();
        self.handed_off.get_mut().clear();
        self.events_walked.set(0);
    }

    /// The walk about to run makes `untaken`, its pre-pass's shapes no compile thread took, at
    /// its first dispatch ([`prepass`], "The walk makes the rest"); `None` makes none.
    pub(crate) fn make_at_first_dispatch(&self, untaken: Option<prepass::Untaken<P>>) {
        *self.untaken.borrow_mut() = untaken;
    }

    /// At a dispatch of the walk: the first makes the shapes its pre-pass's compile threads did
    /// not take ([`Self::make_at_first_dispatch`]).
    fn first_dispatch(&self) {
        let untaken = self.untaken.borrow_mut().take();
        if let Some(untaken) = untaken {
            let clock = self.shared.platform.clock();
            untaken.make(|| clock.now_mono());
        }
    }

    /// The message's command buffer took its place among the commit order's tickets, or got as
    /// far as it will: its queue's begun mark rises to its seqno ([`commit_order`]).
    fn note_begun(&self) {
        if let Some((marks, seqno)) = self.committed.borrow().as_ref() {
            marks.commit.begin(*seqno);
        }
    }

    /// The message's command buffer's begin returned, however far it got: its queue's prepared
    /// mark rises to its seqno where it holds no video op ([`commit_order::CommitMark::prepare`]).
    fn note_prepared(&self) {
        if let Some((marks, seqno)) = self.committed.borrow().as_ref() {
            marks.commit.prepare(*seqno, self.walks_video.get());
        }
    }

    /// The message's command buffer was committed, stood in for or failed: its queue's commit
    /// mark rises to its seqno ([`commit_order`]). Called as the message ends, in its turn.
    fn note_committed(&self) {
        let Some((marks, seqno)) = self.committed.borrow_mut().take() else {
            return;
        };
        marks.commit.begin(seqno);
        marks.commit.raise(seqno);
        // An entry its process removed before the buffer was committed may wait for nothing more
        // ([`tables`], "After the buffers posted before it"), nor a block's release posted
        // after it ([`Self::drain_context_after_published`]).
        if marks.has_parked() {
            if let Some(state) = self.context.and_then(|c| self.context_state(c)) {
                state.settle();
            }
            self.shared.settle_held_releases();
        }
    }

    /// The guest's RAM, through which an IOSurface's own pages are mapped for its GPU view
    /// ([`surface_pages`]): with it, and a host page of the guest's size, the device carries out
    /// `SURFACE_PAGES` ([`Self::surface_pages_available`]).
    /// `lease` is the platform's hold on the guest's RAM, which each view keeps, and each
    /// import of its bytes until the platform has run its deallocator. Set once, at the device's
    /// make, before any message: the map never changes after, and a second is ignored, logged, so
    /// a `SURFACE_PAGES` reads the map it keeps with no lock held ([`Self::wait_copies_into`]).
    pub(crate) fn set_guest_memory(
        &mut self,
        memory: Arc<MemoryMap<P>>,
        lease: Arc<dyn std::any::Any + Send + Sync>,
    ) {
        if self.shared.guest_memory.set(Arc::clone(&memory)).is_err() {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the guest's memory map was given again: the first is kept"
            );
            return;
        }
        let teardown = Some(Arc::clone(&self.shared.views_let_go));
        let resets = Arc::clone(&self.shared.views_resets);
        let now = self.shared.surface_views.clock();
        *self.shared.surface_views.lock() =
            surface_pages::SurfaceViews::new(Some((memory, lease)), teardown, resets, now);
    }

    /// Runs the views' cache's age bound on a timer of its own from now on, the platform's clock
    /// its time (`surface_pages`'s module doc, "The cache", Age): set once, at the device's make,
    /// after [`Self::set_guest_memory`] and before any view is made; a second is ignored. Where
    /// the thread cannot be made the cache keeps its other bounds alone, logged.
    pub(crate) fn start_views_age(&self) {
        use surface_pages::age::{AgeStop, VIEWS_AGE_THREAD, ViewsAge};
        let now: surface_cache::Now = {
            let platform = Arc::clone(&self.platform);
            Arc::new(move || platform.clock().now_mono())
        };
        let timer = Arc::new(ViewsAge::new(now));
        let stop = AgeStop(Arc::clone(&timer));
        if self.shared.views_age.set(stop).is_err() {
            return;
        }
        let spawned = {
            let shared = Arc::downgrade(&self.shared);
            let platform = Arc::clone(&self.platform);
            let timer = Arc::clone(&timer);
            std::thread::Builder::new()
                .name(VIEWS_AGE_THREAD.into())
                .spawn(move || {
                    timer.run(platform.as_ref(), |now| {
                        let shared = shared.upgrade()?;
                        let views = &shared.surface_views;
                        Some(surface_pages::SurfaceViews::age(views, now))
                    });
                })
        };
        if let Err(error) = spawned {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = "views-age";
                "the IOSurface views' cache has no timer for its age ({error}): it keeps its \
                 other bounds alone"
            );
            return;
        }
        self.shared.surface_views.lock().set_age(timer);
    }

    /// The views' cache's age timer's next look and the looks it made, where it runs
    /// ([`Self::start_views_age`]; for the tests).
    #[cfg(test)]
    pub(crate) fn views_age(&self) -> Option<(Option<u64>, u64)> {
        Some(self.shared.views_age.get()?.0.due_and_looks())
    }

    /// Sets the bytes deferred blocks' device caches may hold at once ([`surface_cache`], the
    /// device's `DEFERRED_BUDGET`, read once at its start); without it the decoder defers none.
    pub(crate) fn set_deferred_budget(&self, budget: u64) {
        self.surface_caches.set_deferred_budget(budget);
    }

    /// Sets the bytes every device cache may hold at once, deferred or not ([`surface_cache`],
    /// "Within a budget"), on any GPU: at the device's make; without it the caches hold what the
    /// platform makes.
    pub(crate) fn set_cache_budget(&self, budget: u64) {
        self.surface_caches.set_cache_budget(budget);
    }

    /// Has that budget read again from `read` while the VM runs, on the platform's clock
    /// ([`surface_cache::Caches::follow_cache_budget`]): set once, at the device's make.
    pub(crate) fn follow_cache_budget(&self, read: impl Fn() -> u64 + Send + Sync + 'static) {
        let platform = Arc::clone(&self.platform);
        let now = Arc::new(move || platform.clock().now_mono());
        self.surface_caches.follow_cache_budget(read, now);
    }

    /// Reads that budget again where it is due, as the shapes' age rule's timer does (for the
    /// tests).
    #[cfg(test)]
    pub(crate) fn read_cache_budget_again(&self) {
        self.surface_caches.read_cache_budget_again();
    }

    /// The ledger of the contexts' blocks of the guest's Shared pool, over which
    /// `HEAP_OVER_POOL` makes its heaps: set once, at the device's make, where it offers the pool.
    pub(crate) fn set_pool(&self, ledger: PoolLedger) {
        let _ = self.shared.pool.set(ledger);
    }

    /// The ledger of the contexts' Private blocks (`PRIVATE_TAKE`), whose blocks a pin is a range
    /// of only where its sender holds them ([`Self::pin_block`]): set once, at the device's make.
    pub(crate) fn set_private_blocks(&self, ledger: PrivateBlocks) {
        let _ = self.shared.private.set(ledger);
    }

    /// Sets the device's `maxBufferLength`, the one its info blob answers the guest: set once, at
    /// the device's make. A buffer over a process's own pages longer than it is refused
    /// ([`Self::past_max_buffer_length`]); without it no length is refused for that.
    pub(crate) fn set_max_buffer_length(&self, length: u64) {
        (self.shared.max_buffer_length).store(length, Ordering::Release);
    }

    /// Tells the decoder that its platform places a pinned buffer or heap only inside a block it
    /// knows (`ApiPlatform::PINS_IN_BLOCKS`): set once, at the device's make. From then each pin
    /// the platform did not keep is counted by the kind of object, and so is each texture the
    /// device places at the guest's own pick ([`unkept`]).
    pub(crate) fn set_pins_in_blocks(&self) {
        (self.shared.pins_in_blocks).store(true, Ordering::Release);
    }

    /// Tells the decoder that the Mac its device imitates for the guest makes no Shared heap (an
    /// x86-64 guest's: `device_info::makes_shared_heaps`): set once, at the device's make. From
    /// then a `HEAP_CREATE` of a Shared heap is refused, the platform not asked for it
    /// ([`Self::refuses_shared_heap`]). Heaps over the guest's own memory (`HEAP_OVER_POOL`,
    /// `HEAP_OVER_HOST_MEMORY`, `HEAP_OVER_PAGES`) are not the guest's heaps and stay made.
    pub(crate) fn set_refuses_shared_heaps(&self) {
        (self.shared.refuses_shared_heaps).store(true, Ordering::Release);
    }

    /// Whether a `HEAP_CREATE` of resource `options` asks a Shared heap where the device's Mac
    /// makes none ([`Self::set_refuses_shared_heaps`]).
    fn refuses_shared_heap(&self, options: u64) -> bool {
        unkept::Kind::of_heap(options) == unkept::Kind::Heap
            && (self.shared.refuses_shared_heaps).load(Ordering::Acquire)
    }

    /// Tells the decoder whether the guest's driver took `MANAGED_AT_COPY`
    /// (`RGFX_FEATURE_MANAGED_AT_COPY`): set as the driver becomes ready, before its first
    /// message (`device::Host::driver_ready`). Where it did, a `MANAGED_BUFFER_CREATE`'s address
    /// is its CPU copy's, and a buffer the platform does not make there is kept where it made it,
    /// as without the bit, and counted (`managed::MANAGED_AT_COPY_UNKEPT`).
    pub(crate) fn set_managed_at_copy(&self, taken: bool) {
        (self.shared.managed_at_copy).store(taken, Ordering::Release);
    }

    /// Tells the decoder whether the guest's driver took `MANAGED_PLACE`
    /// (`RGFX_FEATURE_EXT_MANAGED_PLACE`), as [`Self::set_managed_at_copy`]: where it did, a
    /// `Managed` texture that could lie over its CPU copy does where the platform lays it in place
    /// there, and is two copies elsewhere, and the guest asks which
    /// ([`Self::managed_texture_place`]).
    pub(crate) fn set_managed_place(&self, taken: bool) {
        (self.shared.managed_place).store(taken, Ordering::Release);
    }

    /// Counts an object of `kind` the guest pinned at `pin`, made at `made` ([`unkept::made`]):
    /// one more made of the kind, and a pin the platform did not keep. Its [`unkept::Live`], which
    /// its entry holds, where the platform places pins only in its blocks.
    pub(super) fn made_as(
        &self,
        kind: unkept::Kind,
        pin: Option<u64>,
        made: u64,
    ) -> Option<unkept::Live> {
        let on = (self.shared.pins_in_blocks).load(Ordering::Acquire);
        unkept::made(on, kind, pin, made)
    }

    /// Counts a texture the device placed at the guest's pick `gpu_address`
    /// ([`unkept::count_texture`]).
    pub(super) fn count_texture_pick(&self, gpu_address: u64) {
        let on = (self.shared.pins_in_blocks).load(Ordering::Acquire);
        unkept::count_texture(on, gpu_address);
    }

    /// The device's `maxBufferLength` as set ([`Self::set_max_buffer_length`]; for the tests).
    #[cfg(test)]
    pub(crate) fn max_buffer_length(&self) -> u64 {
        (self.shared.max_buffer_length).load(Ordering::Acquire)
    }

    /// Whether the buffer of `length` bytes the message `name` makes is longer than the device's
    /// `maxBufferLength` ([`Self::set_max_buffer_length`]), which refuses it; a refusal is logged.
    ///
    /// The guest's bundle makes no buffer, heap or texture longer than `maxBufferLength`, a no-copy
    /// buffer over the app's bytes included, which the Intel UHD 630 answers nil for and the AMD
    /// Radeon Pro 5300M makes (the oracles' `oracle_errors bounds`), but the length of a
    /// `BUFFER_OVER_PAGES`, of the app's own pages or of the pages of a slab range that shadows
    /// them, is the guest's to write. The host refuses such a buffer past the length, which is at
    /// most what the Vulkan platform's shaders address of a buffer in their direct form
    /// (`device_info`'s `BUFFER_LENGTH_CAP`, 2 GiB); today's runtime lands a shader's access 4 GiB
    /// or more past a buffer's bound address 4 GiB lower in it, with no fault. Its create is
    /// posted, so the refusal takes the path of any refused posted create
    /// ([`Self::decode_refusing`], [`refused`]): its id stands for a refused object, bound as nil,
    /// an op that uses it dropped, and its command buffers go on. A `BUFFER_OVER_HOST_MEMORY` needs
    /// no such refusal: it lies in one block of the region, whose 1 GiB
    /// ([`reims_vgpu_graphics::REGION_SIZE`]) the platform's shaders address whole.
    fn past_max_buffer_length(&self, name: &str, length: u64) -> bool {
        let most = (self.shared.max_buffer_length).load(Ordering::Acquire);
        let past = most != 0 && length > most;
        if past {
            log::warn!(
                target: "reims_vgpu::graphics",
                "{name} of {length:#x} bytes: refused, longer than the device's maxBufferLength \
                 {most:#x}"
            );
        }
        past
    }

    /// Has a deferred block ask with its surface's layout from now on, as the device offers
    /// `SURFACE_DEFERRED_ASK` ([`Self::deferred_surface_pages`]): set once, at the device's make.
    pub(crate) fn set_deferred_asks(&self) {
        self.surface_caches.set_deferred_asks();
    }

    /// Has a deferral carry its surface's resident pages where it has some from now on, as the
    /// device offers `SURFACE_DEFERRED_CARRY` ([`Self::deferred_surface_pages`]): set once, at
    /// the device's make.
    pub(crate) fn set_deferred_carries(&self) {
        self.surface_caches.set_deferred_carries();
    }

    /// Whether a cached block on `device` is named by its runs, with no view: the device copies
    /// the guest's RAM by them (`surface_pages`, "By runs"), or the caches' copies are staged
    /// ([`Self::set_staged_surface_copies`]).
    fn copies_by_runs(&self, device: &P::Device) -> bool {
        device.copies_guest_ram() || self.surface_caches.staged()
    }

    /// Stages the IOSurface device caches' copies from now on (`surface_cache`, "Staged
    /// copies"): no surface's view takes an import of its pages, and every cache copies them
    /// through the host's CPU, timed by the platform's clock. Set once, at the device's make,
    /// before any surface is named.
    pub(crate) fn set_staged_surface_copies(&self) {
        self.shared.surface_views.lock().set_staged();
        let platform = Arc::clone(&self.platform);
        let now = Arc::new(move || platform.clock().now_mono());
        self.surface_caches.set_staged(now);
    }

    /// Has the pieces those staged copies keep made ahead of the copies, on a thread of their own
    /// (`surface_cache`, "Staged copies"): set once, at the device's make, after
    /// [`Self::set_staged_surface_copies`] and before any surface is named.
    pub(crate) fn make_staging_pieces_ahead(&self) {
        self.surface_caches.make_pieces_ahead();
    }

    /// Where the caches' copies are staged, the platform's clock as a `SURFACE_PAGES` begins on
    /// ring 0, which the time to its answer is counted from ([`Self::surface_pages_answered`]);
    /// `None` elsewhere.
    pub(crate) fn surface_pages_begun(&self) -> Option<MonoTime> {
        (self.surface_caches.staged()).then(|| self.platform.clock().now_mono())
    }

    /// The `SURFACE_PAGES` begun at `begun` ([`Self::surface_pages_begun`]) is answered now:
    /// the time from its begin on ring 0 to its answer, what the guest's thread that sent it
    /// waited, counted ([`SURFACE_PAGES_ANSWERS`]).
    pub(crate) fn surface_pages_answered(&self, begun: Option<MonoTime>) {
        let Some(begun) = begun else {
            return;
        };
        let took = self
            .platform
            .clock()
            .now_mono()
            .saturating_duration_since(begun);
        surface_pages_answer_took(u64::try_from(took.as_nanos()).unwrap_or(u64::MAX));
    }

    /// Whether `SURFACE_PAGES` makes views ([`RGFX_FEATURE_SURFACE_PAGES`]).
    ///
    /// [`RGFX_FEATURE_SURFACE_PAGES`]: reims_vgpu_graphics::wire::RGFX_FEATURE_SURFACE_PAGES
    pub(crate) fn surface_pages_available(&self) -> bool {
        self.shared.surface_views.lock().available(&self.platform)
    }

    /// Whether the block at `block` has a device cache, and where it has one, whether one of its
    /// shapes lies in place over the surface's pages (`surface_cache`'s `shapes`, "In place"):
    /// `None` for a block with no cache. A release of a block a display shows is counted by it
    /// (`GraphicsControl::release_block`).
    pub(crate) fn cache_in_place(&self, block: u64) -> Option<bool> {
        self.surface_caches.in_place(block)
    }

    /// The hand-over of what a display held of a released block to the let-go worker
    /// ([`LetGoAfter`]).
    pub(crate) fn let_go_after(&self) -> LetGoAfter {
        LetGoAfter(Arc::clone(&self.shared.let_go_worker))
    }

    /// Whether the guest's runs must be whole 16 KiB pages for `SURFACE_PAGES`
    /// ([`surface_pages::SurfaceViews::needs_16k_pages`]): the in-place features go only to a
    /// guest that takes `PAGES_16K`.
    pub(crate) fn surface_pages_need_16k(&self) -> bool {
        self.shared
            .surface_views
            .lock()
            .needs_16k_pages(&self.platform)
    }

    /// `SURFACE_PAGES` carried out here, at once ([`Self::begin_surface_pages`],
    /// [`Self::carry_out_surface_pages`]): its answer (for the tests).
    #[cfg(test)]
    pub(crate) fn surface_pages(
        &self,
        device: &P::Device,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        flags: u32,
    ) -> u32 {
        self.surface_pages_laid_out(device, pages, runs, flags, None)
    }

    /// [`Self::surface_pages`] of a message that carries its surface's `layout` (an ask whether
    /// its block needs a device cache, [`RGFX_SURFACE_PAGES_ASK_CACHE`]).
    #[cfg(test)]
    pub(crate) fn surface_pages_laid_out(
        &self,
        device: &P::Device,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        flags: u32,
        layout: Option<RgfxSurfacePagesLayout>,
    ) -> u32 {
        self.wait_copies_into(pages.block_offset, runs);
        let settle = self.begin_surface_pages(pages.block_offset);
        let status = self.carry_out_surface_pages(device, pages, runs, flags, layout, &settle);
        drop(settle);
        status.unwrap_or(RGFX_STATUS_REFUSED)
    }

    /// Waits, before the `SURFACE_PAGES` of the block at `block` over `runs` is carried out (on
    /// the surface worker, after its begin, so the messages that name the block wait for it too;
    /// in the tests' `surface_pages`, before its begin), while a make in place copies the
    /// block's pages as they were named out and back
    /// ([`surface_cache::Caches::wait_unmade_block`]), then for every copy of a device cache into
    /// those pages asked and not yet landed ([`surface_cache::Caches::wait_copies_into`]),
    /// [`PAGES_COPY_WAIT`] at most for each: a released block's, which the kext's new block over a
    /// surface's pages waits for, ending first only at the asking thread's abort or the device's
    /// stop, where it makes the block all the same. The new block's buffers lie over the pages, so
    /// the copy would land over what they write. One still in flight past the wait is logged, and
    /// the block goes on.
    pub(crate) fn wait_copies_into(&self, block: u64, runs: &[RgfxPageRun]) {
        // A make in place over the block's pages as they were named ends first: the guest may
        // take them back once this is answered.
        self.surface_caches
            .wait_unmade_block(block, PAGES_COPY_WAIT);
        if runs.is_empty() {
            return;
        }
        let host = self.ring_host_runs(runs);
        if !self.surface_caches.wait_copies_into(&host, PAGES_COPY_WAIT) {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: a copy of a device cache into its pages is \
                 still in flight after {} ms; its SURFACE_PAGES goes on, and the copy may land \
                 over what its buffers write",
                PAGES_COPY_WAIT.as_millis()
            );
        }
    }

    /// The host's pages of `runs` in the guest's memory map, as runs
    /// ([`surface_pages::host_runs`]), from the map set once at the device's make, with no lock
    /// held: the pages a `SURFACE_PAGES` waits for the copies into ([`Self::wait_copies_into`]).
    pub(crate) fn ring_host_runs(&self, runs: &[RgfxPageRun]) -> Vec<std::ops::Range<u64>> {
        surface_pages::host_runs(self.shared.guest_memory.get().map(|memory| &**memory), runs)
    }

    /// Begins `SURFACE_PAGES` of the block at `block`, in ring order: until the returned
    /// [`worker::Settle`] drops, every message that names the block waits for it. The device's
    /// resets so far, which the settle keeps, are read with no lock held, Acquire: the reset
    /// raises them under the views' lock before it lets go of the views, and is told with ring
    /// 0's take held, after every message a lane began before it (`reims_vgpu_graphics`'
    /// `Shared::tell_reset`), so a begin before the reset reads the count before it and makes
    /// nothing, and one after reads it raised, as when the begin took the lock.
    pub(crate) fn begin_surface_pages(&self, block: u64) -> worker::Settle {
        let resets = self.shared.views_resets.load(Ordering::Acquire);
        let begun = self.platform.clock().now_mono();
        self.shared.unsettled.begin(block, resets, begun)
    }

    /// Hands the `SURFACE_PAGES` of the block at `block` to the surface worker, behind the
    /// block's jobs handed to it before ([`worker::Worker`]), begun here
    /// ([`Self::begin_surface_pages`]): `job` runs there, with its settle, and waits for no job:
    /// only for the copies into its pages, each wait bounded ([`Self::wait_copies_into`]).
    /// It lets go of the settle once it has answered, or returns the block's view's make, which
    /// holds it, where the view is made after the answer (`IMPORT_ADDRESSES_LATER`): that runs on
    /// the views worker, under the block's key, so the surface worker's thread goes on to other
    /// blocks' `SURFACE_PAGES` while the view is mapped and imported. Each of the block's jobs on
    /// the surface worker that finds one of the block's on the views worker, this one or a
    /// `BUFFER_OVER_PAGES` ([`Self::on_surface_worker`]), runs behind it there, so the block's
    /// jobs keep their order; this one then makes the view itself.
    pub(crate) fn hand_off_surface_pages(
        &self,
        block: u64,
        job: impl FnOnce(worker::Settle) -> Option<worker::Job> + Send + 'static,
    ) {
        let settle = self.begin_surface_pages(block);
        let begun = settle.begun;
        let views = Arc::clone(&self.shared.view_worker);
        let carried = move || {
            let on = Arc::clone(&views);
            views.behind(block, move |on_views| {
                let Some(view) = worker::waitless(block, || job(settle)) else {
                    return;
                };
                if on_views {
                    worker::waitless(block, view);
                } else {
                    on.submit_waitless(block, view);
                }
            });
        };
        self.shared
            .surface_worker
            .submit_waitless(block, Box::new(carried));
        log::debug!(
            target: "reims_vgpu::graphics::surface_pages",
            "SURFACE_PAGES of the block at {block:#x} handed to the worker in {} us",
            self.platform
                .clock()
                .now_mono()
                .saturating_duration_since(begun)
                .as_micros()
        );
    }

    /// The pages the `SURFACE_PAGES` `pages`, of `runs` and with `flags`, would have the platform
    /// import anew by their pointer ([`surface_pages::SurfaceViews::imports_anew`]): `None` where
    /// it would import none, a read-only block's among them, whose import is a copy.
    pub(crate) fn imports_anew(
        &self,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        flags: u32,
    ) -> Option<surface_pages::PagesOf> {
        let kind = flags & (RGFX_SURFACE_PAGES_PRIVATE | RGFX_SURFACE_PAGES_READ_ONLY);
        if kind != RGFX_SURFACE_PAGES_PRIVATE {
            return None;
        }
        let views = self.shared.surface_views.lock();
        views.imports_anew(&self.platform, pages, runs)
    }

    /// The contexts whose GPU work may write `pages` through a pages block's import
    /// ([`surface_pages::SurfaceViews::importers`]).
    pub(crate) fn importers(&self, pages: &surface_pages::PagesOf) -> Vec<u32> {
        self.shared.surface_views.lock().importers(Some(pages))
    }

    /// Waits for the GPU work that may write `pages` through a surface's image in place, and holds
    /// it off until the hold drops ([`surface_cache::Caches::hold_writers`]).
    pub(crate) fn hold_surface_writers(
        &self,
        pages: &surface_pages::PagesOf,
    ) -> surface_cache::WritersHeld<P> {
        let clock = self.platform.clock();
        (self.surface_caches).hold_writers(pages, &|| clock.now_mono())
    }

    /// The GPU address of the view of the pages block at `block`, for its `SURFACE_PAGES`
    /// answer where the guest took `IMPORT_ADDRESSES` ([`surface_pages::SurfaceViews::pages_address`]); 0 where
    /// it has none. Where the platform knows a view's import as a block
    /// ([`crate::platform::ViewImports`]), the block's view is made now, on `device`, as its
    /// first `BUFFER_OVER_PAGES` makes it elsewhere, and the address is its import's: a block of
    /// pages its process maps read-only too.
    pub(crate) fn pages_address(&self, device: &P::Device, block: u64) -> u64 {
        let views = &self.shared.surface_views;
        let make = views.lock().imports_known();
        if make
            && let Err(raise) = surface_pages::SurfaceViews::private_view(
                views,
                &*self.platform,
                device,
                block,
                0,
                None,
            )
        {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "the pages block at {block:#x}: the platform raised at its view's import \
                 ({raise:?}); its view has no address"
            );
        }
        views.lock().pages_address(block)
    }

    /// [`Self::pages_address`], for an answer that tells the guest: a resumed VM's view has to lie
    /// there again. Where the platform imports the view, its make, which the answer waits for, is
    /// counted and timed ([`PAGES_IMPORT_WAITS`]).
    pub(crate) fn pages_address_told(&self, device: &P::Device, block: u64) -> u64 {
        let imports = self.shared.surface_views.lock().imports_known();
        let clock = self.platform.clock();
        let start = clock.now_mono();
        let at = self.pages_address(device, block);
        if imports {
            let took = clock.now_mono().saturating_duration_since(start);
            pages_import_waited(u64::try_from(took.as_nanos()).unwrap_or(u64::MAX));
        }
        if at != 0 {
            self.shared.surface_views.lock().told(block);
        }
        at
    }

    /// The platform knows a pages block's view's import as a block, which `imports` makes
    /// ([`crate::platform::ViewImports`]): each pages block's view is made at its
    /// `SURFACE_PAGES` answer, and its address is its import's ([`Self::pages_address`]).
    pub(crate) fn set_view_imports(&self, imports: crate::platform::ViewImports<P>) {
        self.shared.surface_views.lock().set_view_imports(imports);
    }

    /// The platform keeps no view of an IOSurface's pages (`ApiPlatform::SURFACE_VIEWS`): an
    /// IOSurface block's `SURFACE_PAGES`, and a deferred block's pages, make no view
    /// ([`surface_pages::PagesRefusal::Unviewed`]).
    pub(crate) fn set_surfaces_unviewed(&self) {
        self.shared.surface_views.lock().set_surfaces_unviewed();
    }

    /// Carries out the `SURFACE_PAGES` `settle` began: the view of `runs` for the block `pages`
    /// names, which its `BUFFER_OVER_SURFACE_PAGES` buffers lie over, with a buffer over it on
    /// `device` that holds its import: [`RGFX_STATUS_OK`], else [`RGFX_STATUS_REFUSED`] with
    /// none, logged as a guest error; `None`, with nothing made, where the device was reset since
    /// its begin. `flags` are the message's `RGFX_SURFACE_PAGES_*`: a block marked
    /// [`RGFX_SURFACE_PAGES_PRIVATE`] is a pages block, its view made at its first
    /// `BUFFER_OVER_PAGES` and its buffers' alone, with no device cache ([`surface_pages`]), and
    /// one marked [`RGFX_SURFACE_PAGES_READ_ONLY`] too a block of pages its process maps read-only,
    /// which nothing over it writes (one so marked that is no pages block is
    /// [`RGFX_STATUS_INVALID_ARGUMENT`]), and one marked [`RGFX_SURFACE_PAGES_UNCHANGING`] with it
    /// a block of pages that never change, which the platform's known import reads once,
    /// [`RGFX_SURFACE_PAGES_COPY_ON_WRITE`] saying the process maps them copy-on-write (one
    /// marked unchanging and not read-only, or copy-on-write and not unchanging, is
    /// [`RGFX_STATUS_INVALID_ARGUMENT`]); else
    /// one marked [`RGFX_SURFACE_PAGES_CACHED`] may be given a device cache, and with it one
    /// marked [`RGFX_SURFACE_PAGES_DEFERRED`] or [`RGFX_SURFACE_PAGES_ATTACH`] is a deferred
    /// block or its pages ([`Self::deferred_surface_pages`]); and one marked
    /// [`RGFX_SURFACE_PAGES_ASK_CACHE`], with its surface's `layout`, asks whether it needs one
    /// ([`Self::asks_cache`]). A summary of what the views did is logged at the first
    /// [`VIEWS_LOGGED_AFTER`] after the last ([`views_log_due`]). It returns once the device
    /// caches' reads of the pages the block had are made, the guest taking them back at the
    /// answer ([`surface_cache::Caches::wait_reads`]).
    pub(crate) fn carry_out_surface_pages(
        &self,
        device: &P::Device,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        flags: u32,
        layout: Option<RgfxSurfacePagesLayout>,
        settle: &worker::Settle,
    ) -> Option<u32> {
        let clock = self.platform.clock();
        let start = clock.now_mono();
        let private = flags & RGFX_SURFACE_PAGES_PRIVATE != 0;
        let views = &self.shared.surface_views;
        let status = if flags & (RGFX_SURFACE_PAGES_DEFERRED | RGFX_SURFACE_PAGES_ATTACH) != 0 {
            self.deferred_surface_pages(device, pages, runs, flags, layout.as_ref(), settle)?
        } else {
            self.view_surface_pages(device, pages, runs, flags, layout.as_ref(), settle)?
        };
        // A cached block's cache takes its hold word before the answer, so before any process
        // holds the block (`shapes`' "The hold").
        if flags & RGFX_SURFACE_PAGES_CACHED != 0 && status == RGFX_STATUS_OK {
            self.surface_caches.note_hold_word(pages);
            self.record_surface(pages, runs);
        }
        // The pages the block had go back to the guest at the answer: after every staged copy's
        // read of them ([`surface_cache::Caches::wait_reads`]).
        self.surface_caches.wait_reads(pages.block_offset);
        log::debug!(
            target: "reims_vgpu::graphics::surface_pages",
            "SURFACE_PAGES of the block at {:#x} ({:#x} bytes, {} runs{}): {status} in {} us, {} \
             us in the queue{}",
            pages.block_offset,
            pages.length,
            runs.len(),
            if private {
                ", a pages block"
            } else if flags & RGFX_SURFACE_PAGES_DEFERRED != 0 {
                ", deferred"
            } else if flags & RGFX_SURFACE_PAGES_ATTACH != 0 {
                ", a deferred block's pages"
            } else if flags & RGFX_SURFACE_PAGES_CACHED != 0 {
                ", cached"
            } else if flags & RGFX_SURFACE_PAGES_ASK_CACHE != 0 {
                ", asking whether it needs a device cache"
            } else {
                ""
            },
            clock.now_mono().saturating_duration_since(start).as_micros(),
            start.saturating_duration_since(settle.begun).as_micros(),
            // Ring 0's wait before the begin, where its caller stamped when it took the message
            // up (`GraphicsControl::start_surface_pages`).
            settle.asked.map_or_else(String::new, |asked| format!(
                ", {} us before its begin",
                settle.begun.saturating_duration_since(asked).as_micros()
            ))
        );
        let now = clock.now_mono();
        let logged_at = &self.shared.views_logged_at;
        let last = logged_at.load(Ordering::Relaxed);
        // One message logs for each time due, where two blocks' lanes find it due at once.
        if views_log_due(now, MonoTime::from_nanos(last))
            && logged_at
                .compare_exchange(last, now.as_nanos(), Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let c = views.lock().counts();
            let d = self.surface_caches.lock().counts();
            log::info!(
                target: "reims_vgpu::graphics",
                "IOSurface pages in place: {} views made, {} taken from the cache, {} let go of \
                 from it unheld for their mappings, {} unheld past their age, {} past its bytes; \
                 {} imports of unheld views dropped, {} made again at a take; {} pages blocks' \
                 views made, {} taken from the cache; {} \
                 named by their runs; refused: {} for bad runs, {} not mapped, {} kept unviewed \
                 by the platform; asked whether they need a device cache: {} in place, {} in \
                 place while the device's verdict was pending, {} answered a cache, {} of them \
                 for want of room for their views",
                c.made, c.reused, c.idle_returned, c.aged, c.past_bytes, c.imports_dropped,
                c.imports_again, c.private, c.private_reused, c.by_runs, c.bad_runs, c.not_mapped,
                c.unviewed, c.asked_in_place, c.asked_pending, c.asked_cache, c.asked_room
            );
            let whys = views.lock().read_only_whys();
            if let Some(line) = surface_pages::whys::line(&whys) {
                log::info!(target: "reims_vgpu::graphics", "{line}");
            }
            if d.made != 0 {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface device caches: {} made; {} fills of {} MiB ({} first fills or as \
                     named again), {} first fills a decode wrote over instead, {} downloads of \
                     {} MiB, {} asked of a cache nothing wrote; {} fills or \
                     downloads the host's devices' writes changed; {} fills again at the same \
                     generation as the CPU's unlock came after it, {} kept as a command buffer \
                     wrote the cache; {} written caches copied at a release with no client \
                     left; {} released held by the kext alone, as the kext counts them: {} of \
                     them written since their last copy, dropped uncopied ({} MiB), {} copied \
                     as taken again; {} copies out not made, the CPU's generation past the \
                     cache's; {} \
                     deferred ({} carrying pages), {} refused, {} refused as they might lie in \
                     place, {} named their pages ({} copied), {} released unnamed; {} early copies of {} MiB ({} on the read-back queue), {} \
                     downloads they answered, {} unread; {} copy by runs, {} copies by runs \
                     refused; {} downloads or releases answered {} ms or more after they were \
                     asked; {} fills made behind the command buffers they followed, {} waits on \
                     the CPU for other command buffers' uses, {} fills behind a command buffer \
                     ordered after the one whose begin asked them; {} waits of the host's video \
                     on the CPU for the ends of the buffers that used its cache before it, {} us \
                     at most, finding {} uses of other queues in flight; at a doorbell, {} \
                     buffers using a \
                     cache waited for no copy of it, {} for one; {} made exportable for the \
                     host's video, {} not; {} made a dma-buf for the host's video to decode \
                     into, {} not; {} made with their surface's first plane on 256 bytes of \
                     their memory; {} laid out at the GPU's pitch; {} decodes whose coded \
                     rows below a plane's own the copies moved from then on; {} synchronizes \
                     whose write went into the pages in the guest's encoder; the GPU's time in the \
                     fills {} ms, in the copies out {} ms; {} MiB held at most ({} MiB of \
                     surfaces a texture's shape referenced, {} MiB of surfaces none did, {} MiB \
                     for the host's video), the per-shape form's bound {} MiB at most (its \
                     referenced shapes and 4 unreferenced a cache, the host's video's left out); \
                     {} blocks of {} MiB in place past the caches' budget; {} releases' copies \
                     waited for their turns, {} ms in all, {} ms at most",
                    d.made, d.fills, d.filled_bytes >> 20, d.made_fills, d.decode_firsts,
                    d.downloads,
                    d.downloaded_bytes >> 20, d.clean, d.host_writes, d.refills, d.refills_kept,
                    d.unread,
                    d.unheld_released, d.unheld, d.unheld_bytes >> 20, d.retaken, d.behind,
                    d.deferred, d.carried, d.deferred_refused, d.deferred_in_place, d.attached,
                    d.attached_copied, d.unattached,
                    d.early, d.early_bytes >> 20, d.early_aside, d.early_read, d.early_unread,
                    d.by_runs, d.runs_refused,
                    self.shared.slow_answers.load(Ordering::Relaxed), SLOW_ANSWER.as_millis(),
                    d.fills_deferred, d.cpu_waits, d.behind_later, d.user_waits,
                    d.user_wait_longest_us, d.user_waits_other_queues, d.doorbell_free,
                    d.doorbell_waits,
                    d.exportable, d.unexportable, d.dma_buf, d.no_dma_buf, d.aligned,
                    d.repitched, d.coded_rows, d.synchronized, d.fill_gpu_ns / 1_000_000,
                    d.out_gpu_ns / 1_000_000,
                    d.held_most >> 20, d.held_referenced >> 20, d.held_kept >> 20,
                    d.held_video >> 20, d.shape_bound_most >> 20, d.past_budget,
                    d.past_budget_bytes >> 20, d.paced,
                    d.paced_us / 1000, d.paced_most_us / 1000
                );
            }
            let sh = d.shapes;
            if sh != surface_cache::shapes::ShapeCounts::default() {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface device caches' shapes: {} made of {} MiB, {} textures of a shape \
                     held, {} made again after their drop ({} after their age); {} filled from \
                     their buffers ({} MiB), in {} fills of the shapes alone ({} behind command \
                     buffers); {} written back ({} MiB), {} copied straight into the pages ({} \
                     MiB), {} kept dirty past the bound; {} took \
                     another shape's write ({} MiB), {} texels in part, {} dropped at one; {} \
                     encoders wrote two shapes of a plane; {} writes no shape's, {} taken as \
                     their block's one storage shape's; {} owed a fill \
                     after a video write; {} unreferenced dropped ({} MiB), {} of them unused \
                     for {} s ({} MiB); {} binds written as their usage says, {} read as their \
                     slots say; {} textures over the buffer instead ({} \
                     images and {} views refused); {} shapes' writes copied into a buffer a \
                     texture lies over, {} shapes that took a write made through one; {} caches \
                     kept past the budget; {} blocks \
                     refused uncached; {} made beside a shape of the other kind, {} copies \
                     between the kinds ({} MiB); {} textures over a plain shape in another format \
                     given the storage shape, {} over a plain shape asking PixelFormatView, {} \
                     over a drawn plane in another format given the storage shape; {} blocks \
                     with no view of their pages cached with them copied",
                    sh.made, sh.made_bytes >> 20, sh.found, sh.again, sh.aged_again, sh.fills,
                    sh.filled_bytes >> 20, sh.fills_made, sh.fills_deferred, sh.written_back,
                    sh.written_back_bytes >> 20, sh.downloaded, sh.downloaded_bytes >> 20,
                    sh.kept_dirty, sh.overlap_copies,
                    sh.overlap_bytes >> 20, sh.straddled, sh.overlap_dropped, sh.unordered,
                    sh.unseen, sh.unseen_taken, sh.video_owed, sh.dropped, sh.dropped_bytes >> 20, sh.aged,
                    surface_cache::shapes::UNREFERENCED_FOR.as_secs(), sh.aged_bytes >> 20,
                    sh.usage_writes, sh.slot_reads, sh.unshaped,
                    sh.images_refused, sh.views_refused, sh.unshaped_out, sh.unshaped_in,
                    sh.past_budget, sh.uncached_refused,
                    sh.order_case, sh.order_copies, sh.order_bytes >> 20, sh.format_storage,
                    sh.plain_format_views, sh.drawn_format_storage, sh.pages_copied
                );
            }
            let promoted = sh.promotions + sh.promotions_owed + sh.promotions_refused;
            if promoted + sh.promotions_unrecorded + sh.promoted_at_make > 0 {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface device caches' shapes promoted: {} plain shapes into their storage \
                     shapes ({} MiB copied), {} asked while their cache was in use, owed {} ms in \
                     all and {} ms at the longest; {} begins waited for its users on the CPU ({} \
                     us in all, {} us at the longest, {} past the wait), {} refused, {} not asked \
                     while the process records; {} plain textures given a promoted extent's \
                     storage shape at their make; {} plain images let go of once no texture made \
                     over them before their promotion lived ({} MiB)",
                    sh.promotions, sh.promotion_bytes >> 20, sh.promotions_owed,
                    sh.promotion_owed_ns / 1_000_000, sh.promotion_owed_most_ns / 1_000_000,
                    sh.promotion_waits, sh.promotion_wait_ns / 1_000,
                    sh.promotion_wait_most_ns / 1_000, sh.promotion_waits_over,
                    sh.promotions_refused, sh.promotions_unrecorded, sh.promoted_at_make,
                    sh.promoted_let_go, sh.promoted_let_go_bytes >> 20
                );
            }
            if let Some(line) = surface_cache::planes_line(&sh) {
                log::info!(target: "reims_vgpu::graphics", "{line}");
            }
            if sh.placed + sh.unplaced_busy + sh.unplaced_unfilled + sh.unplaced_zeros > 0 {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface device caches' shapes placed: {} images in blocks of their own \
                     ({} MiB), filled at their make; {} made with the platform's own image as \
                     their cache was in use, {} as their fill left them owing, {} as their \
                     cache held zeros",
                    sh.placed, sh.placed_bytes >> 20, sh.unplaced_busy, sh.unplaced_unfilled,
                    sh.unplaced_zeros
                );
            }
            if sh.in_place + sh.in_place_refused + sh.widened_unshaped > 0 {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface device caches' shapes in place over their pages: {} made ({} MiB), \
                     {} refused (rt-shape-in-place-refused-*), {} moved there after their make \
                     ({} MiB), {} moves refused (rt-shape-moved-in-place-refused-*), {} moves \
                     raced by a change of their cache, tried again, {} makes and moves refused \
                     before an import as their descriptor was before \
                     (rt-shape-in-place-known-refusals), the makes \
                     {} us in all and {} us at the longest; {} writes the pages took with no \
                     copy, {} kept dirty as their buffer held bytes the pages lacked; {} moved \
                     to an image of their kind's usage for a texture theirs did not take, {} \
                     such textures over the buffer instead",
                    sh.in_place, sh.in_place_bytes >> 20, sh.in_place_refused, sh.moved_in_place,
                    sh.moved_in_place_bytes >> 20, sh.moved_in_place_refused, sh.moved_in_place_raced,
                    sh.in_place_known, sh.in_place_make_ns / 1_000, sh.in_place_make_most_ns / 1_000,
                    sh.in_place_writes, sh.in_place_dirty, sh.moved_widened, sh.widened_unshaped
                );
            }
            // The hold, where the guest's driver took it: every cached block's word, and none
            // with no room for one (`shapes`' "The hold").
            if self.surface_caches.hold_taken() {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface holds: {} cached blocks named with a hold word, {} with no room \
                     for one (rt-shape-hold-no-word, their makes that copy the pages out and \
                     back declined no-lock-hold); {} spans, {} us at the longest, and {} \
                     imports of pages, {} us at the longest, {} of both waited on by a CPU \
                     lock; {} refused unsettled, {} busy",
                    sh.hold_words, sh.hold_no_word, sh.hold_spans, sh.hold_span_most_ns / 1_000,
                    sh.hold_imports, sh.hold_import_most_ns / 1_000, sh.hold_waited,
                    sh.hold_unsettled, sh.hold_busy
                );
            }
            if sh.zero_taken + sh.zero_cleared + sh.video_zeroed > 0 {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface device caches' shapes on zeros: {} took their fill as made ({} \
                     MiB), their cache's buffer holding no memory and their image the \
                     platform's cleared one; {} cleared to zeros instead of filled from a \
                     buffer that held none ({} MiB); {} caches for the host's video zeroed \
                     for it at their memory's make",
                    sh.zero_taken, sh.zero_taken_bytes >> 20, sh.zero_cleared,
                    sh.zero_cleared_bytes >> 20, sh.video_zeroed
                );
            }
            if d.straight + d.buffer_refills + d.lacking_named > 0 {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "IOSurface device caches' straight fills: {} fills of a cache whose buffer \
                     held no memory went straight from the pages into its shapes, none through \
                     the buffer ({} shapes, {} MiB, in {} copies, {} rows split at a piece's \
                     end); {} buffers took the pages after one, before a copy through them ({} \
                     MiB), {} of them for a texture over the buffer or a video op; {} commands \
                     named a buffer that lacked them, dropped",
                    d.straight, sh.straight_fills, sh.straight_bytes >> 20, sh.straight_copies,
                    sh.straight_split_rows, d.buffer_refills, d.buffer_refilled_bytes >> 20,
                    d.buffer_refills_named, d.lacking_named
                );
            }
        }
        Some(status)
    }

    /// [`Self::carry_out_surface_pages`] of a block with pages, which it maps.
    fn view_surface_pages(
        &self,
        device: &P::Device,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        flags: u32,
        layout: Option<&RgfxSurfacePagesLayout>,
        settle: &worker::Settle,
    ) -> Option<u32> {
        let private = flags & RGFX_SURFACE_PAGES_PRIVATE != 0;
        let cached = flags & RGFX_SURFACE_PAGES_CACHED != 0;
        // Pages a process maps read-only are a pages block's alone.
        let read_only = flags & RGFX_SURFACE_PAGES_READ_ONLY != 0;
        if read_only && !private {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {:#x}: marked read-only with flags {flags:#x}, which are \
                 no pages block's: refused",
                pages.block_offset
            );
            return Some(RGFX_STATUS_INVALID_ARGUMENT);
        }
        // Unchanging pages are read-only pages, and only unchanging pages are named
        // copy-on-write.
        let unchanging = flags & RGFX_SURFACE_PAGES_UNCHANGING != 0;
        let copy_on_write = flags & RGFX_SURFACE_PAGES_COPY_ON_WRITE != 0;
        if (unchanging && !read_only) || (copy_on_write && !unchanging) {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {:#x}: marked unchanging or copy-on-write with flags \
                 {flags:#x}, which are no read-only or unchanging pages': refused",
                pages.block_offset
            );
            return Some(RGFX_STATUS_INVALID_ARGUMENT);
        }
        let access = match (read_only, unchanging) {
            (false, _) => PagesAccess::Writable,
            (true, false) => PagesAccess::ReadOnly,
            (true, true) => PagesAccess::Unchanging { copy_on_write },
        };
        // An ask whether the block needs a device cache is a block in place's, with a layout
        // that lies in the surface's bytes.
        let ask = flags & RGFX_SURFACE_PAGES_ASK_CACHE != 0;
        let planes = match (ask, layout) {
            (false, _) => None,
            (true, Some(layout)) if !cached && !private => {
                match surface_pages::layout_planes(layout, pages.length) {
                    Some(planes) => Some(planes),
                    None => {
                        log::warn!(
                            target: "reims_vgpu::graphics",
                            "the IOSurface block at {:#x}: asked whether it needs a device cache \
                             with a layout of {} planes that does not lie in its {:#x} bytes: \
                             refused",
                            pages.block_offset, layout.plane_count, pages.length
                        );
                        return Some(RGFX_STATUS_INVALID_ARGUMENT);
                    }
                }
            }
            (true, _) => {
                log::warn!(
                    target: "reims_vgpu::graphics",
                    "the IOSurface block at {:#x}: asked whether it needs a device cache with \
                     flags {flags:#x}{}: refused",
                    pages.block_offset,
                    if layout.is_none() { " and no layout" } else { "" }
                );
                return Some(RGFX_STATUS_INVALID_ARGUMENT);
            }
        };
        // A cached block's own layout, on a host that answers no asks, lays out its cache alone.
        let carried = match (cached && !ask && !private, layout) {
            (true, Some(layout)) => carried_layout(pages.block_offset, layout, pages.length),
            _ => surface_cache::CacheLayout::Unknown,
        };
        let views = &self.shared.surface_views;
        // In the per-shape form every surface takes a device cache (`surface_shapes`): an ask is
        // answered so with no view made, and a block named uncached is refused, counted.
        if self.surface_caches.shaped() && !private && !cached {
            let block = pages.block_offset;
            let asked = planes.as_deref().map(|planes| {
                surface_pages::SurfaceViews::cache_unmade(
                    views,
                    &self.platform,
                    pages,
                    runs,
                    planes,
                    settle,
                )
            });
            return match asked {
                Some(None) => None,
                Some(Some(true)) => Some(RGFX_STATUS_CACHE),
                Some(Some(false)) | None => Some(self.refuse_uncached(device, block)),
            };
        }
        // An ask whose textures would lie in place over no buffer of its pages the device makes
        // is answered that it needs a device cache with no view made, which the answer would let
        // go of unused; where its runs fail a view's checks, the view's path refuses them.
        if let Some(planes) = &planes
            && let Some(ram) =
                surface_pages::SurfaceViews::ram_runs(views, &self.platform, pages, runs)
            && let Some(why) = device.surface_pages_never_in_place(planes, &ram)
        {
            let block = pages.block_offset;
            match surface_pages::SurfaceViews::cache_unmade(
                views,
                &self.platform,
                pages,
                runs,
                planes,
                settle,
            ) {
                None => return None,
                Some(true) => {
                    log::debug!(
                        target: "reims_vgpu::graphics::surface_pages",
                        "the IOSurface block at {block:#x} needs a device cache, with no view \
                         made: {why}"
                    );
                    return Some(RGFX_STATUS_CACHE);
                }
                Some(false) => {}
            }
        }
        let by_runs = cached && self.copies_by_runs(device);
        let made = if private {
            Ok(surface_pages::SurfaceViews::private_pages(
                views,
                &self.platform,
                pages,
                runs,
                (access, surface_pages::whys::of_flags(flags)),
                settle,
            ))
        } else {
            surface_pages::SurfaceViews::surface_pages(
                views,
                &self.platform,
                device,
                pages,
                runs,
                settle,
                by_runs,
                planes.is_some(),
            )
        };
        let status = match made {
            Ok(None) => return None,
            Ok(Some(Ok(()))) if private => {
                self.record_pages(pages.block_offset);
                self.uncache_surface(device, pages.block_offset);
                RGFX_STATUS_OK
            }
            Ok(Some(Err(surface_pages::PagesRefusal::NoRoom))) => {
                let mut v = views.lock();
                v.asked(surface_pages::Asked::Room);
                // The cache the block's cached `SURFACE_PAGES` makes copies out the texels alone.
                if let Some(planes) = planes {
                    v.laid_out(pages.block_offset, planes);
                }
                drop(v);
                log::debug!(
                    target: "reims_vgpu::graphics::surface_pages",
                    "the IOSurface block at {:#x} needs a device cache: no room for its view's \
                     {} runs",
                    pages.block_offset,
                    runs.len()
                );
                RGFX_STATUS_CACHE
            }
            Ok(Some(Ok(()))) => match planes {
                Some(planes) if !self.asks_cache(device, pages.block_offset, &planes) => {
                    RGFX_STATUS_CACHE
                }
                _ => {
                    self.cache_surface(device, pages.block_offset, runs, cached, carried);
                    // In the per-shape form a block the platform made no cache for is refused,
                    // as one named uncached is (`surface_shapes`).
                    if self.surface_caches.shaped() && !self.surface_caches.has(pages.block_offset)
                    {
                        self.refuse_uncached(device, pages.block_offset)
                    } else {
                        RGFX_STATUS_OK
                    }
                }
            },
            Ok(Some(Err(why))) => {
                // In the per-shape form a block named cached takes its cache with its pages
                // copied where the host has them mapped, rather than a copy block whose textures
                // would be no shape's (`surface_shapes`); runs that are not the surface's bytes
                // in whole guest pages, or with no guest RAM to map, are refused still.
                let copyable = !matches!(
                    why,
                    surface_pages::PagesRefusal::NoMemoryMap
                        | surface_pages::PagesRefusal::PageSize
                        | surface_pages::PagesRefusal::Unaligned
                        | surface_pages::PagesRefusal::Length
                );
                if self.surface_caches.shaped()
                    && cached
                    && !private
                    && copyable
                    && let Some(status) =
                        self.cache_copied(device, pages, runs, carried, &format!("{why:?}"))
                {
                    return Some(status);
                }
                self.uncache_surface(device, pages.block_offset);
                log::warn!(
                    target: "reims_vgpu::graphics", kind:? = why;
                    "the IOSurface block of {:#x} bytes at {:#x}: no view of its {:#x} bytes in \
                     {} runs ({why:?}); the surface takes a copy block",
                    pages.block_size, pages.block_offset, pages.length, runs.len()
                );
                RGFX_STATUS_REFUSED
            }
            Err(raise) => {
                if self.surface_caches.shaped()
                    && cached
                    && !private
                    && let Some(status) = self.cache_copied(
                        device,
                        pages,
                        runs,
                        carried,
                        &format!("the platform raised at the buffer over its view: {raise:?}"),
                    )
                {
                    return Some(status);
                }
                self.uncache_surface(device, pages.block_offset);
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "the IOSurface block of {:#x} bytes at {:#x}: the platform raised at the \
                     buffer over its view ({raise:?}); the surface takes a copy block",
                    pages.block_size, pages.block_offset
                );
                RGFX_STATUS_REFUSED
            }
        };
        Some(status)
    }

    /// [`Self::carry_out_surface_pages`] of a deferred block ([`RGFX_SURFACE_PAGES_DEFERRED`]) or
    /// of its pages ([`RGFX_SURFACE_PAGES_ATTACH`]), each marked [`RGFX_SURFACE_PAGES_CACHED`] too
    /// ([`surface_cache`]):
    /// - a deferred block, with no runs, gets a device cache of zeros and no view, any view it had
    ///   going, made and its surface's first plane placed as the `layout` the message carries
    ///   gives it ([`carried_layout`]): [`RGFX_STATUS_OK`], else [`RGFX_STATUS_REFUSED`] with no
    ///   cache and no view, where the deferred caches' budget has no room or the platform made
    ///   none, and the kext then names the block's pages as any block's. On a device that offers
    ///   `SURFACE_DEFERRED_ASK` (its GPU shares the CPU's memory) the block asks
    ///   ([`RGFX_SURFACE_PAGES_ASK_CACHE`]) with its surface's `layout`, and is deferred only
    ///   where textures over the pages it comes to have would lie in place over none the device
    ///   makes ([`GpuDevice::fresh_surface_never_in_place`]), so its pages, once named, would
    ///   take a device cache all the same; any other is [`RGFX_STATUS_REFUSED`], counted, with
    ///   nothing made, and the kext then names its pages asking, as any block's;
    /// - its pages, found by the block whatever context sends them (the maker's may have closed),
    ///   get a view, which the cache takes, keeping its bytes: [`RGFX_STATUS_OK`]. Where the host
    ///   makes no view of them, or no buffer over it, the cache takes them copied, through the
    ///   host's mapping of the guest's RAM ([`surface_cache`]'s module doc): [`RGFX_STATUS_OK`]
    ///   too. [`RGFX_STATUS_REFUSED`], with the cache as it was and its pages not named, only
    ///   where the runs are not the surface's bytes of guest RAM the host maps;
    ///   [`RGFX_STATUS_INVALID_ARGUMENT`] for a block with no deferred cache whose pages are not
    ///   named, with no view made.
    ///
    /// A deferral may carry its surface's resident pages, where the device offers
    /// `SURFACE_DEFERRED_CARRY`: its runs are the surface's bytes in order, those of pages that
    /// are not resident [`RGFX_PAGE_RUN_ZEROS`], and its cache owes a first fill of the others
    /// ([`surface_cache::CarriedPages`]).
    ///
    /// A message with both flags, or without `CACHED`, or a deferred block's with runs where the
    /// device offers no `SURFACE_DEFERRED_CARRY`, or with runs that are not whole guest pages
    /// summing to the surface, in the guest's RAM the host maps, or that carry none, is
    /// [`RGFX_STATUS_INVALID_ARGUMENT`], and changes nothing; so is a deferred block's that asks
    /// where the device offers no `SURFACE_DEFERRED_ASK`, or with a layout that does not lie in
    /// its bytes, or that does not ask where the device offers it, and pages that ask. `None`,
    /// with nothing made, where the device was reset since `settle` began it.
    ///
    /// [`GpuDevice::fresh_surface_never_in_place`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::fresh_surface_never_in_place
    fn deferred_surface_pages(
        &self,
        device: &P::Device,
        pages: &RgfxSurfacePages,
        runs: &[RgfxPageRun],
        flags: u32,
        layout: Option<&RgfxSurfacePagesLayout>,
        settle: &worker::Settle,
    ) -> Option<u32> {
        let block = pages.block_offset;
        let deferred = flags & RGFX_SURFACE_PAGES_DEFERRED != 0;
        let attach = flags & RGFX_SURFACE_PAGES_ATTACH != 0;
        let cached = flags & RGFX_SURFACE_PAGES_CACHED != 0;
        let private = flags & RGFX_SURFACE_PAGES_PRIVATE != 0;
        let ask = flags & RGFX_SURFACE_PAGES_ASK_CACHE != 0;
        let (asks, carries) = {
            let caches = self.surface_caches.lock();
            (caches.deferred_asks(), caches.deferred_carries())
        };
        if !cached
            || private
            || (deferred && attach)
            || (deferred && !runs.is_empty() && !carries)
            || (attach && ask)
            || (deferred && ask != asks)
        {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: a SURFACE_PAGES of {} runs with flags \
                 {flags:#x}, not a deferred block's nor its pages': refused",
                runs.len()
            );
            return Some(RGFX_STATUS_INVALID_ARGUMENT);
        }
        let views = &self.shared.surface_views;
        if deferred {
            // An ask's layout, which must lie in the surface's bytes; the block is deferred only
            // where its textures would lie in place over none of the pages it may come to have.
            let planes = match (ask, layout) {
                (false, _) => None,
                (true, layout) => {
                    let Some(planes) =
                        layout.and_then(|l| surface_pages::layout_planes(l, pages.length))
                    else {
                        log::warn!(
                            target: "reims_vgpu::graphics",
                            "the IOSurface block at {block:#x}: asked to be deferred with no \
                             layout, or one that does not lie in its {:#x} bytes: refused",
                            pages.length
                        );
                        return Some(RGFX_STATUS_INVALID_ARGUMENT);
                    };
                    let Some(why) = device.fresh_surface_never_in_place(&planes, pages.length)
                    else {
                        self.surface_caches.lock().deferred_in_place();
                        log::debug!(
                            target: "reims_vgpu::graphics::surface_pages",
                            "the IOSurface block at {block:#x}: not deferred, as its textures \
                             may lie in place over the pages it comes to have"
                        );
                        return Some(RGFX_STATUS_REFUSED);
                    };
                    log::debug!(
                        target: "reims_vgpu::graphics::surface_pages",
                        "the IOSurface block at {block:#x} is deferred, as it would need a \
                         device cache: {why}"
                    );
                    Some(planes)
                }
            };
            // The pages it carries, where it carries some.
            let (carried, host_pages) = if runs.is_empty() {
                (None, Vec::new())
            } else {
                let Some((carried, host_pages)) = self.carried_pages(runs, pages.length) else {
                    reims_vgpu_vulkan::answer::count_kind(CARRY_REFUSED);
                    reims_vgpu_vulkan::answer::count_kind_by(CARRY_REFUSED_BYTES, pages.length);
                    log::warn!(
                        target: "reims_vgpu::graphics",
                        "the IOSurface block at {block:#x}: deferred carrying {} runs that are \
                         not whole guest pages summing to its {:#x} bytes in the guest's RAM, or \
                         carry none: refused ({CARRY_REFUSED})",
                        runs.len(),
                        pages.length
                    );
                    return Some(RGFX_STATUS_INVALID_ARGUMENT);
                };
                (Some(carried), host_pages)
            };
            if !surface_pages::SurfaceViews::deferred(views, block, settle) {
                return None;
            }
            // An ask's planes lay out its cache; else the layout the block carries places it.
            let layout = match (planes, layout) {
                (Some(planes), _) => surface_cache::CacheLayout::Asked(planes),
                (None, Some(layout)) => carried_layout(block, layout, pages.length),
                (None, None) => surface_cache::CacheLayout::Unknown,
            };
            let made = self.surface_caches.make_deferred(
                device,
                block,
                pages.length,
                pages.block_size,
                layout,
                carried,
                host_pages,
            );
            return Some(match made {
                Ok(true) => RGFX_STATUS_OK,
                Ok(false) => RGFX_STATUS_REFUSED,
                Err(raise) => {
                    log::warn!(
                        target: "reims_vgpu::graphics", kind:% = raise;
                        "the IOSurface block at {block:#x}: the platform raised at its \
                         deferred device cache ({raise:?}); its pages are named instead"
                    );
                    RGFX_STATUS_REFUSED
                }
            });
        }
        if self.surface_caches.lock().unattached(block).is_none() {
            log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: its pages named as a deferred block's, and it \
                 has no deferred device cache without pages: refused"
            );
            return Some(RGFX_STATUS_INVALID_ARGUMENT);
        }
        let made = surface_pages::SurfaceViews::surface_pages(
            views,
            &self.platform,
            device,
            pages,
            runs,
            settle,
            self.copies_by_runs(device),
            false,
        );
        // Runs that are not whole guest pages summing to the surface, or with no guest RAM to map,
        // are refused; pages the host made no view of, or no buffer over, are copied instead.
        let copyable = !matches!(
            made,
            Ok(Some(Err(surface_pages::PagesRefusal::NoMemoryMap
                | surface_pages::PagesRefusal::PageSize
                | surface_pages::PagesRefusal::Unaligned
                | surface_pages::PagesRefusal::Length)))
        );
        let why = match made {
            Ok(None) => return None,
            Ok(Some(Ok(()))) => {
                let (named, host_pages) = {
                    let views = views.lock();
                    let named = match (views.view(block), views.by_runs(block)) {
                        (Some(view), _) => Some(surface_cache::Named::View(view)),
                        (None, Some((runs, unmade))) => {
                            Some(surface_cache::Named::Runs(runs, unmade))
                        }
                        (None, None) => None,
                    };
                    (named, views.host_runs(runs))
                };
                let attached = match named {
                    Some(named) => self.surface_caches.attach(device, block, named, host_pages),
                    None => Ok(Some(false)),
                };
                match attached {
                    Ok(Some(true)) => return Some(RGFX_STATUS_OK),
                    Ok(Some(false)) => {
                        "no buffer over its view, or a view shorter than the cache".into()
                    }
                    Ok(None) => return Some(RGFX_STATUS_INVALID_ARGUMENT),
                    Err(raise) => {
                        format!("the platform raised at the buffer over its view ({raise:?})")
                    }
                }
            }
            Ok(Some(Err(why))) => format!("no view of its pages ({why:?})"),
            Err(raise) => format!("the platform raised at its view ({raise:?})"),
        };
        if copyable {
            let (copied, host_pages) = {
                let views = views.lock();
                (views.host_pages_in_order(runs), views.host_runs(runs))
            };
            let taken = copied.map(|c| self.surface_caches.attach_copied(block, &c, host_pages));
            match taken {
                Some(Some(true)) => {
                    log::warn!(
                        target: "reims_vgpu::graphics", kind:% = why;
                        "the IOSurface block at {block:#x}: its deferred device cache took its {} \
                         runs copied, the host's CPU moving its bytes: {why}",
                        runs.len()
                    );
                    return Some(RGFX_STATUS_OK);
                }
                Some(None) => return Some(RGFX_STATUS_INVALID_ARGUMENT),
                Some(Some(false)) | None => {}
            }
        }
        log::warn!(
            target: "reims_vgpu::graphics", kind:% = why;
            "the IOSurface block at {block:#x}: its deferred device cache took none of its {} \
             runs: {why}; the cache keeps its bytes, its pages not named",
            runs.len()
        );
        Some(RGFX_STATUS_REFUSED)
    }

    /// The pages a carrying deferral's `runs` carry, of a surface of `length` bytes
    /// ([`Self::deferred_surface_pages`]): the guest pages of the runs that are not
    /// [`RGFX_PAGE_RUN_ZEROS`], in runs of pages that follow one another both in the surface and
    /// in the host's mapping of the guest's RAM, each as the surface's byte it starts at, its host
    /// address in the guest's RAM and its bytes; and their host addresses as runs, which the cache
    /// watches. `None` where a run is not whole guest pages, they do not sum to the surface's bytes
    /// in whole pages, a page lies outside the guest's RAM the host maps, or none is carried.
    fn carried_pages(
        &self,
        runs: &[RgfxPageRun],
        length: u64,
    ) -> Option<(surface_cache::CarriedPages, Vec<std::ops::Range<u64>>)> {
        let page = surface_pages::GUEST_PAGE;
        let whole = length.checked_next_multiple_of(page)?;
        let mut at = 0u64;
        let mut carried: Vec<(u64, HostPtr, u64)> = Vec::new();
        let mut named = Vec::new();
        let views = self.shared.surface_views.lock();
        for run in runs {
            if run.length == 0 || !run.length.is_multiple_of(page) {
                return None;
            }
            if run.address != RGFX_PAGE_RUN_ZEROS {
                if !run.address.is_multiple_of(page) {
                    return None;
                }
                let mut from = at;
                for (host, bytes) in views.host_pages_in_order(std::slice::from_ref(run))? {
                    // A page that follows the one before it both in the surface and in the
                    // host's mapping of the guest's RAM extends its run: one copy fills it.
                    match carried.last_mut() {
                        Some((start, first, so_far))
                            if *start + *so_far == from && first.wrapping_add(*so_far) == host =>
                        {
                            *so_far += bytes;
                        }
                        _ => carried.push((from, host, bytes)),
                    }
                    from += bytes;
                }
                named.push(*run);
            }
            at = at.checked_add(run.length)?;
        }
        if at != whole {
            return None;
        }
        let host_pages = views.host_runs(&named);
        drop(views);
        Some((
            surface_cache::CarriedPages::new(carried, whole)?,
            host_pages,
        ))
    }

    /// Gives the block at `block`, whose view of `runs` was just made, or which is named by its
    /// runs, a device cache where the kext marked it `cached` ([`surface_cache`]); else the block
    /// keeps its view alone, and its buffers lie over the pages. A block named by its runs that gets no cache takes its view now.
    /// The cache is laid out as the kext's ask gave its surface, where it asked; else as
    /// `carried`, what its message's layout gave ([`carried_layout`],
    /// [`surface_cache::CacheLayout`]).
    fn cache_surface(
        &self,
        device: &P::Device,
        block: u64,
        runs: &[RgfxPageRun],
        cached: bool,
        carried: surface_cache::CacheLayout,
    ) {
        if !cached {
            self.uncache_surface(device, block);
            return;
        }
        let (view, by_runs, pages, layout) = {
            let mut views = self.shared.surface_views.lock();
            (
                views.view(block),
                views.by_runs(block),
                views.host_runs(runs),
                views.take_layout(block),
            )
        };
        let layout = match layout {
            Some(planes) => surface_cache::CacheLayout::Asked(planes),
            None => carried,
        };
        // The CPU's generation the kext wrote into the block's header as it cached the block, or
        // since, which the cache's first fill is of.
        let generation = surface_cache::cpu_generation(&self.shared.region, block).unwrap_or(0);
        let (made, length) = match (view, by_runs) {
            (Some(view), _) => (
                (self.surface_caches).make(device, block, &view, pages, generation, layout),
                view.length(),
            ),
            (None, Some((runs, unmade))) => {
                let length = unmade.length();
                let made = self.surface_caches.make_by_runs(
                    device,
                    block,
                    runs,
                    Arc::clone(&unmade),
                    pages,
                    generation,
                    layout,
                );
                if !matches!(made, Ok(true)) {
                    self.view_by_runs(device, block, &unmade);
                }
                (made, length)
            }
            (None, None) => return,
        };
        match made {
            Ok(true) => {}
            Ok(false) => log::warn!(
                target: "reims_vgpu::graphics",
                "the IOSurface block at {block:#x}: no device cache of its {length:#x} bytes \
                 (none made, or past the caches' budget); its buffers lie over its pages"
            ),
            Err(raise) => log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "the IOSurface block at {block:#x}: the platform raised at its device cache \
                 ({raise:?}); its buffers lie over its pages"
            ),
        }
    }

    /// Whether the block at `block`, just given its view in place, stays in place, its surface's
    /// planes laid out as `planes` ([`RGFX_SURFACE_PAGES_ASK_CACHE`]): where the device answers
    /// that a texture over the view would not lie in place for some access, where one over a
    /// device cache would ([`GpuDevice::surface_pages_in_place`]), the block's view is taken
    /// back, the cache of views keeping it for the block's cached `SURFACE_PAGES` to come, and
    /// false is returned, for the answer [`RGFX_STATUS_CACHE`]; the device's verdict not known
    /// yet keeps it in place, counted apart.
    ///
    /// [`GpuDevice::surface_pages_in_place`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::surface_pages_in_place
    fn asks_cache(&self, device: &P::Device, block: u64, planes: &[PagesPlane]) -> bool {
        let views = &self.shared.surface_views;
        let Some(import) = views.lock().import_of(block) else {
            return true;
        };
        let answer = device.surface_pages_in_place(&import, planes);
        drop(import);
        let mut v = views.lock();
        match answer {
            PagesInPlace::Yes => {
                v.asked(surface_pages::Asked::InPlace);
                true
            }
            PagesInPlace::Pending => {
                v.asked(surface_pages::Asked::Pending);
                true
            }
            PagesInPlace::No(why) => {
                v.asked(surface_pages::Asked::Cache);
                let released = v.released(block);
                // The cache the block's cached `SURFACE_PAGES` makes copies out the texels alone.
                v.laid_out(block, planes.to_vec());
                drop(v);
                drop(released);
                log::debug!(
                    target: "reims_vgpu::graphics::surface_pages",
                    "the IOSurface block at {block:#x} needs a device cache: {why}"
                );
                false
            }
        }
    }

    /// The block at `block`, named by its runs and given no device cache, takes the view
    /// `unmade` makes, which its buffers then lie over; one not made leaves the block with
    /// none, and its buffers are refused.
    fn view_by_runs(&self, device: &P::Device, block: u64, unmade: &surface_pages::Unmade<P>) {
        match unmade.make(device) {
            Ok(Ok((view, import))) => {
                self.shared.surface_views.lock().viewed(block, view);
                // The view's buffers hold it; the import's buffer goes on the views' let-go
                // worker, where it may be the last hold of the import (none where the caches'
                // copies are staged).
                if let Some(import) = import {
                    (self.shared.views_let_go).drop_later_unbounded(block, block, import);
                }
            }
            Ok(Err(why)) => log::warn!(
                target: "reims_vgpu::graphics", kind:? = why;
                "the IOSurface block at {block:#x}: no device cache, and no view of its pages \
                 ({why:?}); its buffers are refused"
            ),
            Err(raise) => log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "the IOSurface block at {block:#x}: no device cache, and the platform raised at \
                 the buffer over its view ({raise:?}); its buffers are refused"
            ),
        }
    }

    /// The block at `block`, named again without a cache, loses any it had, as at a release: what
    /// a buffer wrote of it goes into the pages first ([`surface_cache`]), and the cache is let
    /// go of on the let-go worker.
    fn uncache_surface(&self, device: &P::Device, block: u64) {
        if !self.surface_caches.lock().has(block) {
            return;
        }
        match self.surface_caches.released(device, block, Box::new(|| {})) {
            Ok(Some(cache)) => self.shared.let_go_worker.drop_later(block, block, cache),
            Ok(None) => {}
            Err(raise) => log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "the IOSurface block at {block:#x}: the platform raised at the copy of its device \
                 cache into its pages ({raise:?})"
            ),
        }
    }

    /// `SURFACE_DOWNLOAD` of the block at `block`: its device cache written into the surface's
    /// pages, after every command buffer that used it ([`surface_cache`]), with no wait here for
    /// one still walked; `done` once the pages hold it, at once where the block has no cache or
    /// nothing wrote it since its last copy, or `failed` where the platform raised at the copy.
    pub(crate) fn surface_download(
        &self,
        device: &P::Device,
        block: u64,
        done: Box<dyn FnOnce() + Send>,
        failed: Box<dyn FnOnce(Raise) + Send>,
    ) {
        let asked = self.platform.clock().now_mono();
        self.settle_surface(block);
        let (ran, trace, done) = self.timed("SURFACE_DOWNLOAD", block, asked, done);
        let region = Arc::clone(&self.shared.region);
        (self.surface_caches).download(device, block, region, ran, trace, done, failed);
    }

    /// [`Self::surface_download`] where it waits for nothing and commits no copy now
    /// ([`surface_cache::Caches::try_download`]): the block's `SURFACE_PAGES` settled, and the
    /// caches' lock free. Whether it was carried out; where not, `done` and `failed` are dropped
    /// ungiven, for the download to be asked again on the block's lane.
    pub(crate) fn try_surface_download(
        &self,
        device: &P::Device,
        block: u64,
        done: Box<dyn FnOnce() + Send>,
        failed: Box<dyn FnOnce(Raise) + Send>,
    ) -> bool {
        if self.shared.unsettled.any(std::iter::once(block)) {
            return false;
        }
        let asked = self.platform.clock().now_mono();
        let (ran, trace, done) = self.timed("SURFACE_DOWNLOAD", block, asked, done);
        let region = Arc::clone(&self.shared.region);
        (self.surface_caches).try_download(device, block, region, ran, trace, done, failed)
    }

    /// `done`, the answer of a `what` (`SURFACE_DOWNLOAD` or `BLOCK_RELEASE`) of the block at
    /// `block` asked at `asked` and now let past the block's `SURFACE_PAGES`, timed; what its
    /// copy out of the block's device cache runs as it is carried out, once the command buffers
    /// that may write the cache have finished ([`surface_cache::Caches::download`]); and the
    /// trace the copy keeps of what it then waited for. An answer that comes [`SLOW_ANSWER`] or
    /// more after it was asked is counted and logged, with the cache's planes and bytes, how
    /// long it waited for the `SURFACE_PAGES`, for those buffers, and then for its copy into the
    /// pages, that copy phase split as [`surface_cache::CopySplit`] gives it: before the GPU had
    /// run the copy (the GPU's wait for the command buffers that used the cache, and the
    /// transfer queue's work before it), the GPU's run of the copy, and the CPU's copy of a
    /// staging buffer after it. Diagnostics only.
    fn timed(
        &self,
        what: &'static str,
        block: u64,
        asked: MonoTime,
        done: surface_cache::Answer,
    ) -> (
        surface_cache::Answer,
        Arc<surface_cache::CopyTrace>,
        surface_cache::Answer,
    ) {
        let settled = self.platform.clock().now_mono();
        let ran_at = Arc::new(AtomicU64::new(settled.as_nanos()));
        let platform = Arc::clone(&self.platform);
        let ran: surface_cache::Answer = {
            let (platform, ran_at) = (Arc::clone(&platform), Arc::clone(&ran_at));
            Box::new(move || {
                ran_at.store(platform.clock().now_mono().as_nanos(), Ordering::Relaxed);
            })
        };
        let trace = Arc::new(surface_cache::CopyTrace::new({
            let platform = Arc::clone(&platform);
            Arc::new(move || platform.clock().now_mono())
        }));
        let traced = Arc::clone(&trace);
        let slow = Arc::clone(&self.shared.slow_answers);
        let last = Arc::clone(&self.shared.last_slow_copy);
        let done = Box::new(move || {
            let answered = platform.clock().now_mono();
            let took = answered.saturating_duration_since(asked);
            if took >= SLOW_ANSWER {
                slow.fetch_add(1, Ordering::Relaxed);
                let ran = MonoTime::from_nanos(ran_at.load(Ordering::Relaxed));
                let copy = answered.saturating_duration_since(ran);
                let split = traced.split(copy);
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = what;
                    "the IOSurface block at {block:#x}{}: a {what} answered {} ms after it was \
                     asked: {} ms for its SURFACE_PAGES, {} ms behind the command buffers that \
                     may write its device cache, then {} ms for its copy into the pages{}",
                    slow_cache(&split),
                    took.as_millis(),
                    settled.saturating_duration_since(asked).as_millis(),
                    ran.saturating_duration_since(settled).as_millis(),
                    copy.as_millis(),
                    slow_copy(&split),
                );
                *last.lock() = Some(split);
            }
            done();
        });
        (ran, trace, done)
    }

    /// The `SURFACE_DOWNLOAD`s and `BLOCK_RELEASE`s answered [`SLOW_ANSWER`] or more after they
    /// were asked ([`Self::timed`]).
    #[cfg(test)]
    pub(crate) fn slow_answers(&self) -> u64 {
        self.shared.slow_answers.load(Ordering::Relaxed)
    }

    /// The copy phase of the last of [`Self::slow_answers`], split.
    #[cfg(test)]
    pub(crate) fn last_slow_copy(&self) -> Option<surface_cache::CopySplit> {
        *self.shared.last_slow_copy.lock()
    }

    /// [`Self::block_released_keeping`], with nothing kept until the block's view is let go of.
    #[cfg(test)]
    pub(crate) fn block_released(
        &self,
        device: &P::Device,
        offset: u64,
        flags: u32,
        settled: impl FnOnce(),
        done: Box<dyn FnOnce() + Send>,
        failed: Box<dyn FnOnce(Raise) + Send>,
    ) {
        self.block_released_keeping(device, offset, flags, settled, done, failed, Box::new(()));
    }

    /// The block at `offset` was released, its `RGFX_BLOCK_RELEASE_*` `flags`: its surface view,
    /// if any, goes once the buffers over it have, and its device cache once the pages hold what
    /// a command buffer wrote of it, whether its surface had a client left or not
    /// ([`RGFX_BLOCK_RELEASE_NO_CLIENT`](reims_vgpu_graphics::wire::RGFX_BLOCK_RELEASE_NO_CLIENT), which
    /// is only counted). Where nothing but the kext held the surface
    /// ([`RGFX_BLOCK_RELEASE_UNHELD`](reims_vgpu_graphics::wire::RGFX_BLOCK_RELEASE_UNHELD)) the cache
    /// goes uncopied. There is no wait here for a buffer still walked; `done` then, or `failed`
    /// where the platform raised at the copy ([`surface_cache`]). The block's hold of its view, and
    /// the views its release pushed out of the cache, are let go of on the views' let-go worker,
    /// where they may be the last of an import or a mapping, deferred there past its bound, this
    /// thread going on at once ([`views_let_go`]), and its cache on the let-go worker, each behind
    /// none of the surface worker's jobs: a burst of releases' views or caches, whose drops may
    /// take a while each, keeps no `SURFACE_PAGES` waiting for a thread. `settled` is told on this
    /// thread once the block's `SURFACE_PAGES` settled, for a slow answer's split (`slow_answers`).
    /// `kept` is let go of once the block's hold of its view is: a pages block's view, kept in the
    /// cache or let go of, has its import forgotten by the platform that knows it as a block before
    /// then, here or as the view goes ([`surface_pages`], "Pages blocks"), so the release's answer,
    /// which the caller has `kept` hold, comes after it.
    #[expect(
        clippy::too_many_arguments,
        reason = "a release's parts, and what waits for its view"
    )]
    pub(crate) fn block_released_keeping(
        &self,
        device: &P::Device,
        offset: u64,
        flags: u32,
        settled: impl FnOnce(),
        done: Box<dyn FnOnce() + Send>,
        failed: Box<dyn FnOnce(Raise) + Send>,
        kept: Box<dyn Send>,
    ) {
        let asked = self.platform.clock().now_mono();
        self.settle_surface(offset);
        settled();
        let (ran, trace, done) = self.timed("BLOCK_RELEASE", offset, asked, done);
        let gone = (self.shared.surface_views.lock()).released(offset);
        match gone {
            // The view first, then what waits for it, out of the views above, under their lock,
            // and handed over with none held: past the views' let-go worker's bound it is
            // deferred there, and this thread goes on ([`views_let_go`]).
            Some(gone) => {
                let bytes = gone.bytes();
                (self.shared.views_let_go).release_later(offset, offset, bytes, (gone, kept));
            }
            None => drop(kept),
        }
        // What the host's video devices made of the block's memory goes with its life.
        drop(self.shared.block_lives.lock().remove(&offset));
        let worker = Arc::clone(&self.shared.let_go_worker);
        let let_go = Box::new(move |cache| worker.drop_later(offset, offset, cache));
        let region = Arc::clone(&self.shared.region);
        let now: surface_cache::Now = {
            let platform = Arc::clone(&self.platform);
            Arc::new(move || platform.clock().now_mono())
        };
        (self.surface_caches).release(
            device, offset, flags, region, ran, trace, done, failed, let_go, now,
        );
    }

    /// Fills the device cache of the block the texture a present of IOSurface `iosurface_id`
    /// shows lies in, where it holds an older CPU generation than `generation` ([`surface_cache`]):
    /// the wait for the fill, which the present makes; `None` where it need wait for none.
    pub(crate) fn fill_presented(
        &self,
        device: &P::Device,
        iosurface_id: u32,
        generation: u64,
    ) -> RaiseResult<Option<FillWait>> {
        let shown = (self.shared.surfaces.lock().by_surface.get(&iosurface_id))
            .and_then(|textures| textures.last().copied());
        let block = shown.and_then(|obj_id| {
            self.context_state(context_of(obj_id))?
                .with_live(obj_id, |e| e.span)
                .flatten()
                .map(|(at, _)| at)
        });
        match block {
            Some(block) => {
                self.settle_surface(block);
                self.surface_caches.fill_now(device, block, generation)
            }
            None => Ok(None),
        }
    }

    /// The CPU's generation of IOSurface `iosurface_id`, as the kext last wrote it in its cached
    /// block's header: what a present of it now shows ([`Self::fill_presented`]).
    pub(crate) fn surface_generation(&self, iosurface_id: u32) -> Option<u64> {
        let obj_id = self.surface_textures(iosurface_id).last().copied()?;
        let (block, _) = self
            .context_state(context_of(obj_id))?
            .with_live(obj_id, |e| e.span)
            .flatten()?;
        surface_cache::cpu_generation(&self.shared.region, block)
    }

    /// Has each fill of a device cache tell `hook` as it finishes: the host's presents that wait
    /// for one ([`Self::fill_presented`]).
    pub(crate) fn on_fill_done(&self, hook: FillHook) {
        self.surface_caches.on_fill_done(hook);
    }

    /// Sets the sink the decoder hands each command buffer's completion record to
    /// once its work finishes (the ring loop's, writing the queue's completion
    /// ring).
    /// What follows each record is run as soon as `sink` returns.
    /// A completion posted at its decode goes to `sink` too, with no end told
    /// ([`Self::set_finished_sink`]).
    #[cfg(test)]
    pub(crate) fn set_completion_sink(&mut self, sink: Arc<dyn Fn(RgfxCbComplete) + Send + Sync>) {
        let sink: CompletionSink = Arc::new(move |record, then: Then| {
            sink(record);
            then();
        });
        self.sinks.completion = Some(Arc::clone(&sink));
        self.sinks.ahead = Some(AheadSinks {
            post: sink,
            finished: Arc::new(|_| ()),
        });
    }

    /// Sets the sink told of the end of each command buffer whose completion was posted at its
    /// decode ([`AheadSinks::finished`]), after [`Self::set_completion_sink`].
    #[cfg(test)]
    pub(crate) fn set_finished_sink(&mut self, sink: FinishedSink) {
        if let Some(ahead) = &mut self.sinks.ahead {
            ahead.finished = sink;
        }
    }

    /// Sets the sink the decoder hands each shared event a command buffer signalled to, once the
    /// buffer's work finishes (the ring loop's, writing the queue's completion ring).
    /// What follows each record is run as soon as `sink` returns.
    #[cfg(test)]
    pub(crate) fn set_signal_sink(&mut self, sink: Arc<dyn Fn(RgfxEventSignalled) + Send + Sync>) {
        self.sinks.signal = Some(Arc::new(move |record, then: Then| {
            sink(record);
            then();
        }));
    }

    /// Sets the sink the decoder hands each command buffer's `CB_SCHEDULED` to once the buffer is
    /// scheduled (the ring loop's, writing the queue's completion ring).
    #[cfg(test)]
    pub(crate) fn set_scheduled_sink(&mut self, sink: ScheduledSink) {
        self.sinks.scheduled = Some(sink);
    }

    /// Sets the sink the decoder hands the `CB_SUBMITTED` of each command buffer that asks for it
    /// to once the buffer is submitted (the ring loop's, writing the queue's completion ring).
    #[cfg(test)]
    pub(crate) fn set_submitted_sink(&mut self, sink: SubmittedSink) {
        self.sinks.submitted = Some(sink);
    }

    /// Sets the sink the decoder hands each pipeline create's reflection reply to
    /// (the ring loop's, writing the queue's completion ring).
    #[cfg(test)]
    pub(crate) fn set_reflection_sink(&mut self, sink: ReflectionSink) {
        self.sinks.reflection = Some(sink);
    }

    /// Sets the context of the messages carried out next, which begin anew: the process that sent
    /// them, whose objects alone they may name. On ring 0 it is the context of the object a
    /// message creates or destroys, which the kext checked is the sender's; on a queue's ring, the
    /// queue's.
    #[cfg(test)]
    pub(crate) fn set_context(&mut self, context: Option<u32>) {
        self.end_message();
        self.context = context;
    }

    /// Queue `queue` was made, its ring's published seqnos read through `published`: a buffer of
    /// another queue that names one of its buffers past them waits for nothing
    /// ([`surface_order`]).
    pub(crate) fn surface_order_queue_made(&self, queue: u64, published: surface_order::Published) {
        self.shared
            .surface_order
            .lock()
            .queue_made(queue, published);
    }

    /// Queue `queue` was made, the seqnos of the command buffers its ring published read through
    /// `buffers`: a removal from its context's table waits for the commits of those published
    /// before it ([`tables`], "After the buffers posted before it").
    pub(crate) fn queue_buffers_made(&self, queue: u64, buffers: surface_order::Published) {
        (self.shared.surface_order.lock()).buffers_made(queue, buffers);
    }

    /// Queue `queue` was made, whether the device's reset ended it read through `stale`: the
    /// settle at a reset sets what other queues' buffers wait for of its timeline
    /// ([`surface_order::SurfaceOrder::release_at_reset`]).
    pub(crate) fn surface_order_reset_ends(&self, queue: u64, stale: surface_order::Stale) {
        (self.shared.surface_order.lock()).reset_ends(queue, stale);
    }

    /// What the order of IOSurface accesses did so far (for the tests).
    #[cfg(test)]
    pub(crate) fn surface_order_counts(&self) -> surface_order::OrderCounts {
        self.shared.surface_order.lock().counts()
    }

    /// What a removal from context `context`'s table waits for: the command buffers its queues'
    /// rings published before now and not yet committed ([`tables`], "After the buffers posted
    /// before it").
    fn uncommitted(&self, context: u32) -> Vec<tables::Pending> {
        let uncommitted = self.shared.surface_order.lock().uncommitted(context);
        (uncommitted.into_iter())
            .map(|(marks, seqno)| tables::Pending::new(marks, seqno))
            .collect()
    }

    /// [`Self::uncommitted`], for a make over `obj_id` in `context`'s table: nothing where the
    /// id names no live entry, which the make then replaces with none.
    fn uncommitted_over(&self, context: &Context<P>, obj_id: u64) -> Vec<tables::Pending> {
        match context.with_live(obj_id, |_| ()) {
            Some(()) => self.uncommitted(context.id),
            None => Vec::new(),
        }
    }

    /// Queue `queue_obj_id`, whose handle is `queue` where the host still holds it, is gone (its
    /// destroy, or its context's close): its end event goes where none of its buffers signalled it
    /// ([`Caches::queue_ended`]), and its surface timeline signals what other queues' buffers
    /// wait for of it, once the order's lock is let go of ([`surface_order::SurfaceOrder::ended`]).
    /// A refusal is logged, and the destroy goes on.
    fn queue_ended(&self, queue_obj_id: u64, queue: Option<&P::CommandQueue>) {
        self.surface_caches.queue_ended(queue_obj_id);
        let release = self.shared.surface_order.lock().ended(queue_obj_id);
        // What its context's table waits for of it is the views open now ([`tables`], "After the
        // buffers posted before it"), and a block's release waits for none of its buffers
        // ([`Self::drain_context_after_published`]).
        if let Some(state) = self.context_state(context_of(queue_obj_id)) {
            state.settle();
        }
        self.shared.settle_held_releases();
        if let Some(release) = release
            && let Err(raise) = refusing(|| release.signal(queue, &self.shared.commit_cancel))
        {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "queue {queue_obj_id:#x}'s surface timeline was ended, and its last signal \
                 faulted: {raise}"
            );
        }
    }

    /// Whether `obj_id` is the current context's to name (any where none is set).
    fn owned(&self, obj_id: u64) -> bool {
        self.context
            .is_none_or(|context| obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT == u64::from(context))
    }

    /// The state of context `context`, where it has any.
    fn context_state(&self, context: u32) -> Option<Arc<Context<P>>> {
        self.shared.contexts.lock().get(&context).cloned()
    }

    /// The state of context `context`, for a create of its own, made where it has none. A create
    /// of a context closed before opens it again ([`ClosedContexts::reopen`]): only a process
    /// given its number again posts one after the close, which empties the context's
    /// compiles and waits for its no-copy buffers first. Nothing else makes a state.
    fn context_made(&self, context: u32) -> Arc<Context<P>> {
        let made = self.context_made_if(context, || true);
        made.unwrap_or_else(|| unreachable!("a state is made where `live` holds"))
    }

    /// [`Self::context_made`], for a create carried out off its context's ring order (a compile's
    /// pipeline, an indirect command buffer made on its worker): where the context has no state,
    /// `live` answers, under the states' lock, whether the create is still to be stored, and
    /// where it is not, no state is made and `None` is answered. A close takes the context's
    /// state out under that lock, after it cancelled what it overtook, so such a create, ending
    /// after the close, makes the closed context no state again.
    fn context_made_if(
        &self,
        context: u32,
        live: impl FnOnce() -> bool,
    ) -> Option<Arc<Context<P>>> {
        let mut contexts = self.shared.contexts.lock();
        if let Some(state) = contexts.get(&context) {
            return Some(Arc::clone(state));
        }
        if !live() {
            return None;
        }
        self.shared.closed.reopen(context);
        let state = Arc::new(Context::new(context));
        contexts.insert(context, Arc::clone(&state));
        Some(state)
    }

    /// Makes the context of `obj_id`, a create's object, a state where it has none, in its lane's
    /// ring order, for a create carried out later off it ([`Self::store_late`]): a create of a
    /// context closed before opens it again here, as one carried out at once does.
    pub(crate) fn open_for_create(&self, obj_id: u64) {
        drop(self.context_made(context_of(obj_id)));
    }

    /// Whether the current context was closed before this message came, and has made no state
    /// since: what of it needs a state is owed nothing ([`DecodeError::ContextClosed`]).
    fn context_closed(&self) -> bool {
        self.context.is_some_and(|context| {
            self.context_state(context).is_none() && self.shared.closed.closed(context)
        })
    }

    /// How many contexts the decoder holds a state of.
    #[cfg(test)]
    pub(crate) fn context_states(&self) -> usize {
        self.shared.contexts.lock().len()
    }

    /// The entry of `obj_id` the message sees (its view of the object's context's table, taken
    /// at its first naming of an object there where not before; [`tables`]), where it is the
    /// current context's to name: a process names only its own objects, and an id of another's
    /// resolves to nothing (a bad reference where it is named).
    fn entry(&self, obj_id: u64) -> Option<&Entry<P>> {
        if let Some(at) = self.recent.get(obj_id) {
            // SAFETY: an entry a view of `views` found below, which the view lends for its own
            // life; the view stays there until the message ends, which empties the cache first.
            return Some(unsafe { at.as_ref() });
        }
        if !self.owned(obj_id) {
            return None;
        }
        let context = context_of(obj_id);
        let found = {
            let views = self.views.borrow();
            views
                .iter()
                .find(|v| v.context().id == context)
                .map(|v| v.get(obj_id).map(std::ptr::from_ref))
        };
        let found = match found {
            Some(found) => found,
            None => {
                let view = View::take(self.context_state(context)?);
                let found = view.get(obj_id).map(std::ptr::from_ref);
                self.views.borrow_mut().push(view);
                found
            }
        };
        let found = found.and_then(|p| NonNull::new(p.cast_mut()))?;
        self.recent.put(obj_id, found);
        // SAFETY: the view lends the entry for its own life, and it stays in `views` until the
        // handle drops or a message begins anew on it, which takes `&mut self`: so for `&self`'s.
        Some(unsafe { found.as_ref() })
    }

    /// The object `obj_id` names, where it is the current context's: a process names only its own
    /// objects, and an id of another's resolves to nothing (a bad reference where it is named).
    fn named(&self, obj_id: u64) -> Option<&ObjHandle<P>> {
        self.entry(obj_id).map(|e| &e.handle)
    }

    /// The counts of the command queue `obj_id` names, where it is one the current context may
    /// name.
    pub(super) fn queue_counts(&self, obj_id: u64) -> Option<&QueueCounts> {
        self.entry(obj_id)
            .filter(|e| matches!(e.handle, ObjHandle::CommandQueue(_)))
            .and_then(|e| e.queue.as_ref())
    }

    /// Counts a command buffer of queue `queue`'s among those that wait for a pipeline's compile
    /// until what it answers is dropped ([`QueueCounts::compiles`]); `None` for a queue the host
    /// does not hold.
    pub(crate) fn compiling(&self, queue: u64) -> Option<Arc<()>> {
        (self.queue_counts(queue)).map(|counts| Arc::clone(&counts.compiling))
    }

    /// Whether `len` bytes at region offset `offset` lie in one block the current context holds
    /// (`BLOCK_GRANT`, [`Region::held_by`]). With no context set (the decoder's own tests), or as
    /// an object is made again ([`Self::making_again`]), in the processes' part of the region,
    /// where the kext places their blocks: past the control rings, the device-info blob and the
    /// scanout ([`RGFX_CONTEXT_ALLOCATIONS_OFFSET`]), before the cursor's span at the end.
    fn in_own_block(&self, offset: u64, len: u64) -> bool {
        match self.holder() {
            Some(context) => self.region.held_by(context, offset, len),
            None => {
                let end = self.region.size().saturating_sub(RGFX_CURSOR_SPAN);
                offset >= RGFX_CONTEXT_ALLOCATIONS_OFFSET
                    && offset.checked_add(len).is_some_and(|e| e <= end)
            }
        }
    }

    /// The number of the Private block the current context holds that the `length` bytes at GPU
    /// address `pin` lie in (`PRIVATE_TAKE`), which the make's descriptor names to the platform
    /// (`BufferDesc::pin_block`): the object is a range of that block, a carve of the sender's
    /// own. `None` for no pin, a pin in no block the sender holds (the process's own pick, which
    /// the platform makes as one, outside every block: another process's block is never named
    /// for it, whatever address its guest picked), or a block of the host's pick, which has no
    /// number (the testkit platform's, which keeps every pin). With no current context (the
    /// decoder's own tests), or as an object is made again ([`Self::making_again`]), a block any
    /// context holds.
    pub(super) fn pin_block(&self, pin: Option<u64>, length: u64) -> Option<u64> {
        let (ledger, pin) = (self.shared.private.get()?, pin?);
        let block = ledger.block_of(self.holder(), pin, length)?;
        self.record_pin(pin, length);
        Some(block.get())
    }

    /// The `count` records of `stride` bytes from region offset `offset`, where they lie in one
    /// block the current context holds ([`Self::in_own_block`]), each with its first `taken`
    /// words swapped for 0 as it is copied ([`Region::take_records`]).
    fn take_own(&self, offset: u64, stride: u64, count: u64, taken: usize) -> Option<Vec<u8>> {
        match self.holder() {
            Some(context) => self
                .region
                .take_records_held(context, offset, stride, count, taken),
            None => {
                let len = stride.checked_mul(count)?;
                self.in_own_block(offset, len)
                    .then(|| self.region.take_records(offset, stride, count, taken))
                    .flatten()
            }
        }
    }

    /// Waits until the decoder's workers have no job left, for a quiesce whose rings have stopped
    /// taking messages. Each worker is waited for before those its jobs hand work to, so none is
    /// left a job by one waited for after it: the surface worker hands to the views' worker, the
    /// let-go worker and the views' let-go; the views' worker to the two let-gos; the closes'
    /// worker to the video sessions' and the two let-gos; the sessions' to the two let-gos; and
    /// the let-go worker to the views' let-go, which hands to none but itself. The caches' own
    /// threads are [`Self::buffers_in_flight`]'s, as command buffers' ends hand work to them.
    pub(crate) fn flush_workers(&self) {
        self.shared.surface_worker.flush();
        self.shared.view_worker.flush();
        self.shared.close_worker.flush();
        self.shared.video_worker.flush();
        self.shared.let_go_worker.flush();
        self.shared.views_let_go.flush();
    }

    /// How many command buffers of the guest's live queues have not completed, each until its
    /// completion handler has run ([`tables::QueueCounts::in_flight`]). Where none is left, the
    /// synchronized copies their handlers left to the caches' own threads have landed in the
    /// guest's pages, and each buffer's `CB_COMPLETE` is posted
    /// ([`surface_cache::SyncLanding::then`]).
    pub(crate) fn buffers_in_flight(&self) -> usize {
        let mut buffers = 0;
        for context in self.contexts_in_order() {
            context.for_each_live(|_, entry| {
                let queue = entry.queue.as_ref();
                buffers += queue.map_or(0, |q| q.in_flight.load(Ordering::Acquire));
            });
        }
        if buffers == 0 {
            let lands_out = self.surface_caches.lock().lands_out();
            lands_out.flush();
        }
        buffers
    }

    /// Downloads every live device-cached IOSurface into the guest's memory, each ended before the
    /// next. How many the platform refused: their pages may lack what the GPU wrote last.
    pub(crate) fn flush_all_surface_caches(&self, device: &P::Device) -> usize {
        use std::sync::atomic::AtomicUsize;

        use reims_vgpu_vulkan::core::sync::Condvar;

        let blocks = self.surface_caches.attached_live_blocks();
        let refused = Arc::new(AtomicUsize::new(0));
        for block in blocks {
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let failed = Arc::clone(&refused);
            let p_done = Arc::clone(&pair);
            let p_fail = Arc::clone(&pair);
            self.surface_download(
                device,
                block,
                Box::new(move || {
                    *p_done.0.lock() = true;
                    p_done.1.notify_all();
                }),
                Box::new(move |_| {
                    failed.fetch_add(1, Ordering::Relaxed);
                    *p_fail.0.lock() = true;
                    p_fail.1.notify_all();
                }),
            );
            let mut done = pair.0.lock();
            while !*done {
                pair.1.wait(&mut done);
            }
        }
        refused.load(Ordering::Relaxed)
    }

    /// Exports the resource-ID small-chunk grant table (0 = ungranted, ctx + 1 = granted to ctx).
    pub(crate) fn export_id_chunks(&self) -> Vec<u32> {
        self.shared
            .id_chunks
            .lock()
            .iter()
            .map(|c| c.map_or(0, |ctx| ctx.wrapping_add(1)))
            .collect()
    }

    /// Restores the resource-ID small-chunk grant table.
    pub(crate) fn import_id_chunks(&self, chunks: &[u32]) {
        let mut guard = self.shared.id_chunks.lock();
        let n = guard.len().min(chunks.len());
        for i in 0..n {
            guard[i] = if chunks[i] == 0 {
                None
            } else {
                Some(chunks[i].wrapping_sub(1))
            };
        }
    }

    /// Restores pre-suspend seqno watermarks for a restored command queue.
    pub(crate) fn restore_queue_watermark(&self, queue: u64, seqno: u64) {
        self.shared
            .surface_order
            .lock()
            .restore_queue_watermark(queue, seqno);
    }

    /// Replays a `SURFACE_PAGES` registration synchronously without sending a wire reply.
    pub(crate) fn replay_surface_pages(
        &self,
        device: &P::Device,
        pages: &reims_vgpu_graphics::wire::RgfxSurfacePages,
        runs: &[reims_vgpu_graphics::wire::RgfxPageRun],
        flags: u32,
        layout: Option<reims_vgpu_graphics::wire::RgfxSurfacePagesLayout>,
    ) -> Result<(), &'static str> {
        let settle = self.begin_surface_pages(pages.block_offset);
        let status = self.carry_out_surface_pages(device, pages, runs, flags, layout, &settle);
        drop(settle);
        match status {
            Some(RGFX_STATUS_OK) => Ok(()),
            other => {
                log::error!(
                    target: "reims_vgpu::graphics",
                    "snapshot replay: SURFACE_PAGES block {:#x} failed with status={other:?}",
                    pages.block_offset
                );
                Err("surface_pages replay failed")
            }
        }
    }

    /// What the guest holds here: the objects every context's table holds by kind ([`Census`]), and
    /// whether any block's pages are registered. `GraphicsDevice::snapshot_load` refuses while it
    /// holds either.
    pub(crate) fn held_for_snapshot(&self) -> (Census, bool) {
        let contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        let mut census = Census::default();
        for ctx in contexts {
            ctx.for_each_live(|_, entry| census.add(entry));
        }
        (census, self.shared.surface_views.lock().any_registered())
    }

    /// Exports live GPU values while quiesced: events, shared events, standalone buffers, and the
    /// bytes of the device caches of the blocks whose pages the kext has not named
    /// ([`surface_cache::Caches::export_unattached`]).
    pub(crate) fn export_live_values(
        &self,
        device: &P::Device,
        known_ranges: &[(u64, u64)],
    ) -> Result<LiveValues, &'static str> {
        let mut values = LiveValues::default();
        let mut first_err: Option<&'static str> = None;
        let mut contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        contexts.sort_by_key(|c| c.id);
        let in_known = |addr: u64| -> bool {
            addr != 0
                && known_ranges
                    .iter()
                    .any(|&(base, len)| addr >= base && addr < base.saturating_add(len))
        };
        for ctx in contexts {
            ctx.for_each_live(|id, entry| {
                if first_err.is_some() {
                    return;
                }
                match &entry.handle {
                    ObjHandle::Event(ev) => {
                        let val = device.event_signaled_value(ev);
                        if val > 0 {
                            values.events.push((id, val));
                        }
                    }
                    ObjHandle::SharedEvent(se) => {
                        let val = se.signaled_value();
                        if val > 0 {
                            values.shared_events.push((id, val));
                        }
                    }
                    ObjHandle::Buffer(buf)
                        if entry.span.is_none()
                            && entry.ram.is_none()
                            && !entry.over_cache
                            && !entry.over_view
                            && !in_known(buf.gpu_address()) =>
                    {
                        match device.read_standalone_buffer(buf) {
                            Ok(Some(bytes)) => values.buffers.push((id, bytes)),
                            Ok(None) => {}
                            Err(e) => {
                                log::error!(
                                    target: "reims_vgpu::graphics",
                                    "snapshot_save: buffer {id:#x} readback failed: {e}"
                                );
                                first_err = Some(e);
                            }
                        }
                    }
                    ObjHandle::VideoSession(hold) => match hold.session().saved() {
                        Some(bytes) => values.video_sessions.push((id, bytes)),
                        None => first_err = Some("a video session's stream is not whole"),
                    },
                    _ => {}
                }
            });
            if let Some(e) = first_err {
                return Err(e);
            }
        }
        values.surface_caches = self.surface_caches.export_unattached(device)?;
        Ok(values)
    }

    /// Restores live GPU values onto objects previously replayed into the decoder tables.
    pub(crate) fn import_live_values(
        &self,
        device: &P::Device,
        values: &LiveValues,
    ) -> Result<(), &'static str> {
        for &(id, val) in &values.events {
            let ctx = self
                .context_state(context_of(id))
                .ok_or("missing context for event")?;
            let ok = ctx
                .with_live(id, |entry| match &entry.handle {
                    ObjHandle::Event(ev) => device.event_restore_signaled_value(ev, val),
                    _ => false,
                })
                .unwrap_or(false);
            if !ok {
                log::error!(
                    target: "reims_vgpu::graphics",
                    "snapshot_load: failed to restore event {id:#x} value={val}"
                );
                return Err("event value restore failed");
            }
        }
        for &(id, val) in &values.shared_events {
            let ctx = self
                .context_state(context_of(id))
                .ok_or("missing context for shared event")?;
            let ok = ctx
                .with_live(id, |entry| match &entry.handle {
                    ObjHandle::SharedEvent(se) => se.set_signaled_value(val).is_ok(),
                    _ => false,
                })
                .unwrap_or(false);
            if !ok {
                log::error!(
                    target: "reims_vgpu::graphics",
                    "snapshot_load: failed to restore shared event {id:#x} value={val}"
                );
                return Err("shared event value restore failed");
            }
        }
        for (id, bytes) in &values.buffers {
            let ctx = self
                .context_state(context_of(*id))
                .ok_or("missing context for buffer")?;
            let ok = ctx
                .with_live(*id, |entry| match &entry.handle {
                    ObjHandle::Buffer(buf) => device.write_standalone_buffer(buf, bytes),
                    _ => false,
                })
                .unwrap_or(false);
            if !ok {
                log::error!(
                    target: "reims_vgpu::graphics",
                    "snapshot_load: failed to restore buffer {id:#x} ({} bytes)",
                    bytes.len()
                );
                return Err("buffer upload failed");
            }
        }
        self.surface_caches
            .import_unattached(device, &values.surface_caches)?;
        for (id, bytes) in &values.video_sessions {
            let ctx = self
                .context_state(context_of(*id))
                .ok_or("missing context for video session")?;
            let ok = ctx
                .with_live(*id, |entry| match &entry.handle {
                    ObjHandle::VideoSession(hold) => hold.session().restore(bytes),
                    _ => false,
                })
                .unwrap_or(false);
            if !ok {
                log::error!(
                    target: "reims_vgpu::graphics",
                    "snapshot_load: failed to restore video session {id:#x} ({} bytes)",
                    bytes.len()
                );
                return Err("video session restore failed");
            }
        }
        Ok(())
    }

    /// The objects the tables hold (for the tests).
    #[cfg(any(test, feature = "testkit"))]
    pub fn object_count(&self) -> usize {
        let contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        contexts.iter().map(|c| c.len()).sum()
    }

    /// The object `obj_id` names as the message sees it (for the tests).
    #[cfg(test)]
    fn object(&self, obj_id: u64) -> Option<&ObjHandle<P>> {
        self.named(obj_id)
    }

    /// The GPU address of the buffer or heap `obj_id` names (for the tests).
    #[cfg(test)]
    pub(crate) fn gpu_address_of(&self, obj_id: u64) -> Option<u64> {
        match self.object(obj_id)? {
            ObjHandle::Buffer(buffer) => Some(buffer.gpu_address()),
            ObjHandle::Heap(heap) => Some(heap.gpu_address()),
            _ => None,
        }
    }

    /// The ids of the objects the tables hold, by context, each in its table's order (for the
    /// tests).
    #[cfg(test)]
    pub(crate) fn object_ids(&self) -> Vec<u64> {
        let mut contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        contexts.sort_by_key(|c| c.id);
        contexts.iter().flat_map(|c| c.ids()).collect()
    }

    /// The objects the tables hold, by context, each in its table's order and with its kind's
    /// name: what [`Self::object_count`] counts (for the tests' failure messages).
    #[cfg(test)]
    pub(crate) fn object_kinds(&self) -> Vec<(u64, &'static str)> {
        let mut contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        contexts.sort_by_key(|c| c.id);
        contexts.iter().flat_map(|c| c.kinds()).collect()
    }

    /// The ids that stand for a refused create ([`refused`]), by context (for the tests).
    #[cfg(test)]
    pub(crate) fn refused_ids(&self) -> Vec<u64> {
        let mut contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        contexts.sort_by_key(|c| c.id);
        let mut ids: Vec<u64> = contexts.iter().flat_map(|c| c.refused_ids()).collect();
        ids.sort_unstable();
        ids
    }

    /// The ids that stand for a refused create, each with what it was refused for
    /// ([`refused::Cause`]), by id (for the tests).
    #[cfg(test)]
    pub(crate) fn refused_causes(&self) -> Vec<(u64, refused::Cause)> {
        let contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        let mut ids: Vec<_> = contexts.iter().flat_map(|c| c.refused_causes()).collect();
        ids.sort_unstable_by_key(|&(id, _)| id);
        ids
    }

    /// The device caches, locked (for the tests).
    #[cfg(test)]
    pub(crate) fn caches(&self) -> surface_cache::Locked<'_, P> {
        self.surface_caches.lock()
    }

    /// Waits for the block at `block` to be as its `SURFACE_PAGES` left it, where one is being
    /// carried out ([`worker::Unsettled`]); true.
    pub(crate) fn surface_settled(&self, block: u64) -> bool {
        self.settle_surface(block);
        true
    }

    /// Waits for the block at `block` to be as its `SURFACE_PAGES` left it, where the surface
    /// worker is still carrying one out ([`worker::Unsettled`]), and logs the wait: the guest's
    /// kext names a block only once it is answered, so a wait is a message the guest posted before
    /// the answer, or one right after it while the worker lets go of the block.
    fn settle_surface(&self, block: u64) {
        if !self.shared.unsettled.any(std::iter::once(block)) {
            return;
        }
        let clock = self.platform.clock();
        let start = clock.now_mono();
        self.shared.unsettled.wait(block);
        log::debug!(
            target: "reims_vgpu::graphics::surface_pages",
            "a message naming the block at {block:#x} waited {} us for its SURFACE_PAGES",
            clock.now_mono().saturating_duration_since(start).as_micros()
        );
    }

    /// Whether the `BUFFER_OVER_PAGES` or `HEAP_OVER_PAGES` `message` makes its pages block's view
    /// (the block's first; a heap over a block of one run makes none, as it lies over the guest's
    /// RAM), or follows its block's `SURFACE_PAGES` still being carried out on the surface worker:
    /// what is carried out there ([`surface_pages`]).
    pub(crate) fn over_pages_makes(&self, message: &[u8]) -> bool {
        let block = match read::<RgfxMsgHeader>(message).map(|h| h.r#type) {
            Some(RGFX_CMD_BUFFER_OVER_PAGES) => {
                read::<RgfxBufferOverPages>(message).map(|m| (m.block_offset, m.block_size, false))
            }
            Some(RGFX_CMD_HEAP_OVER_PAGES) => {
                read::<RgfxHeapOverPages>(message).map(|m| (m.block_offset, m.block_size, true))
            }
            _ => None,
        };
        let Some((block, block_size, heap)) = block else {
            return false;
        };
        if self.shared.unsettled.any(std::iter::once(block)) {
            return true;
        }
        let views = self.shared.surface_views.lock();
        views.private_unmade(block)
            && !(heap && views.private_ram(block, block_size, None).is_some())
    }

    /// Hands `job`, of the block at `block`, to the surface worker, behind the block's jobs handed
    /// to it before, and behind those on the views worker, where it runs where the views worker
    /// holds one ([`Self::hand_off_surface_pages`]).
    pub(crate) fn on_surface_worker(&self, block: u64, job: worker::Job) {
        let views = Arc::clone(&self.shared.view_worker);
        self.shared
            .surface_worker
            .submit(block, Box::new(move || views.behind(block, |_| job())));
    }

    /// Makes the view of the pages block at `block` after its `SURFACE_PAGES`' answer, which
    /// gave no address (`IMPORT_ADDRESSES_LATER`): on the views worker, with the reset gate held
    /// shared, and `settle` the `SURFACE_PAGES`' settle, which the caller lets go of after it.
    /// Where the device was reset since its begin, nothing is made. Its debug line says how long
    /// after the `SURFACE_PAGES`' begin it was made.
    pub(crate) fn pages_view_after_answer(
        &self,
        device: &P::Device,
        block: u64,
        settle: &worker::Settle,
    ) {
        if self.shared.surface_views.lock().resets() != settle.resets {
            return;
        }
        self.pages_address(device, block);
        log::debug!(
            target: "reims_vgpu::graphics::surface_pages",
            "the view of the pages block at {block:#x} made after its answer, {} us after its \
             SURFACE_PAGES' begin",
            self.platform
                .clock()
                .now_mono()
                .saturating_duration_since(settle.begun)
                .as_micros()
        );
    }

    /// The surface worker (for the tests).
    #[cfg(test)]
    pub(crate) fn surface_worker(&self) -> &worker::Worker {
        &self.shared.surface_worker
    }

    /// The views worker (for the tests).
    #[cfg(test)]
    pub(crate) fn view_worker(&self) -> &worker::Worker {
        &self.shared.view_worker
    }

    /// The views' let-go worker (for the tests).
    #[cfg(test)]
    pub(crate) fn views_let_go(&self) -> &worker::Worker {
        self.shared.views_let_go.worker()
    }

    /// The views' let-go worker itself, its bound and its releases deferred (for the tests).
    #[cfg(test)]
    pub(crate) fn views_let_go_bound(&self) -> &views_let_go::ViewsLetGo {
        &self.shared.views_let_go
    }

    /// Waits until the surface worker's jobs, and the views' let-go worker's they and the tests
    /// handed over, are done (for the tests).
    #[cfg(test)]
    pub(crate) fn flush_surfaces(&self) {
        self.shared.surface_worker.flush();
        self.shared.views_let_go.flush();
    }

    /// Whether the block at `block` is unsettled ([`worker::Unsettled`], for the tests).
    #[cfg(test)]
    pub(crate) fn surface_unsettled(&self, block: u64) -> bool {
        self.shared.unsettled.any(std::iter::once(block))
    }

    /// The let-go worker, which lets go of the device caches (for the tests).
    #[cfg(test)]
    pub(crate) fn let_go_worker(&self) -> &worker::Worker {
        &self.shared.let_go_worker
    }

    /// The video worker (for the tests).
    #[cfg(test)]
    pub(crate) fn video_worker(&self) -> &worker::Worker {
        &self.shared.video_worker
    }

    /// The surfaces' views, locked (for the tests).
    #[cfg(test)]
    pub(crate) fn views_of_surfaces(&self) -> surface_pages::HeldViews<'_, P> {
        self.shared.surface_views.lock()
    }

    /// Has `hook` called after each op of every command buffer's walk with the op's index (for
    /// the tests).
    #[cfg(test)]
    pub(crate) fn set_walk_hook(&self, hook: Option<WalkHook>) {
        *self.shared.walk_hook.lock() = hook;
    }

    /// The hook the walks call (for the tests).
    #[cfg(test)]
    pub(crate) fn walk_hook(&self) -> Option<WalkHook> {
        self.shared.walk_hook.lock().clone()
    }

    /// Has the walks commit a part of a buffer once it took `after` ([`Self::split_after`]), or
    /// [`split::SPLIT_AFTER`] where `None` (for the tests and the benches).
    #[cfg(test)]
    pub(crate) fn set_split_after(&self, after: Option<std::time::Duration>) {
        *self.shared.split_after.lock() = after;
    }

    /// How long a part of a command buffer is walked, at least, before the walk commits it
    /// ([`split::SPLIT_AFTER`]; the tests may set their own).
    pub(crate) fn split_after(&self) -> std::time::Duration {
        #[cfg(test)]
        if let Some(after) = *self.shared.split_after.lock() {
            return after;
        }
        split::SPLIT_AFTER
    }

    /// Has the walks deal a command buffer of `bytes` of ops at least to two threads at once
    /// ([`Self::deal_min_bytes`]), or of [`cmdbuf::DEAL_MIN_BYTES`] where `None` (for the tests).
    #[cfg(test)]
    pub(crate) fn set_deal_min_bytes(&self, bytes: Option<usize>) {
        *self.shared.deal_min_bytes.lock() = bytes;
    }

    /// The least op bytes of a command buffer dealt to two threads at once
    /// ([`cmdbuf::DEAL_MIN_BYTES`]; the tests may set their own).
    pub(crate) fn deal_min_bytes(&self) -> usize {
        #[cfg(test)]
        if let Some(bytes) = *self.shared.deal_min_bytes.lock() {
            return bytes;
        }
        cmdbuf::DEAL_MIN_BYTES
    }

    /// Has the walks deal chunks of `bytes` of ops at least ([`Self::deal_chunk_bytes`]), or of
    /// [`cmdbuf::DEAL_CHUNK_BYTES`] where `None` (for the tests).
    #[cfg(test)]
    pub(crate) fn set_deal_chunk_bytes(&self, bytes: Option<usize>) {
        *self.shared.deal_chunk_bytes.lock() = bytes;
    }

    /// The least op bytes of a chunk dealt to a thread ([`cmdbuf::DEAL_CHUNK_BYTES`]; the tests
    /// may set their own).
    pub(crate) fn deal_chunk_bytes(&self) -> usize {
        #[cfg(test)]
        if let Some(bytes) = *self.shared.deal_chunk_bytes.lock() {
            return bytes;
        }
        cmdbuf::DEAL_CHUNK_BYTES
    }

    /// Has the walks cut and deal their buffers as though nothing their queue committed were
    /// incomplete (for the tests of the cuts themselves, which complete no part as they walk).
    #[cfg(test)]
    pub(crate) fn set_cut_behind_work(&self, cut: bool) {
        self.shared.cut_behind_work.store(cut, Ordering::Relaxed);
    }

    /// Whether a walk is behind work its queue committed, `out` the queue's count of its command
    /// buffers committed and not complete ([`tables::QueueCounts::out`]): where it is, it cuts its
    /// parts by their estimated GPU time and deals in two chunks at most ([`split`], "How many
    /// parts"; the tests may have it cut regardless).
    pub(crate) fn behind_work(&self, out: &std::sync::atomic::AtomicUsize) -> bool {
        #[cfg(test)]
        if self.shared.cut_behind_work.load(Ordering::Relaxed) {
            return false;
        }
        out.load(Ordering::Acquire) != 0
    }

    /// Has the walks pace their parts on the thread that decodes them, as on a lane's (for the
    /// tests and the benches, which walk there).
    #[cfg(test)]
    pub(crate) fn set_pace_anywhere(&self, pace: bool) {
        self.shared.pace_anywhere.store(pace, Ordering::Relaxed);
    }

    /// Whether a walk may wait here for its parts' completions ([`split`], "How far ahead of the
    /// GPU"): on its queue's lane's thread alone, never on a queue's service thread or a
    /// doorbell's, whose waits would hold back what they take (the tests may have it anywhere).
    pub(crate) fn paces_here(&self) -> bool {
        #[cfg(test)]
        if self.shared.pace_anywhere.load(Ordering::Relaxed) {
            return true;
        }
        self.lane().is_some_and(|lane| lane.runs_here())
    }

    /// Has a walk dealt to two threads wait for a helper to start its chunks before it walks its
    /// own, so the chunks are walked at once however fast this thread's are (for the tests).
    #[cfg(test)]
    pub(crate) fn set_helper_first(&self, first: bool) {
        self.shared.helper_first.store(first, Ordering::Relaxed);
    }

    /// The helpers' chunks the dealt walks waited for at their commit so far, counted as each
    /// wait starts (for the tests).
    #[cfg(test)]
    pub(crate) fn deal_waits(&self) -> u64 {
        self.decoders().deal_waits()
    }

    /// The command buffers' walks begun so far, once a buffer (for the tests).
    #[cfg(test)]
    pub(crate) fn walks_begun(&self) -> u64 {
        (self.shared.walks_begun).load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Notes a part a walk committed before its buffer's last, which `parts_cut` counts in tests.
    pub(crate) fn note_part_cut(&self) {
        #[cfg(test)]
        self.shared
            .parts_cut
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// The parts the walks committed before their buffers' last so far (for the benches).
    #[cfg(test)]
    pub(crate) fn parts_cut(&self) -> u64 {
        (self.shared.parts_cut).load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The texture a present of IOSurface `iosurface_id` shows ([`Self::surface_present`]).
    #[cfg(test)]
    pub(crate) fn surface_texture(&self, iosurface_id: u32) -> Option<P::Texture> {
        self.surface_present(iosurface_id)
            .map(|present| present.texture)
    }

    /// The first `length` bytes the guest RAM runs `runs` hold, `(address, length)` in order, as
    /// the host's mapping of the guest's RAM reads them now: a `VT_MESSAGE`'s message, or a lent
    /// surface's run table. The runs are walked only as far as those bytes reach. `None` where the
    /// host has no mapping of the guest's RAM, a byte of those lies outside it, the runs hold
    /// fewer, or `length` is more than the guest RAM the memory map holds, which only runs that
    /// name the same RAM again and again hold: nothing is read or held for it
    /// ([`surface_pages::SurfaceViews::host_pages_through`]).
    pub(crate) fn guest_bytes(&self, runs: &[(u64, u64)], length: u64) -> Option<Vec<u8>> {
        let runs: Vec<RgfxPageRun> = runs
            .iter()
            .map(|&(address, length)| RgfxPageRun { address, length })
            .collect();
        use reims_vgpu_vulkan::core::num::ToUsize as _;
        let pages = self
            .shared
            .surface_views
            .lock()
            .host_pages_through(&runs, length)?;
        // The pages hold `length` bytes of the guest's RAM, so `length` is no more than it.
        let mut bytes = Vec::with_capacity(length.to_usize());
        for (host, n) in pages {
            let n = n.to_usize();
            // SAFETY: `n` bytes of the host's mapping of the guest's RAM, which the memory map's
            // lease keeps mapped for the device's life; the guest may write them as they are
            // read, which gives it back garbage, as a write of its own message would.
            bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(host.as_ptr::<u8>(), n) });
        }
        Some(bytes)
    }

    /// The decoder's views of guest RAM, as VideoToolbox's paravirtual decoders make them of the
    /// surfaces the guest lends ([`LentViews`]), from any thread.
    pub(crate) fn lent_views(&self) -> LentViews<P> {
        LentViews {
            shared: Arc::clone(&self.shared),
            platform: Arc::clone(&self.platform),
        }
    }

    /// The textures IOSurface `iosurface_id` is named by, oldest first: those over its plane 0,
    /// the newest of which a present of it shows ([`Self::surface_present`]).
    pub(crate) fn surface_textures(&self, iosurface_id: u32) -> Vec<u64> {
        (self.shared.surfaces.lock().by_surface.get(&iosurface_id))
            .cloned()
            .unwrap_or_default()
    }

    /// What a present of IOSurface `iosurface_id` shows ([`SurfacePresent`]). The caller holds its
    /// own reference to the texture: a destroy of it after this leaves it drawable. Counted where
    /// the device caches' copies are staged ([`surface_cache::Caches::count_present`]).
    pub(crate) fn surface_present(&self, iosurface_id: u32) -> Option<SurfacePresent<P>> {
        self.surface_caches.count_present();
        let (obj_id, writers_at) = {
            let names = self.shared.surfaces.lock();
            let obj_id = *names.by_surface.get(&iosurface_id)?.last()?;
            (obj_id, names.writers.get(&obj_id).copied())
        };
        let (texture, view, span, over_cache) = self
            .context_state(context_of(obj_id))?
            .with_live(obj_id, |e| match &e.handle {
                ObjHandle::Texture(texture) => {
                    let view = e.shown_view.clone().unwrap_or_default();
                    let over_cache = (e.over_cache || e.shape.is_some()) && !e.over_view;
                    Some((texture.clone_ref(), view, e.span, over_cache))
                }
                _ => None,
            })
            .flatten()?;
        let queued = over_cache
            && span.is_some_and(|(block, _)| {
                self.surface_caches.has(block) && self.surface_caches.identity(block).is_none()
            });
        let mut writers: Vec<RgfxSurfaceWriter> = writers_at
            .and_then(|at| self.region.surface_writers(at))
            .map(|record| {
                record
                    .writers
                    .into_iter()
                    .filter(|w| w.seqno != 0)
                    .collect()
            })
            .unwrap_or_default();
        // A decode into the surface whose completion went at its decode, which the guest's
        // writers no longer name, is waited for to its end (`surface_order`, "A decode completed
        // ahead of its end is still waited for").
        let kept = &self.shared.completed_ahead;
        if kept.any()
            && let Some((block, _)) = span
        {
            let now = self.shared.platform.clock().now_mono();
            writers.extend(kept.present_writers(block, &writers, now));
        }
        Some(SurfacePresent {
            texture,
            view,
            span,
            writers,
            owner: context_of(obj_id),
            queued,
        })
    }

    /// Forgets texture `obj_id` as a name of the surfaces it lies over.
    fn forget_surface_texture(&self, obj_id: u64) {
        self.shared.surfaces.lock().forget(obj_id);
    }

    /// Forgets the surface names of context `context`'s textures: at its close, so a later object
    /// that takes a dropped id is never taken for the surface's texture.
    fn forget_context_surfaces(&self, context: u32) {
        let ours = |t: &u64| context_of(*t) == context;
        let mut names = self.shared.surfaces.lock();
        names.named.retain(|t, _| !ours(t));
        names.writers.retain(|t, _| !ours(t));
        names.by_surface.retain(|_, textures| {
            textures.retain(|t| !ours(t));
            !textures.is_empty()
        });
    }

    /// Drops every object of context `context` ([`Self::close_tables`]), letting go of them here
    /// ([`Closed::let_go`]): how many objects were dropped.
    pub(crate) fn drop_context(&self, device: &P::Device, context: u32) -> usize {
        let (dropped, closed) = self.close_tables(device, context);
        closed.let_go();
        dropped
    }

    /// Takes every object of context `context` out of the decoder's tables and names: those whose
    /// id lies in its range, `context << RGFX_CONTEXT_OBJ_ID_SHIFT` and up, below the next
    /// context's (its process closed the device or died), its chunks of the texture resource ids,
    /// its surfaces' names, its libraries and its pages blocks' views: its events set past every
    /// value first ([`Self::release_events`]), and its queues ended; and ends the life of each
    /// block of the region no context holds any more ([`Shared::block_lives`]), its own having
    /// left the region before. How many objects it held, and what it took out, for the caller to
    /// let go of ([`Closed`]).
    pub(crate) fn close_tables(&self, device: &P::Device, context: u32) -> (usize, Closed<P>) {
        for holder in self.shared.id_chunks.lock().iter_mut() {
            if *holder == Some(context) {
                *holder = None;
            }
        }
        let mut dropped = 0;
        let mut objects = Vec::new();
        let queues = self.shared.surface_order.lock().queues_of(context);
        // Its holds of shared events other processes hold too: those stay as they are.
        let held_on = self.shared.shares.close(context);
        // Its views of shared textures' storages: a storage another process or a name holds
        // stays.
        self.shared.shared_textures.close(context);
        if let Some(state) = self.context_state(context) {
            // Its events first, while its table holds them: a view open on it, a walk's, keeps
            // what the removal retires out of its answer until the view closes.
            self.release_events(device, &state, &held_on, None);
            let (removed, count) = state.remove_all();
            dropped = count;
            // Its queues end first, each signalling on its own host queue where it is let go of
            // here ([`surface_order`]).
            for &queue in &queues {
                let handle = (removed.iter().find(|r| r.id() == queue)).and_then(|r| {
                    match &r.entry().handle {
                        ObjHandle::CommandQueue(q) => Some(q),
                        _ => None,
                    }
                });
                self.queue_ended(queue, handle);
            }
            // A buffer answered on a doorbell's thread and never begun gives back its turn and
            // its ticket in the commit order here, not with its queue's entry where the close
            // worker lets go of the objects: other contexts' commits marked after the ticket wait
            // for nothing of the closed context's. Only entries no view holds were handed back,
            // so no begin can still take such an answer ([`tables`]).
            for r in &removed {
                if let Some(counts) = &r.entry().queue {
                    drop(counts.answered.lock().take());
                }
            }
            objects = removed;
        }
        self.forget_context_surfaces(context);
        // Let go of with no lock held: a view may hold the last of an import of the guest's
        // pages, which the platform may take long to let go of, and every context's surface
        // pages take the views' lock.
        let views = self.shared.surface_views.lock().context_closed(context);
        // The kext grants the closed context's blocks to others with no BLOCK_RELEASE of them, of
        // other sizes at the same offsets, as after a reset.
        let lives: Vec<MemoryLife> = (self.shared.block_lives.lock())
            .extract_if(|&at, _| self.region.block_of(at, 1).is_none())
            .map(|(_, life)| life)
            .collect();
        drop(lives);
        let libraries = self.shared.libraries.lock().ids_of(context);
        for id in libraries {
            if let Err(refusal) = refusals::refusing(|| self.forget_library(id)) {
                refused_release(id, &refusal);
            }
        }
        let closed = Closed {
            context,
            objects,
            views,
        };
        (dropped, closed)
    }

    /// A context is gone, at its close or the device's reset, and with it everything that could
    /// set or signal its events but a shared event another process holds too (`held_on`, its
    /// ids, which stay as they are: [`shares`]), and its queues have ended. A command buffer of
    /// its that waits for one of their values not yet reached would wait for good, holding its
    /// queue, every object it names, the GPU addresses its buffers pin among them, and its
    /// context's drain, which the close's answer waits for. So each other event the context's
    /// table `state` holds is set past every value, before the close takes it out, as a view a
    /// walk holds open keeps what is taken out from the close: a shared event on the CPU, and
    /// the plain events, which only a command buffer signals, by one command buffer on the
    /// decoder's own queue ([`Shared::release_queue`]), which no buffer of the guest's holds up.
    /// A refusal is logged, and the close goes on. Where `within` is given (the reset's settle),
    /// each read of the table waits for its lock at most what it answers: false where one did not
    /// take it by then.
    fn release_events(
        &self,
        device: &P::Device,
        state: &tables::Context<P>,
        held_on: &[u64],
        within: Option<&dyn Fn() -> std::time::Duration>,
    ) -> bool {
        let context = state.id;
        let mut plain = 0usize;
        let read = state.for_each_live_within(within, |id, entry| match &entry.handle {
            ObjHandle::SharedEvent(_) if held_on.contains(&id) => {}
            ObjHandle::SharedEvent(event) => {
                if let Err(raise) = refusing(|| event.set_signaled_value(u64::MAX)) {
                    log::warn!(
                        target: "reims_vgpu::graphics", kind:% = raise;
                        "context {context}'s shared event {id:#x} was not set past every value at \
                         its close: {raise}"
                    );
                }
            }
            ObjHandle::Event(_) => plain += 1,
            _ => {}
        });
        if !read {
            return false;
        }
        if plain == 0 {
            return true;
        }
        let mut read = true;
        let signalled = refusing(|| {
            let queue =
                (self.shared.release_queue).get_or_init(|| device.new_command_queue_unshared());
            let Some(cb) = (match queue {
                Some(queue) => queue.command_buffer(OnFault::Return)?,
                None => None,
            }) else {
                return Ok(false);
            };
            let mut encoded = Ok(());
            read = state.for_each_live_within(within, |_, entry| {
                if let ObjHandle::Event(event) = &entry.handle
                    && encoded.is_ok()
                {
                    encoded = cb.encode_signal(Some(EventRef::Event(event)), u64::MAX);
                }
            });
            if !read {
                return Ok(true);
            }
            encoded?;
            cb.commit(OnFault::Return)?;
            Ok(true)
        });
        match signalled {
            Ok(true) => {}
            Ok(false) => log::warn!(
                target: "reims_vgpu::graphics",
                "context {context}'s {plain} events were not signalled past every value at its \
                 close: the platform made no command buffer"
            ),
            Err(raise) => log::warn!(
                target: "reims_vgpu::graphics", kind:% = raise;
                "context {context}'s {plain} events were not signalled past every value at its \
                 close: {raise}"
            ),
        }
        read
    }

    /// Lets go of `closed` on the close worker, through `let_go`, which calls its
    /// [`Closed::let_go`] (timed there for a slow answer's split, `slow_answers`), then of
    /// `drain`, its close's: the close's answer, which the drain gives once its command buffers
    /// have finished too, comes once its objects are let go of, as the kext gives the context's
    /// texture resource ids and GPU addresses out again at the answer.
    pub(crate) fn let_go_later(
        &self,
        closed: Closed<P>,
        drain: Arc<Drain>,
        let_go: impl FnOnce(Closed<P>) + Send + 'static,
    ) {
        self.shared.close_worker.submit(
            u64::from(closed.context),
            Box::new(move || {
                let_go(closed);
                drop(drain);
            }),
        );
    }

    /// Waits for the closes handed to the close worker before this to have let go of their
    /// objects ([`Self::let_go_later`]).
    pub(crate) fn closes_let_go(&self) {
        self.shared.close_worker.flush();
    }

    /// The device's reset is under way, on the thread that resets it, before it waits for the
    /// GPU work committed before it (`GraphicsControl::settle_for_reset`): every event of every
    /// context the decoder holds is set past every value, a shared event on the CPU and the plain
    /// ones by a command buffer on the decoder's release queue, committed here, as the reset's
    /// drop of each context sets them ([`Self::release_events`]), shared events other processes
    /// hold too among them, since the reset drops every holder; and each copy of a device cache
    /// still deferred sets its event to its number ([`surface_cache::Caches`]); and each surface
    /// timeline of a queue the reset ended that a buffer of another queue waits for past what it
    /// signalled is set on the CPU to the highest value waited for
    /// ([`surface_order::SurfaceOrder::release_at_reset`]), as the reset never lets the named
    /// buffer be taken, and the control thread's reset, which signals it too
    /// ([`Self::queue_ended`]), may wait for the host's lock around this one. So a command
    /// buffer committed before the reset that waits on the GPU, or on the platform's thread, for
    /// a value nothing will set any more completes. The objects stay until the reset drops them,
    /// which sets their events again. Each lock it takes, the contexts', each context's table's,
    /// the caches' and the surface order's, it waits for until `within`, the reset's bound left,
    /// answers none left ([`taken_within`]): `Err` naming the first it did not take by then.
    pub(crate) fn release_waits_for_reset(
        &self,
        device: &P::Device,
        within: &dyn Fn() -> std::time::Duration,
    ) -> Result<(), &'static str> {
        let states: Vec<Arc<Context<P>>> =
            match taken_within(within, |d| self.shared.contexts.try_lock_for(d)) {
                Some(contexts) => contexts.values().cloned().collect(),
                None => return Err("the decoder's contexts' lock"),
            };
        for state in &states {
            if !self.release_events(device, state, &[], Some(within)) {
                return Err("a context's table's lock");
            }
        }
        if !self.surface_caches.release_deferred_waits(within) {
            return Err("the device caches' lock");
        }
        let timelines = match taken_within(within, |d| self.shared.surface_order.try_lock_for(d)) {
            Some(mut order) => order.release_at_reset(),
            None => return Err("the surface order's lock"),
        };
        for timeline in timelines {
            if let Err(raise) = refusing(|| timeline.set()) {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "a queue's surface timeline was not set at the device's reset: {raise}"
                );
            }
        }
        Ok(())
    }

    /// The device's reset (`reims_vgpu_graphics::Host::device_reset`): every context's objects dropped
    /// as at its close ([`Self::drop_context`]), the lowest context first, then what the decoder
    /// keeps beside them for the guest's processes: the surfaces' names, the libraries' chunks,
    /// makes and cache, the blocks' views of their surfaces' pages and their device caches
    /// (dropped uncopied: the pages are the rebooted guest's again), the lives of the region's
    /// blocks the host's video took (a block granted after is a new mapping), the queues' counts,
    /// and every context's close, chunks of the texture resource ids and drains (their answers
    /// are owed to no one). Each release is made in a refusal scope. The decoder then holds what one just
    /// made holds, so a texture's resource id and a sampler's are free for the guest's next use,
    /// as on a new device. The contexts dropped, in order, and how many objects went.
    ///
    /// It is made with no message of the guest's being carried out on the decoder, as the
    /// device's reset waits for those that began before it (`GraphicsControl::reset`), so no
    /// view of a table is open and every object goes here.
    pub(crate) fn reset(&self, device: &P::Device) -> (Vec<u32>, usize) {
        let shared = &self.shared;
        let mut contexts: Vec<u32> = shared.contexts.lock().keys().copied().collect();
        contexts.extend(shared.libraries.lock().contexts());
        contexts.extend(shared.id_chunks.lock().iter().flatten().copied());
        contexts.sort_unstable();
        contexts.dedup();
        let dropped = contexts.iter().map(|&c| self.drop_context(device, c)).sum();
        *shared.surfaces.lock() = SurfaceNames::default();
        // Their drains go with them, those of the contexts closed and of the unshared blocks too,
        // and the blocks' releases waiting for buffers posted before them: the answers
        // waiting on those are owed to no one.
        shared.closing.lock().clear();
        shared.unshared.lock().clear();
        shared.reset_held_releases();
        let states = std::mem::take(&mut *shared.contexts.lock());
        if let Err(refusal) = refusals::refusing(move || drop(states)) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "the contexts' tables were let go of at the device's reset, and a release was \
                 refused: {refusal}"
            );
        }
        shared.closed.forget_all();
        let cache = shared.libraries.lock().take_cache();
        if let Err(refusal) = refusals::refusing(move || drop(cache)) {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "the library cache was let go of at the device's reset, and a release was \
                 refused: {refusal}"
            );
        }
        shared.surface_views.lock().reset();
        // And every life of a block of the region: the kext grants the blocks afresh, of other
        // sizes at the same offsets, and a life kept across would give a block granted after it
        // the identity of a mapping of another length, for which a device keeps its imports (an
        // NVIDIA registration of the old block's pages alone).
        let lives = std::mem::take(&mut *shared.block_lives.lock());
        drop(lives);
        self.surface_caches.reset();
        shared.surface_order.lock().reset();
        shared.shares.reset();
        shared.shared_textures.reset();
        (contexts, dropped)
    }

    /// Whether texture resource id `id` lies in a chunk that the context of object
    /// `obj_id` holds: never 0, and always below [`RGFX_RESOURCE_ID_LIMIT`].
    fn holds_resource_id(&self, obj_id: u64, id: u64) -> bool {
        if id == 0 || id >= RGFX_RESOURCE_ID_LIMIT {
            return false;
        }
        let context = obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT;
        self.shared
            .id_chunks
            .lock()
            .get(((id - 1) / RGFX_RESOURCE_ID_SMALL_CHUNK) as usize)
            .copied()
            .flatten()
            .is_some_and(|holder| u64::from(holder) == context)
    }

    /// Gives context `context` chunk `chunk` of the texture resource ids, as a
    /// `RESOURCE_ID_CHUNK` does.
    #[cfg(test)]
    pub(crate) fn hold_resource_ids(&mut self, context: u32, chunk: u32) {
        let small = small_chunks(RGFX_CMD_RESOURCE_ID_CHUNK, chunk).unwrap();
        self.shared.id_chunks.lock()[small].fill(Some(context));
    }

    /// A `SAMPLER_CREATE`'s answer ([`sampler_answer`]), the sampler stored under the message's id
    /// before it is answered, so a command buffer of its process, which names it only after the
    /// answer, finds it. Its make holds no lock of the decoder's.
    pub(crate) fn sampler_state(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Option<RgfxSamplerState>> {
        self.record_create(message);
        sampler_answer::<P>(device, message, |obj_id, sampler| {
            self.store(obj_id, Entry::of(ObjHandle::Sampler(sampler)));
        })
    }

    /// The sampler of a `SAMPLER_CREATE`, stored under its id.
    fn make_sampler(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), DecodeError>> {
        match new_sampler::<P>(device, message)? {
            Ok((obj_id, sampler)) => self.insert(obj_id, ObjHandle::Sampler(sampler)),
            Err(e) => Ok(Err(e)),
        }
    }

    /// A `HEAP_TEXTURE_SIZE_AND_ALIGN`'s answer: `device`'s size and alignment for a texture of
    /// the message's shape (`heapTextureSizeAndAlignWithDescriptor:`), or, where the platform
    /// raises or refuses the shape, [`RGFX_STATUS_REFUSED`] with both 0, which the guest answers
    /// by a bound of its own. `None` for a message too short to carry its seqno, which no one can
    /// be answered by; a shorter body is answered [`RGFX_STATUS_INVALID_ARGUMENT`].
    pub(crate) fn heap_texture_size_and_align(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> Option<RgfxSizeAndAlign> {
        let header = read::<RgfxMsgHeader>(message)?;
        let answer = |status, size, align| RgfxSizeAndAlign {
            header: RgfxMsgHeader {
                r#type: RGFX_EVT_SIZE_AND_ALIGN,
                size: size_of::<RgfxSizeAndAlign>() as u32,
                seqno: header.seqno,
            },
            status,
            reserved_14: 0,
            size,
            align,
        };
        let Some(m) = read::<RgfxHeapTextureSizeAndAlign>(message) else {
            return Some(answer(RGFX_STATUS_INVALID_ARGUMENT, 0, 0));
        };
        if !described::<P>(device, m.desc.pixel_format.into()) {
            return Some(answer(RGFX_STATUS_REFUSED, 0, 0));
        }
        // The shape alone: a texture's resource index is no part of its size.
        let desc = TextureDesc {
            resource_index: None,
            ..texture_desc(&m.desc, 0)
        };
        let asked = refusing(|| {
            let descriptor = self.platform.texture_descriptor(&desc);
            device.heap_texture_size_and_align(&descriptor)
        });
        Some(match asked {
            Ok(sa) => answer(RGFX_STATUS_OK, sa.size, sa.align),
            Err(raise) => {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "heap texture size of format {}, type {}, {}x{}x{} not answered: {raise}",
                    m.desc.pixel_format,
                    m.desc.texture_type,
                    m.desc.width,
                    m.desc.height,
                    m.desc.depth
                );
                answer(RGFX_STATUS_REFUSED, 0, 0)
            }
        })
    }

    /// [`Self::decode`] in the lane's refusal scope ([`refusing`]), as ring 0 carries each message
    /// out: where a create the bundle answered at the call without the host's answer is not
    /// carried out (the platform makes nothing or dies at it, or it names an object the host
    /// does not hold, a refused one among them), its id stands for a refused object from then on
    /// ([`Self::refuse`]), so what names it is dropped, not the command buffers that name it.
    pub(crate) fn decode_refusing(
        &mut self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), DecodeError>> {
        let outcome = refusing(|| self.decode(device, message));
        let carried = matches!(outcome, Ok(Ok(()) | Err(DecodeError::ContextClosed)));
        if !carried && let Some((kind, obj_id)) = refused::posted_create(message) {
            let cause = match matches!(outcome, Ok(Err(DecodeError::OutOfMemory))) {
                true => refused::Cause::Memory,
                false => refused::Cause::Other,
            };
            self.refuse(obj_id, kind, cause);
        }
        outcome
    }

    /// `obj_id`, made by a posted create of message type `kind` the host did not carry out for
    /// `cause`, stands for a refused object ([`refused`]) until its destroy, its next create, its
    /// context's close or the device's reset, in place of what it named: an id of a context
    /// other than the message's own is left as it is.
    pub(crate) fn refuse(&self, obj_id: u64, kind: u32, cause: refused::Cause) {
        if obj_id == 0 || !self.owned(obj_id) {
            return;
        }
        log::debug!(
            target: "reims_vgpu::graphics",
            "object {obj_id:#x} stands refused (create type {kind:#x}): what names it is dropped"
        );
        // As a create made again names only its new texture's surface.
        if kind == RGFX_CMD_TEXTURE_FROM_IOSURFACE {
            self.forget_surface_texture(obj_id);
        }
        self.record_nothing();
        self.store(
            obj_id,
            Entry::of(ObjHandle::Refused(refused::Refused::of(kind, cause))),
        );
    }

    /// Carries out one wire message against `device`: a create inserts the new
    /// handle (keyed by the guest-picked `obj_id`), a destroy drops it. The
    /// inner `Result` says whether the message was carried out; a platform raise
    /// propagates through the outer `RaiseResult`.
    pub fn decode(
        &mut self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), DecodeError>> {
        // A new message: what the last named is let go of.
        self.end_message();
        let Some(header) = read::<RgfxMsgHeader>(message) else {
            return Ok(Err(DecodeError::Malformed));
        };
        // The rt platform's boot diagnostics name an import by the message it was made under.
        reims_vgpu_vulkan::rt_platform::diag::message(header.r#type);
        if record::is_create(header.r#type) {
            self.record_create(message);
        }
        match header.r#type {
            RGFX_CMD_OBJECT_DESTROY => {
                let Some(m) = read::<RgfxObjectDestroy>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A missing id is not an error: the guest may destroy an object
                // the host never made (a create that the platform refused). Each release is
                // refused alone where the platform dies at it, so the destroy is carried out
                // whole ([`drop_refused`]).
                if let Err(refusal) = refusals::refusing(|| self.forget_library(m.obj_id)) {
                    refused_release(m.obj_id, &refusal);
                }
                // A queue's surface timeline signals what other queues wait for of it. Read from
                // the table as it is, so the destroy takes no view of it.
                let queue = (self.context_state(context_of(m.obj_id))).and_then(|c| {
                    c.with_live(m.obj_id, |e| match &e.handle {
                        ObjHandle::CommandQueue(q) => Some(q.clone_ref()),
                        _ => None,
                    })
                    .flatten()
                });
                if let Some(queue) = &queue {
                    self.queue_ended(m.obj_id, Some(queue));
                }
                // A shared event's last holder in any process, where a closed context's command
                // buffer may still wait on it: set past every value, as its close would have
                // ([`shares`]).
                if let Some(event) = self.shared.shares.forget(m.obj_id)
                    && let Err(raise) = refusing(|| event.set_signaled_value(u64::MAX))
                {
                    log::warn!(
                        target: "reims_vgpu::graphics", kind:% = raise;
                        "shared event {:#x}, the last holder of a closed context's, was not set \
                         past every value at its destroy: {raise}",
                        m.obj_id
                    );
                }
                // A shared texture's view: its hold of the storage goes ([`shared_textures`]).
                self.shared.shared_textures.forget(m.obj_id);
                self.remove(m.obj_id);
                Ok(Ok(()))
            }
            RGFX_CMD_RESOURCE_ID_CHUNK | RGFX_CMD_RESOURCE_ID_SMALL_CHUNK => {
                let Some(m) = read::<RgfxResourceIdChunk>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // The kext's grant: the context holds the chunk's small chunks until its
                // close. A chunk past the pool is not one.
                let Some(small) = small_chunks(header.r#type, m.chunk) else {
                    return Ok(Err(DecodeError::BadResourceId));
                };
                self.shared.id_chunks.lock()[small].fill(Some(m.context));
                Ok(Ok(()))
            }
            RGFX_CMD_EVENT_CREATE => {
                let Some(m) = read::<RgfxObjectCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                match device.new_event(OnFault::Return)? {
                    Some(event) => self.insert(m.obj_id, ObjHandle::Event(event)),
                    None => Ok(Err(DecodeError::Refused)),
                }
            }
            RGFX_CMD_FENCE_CREATE => {
                let Some(m) = read::<RgfxObjectCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                match device.new_fence()? {
                    Some(fence) => self.insert(m.obj_id, ObjHandle::Fence(fence)),
                    None => Ok(Err(DecodeError::Refused)),
                }
            }
            RGFX_CMD_SHARED_EVENT_CREATE => {
                let Some(m) = read::<RgfxSharedEventCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A new shared event's value is 0: one made at another starts there.
                let Some(event) = device.new_shared_event() else {
                    return Ok(Err(DecodeError::Refused));
                };
                if m.initial_value != 0 {
                    event.set_signaled_value(m.initial_value)?;
                }
                self.insert(m.obj_id, ObjHandle::SharedEvent(event))
            }
            RGFX_CMD_SHARED_EVENT_SET_VALUE => {
                let Some(m) = read::<RgfxSharedEventSetValue>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // `setSignaledValue:` from the guest's CPU; the platform's value only rises, as
                // Metal's does.
                let event = match self.named(m.obj_id) {
                    Some(ObjHandle::SharedEvent(event)) => event,
                    // One whose create the host refused: its waits on the host are dropped, and
                    // the guest keeps its value ([`refused`]).
                    Some(ObjHandle::Refused(r)) => {
                        r.used(m.obj_id);
                        return Ok(Ok(()));
                    }
                    _ => return Ok(Err(DecodeError::BadReference)),
                };
                event.set_signaled_value(m.value)?;
                // The other processes that hold it learn of the value as the host carries the set
                // out ([`shares`]).
                self.shared.shares.set(m.obj_id, m.value);
                Ok(Ok(()))
            }
            RGFX_CMD_QUEUE_CREATE => {
                use reims_vgpu_graphics::wire::{
                    RGFX_QUEUE_CREATE_FLAGS_OFFSET, RGFX_QUEUE_UNSHARED,
                };
                let Some(m) = read::<RgfxQueueCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // The ring pair this message places (`submit_offset`, `complete_offset`, the data
                // sizes and the vector) is the device's; here the queue handle is made so later
                // command buffers can name it. A queue whose tail holds `RGFX_QUEUE_UNSHARED`
                // (the device took it only where the driver took its feature, and the kext asks it
                // for WindowServer's queues) is the platform's queue that shares its GPU queue
                // with no other command queue.
                let tail = read_at::<RgfxQueueCreateFlags>(message, RGFX_QUEUE_CREATE_FLAGS_OFFSET)
                    .unwrap_or_default();
                let unshared = tail.flags & RGFX_QUEUE_UNSHARED != 0;
                let Some(count) = guest_queue_count(tail) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                let held = host_queue_count(count);
                let made = if unshared {
                    device.new_command_queue_unshared_with_max_command_buffer_count(held)
                } else {
                    device.new_command_queue_with_max_command_buffer_count(held)
                };
                if unshared && made.is_some() {
                    // A debug line of its own target, which a run that counts the guest's
                    // unshared queues names (`reims_vgpu::graphics::queues=debug`).
                    log::debug!(
                        target: "reims_vgpu::graphics::queues",
                        "queue {:#x}: made unshared (RGFX_QUEUE_UNSHARED)", m.obj_id
                    );
                }
                match made {
                    Some(queue) => {
                        // Its surface timeline and its device caches' end event (and the caches'
                        // transfer queue, made with the first queue) are made here, on the queue's
                        // own thread before its first buffer, with no lock held, rather than at
                        // that buffer's finish under the locks every queue's buffers take
                        // ([`surface_order::SurfaceOrder::made`], [`Caches::queue_made`]). One not
                        // made here is made there, as before.
                        let timeline = device.new_shared_event();
                        if let Err(raise) = self.surface_caches.queue_made(device, m.obj_id) {
                            log::debug!(
                                target: "reims_vgpu::graphics",
                                "queue {:#x}: its end event was not made with it: {raise}",
                                m.obj_id
                            );
                        }
                        let mut entry = Entry::of(ObjHandle::CommandQueue(queue));
                        let (order, spare) =
                            self.shared.surface_order.lock().made(m.obj_id, timeline);
                        if let Some(spare) = spare {
                            drop_refused(m.obj_id, spare);
                        }
                        let lane = Lane::holding(m.obj_id, count, Arc::clone(&self.shared.lanes));
                        entry.queue = Some(QueueCounts::on(lane, order));
                        self.store(m.obj_id, entry);
                        Ok(Ok(()))
                    }
                    None => Ok(Err(DecodeError::Refused)),
                }
            }
            RGFX_CMD_LIBRARY_CREATE | RGFX_CMD_LIBRARY_FROM_REGION => {
                self.decode_library(device, message)
            }
            RGFX_CMD_SAMPLER_CREATE => self.make_sampler(device, message),
            RGFX_CMD_ICB_CREATE => Ok(self.new_icb(device, message, false)?.map(|_| ())),
            RGFX_CMD_ICB_WRITE => self.icb_write(message),
            RGFX_CMD_FUNCTION_TABLE_SET => self.function_table_set(message),
            RGFX_CMD_ICB_SLOTS => self.icb_slots(message),
            RGFX_CMD_ICB_SLOTS_IN_PAGES => self.icb_slots_in_pages(device, message),
            RGFX_CMD_DEPTH_STENCIL_CREATE => {
                let Some(m) = read::<RgfxDepthStencilCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                let desc = DepthStencilDesc {
                    depth_compare_function: Some(m.depth_compare.into()),
                    depth_write_enabled: Some(m.depth_write_enabled != 0),
                    front: Some(stencil(&m.front)),
                    back: Some(stencil(&m.back)),
                };
                match device.new_depth_stencil_state(&desc)? {
                    Some(state) => self.insert(m.obj_id, ObjHandle::DepthStencil(state)),
                    None => Ok(Err(DecodeError::Refused)),
                }
            }
            RGFX_CMD_BUFFER_CREATE => {
                let Some(m) = read::<RgfxBufferCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A device-placed (Private/Shared-on-UMA) buffer. The guest picks
                // the GPU address and the host pins it; a 0 address lets the host
                // choose. `options` carries the whole MTLResourceOptions.
                let pin = (m.gpu_address != 0).then_some(m.gpu_address);
                let desc = BufferDesc {
                    length: m.length,
                    options: vec![OptionSet::ResourceOptions(m.options.into())],
                    pinned_gpu_address: pin,
                    pin_block: self.pin_block(pin, m.length),
                    contents: None,
                    no_copy: false,
                    deallocator: None,
                    zero_from: None,
                };
                let kind = unkept::Kind::of_buffer(m.options.into());
                match kind.making(|| device.new_buffer_or_cause(desc))? {
                    Ok(buffer) => {
                        let live = self.made_as(kind, pin, buffer.gpu_address());
                        self.store(m.obj_id, Entry::of(ObjHandle::Buffer(buffer)).counted(live));
                        Ok(Ok(()))
                    }
                    Err(cause) => Ok(Err(DecodeError::refused_for(cause))),
                }
            }
            RGFX_CMD_BUFFER_OVER_HOST_MEMORY => {
                let Some(m) = read::<RgfxBufferOverHostMemory>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A Shared buffer placed over the guest's own memory in the
                // device's region, `length` bytes at `region_offset`: the same
                // zero-copy import the scanout uses, so a blit reads and writes the
                // guest's pages in place. A span in no block of the sender's
                // (`in_own_block`) is a guest protocol error.
                if !self.in_own_block(m.region_offset, m.length) {
                    return Ok(Err(DecodeError::BadReference));
                }
                // A `Managed` one's block is its CPU copy ([`managed`]).
                if storage_mode(m.options.into()) == STORAGE_MODE_MANAGED {
                    return self.managed_buffer(device, &m);
                }
                // At the guest's address, which its pointers to the buffer hold, as a
                // BUFFER_CREATE's is.
                let pin = (m.gpu_address != 0).then_some(m.gpu_address);
                let made = unkept::Kind::Region.making(|| {
                    let options = m.options.into();
                    self.buffer_over_block(device, m.region_offset, m.length, options, pin)
                })?;
                let buffer = match made {
                    Ok(buffer) => buffer,
                    Err(cause) => return Ok(Err(DecodeError::refused_for(cause))),
                };
                let live = self.made_as(unkept::Kind::Region, pin, buffer.gpu_address());
                // Its contents are its block's bytes.
                let bytes = GuestBytes {
                    ram: None,
                    at: m.region_offset,
                    length: m.length,
                };
                // A no-copy buffer, whose identity the guest notes as it escapes.
                let escape = escape::Escape::made(escape::NoCopy::HostMemory);
                if pin.is_some() {
                    escape.hand(escape::HandedTo::Guest);
                }
                let entry = Entry::of(ObjHandle::Buffer(buffer))
                    .over(Some((m.region_offset, m.length)))
                    .with_bytes(Some(bytes))
                    .escapes(escape)
                    .counted(live);
                self.store(m.obj_id, entry);
                Ok(Ok(()))
            }
            RGFX_CMD_BUFFER_OVER_SURFACE_PAGES => self.buffer_over_surface_pages(device, message),
            RGFX_CMD_BUFFER_MANAGED_AT_OFFSET => self.managed_buffer_at_offset(device, message),
            RGFX_CMD_HEAP_OVER_PAGES => self.heap_over_pages(device, message),
            RGFX_CMD_BUFFER_OVER_PAGES => self.buffer_over_pages(device, message),
            RGFX_CMD_BUFFER_DID_MODIFY_RANGE => {
                let drain = self.command_buffer_drain();
                self.did_modify_range(message, drain)
            }
            RGFX_CMD_MANAGED_TEXTURE_CREATE => self.managed_texture(device, message),
            RGFX_CMD_MANAGED_BUFFER_CREATE => self.managed_buffer_create(device, message),
            RGFX_CMD_TEXTURE_REPLACE_REGION => {
                let drain = self.command_buffer_drain();
                self.replace_region(message, drain)
            }
            RGFX_CMD_TEXTURE_VIEW => self.texture_view(device, message),
            RGFX_CMD_SHARED_TEXTURE_CREATE => self.shared_texture_create(device, message),
            RGFX_CMD_TEXTURE_DID_MODIFY_DATA => {
                let drain = self.command_buffer_drain();
                self.texture_did_modify_data(message, drain)
            }
            RGFX_CMD_BUFFER_ESCAPED => Ok(self.buffer_escaped(message)),
            RGFX_CMD_HEAP_CREATE => {
                let Some(m) = read::<RgfxHeapCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A Shared heap where the device's Mac makes none (an x86-64 guest's): refused
                // unmade, as the x86 Macs' Metal ends the process at its descriptor, and the
                // guest's bundle there before sending it (`guest/bundle/src/RgfxHeap.mm`).
                if self.refuses_shared_heap(m.options.into()) {
                    shared_heap_refused(m.obj_id, m.size_bytes, m.heap_type, m.options);
                    return Ok(Err(DecodeError::Refused));
                }
                // A device-placed heap at a guest-picked GPU address (0 lets the
                // host choose). Heaps over host memory land with that region's decode.
                let pin = (m.gpu_address != 0).then_some(m.gpu_address);
                let desc = HeapDesc {
                    size: m.size_bytes,
                    heap_type: host_heap_type(m.heap_type),
                    options: vec![OptionSet::ResourceOptions(m.options.into())],
                    pinned_gpu_address: pin,
                    pin_block: self.pin_block(pin, m.size_bytes),
                };
                let kind = unkept::Kind::of_heap(m.options.into());
                let made = kind.making(|| device.new_heap(&desc))?;
                match made.heap {
                    Some(heap) => {
                        let live = self.made_as(kind, pin, heap.gpu_address());
                        self.store(m.obj_id, Entry::of(ObjHandle::Heap(heap)).counted(live));
                        Ok(Ok(()))
                    }
                    None => {
                        heap_refused(
                            m.obj_id,
                            m.size_bytes,
                            m.heap_type,
                            m.options,
                            m.gpu_address,
                        );
                        Ok(Err(DecodeError::refused_for(made.nil)))
                    }
                }
            }
            RGFX_CMD_HEAP_OVER_HOST_MEMORY => {
                let Some(m) = read::<RgfxHeapOverHostMemory>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A Shared heap over the guest's own memory in the device's region, in place:
                // its memory is the `size_bytes` at `region_offset`, rounded up to Metal's 16 KiB
                // page, so a resource the guest places in it lies in the guest's bytes at its
                // offset, which the CPU and the GPU share, as Metal's heap does. A span in no
                // block of the sender's is a guest protocol error. The heap's deallocator holds
                // the region, so it stays mapped until the platform let go of its import of it.
                let Some(length) = m.size_bytes.checked_next_multiple_of(HEAP_PAGE) else {
                    return Ok(Err(DecodeError::BadReference));
                };
                if !self.in_own_block(m.region_offset, length) {
                    return Ok(Err(DecodeError::BadReference));
                }
                // SAFETY: the block lies inside the region (checked above), which stays mapped
                // until its last reference goes; the deallocator holds one until the platform
                // runs it.
                let bytes = unsafe {
                    HostRange::new(
                        HostPtr::from_ptr(self.region.base().add(m.region_offset as usize)),
                        length,
                    )
                };
                let region = Arc::clone(&self.region);
                let pin = (m.gpu_address != 0).then_some(m.gpu_address);
                let desc = HeapDesc {
                    size: m.size_bytes,
                    heap_type: host_heap_type(m.heap_type),
                    options: vec![OptionSet::ResourceOptions(m.options.into())],
                    pinned_gpu_address: pin,
                    pin_block: None,
                };
                let made = unkept::Kind::Region.making(|| {
                    let deallocator: NoCopyDeallocator = Box::new(move || drop(region));
                    device.new_heap_over_host_memory(bytes, &desc, Some(deallocator))
                })?;
                match made.heap {
                    Some(heap) => {
                        let live = self.made_as(unkept::Kind::Region, pin, heap.gpu_address());
                        let entry = Entry::of(ObjHandle::Heap(heap))
                            .over(Some((m.region_offset, length)))
                            .counted(live);
                        self.store(m.obj_id, entry);
                        Ok(Ok(()))
                    }
                    None => {
                        heap_refused(
                            m.obj_id,
                            m.size_bytes,
                            m.heap_type,
                            m.options,
                            m.gpu_address,
                        );
                        Ok(Err(DecodeError::refused_for(made.nil)))
                    }
                }
            }
            RGFX_CMD_HEAP_OVER_POOL => {
                let Some(m) = read::<RgfxHeapOverHostMemory>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A Shared heap over a block of the guest's Shared pool the sender's context
                // holds, in place, as `HEAP_OVER_HOST_MEMORY` makes one over a region block: its
                // memory is the `size_bytes` at pool offset `region_offset`, rounded up to Metal's
                // 16 KiB page. A span in no block of the context's is a guest protocol error. The
                // heap is made and stored with the pool's lock held, so the block's `POOL_GIVE`
                // finds it ([`PoolLedger::give`]); the heap's deallocator holds a keep of the
                // pool's piece, so its block does not go back to the source, which may free it,
                // until the platform let go of its import of it ([`PieceKeep`]).
                let (Some(ledger), Some(context)) = (self.shared.pool.get(), self.context) else {
                    return Ok(Err(DecodeError::BadReference));
                };
                let Some(length) = m.size_bytes.checked_next_multiple_of(HEAP_PAGE) else {
                    return Ok(Err(DecodeError::BadReference));
                };
                let Some(span) = POOL_SPANS
                    .checked_add(m.region_offset)
                    .filter(|&at| at.checked_add(length).is_some())
                else {
                    return Ok(Err(DecodeError::BadReference));
                };
                let desc = HeapDesc {
                    size: m.size_bytes,
                    heap_type: host_heap_type(m.heap_type),
                    options: vec![OptionSet::ResourceOptions(m.options.into())],
                    pinned_gpu_address: (m.gpu_address != 0).then_some(m.gpu_address),
                    pin_block: None,
                };
                let made = ledger.over_held(context, m.region_offset, length, |first, keep| {
                    let at = HostPtr::from_ptr(first.as_ptr());
                    // SAFETY: the bytes lie in one block the context holds (checked under the
                    // pool's lock), whose piece stays mapped until its block goes back to the
                    // source, which `keep`, which the deallocator holds until the platform runs
                    // it, holds off.
                    let bytes = unsafe { HostRange::new(at, length) };
                    let kept: BytesKeep = Arc::new(keep);
                    let held = Arc::clone(&kept);
                    let made = unkept::Kind::Pool.making(|| {
                        let deallocator: NoCopyDeallocator = Box::new(move || drop(held));
                        device.new_heap_over_host_memory(bytes, &desc, Some(deallocator))
                    })?;
                    let nil = made.nil;
                    Ok(made
                        .heap
                        .map(|heap| {
                            let pin = desc.pinned_gpu_address;
                            let live = self.made_as(unkept::Kind::Pool, pin, heap.gpu_address());
                            let mut entry = Entry::of(ObjHandle::Heap(heap))
                                .over(Some((span, length)))
                                .counted(live);
                            entry.ram = Some((at, length));
                            entry.ram_kept = Some(kept);
                            self.store(m.obj_id, entry);
                        })
                        .ok_or(nil))
                });
                match made {
                    None => Ok(Err(DecodeError::BadReference)),
                    Some(made) => match made? {
                        Ok(()) => Ok(Ok(())),
                        Err(nil) => {
                            heap_refused(
                                m.obj_id,
                                m.size_bytes,
                                m.heap_type,
                                m.options,
                                m.gpu_address,
                            );
                            Ok(Err(DecodeError::refused_for(nil)))
                        }
                    },
                }
            }
            RGFX_CMD_TEXTURE_CREATE => {
                let Some(m) = read::<RgfxTextureCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                if !self.holds_resource_id(m.obj_id, m.resource_id) {
                    return Ok(Err(DecodeError::BadResourceId));
                }
                if !described::<P>(device, m.desc.pixel_format.into()) {
                    return Ok(Err(DecodeError::Refused));
                }
                // The guest picks the resource id, pinned as the texture's
                // resource index so its argument buffers name the same texture
                // the host made. `texture_descriptor` forwards the raw pixel
                // format, one the device describes (checked above, as Metal
                // asserts at any other): the guest bundle only ever sends one it
                // read from a real descriptor.
                let desc = texture_desc(&m.desc, m.resource_id);
                let descriptor = self.platform.texture_descriptor(&desc);
                let span = self.span_of(m.heap_obj_id);
                let made = if m.heap_obj_id != 0 {
                    // Heap-placed at `heap_offset` in the named heap; a heap the
                    // host does not hold is a guest protocol error.
                    let Some(ObjHandle::Heap(heap)) = self.named(m.heap_obj_id) else {
                        return Ok(Err(DecodeError::BadReference));
                    };
                    // A heap's refusal of a texture's place is Metal's, of no memory: the heap's
                    // memory is made.
                    let made = heap.new_texture(&descriptor, m.heap_offset)?;
                    if made.is_some() {
                        self.log_placed_texture(device, &m, &descriptor);
                    }
                    made.ok_or(NilCause::Other)
                } else {
                    // Device-placed at the guest-picked GPU address, which the platform takes
                    // no pin of: the guest answers it.
                    let made = device.new_texture_or_cause(OnFault::Return, &descriptor)?;
                    if made.is_ok() {
                        self.count_texture_pick(m.gpu_address);
                    }
                    made
                };
                match made {
                    Ok(texture) => self.insert_over(m.obj_id, ObjHandle::Texture(texture), span),
                    Err(cause) => Ok(Err(DecodeError::refused_for(cause))),
                }
            }
            RGFX_CMD_BUFFER_AT_OFFSET => {
                let Some(m) = read::<RgfxBufferAtOffset>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // A buffer at an offset in an existing heap; a heap the host does
                // not hold is a guest protocol error.
                let made = {
                    let Some(ObjHandle::Heap(heap)) = self.named(m.heap_obj_id) else {
                        return Ok(Err(DecodeError::BadReference));
                    };
                    heap.new_buffer_of_length(m.length, m.options.into(), m.offset)?
                };
                let Some(buffer) = made else {
                    return Ok(Err(DecodeError::Refused));
                };
                // In a heap over the guest's memory, its contents are the heap's bytes at its
                // offset: the guest's RAM where the heap lies over a pages block's, else the
                // heap's block of the region. A heap of the GPU's own memory has neither.
                let (span, ram) = (self.span_of(m.heap_obj_id), self.ram_of(m.heap_obj_id));
                log::trace!(
                    target: "reims_vgpu::graphics::surface_pages",
                    "BUFFER_AT_OFFSET in the heap {:#x} over {}: object {:#x}, {:#x} bytes at \
                     {:#x}",
                    m.heap_obj_id,
                    heap_memory(ram),
                    m.obj_id,
                    m.length,
                    m.offset
                );
                let bytes = match (ram, span) {
                    (Some((first, _)), _) => Some(GuestBytes {
                        ram: Some(first),
                        at: m.offset,
                        length: m.length,
                    }),
                    // The guest's offset from the heap's block, summed checked: the platform
                    // refuses a buffer past its heap's end before here, and the decoder does not
                    // lean on that to keep the sum from overflowing.
                    (None, Some((at, _))) => {
                        let Some(at) = at.checked_add(m.offset) else {
                            return Ok(Err(DecodeError::Refused));
                        };
                        Some(GuestBytes {
                            ram: None,
                            at,
                            length: m.length,
                        })
                    }
                    (None, None) => None,
                };
                let entry = Entry::of(ObjHandle::Buffer(buffer))
                    .over(span)
                    .with_bytes(bytes);
                self.store(m.obj_id, entry);
                Ok(Ok(()))
            }
            RGFX_CMD_TEXTURE_FROM_BUFFER => {
                let Some(m) = read::<RgfxTextureFromBuffer>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                // The creator, where the guest took `TEXTURE_CREATOR`: named in the line of what
                // the texture asked, counted, and the form the platform makes it by (`creator`).
                let levels = m.desc.mipmap_level_count;
                let named = match creator::creator_record(&m.header, message, levels) {
                    Ok(named) => named,
                    Err(error) => return Ok(Err(error)),
                };
                if !self.holds_resource_id(m.obj_id, m.resource_id) {
                    return Ok(Err(DecodeError::BadResourceId));
                }
                if !described::<P>(device, m.desc.pixel_format.into()) {
                    return Ok(Err(DecodeError::Refused));
                }
                let desc = texture_desc(&m.desc, m.resource_id);
                let descriptor = self.platform.texture_descriptor(&desc);
                let form = creator::Form::of(named.map(|n| n.creator));
                let under = self.under_of(m.buffer_obj_id);
                note_asked_pitch(
                    form.name(),
                    &m.desc,
                    (m.offset, m.bytes_per_row),
                    named,
                    under,
                );
                self.texture_over_cache(device, m.buffer_obj_id)?;
                // The texture reads the guest's named buffer; a buffer the host
                // does not hold is a guest protocol error, not a refusal.
                let made = {
                    let Some(ObjHandle::Buffer(buffer)) = self.named(m.buffer_obj_id) else {
                        return Ok(Err(DecodeError::BadReference));
                    };
                    // A tiled texture, of any level count, is made by the platform's tiled form,
                    // a copy of the buffer's rows taken at its first use and again after each
                    // `TEXTURE_DID_MODIFY_DATA`, as the x86 Macs make it: the one the record
                    // names (`newTiledTextureWithDescriptor:offset:bytesPerRow:`), or, with no
                    // record (a guest that did not take `TEXTURE_CREATOR`), one of more than one
                    // level, which the tiled creator alone makes. Any other by the public form.
                    let tiled = form.tiled(levels);
                    let made = match tiled {
                        true => buffer.new_tiled_texture(&descriptor, m.offset, m.bytes_per_row)?,
                        false => buffer.new_texture(
                            OnFault::Return,
                            &descriptor,
                            m.offset,
                            m.bytes_per_row,
                        )?,
                    };
                    if made.is_some() {
                        // Of the public form, its rows' bytes where the platform laid it in place
                        // over them; a tiled texture is an image of its own, never in place.
                        let in_place = !tiled
                            && buffer.texture_lies_in_place(&descriptor, m.offset, m.bytes_per_row)
                                == Some(true);
                        let bytes = texture_bytes(&m.desc, m.bytes_per_row, None);
                        creator::count_made(named, levels, in_place.then_some(bytes), under);
                    } else {
                        log_refused_texture(&TextureOverBuffer {
                            obj_id: m.obj_id,
                            buffer_obj_id: m.buffer_obj_id,
                            buffer_length: buffer.length(),
                            desc: &m.desc,
                            offset: m.offset,
                            bytes_per_row: m.bytes_per_row,
                            bytes_per_image: None,
                            surface: None,
                        });
                    }
                    made
                };
                let span = self.span_of(m.buffer_obj_id);
                // Over a cache's buffer, the texture writes the buffer itself.
                let over_cache = self.over_cache_of(m.buffer_obj_id);
                let len = texture_bytes(&m.desc, m.bytes_per_row, None);
                if made.is_some() {
                    self.note_read_only_texture(span, m.buffer_obj_id, (m.offset, len), &m.desc);
                }
                match made {
                    Some(texture) => {
                        let mut entry = Entry::of(ObjHandle::Texture(texture)).over(span);
                        entry.unshaped =
                            self.unshaped_hold(over_cache, span, &m.desc, m.offset, len);
                        self.store(m.obj_id, entry.over_cache(over_cache));
                        Ok(Ok(()))
                    }
                    None => Ok(Err(DecodeError::Refused)),
                }
            }
            RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER => {
                let Some(m) = read::<RgfxLinearTextureFromBuffer>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                if !self.holds_resource_id(m.obj_id, m.resource_id) {
                    return Ok(Err(DecodeError::BadResourceId));
                }
                if !described::<P>(device, m.desc.pixel_format.into()) {
                    return Ok(Err(DecodeError::Refused));
                }
                let desc = texture_desc(&m.desc, m.resource_id);
                let descriptor = self.platform.texture_descriptor(&desc);
                // As TEXTURE_FROM_BUFFER's, by the platform's linear form, which takes a 2D
                // array and the bytes between its slices.
                let under = self.under_of(m.buffer_obj_id);
                note_asked_pitch("linear", &m.desc, (m.offset, m.bytes_per_row), None, under);
                self.texture_over_cache(device, m.buffer_obj_id)?;
                let made = {
                    let Some(ObjHandle::Buffer(buffer)) = self.named(m.buffer_obj_id) else {
                        return Ok(Err(DecodeError::BadReference));
                    };
                    let made = buffer.new_linear_texture(
                        &descriptor,
                        m.offset,
                        m.bytes_per_row,
                        m.bytes_per_image,
                    )?;
                    if made.is_none() {
                        log_refused_texture(&TextureOverBuffer {
                            obj_id: m.obj_id,
                            buffer_obj_id: m.buffer_obj_id,
                            buffer_length: buffer.length(),
                            desc: &m.desc,
                            offset: m.offset,
                            bytes_per_row: m.bytes_per_row,
                            bytes_per_image: Some(m.bytes_per_image),
                            surface: None,
                        });
                    }
                    made
                };
                let span = self.span_of(m.buffer_obj_id);
                // Over a cache's buffer, the texture writes the buffer itself.
                let over_cache = self.over_cache_of(m.buffer_obj_id);
                let len = texture_bytes(&m.desc, m.bytes_per_row, Some(m.bytes_per_image));
                if made.is_some() {
                    self.note_read_only_texture(span, m.buffer_obj_id, (m.offset, len), &m.desc);
                }
                match made {
                    Some(texture) => {
                        let mut entry = Entry::of(ObjHandle::Texture(texture)).over(span);
                        entry.unshaped =
                            self.unshaped_hold(over_cache, span, &m.desc, m.offset, len);
                        self.store(m.obj_id, entry.over_cache(over_cache));
                        Ok(Ok(()))
                    }
                    None => Ok(Err(DecodeError::Refused)),
                }
            }
            RGFX_CMD_TEXTURE_FROM_IOSURFACE => {
                let Some(m) = read::<RgfxTextureFromIOSurface>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                let facts = match surface_facts(&m, message) {
                    Ok(facts) => facts,
                    Err(e) => return Ok(Err(e)),
                };
                let plane = match surface_plane(&m, facts.as_ref()) {
                    Ok(plane) => plane,
                    Err(e) => return Ok(Err(e)),
                };
                if !self.holds_resource_id(m.obj_id, m.resource_id) {
                    return Ok(Err(DecodeError::BadResourceId));
                }
                if !described::<P>(device, m.desc.pixel_format.into()) {
                    return Ok(Err(DecodeError::Refused));
                }
                // Made by Metal's IOSurface creator over the buffer the guest keeps its copy
                // of the surface in, which stands for the surface: the plane lies in it as
                // TEXTURE_FROM_BUFFER places a texture, and plane 1 where the facts say. A
                // buffer the host does not hold is a guest protocol error.
                let mut desc = texture_desc(&m.desc, m.resource_id);
                let Some(ObjHandle::Buffer(buffer)) = self.named(m.buffer_obj_id) else {
                    return Ok(Err(DecodeError::BadReference));
                };
                let alpha =
                    surface_shapes::xr10_alpha(&m, &plane).filter(|a| a.end <= buffer.length());
                let span = self.span_of(m.buffer_obj_id);
                if let Some((at, _)) = span {
                    self.settle_surface(at);
                }
                // Over a device cache, a Private buffer, the texture is Private too, as Metal
                // makes a texture over a buffer in the buffer's storage mode; the guest's own
                // texture keeps the mode it asked (`surface_cache`).
                if span.is_some_and(|(at, _)| self.surface_caches.lock().has(at)) {
                    desc.resource_options = Some(
                        desc.resource_options.unwrap_or(0) & !surface_cache::STORAGE_MASK
                            | surface_cache::STORAGE_PRIVATE,
                    );
                }
                let descriptor = self.platform.texture_descriptor(&desc);
                // The copy's writers lie wholly inside the buffer, in the region.
                let writers = if m.writers_offset == RGFX_SURFACE_NO_WRITERS {
                    None
                } else {
                    let record = size_of::<RgfxSurfaceWriters>() as u64;
                    match span {
                        Some((at, length))
                            if m.writers_offset.is_multiple_of(8)
                                && m.writers_offset
                                    .checked_add(record)
                                    .is_some_and(|end| end <= length) =>
                        {
                            Some(at + m.writers_offset)
                        }
                        _ => return Ok(Err(DecodeError::Malformed)),
                    }
                };
                let info = device.pixel_format_info(u64::from(m.desc.pixel_format));
                let row_bytes = video::row_bytes(&info, m.desc.width, m.bytes_per_row);
                // In the per-shape form a texture over a cache is a view of its shape's image
                // (`surface_shapes`).
                let shaped = self.shaped_surface_texture(
                    device,
                    &m,
                    span.map(|(at, _)| at),
                    &info,
                    alpha.is_some(),
                )?;
                // Over a device cache laid out at the GPU's pitch the texture lies at the same
                // byte of the same row of its plane in the cache, its rows at the cache's pitch
                // (`surface_cache::Repitched`); one past its plane's texels there lies over the
                // block's wide home, at the surface's own place (`surface_cache`, "Wider than
                // the plane").
                let laid_out = self.entry(m.buffer_obj_id).and_then(|e| e.laid_out.clone());
                let laid = laid_out.as_deref().map(|laid| {
                    let rows = video::texel_rows(&info, m.desc.height);
                    laid_plane(laid, plane, row_bytes, rows)
                });
                let wide = match (laid, span) {
                    (Some(None), Some((block, _))) => {
                        let Some(home) = self.surface_caches.wide_home(device, block)? else {
                            log::warn!(
                                target: "reims_vgpu::graphics",
                                "the texture {:#x} over plane {} of the IOSurface {} passes its \
                                 plane's texels in its device cache laid out at the GPU's pitch, \
                                 and no wide home was made for it",
                                m.obj_id, m.plane, m.iosurface_id
                            );
                            return Ok(Err(DecodeError::Refused));
                        };
                        Some(home)
                    }
                    _ => None,
                };
                let laid_use = match (laid, span) {
                    (Some(_), Some((block, _))) => Some(LaidUse {
                        block,
                        wide: wide.is_some(),
                        writes: m.desc.usage == 0
                            || u64::from(m.desc.usage) & TEXTURE_USAGE_WRITES != 0,
                    }),
                    _ => None,
                };
                let plane = match laid {
                    Some(Some(laid)) => laid,
                    _ => plane,
                };
                // Over a home over the pages the texture is Shared, as the buffer over them is.
                let descriptor = match &wide {
                    Some((_, true)) => {
                        desc.resource_options =
                            Some(desc.resource_options.unwrap_or(0) & !surface_cache::STORAGE_MASK);
                        self.platform.texture_descriptor(&desc)
                    }
                    _ => descriptor,
                };
                let at = (plane.offset, plane.bytes_per_row);
                // The rt platform's boot diagnostics count the texture by how it is made.
                let form = match (&shaped, span) {
                    (Some(_), _) => "shape-view",
                    (None, None) => "over-buffer: no region",
                    (None, Some((block, _))) if !self.surface_caches.has(block) => {
                        "over-buffer: no cache"
                    }
                    (None, Some(_)) if !self.surface_caches.shaped() => "over-buffer: default form",
                    (None, Some(_)) => "over-buffer: unshaped",
                };
                let (made, shape) = match shaped {
                    Some((texture, shape)) => (Some(texture), Some(shape)),
                    None => {
                        if wide.is_none() {
                            self.texture_over_cache(device, m.buffer_obj_id)?;
                        }
                        let Some(ObjHandle::Buffer(cache)) = self.named(m.buffer_obj_id) else {
                            return Ok(Err(DecodeError::BadReference));
                        };
                        let buffer = wide.as_ref().map_or(cache, |(home, _)| home);
                        let made = buffer.new_texture_over_surface_plane(
                            OnFault::Return,
                            &descriptor,
                            plane,
                        )?;
                        if made.is_none() {
                            log_refused_texture(&TextureOverBuffer {
                                obj_id: m.obj_id,
                                buffer_obj_id: m.buffer_obj_id,
                                buffer_length: buffer.length(),
                                desc: &m.desc,
                                offset: m.offset,
                                bytes_per_row: m.bytes_per_row,
                                bytes_per_image: None,
                                surface: Some((m.iosurface_id, m.plane, facts)),
                            });
                        }
                        // Over a cache in the default form, the shape the per-shape form would
                        // make, for its counts alone (`surface_shapes`).
                        let shadow = made.as_ref().filter(|_| alpha.is_none()).and_then(|_| {
                            self.shadow_surface_shape(&m, span.map(|(at, _)| at), &info)
                        });
                        (made, shadow)
                    }
                };
                reims_vgpu_vulkan::rt_platform::diag::surface_texture(
                    made.as_ref(),
                    context_of(m.obj_id),
                    (
                        span.map_or(m.buffer_obj_id | (1 << 63), |(at, _)| at),
                        m.plane,
                    ),
                    (
                        u64::from(m.desc.usage),
                        row_bytes.saturating_mul(u64::from(m.desc.height)),
                    ),
                    form,
                );
                match made {
                    Some(texture) => {
                        // An id made again names only its new texture's surface.
                        self.forget_surface_texture(m.obj_id);
                        let mut entry = Entry::of(ObjHandle::Texture(texture)).over(span);
                        // A texture over a wide home lies in no place of the buffer a video op
                        // writes a picture through; one over the pages' view is let go of as a
                        // buffer over it is, on the surface worker.
                        entry.place = wide.is_none().then(|| video::PlanePlace {
                            buffer_obj_id: m.buffer_obj_id,
                            offset: at.0,
                            bytes_per_row: at.1,
                            in_surface: (m.offset, m.bytes_per_row),
                            row_bytes,
                            width: u64::from(m.desc.width),
                            height: u64::from(m.desc.height),
                            whole: video::whole_plane(
                                facts.as_ref(),
                                m.plane,
                                m.desc.width,
                                m.desc.height,
                            ),
                        });
                        // One that is no view of a shape's image lies over the buffer, or the
                        // wide home its writes are copied into the buffer from.
                        entry.over_cache = shape.is_none() && self.over_cache_of(m.buffer_obj_id);
                        entry.unshaped = self.unshaped_hold(
                            entry.over_cache,
                            span,
                            &m.desc,
                            at.0,
                            at.1.saturating_mul(u64::from(m.desc.height)),
                        );
                        if let Some(over) = &mut entry.unshaped {
                            over.alpha = alpha;
                            if over.alpha.is_some() {
                                reims_vgpu_vulkan::answer::count_kind(
                                    surface_shapes::XR10_BOTH_PLANES,
                                );
                            }
                        }
                        entry.laid_use = laid_use;
                        entry.shape = shape;
                        entry.over_view = matches!(wide, Some((_, true)));
                        // A present shows the texture over plane 0: the display's view of it
                        // lives with its entry (`ShownView`).
                        entry.shown_view = (m.plane == 0).then(Arc::default);
                        self.store(m.obj_id, entry);
                        if m.plane == 0 {
                            (self.shared.surfaces.lock()).name(m.obj_id, m.iosurface_id, writers);
                        }
                        Ok(Ok(()))
                    }
                    None => Ok(Err(DecodeError::Refused)),
                }
            }
            RGFX_CMD_VIDEO_SESSION_CREATE => {
                let Some(m) = read::<RgfxVideoSessionCreate>(message) else {
                    return Ok(Err(DecodeError::Malformed));
                };
                let Some(session) =
                    (self.shared.video.get()).and_then(|video| video.session(m.codec, m.direction))
                else {
                    log::warn!(
                        target: "reims_vgpu::graphics",
                        "video session {:#x} not made: the host has no codec {} in direction {}",
                        m.obj_id, m.codec, m.direction
                    );
                    return Ok(Err(DecodeError::Refused));
                };
                if self.records() {
                    session.keep_for_save();
                }
                let hold = video::SessionHold::new(m.obj_id, session, &self.shared.video_worker);
                self.insert(m.obj_id, ObjHandle::VideoSession(hold))
            }
            RGFX_CMD_RENDER_PIPELINE_CREATE
            | RGFX_CMD_MESH_RENDER_PIPELINE_CREATE
            | RGFX_CMD_COMPUTE_PIPELINE_CREATE => self.decode_pipeline(device, message),
            RGFX_CMD_COMMAND_BUFFER => {
                let drain = self.command_buffer_drain();
                if drain.is_none() && self.context_closed() {
                    return Ok(Err(DecodeError::ContextClosed));
                }
                self.decode_command_buffer(device, message, drain)
            }
            _ => Ok(Err(DecodeError::UnknownCommand)),
        }
    }

    /// The current context's drain, which a command buffer of it holds until its completion
    /// handler has run. It is taken once a message, before the message's view of the context's
    /// table, so a drain begun after that view was taken waits for the buffer
    /// ([`Self::drain_context`]); a stand-in for the buffer holds the same. `None` with no
    /// context, or one with no state, whose buffer names none of its objects: it makes it none,
    /// as only a create does ([`Self::context_made`]). Taken under the states' lock, so a close
    /// either finds the drain taken or has taken the context's own.
    pub(crate) fn command_buffer_drain(&self) -> Option<Arc<Drain>> {
        if let Some(drain) = self.drain.borrow().as_ref() {
            return Some(Arc::clone(drain));
        }
        let context = self.context?;
        let drain = {
            let contexts = self.shared.contexts.lock();
            Arc::clone(&*contexts.get(&context)?.drain.lock())
        };
        *self.drain.borrow_mut() = Some(Arc::clone(&drain));
        Some(drain)
    }

    /// Carries out `op`, the platform's part of a range message of a `Managed` object (`what`
    /// `obj_id`), which reaches the platform's next submission, once each command buffer of the
    /// current context answered `CB_SUBMITTED` at its take before now is committed
    /// ([`sequencer`]): at once where none is out, else on the thread that commits the last of
    /// them, with no wait here. It holds `drain`, its context's, until it has run, so the
    /// context's close and its blocks' releases are answered after it; the context's command
    /// buffers begun after it are committed after it. A raise of the platform's at it is logged,
    /// as a message not carried out.
    fn after_submitted(
        &self,
        what: &'static str,
        obj_id: u64,
        drain: Option<Arc<Drain>>,
        op: impl FnOnce() -> RaiseResult<()> + Send + 'static,
    ) {
        let run = move || {
            if let Err(raise) = refusing(op) {
                log::warn!(
                    target: "reims_vgpu::graphics", kind:% = raise;
                    "{what} of object {obj_id:#x} was not carried out: the platform raised \
                     ({raise:?})"
                );
                reims_vgpu_vulkan::answer::count_kind(FAULTED);
            }
            drop(drain);
        };
        match self.context {
            // While a command buffer of the context has parts out, after its last part
            // ([`split`]).
            Some(context) => {
                let gate = Arc::clone(&self.shared.split_gate);
                let run = Box::new(move || gate.range(context, Box::new(run)));
                self.shared.sequencer.after_context(context, run);
            }
            None => run(),
        }
    }

    /// `TEXTURE_DID_MODIFY_DATA`: the platform's `didModifyData` of the texture, which a tiled
    /// texture (the platform's tiled form, of any level count) takes its copy of the buffer's
    /// bytes again from at its next use, after the context's buffers answered before it are
    /// committed and before every command buffer of the context begun after it
    /// ([`Self::after_submitted`], which `drain` is held through), as a `Managed` range is
    /// carried out; a texture of the public form reads the bytes as they lie, and takes nothing.
    /// Its cause, where the message carries one, is counted alone ([`creator`]). A bad reference
    /// for an object that is no texture.
    fn texture_did_modify_data(
        &self,
        message: &[u8],
        drain: Option<Arc<Drain>>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        let Some(m) = read::<RgfxTextureDidModifyData>(message) else {
            return Ok(Err(DecodeError::Malformed));
        };
        // Its cause and the texture's creator, where the guest took `TEXTURE_CREATOR`: counted,
        // the message carried out as it would be without them (`creator`).
        let cause = match creator::modified_cause(&m.header, message) {
            Ok(cause) => cause,
            Err(error) => return Ok(Err(error)),
        };
        creator::count_modified(cause);
        // One whose create the host refused holds no copy to take again ([`refused`]).
        if let Some(ObjHandle::Refused(r)) = self.named(m.obj_id) {
            r.used(m.obj_id);
            return Ok(Ok(()));
        }
        let Some(ObjHandle::Texture(texture)) = self.named(m.obj_id) else {
            return Ok(Err(DecodeError::BadReference));
        };
        let texture = texture.clone_ref();
        self.after_submitted("TEXTURE_DID_MODIFY_DATA", m.obj_id, drain, move || {
            texture.did_modify_data();
            Ok(())
        });
        Ok(Ok(()))
    }

    /// Inserts a new object's handle under its guest-picked id.
    fn insert(&self, obj_id: u64, handle: ObjHandle<P>) -> RaiseResult<Result<(), DecodeError>> {
        self.insert_over(obj_id, handle, None)
    }

    /// Inserts a new object's handle under its guest-picked id, with the region span it lies over,
    /// where it lies over one.
    fn insert_over(
        &self,
        obj_id: u64,
        handle: ObjHandle<P>,
        span: Option<(u64, u64)>,
    ) -> RaiseResult<Result<(), DecodeError>> {
        self.store(obj_id, Entry::of(handle).over(span));
        Ok(Ok(()))
    }

    /// Stores `entry` under `obj_id`, in place of what the id named.
    fn store(&self, obj_id: u64, entry: Entry<P>) {
        self.forget_library(obj_id);
        self.put(obj_id, entry);
    }

    /// Stores `entry` under `obj_id` in its context's table, in place of what the id named, which
    /// is let go of where no view needs it; the message sees it from now on.
    fn put(&self, obj_id: u64, entry: Entry<P>) {
        let entry = self.recorded(obj_id, entry);
        let context = self.context_made(context_of(obj_id));
        let pending = self.uncommitted_over(&context, obj_id);
        let (at, replaced) = context.insert_after(obj_id, entry, self.view_at(&context), pending);
        self.saw(&context, obj_id, Some(at));
        // As a store over a live id let go of what it named.
        drop(replaced.map(tables::Removed::into_entry));
    }

    /// `entry` with the record of the message that made it as `obj_id` ([`record`]), where it has
    /// none yet and records are kept.
    fn recorded(&self, obj_id: u64, mut entry: Entry<P>) -> Entry<P> {
        if entry.record.is_none() {
            entry.record = self.take_record(obj_id);
        }
        entry
    }

    /// [`Self::store`], where `live` answers, under the states' lock where the context has no
    /// state ([`Self::context_made_if`]) and under the table's lock, that the object is still to
    /// be stored: one `live` refuses is let go of, and makes its context no state. `seen_from`,
    /// where given, is a clock of the table before the store that views taken from then on name
    /// the entry at ([`Context::stored_for`]).
    fn store_if(
        &self,
        obj_id: u64,
        entry: Entry<P>,
        seen_from: Option<u64>,
        live: impl Fn() -> bool,
    ) {
        let Some(context) = self.context_made_if(context_of(obj_id), &live) else {
            return;
        };
        let entry = self.recorded(obj_id, entry);
        let pending = self.uncommitted_over(&context, obj_id);
        let seen_from = [seen_from, self.view_at(&context)]
            .into_iter()
            .flatten()
            .min();
        if let Some((at, replaced)) = context.insert_if(obj_id, entry, seen_from, pending, &live) {
            self.saw(&context, obj_id, Some(at));
            drop(replaced.map(tables::Removed::into_entry));
        }
    }

    /// [`Self::store`], for a create its context's lane handed to a worker
    /// ([`Self::open_for_create`] made the context's state then): where the context closed since,
    /// it has no state, the object is let go of, and the closed context is made no state again.
    fn store_late(&self, obj_id: u64, entry: Entry<P>) {
        let id_context = context_of(obj_id);
        let Some(context) =
            self.context_made_if(id_context, || !self.shared.closed.closed(id_context))
        else {
            return;
        };
        self.forget_library(obj_id);
        let entry = self.recorded(obj_id, entry);
        let pending = self.uncommitted_over(&context, obj_id);
        let (at, replaced) = context.insert_after(obj_id, entry, self.view_at(&context), pending);
        self.saw(&context, obj_id, Some(at));
        drop(replaced.map(tables::Removed::into_entry));
    }

    /// The clock of the message's view of `context`'s table, where it took one: a make of the
    /// message's is named by that view ([`Self::saw`]), so it is kept for it ([`tables`]).
    fn view_at(&self, context: &Arc<Context<P>>) -> Option<u64> {
        let views = self.views.borrow();
        views
            .iter()
            .find(|v| Arc::ptr_eq(v.context(), context))
            .map(View::at)
    }

    /// The pipelines `ids`, pending as the command buffer the message carries was begun, which its
    /// walk then waited for on its lane (`GraphicsControl::carry_out`): the message's view of
    /// each one's table names it where it was stored since, for a view taken as early as the
    /// message's ([`Context::stored_for`]), as the view would had it been taken after the store.
    /// One not stored (cancelled, or the device reset) stays unnamed.
    pub(crate) fn see_stored(&self, ids: &[u64]) {
        self.recent.clear();
        let views = self.views.borrow();
        for &id in ids {
            let context = context_of(id);
            if let Some(view) = views.iter().find(|v| v.context().id == context)
                && let Some(at) = view.context().stored_for(id, view.at())
            {
                view.made(id, at);
            }
        }
    }

    /// The clock of `obj_id`'s context's table now, 0 where the context has no table
    /// ([`PipelineJob::seen_from`]).
    fn table_clock(&self, obj_id: u64) -> u64 {
        self.context_state(context_of(obj_id))
            .map_or(0, |context| context.clock())
    }

    /// The message's own change of `obj_id` in `context`'s table: made at `at`, or removed.
    fn saw(&self, context: &Arc<Context<P>>, obj_id: u64, at: Option<std::ptr::NonNull<Entry<P>>>) {
        self.recent.clear();
        for view in self.views.borrow().iter() {
            if Arc::ptr_eq(view.context(), context) {
                match at {
                    Some(at) => view.made(obj_id, at),
                    None => view.removed(obj_id),
                }
            }
        }
    }

    /// Removes what `obj_id` names (an `OBJECT_DESTROY`): its CPU copy and then its object are let
    /// go of, each in a refusal scope ([`drop_refused`]), at once, or where an open view names
    /// it or a command buffer its process posted before the destroy is not yet committed, once
    /// the last such view closes and the last such buffer is committed ([`tables`]); a texture's
    /// surface names are forgotten. A buffer over a block's surface view is let go of on the views'
    /// let-go worker, where it may be the last hold of the view's mapping ([`surface_pages`],
    /// [`views_let_go`]), and a video session on the video worker ([`video::SessionHold`]). An
    /// object at the platform's own address is counted where a command buffer of its context is
    /// posted or running ([`unkept`], "Destroys in flight").
    fn remove(&self, obj_id: u64) {
        let Some(context) = self.context_state(context_of(obj_id)) else {
            return;
        };
        self.saw(&context, obj_id, None);
        let pending = self.uncommitted(context.id);
        let posted = !pending.is_empty();
        let Some((retired, removed)) = context.remove_after(obj_id, pending) else {
            return;
        };
        // A buffer posted and not yet committed, or one begun and not yet complete, which holds
        // the context's drain (`Drain`), read under its lock alone.
        if let Some(code) = retired.in_flight
            && (posted || Arc::strong_count(&context.drain.lock()) > 1)
        {
            reims_vgpu_vulkan::answer::count_kind(code);
        }
        if let Some(removed) = removed {
            let Entry {
                managed,
                handle,
                span,
                over_view,
                shown_view,
                own_block,
                ..
            } = removed.into_entry();
            // Nothing else: a texture's drop gives back the resource id the guest picked, and a
            // buffer's over host memory the GPU address, which the guest's next create may take
            // at once. The display's view of a texture holds what the texture holds, and goes
            // with it.
            if over_view {
                // Behind its block's let-gos, or its own where it has no block, before its
                // block's release's.
                let key = span.map_or(obj_id, |(offset, _)| offset);
                (self.shared.views_let_go).drop_later_unbounded(
                    key,
                    obj_id,
                    (managed, handle, shown_view),
                );
            } else {
                if let Some(copy) = managed {
                    drop_refused(obj_id, copy);
                }
                drop_refused(obj_id, handle);
                drop_refused(obj_id, shown_view);
            }
            // After the object that lay in it.
            drop(own_block);
        }
        if retired.texture {
            self.forget_surface_texture(obj_id);
        }
    }

    /// Logs, at trace, a texture `m` placed in a heap: its heap, what memory that lies over,
    /// and the texture's offset and size there, so a run tells which of a heap's resources lie
    /// where in it, and which share its bytes.
    fn log_placed_texture(
        &self,
        device: &P::Device,
        m: &RgfxTextureCreate,
        descriptor: &P::TextureDescriptor,
    ) {
        let target = "reims_vgpu::graphics::surface_pages";
        if !log::log_enabled!(target: target, log::Level::Trace) {
            return;
        }
        let size = device
            .heap_texture_size_and_align(descriptor)
            .map_or(0, |s| s.size);
        log::trace!(
            target: target,
            "TEXTURE_CREATE in the heap {:#x} over {}: object {:#x}, {size:#x} bytes at {:#x}, \
             {}x{}x{} format {} of {} levels and {} slices",
            m.heap_obj_id,
            heap_memory(self.ram_of(m.heap_obj_id)),
            m.obj_id,
            m.heap_offset,
            m.desc.width,
            m.desc.height,
            m.desc.depth,
            m.desc.pixel_format,
            m.desc.mipmap_level_count,
            m.desc.array_length
        );
    }

    /// The region span `obj_id`'s object lies over, where it is one the current context may name
    /// and lies over one.
    fn span_of(&self, obj_id: u64) -> Option<(u64, u64)> {
        self.entry(obj_id).and_then(|e| e.span)
    }

    /// Whether the object `obj_id` names lies over a device cache's buffer itself
    /// ([`Entry::over_cache`]).
    pub(super) fn over_cache_of(&self, obj_id: u64) -> bool {
        self.entry(obj_id).is_some_and(|e| e.over_cache)
    }

    /// In the per-shape form, the hold on its cache of a texture `desc` describes made over a
    /// device cache's buffer itself (`over_cache`, the buffer's `span`), covering the `length`
    /// bytes of the buffer at `offset` ([`surface_cache::Unshaped`]): while it lives, the buffer is
    /// kept as current as the shapes. `None` for any other texture, and in the default form.
    fn unshaped_hold(
        &self,
        over_cache: bool,
        span: Option<(u64, u64)>,
        desc: &RgfxTextureDescriptor,
        offset: u64,
        length: u64,
    ) -> Option<surface_cache::Unshaped> {
        let (true, Some((block, _))) = (over_cache, span) else {
            return None;
        };
        let writes = desc.usage == 0 || u64::from(desc.usage) & TEXTURE_USAGE_WRITES != 0;
        let bytes = offset..offset.saturating_add(length);
        self.surface_caches.unshaped(block, writes, bytes)
    }

    /// What the bytes of the buffer `obj_id` names are ([`creator::Under`]), as its entry holds
    /// them: the host's own for an object the current context may not name.
    fn under_of(&self, obj_id: u64) -> creator::Under {
        let Some(e) = self.entry(obj_id) else {
            return creator::Under::Host;
        };
        let pages = e.bytes.is_some_and(|b| b.ram.is_some());
        let region = match e.bytes {
            Some(b) if b.ram.is_none() => Some((b.at, b.length)),
            _ => e.span,
        };
        creator::Under::of(region, pages, e.over_view, e.over_cache)
    }

    /// A texture is about to be made over the buffer `obj_id` names: where that is a device
    /// cache's buffer itself ([`Entry::over_cache`]) that lacks the pages its shapes took, the
    /// buffer takes them first, so the texture reads the surface, not the zeros of its memory's
    /// make ([`surface_cache::Caches::texture_over`]; the cache's module doc, "Straight fills").
    fn texture_over_cache(&self, device: &P::Device, obj_id: u64) -> RaiseResult<()> {
        match self.entry(obj_id) {
            Some(e) if e.over_cache => match e.span {
                Some((block, _)) => self.surface_caches.texture_over(device, block),
                None => Ok(()),
            },
            _ => Ok(()),
        }
    }

    /// The host bytes of the heap over a pages block's guest RAM `obj_id` names
    /// (`HEAP_OVER_PAGES`): its first byte and length.
    fn ram_of(&self, obj_id: u64) -> Option<(HostPtr, u64)> {
        self.entry(obj_id).and_then(|e| e.ram)
    }

    /// What keeps the host bytes of the heap `obj_id` names mapped ([`Entry::ram_kept`]), where
    /// the current context may name it and it lies over some.
    fn ram_kept_of(&self, obj_id: u64) -> Option<BytesKeep> {
        self.entry(obj_id).and_then(|e| e.ram_kept.clone())
    }

    /// Where the contents of the buffer over the guest's memory `obj_id` names lie, where the
    /// current context may name it ([`GuestBytes`]).
    fn bytes_of(&self, obj_id: u64) -> Option<GuestBytes> {
        self.entry(obj_id).and_then(|e| e.bytes)
    }

    /// Whether an object the decoder holds lies in the `size` bytes at region offset `offset`:
    /// the block they make is not to be given out again while it does.
    pub(crate) fn span_in_use(&self, offset: u64, size: u64) -> bool {
        let contexts: Vec<Arc<Context<P>>> =
            self.shared.contexts.lock().values().cloned().collect();
        contexts.iter().any(|c| c.span_in(offset, size))
    }

    /// Whether a buffer or heap of `context`'s starts in the `length` bytes of GPU addresses at
    /// `gpu_address`: the Private block they make, which the context holds and in which its guest
    /// places each of its objects whole (`PRIVATE_TAKE`), is not to be given out again while one
    /// does. It looks at every object of the context alone: another context's pin there is that
    /// context's own pick, made outside every block it does not hold (`Self::pin_block`), and
    /// keeps no block from its holder. It asks no device cache's buffer its address
    /// ([`Entry::over_cache`]): the host makes it in a block of its own, never in a guest's, and a
    /// video cache's lies in an exported block, whose `gpuAddress` would hand out an address of
    /// it.
    pub(crate) fn addresses_in_use(&self, context: u32, gpu_address: u64, length: u64) -> bool {
        let end = gpu_address.saturating_add(length);
        let Some(c) = self.shared.contexts.lock().get(&context).cloned() else {
            return false;
        };
        let mut found = false;
        c.for_each_live(|_, entry| {
            let at = match &entry.handle {
                ObjHandle::Buffer(_) if entry.over_cache => return,
                ObjHandle::Buffer(buffer) => buffer.gpu_address(),
                ObjHandle::Heap(heap) => heap.gpu_address(),
                _ => return,
            };
            found |= (gpu_address..end).contains(&at);
        });
        found
    }

    /// Begins a drain of `context`'s command buffers: `answer` is given once every one the decoder
    /// has begun for the context has finished its completion handler, those begun before an
    /// earlier drain among them, and not later ones. The drain is returned for the caller to drop
    /// with no lock held: the answer goes then where no buffer is in flight, else on the GPU
    /// thread of the last to finish. `closed` ends the context's drains and its state (its
    /// `CONTEXT_CLOSE`); else a new one begins for its later buffers, held by this one
    /// ([`Drain`]). A context with no state has no buffer to wait for, and is made none. A drain
    /// of a context closed before, whose close's drain has not ended (a release the kext posted
    /// behind the close), gives `answer` only once that one has ended too.
    pub(crate) fn drain_context(
        &self,
        context: u32,
        closed: bool,
        answer: DrainAnswer,
    ) -> Arc<Drain> {
        self.shared.drain_context(context, closed, answer)
    }

    /// A block's release's drain of `context`'s command buffers (`BLOCK_RELEASE`): as
    /// [`Self::drain_context`]'s, begun only once every command buffer the context's queues'
    /// rings published before now, taken or not, has been committed, stood in for or failed, or
    /// its queue ended (its destroy, or its context's close), as an entry removed from the
    /// context's table waits for them ([`tables`], "After the buffers posted before it"). A
    /// buffer posted before the release and not yet begun may still write the block's pages
    /// through an object its process destroyed before the release, which the table keeps for it
    /// and the release's refusal does not see: a buffer over a pages block, by its GPU address, or
    /// a texture over a surface's shape in place over its pages, by its resource index
    /// (`surface_pages`, "The cache"); the kext unwires the pages at the answer. The wait
    /// blocks no thread: the drain is begun by whichever thread ends the wait, the commit of the
    /// last such buffer or its queue's end ([`Shared::settle_held_releases`]), or here where none
    /// is left; the device's reset drops the wait ([`Shared::reset_held_releases`]). The returned
    /// drain is the release's: its holders hold the answer, which goes once they let go of it and
    /// the drain begun after the wait has ended.
    pub(crate) fn drain_context_after_published(
        &self,
        context: u32,
        answer: DrainAnswer,
    ) -> Arc<Drain> {
        let pending = self.uncommitted(context);
        if pending.is_empty() {
            return self.drain_context(context, false, answer);
        }
        let gate = Arc::new(Drain {
            answers: Mutex::new(vec![answer]),
            later: Mutex::new(None),
        });
        let hold = Arc::clone(&gate);
        let shared = Arc::downgrade(&self.shared);
        let then: DrainAnswer = Box::new(move || match shared.upgrade() {
            Some(shared) => {
                drop(shared.drain_context(context, false, Box::new(move || drop(hold))))
            }
            None => drop(hold),
        });
        self.shared.held_releases.lock().push(HeldRelease {
            pending,
            then: Some(then),
        });
        // A commit that raised its mark before the wait was listed found none to end: looked at
        // again now that it is.
        self.shared.settle_held_releases();
        gate
    }

    /// `BLOCK_UNSHARE` by `context` of the shared block at `block`, which other contexts still
    /// hold, or its hold's end at its close or at the block's release where its unshare had not
    /// come: the block's release is answered only once every command buffer the decoder began for
    /// the context before this has finished as well ([`Self::after_unshares`]), since the kext
    /// gives the block's memory back at that answer. The drain is returned for the caller to drop
    /// with no lock held, as [`Self::drain_context`]'s is.
    pub(crate) fn block_unshared(&self, context: u32, block: u64) -> Arc<Drain> {
        let gate = Arc::clone(self.shared.unshared.lock().entry(block).or_default());
        self.drain_context(context, false, Box::new(move || drop(gate)))
    }

    /// `answer`, the answer to the release of the block at `block`, given once every command
    /// buffer its earlier holders began before their `BLOCK_UNSHARE` has finished too
    /// ([`Self::block_unshared`]): `answer` itself where none let the block go.
    pub(crate) fn after_unshares(&self, block: u64, answer: DrainAnswer) -> DrainAnswer {
        let Some(gate) = self.shared.unshared.lock().remove(&block) else {
            return answer;
        };
        gate.answers.lock().push(answer);
        Box::new(move || drop(gate))
    }

    /// `RENDER_PIPELINE_CREATE` and `COMPUTE_PIPELINE_CREATE`, carried out at once: the create is
    /// prepared ([`Self::prepare_pipeline`]) and compiled ([`compile_pipeline`]), its reflection
    /// reply goes to the reflection sink, and its make is finished ([`CompiledPipeline::finish`])
    /// and the pipeline stored ([`Self::finish_pipeline`]). The device's host runs the same steps
    /// with the compile and the finish on a thread of its own.
    fn decode_pipeline(
        &mut self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), DecodeError>> {
        let job = match self.prepare_pipeline(message) {
            Ok(job) => job,
            Err(e) => {
                if let (Some(sink), Some(refused)) =
                    (&self.sinks.reflection, refused_reply(message))
                {
                    sink(PipelineReply::of(refused));
                }
                return Ok(Err(e));
            }
        };
        let seqno = job.seqno;
        let compiled = compile_refusing::<P>(device, job);
        let refused = compiled.is_refused();
        if let Some(sink) = self.sinks.reflection.clone() {
            sink(compiled.reply());
        }
        compiled.finish(seqno);
        self.finish_pipeline(compiled);
        Ok(if refused {
            Err(DecodeError::Refused)
        } else {
            Ok(())
        })
    }

    /// The key of pipeline create `message` ([`pipeline_key::pipeline_key`]): of the libraries it
    /// names, each by the content key the device holds it under, where it holds every one so.
    fn pipeline_key(&self, message: &[u8]) -> Option<PipelineKey> {
        let libraries = self.shared.libraries.lock();
        pipeline_key::pipeline_key(message, |id| libraries.key_of(id))
    }

    /// The key of the function `name`, specialised by `constants`, of library `library`
    /// ([`describe::function_key`]): by the content key the device holds the library under,
    /// where it holds one.
    fn function_key(&self, library: u64, name: &str, constants: &[FunctionConstant]) -> String {
        let held = self.shared.libraries.lock().key_of(library);
        describe::function_key(held, library, name, constants)
    }

    /// The first step of a pipeline create, with the table at hand: its libraries resolved from
    /// the table, its entry points, constants and whole descriptor read from the message, so the
    /// compile needs nothing of the decoder's. A library reference that names no library is a
    /// guest protocol error, as the other creates treat one ([`DecodeError::BadReference`]); a
    /// span the message does not cover, a name that is not UTF-8, more than eight colour
    /// attachments, a vertex or stage-input buffer or attribute index past Metal's last (30), or a
    /// linked function in no list Metal has, is [`DecodeError::Malformed`]. A render create naming
    /// library 0 and no name for its fragment function has none (a pipeline that does not
    /// rasterize); one naming so no vertex function, and a compute create naming so no kernel, is
    /// [`DecodeError::NoFunction`], the bundle's create of a nil function. The caller answers each
    /// of these refused at once, as its process waits for the reply ([`refused_reply`]).
    ///
    /// Every field the wire carries reaches the platform's creator: the render form's functions,
    /// vertex descriptor, colour attachments (format, blending, factors, operations, write mask),
    /// depth and stencil formats, raster sample count, alpha-to-coverage and alpha-to-one,
    /// rasterization, input primitive topology, maximum vertex amplification count, indirect
    /// command buffer support, the vertex and fragment stages' linked functions, and its label;
    /// the compute form's function, threadgroup-size multiple, maximum threads per threadgroup,
    /// maximum call stack depth, indirect command buffer support, stage-input descriptor, linked
    /// functions and OpenCL mode. Each function is specialised by the index-keyed constants the wire
    /// carries for it, and each linked function made with the options the guest made it with.
    pub(crate) fn prepare_pipeline(&self, message: &[u8]) -> Result<PipelineJob<P>, DecodeError> {
        self.record_create(message);
        let mut job = self.read_pipeline(message)?;
        job.record = self.take_record(job.obj_id);
        Ok(job)
    }

    /// [`Self::prepare_pipeline`], but for the pipeline's record.
    fn read_pipeline(&self, message: &[u8]) -> Result<PipelineJob<P>, DecodeError> {
        let library = |obj_id: u64| self.library_ref(obj_id);
        let header = read::<RgfxMsgHeader>(message).ok_or(DecodeError::Malformed)?;
        if header.r#type == RGFX_CMD_COMPUTE_PIPELINE_CREATE {
            let m = read::<RgfxComputePipelineCreate>(message).ok_or(DecodeError::Malformed)?;
            if m.function_library_obj_id == 0 && m.name_len == 0 {
                return Err(DecodeError::NoFunction);
            }
            let library = library(m.function_library_obj_id)?;
            let name =
                str_tail(message, m.name_offset, m.name_len).ok_or(DecodeError::Malformed)?;
            let constants = constants_tail(message, m.constants_offset, m.constant_count)
                .ok_or(DecodeError::Malformed)?;
            let linked = self.linked_tail(message, m.linked_offset, m.linked_count)?;
            let libraries = self.pipeline_libraries(message, &m)?;
            let stage_input = stage_input(message, &m)?;
            let fields = ComputeFields {
                threadgroup_size_is_multiple_of_execution_width: m.flags
                    & RGFX_COMPUTE_PIPELINE_TG_MULTIPLE_OF_EXEC_WIDTH
                    != 0,
                max_total_threads_per_threadgroup: m.max_total_threads_per_threadgroup.into(),
                max_call_stack_depth: m.max_call_stack_depth.into(),
                support_indirect_command_buffers: m.flags & RGFX_COMPUTE_PIPELINE_SUPPORT_ICB != 0,
                stage_input,
                open_cl_mode: m.flags & RGFX_COMPUTE_PIPELINE_OPENCL_MODE != 0,
            };
            let what = describe::compute(
                &fields,
                &self.function_key(m.function_library_obj_id, name, &constants),
                linked.len(),
                libraries
                    .preloaded
                    .len()
                    .saturating_add(libraries.loaded.len()),
            );
            return Ok(PipelineJob {
                obj_id: m.obj_id,
                seqno: m.header.seqno,
                seen_from: self.table_clock(m.obj_id),
                key: self.pipeline_key(message),
                what,
                record: None,
                shape: PipelineShape::Compute {
                    library,
                    name: name.to_owned(),
                    constants,
                    linked,
                    libraries,
                    fields,
                },
            });
        }
        if header.r#type == RGFX_CMD_MESH_RENDER_PIPELINE_CREATE {
            return self.prepare_mesh_pipeline(message);
        }
        let m = read::<RgfxRenderPipelineCreate>(message).ok_or(DecodeError::Malformed)?;
        if m.vertex_library_obj_id == 0 && m.vertex_name_len == 0 {
            return Err(DecodeError::NoFunction);
        }
        let vertex_library = library(m.vertex_library_obj_id)?;
        let vertex_name = str_tail(message, m.vertex_name_offset, m.vertex_name_len)
            .ok_or(DecodeError::Malformed)?;
        let vertex_constants =
            constants_tail(message, m.vertex_constants_offset, m.vertex_constant_count)
                .ok_or(DecodeError::Malformed)?;
        let fragment = if m.fragment_library_obj_id == 0 && m.fragment_name_len == 0 {
            None
        } else {
            let name = str_tail(message, m.fragment_name_offset, m.fragment_name_len)
                .ok_or(DecodeError::Malformed)?;
            let constants = constants_tail(
                message,
                m.fragment_constants_offset,
                m.fragment_constant_count,
            )
            .ok_or(DecodeError::Malformed)?;
            Some((
                library(m.fragment_library_obj_id)?,
                name.to_owned(),
                constants,
            ))
        };
        let label = if m.label_len == 0 {
            None
        } else {
            Some(
                str_tail(message, m.label_offset, m.label_len)
                    .ok_or(DecodeError::Malformed)?
                    .to_owned(),
            )
        };
        let vertex_linked =
            self.linked_tail(message, m.vertex_linked_offset, m.vertex_linked_count)?;
        let fragment_linked =
            self.linked_tail(message, m.fragment_linked_offset, m.fragment_linked_count)?;
        let fields = render_fields(message, &m)?;
        let what = describe::render(
            &fields,
            &self.function_key(m.vertex_library_obj_id, vertex_name, &vertex_constants),
            fragment
                .as_ref()
                .map(|(_, name, constants)| {
                    self.function_key(m.fragment_library_obj_id, name, constants)
                })
                .as_deref(),
            (vertex_linked.len(), fragment_linked.len()),
        );
        Ok(PipelineJob {
            obj_id: m.obj_id,
            seqno: m.header.seqno,
            seen_from: self.table_clock(m.obj_id),
            key: self.pipeline_key(message),
            what,
            record: None,
            shape: PipelineShape::Render {
                vertex_library,
                vertex_name: vertex_name.to_owned(),
                vertex_constants,
                fragment,
                label,
                vertex_linked,
                fragment_linked,
                fields,
            },
        })
    }

    /// [`Self::prepare_pipeline`] of a `MESH_RENDER_PIPELINE_CREATE`: its object, mesh and
    /// fragment functions, each stage's constants and linked functions, its label and the rest of
    /// its descriptor. A create naming library 0 and no name for its object function has none (a
    /// pipeline with no object stage), and likewise for its fragment function (one that does not
    /// rasterize); one with no mesh function is [`DecodeError::Malformed`], as the bundle ends
    /// the process at such a descriptor before posting it, as Metal does.
    fn prepare_mesh_pipeline(&self, message: &[u8]) -> Result<PipelineJob<P>, DecodeError> {
        let m = read::<RgfxMeshRenderPipelineCreate>(message).ok_or(DecodeError::Malformed)?;
        let stage = |library: u64, (name_offset, name_len): (u32, u32), (at, count): (u32, u32)| {
            if library == 0 && name_len == 0 {
                return Ok(None);
            }
            let name = str_tail(message, name_offset, name_len).ok_or(DecodeError::Malformed)?;
            let constants = constants_tail(message, at, count).ok_or(DecodeError::Malformed)?;
            Ok(Some((
                self.library_ref(library)?,
                name.to_owned(),
                constants,
            )))
        };
        let object = stage(
            m.object_library_obj_id,
            (m.object_name_offset, m.object_name_len),
            (m.object_constants_offset, m.object_constant_count),
        )?;
        let mesh = stage(
            m.mesh_library_obj_id,
            (m.mesh_name_offset, m.mesh_name_len),
            (m.mesh_constants_offset, m.mesh_constant_count),
        )?
        .ok_or(DecodeError::Malformed)?;
        let fragment = stage(
            m.fragment_library_obj_id,
            (m.fragment_name_offset, m.fragment_name_len),
            (m.fragment_constants_offset, m.fragment_constant_count),
        )?;
        let label = if m.label_len == 0 {
            None
        } else {
            Some(
                str_tail(message, m.label_offset, m.label_len)
                    .ok_or(DecodeError::Malformed)?
                    .to_owned(),
            )
        };
        let in_use = usize::try_from(m.color_attachment_count)
            .ok()
            .filter(|&n| n <= m.colors.len())
            .ok_or(DecodeError::Malformed)?;
        let colors = m.colors[..in_use]
            .iter()
            .zip(0u64..)
            .map(|(c, index)| (index, color_attachment(c)))
            .collect();
        let size = |[width, height, depth]: [u32; 3]| {
            MtlSize::new(width.into(), height.into(), depth.into())
        };
        let key = |library: u64, stage: &Option<StageRef<P>>| {
            stage
                .as_ref()
                .map(|(_, name, constants)| self.function_key(library, name, constants))
        };
        let (object_key, fragment_key) = (
            key(m.object_library_obj_id, &object),
            key(m.fragment_library_obj_id, &fragment),
        );
        let mesh_key = self.function_key(m.mesh_library_obj_id, &mesh.1, &mesh.2);
        let mut job = PipelineJob {
            obj_id: m.obj_id,
            seqno: m.header.seqno,
            seen_from: self.table_clock(m.obj_id),
            key: None,
            what: String::new(),
            record: None,
            shape: PipelineShape::Mesh(Box::new(MeshShape {
                object,
                mesh,
                fragment,
                label,
                object_linked: self.linked_tail(
                    message,
                    m.object_linked_offset,
                    m.object_linked_count,
                )?,
                mesh_linked: self.linked_tail(
                    message,
                    m.mesh_linked_offset,
                    m.mesh_linked_count,
                )?,
                fragment_linked: self.linked_tail(
                    message,
                    m.fragment_linked_offset,
                    m.fragment_linked_count,
                )?,
                fields: MeshFields {
                    colors,
                    depth_pixel_format: m.depth_pixel_format.into(),
                    stencil_pixel_format: m.stencil_pixel_format.into(),
                    raster_sample_count: m.raster_sample_count.into(),
                    alpha_to_coverage: m.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE != 0,
                    alpha_to_one: m.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_ONE != 0,
                    rasterization_enabled: m.flags & RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED
                        != 0,
                    max_total_threads_per_object_threadgroup: m
                        .max_total_threads_per_object_threadgroup
                        .into(),
                    max_total_threads_per_mesh_threadgroup: m
                        .max_total_threads_per_mesh_threadgroup
                        .into(),
                    max_total_threadgroups_per_mesh_grid: m
                        .max_total_threadgroups_per_mesh_grid
                        .into(),
                    object_threadgroup_size_is_multiple_of_execution_width: m.flags
                        & RGFX_MESH_PIPELINE_OBJECT_TG_MULTIPLE_OF_EXEC_WIDTH
                        != 0,
                    mesh_threadgroup_size_is_multiple_of_execution_width: m.flags
                        & RGFX_MESH_PIPELINE_MESH_TG_MULTIPLE_OF_EXEC_WIDTH
                        != 0,
                    payload_memory_length: m.payload_memory_length.into(),
                    max_vertex_amplification_count: m.max_vertex_amplification_count.into(),
                    required_threads_per_object_threadgroup: size(
                        m.required_threads_per_object_threadgroup,
                    ),
                    required_threads_per_mesh_threadgroup: size(
                        m.required_threads_per_mesh_threadgroup,
                    ),
                    support_indirect_command_buffers: m.flags & RGFX_RENDER_PIPELINE_SUPPORT_ICB
                        != 0,
                },
            })),
        };
        if let PipelineShape::Mesh(shape) = &job.shape {
            job.what = describe::mesh(
                &shape.fields,
                object_key.as_deref(),
                &mesh_key,
                fragment_key.as_deref(),
            );
        }
        Ok(job)
    }

    /// The `count` linked functions at byte `offset` of `message`: each one's library resolved
    /// from the table, its name, constants and options, and its list. A library that names none is
    /// [`DecodeError::BadReference`]; a span the message does not cover, a name that is not UTF-8,
    /// or a list Metal has none of is [`DecodeError::Malformed`].
    fn linked_tail(
        &self,
        message: &[u8],
        offset: u32,
        count: u32,
    ) -> Result<Vec<LinkedRef<P>>, DecodeError> {
        let records = records_tail::<RgfxLinkedFunction>(message, offset, count)
            .ok_or(DecodeError::Malformed)?;
        records
            .iter()
            .map(|r| {
                let list = match r.list {
                    RGFX_LINKED_FUNCTIONS => LinkedList::Functions,
                    RGFX_LINKED_BINARY_FUNCTIONS => LinkedList::Binary,
                    RGFX_LINKED_PRIVATE_FUNCTIONS => LinkedList::Private,
                    RGFX_LINKED_GROUP => LinkedList::Group(
                        str_tail(message, r.group_offset, r.group_len)
                            .ok_or(DecodeError::Malformed)?
                            .to_owned(),
                    ),
                    _ => return Err(DecodeError::Malformed),
                };
                Ok(LinkedRef {
                    library: self.library_ref(r.library_obj_id)?,
                    name: str_tail(message, r.name_offset, r.name_len)
                        .ok_or(DecodeError::Malformed)?
                        .to_owned(),
                    constants: constants_tail(message, r.constants_offset, r.constant_count)
                        .ok_or(DecodeError::Malformed)?,
                    options: r.options.into(),
                    specialized_name: if r.specialized_name_len == 0 {
                        None
                    } else {
                        Some(
                            str_tail(message, r.specialized_name_offset, r.specialized_name_len)
                                .ok_or(DecodeError::Malformed)?
                                .to_owned(),
                        )
                    },
                    list,
                })
            })
            .collect()
    }

    /// The last step of a pipeline create: stores the compiled pipeline under its id, or, for a
    /// refused one, what the id stands for ([`refused`]): the bundle posts a create equal to an
    /// accepted one unanswered ("Known pipeline creates"), and its draws are then dropped, not
    /// its command buffers.
    pub(crate) fn finish_pipeline(&self, compiled: CompiledPipeline<P>) {
        self.finish_pipeline_if(compiled, None, || true);
    }

    /// [`Self::finish_pipeline`], where `live` answers, under the lock of the table the pipeline
    /// goes in, that no destroy or close cancelled it: a destroy cancels the compile before it
    /// removes what the id names, so the pipeline is never stored after its destroy, and a close
    /// before it takes the context's state out, so a compile ending after its context's close
    /// makes the closed context no state again ([`Self::store_if`]). `seen_from` is the clock its
    /// create was prepared at ([`PipelineJob::seen_from`]), where it was compiled off its ring.
    pub(crate) fn finish_pipeline_if(
        &self,
        compiled: CompiledPipeline<P>,
        seen_from: Option<u64>,
        live: impl Fn() -> bool,
    ) {
        let handle = compiled.handle.unwrap_or_else(|| {
            let kind = match compiled.reflection.kind {
                RGFX_PIPELINE_KIND_COMPUTE => RGFX_CMD_COMPUTE_PIPELINE_CREATE,
                RGFX_PIPELINE_KIND_MESH => RGFX_CMD_MESH_RENDER_PIPELINE_CREATE,
                _ => RGFX_CMD_RENDER_PIPELINE_CREATE,
            };
            // A pipeline's compile answers no memory of its own (`NsErrorText`).
            ObjHandle::Refused(refused::Refused::of(kind, refused::Cause::Other))
        });
        let mut entry = Entry::of(handle);
        entry.record = compiled.record;
        self.store_if(compiled.obj_id, entry, seen_from, live);
    }
}

/// A pipeline create the decoder has prepared ([`GraphicsDecoder::prepare_pipeline`]): what its
/// compile needs, owned, so it runs with no lock of the decoder's held.
pub(crate) struct PipelineJob<P: Platform> {
    /// The pipeline's guest-picked id.
    pub(crate) obj_id: u64,
    /// The create's seqno, which its reply carries.
    pub(crate) seqno: u64,
    /// The clock of the pipeline's context's table as the create was prepared, 0 where the
    /// context had no table: its entry's first clock of a view that names it, so a command buffer
    /// begun after the create and before the store names it once its walk has waited for it
    /// ([`GraphicsDecoder::see_stored`]).
    pub(crate) seen_from: u64,
    /// The create's key, which a made pipeline's reply carries ([`pipeline_key::pipeline_key`]).
    key: Option<PipelineKey>,
    /// What its compile is handed with ([`describe`]): its kind, formats, layout and functions'
    /// keys, never a name of the guest's.
    what: String,
    /// The pipeline's record, where records are kept ([`record`]).
    record: Option<Arc<record::Record<P>>>,
    /// The pipeline's functions and descriptor.
    shape: PipelineShape<P>,
}

impl<P: Platform> PipelineJob<P> {
    /// The create's key, where it asked for one and could be keyed.
    pub(crate) fn key(&self) -> Option<PipelineKey> {
        self.key
    }

    /// What its compile is handed with ([`describe`]), which the compile's begin line and its
    /// thread's record of it name (`crate::graphics::compile`, "The compile in flight").
    pub(crate) fn what(&self) -> &str {
        &self.what
    }

    /// Another job of the same compute pipeline create, its handles taken again, to make it once
    /// more after its stage's fill (`GraphicsControl::compile`); `None` for a render or mesh
    /// create, whose make no stage's fill holds.
    pub(crate) fn again(&self) -> Option<PipelineJob<P>> {
        let PipelineShape::Compute {
            library,
            name,
            constants,
            linked,
            libraries,
            fields,
        } = &self.shape
        else {
            return None;
        };
        Some(PipelineJob {
            obj_id: self.obj_id,
            seqno: self.seqno,
            seen_from: self.seen_from,
            key: self.key,
            what: self.what.clone(),
            record: self.record.clone(),
            shape: PipelineShape::Compute {
                library: library.clone_ref(),
                name: name.clone(),
                constants: constants.clone(),
                linked: linked.iter().map(LinkedRef::clone_ref).collect(),
                libraries: DynamicLibrariesDesc {
                    preloaded: libraries.preloaded.iter().map(Handle::clone_ref).collect(),
                    loaded: (libraries.loaded.iter())
                        .map(|(name, library)| (name.clone(), library.clone_ref()))
                        .collect(),
                },
                fields: fields.clone(),
            },
        })
    }

    /// [`RGFX_PIPELINE_KIND_RENDER`], [`RGFX_PIPELINE_KIND_MESH`] or
    /// [`RGFX_PIPELINE_KIND_COMPUTE`].
    pub(crate) fn kind(&self) -> u32 {
        match self.shape {
            PipelineShape::Render { .. } => RGFX_PIPELINE_KIND_RENDER,
            PipelineShape::Mesh(_) => RGFX_PIPELINE_KIND_MESH,
            PipelineShape::Compute { .. } => RGFX_PIPELINE_KIND_COMPUTE,
        }
    }
}

/// A prepared pipeline's functions and descriptor.
enum PipelineShape<P: Platform> {
    Render {
        vertex_library: LibraryRef<P>,
        vertex_name: String,
        vertex_constants: Vec<FunctionConstant>,
        /// The fragment function's library, name and constants; `None` for none.
        fragment: Option<(LibraryRef<P>, String, Vec<FunctionConstant>)>,
        label: Option<String>,
        vertex_linked: Vec<LinkedRef<P>>,
        fragment_linked: Vec<LinkedRef<P>>,
        fields: RenderFields,
    },
    Mesh(Box<MeshShape<P>>),
    Compute {
        library: LibraryRef<P>,
        name: String,
        constants: Vec<FunctionConstant>,
        linked: Vec<LinkedRef<P>>,
        /// The dynamic libraries the kernel links.
        libraries: DynamicLibrariesDesc<P>,
        fields: ComputeFields,
    },
}

/// A stage's function as a create names it: its library, name and constants.
type StageRef<P> = (LibraryRef<P>, String, Vec<FunctionConstant>);

/// A prepared mesh render pipeline's functions and descriptor.
struct MeshShape<P: Platform> {
    /// The object function; `None` for none.
    object: Option<StageRef<P>>,
    mesh: StageRef<P>,
    /// The fragment function; `None` for none.
    fragment: Option<StageRef<P>>,
    label: Option<String>,
    object_linked: Vec<LinkedRef<P>>,
    mesh_linked: Vec<LinkedRef<P>>,
    fragment_linked: Vec<LinkedRef<P>>,
    fields: MeshFields,
}

/// A linked function a pipeline create names, prepared: its library, name, constants and
/// options, and the list of `MTLLinkedFunctions` it is in.
struct LinkedRef<P: Platform> {
    library: LibraryRef<P>,
    name: String,
    constants: Vec<FunctionConstant>,
    /// The `MTLFunctionOptions` the guest made it with.
    options: u64,
    /// The descriptor's `specializedName`, where the guest gave one.
    specialized_name: Option<String>,
    list: LinkedList,
}

impl<P: Platform> LinkedRef<P> {
    /// Another of the same linked function, its library taken again.
    fn clone_ref(&self) -> Self {
        LinkedRef {
            library: self.library.clone_ref(),
            name: self.name.clone(),
            constants: self.constants.clone(),
            options: self.options,
            specialized_name: self.specialized_name.clone(),
            list: self.list.clone(),
        }
    }
}

/// The list of `MTLLinkedFunctions` a linked function is in.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LinkedList {
    Functions,
    Binary,
    /// The call-site group of this name.
    Group(String),
    Private,
}

/// A render pipeline create's descriptor past its functions and label, owned: the fields of
/// [`FullRenderPipelineDesc`] the compile hands the platform with them.
#[derive(Debug, Clone, PartialEq)]
struct RenderFields {
    vertex_descriptor: Option<VertexDesc>,
    colors: Vec<(u64, ColorAttachmentDesc)>,
    depth_pixel_format: u64,
    stencil_pixel_format: u64,
    raster_sample_count: u64,
    alpha_to_coverage: bool,
    alpha_to_one: bool,
    rasterization_enabled: bool,
    input_primitive_topology: u64,
    max_vertex_amplification_count: u64,
    support_indirect_command_buffers: bool,
    private_state: Option<PrivateRenderDesc>,
    tessellation: TessellationDesc,
    max_vertex_call_stack_depth: u64,
    max_fragment_call_stack_depth: u64,
}

/// A compute pipeline create's descriptor past its function and linked functions: the fields of
/// [`FullComputePipelineDesc`] the compile hands the platform with them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ComputeFields {
    threadgroup_size_is_multiple_of_execution_width: bool,
    max_total_threads_per_threadgroup: u64,
    max_call_stack_depth: u64,
    support_indirect_command_buffers: bool,
    stage_input: Option<StageInputDesc>,
    open_cl_mode: bool,
}

/// A mesh render pipeline create's descriptor past its functions, label and linked functions:
/// the fields of [`FullMeshRenderPipelineDesc`] the compile hands the platform with them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MeshFields {
    colors: Vec<(u64, ColorAttachmentDesc)>,
    depth_pixel_format: u64,
    stencil_pixel_format: u64,
    raster_sample_count: u64,
    alpha_to_coverage: bool,
    alpha_to_one: bool,
    rasterization_enabled: bool,
    max_total_threads_per_object_threadgroup: u64,
    max_total_threads_per_mesh_threadgroup: u64,
    max_total_threadgroups_per_mesh_grid: u64,
    object_threadgroup_size_is_multiple_of_execution_width: bool,
    mesh_threadgroup_size_is_multiple_of_execution_width: bool,
    payload_memory_length: u64,
    max_vertex_amplification_count: u64,
    required_threads_per_object_threadgroup: MtlSize,
    required_threads_per_mesh_threadgroup: MtlSize,
    support_indirect_command_buffers: bool,
}

/// The highest vertex buffer and attribute index Metal's arrays hold: a larger one raises there.
const LAST_VERTEX_INDEX: u32 = 30;

/// A render create's descriptor fields ([`RenderFields`]): the colour attachments in use, the
/// vertex descriptor's runs from the tail (none where it carries neither layouts nor
/// attributes), the private state after the head where its flags carry
/// [`RGFX_RENDER_PIPELINE_PRIVATE_STATE`], and the rest from the head: the tessellation state
/// and the vertex and fragment call stack depths each the guest's raw value.
fn render_fields(
    message: &[u8],
    m: &RgfxRenderPipelineCreate,
) -> Result<RenderFields, DecodeError> {
    let in_use = usize::try_from(m.color_attachment_count)
        .ok()
        .filter(|&n| n <= m.colors.len())
        .ok_or(DecodeError::Malformed)?;
    let colors = m.colors[..in_use]
        .iter()
        .zip(0u64..)
        .map(|(c, index)| (index, color_attachment(c)))
        .collect();
    let (layouts, attributes) = layout_runs(
        message,
        (m.vertex_layouts_offset, m.vertex_layout_count),
        (m.vertex_attributes_offset, m.vertex_attribute_count),
    )?;
    let vertex_descriptor = (!layouts.is_empty() || !attributes.is_empty()).then_some(VertexDesc {
        layouts,
        attributes,
    });
    Ok(RenderFields {
        vertex_descriptor,
        colors,
        depth_pixel_format: m.depth_pixel_format.into(),
        stencil_pixel_format: m.stencil_pixel_format.into(),
        raster_sample_count: m.raster_sample_count.into(),
        alpha_to_coverage: m.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE != 0,
        alpha_to_one: m.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_ONE != 0,
        rasterization_enabled: m.flags & RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED != 0,
        input_primitive_topology: m.input_primitive_topology.into(),
        max_vertex_amplification_count: m.max_vertex_amplification_count.into(),
        support_indirect_command_buffers: m.flags & RGFX_RENDER_PIPELINE_SUPPORT_ICB != 0,
        private_state: if m.flags & RGFX_RENDER_PIPELINE_PRIVATE_STATE != 0 {
            Some(private_render_state(message)?)
        } else {
            None
        },
        tessellation: TessellationDesc {
            partition_mode: m.tessellation_partition_mode.into(),
            max_factor: m.max_tessellation_factor.into(),
            factor_scale_enabled: m.flags & RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE != 0,
            factor_format: m.tessellation_factor_format.into(),
            control_point_index_type: m.tessellation_control_point_index_type.into(),
            factor_step_function: m.tessellation_factor_step_function.into(),
            output_winding: m.tessellation_output_winding_order.into(),
        },
        max_vertex_call_stack_depth: m.max_vertex_call_stack_depth.into(),
        max_fragment_call_stack_depth: m.max_fragment_call_stack_depth.into(),
    })
}

/// The [`RgfxRenderPipelinePrivateState`] after a render create's head, as the platform's value:
/// each field the guest's raw value. A message too short to hold it is
/// [`DecodeError::Malformed`].
fn private_render_state(message: &[u8]) -> Result<PrivateRenderDesc, DecodeError> {
    let at = size_of::<RgfxRenderPipelineCreate>();
    let s = message
        .get(at..)
        .and_then(read::<RgfxRenderPipelinePrivateState>)
        .ok_or(DecodeError::Malformed)?;
    Ok(PrivateRenderDesc {
        open_gl_mode_enabled: s.flags & RGFX_PRIVATE_RENDER_OPENGL_MODE != 0,
        sample_mask: s.sample_mask,
        sample_coverage: f32::from_bits(s.sample_coverage),
        sample_coverage_invert: s.flags & RGFX_PRIVATE_RENDER_SAMPLE_COVERAGE_INVERT != 0,
        logic_operation_enabled: s.flags & RGFX_PRIVATE_RENDER_LOGIC_OPERATION != 0,
        logic_operation: s.logic_operation.into(),
        depth_stencil_write_disabled: s.flags & RGFX_PRIVATE_RENDER_DEPTH_STENCIL_WRITE_DISABLED
            != 0,
    })
}

/// The wire's stride for `MTLBufferLayoutStrideDynamic`, which the guest's 32 bits hold as their
/// highest value.
const WIRE_DYNAMIC_STRIDE: u32 = u32::MAX;

/// The layouts and attributes of a vertex or stage-input descriptor: the runs of
/// [`RgfxVertexBufferLayout`] and [`RgfxVertexAttribute`] at the `(offset, count)` spans of
/// `message`, each stride as Metal's (`MTLBufferLayoutStrideDynamic` its `NSUIntegerMax`). A run
/// the message does not hold, or a buffer or attribute index past Metal's last, is
/// [`DecodeError::Malformed`].
fn layout_runs(
    message: &[u8],
    (layouts_offset, layout_count): (u32, u32),
    (attributes_offset, attribute_count): (u32, u32),
) -> Result<(Vec<BufferLayoutDesc>, Vec<AttributeDesc>), DecodeError> {
    let layouts = records_tail::<RgfxVertexBufferLayout>(message, layouts_offset, layout_count)
        .ok_or(DecodeError::Malformed)?;
    let attributes =
        records_tail::<RgfxVertexAttribute>(message, attributes_offset, attribute_count)
            .ok_or(DecodeError::Malformed)?;
    let past_last = layouts.iter().any(|l| l.buffer_index > LAST_VERTEX_INDEX)
        || attributes
            .iter()
            .any(|a| a.attribute_index > LAST_VERTEX_INDEX || a.buffer_index > LAST_VERTEX_INDEX);
    if past_last {
        return Err(DecodeError::Malformed);
    }
    let layouts = layouts
        .iter()
        .map(|l| BufferLayoutDesc {
            buffer_index: l.buffer_index.into(),
            stride: if l.stride == WIRE_DYNAMIC_STRIDE {
                u64::MAX
            } else {
                l.stride.into()
            },
            step_function: l.step_function.into(),
            step_rate: l.step_rate.into(),
        })
        .collect();
    let attributes = attributes
        .iter()
        .map(|a| AttributeDesc {
            attribute_index: a.attribute_index.into(),
            format: a.format.into(),
            offset: a.offset.into(),
            buffer_index: a.buffer_index.into(),
        })
        .collect();
    Ok((layouts, attributes))
}

/// A compute create's stage-input descriptor: none where it carries neither layouts nor
/// attributes.
fn stage_input(
    message: &[u8],
    m: &RgfxComputePipelineCreate,
) -> Result<Option<StageInputDesc>, DecodeError> {
    let (layouts, attributes) = layout_runs(
        message,
        (m.stage_input_layouts_offset, m.stage_input_layout_count),
        (
            m.stage_input_attributes_offset,
            m.stage_input_attribute_count,
        ),
    )?;
    Ok(
        (!layouts.is_empty() || !attributes.is_empty()).then(|| StageInputDesc {
            layouts,
            attributes,
            index_type: m.stage_input_index_type.into(),
            index_buffer_index: m.stage_input_index_buffer_index.into(),
        }),
    )
}

/// The reason a render or mesh render pipeline create of these attachments is refused before
/// the platform is asked: an attachment of a pixel format but none (0) that the device
/// describes no format for, where Metal asserts as it makes the state ([`described`]). `None`
/// for every other create.
fn undescribed_attachment<P: Platform>(
    device: &P::Device,
    colors: &[(u64, ColorAttachmentDesc)],
    depth_pixel_format: u64,
    stencil_pixel_format: u64,
) -> Option<String> {
    let colors = (colors.iter()).map(|(i, c)| (format!("colour attachment {i}"), c.pixel_format));
    let others = [
        ("depth attachment".to_owned(), depth_pixel_format),
        ("stencil attachment".to_owned(), stencil_pixel_format),
    ];
    let (at, raw) = colors
        .chain(others)
        .find(|&(_, raw)| raw != 0 && !described::<P>(device, raw))?;
    Some(format!(
        "its {at} is pixel format {raw}, which the device describes no format for (Metal asserts \
         there)"
    ))
}

/// A colour attachment of the wire as the platform's value: each field its own.
fn color_attachment(c: &RgfxColorAttachmentDesc) -> ColorAttachmentDesc {
    ColorAttachmentDesc {
        pixel_format: c.pixel_format.into(),
        blending_enabled: c.blending_enabled != 0,
        source_rgb_blend_factor: c.source_rgb_blend_factor.into(),
        destination_rgb_blend_factor: c.destination_rgb_blend_factor.into(),
        rgb_blend_operation: c.rgb_blend_operation.into(),
        source_alpha_blend_factor: c.source_alpha_blend_factor.into(),
        destination_alpha_blend_factor: c.destination_alpha_blend_factor.into(),
        alpha_blend_operation: c.alpha_blend_operation.into(),
        write_mask: c.write_mask.into(),
    }
}

/// A compiled pipeline create: the pipeline (none where it was refused) and the reflection reply
/// the create owes.
pub(crate) struct CompiledPipeline<P: Platform> {
    /// The pipeline's guest-picked id.
    obj_id: u64,
    /// The pipeline, or `None` where it was refused.
    handle: Option<ObjHandle<P>>,
    /// The reply: the pipeline's reflection, or a refusal.
    pub(crate) reflection: RgfxPipelineReflection,
    /// A made mesh render pipeline's limits, which its reply carries after the reflection.
    mesh: Option<RgfxMeshPipelineReflection>,
    /// A made pipeline's key, which its reply carries after the reflection.
    key: Option<PipelineKey>,
    /// Why it was refused, for the host's log; `None` for a made pipeline.
    refusal: Option<String>,
    /// A made pipeline's record, where records are kept ([`record`]).
    record: Option<Arc<record::Record<P>>>,
}

impl<P: Platform> CompiledPipeline<P> {
    /// A refused create of `kind` (a nil function, the platform refusing the descriptor, or a
    /// raise or a refusal in the compile), refused for `reason`.
    pub(crate) fn refused(obj_id: u64, seqno: u64, kind: u32, reason: impl Into<String>) -> Self {
        CompiledPipeline {
            obj_id,
            handle: None,
            reflection: refused_reflection(obj_id, seqno, kind),
            mesh: None,
            key: None,
            refusal: Some(reason.into()),
            record: None,
        }
    }

    /// A made pipeline and its reflection.
    fn made(obj_id: u64, handle: ObjHandle<P>, reflection: RgfxPipelineReflection) -> Self {
        CompiledPipeline {
            obj_id,
            handle: Some(handle),
            reflection,
            mesh: None,
            key: None,
            refusal: None,
            record: None,
        }
    }

    /// The reply the create owes: its reflection, with a made mesh pipeline's limits or a made
    /// pipeline's key after it.
    pub(crate) fn reply(&self) -> PipelineReply {
        PipelineReply {
            reflection: self.reflection,
            mesh: self.mesh,
            key: self.key,
        }
    }

    /// The platform made no pipeline.
    pub(crate) fn is_refused(&self) -> bool {
        self.handle.is_none()
    }

    /// Whether it is a compute pipeline, made.
    pub(crate) fn is_compute(&self) -> bool {
        matches!(self.handle, Some(ObjHandle::ComputePipeline(_)))
    }

    /// Why the platform made no pipeline; `None` for a made one.
    pub(crate) fn refusal(&self) -> Option<&str> {
        self.refusal.as_deref()
    }

    /// The second step of a made pipeline's make ([`ComputePipeline::finish`],
    /// [`RenderPipeline::finish`]), on the thread that made it, in the lane's refusal scope
    /// ([`refusing`]): whether it succeeded, as a refused create, which has nothing to finish,
    /// does. Its failure, the driver's or a death in the platform's scope, is the create's late
    /// failure ([`FINISH_FAILED`]): counted, the first of the process logged at warn, it changes
    /// nothing the create answers, and the pipeline is stored as made, its draws and dispatches
    /// making what the finish left again at their encode and, where that make fails too, failing
    /// as an encode the platform refuses.
    pub(crate) fn finish(&self, seqno: u64) -> bool {
        let finished = match &self.handle {
            Some(ObjHandle::RenderPipeline(pipeline)) => refusing(|| Ok(pipeline.finish())),
            Some(ObjHandle::ComputePipeline(pipeline)) => refusing(|| Ok(pipeline.finish())),
            _ => return true,
        };
        let Err(error) = finished.unwrap_or_else(|raise| Err(raise.to_string())) else {
            return true;
        };
        reims_vgpu_vulkan::answer::count_kind(FINISH_FAILED);
        log::warn!(
            target: "reims_vgpu::graphics",
            "a pipeline create (seqno {seqno}, object {:#x}) was answered made, and its make's \
             finish failed: {error}; its draws and dispatches make what it left again at their \
             encode",
            self.obj_id
        );
        false
    }
}

/// The degradation code of a pipeline create whose make's second step failed after its first
/// made every answer of its reply ([`CompiledPipeline::finish`]): its draws and dispatches make
/// what the finish left again at their encode, and where that make fails too the platform
/// answers the encode as one it refuses. The
/// create itself answers made, the failure on its command buffers, not on the create, where a
/// Mac's synchronous create would answer it. Counted each time, the first logged.
pub(crate) const FINISH_FAILED: &str = "pipeline-finish-failed";

/// [`compile_pipeline`] in the lane's refusal scope ([`refusing`]): a platform refusing the
/// compile refuses the create, and a refusal's reason gives the pipeline's functions by their
/// stages and the constants each was specialised with, for the host's log
/// ([`PipelineFunctions`]), and no name of the guest's.
pub(crate) fn compile_refusing<P: Platform>(
    device: &P::Device,
    job: PipelineJob<P>,
) -> CompiledPipeline<P> {
    let (obj_id, seqno, kind, key) = (job.obj_id, job.seqno, job.kind(), job.key);
    let functions = job.functions();
    let record = job.record.clone();
    let mut compiled = match refusing(|| compile_pipeline::<P>(device, job)) {
        Ok(compiled) => compiled,
        Err(raise) => CompiledPipeline::refused(obj_id, seqno, kind, raise.to_string()),
    };
    // A made pipeline's reply carries its key; a refusal's never does.
    if !compiled.is_refused() {
        compiled.key = key;
        compiled.record = record;
    }
    if let Some(reason) = compiled.refusal.as_mut() {
        reason.push_str(&format!("; its functions: {functions}"));
    }
    compiled
}

/// A pipeline create's functions, for the host's log: each stage's function by its stage and the
/// constants it is specialised with, then each linked function's by its stage's linked list. No
/// function's name is in it: a name is the guest's, and the host's log carries none of the
/// guest's names. The diagnostics that do name them write files of their own, which stay on the
/// host and never reach the log (`REIMS_VGPU_REFUSED_AIR_DIR` for a state the translator refused,
/// `REIMS_VGPU_RECORD` for every call; docs/api.md, "The environment"). A constant reads
/// `index:Type=value (bytes)`, its value as its lanes read it, little-endian (an integer's in hex,
/// a float's in decimal in as few digits as read back to it, a bool's as `true` or `false`; a
/// vector's lanes in parentheses), then its bytes in the order they come:
/// `114:UInt=0x08000251 (51020008)`. One of a type no function constant takes reads
/// `index:data_type=bytes`, its `MTLDataType`'s number and its bytes alone.
pub(crate) struct PipelineFunctions(Vec<(&'static str, Vec<FunctionConstant>)>);

impl std::fmt::Display for PipelineFunctions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (stage, constants)) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{stage} [")?;
            for (j, c) in constants.iter().enumerate() {
                if j > 0 {
                    f.write_str(" ")?;
                }
                write_constant(f, c)?;
            }
            f.write_str("]")?;
        }
        Ok(())
    }
}

/// A pipeline function's constant `c`, as [`PipelineFunctions`] reads it.
fn write_constant(f: &mut std::fmt::Formatter<'_>, c: &FunctionConstant) -> std::fmt::Result {
    let (Some((lane, lanes)), Some(bytes)) = (FunctionConstant::lanes(c.data_type), c.bytes())
    else {
        write!(f, "{}:{}=", c.index, c.data_type)?;
        return write_hex(f, &c.value);
    };
    write!(f, "{}:{}", c.index, lane.name())?;
    if lanes > 1 {
        write!(f, "{lanes}")?;
    }
    f.write_str("=")?;
    if lanes > 1 {
        f.write_str("(")?;
    }
    for (at, bits) in bytes.chunks_exact(lane.size()).enumerate() {
        if at > 0 {
            f.write_str(", ")?;
        }
        write_lane(f, lane, bits)?;
    }
    if lanes > 1 {
        f.write_str(")")?;
    }
    f.write_str(" (")?;
    write_hex(f, bytes)?;
    f.write_str(")")
}

/// `bytes` in hex, in the order they come.
fn write_hex(f: &mut std::fmt::Formatter<'_>, bytes: &[u8]) -> std::fmt::Result {
    bytes.iter().try_for_each(|b| write!(f, "{b:02x}"))
}

/// One lane of a function constant, `bits` its little-endian bytes, as [`PipelineFunctions`]
/// reads it.
fn write_lane(
    f: &mut std::fmt::Formatter<'_>,
    lane: ConstantLane,
    bits: &[u8],
) -> std::fmt::Result {
    let mut le = [0u8; 8];
    le[..bits.len()].copy_from_slice(bits);
    let raw = u64::from_le_bytes(le);
    match lane {
        ConstantLane::Bool => write!(f, "{}", raw != 0),
        ConstantLane::Float => write!(f, "{:?}", f32::from_bits(raw as u32)),
        ConstantLane::Half => write!(f, "{:?}", half_to_f32(raw as u16)),
        _ => write!(f, "{raw:#0width$x}", width = 2 + 2 * bits.len()),
    }
}

/// The `float` an IEEE 754 binary16 `half` of bits `h` reads as, exactly.
fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exponent = u32::from((h >> 10) & 0x1f);
    let fraction = u32::from(h & 0x3ff);
    let magnitude = match exponent {
        // Zero or subnormal: the fraction times 2^-24.
        0 => f32::from(h & 0x3ff) * f32::from_bits(0x3380_0000),
        0x1f => f32::from_bits(0x7f80_0000 | (fraction << 13)),
        _ => f32::from_bits(((exponent + 112) << 23) | (fraction << 13)),
    };
    f32::from_bits(magnitude.to_bits() | sign)
}

impl<P: Platform> PipelineJob<P> {
    /// The create's functions and their constants ([`PipelineFunctions`]).
    pub(crate) fn functions(&self) -> PipelineFunctions {
        let linked = |stage: &'static str, refs: &[LinkedRef<P>]| {
            refs.iter()
                .map(move |r| (stage, r.constants.clone()))
                .collect::<Vec<_>>()
        };
        let mut out = Vec::new();
        match &self.shape {
            PipelineShape::Render {
                vertex_constants,
                fragment,
                vertex_linked,
                fragment_linked,
                ..
            } => {
                out.push(("vertex", vertex_constants.clone()));
                if let Some((_, _, constants)) = fragment {
                    out.push(("fragment", constants.clone()));
                }
                out.extend(linked("vertex-linked", vertex_linked));
                out.extend(linked("fragment-linked", fragment_linked));
            }
            PipelineShape::Mesh(shape) => {
                let MeshShape {
                    object,
                    mesh,
                    fragment,
                    object_linked,
                    mesh_linked,
                    fragment_linked,
                    ..
                } = &**shape;
                if let Some((_, _, constants)) = object {
                    out.push(("object", constants.clone()));
                }
                out.push(("mesh", mesh.2.clone()));
                if let Some((_, _, constants)) = fragment {
                    out.push(("fragment", constants.clone()));
                }
                out.extend(linked("object-linked", object_linked));
                out.extend(linked("mesh-linked", mesh_linked));
                out.extend(linked("fragment-linked", fragment_linked));
            }
            PipelineShape::Compute {
                constants,
                linked: refs,
                ..
            } => {
                out.push(("kernel", constants.clone()));
                out.extend(linked("linked", refs));
            }
        }
        PipelineFunctions(out)
    }
}

/// The middle step of a pipeline create, with no lock held: the functions specialised by their
/// constants and the pipeline made on `device`. A nil function (the library has no such entry
/// point, or refuses the specialisation) refuses the pipeline, as a nil state or an `NSError`
/// from the creator does; a platform raise propagates. The caller runs it in the lane's refusal
/// scope ([`refusing`]), where a platform refusing the compile refuses the create too.
pub(crate) fn compile_pipeline<P: Platform>(
    device: &P::Device,
    job: PipelineJob<P>,
) -> RaiseResult<CompiledPipeline<P>> {
    let kind = job.kind();
    let (obj_id, seqno) = (job.obj_id, job.seqno);
    let refused = |reason: String| CompiledPipeline::refused(obj_id, seqno, kind, reason);
    let no_library = |stage: &str| format!("its {stage} function's library was refused");
    let no_function =
        |stage: &str| format!("the library made no {stage} function of its constants");
    match job.shape {
        PipelineShape::Render {
            vertex_library,
            vertex_name,
            vertex_constants,
            fragment,
            label,
            vertex_linked,
            fragment_linked,
            fields,
        } => {
            // An attachment Metal asserts at as it makes the state refuses it before any wait.
            if let Some(reason) = undescribed_attachment::<P>(
                device,
                &fields.colors,
                fields.depth_pixel_format,
                fields.stencil_pixel_format,
            ) {
                return Ok(refused(reason));
            }
            // A library being made is waited for here; one the platform refused refuses the
            // pipeline.
            let Some(vertex_library) = vertex_library.resolve() else {
                return Ok(refused(no_library("vertex")));
            };
            let Some(vertex) =
                stage_function::<P>(&vertex_library, &vertex_name, &vertex_constants)?
            else {
                return Ok(refused(no_function("vertex")));
            };
            let fragment = match fragment {
                None => None,
                Some((library, name, constants)) => {
                    let Some(library) = library.resolve() else {
                        return Ok(refused(no_library("fragment")));
                    };
                    let Some(function) = stage_function::<P>(&library, &name, &constants)? else {
                        return Ok(refused(no_function("fragment")));
                    };
                    Some(function)
                }
            };
            let vertex_linked = match linked_functions::<P>(vertex_linked)? {
                Ok(linked) => linked,
                Err(reason) => return Ok(refused(reason)),
            };
            let fragment_linked = match linked_functions::<P>(fragment_linked)? {
                Ok(linked) => linked,
                Err(reason) => return Ok(refused(reason)),
            };
            let desc = FullRenderPipelineDesc::<P> {
                label: label.as_deref(),
                vertex: &vertex,
                fragment: fragment.as_ref(),
                vertex_descriptor: fields.vertex_descriptor,
                colors: fields.colors,
                depth_pixel_format: fields.depth_pixel_format,
                stencil_pixel_format: fields.stencil_pixel_format,
                raster_sample_count: fields.raster_sample_count,
                alpha_to_coverage: fields.alpha_to_coverage,
                alpha_to_one: fields.alpha_to_one,
                rasterization_enabled: fields.rasterization_enabled,
                input_primitive_topology: fields.input_primitive_topology,
                max_vertex_amplification_count: fields.max_vertex_amplification_count,
                support_indirect_command_buffers: fields.support_indirect_command_buffers,
                vertex_linked,
                fragment_linked,
                private_state: fields.private_state,
                tessellation: fields.tessellation,
                max_vertex_call_stack_depth: fields.max_vertex_call_stack_depth,
                max_fragment_call_stack_depth: fields.max_fragment_call_stack_depth,
            };
            // A nil state or an `NSError` refuses; a refusal Metal answers with none dies at the
            // send, inside the caller's refusal scope.
            Ok(match device.new_render_pipeline_state_full(&desc) {
                Ok(Some(pipeline)) => {
                    let reflection = render_reflection::<P>(&pipeline, seqno, obj_id);
                    CompiledPipeline::made(obj_id, ObjHandle::RenderPipeline(pipeline), reflection)
                }
                Ok(None) => refused("the platform answered nil".to_owned()),
                Err(e) => refused(format!("the platform answered an error: {}", e.description)),
            })
        }
        PipelineShape::Mesh(shape) => {
            let MeshShape {
                object,
                mesh,
                fragment,
                label,
                object_linked,
                mesh_linked,
                fragment_linked,
                fields,
            } = *shape;
            // An attachment Metal asserts at as it makes the state refuses it before any wait,
            // as for a render pipeline.
            if let Some(reason) = undescribed_attachment::<P>(
                device,
                &fields.colors,
                fields.depth_pixel_format,
                fields.stencil_pixel_format,
            ) {
                return Ok(refused(reason));
            }
            // Each stage's function: a library being made is waited for here, and one the
            // platform refused, or an entry point it makes no function of, refuses the pipeline.
            let function = |stage: &str,
                            (library, name, constants): StageRef<P>|
             -> RaiseResult<Result<P::Function, String>> {
                let Some(library) = library.resolve() else {
                    return Ok(Err(no_library(stage)));
                };
                Ok(stage_function::<P>(&library, &name, &constants)?
                    .ok_or_else(|| no_function(stage)))
            };
            let object = match object.map(|f| function("object", f)).transpose()? {
                None => None,
                Some(Ok(made)) => Some(made),
                Some(Err(reason)) => return Ok(refused(reason)),
            };
            let mesh = match function("mesh", mesh)? {
                Ok(made) => made,
                Err(reason) => return Ok(refused(reason)),
            };
            let fragment = match fragment.map(|f| function("fragment", f)).transpose()? {
                None => None,
                Some(Ok(made)) => Some(made),
                Some(Err(reason)) => return Ok(refused(reason)),
            };
            let object_linked = match linked_functions::<P>(object_linked)? {
                Ok(linked) => linked,
                Err(reason) => return Ok(refused(reason)),
            };
            let mesh_linked = match linked_functions::<P>(mesh_linked)? {
                Ok(linked) => linked,
                Err(reason) => return Ok(refused(reason)),
            };
            let fragment_linked = match linked_functions::<P>(fragment_linked)? {
                Ok(linked) => linked,
                Err(reason) => return Ok(refused(reason)),
            };
            let desc = FullMeshRenderPipelineDesc::<P> {
                label: label.as_deref(),
                object: object.as_ref(),
                mesh: &mesh,
                fragment: fragment.as_ref(),
                colors: fields.colors,
                depth_pixel_format: fields.depth_pixel_format,
                stencil_pixel_format: fields.stencil_pixel_format,
                raster_sample_count: fields.raster_sample_count,
                alpha_to_coverage: fields.alpha_to_coverage,
                alpha_to_one: fields.alpha_to_one,
                rasterization_enabled: fields.rasterization_enabled,
                max_total_threads_per_object_threadgroup: fields
                    .max_total_threads_per_object_threadgroup,
                max_total_threads_per_mesh_threadgroup: fields
                    .max_total_threads_per_mesh_threadgroup,
                max_total_threadgroups_per_mesh_grid: fields.max_total_threadgroups_per_mesh_grid,
                object_threadgroup_size_is_multiple_of_execution_width: fields
                    .object_threadgroup_size_is_multiple_of_execution_width,
                mesh_threadgroup_size_is_multiple_of_execution_width: fields
                    .mesh_threadgroup_size_is_multiple_of_execution_width,
                payload_memory_length: fields.payload_memory_length,
                max_vertex_amplification_count: fields.max_vertex_amplification_count,
                required_threads_per_object_threadgroup: fields
                    .required_threads_per_object_threadgroup,
                required_threads_per_mesh_threadgroup: fields.required_threads_per_mesh_threadgroup,
                support_indirect_command_buffers: fields.support_indirect_command_buffers,
                object_linked,
                mesh_linked,
                fragment_linked,
            };
            // A nil state or an `NSError` refuses; a refusal Metal answers with none dies at the
            // send, inside the caller's refusal scope.
            Ok(match device.new_mesh_render_pipeline_state_full(&desc) {
                Ok(Some(pipeline)) => {
                    let mut reflection = render_reflection::<P>(&pipeline, seqno, obj_id);
                    reflection.kind = RGFX_PIPELINE_KIND_MESH;
                    let mesh = mesh_reflection::<P>(&pipeline);
                    let mut made = CompiledPipeline::made(
                        obj_id,
                        ObjHandle::RenderPipeline(pipeline),
                        reflection,
                    );
                    made.mesh = Some(mesh);
                    made
                }
                Ok(None) => refused("the platform answered nil".to_owned()),
                Err(e) => refused(format!("the platform answered an error: {}", e.description)),
            })
        }
        PipelineShape::Compute {
            library,
            name,
            constants,
            linked,
            libraries,
            fields,
        } => {
            let Some(library) = library.resolve() else {
                return Ok(refused(no_library("kernel")));
            };
            let Some(function) = stage_function::<P>(&library, &name, &constants)? else {
                return Ok(refused(no_function("kernel")));
            };
            let linked = match linked_functions::<P>(linked)? {
                Ok(linked) => linked,
                Err(reason) => return Ok(refused(reason)),
            };
            let desc = FullComputePipelineDesc::<P> {
                label: None,
                function: &function,
                threadgroup_size_is_multiple_of_execution_width: fields
                    .threadgroup_size_is_multiple_of_execution_width,
                max_total_threads_per_threadgroup: fields.max_total_threads_per_threadgroup,
                max_call_stack_depth: fields.max_call_stack_depth,
                support_indirect_command_buffers: fields.support_indirect_command_buffers,
                stage_input: fields.stage_input,
                linked,
                libraries,
                open_cl_mode: fields.open_cl_mode,
            };
            Ok(match device.new_compute_pipeline_state_full(&desc) {
                Ok(Some(pipeline)) => {
                    let reflection = compute_reflection::<P>(&pipeline, seqno, obj_id);
                    CompiledPipeline::made(obj_id, ObjHandle::ComputePipeline(pipeline), reflection)
                }
                Ok(None) => refused("the platform answered nil".to_owned()),
                Err(e) => refused(format!("the platform answered an error: {}", e.description)),
            })
        }
    }
}

/// The small chunks of the texture resource ids, by index, that a grant of type `type`
/// (`RESOURCE_ID_CHUNK` or `RESOURCE_ID_SMALL_CHUNK`) of chunk `chunk` gives its context: chunk
/// `k` of [`RGFX_RESOURCE_ID_CHUNK`] ids is small chunks `4k` to `4k + 3`, small chunk `k` is
/// itself; `None` for a chunk past the pool.
fn small_chunks(r#type: u32, chunk: u32) -> Option<std::ops::Range<usize>> {
    let per = if r#type == RGFX_CMD_RESOURCE_ID_SMALL_CHUNK {
        1
    } else {
        (RGFX_RESOURCE_ID_CHUNK / RGFX_RESOURCE_ID_SMALL_CHUNK) as usize
    };
    let first = (chunk as usize).checked_mul(per)?;
    let end = first.checked_add(per)?;
    (end <= RGFX_RESOURCE_ID_SMALL_CHUNKS as usize).then_some(first..end)
}

/// The reply a pipeline create refused at its op owes: a refusal, keyed to the create by its
/// seqno, for the object its header names (`None` for a message too short to name one). The
/// create's process waits for it, so a create the host will not carry out is still answered.
pub(crate) fn refused_reply(message: &[u8]) -> Option<RgfxPipelineReflection> {
    let header = read::<RgfxMsgHeader>(message)?;
    let obj_id = u64::from_le_bytes(message.get(16..24)?.try_into().ok()?);
    let kind = match header.r#type {
        RGFX_CMD_RENDER_PIPELINE_CREATE => RGFX_PIPELINE_KIND_RENDER,
        RGFX_CMD_MESH_RENDER_PIPELINE_CREATE => RGFX_PIPELINE_KIND_MESH,
        _ => RGFX_PIPELINE_KIND_COMPUTE,
    };
    Some(refused_reflection(obj_id, header.seqno, kind))
}

/// A refused `PIPELINE_REFLECTION` for the create of `kind` at `seqno` of pipeline `obj_id`.
fn refused_reflection(obj_id: u64, seqno: u64, kind: u32) -> RgfxPipelineReflection {
    RgfxPipelineReflection {
        header: reflection_header(seqno),
        obj_id,
        status: RGFX_PIPELINE_REFUSED,
        kind,
        ..RgfxPipelineReflection::default()
    }
}

/// A `PIPELINE_REFLECTION` message header for a create at `seqno`.
fn reflection_header(seqno: u64) -> RgfxMsgHeader {
    RgfxMsgHeader {
        r#type: RGFX_EVT_PIPELINE_REFLECTION,
        size: size_of::<RgfxPipelineReflection>() as u32,
        seqno,
    }
}

/// The `count` [`RgfxFunctionConstant`]s at byte `offset` of `message`, or `None`
/// where the message does not cover them.
fn constants_tail(message: &[u8], offset: u32, count: u32) -> Option<Vec<FunctionConstant>> {
    let size = size_of::<RgfxFunctionConstant>();
    let start = offset as usize;
    let end = start.checked_add((count as usize).checked_mul(size)?)?;
    let bytes = message.get(start..end)?;
    Some(
        bytes
            .chunks_exact(size)
            .filter_map(|b| RgfxFunctionConstant::read_from_bytes(b).ok())
            .map(|c| FunctionConstant {
                index: c.index,
                data_type: c.data_type,
                value: c.value,
            })
            .collect(),
    )
}

/// A pipeline stage's function `name` of `library`, or one it links, made with its constant values
/// `constants`, none among them too, as the guest made it: the guest's bundle refuses a pipeline
/// of a function made by name that declares constants, a stage's in Metal's words (`RgfxFunction`'s
/// `rgfxUnspecialisedError`) and a linked one's in the same form, so each function it names was
/// made with constant values or by a descriptor, or declares none. Made with none, a function that declares constants reads them
/// as undefined, and one that declares none is the function its name makes, at the same cost:
/// Metal's `newFunctionWithName:constantValues:error:` makes both with values that set nothing,
/// and a pipeline of each (measured: macOS 26.7.1, AMD Radeon Pro 5300M and Intel UHD Graphics
/// 630). Made by name instead, a function that declares constants would have its pipeline refused
/// on the Vulkan platform, as Metal ends its process there.
fn stage_function<P: Platform>(
    library: &P::Library,
    name: &str,
    constants: &[FunctionConstant],
) -> RaiseResult<Option<P::Function>> {
    library.new_function_with_constants(OnFault::Return, name, constants)
}

/// The function `name` of `library`, specialised by `constants` when there are any.
fn specialised<P: Platform>(
    library: &P::Library,
    name: &str,
    constants: &[FunctionConstant],
) -> RaiseResult<Option<P::Function>> {
    if constants.is_empty() {
        library.new_function(OnFault::Return, name)
    } else {
        library.new_function_with_constants(OnFault::Return, name, constants)
    }
}

/// The linked functions `refs` name, made: each from its library with its constant values, none
/// among them too, as a stage's function is made ([`stage_function`]), with its options where it
/// was made with any, in its list. A library the platform refused, or
/// a function the library makes none of, is the refusal's reason, which gives the linked function
/// by its place among the stage's, from 0, and not by its name, the guest's.
fn linked_functions<P: Platform>(
    refs: Vec<LinkedRef<P>>,
) -> RaiseResult<Result<LinkedFunctionsDesc<P>, String>> {
    let mut out = LinkedFunctionsDesc::<P>::default();
    for (at, r) in refs.into_iter().enumerate() {
        let Some(library) = r.library.resolve() else {
            return Ok(Err(format!("linked function {at}'s library was refused")));
        };
        let function = if r.options == 0 && r.specialized_name.is_none() {
            stage_function::<P>(&library, &r.name, &r.constants)?
        } else {
            library.new_function_with_options(
                OnFault::Return,
                &r.name,
                &r.constants,
                r.options,
                r.specialized_name.as_deref(),
            )?
        };
        let Some(function) = function else {
            return Ok(Err(format!(
                "the library made no linked function {at} of its constants and options"
            )));
        };
        match r.list {
            LinkedList::Functions => out.functions.push(function),
            LinkedList::Binary => out.binary_functions.push(function),
            LinkedList::Private => out.private_functions.push(function),
            LinkedList::Group(name) => match out.groups.iter_mut().find(|(n, _)| *n == name) {
                Some((_, group)) => group.push(function),
                None => out.groups.push((name, vec![function])),
            },
        }
    }
    Ok(Ok(out))
}

/// `count` wire records of `T` at `offset` from the message start: `None` where the message does
/// not hold them all.
fn records_tail<T: FromBytes + KnownLayout + Immutable>(
    message: &[u8],
    offset: u32,
    count: u32,
) -> Option<Vec<T>> {
    let size = size_of::<T>();
    let start = offset as usize;
    let end = start.checked_add((count as usize).checked_mul(size)?)?;
    message
        .get(start..end)?
        .chunks_exact(size)
        .map(|b| T::read_from_bytes(b).ok())
        .collect()
}

/// A UTF-8 string at `[offset, offset + len)` of `message`, or `None` when the
/// span lies outside the message or is not UTF-8.
fn str_tail(message: &[u8], offset: u32, len: u32) -> Option<&str> {
    let start = offset as usize;
    let end = start.checked_add(len as usize)?;
    std::str::from_utf8(message.get(start..end)?).ok()
}

/// The reflection reply for a made render pipeline: the state's own queries (the
/// platform exposes no per-argument binding reflection).
fn render_reflection<P: Platform>(
    pipeline: &P::RenderPipeline,
    seqno: u64,
    obj_id: u64,
) -> RgfxPipelineReflection {
    let mut flags = 0;
    if pipeline.support_indirect_command_buffers() {
        flags |= RGFX_PIPELINE_REFLECT_SUPPORT_ICB;
    }
    if pipeline.threadgroup_size_matches_tile_size() {
        flags |= RGFX_PIPELINE_REFLECT_THREADGROUP_MATCHES_TILE;
    }
    RgfxPipelineReflection {
        header: reflection_header(seqno),
        obj_id,
        gpu_resource_id: pipeline.gpu_resource_id(),
        unique_identifier: pipeline.guest_unique_identifier(),
        max_total_threads_per_threadgroup: pipeline.max_total_threads_per_threadgroup(),
        static_threadgroup_memory_length: 0,
        thread_execution_width: 0,
        imageblock_sample_length: pipeline.imageblock_sample_length() as u32,
        resource_index: pipeline.resource_index() as u32,
        status: RGFX_PIPELINE_OK,
        kind: RGFX_PIPELINE_KIND_RENDER,
        flags,
    }
}

/// A made mesh render pipeline's limits, which its reply carries after its reflection: the
/// state's own queries, each held in the wire's 32 bits (`maxTotalThreadgroupsPerMeshGrid`'s
/// `NSUIntegerMax` as their highest value).
fn mesh_reflection<P: Platform>(pipeline: &P::RenderPipeline) -> RgfxMeshPipelineReflection {
    let u32_of = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    RgfxMeshPipelineReflection {
        max_total_threads_per_object_threadgroup: u32_of(
            pipeline.max_total_threads_per_object_threadgroup(),
        ),
        max_total_threads_per_mesh_threadgroup: u32_of(
            pipeline.max_total_threads_per_mesh_threadgroup(),
        ),
        object_thread_execution_width: u32_of(pipeline.object_thread_execution_width()),
        mesh_thread_execution_width: u32_of(pipeline.mesh_thread_execution_width()),
        max_total_threadgroups_per_mesh_grid: u32_of(
            pipeline.max_total_threadgroups_per_mesh_grid(),
        ),
        reserved_14: 0,
    }
}

/// The reflection reply for a made compute pipeline: the state's own queries.
fn compute_reflection<P: Platform>(
    pipeline: &P::ComputePipeline,
    seqno: u64,
    obj_id: u64,
) -> RgfxPipelineReflection {
    let mut flags = 0;
    if pipeline.support_indirect_command_buffers() {
        flags |= RGFX_PIPELINE_REFLECT_SUPPORT_ICB;
    }
    RgfxPipelineReflection {
        header: reflection_header(seqno),
        obj_id,
        gpu_resource_id: pipeline.gpu_resource_id(),
        unique_identifier: pipeline.guest_unique_identifier(),
        max_total_threads_per_threadgroup: pipeline.max_total_threads_per_threadgroup(),
        static_threadgroup_memory_length: pipeline.static_threadgroup_memory_length(),
        thread_execution_width: pipeline.thread_execution_width() as u32,
        imageblock_sample_length: 0,
        resource_index: pipeline.resource_index() as u32,
        status: RGFX_PIPELINE_OK,
        kind: RGFX_PIPELINE_KIND_COMPUTE,
        flags,
    }
}

/// An exec fault for an op that named an object the host does not hold, or of the
/// wrong kind: the object-resolution API's raise, which propagates out of the op
/// walk for the ring loop's handler to turn into a command-buffer error (as the
/// design's "invalid guest input ends the process at the same op"). Unlike a
/// control-ring create's [`DecodeError::BadReference`], an op-stream reference
/// faults the exec, since the stream is already running on the GPU's queue.
fn bad_reference() -> Raise {
    Raise::foreign("rgfx.decode.object")
        .with_detail("an op named an object the host does not hold, or of the wrong kind")
}

/// An exec fault for a structurally valid op the host cannot honour: an unknown
/// op tag, an unknown group, or an encoder op with no matching open encoder. Like
/// [`bad_reference`], it faults the exec rather than reporting a [`DecodeError`].
pub(crate) fn op_fault(detail: impl std::fmt::Display) -> Raise {
    Raise::foreign("rgfx.decode.op").with_detail(detail)
}

/// What a close took out of its context's tables, to let go of
/// ([`GraphicsDecoder::close_tables`]).
pub(crate) struct Closed<P: Platform> {
    context: u32,
    /// Its objects.
    objects: Vec<tables::Removed<P>>,
    /// Its pages blocks' views ([`surface_pages`]).
    views: Vec<surface_pages::Private<P>>,
}

impl<P: Platform> Closed<P> {
    /// How many objects it took out of the tables.
    pub(crate) fn objects(&self) -> usize {
        self.objects.len()
    }

    /// Lets go of every object, then of their CPU copies, then of the views, each in a refusal
    /// scope of its own ([`drop_refused`]), so a release the platform dies at is refused, logged,
    /// and the rest go on. An object a message's view still needs goes when that message ends
    /// ([`tables`]).
    pub(crate) fn let_go(self) {
        let Closed {
            context,
            objects,
            views,
        } = self;
        let mut copies = Vec::new();
        for r in objects {
            let id = r.id();
            let Entry {
                managed,
                handle,
                shown_view,
                own_block,
                ..
            } = r.into_entry();
            drop_refused(id, handle);
            drop_refused(id, shown_view);
            drop(own_block);
            if let Some(copy) = managed {
                copies.push((id, copy));
            }
        }
        for (id, copy) in copies {
            drop_refused(id, copy);
        }
        if !views.is_empty()
            && let Err(refusal) = refusals::refusing(move || drop(views))
        {
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = refusal;
                "context {context}'s pages blocks' views were let go of at its close, and a \
                 release was refused: {refusal}"
            );
        }
    }
}

/// Lets go of `value`, what the decoder held for object `id`, in a refusal scope
/// ([`refusals::refusing`]): a death in its release, which ends the process outside every scope,
/// is refused there and logged ([`refused_release`]), and the caller goes on. Where the platform
/// died partway, what it had not let go of yet stays held.
pub(crate) fn drop_refused<T>(id: u64, value: T) {
    if let Err(refusal) = refusals::refusing(move || drop(value)) {
        refused_release(id, &refusal);
    }
}

/// The hand-over of what a display held of a released block to the let-go worker
/// ([`GraphicsDecoder::let_go_after`]): the display's texture over the block and its view of it,
/// let go of in a refusal scope on the worker's thread for the block, behind the jobs handed over
/// for the block before it, and then the answer of the release, which waits for them
/// (`GraphicsControl::release_block`). The worker holds no bound: a hand-over waits for nothing,
/// so a completed handler may make it.
pub(crate) struct LetGoAfter(Arc<worker::Worker>);

impl LetGoAfter {
    /// Lets go of `value` under the key of the block at `block`, then runs `then`.
    pub(crate) fn submit<T: Send + 'static>(&self, block: u64, value: T, then: DrainAnswer) {
        self.0.submit(
            block,
            Box::new(move || {
                drop_refused(block, value);
                then();
            }),
        );
    }
}

/// Logs the refused release of object `id` ([`drop_refused`]).
fn refused_release(id: u64, refusal: &refusals::Refusal) {
    log::warn!(
        target: "reims_vgpu::graphics", kind:% = refusal;
        "object {id:#x} was let go of, and its release was refused: {refusal}"
    );
}

/// A copy's `failed` that fails the test: the platform raised at it.
#[cfg(test)]
pub(crate) fn no_raise() -> Box<dyn FnOnce(Raise) + Send> {
    Box::new(|raise| panic!("the platform raised at the copy: {raise:?}"))
}

/// `op`, one guest op of the lane's, inside the refusal scope ([`refusals::refusing`]): a death
/// on this thread inside it, a platform refusing a create or an encode among them, which ends
/// the process at its call outside a scope, refuses the op instead, as a raise the
/// caller's handler takes. So the op is refused to the guest at its op (a refused reflection, a
/// `COMPLETE` with its status, a failed command buffer) and the process goes on
/// (docs/graphics-kext/design.md, "Guest input the host refuses").
pub(crate) fn refusing<T>(op: impl FnOnce() -> RaiseResult<T>) -> RaiseResult<T> {
    refusals::refusing(op).unwrap_or_else(|refusal| Err(refused_raise(&refusal)))
}

/// The raise an op a death in its scope refused answers ([`refusing`]).
pub(crate) fn refused_raise(refusal: &refusals::Refusal) -> Raise {
    Raise::foreign("rgfx.platform.refused").with_detail(format!("refused: {refusal}"))
}

/// The object-resolution API: the contract the encoder-op decoders
/// ([`render`], [`compute`], [`blit`]) call to turn a wire `obj_id` into a host
/// handle. A `require_*` resolves a reference that must name an object of its kind
/// (nil or a miss is an exec fault, [`bad_reference`]); a `get_*` resolves a
/// nil-allowed reference (`0` is `None`, a non-zero miss is an exec fault). An id that
/// stands for an object whose posted create the host refused is neither: either answers
/// [`refused::reference`], which drops what named it ([`refused`]). Each
/// lends the table's own handle for the borrow of the decoder, which no op's encode
/// outlives: an encode retains what it keeps, and a decoder op of 10,000 a command
/// buffer takes no counted reference of its own ([`Handle::clone_ref`], an atomic
/// add and its release) to name an object.
macro_rules! resolvers {
    ($( ($req:ident, $get:ident, $variant:ident, $assoc:ident, $what:literal) ),* $(,)?) => {
        // The whole object-resolution API: some resolvers are for ops the first slice does not
        // emit yet, so they are not reached but are kept whole (project rule "Unread is not dead").
        #[allow(dead_code)]
        impl<P: Platform> GraphicsDecoder<P> {
            $(
                #[doc = concat!("The ", $what, " `id` names; an exec fault when `id` is 0 or names no ", $what, ".")]
                pub(crate) fn $req(&self, id: u64) -> RaiseResult<&P::$assoc> {
                    match self.named(id) {
                        Some(ObjHandle::$variant(h)) => Ok(h),
                        Some(ObjHandle::Refused(r)) => Err(self.refused_named(r, id)),
                        _ => Err(bad_reference()),
                    }
                }
                #[doc = concat!("The ", $what, " `id` names, `None` for 0; an exec fault when a non-zero `id` names no ", $what, ".")]
                pub(crate) fn $get(&self, id: u64) -> RaiseResult<Option<&P::$assoc>> {
                    if id == 0 {
                        return Ok(None);
                    }
                    match self.named(id) {
                        Some(ObjHandle::$variant(h)) => Ok(Some(h)),
                        Some(ObjHandle::Refused(r)) => Err(self.refused_named(r, id)),
                        _ => Err(bad_reference()),
                    }
                }
            )*
        }
    };
}

impl<P: Platform> GraphicsDecoder<P> {
    /// The texture `id` names; an exec fault when `id` is 0 or names no texture. A texture over
    /// a plane of a laid-out device cache, or over its wide home, is noted among the uses of the
    /// encoder being walked ([`Self::note_laid`]), and a view of a shape's image that the use
    /// may write among the shapes the walk saw written ([`Self::note_shape`]).
    pub(crate) fn require_texture(&self, id: u64) -> RaiseResult<&P::Texture> {
        match self.entry(id) {
            Some(
                entry @ Entry {
                    handle: ObjHandle::Texture(h),
                    laid_use,
                    shape,
                    ..
                },
            ) => {
                if let Some(used) = laid_use {
                    self.note_laid(*used, false);
                }
                if let Some(used) = shape {
                    self.note_shape(used, false);
                }
                self.note_over_cache(entry);
                self.note_unshaped(entry, false);
                Ok(h)
            }
            Some(Entry {
                handle: ObjHandle::Refused(r),
                ..
            }) => Err(self.refused_named(r, id)),
            _ => Err(bad_reference()),
        }
    }

    /// The texture `id` names, `None` for 0; an exec fault when a non-zero `id` names no texture.
    /// Noted as [`Self::require_texture`] notes it.
    pub(crate) fn get_texture(&self, id: u64) -> RaiseResult<Option<&P::Texture>> {
        if id == 0 {
            return Ok(None);
        }
        self.require_texture(id).map(Some)
    }

    /// The texture `id` names, `None` for 0, bound at slot `index` of `stage`'s textures in the
    /// encoder being walked: noted as [`Self::require_texture`] notes it, but a view of a shape's
    /// image is noted written only once a pipeline whose function may write the slot is bound
    /// with it ([`Self::note_slot_shape`]).
    pub(crate) fn slot_texture(
        &self,
        (stage, index): (refused::Stage, u64),
        id: u64,
    ) -> RaiseResult<Option<&P::Texture>> {
        if id == 0 {
            self.note_slot_shape((stage, index), None);
            return Ok(None);
        }
        match self.entry(id) {
            Some(
                entry @ Entry {
                    handle: ObjHandle::Texture(h),
                    laid_use,
                    shape,
                    ..
                },
            ) => {
                if let Some(used) = laid_use {
                    self.note_laid(*used, false);
                }
                self.note_slot_shape((stage, index), shape.as_ref());
                self.note_over_cache(entry);
                self.note_unshaped(entry, false);
                Ok(Some(h))
            }
            Some(Entry {
                handle: ObjHandle::Refused(r),
                ..
            }) => {
                self.note_slot_shape((stage, index), None);
                Err(self.refused_named(r, id))
            }
            _ => Err(bad_reference()),
        }
    }

    /// The compute encoder being walked, or the render encoder where `render`, set the pipeline
    /// state `id`: the walk's first of its kind is kept, which the walk notes in its command
    /// buffer's names before it commits it ([`WorkNames`]); a read of the walk's own after.
    pub(crate) fn pipeline_set(&self, render: bool, id: u64) {
        match self.firsts.get() {
            (0, drawn) if !render => self.firsts.set((id, drawn)),
            (dispatched, 0) if render => self.firsts.set((dispatched, id)),
            _ => {}
        }
    }

    /// The encoder being walked bound the pipeline `id` (0 for none, or one whose create the host
    /// refused): each view of a shape's image bound at a slot that it may write is noted written
    /// from now ([`Self::note_slot_shape`]).
    pub(crate) fn pipeline_bound(&self, id: u64) {
        self.slot_pipeline.set(id);
        if id == 0 || self.slot_shapes.borrow().is_empty() {
            return;
        }
        let bound = std::mem::take(&mut *self.slot_shapes.borrow_mut());
        let mut kept = Vec::with_capacity(bound.len());
        for (stage, index, used) in bound {
            match self.slot_access((stage, index)) {
                Some(Some(false)) | None => kept.push((stage, index, used)),
                Some(Some(true)) => self.note_shape(&used, true),
                Some(None) => self.note_shape(&used, false),
            }
        }
        *self.slot_shapes.borrow_mut() = kept;
    }

    /// What the pipeline the encoder being walked has bound answers of slot `index` of `stage`'s
    /// textures ([`ComputePipeline::texture_slot_writes`], [`RenderPipeline::texture_slot_writes`]):
    /// whether its function may write it, `None` where the pipeline has no interface at hand.
    /// `None` where no pipeline is bound.
    fn slot_access(&self, (stage, index): (refused::Stage, u64)) -> Option<Option<bool>> {
        use refused::Stage;
        let id = self.slot_pipeline.get();
        if id == 0 {
            return None;
        }
        let function = match stage {
            Stage::Kernel => {
                let pipeline = self.get_compute_pipeline(id).ok().flatten()?;
                return Some(pipeline.texture_slot_writes(index));
            }
            Stage::Vertex => RenderFunction::Vertex,
            Stage::Fragment => RenderFunction::Fragment,
            Stage::Tile => RenderFunction::Tile,
            Stage::Object => RenderFunction::Object,
            Stage::Mesh => RenderFunction::Mesh,
            Stage::Encoder => return None,
        };
        let pipeline = self.get_render_pipeline(id).ok().flatten()?;
        Some(pipeline.texture_slot_writes(function, index))
    }

    /// In the per-shape form, the use `used` of a view of a shape's image (`None` for any other
    /// texture, or nil) is bound at slot `index` of `stage`'s textures in the encoder being
    /// walked, in place of what the slot held. A shader writes a texture where the slot's access
    /// in its function's interface is write or read-write, not where it is read or sample, so
    /// one whose usage lets a shader write it is noted written ([`Self::note_shape`]) once a
    /// pipeline bound with it may write the slot: where the pipeline bound answers so, then, or
    /// when one bound later does. A pipeline with no interface at hand leaves the texture's
    /// usage to decide, which notes it written (counted, [`ShapeCounts::usage_writes`]). One no
    /// pipeline bound with it may write is counted read ([`ShapeCounts::slot_reads`]) as the slot
    /// is bound again or the encoder ends ([`Self::slots_end`]).
    ///
    /// [`ShapeCounts::usage_writes`]: surface_cache::shapes::ShapeCounts::usage_writes
    /// [`ShapeCounts::slot_reads`]: surface_cache::shapes::ShapeCounts::slot_reads
    fn note_slot_shape(
        &self,
        (stage, index): (refused::Stage, u64),
        used: Option<&surface_cache::shapes::ShapeUse>,
    ) {
        if !self.slot_shapes.borrow().is_empty() {
            let mut bound = self.slot_shapes.borrow_mut();
            let before = bound.len();
            bound.retain(|(s, i, _)| (*s, *i) != (stage, index));
            if bound.len() < before {
                drop(bound);
                self.surface_caches.count_shapes(|c| c.slot_reads += 1);
            }
        }
        if let Some(used) = used {
            self.note_named(used);
        }
        let Some(used) = used.filter(|u| u.writes) else {
            return;
        };
        if !self.surface_caches.shaped() {
            return;
        }
        match self.slot_access((stage, index)) {
            Some(Some(false)) | None => {
                (self.slot_shapes.borrow_mut()).push((stage, index, used.clone_ref()));
            }
            Some(Some(true)) => self.note_shape(used, true),
            Some(None) => self.note_shape(used, false),
        }
    }

    /// The encoder being walked ended: its slots' shapes no pipeline bound with them may write
    /// are counted read ([`Self::note_slot_shape`]), and it has no pipeline bound.
    fn slots_end(&self) {
        use reims_vgpu_vulkan::core::num::ToU64 as _;
        self.slot_pipeline.set(0);
        let bound = std::mem::take(&mut *self.slot_shapes.borrow_mut());
        if !bound.is_empty() {
            let reads = bound.len().to_u64();
            self.surface_caches.count_shapes(|c| c.slot_reads += reads);
        }
    }

    /// The texture `id` names is a blit's destination or a render pass's attachment: noted as
    /// written, whatever its usage ([`Self::note_laid`], [`Self::note_shape`]). Nothing for 0.
    pub(crate) fn texture_written(&self, id: u64) {
        let Some(entry) = self.entry(id) else {
            return;
        };
        if let Some(used) = entry.laid_use {
            self.note_laid(used, true);
        }
        if let Some(used) = &entry.shape {
            self.note_shape(used, true);
        }
        self.note_over_cache(entry);
        self.note_unshaped(entry, true);
    }

    /// The video plane image the texture `id` names is a view of, where it is one (its shape a
    /// plane shape of a video cache's surface, [`surface_cache::shapes::ShapeUse::video_plane`]):
    /// the block of its cache and its plane, which the rt platform's boot diagnostics count the
    /// render passes of. `None` for 0 and any other texture.
    pub(crate) fn video_plane(&self, id: u64) -> Option<(u64, u64)> {
        let used = self.entry(id)?.shape.as_ref()?;
        Some((used.block, used.video_plane?))
    }

    /// The buffer `id` names; an exec fault when `id` is 0 or names no buffer. One over a device
    /// cache's buffer itself is noted ([`Self::note_over_cache`]), and has its memory made, which
    /// the cache's buffer gets at its first use (the cache's module doc, "Deferred memory"):
    /// where the platform refuses it, the raise is [`refused::out_of_memory`]'s, which drops the
    /// op, and the command buffer fails ([`Self::failed`]).
    pub(crate) fn require_buffer(&self, id: u64) -> RaiseResult<&P::Buffer> {
        let (entry, buffer) = self.buffer_entry(id)?;
        self.note_over_cache(entry);
        self.cache_memory(id, entry, buffer)?;
        Ok(buffer)
    }

    /// The entry of the buffer `id` names, and the buffer, neither noted nor its memory made
    /// ([`Self::require_buffer`] does both); an exec fault when `id` is 0 or names no buffer.
    fn buffer_entry(&self, id: u64) -> RaiseResult<(&Entry<P>, &P::Buffer)> {
        match self.entry(id) {
            Some(
                entry @ Entry {
                    handle: ObjHandle::Buffer(h),
                    ..
                },
            ) => Ok((entry, h)),
            Some(Entry {
                handle: ObjHandle::Refused(r),
                ..
            }) => Err(self.refused_named(r, id)),
            _ => Err(bad_reference()),
        }
    }

    /// Makes the memory of `buffer`, the buffer `id` names, whose entry is `entry`, where it is a
    /// device cache's buffer itself ([`Entry::over_cache`]) whose memory is not made yet (the
    /// cache's module doc, "Deferred memory"): where the platform refuses it, the raise is
    /// [`refused::out_of_memory`]'s, which drops the op, and the command buffer fails with
    /// Metal's out-of-memory error ([`Self::failed`]); where the buffer lacks its surface's pages,
    /// its memory made or not, which no copy can bring before the op (the cache's module doc,
    /// "Straight fills" and "Straight downloads"), [`refused::lacking_pages`]'s, which drops it
    /// too, and the command buffer fails with Metal's internal error.
    fn cache_memory(&self, id: u64, entry: &Entry<P>, buffer: &P::Buffer) -> RaiseResult<()> {
        if !entry.over_cache {
            return Ok(());
        }
        let block = entry.span.map(|(block, _)| block);
        match self.surface_caches.memory_of(block, buffer) {
            MemoryOf::Made => Ok(()),
            MemoryOf::Refused => {
                self.fail(Failure::OutOfMemory);
                Err(refused::out_of_memory(id))
            }
            MemoryOf::Lacks => {
                self.fail(Failure::Internal);
                Err(refused::lacking_pages(id))
            }
        }
    }

    /// The command buffer being walked fails at its commit as `failure` says, or as it failed
    /// already where that is the greater ([`Self::failed`]).
    pub(crate) fn fail(&self, failure: Failure) {
        self.failed.set(self.failed.get().max(failure));
    }

    /// Notes that the command buffer being walked named an object whose posted create the host
    /// refused for `cause` ([`Self::told`]): its completion tells the guest so, with Metal's
    /// out-of-memory error where any such object's cause was memory, else with its
    /// invalid-resource error, which Metal documents for a buffer that referenced an invalid
    /// resource. What named the object is dropped as before ([`refused`]); the rest of the buffer
    /// runs.
    pub(crate) fn note_refused_named(&self, cause: refused::Cause) {
        self.told.set(Some(cause.worse(self.told.get())));
    }

    /// The raise of a resolver that met `refused`, which `id` names
    /// ([`refused::Refused::reference`]), noted for the command buffer being walked
    /// ([`Self::note_refused_named`]).
    #[cold]
    #[inline(never)]
    fn refused_named(&self, refused: &refused::Refused, id: u64) -> Raise {
        self.note_refused_named(refused.cause);
        refused.reference(id)
    }

    /// The buffer `id` names, `None` for 0; an exec fault when a non-zero `id` names no buffer.
    /// Noted as [`Self::require_buffer`] notes it.
    pub(crate) fn get_buffer(&self, id: u64) -> RaiseResult<Option<&P::Buffer>> {
        if id == 0 {
            return Ok(None);
        }
        self.require_buffer(id).map(Some)
    }

    /// The buffer `id` names, as [`Self::get_buffer`] answers it, bound at a buffer slot of
    /// `stage` in the encoder being walked ([`Self::handed_buffer`]).
    pub(crate) fn slot_buffer(
        &self,
        stage: refused::Stage,
        id: u64,
    ) -> RaiseResult<Option<&P::Buffer>> {
        let to = if stage == refused::Stage::Kernel {
            escape::HandedTo::Kernel
        } else {
            escape::HandedTo::Draw
        };
        self.handed_buffer(to, id)
    }

    /// The buffer `id` names, as [`Self::get_buffer`] answers it, encoded into an indirect command
    /// buffer, whose memory holds its address from then on ([`Self::handed_buffer`]).
    pub(crate) fn icb_buffer(&self, id: u64) -> RaiseResult<Option<&P::Buffer>> {
        self.handed_buffer(escape::HandedTo::Icb, id)
    }

    /// The buffer `id` names, as [`Self::get_buffer`] answers it, its address handed to `to`: a
    /// no-copy buffer keeps that it was, for a refused snapshot's census
    /// ([`escape::Escape::hand`]).
    fn handed_buffer(&self, to: escape::HandedTo, id: u64) -> RaiseResult<Option<&P::Buffer>> {
        if id == 0 {
            return Ok(None);
        }
        let (entry, buffer) = self.buffer_entry(id)?;
        if let Some(escape) = &entry.escape {
            escape.hand(to);
        }
        self.note_over_cache(entry);
        self.cache_memory(id, entry, buffer)?;
        Ok(Some(buffer))
    }

    /// An object the command buffer being walked names, `entry`, lies over a device cache's
    /// buffer itself ([`Entry::over_cache`]): its block is noted, once, and the buffer's finish
    /// makes the cache's record of its written bytes whole where the buffer may write the block
    /// ([`surface_cache::Uses::saw_over_cache`]). The walk cannot tell the bytes a shader or a
    /// blit writes through it, so any use is noted.
    fn note_over_cache(&self, entry: &Entry<P>) {
        let (true, Some((block, _))) = (entry.over_cache, entry.span) else {
            return;
        };
        let mut noted = self.over_caches.borrow_mut();
        if !noted.contains(&block) {
            noted.push(block);
        }
    }

    /// In the per-shape form, notes the use `used` of a view of a shape's image by the encoder
    /// being walked where it may write the shape: `written` (a blit's destination, a render
    /// pass's attachment, a slot a pipeline bound with it may write) or, outside a blit encoder,
    /// where the texture's usage lets a shader write it and nothing says more, counted
    /// ([`ShapeCounts::usage_writes`]). The shape is held, once, until the command buffer's
    /// finish marks it dirty ([`surface_cache::Caches::finish`]), and noted among the encoder's,
    /// last ([`Self::reconcile_shapes`]). In the default form the use's shape is the shadow's,
    /// which holds no image: nothing is noted.
    ///
    /// [`ShapeCounts::usage_writes`]: surface_cache::shapes::ShapeCounts::usage_writes
    fn note_shape(&self, used: &surface_cache::shapes::ShapeUse, written: bool) {
        self.note_named(used);
        if !(written || (used.writes && !self.laid_blit.get())) || !self.surface_caches.shaped() {
            return;
        }
        if !written {
            self.surface_caches.count_shapes(|c| c.usage_writes += 1);
        }
        // The rt platform's boot diagnostics count the write against the other formats live
        // over the texture's plane.
        if let Some(token) = &used.diag {
            reims_vgpu_vulkan::rt_platform::diag::shape_written(token);
        }
        let id = used.reference.id();
        let mut noted = self.shapes_written.borrow_mut();
        if !noted
            .iter()
            .any(|(block, s)| *block == used.block && s.id() == id)
        {
            noted.push((used.block, used.reference.clone_ref()));
        }
        let mut encoder = self.encoder_shapes.borrow_mut();
        if let Some(at) = encoder.iter().position(|(_, s)| s.id() == id) {
            let again = encoder.remove(at);
            encoder.push(again);
        } else {
            encoder.push((used.block, used.reference.clone_ref()));
        }
    }

    /// In the per-shape form, notes the use of a texture over a device cache's buffer itself,
    /// `entry` ([`Entry::unshaped`]), by the encoder being walked where it may write the buffer:
    /// `written` (a blit's destination, a render pass's attachment) or, outside a blit encoder,
    /// where the texture's usage lets a shader write it. Its bytes are noted once, for the
    /// encoder's end to copy into the shapes over them ([`Self::reconcile_shapes`]).
    fn note_unshaped(&self, entry: &Entry<P>, written: bool) {
        let Some(u) = &entry.unshaped else {
            return;
        };
        if !(written || (u.writes && !self.laid_blit.get())) {
            return;
        }
        // A blit into RGB10A8_2P_XR10 copies only the colour words. A render pass
        // writes both planes (read from code, `surface_shapes`' module doc). Shapes
        // between them must see no write.
        let alpha = u.alpha.as_ref().filter(|_| !self.laid_blit.get());
        let mut encoder = self.encoder_unshaped.borrow_mut();
        for span in std::iter::once(&u.span).chain(alpha) {
            let noted = (u.block, span.clone());
            if !encoder.contains(&noted) {
                encoder.push(noted);
            }
        }
    }

    /// In the per-shape form, notes that the command buffer being walked named a view of the
    /// shape of `used`, once ([`Self::shapes_named`]).
    fn note_named(&self, used: &surface_cache::shapes::ShapeUse) {
        if !self.surface_caches.shaped() {
            return;
        }
        let named = (used.block, used.reference.id());
        let mut noted = self.shapes_named.borrow_mut();
        if !noted.contains(&named) {
            noted.push(named);
        }
    }

    /// Notes the use `used` of a texture over a plane of a laid-out device cache or its wide home
    /// by the encoder being walked, written where `written` (a blit's destination, a render
    /// pass's attachment) or, outside a blit encoder, where its usage lets a shader write it: at
    /// the encoder's end the side written is copied into the other ([`Self::reconcile_laid`]). A
    /// blit's source is no write: counted as one, its stale side was copied over the other's
    /// write (oracle_surftex `alias.narrow-clear.wide.fence` on RADV, its surface left without
    /// the clear).
    fn note_laid(&self, mut used: LaidUse, written: bool) {
        if !self.surface_caches.any_home() {
            return;
        }
        used.writes = written || (used.writes && !self.laid_blit.get());
        self.laid_uses.borrow_mut().push(used);
    }
}

resolvers! {
    (require_sampler, get_sampler, Sampler, SamplerState, "sampler"),
    (require_depth_stencil, get_depth_stencil, DepthStencil, DepthStencilState, "depth/stencil state"),
    (require_render_pipeline, get_render_pipeline, RenderPipeline, RenderPipeline, "render pipeline"),
    (require_compute_pipeline, get_compute_pipeline, ComputePipeline, ComputePipeline, "compute pipeline"),
    (require_fence, get_fence, Fence, Fence, "fence"),
    (require_event, get_event, Event, Event, "event"),
    (require_heap, get_heap, Heap, Heap, "heap"),
    (require_library, get_library, Library, Library, "library"),
    (require_indirect_command_buffer, get_indirect_command_buffer, Icb, Icb, "indirect command buffer"),
    (require_rate_map, get_rate_map, RateMap, RateMap, "rasterization rate map"),
    (require_function_table, get_function_table, FunctionTable, VisibleFunctionTable, "visible function table"),
    (require_function_handle, get_function_handle, FunctionHandle, FunctionHandle, "function handle"),
}

/// The line of a heap create the platform answered nil for (a size of 0, memory the device
/// cannot allocate, or an address its space cannot honour), which names what the guest asked
/// for, as the refusal's own line names only its message.
fn heap_refused(obj_id: u64, size: u64, heap_type: i32, options: u32, gpu_address: u64) {
    log::warn!(
        target: "reims_vgpu::graphics",
        "heap {obj_id:#x} not made: the platform answered nil for {size:#x} bytes of type \
         {heap_type}, options {options:#x}, at GPU address {gpu_address:#x}"
    );
}

/// Logs a `HEAP_CREATE` of a Shared heap refused unmade, where the Mac the device imitates for
/// its guest makes none ([`GraphicsDecoder::set_refuses_shared_heaps`]).
#[cold]
#[inline(never)]
fn shared_heap_refused(obj_id: u64, size: u64, heap_type: i32, options: u32) {
    log::warn!(
        target: "reims_vgpu::graphics",
        "heap {obj_id:#x} not made: a Shared heap ({size:#x} bytes of type {heap_type}, options \
         {options:#x}), which an x86-64 guest's Mac makes none of: its Metal ends the process at \
         the heap's descriptor (\"Shared storage mode disallowed\"), and the platform is not asked"
    );
}

/// The `MTLHeapType` the host makes a guest heap of `heap_type` with: an `Automatic` heap (0) is
/// a `Placement` heap (1), whose resources the guest places itself, at the offsets its own
/// allocator picks, as Metal's `Automatic` heap would (`guest/bundle/src/RgfxHeapRanges.hpp`);
/// any other type is its own. Metal makes both types of a heap at one hazard tracking mode, the
/// options', and answers `Default` as `Untracked` for each (measured: M3 Max, macOS 27), so the
/// heap tracks as the guest's would.
fn host_heap_type(heap_type: i32) -> i64 {
    match heap_type {
        HEAP_TYPE_AUTOMATIC => HEAP_TYPE_PLACEMENT,
        other => other.into(),
    }
}

/// `MTLHeapTypeAutomatic`, as `HEAP_CREATE` carries it.
const HEAP_TYPE_AUTOMATIC: i32 = 0;
/// `MTLHeapTypePlacement`.
const HEAP_TYPE_PLACEMENT: i64 = 1;

/// Reads a message struct from the start of `message`, or `None` if it is too
/// short.
fn read<T: FromBytes>(message: &[u8]) -> Option<T> {
    T::read_from_prefix(message).ok().map(|(t, _)| t)
}

/// The count of command buffers made and not completed a guest's queue holds, its
/// `maxCommandBufferCount`, from its `QUEUE_CREATE`'s `tail`: the one the tail carries
/// (`RGFX_QUEUE_COUNT`), else Metal's `newCommandQueue`'s, 64, which the bundle holds a queue made
/// with no count to. `None` for a carried count of 0, which the device refuses before it hands the
/// create to the host.
fn guest_queue_count(tail: RgfxQueueCreateFlags) -> Option<u32> {
    if tail.flags & RGFX_QUEUE_COUNT == 0 {
        return Some(METAL_MAX_COMMAND_BUFFER_COUNT);
    }
    (tail.max_command_buffer_count != 0).then_some(tail.max_command_buffer_count)
}

/// The `maxCommandBufferCount` of the host's queue of a guest's queue that holds `count`: `count`,
/// and [`cmdbuf::TAKE_IN_FLIGHT_MAX`] more, for the parts the host cuts a buffer into besides
/// (`split`), each made only while the queue holds fewer than that many made and not completed;
/// the largest count of 32 bits at most. So the begin of no command buffer the guest's queue may
/// hold waits for room in the host's queue, as Metal's queue holds its count and waits in
/// `commandBuffer` alone, never in `commit` (docs/graphics-kext/dgpu-oracle.md, Q49).
fn host_queue_count(count: u32) -> u32 {
    count.saturating_add(cmdbuf::TAKE_IN_FLIGHT_MAX as u32)
}

/// The `T` that follows a message's own struct at byte `offset` of `message`, or `None` where the
/// message ends before it (a message that does not carry it).
fn read_at<T: FromBytes>(message: &[u8], offset: u32) -> Option<T> {
    read(message.get(offset as usize..)?)
}

/// The largest raw pixel format the device is asked to describe ([`described`]): Metal's answer
/// was measured for every value up to it, 264 of them described on the M3 Max (metal2vulkan's
/// `pixel_format_info`). Past it lies no format of the SDK, and Metal's `setPixelFormat:` asserts
/// at every value it does not take.
const LAST_ASKED_PIXEL_FORMAT: u64 = 2047;

/// Whether the device describes `raw` as a pixel format: `MTLPixelFormatGetInfoForDevice`
/// answers any but its answer for a value it describes no format for (`MTLPixelFormatInvalid`,
/// every word 0), asked only up to [`LAST_ASKED_PIXEL_FORMAT`].
///
/// Metal asserts, ending the process, where a texture, a view of one, or an attachment of a
/// render pipeline state is of a value it describes no format for: its `setPixelFormat:` at a
/// value it does not take ("pixelFormat (2000) is not a valid MTLPixelFormat"), and every texture
/// creator and the state's creation at one it takes but describes none for ("MTLTextureDescriptor
/// has invalid pixelFormat (630)"; measured on the M3 Max, which the Vulkan platform imitates as
/// deaths at the op, `reims_vgpu_vulkan`'s `gpu::desc` and `gpu::states`). A Metal
/// assertion is no death of the library's, so on a Mac host no refusal scope takes it: the lane
/// refuses such an op itself, before any platform call (docs/graphics-kext/design.md, "Guest
/// input the host refuses"). The guest's bundle sends only formats it read from a real
/// descriptor, which Metal's own checks in the guest passed. The description is the platform's
/// own: Metal's of the host's GPU, and on the Vulkan platform Metal's on an Apple GPU, where the
/// runtime makes no texture of a format it describes none for (it dies there, as Metal asserts).
pub(crate) fn described<P: Platform>(device: &P::Device, raw: u64) -> bool {
    if raw > LAST_ASKED_PIXEL_FORMAT {
        return false;
    }
    let info = device.pixel_format_info(raw);
    let empty = info.flags == 0
        && info.cast_class == 0
        && info.block_bytes == 0
        && info.block_width == 0
        && info.block_height == 0
        && info.block_depth == 0;
    let named_invalid = (info.name.as_deref()).is_none_or(|n| n == "MTLPixelFormatInvalid");
    !(empty && named_invalid)
}

/// The core texture descriptor values from a wire texture descriptor, with the
/// guest-picked resource id pinned as the texture's resource index (the SPI the
/// guest's argument buffers name it by), which the caller checked lies in its
/// context's chunks.
fn texture_desc(d: &RgfxTextureDescriptor, resource_id: u64) -> TextureDesc {
    TextureDesc {
        texture_type: d.texture_type.into(),
        pixel_format: d.pixel_format.into(),
        width: d.width.into(),
        height: d.height.into(),
        depth: d.depth.into(),
        mipmap_level_count: d.mipmap_level_count.into(),
        sample_count: d.sample_count.into(),
        array_length: d.array_length.into(),
        usage: d.usage.into(),
        resource_options: Some(d.options.into()),
        swizzle: view::own_swizzle(d.swizzle),
        resource_index: Some((resource_id, true)),
        ..TextureDesc::default()
    }
}

/// A texture over a buffer as its create asked for it (`TEXTURE_FROM_BUFFER`,
/// `LINEAR_TEXTURE_FROM_BUFFER`, `TEXTURE_FROM_IOSURFACE`), for the line that logs its refusal
/// ([`log_refused_texture`]).
struct TextureOverBuffer<'a> {
    obj_id: u64,
    buffer_obj_id: u64,
    /// The buffer's length.
    buffer_length: u64,
    desc: &'a RgfxTextureDescriptor,
    offset: u64,
    bytes_per_row: u64,
    /// A linear texture's bytes between its slices.
    bytes_per_image: Option<u64>,
    /// An IOSurface texture's surface id and plane, and the surface's facts where the create
    /// carried them.
    surface: Option<(u32, u32, Option<RgfxSurfaceFacts>)>,
}

/// The bytes a texture of `desc` over a buffer takes from its offset, at `bytes_per_row`, and
/// `bytes_per_image` between the slices of a linear one: a diagnostic's measure
/// (`GraphicsDecoder::note_read_only_texture`), each slice and plane taken whole.
fn texture_bytes(
    desc: &RgfxTextureDescriptor,
    bytes_per_row: u64,
    bytes_per_image: Option<u64>,
) -> u64 {
    let slices = u64::from(desc.depth.max(1)).saturating_mul(u64::from(desc.array_length.max(1)));
    let image =
        bytes_per_image.unwrap_or(bytes_per_row.saturating_mul(u64::from(desc.height.max(1))));
    image.saturating_mul(slices)
}

/// The target of the lines of what textures over a buffer asked ([`note_asked_pitch`]).
const ASKED_PITCH_TARGET: &str = "reims_vgpu::graphics::asked_pitch";

/// What a texture over a buffer asked ([`note_asked_pitch`]): its creator, its pixel format,
/// width, height and levels, its usage, its bytes per row and its offset's remainder of 256,
/// where its record says them, the storage mode its descriptor asked and whether its buffer is a
/// heap's, and what its buffer's bytes are ([`creator::Under`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AskedPitch {
    /// The creator: a [`creator::Form`]'s name, or `linear` (`LINEAR_TEXTURE_FROM_BUFFER`).
    creator: &'static str,
    /// `MTLPixelFormat`.
    format: u32,
    /// Its width.
    width: u32,
    /// Its height.
    height: u32,
    /// Its levels.
    levels: u32,
    /// `MTLTextureUsage`.
    usage: u32,
    /// Its bytes per row.
    bytes_per_row: u64,
    /// Its offset's remainder of 256.
    offset: u64,
    /// The storage mode its descriptor asked, where its record says it.
    asked: Option<creator::AskedStorage>,
    /// Whether its buffer is a heap's, where its record says it.
    in_heap: Option<bool>,
    /// What its buffer's bytes are.
    under: creator::Under,
}

/// Logs at debug, once a process for each [`AskedPitch`], what a texture over a buffer asked, so a
/// walk names the creator and the pitch the guest asked of each such texture
/// ([`asked_pitch_line`]): `public`, `tiled` or `surface` as a `TEXTURE_FROM_BUFFER`'s record names
/// it ([`creator`]), `unnamed` for one of a guest that names none (whose `tiled` and `public`
/// textures of one level are one message), and `linear` for a `LINEAR_TEXTURE_FROM_BUFFER`.
///
/// A diagnostic: its set is kept only while the line is on.
fn note_asked_pitch(
    creator: &'static str,
    desc: &RgfxTextureDescriptor,
    (offset, bytes_per_row): (u64, u64),
    named: Option<creator::Named>,
    under: creator::Under,
) {
    static ASKED: Mutex<BTreeSet<AskedPitch>> = Mutex::new(BTreeSet::new());
    if !log::log_enabled!(target: ASKED_PITCH_TARGET, log::Level::Debug) {
        return;
    }
    let asked = asked_pitch(creator, desc, (offset, bytes_per_row), named, under);
    if ASKED.lock().insert(asked) {
        log::debug!(target: ASKED_PITCH_TARGET, "{}", asked_pitch_line(asked));
    }
}

/// The [`AskedPitch`] of a texture over a buffer of `creator` and shape `desc`, at `offset` with
/// `bytes_per_row`, whose record says `named` where it carries one, over bytes `under`.
fn asked_pitch(
    creator: &'static str,
    desc: &RgfxTextureDescriptor,
    (offset, bytes_per_row): (u64, u64),
    named: Option<creator::Named>,
    under: creator::Under,
) -> AskedPitch {
    AskedPitch {
        creator,
        format: desc.pixel_format,
        width: desc.width,
        height: desc.height,
        levels: desc.mipmap_level_count,
        usage: desc.usage,
        bytes_per_row,
        offset: offset % 256,
        asked: named.map(|n| n.asked),
        in_heap: named.map(|n| n.in_heap),
        under,
    }
}

/// The line of what a texture over a buffer asked ([`note_asked_pitch`]).
fn asked_pitch_line(a: AskedPitch) -> String {
    let levels = match a.levels {
        1 => "1 level".to_owned(),
        n => format!("{n} levels"),
    };
    let asked = match a.asked {
        Some(mode) => format!(", its descriptor {}", mode.name()),
        None => String::new(),
    };
    let heap = match a.in_heap {
        Some(true) => ", over a heap's buffer",
        Some(false) | None => "",
    };
    format!(
        "a texture over a buffer asked, the first of its kind: creator {}, pixel format {}, {} by \
         {}, {levels}, usage {:#x}{asked}{heap}, its bytes {}, {} bytes a row, its offset {} past \
         a multiple of 256",
        a.creator,
        a.format,
        a.width,
        a.height,
        a.usage,
        a.under.name(),
        a.bytes_per_row,
        a.offset
    )
}

/// Logs a texture over a buffer the platform made none of: it names no reason (Metal answers nil
/// with none), so the line holds every argument the create gave it, from which its rules decide
/// the refusal.
fn log_refused_texture(t: &TextureOverBuffer<'_>) {
    let d = t.desc;
    let image = t
        .bytes_per_image
        .map_or_else(String::new, |bytes| format!(", {bytes} bytes an image"));
    let surface = t.surface.map_or_else(String::new, |(id, plane, facts)| {
        let facts = facts.map_or_else(String::new, |f| {
            format!(
                " (pixel format {}, {} planes, {} x {}, plane 1 at offset {}, {} bytes a row, \
                 YCbCr matrix {})",
                four_characters(f.surface_pixel_format),
                f.plane_count,
                f.width,
                f.height,
                f.chroma_offset,
                f.chroma_bytes_per_row,
                f.ycbcr_matrix
            )
        });
        format!(", IOSurface {id:#x} plane {plane}{facts}")
    });
    log::warn!(
        target: "reims_vgpu::graphics",
        "a texture (object {:#x}) over buffer {:#x} of {} bytes was refused: pixel format {}, \
         type {}, {} x {} x {}, {} levels, array length {}, {} samples, usage {:#x}, resource \
         options {:#x}, swizzle {:#010x}, at offset {}, {} bytes a row{image}{surface}",
        t.obj_id,
        t.buffer_obj_id,
        t.buffer_length,
        d.pixel_format,
        d.texture_type,
        d.width,
        d.height,
        d.depth,
        d.mipmap_level_count,
        d.array_length,
        d.sample_count,
        d.usage,
        d.options,
        d.swizzle,
        t.offset,
        t.bytes_per_row,
    );
}

/// The surface's facts after a `TEXTURE_FROM_IOSURFACE` message's struct `m`, by the message's
/// size ([`RGFX_SURFACE_FACTS_OFFSET`]): none for a message of the struct alone (or one whose size
/// says less, as before the facts), the facts for one of the struct and the facts or more; a size
/// between the two, or a message shorter than the facts, is malformed.
fn surface_facts(
    m: &RgfxTextureFromIOSurface,
    message: &[u8],
) -> Result<Option<RgfxSurfaceFacts>, DecodeError> {
    let start = RGFX_SURFACE_FACTS_OFFSET as usize;
    let end = start + size_of::<RgfxSurfaceFacts>();
    let size = m.header.size as usize;
    if size <= start {
        return Ok(None);
    }
    if size < end {
        return Err(DecodeError::Malformed);
    }
    message
        .get(start..end)
        .and_then(|bytes| RgfxSurfaceFacts::read_from_bytes(bytes).ok())
        .map(Some)
        .ok_or(DecodeError::Malformed)
}

/// Where a `TEXTURE_FROM_IOSURFACE` message's texture lies in its buffer, which stands for the
/// surface, and the surface's facts as the platform takes them, from the message `m` and its
/// `facts` ([`surface_facts`]): plane `m.plane` at `m.offset`, rows `m.bytes_per_row` apart, of a
/// surface with planes where the facts count any; without facts, of none, and the platform makes
/// the texture as over the buffer alone. A YCbCr matrix the wire names no value for is
/// malformed.
fn surface_plane(
    m: &RgfxTextureFromIOSurface,
    facts: Option<&RgfxSurfaceFacts>,
) -> Result<SurfacePlane, DecodeError> {
    let facts = match facts {
        Some(f) => {
            let ycbcr_matrix = match f.ycbcr_matrix {
                RGFX_YCBCR_MATRIX_NONE => None,
                RGFX_YCBCR_MATRIX_ITU_R_601_4 => Some(SurfaceMatrix::Itu601),
                RGFX_YCBCR_MATRIX_ITU_R_709_2 => Some(SurfaceMatrix::Itu709),
                RGFX_YCBCR_MATRIX_ITU_R_2020 => Some(SurfaceMatrix::Itu2020),
                RGFX_YCBCR_MATRIX_SMPTE_240M_1995 => Some(SurfaceMatrix::Smpte240M1995),
                RGFX_YCBCR_MATRIX_DCI_P3 => Some(SurfaceMatrix::DciP3),
                RGFX_YCBCR_MATRIX_P3_D65 => Some(SurfaceMatrix::P3D65),
                RGFX_YCBCR_MATRIX_OTHER => Some(SurfaceMatrix::Other),
                _ => return Err(DecodeError::Malformed),
            };
            Some(SurfaceFacts {
                pixel_format: f.surface_pixel_format,
                plane_count: u64::from(f.plane_count),
                width: u64::from(f.width),
                height: u64::from(f.height),
                chroma_offset: f.chroma_offset,
                chroma_bytes_per_row: f.chroma_bytes_per_row,
                ycbcr_matrix,
            })
        }
        None => None,
    };
    Ok(SurfacePlane {
        plane: u64::from(m.plane),
        offset: m.offset,
        bytes_per_row: m.bytes_per_row,
        planar: facts.is_some_and(|f| f.plane_count > 0),
        facts,
    })
}

/// `MTLTextureUsageShaderWrite`: a texture of it may be written by a shader wherever it is bound.
/// A render pass writes its attachments alone, which it names ([`GraphicsDecoder::texture_written`]).
const TEXTURE_USAGE_WRITES: u64 = 0x2;

/// The plane `plane` of the texture `m` makes over a buffer of a device cache laid out at the
/// GPU's pitch, `laid`: its first byte, and its chroma plane's where its facts name a second
/// plane, at the same byte of the same row of the same plane of the cache, its rows at the
/// cache's pitch ([`surface_cache::Repitched::place`]). `None` where the texture does not lie
/// in its plane's texels there: its first byte, or its chroma plane's, in no plane's texels, or
/// its texels, `row_bytes` by `rows` from its first, past its plane's. Such a texture lies over the
/// block's wide home at the surface's own place instead (`surface_cache`, "Wider than the
/// plane"), as all three Macs make it: an RG8 texture of 128-byte rows over a 64-wide L008
/// surface of 128-byte rows (oracle_surftex `l008.fmt.rg8`), or one 128 texels wide over a BGRA
/// surface of 512-byte rows (`bgrapad.128x64`).
fn laid_plane(
    laid: &surface_cache::Repitched,
    plane: SurfacePlane,
    row_bytes: u64,
    rows: u64,
) -> Option<SurfacePlane> {
    let chroma = match (plane.facts).filter(|f| f.plane_count >= 2) {
        Some(f) => Some(laid.place(f.chroma_offset, f.chroma_bytes_per_row)?),
        None => None,
    };
    let placed = laid.place(plane.offset, plane.bytes_per_row)?;
    if row_bytes > placed.room.0 || rows > placed.room.1 {
        return None;
    }
    let facts = plane.facts.map(|f| match chroma {
        Some(c) => SurfaceFacts {
            chroma_offset: c.offset,
            chroma_bytes_per_row: c.bytes_per_row,
            ..f
        },
        None => f,
    });
    Some(SurfacePlane {
        offset: placed.offset,
        bytes_per_row: placed.bytes_per_row,
        facts,
        ..plane
    })
}

/// An OSType as its four characters, quoted, where each is printable ASCII; else its value in hex.
fn four_characters(code: u32) -> String {
    let bytes = code.to_be_bytes();
    match bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        true => format!(
            "'{}'",
            bytes.iter().map(|&b| char::from(b)).collect::<String>()
        ),
        false => format!("{code:#010x}"),
    }
}

/// The core stencil descriptor for one face from its wire record.
fn stencil(s: &RgfxStencilDescriptor) -> StencilDesc {
    StencilDesc {
        stencil_compare_function: s.stencil_compare.into(),
        stencil_failure_operation: s.stencil_fail_op.into(),
        depth_failure_operation: s.depth_fail_op.into(),
        depth_stencil_pass_operation: s.pass_op.into(),
        read_mask: s.read_mask,
        write_mask: s.write_mask,
    }
}

#[cfg(test)]
mod tests {

    /// A texture's destroy forgets its name of its surface and its copy's writers, and leaves the
    /// surface's other textures, in the order made, and every other surface's; one that names no
    /// surface changes nothing, and an id that names another surface now is that one's alone
    #[test]
    fn a_destroyed_texture_names_its_surface_no_longer() {
        let mut names = super::SurfaceNames::default();
        names.name(1, 0x40, Some(0x1000));
        names.name(2, 0x40, None);
        names.name(3, 0x40, None);
        names.name(4, 0x41, Some(0x2000));
        names.forget(9);
        names.forget(2);
        assert_eq!(names.by_surface[&0x40], [1, 3]);
        assert_eq!(names.writers[&1], 0x1000);
        names.forget(4);
        assert!(!names.by_surface.contains_key(&0x41), "no texture left");
        assert!(!names.writers.contains_key(&4));
        names.forget(1);
        names.name(1, 0x41, None);
        assert_eq!(names.by_surface[&0x40], [3]);
        names.forget(1);
        names.forget(3);
        assert!(names.by_surface.is_empty() && names.named.is_empty() && names.writers.is_empty());
    }

    /// A pipeline's functions read each constant's value as its type's lanes read it,
    /// little-endian, before its bytes in order: a `uint` in hex, a `float` in decimal, a vector's
    /// lanes each (a `half2`, a `bool3`, a `short2`), and a type no constant takes by its number
    /// and bytes alone; each function by its stage alone
    #[test]
    fn a_pipeline_s_functions_read_each_constant_s_value_by_its_type() {
        use reims_vgpu_vulkan::core::platform::resource::FunctionConstant;

        let constant = |index: u32, data_type: u32, bytes: &[u8]| {
            let mut value = [0; FunctionConstant::MAX_BYTES];
            value[..bytes.len()].copy_from_slice(bytes);
            FunctionConstant {
                index,
                data_type,
                value,
            }
        };
        let functions = super::PipelineFunctions(vec![
            (
                "vertex",
                vec![
                    constant(114, 33, &[0x51, 0x02, 0x00, 0x08]), // UInt
                    constant(2, 3, &1.5f32.to_le_bytes()),        // Float
                ],
            ),
            (
                "fragment",
                vec![
                    constant(0, 17, &[0x00, 0x3c, 0x01, 0xc0]), // Half2: 1.0, -2.001953125 exactly
                    constant(1, 55, &[1, 0, 1]),                // Bool3
                    constant(3, 38, &[0xff, 0xff, 0x02, 0x00]), // Short2
                    constant(4, 121, &[0x80, 0x3f]),            // BFloat
                ],
            ),
        ]);
        // A type no constant takes: all of the value's bytes, as before.
        let bfloat = format!("803f{}", "00".repeat(FunctionConstant::MAX_BYTES - 2));
        assert_eq!(
            functions.to_string(),
            format!(
                "vertex [114:UInt=0x08000251 (51020008) 2:Float=1.5 (0000c03f)], \
                 fragment [0:Half2=(1.0, -2.0019531) (003c01c0) \
                 1:Bool3=(true, false, true) (010001) 3:Short2=(0xffff, 0x0002) (ffff0200) \
                 4:121={bfloat}]"
            )
        );
        assert_eq!(super::half_to_f32(0x0001), f32::from_bits(0x3380_0000));
        assert_eq!(super::half_to_f32(0x7c00), f32::INFINITY);
        assert!(super::half_to_f32(0x7e00).is_nan());
    }

    /// A slow answer's line names the cache's planes and bytes, the copy it came with (its own,
    /// after the queues it waited for, or copies already in flight) and how it reaches the pages,
    /// and splits the copy phase into the time before the GPU had run it, the GPU's run and a
    /// staging buffer's copy; it says so where the platform gave no GPU times, and says nothing
    /// of a copy where the answer waited for none
    #[test]
    fn a_slow_answer_s_line_names_its_cache_and_splits_its_copy() {
        use super::surface_cache::CopySplit;
        let ms = std::time::Duration::from_millis;
        let own = CopySplit {
            cache: Some((2, 12_441_600)),
            into: "runs",
            users: Some(2),
            copies: 1,
            wait: Some(ms(560)),
            transfer: Some(ms(33)),
            staged: ms(0),
        };
        assert_eq!(
            super::slow_cache(&own),
            " (a device cache of 2 planes, 12441600 bytes)"
        );
        assert_eq!(
            super::slow_copy(&own),
            " (its own copy, by runs, after the command buffers of 2 queues that used the cache: \
             560.0 ms before the GPU had run it (the GPU's wait for those command buffers, and \
             the transfer queue's work before it), 33.0 ms on the GPU, 0.0 ms copying a staging \
             buffer into the pages)"
        );
        let behind = CopySplit {
            cache: Some((0, 4096)),
            into: "a staging buffer",
            users: None,
            copies: 2,
            wait: None,
            transfer: None,
            staged: ms(4),
        };
        assert_eq!(
            super::slow_cache(&behind),
            " (a device cache of 4096 bytes)"
        );
        assert_eq!(
            super::slow_copy(&behind),
            " (2 copies already in flight, by a staging buffer: the platform gave no GPU times, \
             4.0 ms copying a staging buffer into the pages)"
        );
        let none = CopySplit::default();
        assert_eq!(super::slow_cache(&none), " (no device cache)");
        assert_eq!(super::slow_copy(&none), "");
    }
    use std::sync::Arc;

    use reims_vgpu_graphics::wire::{
        RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, RGFX_LIBRARY_BYTES_OFFSET, RGFX_RESOURCE_ID_CHUNKS,
        RGFX_TEXTURE_CREATOR_IN_HEAP, RGFX_TEXTURE_CREATOR_PUBLIC, RGFX_TEXTURE_CREATOR_TILED,
        RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA, RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION,
        RgfxLibraryCreate, RgfxLibraryFromRegion, RgfxTextureDidModifyDataCause,
        RgfxTextureFromBufferCreator, RgfxTextureView,
    };
    use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform, Step};
    use zerocopy::IntoBytes;

    use super::*;

    /// A texture, a view of one, a heap's size for one, and a render pipeline state's attachment
    /// whose pixel format the device describes none for (past the values it is asked of, or one
    /// it answers `MTLPixelFormatInvalid` for), where Metal asserts, are refused before the
    /// platform makes anything; a format it describes is made as before, and an attachment of
    /// none (0) is no attachment
    #[test]
    fn a_pixel_format_the_device_describes_none_for_is_refused_before_the_platform() {
        use reims_vgpu_vulkan::core::platform::types::PixelFormatInfo;
        const INFO: &str = "MTLPixelFormatGetInfoForDevice()";
        const MAKES: [&str; 3] = [
            "newTextureWithDescriptor:",
            "newTextureViewWithPixelFormat:resourceIndex:",
            "heapTextureSizeAndAlignWithDescriptor:",
        ];
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        let grant = RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context: 0,
            chunk: 1,
        };
        assert_eq!(dec.decode(&device, grant.as_bytes()).unwrap(), Ok(()));
        let invalid = PixelFormatInfo {
            name: Some("MTLPixelFormatInvalid".to_owned()),
            ..PixelFormatInfo::default()
        };
        let texture = |obj_id: u64, pixel_format: u32| RgfxTextureCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_CREATE,
                size: size_of::<RgfxTextureCreate>() as u32,
                seqno: 0,
            },
            obj_id,
            resource_id: 0x40 + obj_id,
            desc: RgfxTextureDescriptor {
                pixel_format,
                texture_type: 2,
                width: 64,
                height: 64,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                ..RgfxTextureDescriptor::default()
            },
            ..RgfxTextureCreate::default()
        };
        let made_since = |mark| {
            (p.call_log().sels_since(mark).into_iter())
                .filter(|s| MAKES.contains(s))
                .count()
        };

        // Past the values asked: refused, the device not asked.
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, texture(1, 4096).as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        assert!(!p.call_log().sels_since(mark).contains(&INFO));
        assert_eq!(made_since(mark), 0);
        // One the device describes none for: asked, then refused.
        p.script().push(INFO, Step::value(invalid.clone()));
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, texture(2, 630).as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        assert!(p.call_log().sels_since(mark).contains(&INFO));
        assert_eq!(made_since(mark), 0);
        // One it describes: made.
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, texture(3, 80).as_bytes()).unwrap(),
            Ok(())
        );
        assert_eq!(made_since(mark), 1);

        // A view of it in a format past the values asked.
        let view = RgfxTextureView {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_VIEW,
                size: size_of::<RgfxTextureView>() as u32,
                seqno: 0,
            },
            obj_id: 4,
            parent_obj_id: 3,
            resource_id: 0x44,
            pixel_format: 4096,
            ..RgfxTextureView::default()
        };
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, view.as_bytes()).unwrap(),
            Err(DecodeError::Refused)
        );
        assert_eq!(made_since(mark), 0);

        // A heap's size for one: answered refused.
        let asked = RgfxHeapTextureSizeAndAlign {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN,
                size: size_of::<RgfxHeapTextureSizeAndAlign>() as u32,
                seqno: 9,
            },
            obj_id: 5,
            desc: texture(5, 4096).desc,
        };
        let mark = p.call_log().mark();
        let answer = dec
            .heap_texture_size_and_align(&device, asked.as_bytes())
            .unwrap();
        assert_eq!(answer.status, RGFX_STATUS_REFUSED);
        assert_eq!(made_since(mark), 0);

        // A render pipeline state's attachments.
        let fields = |colour: u32, depth: u32| {
            let mut m = RgfxRenderPipelineCreate {
                color_attachment_count: 2,
                depth_pixel_format: depth,
                ..RgfxRenderPipelineCreate::default()
            };
            m.colors[0].pixel_format = 80;
            m.colors[1].pixel_format = colour;
            render_fields(m.as_bytes(), &m).unwrap()
        };
        let check = |f: RenderFields| {
            undescribed_attachment::<FakePlatform>(
                &device,
                &f.colors,
                f.depth_pixel_format,
                f.stencil_pixel_format,
            )
        };
        let refused = check(fields(4096, 0)).unwrap();
        assert!(
            refused.contains("colour attachment 1 is pixel format 4096"),
            "{refused}"
        );
        // Colour attachment 0's format asked first, then the depth's: 1 is none, which is not.
        p.script().after(INFO, 1, Step::value(invalid));
        let refused = check(fields(0, 252)).unwrap();
        assert!(
            refused.contains("depth attachment is pixel format 252"),
            "{refused}"
        );
        assert_eq!(check(fields(0, 252)), None);
        assert_eq!(check(fields(81, 0)), None);
    }

    /// What the surface views did is logged at the first `SURFACE_PAGES` a minute or more after
    /// the last log, however many came between, and at no other
    #[test]
    fn the_views_counts_are_logged_at_most_once_a_minute() {
        let last = MonoTime::from_nanos(5_000_000_000);
        let after = |d: std::time::Duration| last.saturating_add(d);
        let ms = std::time::Duration::from_millis;
        assert!(!views_log_due(after(ms(1)), last));
        assert!(!views_log_due(after(ms(59_999)), last));
        assert!(views_log_due(after(ms(60_000)), last));
        // A clock that reads earlier than the last log waits as if no time had passed.
        assert!(!views_log_due(MonoTime::from_nanos(1), last));
    }

    /// The closed contexts' runs hold each number inserted, joined with the runs it is next to,
    /// and nothing else
    #[test]
    fn runs_hold_what_was_inserted_joined() {
        let mut runs = Runs::default();
        for n in [3, 1, 2, 7, 5, 6, u32::MAX, 0] {
            runs.insert(n);
        }
        for n in [0, 1, 2, 3, 5, 6, 7, u32::MAX] {
            assert!(runs.contains(n), "{n}: {runs:?}");
        }
        for n in [4, 8, u32::MAX - 1] {
            assert!(!runs.contains(n), "{n}: {runs:?}");
        }
        assert_eq!(runs.0.len(), 3, "{runs:?}");
        runs.insert(4);
        runs.insert(4);
        assert_eq!(
            runs.0.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(),
            [(0, 7), (u32::MAX, u32::MAX)]
        );
        // A context opened again leaves its run split around it.
        runs.remove(4);
        runs.remove(0);
        runs.remove(u32::MAX);
        runs.remove(9);
        assert_eq!(
            runs.0.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(),
            [(1, 3), (5, 7)]
        );
        runs.clear();
        assert!(!runs.contains(1));
    }

    /// A library from region chunks: each chunk is read at its offset and acked, and
    /// the library is made, from the bytes unchanged, when the chunks reach its length;
    /// a span outside the processes' blocks is a bad reference and a chunk out of order
    /// is malformed.
    #[test]
    fn makes_a_library_from_region_chunks() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        // The processes' blocks start past the rings and scanout; one MiB of them, then the
        // cursor's span.
        let blocks = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
        let size = blocks + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(size as usize).unwrap());
        let (staging, ack) = (blocks + 0x4000, blocks + 0x100);
        let air: Vec<u8> = (0..0x2345u32).map(|i| (i * 7) as u8).collect();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));

        let msg =
            |obj_id: u64, region_offset: u64, len: u64, total: u64, at: u64, ack_value: u64| {
                RgfxLibraryFromRegion {
                    header: RgfxMsgHeader {
                        r#type: RGFX_CMD_LIBRARY_FROM_REGION,
                        size: size_of::<RgfxLibraryFromRegion>() as u32,
                        seqno: 0,
                    },
                    obj_id,
                    region_offset,
                    byte_length: len,
                    total_length: total,
                    chunk_offset: at,
                    ack_offset: ack,
                    ack_value,
                    ..RgfxLibraryFromRegion::default()
                }
            };
        let total = air.len() as u64;
        // Two chunks through one staging block, each acked once copied out.
        let first = 0x1000usize;
        assert!(region.write(staging, &air[..first]));
        assert_eq!(
            dec.decode(
                &device,
                msg(20, staging, first as u64, total, 0, 1).as_bytes()
            )
            .unwrap(),
            Ok(())
        );
        assert_eq!(region.read(ack, 8).unwrap(), 1u64.to_le_bytes());
        assert_eq!(dec.object_count(), 0);
        assert!(region.write(staging, &air[first..]));
        let rest = total - first as u64;
        assert_eq!(
            dec.decode(
                &device,
                msg(20, staging, rest, total, first as u64, 2).as_bytes()
            )
            .unwrap(),
            Ok(())
        );
        assert_eq!(region.read(ack, 8).unwrap(), 2u64.to_le_bytes());
        assert_eq!(dec.object_count(), 1);
        let calls = p.call_log().calls_to("newLibraryWithData:error:");
        assert_eq!(calls.len(), 1);
        assert!(matches!(&calls[0].args[0], Arg::Bytes(b) if *b == air));

        // A span past the processes' blocks, one over the scanout, and a chunk with no first
        // chunk before it.
        for offset in [size - RGFX_CURSOR_SPAN - 0x1000, blocks - 0x1000] {
            assert_eq!(
                dec.decode(&device, msg(21, offset, 0x2000, 0x2000, 0, 3).as_bytes())
                    .unwrap(),
                Err(DecodeError::BadReference)
            );
        }
        assert_eq!(
            dec.decode(&device, msg(22, staging, 0x10, 0x20, 0x10, 4).as_bytes())
                .unwrap(),
            Err(DecodeError::Malformed)
        );
        assert_eq!(dec.object_count(), 1);
    }

    /// Host-memory buffers and heaps lie in the processes' blocks: a span over the rings and
    /// scanout, past the blocks' end or past the region's is refused, one inside is made; and a
    /// create names only its own process's objects once a context is set
    #[test]
    fn host_memory_and_references_stay_in_their_process() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let blocks = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
        let size = blocks + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(size as usize).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        let buffer = |obj_id: u64, region_offset: u64, length: u64| RgfxBufferOverHostMemory {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
                size: size_of::<RgfxBufferOverHostMemory>() as u32,
                seqno: 0,
            },
            obj_id,
            gpu_address: 0x1_0000_0000,
            region_offset,
            length,
            options: 0,
            reserved_34: 0,
        };
        let heap = |obj_id: u64, region_offset: u64, size_bytes: u64| RgfxHeapOverHostMemory {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_OVER_HOST_MEMORY,
                size: size_of::<RgfxHeapOverHostMemory>() as u32,
                seqno: 0,
            },
            obj_id,
            gpu_address: 0x2_0000_0000,
            region_offset,
            size_bytes,
            ..RgfxHeapOverHostMemory::default()
        };
        let outside = [
            (0, 0x1000),
            (blocks - 0x1000, 0x2000),
            (size - RGFX_CURSOR_SPAN - 0x1000, 0x2000),
            (size - 0x1000, 0x1000),
            (u64::MAX - 0xfff, 0x1000),
        ];
        for (offset, len) in outside {
            assert_eq!(
                dec.decode(&device, buffer(1, offset, len).as_bytes())
                    .unwrap(),
                Err(DecodeError::BadReference),
                "a buffer at {offset:#x}"
            );
            assert_eq!(
                dec.decode(&device, heap(2, offset, len).as_bytes())
                    .unwrap(),
                Err(DecodeError::BadReference),
                "a heap at {offset:#x}"
            );
        }
        assert_eq!(dec.object_count(), 0);
        let one = 1u64 << RGFX_CONTEXT_OBJ_ID_SHIFT;
        let two = 2u64 << RGFX_CONTEXT_OBJ_ID_SHIFT;
        // With a context, a span must lie in one block the kext granted that context.
        region.grant(1, blocks, 0x2_0000);
        region.grant(2, blocks + 0x8_0000, 0x1_0000);
        dec.set_context(Some(1));
        for (offset, len, what) in [
            (blocks + 0x4_0000, 0x1000, "in no block"),
            (blocks + 0x8_0000, 0x1000, "in another process's block"),
            (blocks + 0x1_f000, 0x2000, "past its block's end"),
        ] {
            assert_eq!(
                dec.decode(&device, buffer(one | 9, offset, len).as_bytes())
                    .unwrap(),
                Err(DecodeError::BadReference),
                "a buffer {what}"
            );
        }
        assert_eq!(
            dec.decode(&device, heap(one | 2, blocks, 0x1_0000).as_bytes())
                .unwrap(),
            Ok(())
        );
        assert_eq!(
            dec.decode(
                &device,
                buffer(one | 3, blocks + 0x1_0000, 0x1000).as_bytes()
            )
            .unwrap(),
            Ok(())
        );
        // Process 2 names process 1's heap and buffer: refused, nothing made.
        dec.set_context(Some(2));
        let at_offset = RgfxBufferAtOffset {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_AT_OFFSET,
                size: size_of::<RgfxBufferAtOffset>() as u32,
                seqno: 0,
            },
            obj_id: two | 4,
            heap_obj_id: one | 2,
            length: 0x100,
            ..RgfxBufferAtOffset::default()
        };
        assert_eq!(
            dec.decode(&device, at_offset.as_bytes()).unwrap(),
            Err(DecodeError::BadReference)
        );
        assert!(dec.require_buffer(one | 3).is_err());
        dec.set_context(Some(1));
        assert!(dec.require_buffer(one | 3).is_ok());
        assert_eq!(dec.object_count(), 2);
    }

    /// A Shared heap over host memory is made over its block in place, the guest's size rounded
    /// up to Metal's 16 KiB page, at the guest's address; one whose rounded size runs past its
    /// block is a bad reference. A buffer over host memory lies over its bytes at the guest's
    /// address, as a BUFFER_CREATE's does.
    #[test]
    fn host_memory_heaps_and_buffers_lie_in_place_at_the_guest_address() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let blocks = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
        let size = blocks + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(size as usize).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        region.grant(1, blocks, 0x2_0000);
        dec.set_context(Some(1));
        let one = 1u64 << RGFX_CONTEXT_OBJ_ID_SHIFT;
        let heap = |obj_id: u64, region_offset: u64, size_bytes: u64| RgfxHeapOverHostMemory {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_OVER_HOST_MEMORY,
                size: size_of::<RgfxHeapOverHostMemory>() as u32,
                seqno: 0,
            },
            obj_id,
            gpu_address: 0x2_0000_8000,
            region_offset,
            size_bytes,
            ..RgfxHeapOverHostMemory::default()
        };
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, heap(one | 1, blocks, 0x1_0001).as_bytes())
                .unwrap(),
            Ok(())
        );
        let calls = p.call_log().since(mark);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].sel, "newHeapWithDescriptor:");
        assert_eq!(
            calls[0].args[..2],
            [
                Arg::Ptr(region.base() as usize + blocks as usize),
                Arg::U64(0x1_4000)
            ]
        );
        assert_eq!(
            dec.require_heap(one | 1).unwrap().gpu_address(),
            0x2_0000_8000
        );
        // 0x4001 bytes at 0x1c000 into the block take 0x8000, past its end.
        assert_eq!(
            dec.decode(&device, heap(one | 2, blocks + 0x1_c000, 0x4001).as_bytes())
                .unwrap(),
            Err(DecodeError::BadReference)
        );
        let buffer = RgfxBufferOverHostMemory {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
                size: size_of::<RgfxBufferOverHostMemory>() as u32,
                seqno: 0,
            },
            obj_id: one | 3,
            gpu_address: 0x3_0000_0000,
            region_offset: blocks + 0x1_8000,
            length: 0x100,
            options: 0,
            reserved_34: 0,
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        let made = dec.require_buffer(one | 3).unwrap();
        assert_eq!(made.gpu_address(), 0x3_0000_0000);
        assert_eq!(
            made.contents().addr(),
            region.base() as usize + (blocks + 0x1_8000) as usize
        );
    }

    /// An Automatic heap is made a Placement heap, the guest placing its resources itself; a
    /// Placement heap and a Shared heap over host memory keep their type, an Automatic one of
    /// those is a Placement heap too.
    #[test]
    fn automatic_heaps_are_made_placement_heaps() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let blocks = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
        let size = blocks + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(size as usize).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        region.grant(1, blocks, 0x2_0000);
        dec.set_context(Some(1));
        let one = 1u64 << RGFX_CONTEXT_OBJ_ID_SHIFT;
        let heap = |obj_id: u64, heap_type: i32| RgfxHeapCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_CREATE,
                size: size_of::<RgfxHeapCreate>() as u32,
                seqno: 0,
            },
            obj_id,
            gpu_address: 0x2_0000_0000 + (obj_id & 0xff) * 0x10_0000,
            size_bytes: 0x1_0000,
            options: 0,
            heap_type,
        };
        let over = |obj_id: u64, heap_type: i32| RgfxHeapOverHostMemory {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_OVER_HOST_MEMORY,
                size: size_of::<RgfxHeapOverHostMemory>() as u32,
                seqno: 0,
            },
            obj_id,
            gpu_address: 0x3_0000_0000 + (obj_id & 0xff) * 0x10_0000,
            region_offset: blocks + (obj_id & 0xff) * 0x1_0000 - 0x3_0000,
            size_bytes: 0x1_0000,
            heap_type,
            ..RgfxHeapOverHostMemory::default()
        };
        let made_type = |message: &[u8], dec: &mut GraphicsDecoder<FakePlatform>| {
            let mark = p.call_log().mark();
            assert_eq!(dec.decode(&device, message).unwrap(), Ok(()));
            let calls = p.call_log().since(mark);
            let Some(Arg::Val(desc)) = calls[0].args.last() else {
                panic!("no descriptor: {calls:?}");
            };
            let at = desc.find("heap_type: ").unwrap() + "heap_type: ".len();
            desc[at..].split(',').next().unwrap().to_owned()
        };
        assert_eq!(made_type(heap(one | 1, 0).as_bytes(), &mut dec), "1");
        assert_eq!(made_type(heap(one | 2, 1).as_bytes(), &mut dec), "1");
        assert_eq!(made_type(over(one | 3, 0).as_bytes(), &mut dec), "1");
        assert_eq!(made_type(over(one | 4, 1).as_bytes(), &mut dec), "1");
    }

    /// A `QUEUE_CREATE` of queue `obj_id`, with `tail` after it where there is one, its size its
    /// whole.
    fn queue_create(obj_id: u64, tail: Option<RgfxQueueCreateFlags>) -> Vec<u8> {
        let mut bytes = RgfxQueueCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_QUEUE_CREATE,
                size: 0,
                seqno: 0,
            },
            obj_id,
            submit_offset: 0x2_0000,
            complete_offset: 0x3_0000,
            submit_data_size: 0x1_0000,
            complete_data_size: 0x1_0000,
            priority: 0,
            vector: 0,
        }
        .as_bytes()
        .to_vec();
        if let Some(tail) = tail {
            bytes.extend_from_slice(tail.as_bytes());
        }
        let size = bytes.len() as u32;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        bytes
    }

    /// A queue create whose tail holds `RGFX_QUEUE_UNSHARED` makes the platform's unshared queue,
    /// and one without it (no tail, a tail of none, or of other flags) the plain one, each with a
    /// count (`a_queue_create_makes_a_host_queue_of_the_guest_s_count_and_the_host_s_room`),
    /// each stored under its id, and then its surface timeline and its device caches' end event,
    /// the first queue's followed by the caches' transfer queue, unshared, and its event, their
    /// read-back queue, plain, the queue of their long copies' later rounds, unshared, and the
    /// read-back's end event, the caches' queues each of a count no make reaches. A queue the
    /// platform makes nothing of, either way, is refused, and stores and makes nothing more.
    #[test]
    fn an_unshared_queue_create_makes_the_platforms_unshared_queue() {
        use reims_vgpu_graphics::wire::{RGFX_QUEUE_QUIET_SCHEDULED, RGFX_QUEUE_UNSHARED};
        use reims_vgpu_vulkan::core::testkit::impls::device::{
            COUNTED_QUEUE, UNSHARED_QUEUE_WITH_COUNT,
        };

        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(0x1_0000).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        let create = |obj_id: u64, flags: Option<u32>| {
            let tail = flags.map(|flags| RgfxQueueCreateFlags {
                flags,
                max_command_buffer_count: 0,
            });
            queue_create(obj_id, tail)
        };
        // What the decode answers, and the platform calls it made.
        let decode = |dec: &mut GraphicsDecoder<FakePlatform>, bytes: &[u8]| {
            let mark = p.call_log().mark();
            let outcome = dec.decode(&device, bytes).unwrap();
            let calls: Vec<&str> = p.call_log().since(mark).iter().map(|c| c.sel).collect();
            (outcome, calls)
        };
        // A made queue's calls: the queue, its surface timeline and its end event, both shared.
        let made = |queue: &'static str| vec![queue, "newSharedEvent", "newSharedEvent"];
        let plain = made(COUNTED_QUEUE);

        let unshared = Some(RGFX_QUEUE_UNSHARED);
        let mut first = made(UNSHARED_QUEUE_WITH_COUNT);
        first.extend([
            UNSHARED_QUEUE_WITH_COUNT,
            "newEvent",
            COUNTED_QUEUE,
            UNSHARED_QUEUE_WITH_COUNT,
            "newSharedEvent",
        ]);
        assert_eq!(decode(&mut dec, &create(1, unshared)), (Ok(()), first));
        let both = Some(RGFX_QUEUE_UNSHARED | RGFX_QUEUE_QUIET_SCHEDULED);
        assert_eq!(
            decode(&mut dec, &create(2, both)),
            (Ok(()), made(UNSHARED_QUEUE_WITH_COUNT))
        );
        assert_eq!(decode(&mut dec, &create(3, None)), (Ok(()), plain.clone()));
        assert_eq!(
            decode(&mut dec, &create(4, Some(0))),
            (Ok(()), plain.clone())
        );
        let quiet = Some(RGFX_QUEUE_QUIET_SCHEDULED);
        assert_eq!(decode(&mut dec, &create(5, quiet)), (Ok(()), plain));
        for obj_id in 1..=5 {
            assert!(
                matches!(dec.named(obj_id), Some(ObjHandle::CommandQueue(_))),
                "queue {obj_id}"
            );
        }

        // Each call's nil refuses its create, before any event is made.
        p.script().push(UNSHARED_QUEUE_WITH_COUNT, Step::Nil);
        assert_eq!(
            decode(&mut dec, &create(6, unshared)),
            (Err(DecodeError::Refused), vec![UNSHARED_QUEUE_WITH_COUNT])
        );
        p.script().push(COUNTED_QUEUE, Step::Nil);
        assert_eq!(
            decode(&mut dec, &create(7, None)),
            (Err(DecodeError::Refused), vec![COUNTED_QUEUE])
        );
        assert!(dec.named(6).is_none() && dec.named(7).is_none());
    }

    /// A queue create makes the host's queue of the count of command buffers the guest's queue
    /// holds and [`cmdbuf::TAKE_IN_FLIGHT_MAX`] more, for the parts the host cuts its buffers into
    /// (`host_queue_count`): 64 and 48 where its tail carries no count, no tail or one without
    /// `RGFX_QUEUE_COUNT`, as the guest's queue then holds Metal's default of 64; the count and 48
    /// where it carries 8, 64 or 100, plain or unshared; the largest count of 32 bits where the two
    /// pass it. A carried count of 0, which the device refuses before the host is handed it, is
    /// malformed and makes nothing.
    #[test]
    fn a_queue_create_makes_a_host_queue_of_the_guest_s_count_and_the_host_s_room() {
        use reims_vgpu_graphics::wire::RGFX_QUEUE_UNSHARED;
        use reims_vgpu_vulkan::core::testkit::impls::device::{
            COUNTED_QUEUE, UNSHARED_QUEUE_WITH_COUNT,
        };

        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(0x1_0000).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        fn tail(flags: u32, max_command_buffer_count: u32) -> Option<RgfxQueueCreateFlags> {
            Some(RgfxQueueCreateFlags {
                flags,
                max_command_buffer_count,
            })
        }
        let (plain, apart) = (COUNTED_QUEUE, UNSHARED_QUEUE_WITH_COUNT);
        let (counted, unshared) = (RGFX_QUEUE_COUNT, RGFX_QUEUE_UNSHARED);
        let largest = u64::from(u32::MAX);
        let cases = [
            (None, (plain, 112)),
            (tail(0, 0), (plain, 112)),
            (tail(unshared, 100), (apart, 112)),
            (tail(counted, 8), (plain, 56)),
            (tail(counted, 64), (plain, 112)),
            (tail(counted, 100), (plain, 148)),
            (tail(counted | unshared, 8), (apart, 56)),
            (tail(counted, u32::MAX - 47), (plain, largest)),
            (tail(counted, u32::MAX), (plain, largest)),
        ];
        for (obj_id, (carried, queue)) in (1..).zip(cases) {
            let mark = p.call_log().mark();
            assert_eq!(
                dec.decode(&device, &queue_create(obj_id, carried)).unwrap(),
                Ok(()),
                "{carried:?}"
            );
            let calls = p.call_log().since(mark);
            let made = (calls.iter())
                .map(|c| (c.sel, c.args.first().and_then(Arg::as_u64).unwrap_or(0)))
                .find(|&(sel, _)| sel == plain || sel == apart);
            assert_eq!(made, Some(queue), "{carried:?}");
            assert!(
                matches!(dec.named(obj_id), Some(ObjHandle::CommandQueue(_))),
                "queue {obj_id}"
            );
        }

        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &queue_create(100, tail(counted, 0)))
                .unwrap(),
            Err(DecodeError::Malformed)
        );
        assert!(p.call_log().since(mark).is_empty());
        assert!(dec.named(100).is_none());
    }

    /// A sampler create is answered with the sampler's `gpuResourceID`, the id the platform
    /// numbers it by, at the create's seqno, the sampler stored under its id first; a create the
    /// platform makes nothing of is refused with 0 and stores nothing, and a short one is an
    /// invalid argument.
    #[test]
    fn a_sampler_create_answers_the_platforms_id() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(0x1_0000).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        let create = |obj_id, seqno| RgfxSamplerCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SAMPLER_CREATE,
                size: size_of::<RgfxSamplerCreate>() as u32,
                seqno,
            },
            obj_id,
            max_anisotropy: 1,
            flags: 0b101,
            lod_max_clamp_bits: f32::MAX.to_bits(),
            ..RgfxSamplerCreate::default()
        };
        let first = dec
            .sampler_state(&device, create(21, 4).as_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(first.header.r#type, RGFX_EVT_SAMPLER_STATE);
        assert_eq!(first.header.size as usize, size_of::<RgfxSamplerState>());
        assert_eq!((first.header.seqno, first.status), (4, RGFX_STATUS_OK));
        assert_ne!(first.gpu_resource_id, 0);
        assert!(dec.named(21).is_some(), "stored before its answer");
        let second = dec
            .sampler_state(&device, create(22, 5).as_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(second.status, RGFX_STATUS_OK);
        assert_ne!(second.gpu_resource_id, first.gpu_resource_id);
        assert!(dec.named(21).is_some() && dec.named(22).is_some());
        // A create of the same id takes its place.
        dec.end_message();
        let third = dec
            .sampler_state(&device, create(21, 8).as_bytes())
            .unwrap()
            .unwrap();
        let Some(ObjHandle::Sampler(stored)) = dec.named(21) else {
            panic!("no sampler under 21");
        };
        assert_eq!(stored.gpu_resource_id(), third.gpu_resource_id);

        p.script().push("newSamplerStateWithDescriptor:", Step::Nil);
        let refused = dec
            .sampler_state(&device, create(23, 6).as_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                refused.header.seqno,
                refused.status,
                refused.gpu_resource_id
            ),
            (6, RGFX_STATUS_REFUSED, 0)
        );
        assert!(dec.named(23).is_none());
        let short = create(24, 7);
        let short = &short.as_bytes()[..size_of::<RgfxMsgHeader>() + 8];
        let invalid = dec.sampler_state(&device, short).unwrap().unwrap();
        assert_eq!(
            (invalid.header.seqno, invalid.status),
            (7, RGFX_STATUS_INVALID_ARGUMENT)
        );
        assert!(dec.sampler_state(&device, &[0u8; 8]).unwrap().is_none());
    }

    /// A sampler create's extension reaches the platform's sampler: its reduction mode and LOD
    /// bias are the descriptor's, on both the posted and the asked route; a create without the
    /// extension leaves both unset, Metal's defaults.
    #[test]
    fn a_sampler_creates_extension_sets_its_reduction_and_bias() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(0x1_0000).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        let create = |obj_id, size: usize| RgfxSamplerCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SAMPLER_CREATE,
                size: size as u32,
                seqno: 3,
            },
            obj_id,
            min_filter: 1,
            mag_filter: 1,
            mip_filter: 1,
            max_anisotropy: 8,
            flags: 0b001,
            lod_max_clamp_bits: f32::MAX.to_bits(),
            ..RgfxSamplerCreate::default()
        };
        let whole = |obj_id| {
            let mut bytes = create(obj_id, RGFX_SAMPLER_CREATE_EXT_OFFSET as usize + 8)
                .as_bytes()
                .to_vec();
            let ext = RgfxSamplerCreateExt {
                reduction_mode: 1,
                lod_bias_bits: (-1.5f32).to_bits(),
            };
            bytes.extend_from_slice(ext.as_bytes());
            bytes
        };
        let made = |mark| -> SamplerDesc {
            let calls = p.call_log().since(mark);
            let calls: Vec<_> = calls
                .iter()
                .filter(|c| c.sel == "newSamplerStateWithDescriptor:")
                .collect();
            assert_eq!(calls.len(), 1);
            let Some(Arg::Val(logged)) = calls[0].args.first() else {
                panic!("no descriptor in {:?}", calls[0]);
            };
            let expected = |reduction_mode, lod_bias| SamplerDesc {
                min_filter: Some(1),
                mag_filter: Some(1),
                mip_filter: Some(1),
                s_address_mode: Some(0),
                t_address_mode: Some(0),
                r_address_mode: Some(0),
                border_color: Some(0),
                compare_function: Some(0),
                max_anisotropy: Some(8),
                lod_min_clamp: Some(0.0),
                lod_max_clamp: Some(f32::MAX),
                normalized_coordinates: Some(true),
                lod_average: Some(false),
                support_argument_buffers: Some(false),
                reduction_mode,
                lod_bias,
                resource_index: None,
            };
            let with = expected(Some(1), Some(-1.5));
            let without = expected(None, None);
            if *logged == format!("{with:?}") {
                with
            } else {
                assert_eq!(*logged, format!("{without:?}"));
                without
            }
        };

        let mark = p.call_log().mark();
        dec.make_sampler(&device, &whole(31)).unwrap().unwrap();
        let posted = made(mark);
        assert_eq!(
            (posted.reduction_mode, posted.lod_bias),
            (Some(1), Some(-1.5))
        );

        dec.end_message();
        let mark = p.call_log().mark();
        let answer = dec.sampler_state(&device, &whole(32)).unwrap().unwrap();
        assert_eq!(answer.status, RGFX_STATUS_OK);
        let asked = made(mark);
        assert_eq!(
            (asked.reduction_mode, asked.lod_bias),
            (Some(1), Some(-1.5))
        );

        dec.end_message();
        let mark = p.call_log().mark();
        let plain = create(33, size_of::<RgfxSamplerCreate>());
        dec.make_sampler(&device, plain.as_bytes())
            .unwrap()
            .unwrap();
        let bare = made(mark);
        assert_eq!((bare.reduction_mode, bare.lod_bias), (None, None));
    }

    /// A heap texture size query is answered at its seqno with the device's size and alignment
    /// for the shape, and makes nothing; one the device raises at is refused with both 0, and a
    /// query too short for its shape is an invalid argument.
    #[test]
    fn heap_texture_sizes_are_the_devices() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(0x1_0000).unwrap());
        let dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), Arc::clone(&region));
        let query = RgfxHeapTextureSizeAndAlign {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN,
                size: size_of::<RgfxHeapTextureSizeAndAlign>() as u32,
                seqno: 7,
            },
            obj_id: (1u64 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 5,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 100,
                height: 100,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                ..RgfxTextureDescriptor::default()
            },
        };
        let mark = p.call_log().mark();
        let answer = dec
            .heap_texture_size_and_align(&device, query.as_bytes())
            .unwrap();
        // The fake's size: 4 bytes a texel, at its 16 KiB alignment.
        assert_eq!(
            answer,
            RgfxSizeAndAlign {
                header: RgfxMsgHeader {
                    r#type: RGFX_EVT_SIZE_AND_ALIGN,
                    size: size_of::<RgfxSizeAndAlign>() as u32,
                    seqno: 7,
                },
                status: RGFX_STATUS_OK,
                reserved_14: 0,
                size: 0xc000,
                align: 0x4000,
            }
        );
        let calls = p.call_log().since(mark);
        assert!(
            calls
                .iter()
                .any(|c| c.sel == "heapTextureSizeAndAlignWithDescriptor:"),
            "{calls:?}"
        );
        assert!(dec.named(query.obj_id).is_none());

        p.script().push(
            "heapTextureSizeAndAlignWithDescriptor:",
            Step::raise("NSInvalidArgumentException", "x"),
        );
        let refused = dec
            .heap_texture_size_and_align(&device, query.as_bytes())
            .unwrap();
        assert_eq!(
            (
                refused.header.seqno,
                refused.status,
                refused.size,
                refused.align
            ),
            (7, RGFX_STATUS_REFUSED, 0, 0)
        );

        let short = &query.as_bytes()[..size_of::<RgfxMsgHeader>() + 8];
        let invalid = dec.heap_texture_size_and_align(&device, short).unwrap();
        assert_eq!(
            (invalid.header.seqno, invalid.status),
            (7, RGFX_STATUS_INVALID_ARGUMENT)
        );
        assert!(
            dec.heap_texture_size_and_align(&device, &query.as_bytes()[..8])
                .is_none()
        );
    }

    /// A message names what its view sees, through the entries it found last ([`Recent`]): an
    /// object it destroys is named no more, and one it makes again under the same id is the new
    /// one, as are two ids at one slot of the cache. One another thread destroys meanwhile is
    /// still named, as the view sees it, and outlives the message's naming of it; the next
    /// message sees the destroy.
    #[test]
    fn a_message_names_what_its_own_destroys_and_makes_left() {
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        dec.set_context(Some(1));
        let fence = || ObjHandle::Fence(device.new_fence().unwrap().unwrap());
        let event = || ObjHandle::Event(device.new_event(OnFault::Return).unwrap().unwrap());
        let is_fence = |h: Option<&ObjHandle<FakePlatform>>| matches!(h, Some(ObjHandle::Fence(_)));
        let is_event = |h: Option<&ObjHandle<FakePlatform>>| matches!(h, Some(ObjHandle::Event(_)));
        let a = (1 << RGFX_CONTEXT_OBJ_ID_SHIFT) | 5;
        let b = a + RECENT as u64;

        // Found, then found again (from the cache).
        assert_eq!(dec.insert(a, fence()).unwrap(), Ok(()));
        assert!(is_fence(dec.named(a)));
        assert!(is_fence(dec.named(a)));
        // Its own destroy: named no more.
        dec.remove(a);
        assert!(dec.named(a).is_none());
        // Made again under the same id: the new object.
        assert_eq!(dec.insert(a, event()).unwrap(), Ok(()));
        assert!(is_event(dec.named(a)));
        // Another id at the same slot, before and after its make, and the first again.
        assert!(dec.named(b).is_none());
        assert_eq!(dec.insert(b, fence()).unwrap(), Ok(()));
        assert!(is_fence(dec.named(b)));
        assert!(is_event(dec.named(a)));
        assert!(is_fence(dec.named(b)));

        // A destroy on another thread's handle (ring 0's), while this message names `a`: the view
        // still sees it, and keeps it until the message ends.
        let mut ring0 = dec.sender(Some(1), Sinks::default());
        std::thread::scope(|s| {
            s.spawn(move || {
                ring0.remove(a);
                ring0.remove(b);
                ring0.end_message();
            });
        });
        assert!(is_event(dec.named(a)));
        assert!(is_fence(dec.named(b)));
        dec.end_message();
        // The next message sees the destroys (each answer read through, where there is one).
        assert!(!is_event(dec.named(a)) && dec.named(a).is_none());
        assert!(!is_fence(dec.named(b)) && dec.named(b).is_none());
    }

    /// A context's close sets each of its shared events past every value on the CPU, and signals
    /// its plain events past every value with one command buffer of the decoder's own unshared
    /// queue, made at the first close that has plain events and kept: nothing is left to set or
    /// signal them, so a command buffer of the context's waiting on one finishes and lets go of
    /// what it holds. A context with no event calls nothing, and so does a reset after the close;
    /// a reset sets those of the contexts it drops.
    #[test]
    fn a_gone_context_s_events_are_set_past_every_value() {
        use reims_vgpu_vulkan::core::testkit::Call;
        use reims_vgpu_vulkan::core::testkit::impls::device::UNSHARED_QUEUE;

        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        let obj = |context: u64, n: u64| context << RGFX_CONTEXT_OBJ_ID_SHIFT | n;
        let create = |ty: u32, obj_id: u64| {
            RgfxObjectCreate {
                header: RgfxMsgHeader {
                    r#type: ty,
                    size: size_of::<RgfxObjectCreate>() as u32,
                    seqno: 0,
                },
                obj_id,
            }
            .as_bytes()
            .to_vec()
        };
        let event = |obj_id| create(RGFX_CMD_EVENT_CREATE, obj_id);
        let fence = |obj_id| create(RGFX_CMD_FENCE_CREATE, obj_id);
        let shared = |obj_id: u64| {
            RgfxSharedEventCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_SHARED_EVENT_CREATE,
                    size: size_of::<RgfxSharedEventCreate>() as u32,
                    seqno: 0,
                },
                obj_id,
                initial_value: 3,
            }
            .as_bytes()
            .to_vec()
        };
        let made = |dec: &mut GraphicsDecoder<FakePlatform>, context: u32, messages: &[Vec<u8>]| {
            dec.set_context(Some(context));
            for m in messages {
                assert_eq!(dec.decode(&device, m).unwrap(), Ok(()));
            }
            dec.set_context(None);
        };
        let id_of = |dec: &GraphicsDecoder<FakePlatform>, obj_id: u64| match dec.named(obj_id) {
            Some(ObjHandle::Event(e)) => Arg::obj(e).as_obj().unwrap().0,
            Some(ObjHandle::SharedEvent(e)) => Arg::obj(e).as_obj().unwrap().0,
            _ => panic!("{obj_id:#x} is no event"),
        };
        let sets = |calls: &[Call]| -> Vec<(u64, u64)> {
            (calls.iter())
                .filter(|c| c.sel == "setSignaledValue:")
                .map(|c| (c.obj.0, c.args[0].as_u64().unwrap()))
                .collect()
        };
        // In the order the table lets go of them, which is not the order made.
        let signals = |calls: &[Call]| -> Vec<(u64, u64)> {
            let mut signals: Vec<(u64, u64)> = (calls.iter())
                .filter(|c| c.sel == "encodeSignalEvent:value:")
                .map(|c| (c.args[0].as_obj().unwrap().0, c.args[1].as_u64().unwrap()))
                .collect();
            signals.sort_unstable();
            signals
        };
        let release = [
            "setSignaledValue:",
            UNSHARED_QUEUE,
            "commandBuffer",
            "encodeSignalEvent:value:",
            "commit",
        ];
        let releasing = |calls: &[Call]| -> Vec<&'static str> {
            (calls.iter())
                .map(|c| c.sel)
                .filter(|s| release.contains(s))
                .collect()
        };

        // Context 1: two plain events, a shared one and a fence; context 2: a plain event and a
        // shared one; context 3: a fence alone.
        made(
            &mut dec,
            1,
            &[
                event(obj(1, 1)),
                event(obj(1, 2)),
                shared(obj(1, 3)),
                fence(obj(1, 4)),
            ],
        );
        made(&mut dec, 2, &[event(obj(2, 1)), shared(obj(2, 2))]);
        made(&mut dec, 3, &[fence(obj(3, 1))]);
        let (e11, e12) = (id_of(&dec, obj(1, 1)), id_of(&dec, obj(1, 2)));
        let (s13, e21, s22) = (
            id_of(&dec, obj(1, 3)),
            id_of(&dec, obj(2, 1)),
            id_of(&dec, obj(2, 2)),
        );

        // The lookups above hold views of the contexts' tables open, as a walk does: the close
        // sets the events all the same, though the views keep the entries taken out.
        let mark = p.call_log().mark();
        assert_eq!(dec.drop_context(&device, 1), 4);
        let calls = p.call_log().since(mark);
        assert_eq!(sets(&calls), [(s13, u64::MAX)]);
        let mut both = [(e11, u64::MAX), (e12, u64::MAX)];
        both.sort_unstable();
        assert_eq!(signals(&calls), both);
        assert_eq!(
            releasing(&calls),
            [
                "setSignaledValue:",
                UNSHARED_QUEUE,
                "commandBuffer",
                "encodeSignalEvent:value:",
                "encodeSignalEvent:value:",
                "commit",
            ]
        );

        // The queue is made once.
        let mark = p.call_log().mark();
        assert_eq!(dec.drop_context(&device, 2), 2);
        let calls = p.call_log().since(mark);
        assert_eq!(sets(&calls), [(s22, u64::MAX)]);
        assert_eq!(signals(&calls), [(e21, u64::MAX)]);
        assert_eq!(
            releasing(&calls),
            [
                "setSignaledValue:",
                "commandBuffer",
                "encodeSignalEvent:value:",
                "commit",
            ]
        );

        // A context with no event, and a reset after the closes, set nothing.
        let mark = p.call_log().mark();
        assert_eq!(dec.drop_context(&device, 3), 1);
        assert_eq!(dec.reset(&device).1, 0);
        assert!(releasing(&p.call_log().since(mark)).is_empty());

        // A reset drops a context's events as its close does.
        made(&mut dec, 4, &[event(obj(4, 1)), shared(obj(4, 2))]);
        let (e41, s42) = (id_of(&dec, obj(4, 1)), id_of(&dec, obj(4, 2)));
        let mark = p.call_log().mark();
        assert_eq!(dec.reset(&device), (vec![4], 2));
        let calls = p.call_log().since(mark);
        assert_eq!(sets(&calls), [(s42, u64::MAX)]);
        assert_eq!(signals(&calls), [(e41, u64::MAX)]);
    }

    /// A create of each state object calls the platform and holds its handle;
    /// an object destroy drops it; an unknown command and a short message are
    /// reported, not carried out.
    #[test]
    fn creates_and_destroys_the_state_objects() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );

        let obj = |ty: u32, obj_id: u64| RgfxObjectCreate {
            header: RgfxMsgHeader {
                r#type: ty,
                size: size_of::<RgfxObjectCreate>() as u32,
                seqno: 0,
            },
            obj_id,
        };

        // An event, a fence and a shared event, each by its own command.
        assert_eq!(
            dec.decode(&device, obj(RGFX_CMD_EVENT_CREATE, 10).as_bytes())
                .unwrap(),
            Ok(())
        );
        assert_eq!(
            dec.decode(&device, obj(RGFX_CMD_FENCE_CREATE, 11).as_bytes())
                .unwrap(),
            Ok(())
        );
        let shared = RgfxSharedEventCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SHARED_EVENT_CREATE,
                size: size_of::<RgfxSharedEventCreate>() as u32,
                seqno: 0,
            },
            obj_id: 12,
            initial_value: 0,
        };
        assert_eq!(dec.decode(&device, shared.as_bytes()).unwrap(), Ok(()));

        // A command queue and its ring placement.
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_QUEUE_CREATE,
                size: size_of::<RgfxQueueCreate>() as u32,
                seqno: 0,
            },
            obj_id: 13,
            submit_offset: 0x2_0000,
            complete_offset: 0x3_0000,
            submit_data_size: 0x1_0000,
            complete_data_size: 0x1_0000,
            priority: 1,
            vector: 1,
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));

        // A library from its AIR bytes, which follow the header.
        let air = [1u8, 2, 3, 4, 5, 6];
        let mut lib_msg = RgfxLibraryCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_LIBRARY_CREATE,
                size: (RGFX_LIBRARY_BYTES_OFFSET as usize + air.len()).next_multiple_of(8) as u32,
                seqno: 0,
            },
            obj_id: 14,
            byte_length: air.len() as u64,
            ..RgfxLibraryCreate::default()
        }
        .as_bytes()
        .to_vec();
        lib_msg.extend_from_slice(&air);
        assert_eq!(dec.decode(&device, &lib_msg).unwrap(), Ok(()));

        // A sampler and a depth/stencil state, each from a full descriptor.
        let sampler = RgfxSamplerCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SAMPLER_CREATE,
                size: size_of::<RgfxSamplerCreate>() as u32,
                seqno: 0,
            },
            obj_id: 15,
            max_anisotropy: 1,
            flags: 0b101,
            lod_max_clamp_bits: f32::MAX.to_bits(),
            ..RgfxSamplerCreate::default()
        };
        assert_eq!(dec.decode(&device, sampler.as_bytes()).unwrap(), Ok(()));
        let ds = RgfxDepthStencilCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_DEPTH_STENCIL_CREATE,
                size: size_of::<RgfxDepthStencilCreate>() as u32,
                seqno: 0,
            },
            obj_id: 16,
            depth_compare: 1,
            depth_write_enabled: 1,
            front: RgfxStencilDescriptor {
                read_mask: 0xff,
                write_mask: 0xff,
                ..RgfxStencilDescriptor::default()
            },
            back: RgfxStencilDescriptor::default(),
        };
        assert_eq!(dec.decode(&device, ds.as_bytes()).unwrap(), Ok(()));

        // A device-placed buffer at a guest-picked GPU address.
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: 17,
            gpu_address: 0x4_0000,
            length: 65536,
            options: 0,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));

        // The kext gives this context (0) the chunk of resource ids 65 to 128.
        let grant = RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context: 0,
            chunk: 1,
        };
        assert_eq!(dec.decode(&device, grant.as_bytes()).unwrap(), Ok(()));

        // A device-placed render-target texture of a non-default shape, with its
        // resource id pinned and the identity swizzle.
        let texture = RgfxTextureCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_CREATE,
                size: size_of::<RgfxTextureCreate>() as u32,
                seqno: 0,
            },
            obj_id: 18,
            gpu_address: 0x5_0000,
            resource_id: 0x42,
            heap_obj_id: 0,
            heap_offset: 0,
            desc: RgfxTextureDescriptor {
                pixel_format: 80, // BGRA8Unorm
                texture_type: 2,  // 2D
                width: 1920,
                height: 1200,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 4, // RenderTarget
                options: 0,
                swizzle: 0x0504_0302, // identity (red lowest)
                reserved_2c: 0,
            },
        };
        assert_eq!(dec.decode(&device, texture.as_bytes()).unwrap(), Ok(()));

        // A texture over the buffer just made, read from an offset.
        let tex_from_buf = RgfxTextureFromBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_BUFFER,
                size: size_of::<RgfxTextureFromBuffer>() as u32,
                seqno: 0,
            },
            obj_id: 19,
            resource_id: 0x43,
            buffer_obj_id: 17,
            offset: 0,
            bytes_per_row: 64 * 4,
            // Inside the buffer's 64 KiB, as the Vulkan platform takes one.
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 64,
                height: 32,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1, // ShaderRead
                options: 0,
                swizzle: 0x0504_0302,
                reserved_2c: 0,
            },
        };
        assert_eq!(
            dec.decode(&device, tex_from_buf.as_bytes()).unwrap(),
            Ok(())
        );

        // A texture over a buffer the host never made is a bad reference, not a
        // refusal, and makes no object.
        let bad = RgfxTextureFromBuffer {
            obj_id: 20,
            buffer_obj_id: 999,
            ..tex_from_buf
        };
        assert_eq!(
            dec.decode(&device, bad.as_bytes()).unwrap(),
            Err(DecodeError::BadReference)
        );

        // A device-placed placement heap at a guest-picked address.
        let heap = RgfxHeapCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_CREATE,
                size: size_of::<RgfxHeapCreate>() as u32,
                seqno: 0,
            },
            obj_id: 21,
            gpu_address: 0x6_0000,
            size_bytes: 1 << 20,
            options: 0,
            heap_type: 1, // Placement
        };
        assert_eq!(dec.decode(&device, heap.as_bytes()).unwrap(), Ok(()));

        // A heap-placed texture at an offset in the heap just made.
        let heap_tex = RgfxTextureCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_CREATE,
                size: size_of::<RgfxTextureCreate>() as u32,
                seqno: 0,
            },
            obj_id: 22,
            gpu_address: 0,
            resource_id: 0x44,
            heap_obj_id: 21,
            heap_offset: 0,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 256,
                height: 256,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1,
                options: 0,
                swizzle: 0x0504_0302,
                reserved_2c: 0,
            },
        };
        assert_eq!(dec.decode(&device, heap_tex.as_bytes()).unwrap(), Ok(()));

        // A buffer at an offset in the same heap.
        let heap_buf = RgfxBufferAtOffset {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_AT_OFFSET,
                size: size_of::<RgfxBufferAtOffset>() as u32,
                seqno: 0,
            },
            obj_id: 23,
            heap_obj_id: 21,
            offset: 0x1_0000,
            length: 4096,
            options: 0,
            reserved_34: 0,
        };
        assert_eq!(dec.decode(&device, heap_buf.as_bytes()).unwrap(), Ok(()));

        assert_eq!(dec.object_count(), 13);
        let log = p.call_log();
        // The guest's event, and the caches' transfer event, made with the queue.
        assert_eq!(log.calls_to("newEvent").len(), 2);
        assert_eq!(log.calls_to("newFence").len(), 1);
        // The guest's shared event, the queue's surface timeline, and its device caches' end
        // event and their read-back queue's, made with the queue.
        assert_eq!(log.calls_to("newSharedEvent").len(), 4);
        // The guest's queue and the caches' read-back queue, made with it, each of its count.
        let counted = reims_vgpu_vulkan::core::testkit::impls::device::COUNTED_QUEUE;
        assert_eq!(log.calls_to(counted).len(), 2);
        assert_eq!(log.calls_to("newCommandQueue").len(), 0);
        assert_eq!(log.calls_to("newLibraryWithData:error:").len(), 1);
        assert_eq!(log.calls_to("newSamplerStateWithDescriptor:").len(), 1);
        assert_eq!(log.calls_to("newDepthStencilStateWithDescriptor:").len(), 1);
        assert_eq!(log.calls_to("newBufferWithDescriptor:").len(), 1);
        assert_eq!(log.calls_to("newTextureWithDescriptor:").len(), 1);
        assert_eq!(
            log.calls_to("newTextureWithDescriptor:offset:bytesPerRow:")
                .len(),
            1
        );
        assert_eq!(log.calls_to("newHeapWithDescriptor:").len(), 1);
        assert_eq!(log.calls_to("newTextureWithDescriptor:offset:").len(), 1);
        assert_eq!(log.calls_to("newBufferWithLength:options:offset:").len(), 1);

        // Destroying the event drops its handle; the others stay.
        let destroy = RgfxObjectDestroy {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_OBJECT_DESTROY,
                size: size_of::<RgfxObjectDestroy>() as u32,
                seqno: 0,
            },
            obj_id: 10,
        };
        assert_eq!(dec.decode(&device, destroy.as_bytes()).unwrap(), Ok(()));
        assert_eq!(dec.object_count(), 12);
        // Destroying an id the host never made is not an error.
        assert_eq!(dec.decode(&device, destroy.as_bytes()).unwrap(), Ok(()));

        // An unknown command and a short message are reported.
        let unknown = RgfxMsgHeader {
            r#type: 0xffff,
            size: 16,
            seqno: 0,
        };
        assert_eq!(
            dec.decode(&device, unknown.as_bytes()).unwrap(),
            Err(DecodeError::UnknownCommand)
        );
        assert_eq!(
            dec.decode(&device, &[0u8; 4]).unwrap(),
            Err(DecodeError::Malformed)
        );

        // A texture over IOSurface 0x77's plane 0, in the guest's copy of it in
        // the buffer above: the host names it by the surface's id until its
        // destroy. A later plane-1 texture of the surface leaves the name alone.
        let tex_from_surface = RgfxTextureFromIOSurface {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                size: size_of::<RgfxTextureFromIOSurface>() as u32,
                seqno: 0,
            },
            obj_id: 30,
            resource_id: 0x45,
            buffer_obj_id: 17,
            offset: 0,
            bytes_per_row: 64 * 4,
            iosurface_id: 0x77,
            plane: 0,
            desc: RgfxTextureDescriptor {
                width: 64,
                height: 64,
                usage: 5, // ShaderRead | RenderTarget
                ..tex_from_buf.desc
            },
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        };
        assert!(dec.surface_texture(0x77).is_none());
        assert_eq!(
            dec.decode(&device, tex_from_surface.as_bytes()).unwrap(),
            Ok(())
        );
        assert!(dec.surface_texture(0x77).is_some());
        let plane1 = RgfxTextureFromIOSurface {
            obj_id: 31,
            plane: 1,
            ..tex_from_surface
        };
        assert_eq!(dec.decode(&device, plane1.as_bytes()).unwrap(), Ok(()));
        let destroy_plane1 = RgfxObjectDestroy {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_OBJECT_DESTROY,
                size: size_of::<RgfxObjectDestroy>() as u32,
                seqno: 0,
            },
            obj_id: 31,
        };
        assert_eq!(
            dec.decode(&device, destroy_plane1.as_bytes()).unwrap(),
            Ok(())
        );
        assert!(dec.surface_texture(0x77).is_some());
        // Another texture over the surface (another process's, say) is the one shown. A
        // present holds its own reference: its destroy leaves that reference drawable, and
        // the surface named by the older texture until that one goes too.
        let first = format!("{:?}", dec.surface_texture(0x77).unwrap());
        let second = RgfxTextureFromIOSurface {
            obj_id: 33,
            ..tex_from_surface
        };
        assert_eq!(dec.decode(&device, second.as_bytes()).unwrap(), Ok(()));
        let shown = dec.surface_texture(0x77).unwrap();
        assert_ne!(format!("{shown:?}"), first);
        let destroy_second = RgfxObjectDestroy {
            obj_id: 33,
            ..destroy_plane1
        };
        assert_eq!(
            dec.decode(&device, destroy_second.as_bytes()).unwrap(),
            Ok(())
        );
        assert_eq!(format!("{:?}", dec.surface_texture(0x77).unwrap()), first);
        assert_eq!(
            reims_vgpu_vulkan::core::platform::resource::Texture::width(&shown),
            64
        );
        drop(shown);
        let destroy_surface = RgfxObjectDestroy {
            obj_id: 30,
            ..destroy_plane1
        };
        assert_eq!(
            dec.decode(&device, destroy_surface.as_bytes()).unwrap(),
            Ok(())
        );
        assert!(dec.surface_texture(0x77).is_none());
        // An id made again over another surface names only that one.
        let again = RgfxTextureFromIOSurface {
            obj_id: 34,
            ..tex_from_surface
        };
        assert_eq!(dec.decode(&device, again.as_bytes()).unwrap(), Ok(()));
        let moved = RgfxTextureFromIOSurface {
            obj_id: 34,
            iosurface_id: 0x78,
            ..tex_from_surface
        };
        assert_eq!(dec.decode(&device, moved.as_bytes()).unwrap(), Ok(()));
        assert!(dec.surface_texture(0x77).is_none());
        assert!(dec.surface_texture(0x78).is_some());
        let destroy_moved = RgfxObjectDestroy {
            obj_id: 34,
            ..destroy_plane1
        };
        assert_eq!(
            dec.decode(&device, destroy_moved.as_bytes()).unwrap(),
            Ok(())
        );
        assert!(dec.surface_texture(0x78).is_none());
        // Over a buffer the host never made: a bad reference, and no name.
        let bad_surface = RgfxTextureFromIOSurface {
            obj_id: 32,
            buffer_obj_id: 999,
            ..tex_from_surface
        };
        assert_eq!(
            dec.decode(&device, bad_surface.as_bytes()).unwrap(),
            Err(DecodeError::BadReference)
        );
        assert!(dec.surface_texture(0x77).is_none());
    }

    /// A texture create is carried out only where its resource id lies in a chunk its own
    /// context holds (`RESOURCE_ID_CHUNK`, until the context's close). An id of 0, one at or
    /// past the limit, one in no context's chunk and one in another context's are refused
    /// before any platform call, so none reaches the platform's own limit, and the decoder goes
    /// on.
    #[test]
    fn refuses_texture_ids_outside_the_context_chunks() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(Region::new(0x10000).unwrap()),
        );
        let obj = |context: u64, n: u64| (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let grant = |context: u32, chunk: u32| RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context,
            chunk,
        };
        let desc = RgfxTextureDescriptor {
            pixel_format: 80,
            texture_type: 2,
            width: 64,
            height: 64,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage: 5,
            ..RgfxTextureDescriptor::default()
        };
        let texture = |obj_id: u64, resource_id: u64| RgfxTextureCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_CREATE,
                size: size_of::<RgfxTextureCreate>() as u32,
                seqno: 0,
            },
            obj_id,
            resource_id,
            desc,
            ..RgfxTextureCreate::default()
        };
        let made = |dec: &mut GraphicsDecoder<FakePlatform>, obj_id: u64, resource_id: u64| {
            dec.decode(&device, texture(obj_id, resource_id).as_bytes())
                .unwrap()
        };

        // Context 1 holds chunk 0 (ids 1 to 64), and context 2 the last chunk (ids 16257 to
        // 16320). A chunk past the pool is no chunk.
        assert_eq!(dec.decode(&device, grant(1, 0).as_bytes()).unwrap(), Ok(()));
        assert_eq!(
            dec.decode(&device, grant(2, RGFX_RESOURCE_ID_CHUNKS - 1).as_bytes())
                .unwrap(),
            Ok(())
        );
        assert_eq!(
            dec.decode(&device, grant(1, RGFX_RESOURCE_ID_CHUNKS).as_bytes())
                .unwrap(),
            Err(DecodeError::BadResourceId)
        );

        // Each context's ids, at both ends of its chunk.
        assert_eq!(made(&mut dec, obj(1, 1), 1), Ok(()));
        assert_eq!(made(&mut dec, obj(1, 2), 64), Ok(()));
        assert_eq!(made(&mut dec, obj(2, 1), 16257), Ok(()));
        assert_eq!(made(&mut dec, obj(2, 2), 16320), Ok(()));

        // 0; the next chunk's first id, which no context holds; another context's ids; the ids
        // past the last chunk, below the limit; the limit; and far past it.
        for (obj_id, id) in [
            (obj(1, 3), 0),
            (obj(1, 4), 65),
            (obj(1, 5), 16257),
            (obj(2, 3), 1),
            (obj(2, 4), 16321),
            (obj(2, 5), RGFX_RESOURCE_ID_LIMIT),
            (obj(2, 6), 1 << 20),
            (obj(1, 6), u64::MAX),
        ] {
            assert_eq!(
                made(&mut dec, obj_id, id),
                Err(DecodeError::BadResourceId),
                "id {id}"
            );
        }

        // A texture over a buffer and one over an IOSurface are checked the same way, and a
        // refused surface texture leaves the surface unnamed.
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: obj(1, 10),
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        let from_buffer = |obj_id: u64, resource_id: u64| RgfxTextureFromBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_BUFFER,
                size: size_of::<RgfxTextureFromBuffer>() as u32,
                seqno: 0,
            },
            obj_id,
            resource_id,
            buffer_obj_id: obj(1, 10),
            offset: 0,
            bytes_per_row: 64 * 4,
            desc,
        };
        assert_eq!(
            dec.decode(&device, from_buffer(obj(1, 11), 70).as_bytes())
                .unwrap(),
            Err(DecodeError::BadResourceId)
        );
        assert_eq!(
            dec.decode(&device, from_buffer(obj(1, 11), 3).as_bytes())
                .unwrap(),
            Ok(())
        );
        let from_surface = RgfxTextureFromIOSurface {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                size: size_of::<RgfxTextureFromIOSurface>() as u32,
                seqno: 0,
            },
            obj_id: obj(1, 12),
            resource_id: 16300,
            buffer_obj_id: obj(1, 10),
            offset: 0,
            bytes_per_row: 64 * 4,
            iosurface_id: 0x55,
            plane: 0,
            desc,
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        };
        assert_eq!(
            dec.decode(&device, from_surface.as_bytes()).unwrap(),
            Err(DecodeError::BadResourceId)
        );
        assert!(dec.surface_texture(0x55).is_none());

        // Only the textures in their contexts' chunks reached the platform.
        let log = p.call_log();
        assert_eq!(log.calls_to("newTextureWithDescriptor:").len(), 4);
        assert_eq!(
            log.calls_to("newTextureWithDescriptor:offset:bytesPerRow:")
                .len(),
            1
        );

        // Context 1's chunk goes at its close: its ids are refused to the next context until
        // the kext gives it the chunk. Context 2's stays.
        dec.drop_context(&device, 1);
        assert_eq!(
            made(&mut dec, obj(3, 1), 5),
            Err(DecodeError::BadResourceId)
        );
        assert_eq!(dec.decode(&device, grant(3, 0).as_bytes()).unwrap(), Ok(()));
        assert_eq!(made(&mut dec, obj(3, 1), 5), Ok(()));
        assert_eq!(made(&mut dec, obj(2, 7), 16319), Ok(()));
    }

    /// A `RESOURCE_ID_SMALL_CHUNK` gives its context the 16 ids of its small chunk, from the
    /// same pool as `RESOURCE_ID_CHUNK`'s 64: chunk `k` is small chunks `4k` to `4k + 3`, and a
    /// grant of either kind gives the ids it names to its context, and no others. A small chunk
    /// past the pool is none, and a context's small chunks go at its close as its chunks do. A
    /// type past it is unknown, as `RESOURCE_ID_SMALL_CHUNK` is to a host from before
    /// [`RGFX_FEATURE_SMALL_ID_CHUNKS`] (read from 8ecfc5abb's `decode`: no arm takes it), which
    /// the kext posts it to only where the host offers the feature
    /// (`guest/kext/tests/id_chunks_test.cpp`).
    #[test]
    fn a_small_chunk_holds_sixteen_ids_of_the_one_pool() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(Region::new(0x10000).unwrap()),
        );
        let obj = |context: u64, n: u64| (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let grant = |r#type: u32, context: u32, chunk: u32| RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context,
            chunk,
        };
        let small =
            |context: u32, chunk: u32| grant(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK, context, chunk);
        let texture = |obj_id: u64, resource_id: u64| RgfxTextureCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_CREATE,
                size: size_of::<RgfxTextureCreate>() as u32,
                seqno: 0,
            },
            obj_id,
            resource_id,
            desc: RgfxTextureDescriptor {
                pixel_format: 80,
                texture_type: 2,
                width: 16,
                height: 16,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 5,
                ..RgfxTextureDescriptor::default()
            },
            ..RgfxTextureCreate::default()
        };
        let mut n = 0;
        let mut made = |dec: &mut GraphicsDecoder<FakePlatform>, context: u64, resource_id: u64| {
            n += 1;
            dec.decode(&device, texture(obj(context, n), resource_id).as_bytes())
                .unwrap()
        };

        // Context 1 holds small chunk 5, ids 81 to 96, and none either side.
        assert_eq!(dec.decode(&device, small(1, 5).as_bytes()).unwrap(), Ok(()));
        assert_eq!(made(&mut dec, 1, 81), Ok(()));
        assert_eq!(made(&mut dec, 1, 96), Ok(()));
        for id in [80, 97] {
            assert_eq!(
                made(&mut dec, 1, id),
                Err(DecodeError::BadResourceId),
                "id {id}"
            );
        }
        // Context 2 holds chunk 2, ids 129 to 192: small chunks 8 to 11.
        let chunk = grant(RGFX_CMD_RESOURCE_ID_CHUNK, 2, 2);
        assert_eq!(dec.decode(&device, chunk.as_bytes()).unwrap(), Ok(()));
        assert_eq!(made(&mut dec, 2, 129), Ok(()));
        assert_eq!(made(&mut dec, 2, 192), Ok(()));
        assert_eq!(made(&mut dec, 1, 130), Err(DecodeError::BadResourceId));
        assert_eq!(made(&mut dec, 2, 96), Err(DecodeError::BadResourceId));
        // Context 3 holds the last small chunk, ids 16305 to 16320; one past it is none.
        let last = RGFX_RESOURCE_ID_SMALL_CHUNKS - 1;
        assert_eq!(
            dec.decode(&device, small(3, last).as_bytes()).unwrap(),
            Ok(())
        );
        assert_eq!(made(&mut dec, 3, 16305), Ok(()));
        assert_eq!(made(&mut dec, 3, 16320), Ok(()));
        assert_eq!(made(&mut dec, 3, 16321), Err(DecodeError::BadResourceId));
        assert_eq!(
            dec.decode(&device, small(3, last + 1).as_bytes()).unwrap(),
            Err(DecodeError::BadResourceId)
        );
        assert_eq!(
            dec.decode(&device, small(3, u32::MAX).as_bytes()).unwrap(),
            Err(DecodeError::BadResourceId)
        );
        // A small chunk of chunk 2's goes to context 4, as the kext gives it once context 2's
        // close is answered; context 2 keeps the other three.
        assert_eq!(dec.decode(&device, small(4, 9).as_bytes()).unwrap(), Ok(()));
        assert_eq!(made(&mut dec, 4, 145), Ok(()));
        assert_eq!(made(&mut dec, 2, 160), Err(DecodeError::BadResourceId));
        assert_eq!(made(&mut dec, 2, 161), Ok(()));
        // Context 1's small chunk goes at its close.
        dec.drop_context(&device, 1);
        assert_eq!(made(&mut dec, 5, 82), Err(DecodeError::BadResourceId));
        assert_eq!(dec.decode(&device, small(5, 5).as_bytes()).unwrap(), Ok(()));
        assert_eq!(made(&mut dec, 5, 82), Ok(()));

        // A grant one byte short, and a type past it, which the decoder does not know.
        let whole = small(6, 0);
        let short = &whole.as_bytes()[..size_of::<RgfxResourceIdChunk>() - 1];
        assert_eq!(
            dec.decode(&device, short).unwrap(),
            Err(DecodeError::Malformed)
        );
        let unknown = grant(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK + 1, 6, 0);
        assert_eq!(
            dec.decode(&device, unknown.as_bytes()).unwrap(),
            Err(DecodeError::UnknownCommand)
        );
        assert_eq!(made(&mut dec, 6, 1), Err(DecodeError::BadResourceId));
    }

    /// The objects table's order, which a context's objects drop in at its close, is a function
    /// of their ids and the history of creates and destroys, the same in every run: its hasher
    /// is fixed. Two decoders that made the same buffers hold them in one order.
    #[test]
    fn a_contexts_objects_drop_in_the_same_order_every_run() {
        let order = || {
            let p = Arc::new(FakePlatform::new());
            let device = p.device();
            let mut dec = GraphicsDecoder::<FakePlatform>::new(
                Arc::clone(&p),
                Arc::new(Region::new(0x10000).unwrap()),
            );
            for n in 1..=64 {
                let buffer = RgfxBufferCreate {
                    header: RgfxMsgHeader {
                        r#type: RGFX_CMD_BUFFER_CREATE,
                        size: size_of::<RgfxBufferCreate>() as u32,
                        seqno: 0,
                    },
                    obj_id: (1 << RGFX_CONTEXT_OBJ_ID_SHIFT) | n,
                    length: 64,
                    ..RgfxBufferCreate::default()
                };
                assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
            }
            dec.object_ids()
        };
        let first = order();
        assert_eq!(first.len(), 64);
        assert_eq!(first, order());
    }

    /// A texture over a buffer the platform makes none of (Metal's nil, which names no reason) is
    /// refused with a warning naming every argument of its create: the descriptor, the offset and
    /// rows, the buffer and its length, a linear texture's bytes between slices and an IOSurface
    /// texture's surface and plane. A texture made logs nothing.
    #[test]
    fn a_refused_texture_over_a_buffer_logs_its_arguments() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(Region::new(0x10000).unwrap()),
        );
        let obj = |n: u64| (1 << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let grant = RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context: 1,
            chunk: 0,
        };
        assert_eq!(dec.decode(&device, grant.as_bytes()).unwrap(), Ok(()));
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: obj(10),
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        let desc = RgfxTextureDescriptor {
            pixel_format: 80,
            texture_type: 2,
            width: 64,
            height: 48,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage: 5,
            options: 0x10,
            swizzle: 0x0504_0302,
            ..RgfxTextureDescriptor::default()
        };
        let from_buffer = RgfxTextureFromBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_BUFFER,
                size: size_of::<RgfxTextureFromBuffer>() as u32,
                seqno: 0,
            },
            obj_id: obj(11),
            resource_id: 1,
            buffer_obj_id: obj(10),
            offset: 256,
            bytes_per_row: 512,
            desc,
        };
        let linear = RgfxLinearTextureFromBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER,
                size: size_of::<RgfxLinearTextureFromBuffer>() as u32,
                seqno: 0,
            },
            obj_id: obj(12),
            resource_id: 2,
            buffer_obj_id: obj(10),
            offset: 0,
            bytes_per_row: 256,
            bytes_per_image: 12288,
            desc,
        };
        let from_surface = RgfxTextureFromIOSurface {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                size: size_of::<RgfxTextureFromIOSurface>() as u32,
                seqno: 0,
            },
            obj_id: obj(13),
            resource_id: 3,
            buffer_obj_id: obj(10),
            offset: 0,
            bytes_per_row: 256,
            iosurface_id: 0x2b,
            plane: 1,
            desc,
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        };
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let script = p.script();
        script.push("newTextureWithDescriptor:offset:bytesPerRow:", Step::Nil);
        script.push(
            "newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:",
            Step::Nil,
        );
        script.push("newTextureWithDescriptor:iosurface:plane:", Step::Nil);
        for message in [
            from_buffer.as_bytes(),
            linear.as_bytes(),
            from_surface.as_bytes(),
        ] {
            assert_eq!(
                dec.decode(&device, message).unwrap(),
                Err(DecodeError::Refused)
            );
        }
        assert!(dec.surface_texture(0x2b).is_none());
        let shape = "pixel format 80, type 2, 64 x 48 x 1, 1 levels, array length 1, 1 samples, \
                     usage 0x5, resource options 0x10, swizzle 0x05040302";
        let warned = |object: u64, rest: &str| {
            (
                log::Level::Warn,
                "reims_vgpu::graphics".to_owned(),
                format!(
                    "a texture (object {:#x}) over buffer {:#x} of 65536 bytes was refused: \
                     {shape}, {rest}",
                    obj(object),
                    obj(10)
                ),
            )
        };
        // The logger is the process's: only this test's refusals, not another test's warnings.
        let lines: Vec<_> = logs
            .take()
            .into_iter()
            .filter(|(level, _, line)| *level == log::Level::Warn && line.contains(shape))
            .collect();
        assert_eq!(
            lines,
            [
                warned(11, "at offset 256, 512 bytes a row"),
                warned(12, "at offset 0, 256 bytes a row, 12288 bytes an image"),
                warned(13, "at offset 0, 256 bytes a row, IOSurface 0x2b plane 1"),
            ]
        );

        // Made, each logs nothing.
        for message in [
            RgfxTextureFromBuffer {
                obj_id: obj(14),
                ..from_buffer
            }
            .as_bytes(),
            RgfxTextureFromIOSurface {
                obj_id: obj(15),
                ..from_surface
            }
            .as_bytes(),
        ] {
            assert_eq!(dec.decode(&device, message).unwrap(), Ok(()));
        }
        assert!(
            logs.take()
                .iter()
                .all(|(level, _, line)| *level != log::Level::Warn || !line.contains(shape))
        );
    }

    /// A `TEXTURE_FROM_IOSURFACE` carries the surface's facts after its struct where its size
    /// covers them, and none at the struct's size, as before them; a size between the two, or a
    /// message shorter than its size, is malformed and reaches no platform call. A refused
    /// texture's warning names the facts it carried.
    #[test]
    fn a_surface_texture_reads_its_facts_by_the_message_size() {
        use reims_vgpu_graphics::wire::{
            RGFX_SURFACE_FACTS_OFFSET, RGFX_YCBCR_MATRIX_ITU_R_2020, RgfxSurfaceFacts,
        };
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(Region::new(0x10000).unwrap()),
        );
        let obj = |n: u64| (1 << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let grant = RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context: 1,
            chunk: 0,
        };
        assert_eq!(dec.decode(&device, grant.as_bytes()).unwrap(), Ok(()));
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: obj(10),
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        let facts = RgfxSurfaceFacts {
            surface_pixel_format: 0x7834_3230, // 'x420'
            plane_count: 2,
            width: 64,
            height: 48,
            chroma_offset: 16384,
            chroma_bytes_per_row: 256,
            ycbcr_matrix: RGFX_YCBCR_MATRIX_ITU_R_2020,
            reserved_24: 0,
        };
        // A texture over plane 0 of the copy, its message `size` bytes: the struct, then the
        // facts, cut to `len` bytes.
        let message = |n: u64, size: usize, len: usize| {
            let m = RgfxTextureFromIOSurface {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                    size: size as u32,
                    seqno: 0,
                },
                obj_id: obj(n),
                resource_id: n,
                buffer_obj_id: obj(10),
                offset: 0,
                bytes_per_row: 256,
                iosurface_id: 0x2c,
                plane: 0,
                desc: RgfxTextureDescriptor {
                    pixel_format: 505,
                    texture_type: 2,
                    width: 64,
                    height: 48,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 1,
                    ..RgfxTextureDescriptor::default()
                },
                writers_offset: RGFX_SURFACE_NO_WRITERS,
            };
            let mut bytes = m.as_bytes().to_vec();
            bytes.extend_from_slice(facts.as_bytes());
            bytes.truncate(len);
            bytes
        };
        let start = RGFX_SURFACE_FACTS_OFFSET as usize;
        let whole = start + size_of::<RgfxSurfaceFacts>();
        let made = || {
            p.call_log()
                .calls_to("newTextureWithDescriptor:iosurface:plane:")
                .len()
        };

        // With the facts, and without them (the struct's size, its trailing bytes ignored).
        for (n, size) in [(11, whole), (12, start)] {
            assert_eq!(
                dec.decode(&device, &message(n, size, whole)).unwrap(),
                Ok(()),
                "size {size}"
            );
        }
        assert_eq!(made(), 2);

        // A size between the two, and a size that covers the facts on a message without them.
        for (n, size, len) in [(13, start + 8, whole), (14, whole, start)] {
            assert_eq!(
                dec.decode(&device, &message(n, size, len)).unwrap(),
                Err(DecodeError::Malformed),
                "size {size}, {len} bytes"
            );
        }
        assert_eq!(made(), 2, "no platform call for a malformed message");

        // A refused texture's warning names the facts.
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        p.script()
            .push("newTextureWithDescriptor:iosurface:plane:", Step::Nil);
        assert_eq!(
            dec.decode(&device, &message(15, whole, whole)).unwrap(),
            Err(DecodeError::Refused)
        );
        // The logger is the process's: only this test's surface's warnings.
        let warned: Vec<_> = logs
            .take()
            .into_iter()
            .filter(|(level, _, line)| {
                *level == log::Level::Warn && line.contains("IOSurface 0x2c")
            })
            .map(|(.., line)| line)
            .collect();
        assert_eq!(warned.len(), 1, "{warned:?}");
        assert!(
            warned[0].ends_with(
                ", at offset 0, 256 bytes a row, IOSurface 0x2c plane 0 (pixel format 'x420', 2 \
                 planes, 64 x 48, plane 1 at offset 16384, 256 bytes a row, YCbCr matrix 3)"
            ),
            "{}",
            warned[0]
        );
    }

    /// Every `TEXTURE_FROM_IOSURFACE` is made by the platform's IOSurface creator over its buffer
    /// (`newTextureWithDescriptor:iosurface:plane:` on the buffer), never by the buffer's own
    /// creator: the plane's index, offset and rows, whether the surface has planes, and the facts
    /// the message carried reach it, each wire matrix as its value. A message of the struct alone
    /// reaches it as before the facts: of a surface without planes, with no facts. A matrix the
    /// wire names no value for is malformed, and reaches no platform call.
    #[test]
    fn a_surface_texture_s_facts_reach_the_platform() {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_FACTS_OFFSET, RgfxSurfaceFacts};
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(Region::new(0x10000).unwrap()),
        );
        let obj = |n: u64| (1 << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let grant = RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context: 1,
            chunk: 0,
        };
        assert_eq!(dec.decode(&device, grant.as_bytes()).unwrap(), Ok(()));
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: obj(10),
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        // An 'x420' surface of 64 x 48, plane 1 at 16384 with rows of 256 bytes, as the bundle
        // lays its copy out.
        let facts = |ycbcr_matrix: u32| RgfxSurfaceFacts {
            surface_pixel_format: 0x7834_3230,
            plane_count: 2,
            width: 64,
            height: 48,
            chroma_offset: 16384,
            chroma_bytes_per_row: 256,
            ycbcr_matrix,
            reserved_24: 0,
        };
        // A 505 texture over plane `plane` of the copy, at `offset`, carrying `facts` where given.
        let message = |n: u64, plane: u32, offset: u64, facts: Option<RgfxSurfaceFacts>| {
            let size = RGFX_SURFACE_FACTS_OFFSET as usize
                + facts.map_or(0, |_| size_of::<RgfxSurfaceFacts>());
            let m = RgfxTextureFromIOSurface {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                    size: size as u32,
                    seqno: 0,
                },
                obj_id: obj(n),
                resource_id: n,
                buffer_obj_id: obj(10),
                offset,
                bytes_per_row: 256,
                iosurface_id: 0x2d,
                plane,
                desc: RgfxTextureDescriptor {
                    pixel_format: 505,
                    texture_type: 2,
                    width: 64,
                    height: 48,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 1,
                    ..RgfxTextureDescriptor::default()
                },
                writers_offset: RGFX_SURFACE_NO_WRITERS,
            };
            let mut bytes = m.as_bytes().to_vec();
            if let Some(facts) = facts {
                bytes.extend_from_slice(facts.as_bytes());
            }
            bytes
        };
        let sel = "newTextureWithDescriptor:iosurface:plane:";
        // The arguments after the descriptor of the platform's last call of `sel`.
        let last = || {
            let calls = p.call_log().calls_to(sel);
            let call = calls.last().expect("a call");
            assert_eq!(call.class, "MTLBuffer");
            call.args[1..].to_vec()
        };
        let reached = |plane: u64, offset: u64, planar: bool, facts: Option<SurfaceFacts>| {
            vec![
                Arg::U64(plane),
                Arg::U64(offset),
                Arg::U64(256),
                Arg::Bool(planar),
                Arg::val(&facts),
            ]
        };
        let ours = |ycbcr_matrix| SurfaceFacts {
            pixel_format: 0x7834_3230,
            plane_count: 2,
            width: 64,
            height: 48,
            chroma_offset: 16384,
            chroma_bytes_per_row: 256,
            ycbcr_matrix,
        };

        // Each matrix of the wire, over plane 0.
        for (n, (wire, matrix)) in [
            (RGFX_YCBCR_MATRIX_NONE, None),
            (RGFX_YCBCR_MATRIX_ITU_R_601_4, Some(SurfaceMatrix::Itu601)),
            (RGFX_YCBCR_MATRIX_ITU_R_709_2, Some(SurfaceMatrix::Itu709)),
            (RGFX_YCBCR_MATRIX_ITU_R_2020, Some(SurfaceMatrix::Itu2020)),
            (
                RGFX_YCBCR_MATRIX_SMPTE_240M_1995,
                Some(SurfaceMatrix::Smpte240M1995),
            ),
            (RGFX_YCBCR_MATRIX_DCI_P3, Some(SurfaceMatrix::DciP3)),
            (RGFX_YCBCR_MATRIX_P3_D65, Some(SurfaceMatrix::P3D65)),
            (RGFX_YCBCR_MATRIX_OTHER, Some(SurfaceMatrix::Other)),
        ]
        .into_iter()
        .enumerate()
        {
            let n = 11 + n as u64;
            let m = message(n, 0, 0, Some(facts(wire)));
            assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()), "matrix {wire}");
            assert_eq!(last(), reached(0, 0, true, Some(ours(matrix))), "{wire}");
        }
        assert!(dec.surface_texture(0x2d).is_some());

        // Plane 1, at its offset in the copy.
        let m = message(20, 1, 16384, Some(facts(RGFX_YCBCR_MATRIX_ITU_R_709_2)));
        assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()));
        let facts_709 = Some(ours(Some(SurfaceMatrix::Itu709)));
        assert_eq!(last(), reached(1, 16384, true, facts_709));

        // Of a surface without planes.
        let bgra = RgfxSurfaceFacts {
            surface_pixel_format: u32::from_be_bytes(*b"BGRA"),
            plane_count: 0,
            chroma_offset: 0,
            chroma_bytes_per_row: 0,
            ..facts(RGFX_YCBCR_MATRIX_NONE)
        };
        assert_eq!(
            dec.decode(&device, &message(21, 0, 0, Some(bgra))).unwrap(),
            Ok(())
        );
        let none = SurfaceFacts {
            pixel_format: u32::from_be_bytes(*b"BGRA"),
            plane_count: 0,
            chroma_offset: 0,
            chroma_bytes_per_row: 0,
            ..ours(None)
        };
        assert_eq!(last(), reached(0, 0, false, Some(none)));

        // The struct alone: no facts, of a surface without planes.
        assert_eq!(
            dec.decode(&device, &message(22, 0, 0, None)).unwrap(),
            Ok(())
        );
        assert_eq!(last(), reached(0, 0, false, None));

        // A matrix past the wire's values.
        let before = p.call_log().calls_to(sel).len();
        let m = message(23, 0, 0, Some(facts(RGFX_YCBCR_MATRIX_OTHER + 1)));
        assert_eq!(
            dec.decode(&device, &m).unwrap(),
            Err(DecodeError::Malformed)
        );
        assert_eq!(p.call_log().calls_to(sel).len(), before);

        // The buffer's own creator made none of them.
        assert!(
            p.call_log()
                .calls_to("newTextureWithDescriptor:offset:bytesPerRow:")
                .is_empty()
        );
    }

    /// A decoder of a fake platform, its reflection replies, and library 1 made.
    pub(super) fn pipeline_decoder() -> (
        Arc<FakePlatform>,
        GraphicsDecoder<FakePlatform>,
        Arc<reims_vgpu_vulkan::core::sync::Mutex<Vec<RgfxPipelineReflection>>>,
    ) {
        pipeline_decoder_over(Arc::new(
            reims_vgpu_graphics::region::Region::new(0x10000).unwrap(),
        ))
    }

    /// [`pipeline_decoder`] over `region`.
    pub(super) fn pipeline_decoder_over(
        region: Arc<reims_vgpu_graphics::region::Region>,
    ) -> (
        Arc<FakePlatform>,
        GraphicsDecoder<FakePlatform>,
        Arc<reims_vgpu_vulkan::core::sync::Mutex<Vec<RgfxPipelineReflection>>>,
    ) {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        let replies = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
        let sink_replies = Arc::clone(&replies);
        dec.set_reflection_sink(Arc::new(move |r: PipelineReply| {
            sink_replies.lock().push(r.reflection);
        }));
        let air = [1u8, 2, 3, 4];
        let mut lib_msg = RgfxLibraryCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_LIBRARY_CREATE,
                size: (RGFX_LIBRARY_BYTES_OFFSET as usize + air.len()).next_multiple_of(8) as u32,
                seqno: 0,
            },
            obj_id: 1,
            byte_length: air.len() as u64,
            ..RgfxLibraryCreate::default()
        }
        .as_bytes()
        .to_vec();
        lib_msg.extend_from_slice(&air);
        assert_eq!(dec.decode(&device, &lib_msg).unwrap(), Ok(()));
        (p, dec, replies)
    }

    /// The colour attachments [`whole_render_create`] sets: 0 BGRA8Unorm, blending off, writing
    /// red and alpha; 1 RGBA16Float, every factor and operation its own; 2 R32Float, unused
    /// blending.
    fn whole_render_colors() -> [RgfxColorAttachmentDesc; 3] {
        [
            RgfxColorAttachmentDesc {
                pixel_format: 80,
                write_mask: 0x9,
                ..RgfxColorAttachmentDesc::default()
            },
            RgfxColorAttachmentDesc {
                pixel_format: 115,
                blending_enabled: 1,
                source_rgb_blend_factor: 4,
                destination_rgb_blend_factor: 5,
                rgb_blend_operation: 1,
                source_alpha_blend_factor: 2,
                destination_alpha_blend_factor: 7,
                alpha_blend_operation: 3,
                write_mask: 0xf,
                reserved_24: 0,
            },
            RgfxColorAttachmentDesc {
                pixel_format: 55,
                write_mask: 0x8,
                ..RgfxColorAttachmentDesc::default()
            },
        ]
    }

    /// A `RENDER_PIPELINE_CREATE` of pipeline `obj_id` from library 1's `vmain` and, with
    /// `fragment`, its `fmain`, carrying a descriptor that sets every field to a value of its own:
    /// three colour attachments, a vertex descriptor of two layouts and three attributes, depth
    /// Depth32Float, stencil Stencil8, 4 samples, every flag, topology triangle, amplification 2,
    /// the tessellation state of [`whole_tessellation`] and call stack depths 3 and 5.
    pub(super) fn whole_render_create(obj_id: u64, fragment: bool) -> Vec<u8> {
        let head = size_of::<RgfxRenderPipelineCreate>();
        let layouts = [
            RgfxVertexBufferLayout {
                buffer_index: 0,
                stride: 12,
                step_function: 1,
                step_rate: 1,
            },
            RgfxVertexBufferLayout {
                buffer_index: 3,
                stride: 16,
                step_function: 2,
                step_rate: 4,
            },
        ];
        let attributes = [
            RgfxVertexAttribute {
                attribute_index: 0,
                format: 29,
                offset: 0,
                buffer_index: 0,
            },
            RgfxVertexAttribute {
                attribute_index: 1,
                format: 9,
                offset: 8,
                buffer_index: 0,
            },
            RgfxVertexAttribute {
                attribute_index: 5,
                format: 31,
                offset: 4,
                buffer_index: 3,
            },
        ];
        let (vn, fnm) = (b"vmain".as_slice(), b"fmain".as_slice());
        let layouts_at = head;
        let attributes_at = layouts_at + size_of_val(&layouts);
        let vn_at = attributes_at + size_of_val(&attributes);
        let fn_at = vn_at + vn.len();
        let total = (fn_at + fnm.len()).next_multiple_of(8);
        let mut colors = [RgfxColorAttachmentDesc::default(); 8];
        colors[..3].copy_from_slice(&whole_render_colors());
        let m = RgfxRenderPipelineCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RENDER_PIPELINE_CREATE,
                size: total as u32,
                seqno: 9,
            },
            obj_id,
            vertex_library_obj_id: 1,
            fragment_library_obj_id: if fragment { 1 } else { 0 },
            vertex_name_offset: vn_at as u32,
            vertex_name_len: vn.len() as u32,
            fragment_name_offset: if fragment { fn_at as u32 } else { 0 },
            fragment_name_len: if fragment { fnm.len() as u32 } else { 0 },
            vertex_layouts_offset: layouts_at as u32,
            vertex_layout_count: 2,
            vertex_attributes_offset: attributes_at as u32,
            vertex_attribute_count: 3,
            raster_sample_count: 4,
            color_attachment_count: 3,
            depth_pixel_format: 252,
            stencil_pixel_format: 253,
            flags: RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE
                | RGFX_RENDER_PIPELINE_ALPHA_TO_ONE
                | RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED
                | RGFX_RENDER_PIPELINE_SUPPORT_ICB
                | RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE,
            input_primitive_topology: 3,
            max_vertex_amplification_count: 2,
            colors,
            tessellation_partition_mode: 2,
            max_tessellation_factor: 32,
            tessellation_factor_format: 0,
            tessellation_control_point_index_type: 2,
            tessellation_factor_step_function: 3,
            tessellation_output_winding_order: 1,
            max_vertex_call_stack_depth: 3,
            max_fragment_call_stack_depth: 5,
            ..RgfxRenderPipelineCreate::default()
        };
        let mut bytes = m.as_bytes().to_vec();
        bytes.extend_from_slice(layouts.as_bytes());
        bytes.extend_from_slice(attributes.as_bytes());
        bytes.extend_from_slice(vn);
        bytes.extend_from_slice(fnm);
        bytes.resize(total, 0);
        bytes
    }

    /// The tessellation state [`whole_render_create`] carries, as the platform's value takes it:
    /// each field but the factor format, whose one value is Metal's `Half`, other than Metal's
    /// default: fractional-odd partitions of a maximum factor of 32, scaled, 32-bit control
    /// point indices, factors stepped per patch and per instance, counter-clockwise.
    fn whole_tessellation() -> TessellationDesc {
        TessellationDesc {
            partition_mode: 2,
            max_factor: 32,
            factor_scale_enabled: true,
            factor_format: 0,
            control_point_index_type: 2,
            factor_step_function: 3,
            output_winding: 1,
        }
    }

    /// What [`whole_render_create`] carries, as the platform's value takes it.
    fn whole_render_fields() -> RenderFields {
        let layout = |buffer_index, stride, step_function, step_rate| BufferLayoutDesc {
            buffer_index,
            stride,
            step_function,
            step_rate,
        };
        let attribute = |attribute_index, format, offset, buffer_index| AttributeDesc {
            attribute_index,
            format,
            offset,
            buffer_index,
        };
        RenderFields {
            vertex_descriptor: Some(VertexDesc {
                layouts: vec![layout(0, 12, 1, 1), layout(3, 16, 2, 4)],
                attributes: vec![
                    attribute(0, 29, 0, 0),
                    attribute(1, 9, 8, 0),
                    attribute(5, 31, 4, 3),
                ],
            }),
            colors: vec![
                (
                    0,
                    ColorAttachmentDesc {
                        pixel_format: 80,
                        blending_enabled: false,
                        source_rgb_blend_factor: 0,
                        destination_rgb_blend_factor: 0,
                        rgb_blend_operation: 0,
                        source_alpha_blend_factor: 0,
                        destination_alpha_blend_factor: 0,
                        alpha_blend_operation: 0,
                        write_mask: 0x9,
                    },
                ),
                (
                    1,
                    ColorAttachmentDesc {
                        pixel_format: 115,
                        blending_enabled: true,
                        source_rgb_blend_factor: 4,
                        destination_rgb_blend_factor: 5,
                        rgb_blend_operation: 1,
                        source_alpha_blend_factor: 2,
                        destination_alpha_blend_factor: 7,
                        alpha_blend_operation: 3,
                        write_mask: 0xf,
                    },
                ),
                (
                    2,
                    ColorAttachmentDesc {
                        pixel_format: 55,
                        blending_enabled: false,
                        source_rgb_blend_factor: 0,
                        destination_rgb_blend_factor: 0,
                        rgb_blend_operation: 0,
                        source_alpha_blend_factor: 0,
                        destination_alpha_blend_factor: 0,
                        alpha_blend_operation: 0,
                        write_mask: 0x8,
                    },
                ),
            ],
            depth_pixel_format: 252,
            stencil_pixel_format: 253,
            raster_sample_count: 4,
            alpha_to_coverage: true,
            alpha_to_one: true,
            rasterization_enabled: true,
            input_primitive_topology: 3,
            max_vertex_amplification_count: 2,
            support_indirect_command_buffers: true,
            private_state: None,
            tessellation: whole_tessellation(),
            max_vertex_call_stack_depth: 3,
            max_fragment_call_stack_depth: 5,
        }
    }

    /// A render create with the private state after its head reaches the platform's creator with
    /// it, each field the guest's raw value, and the tail past the record read as before; a
    /// message that ends inside the record is malformed
    #[test]
    fn a_render_create_carries_its_private_state() {
        let head = size_of::<RgfxRenderPipelineCreate>();
        let state = RgfxRenderPipelinePrivateState {
            sample_mask: 3,
            sample_coverage: 0.5f32.to_bits(),
            logic_operation: 10,
            flags: RGFX_PRIVATE_RENDER_OPENGL_MODE
                | RGFX_PRIVATE_RENDER_LOGIC_OPERATION
                | RGFX_PRIVATE_RENDER_DEPTH_STENCIL_WRITE_DISABLED,
            reserved_14: 0,
        };
        let name = b"vmain";
        let name_at = head + size_of_val(&state);
        let total = (name_at + name.len()).next_multiple_of(8);
        let m = RgfxRenderPipelineCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RENDER_PIPELINE_CREATE,
                size: total as u32,
                seqno: 9,
            },
            obj_id: 100,
            vertex_library_obj_id: 1,
            vertex_name_offset: name_at as u32,
            vertex_name_len: name.len() as u32,
            raster_sample_count: 1,
            flags: RGFX_RENDER_PIPELINE_PRIVATE_STATE,
            ..RgfxRenderPipelineCreate::default()
        };
        let mut message = m.as_bytes().to_vec();
        message.extend_from_slice(state.as_bytes());
        message.extend_from_slice(name);
        message.resize(total, 0);
        let want = PrivateRenderDesc {
            open_gl_mode_enabled: true,
            sample_mask: 3,
            sample_coverage: 0.5,
            sample_coverage_invert: false,
            logic_operation_enabled: true,
            logic_operation: 10,
            depth_stencil_write_disabled: true,
        };
        assert_eq!(
            render_fields(&message, &m).map(|f| f.private_state),
            Ok(Some(want))
        );
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(replies.lock()[0].status, RGFX_PIPELINE_OK);
        let calls = p
            .call_log()
            .calls_to("newRenderPipelineStateWithDescriptor:error:");
        let Arg::Val(logged) = &calls[0].args[0] else {
            panic!("{:?}", calls[0].args);
        };
        assert!(
            logged.contains(&format!("private_state: {:?}", Some(want))),
            "{logged}"
        );
        assert_eq!(
            render_fields(&message[..head + 8], &m).map(|f| f.private_state),
            Err(DecodeError::Malformed)
        );
    }

    /// Every field of a render create reaches the platform's creator, read from the wire as the
    /// value holds it: the colour attachments in use with their blend state and write masks, the
    /// vertex descriptor's layouts and attributes, the depth and stencil formats, the sample
    /// count, the five flags, the topology, the amplification count, the tessellation state and
    /// the vertex and fragment call stack depths; a create naming library 0 and no name for its
    /// fragment function has none
    #[test]
    fn a_render_create_carries_its_whole_descriptor() {
        let message = whole_render_create(100, true);
        let (m, _) = RgfxRenderPipelineCreate::read_from_prefix(&message).unwrap();
        assert_eq!(render_fields(&message, &m), Ok(whole_render_fields()));
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        assert_eq!(replies.lock()[0].status, RGFX_PIPELINE_OK);
        let calls = p
            .call_log()
            .calls_to("newRenderPipelineStateWithDescriptor:error:");
        let Arg::Val(logged) = &calls[0].args[0] else {
            panic!("{:?}", calls[0].args);
        };
        let fields = whole_render_fields();
        for part in [
            format!("vertex_descriptor: {:?}", fields.vertex_descriptor),
            format!("colors: {:?}", fields.colors),
            "depth_pixel_format: 252, stencil_pixel_format: 253, raster_sample_count: 4, \
             alpha_to_coverage: true, alpha_to_one: true, rasterization_enabled: true, \
             input_primitive_topology: 3, max_vertex_amplification_count: 2, \
             support_indirect_command_buffers: true"
                .to_owned(),
            "private_state: None, tessellation: TessellationDesc { partition_mode: 2, \
             max_factor: 32, factor_scale_enabled: true, factor_format: 0, \
             control_point_index_type: 2, factor_step_function: 3, output_winding: 1 }, \
             max_vertex_call_stack_depth: 3, max_fragment_call_stack_depth: 5 }"
                .to_owned(),
        ] {
            assert!(logged.contains(&part), "{logged}\nlacks {part}");
        }
        assert!(logged.contains("fragment: Some("), "{logged}");
        // No fragment function: none reaches the creator, and the pipeline is made.
        assert_eq!(
            dec.decode(&device, &whole_render_create(101, false))
                .unwrap(),
            Ok(())
        );
        assert_eq!(replies.lock()[1].status, RGFX_PIPELINE_OK);
        let calls = p
            .call_log()
            .calls_to("newRenderPipelineStateWithDescriptor:error:");
        let Arg::Val(logged) = &calls[1].args[0] else {
            panic!("{:?}", calls[1].args);
        };
        assert!(logged.contains("fragment: None"), "{logged}");
    }

    /// Each tessellation field and each call stack depth of a render create reaches the
    /// platform's value from its own place on the wire: a create of Metal's defaults reads as
    /// Metal's defaults, and one that differs from them in one of the nine, each in turn, reads
    /// as they but that one, the guest's raw value
    #[test]
    fn a_render_create_carries_each_tessellation_field_and_call_stack_depth() {
        type Set = fn(&mut RgfxRenderPipelineCreate);
        type Want = fn(&mut RenderFields);
        let base = RgfxRenderPipelineCreate {
            raster_sample_count: 1,
            flags: RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED,
            max_tessellation_factor: 16,
            max_vertex_call_stack_depth: 1,
            max_fragment_call_stack_depth: 1,
            ..RgfxRenderPipelineCreate::default()
        };
        let defaults = render_fields(base.as_bytes(), &base).unwrap();
        assert_eq!(defaults.tessellation, TessellationDesc::default());
        assert_eq!(
            (
                defaults.max_vertex_call_stack_depth,
                defaults.max_fragment_call_stack_depth
            ),
            (1, 1)
        );
        let cases: [(Set, Want); 9] = [
            (
                |m| m.tessellation_partition_mode = 3,
                |f| f.tessellation.partition_mode = 3,
            ),
            (
                |m| m.max_tessellation_factor = 64,
                |f| f.tessellation.max_factor = 64,
            ),
            (
                |m| m.flags |= RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE,
                |f| f.tessellation.factor_scale_enabled = true,
            ),
            (
                |m| m.tessellation_factor_format = 1,
                |f| f.tessellation.factor_format = 1,
            ),
            (
                |m| m.tessellation_control_point_index_type = 1,
                |f| f.tessellation.control_point_index_type = 1,
            ),
            (
                |m| m.tessellation_factor_step_function = 2,
                |f| f.tessellation.factor_step_function = 2,
            ),
            (
                |m| m.tessellation_output_winding_order = 1,
                |f| f.tessellation.output_winding = 1,
            ),
            (
                |m| m.max_vertex_call_stack_depth = 4,
                |f| f.max_vertex_call_stack_depth = 4,
            ),
            (
                |m| m.max_fragment_call_stack_depth = 6,
                |f| f.max_fragment_call_stack_depth = 6,
            ),
        ];
        for (n, (set, want)) in cases.into_iter().enumerate() {
            let mut m = base;
            set(&mut m);
            let mut expected = defaults.clone();
            want(&mut expected);
            assert_eq!(render_fields(m.as_bytes(), &m), Ok(expected), "case {n}");
        }
    }

    /// A `MESH_RENDER_PIPELINE_CREATE` of pipeline `obj_id` from library 1's `mmain` and, with
    /// `object` and `fragment`, its `omain` and `fmain`: one BGRA8Unorm target, rasterizing where
    /// it has a fragment function, a mesh threadgroup of at most 32 threads, a payload of 256 bytes
    /// and the mesh threadgroup size required 4 x 1 x 1.
    pub(super) fn mesh_create(obj_id: u64, object: bool, fragment: bool) -> Vec<u8> {
        let head = size_of::<RgfxMeshRenderPipelineCreate>();
        let mut tail = Vec::new();
        let mut name = |n: &[u8], on: bool| -> (u64, u32, u32) {
            if !on {
                return (0, 0, 0);
            }
            let at = (head + tail.len()) as u32;
            tail.extend_from_slice(n);
            (1, at, n.len() as u32)
        };
        let (object_library, object_at, object_len) = name(b"omain", object);
        let (mesh_library, mesh_at, mesh_len) = name(b"mmain", true);
        let (fragment_library, fragment_at, fragment_len) = name(b"fmain", fragment);
        let total = (head + tail.len()).next_multiple_of(8);
        let mut colors = [RgfxColorAttachmentDesc::default(); 8];
        colors[0].pixel_format = 80;
        colors[0].write_mask = 0xf;
        let m = RgfxMeshRenderPipelineCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_MESH_RENDER_PIPELINE_CREATE,
                size: total as u32,
                seqno: 4,
            },
            obj_id,
            object_library_obj_id: object_library,
            mesh_library_obj_id: mesh_library,
            fragment_library_obj_id: fragment_library,
            object_name_offset: object_at,
            object_name_len: object_len,
            mesh_name_offset: mesh_at,
            mesh_name_len: mesh_len,
            fragment_name_offset: fragment_at,
            fragment_name_len: fragment_len,
            raster_sample_count: 1,
            color_attachment_count: 1,
            flags: if fragment {
                RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED
            } else {
                0
            },
            max_total_threads_per_mesh_threadgroup: 32,
            payload_memory_length: 256,
            required_threads_per_mesh_threadgroup: [4, 1, 1],
            colors,
            ..RgfxMeshRenderPipelineCreate::default()
        };
        let mut bytes = m.as_bytes().to_vec();
        bytes.extend_from_slice(&tail);
        bytes.resize(total, 0);
        bytes
    }

    /// A mesh render pipeline create reaches the platform's mesh creator with its descriptor, and
    /// is answered with its reflection of the mesh kind and, after it, the state's mesh limits,
    /// the reply's size counting them; an unbounded grid is the wire's highest. A create naming
    /// no mesh function is malformed; one the platform refuses is a refused reply of the mesh
    /// kind, with no limits after it
    #[test]
    fn a_mesh_render_create_is_answered_with_its_mesh_limits() {
        use reims_vgpu_vulkan::core::testkit::faults::Fault;
        let (p, mut dec, _) = pipeline_decoder();
        let device = p.device();
        let replies = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
        let sink_replies = Arc::clone(&replies);
        dec.set_reflection_sink(Arc::new(move |r: PipelineReply| {
            sink_replies.lock().push(r.bytes());
        }));
        assert_eq!(
            dec.decode(&device, &mesh_create(100, true, true)).unwrap(),
            Ok(())
        );
        let calls = p
            .call_log()
            .calls_to("newRenderPipelineStateWithMeshDescriptor:options:reflection:error:");
        let Arg::Val(logged) = &calls[0].args[0] else {
            panic!("{:?}", calls[0].args);
        };
        for part in [
            "object: Some(",
            "fragment: Some(",
            "max_total_threads_per_mesh_threadgroup: 32",
            "payload_memory_length: 256",
            "rasterization_enabled: true",
        ] {
            assert!(
                logged.contains(part),
                "{logged}
lacks {part}"
            );
        }
        let reply = replies.lock()[0].clone();
        assert_eq!(
            reply.len(),
            size_of::<RgfxPipelineReflection>() + size_of::<RgfxMeshPipelineReflection>()
        );
        let (r, _) = RgfxPipelineReflection::read_from_prefix(&reply).unwrap();
        assert_eq!(r.header.size as usize, reply.len());
        assert_eq!(
            (r.obj_id, r.status, r.kind),
            (100, RGFX_PIPELINE_OK, RGFX_PIPELINE_KIND_MESH)
        );
        let (limits, _) = RgfxMeshPipelineReflection::read_from_prefix(
            &reply[reims_vgpu_graphics::wire::RGFX_PIPELINE_REFLECTION_MESH_OFFSET as usize..],
        )
        .unwrap();
        assert_eq!(
            limits,
            RgfxMeshPipelineReflection {
                max_total_threads_per_object_threadgroup: 1024,
                max_total_threads_per_mesh_threadgroup: 32,
                object_thread_execution_width: 32,
                mesh_thread_execution_width: 32,
                max_total_threadgroups_per_mesh_grid: u32::MAX,
                reserved_14: 0,
            }
        );

        // No object stage: the fake answers no object limits, as an x86 Mac's Metal does.
        assert_eq!(
            dec.decode(&device, &mesh_create(101, false, false))
                .unwrap(),
            Ok(())
        );
        let reply = replies.lock()[1].clone();
        let (limits, _) = RgfxMeshPipelineReflection::read_from_prefix(
            &reply[reims_vgpu_graphics::wire::RGFX_PIPELINE_REFLECTION_MESH_OFFSET as usize..],
        )
        .unwrap();
        assert_eq!(
            (
                limits.max_total_threads_per_object_threadgroup,
                limits.object_thread_execution_width
            ),
            (0, 0)
        );

        let mut nameless = mesh_create(102, false, true);
        edit_head(&mut nameless, |m: &mut RgfxMeshRenderPipelineCreate| {
            (m.mesh_library_obj_id, m.mesh_name_len) = (0, 0);
        });
        assert_eq!(
            dec.decode(&device, &nameless).unwrap(),
            Err(DecodeError::Malformed)
        );

        p.faults().at(
            "MTLDevice",
            "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
            0,
            Fault::Crash,
        );
        assert_eq!(
            dec.decode(&device, &mesh_create(103, true, true)).unwrap(),
            Err(DecodeError::Refused)
        );
        let reply = replies.lock().last().unwrap().clone();
        assert_eq!(reply.len(), size_of::<RgfxPipelineReflection>());
        let (r, _) = RgfxPipelineReflection::read_from_prefix(&reply).unwrap();
        assert_eq!(
            (r.obj_id, r.status, r.kind, r.header.size as usize),
            (
                103,
                RGFX_PIPELINE_REFUSED,
                RGFX_PIPELINE_KIND_MESH,
                reply.len()
            )
        );
    }

    /// A mesh render pipeline create of an attachment the device describes no format for is
    /// refused before the platform is asked, as a render pipeline create's is: its colour or its
    /// depth attachment past the values asked is a refused reply of the mesh kind, the mesh
    /// creator never called; described ones are made.
    #[test]
    fn a_mesh_render_create_of_an_undescribed_attachment_is_refused_before_the_platform() {
        const MAKE: &str = "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:";
        let (p, mut dec, _) = pipeline_decoder();
        let device = p.device();
        let replies = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
        let sink_replies = Arc::clone(&replies);
        dec.set_reflection_sink(Arc::new(move |r: PipelineReply| {
            sink_replies.lock().push(r.bytes());
        }));
        for (obj_id, colour, depth) in [(110, 4096, 0), (111, 80, 4096)] {
            let mut create = mesh_create(obj_id, true, true);
            edit_head(&mut create, |m: &mut RgfxMeshRenderPipelineCreate| {
                (m.colors[0].pixel_format, m.depth_pixel_format) = (colour, depth);
            });
            assert_eq!(
                dec.decode(&device, &create).unwrap(),
                Err(DecodeError::Refused)
            );
            assert!(p.call_log().calls_to(MAKE).is_empty());
            let reply = replies.lock().last().unwrap().clone();
            assert_eq!(reply.len(), size_of::<RgfxPipelineReflection>());
            let (r, _) = RgfxPipelineReflection::read_from_prefix(&reply).unwrap();
            assert_eq!(
                (r.obj_id, r.status, r.kind),
                (obj_id, RGFX_PIPELINE_REFUSED, RGFX_PIPELINE_KIND_MESH)
            );
        }
        assert_eq!(
            dec.decode(&device, &mesh_create(112, true, true)).unwrap(),
            Ok(())
        );
        assert_eq!(p.call_log().calls_to(MAKE).len(), 1);
    }

    /// A pipeline create the decoder carries out at once (not on the device's compile pool) that
    /// the platform ends the process at is refused there: the create answers
    /// [`DecodeError::Refused`] with a refused reply, nothing is stored, and the next is made
    #[test]
    fn a_compile_the_platform_refuses_in_the_decoder_is_a_refused_reply() {
        use reims_vgpu_vulkan::core::testkit::faults::Fault;
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        let faults = p.faults();
        faults.at(
            "MTLDevice",
            "newRenderPipelineStateWithDescriptor:error:",
            0,
            Fault::Crash,
        );
        assert_eq!(
            dec.decode(&device, &whole_render_create(100, true))
                .unwrap(),
            Err(DecodeError::Refused)
        );
        faults.at(
            "MTLLibrary",
            "newFunctionWithName:constantValues:error:",
            0,
            Fault::Crash,
        );
        assert_eq!(
            dec.decode(&device, &whole_render_create(101, false))
                .unwrap(),
            Err(DecodeError::Refused)
        );
        assert_eq!(dec.object_count(), 1, "only the library");
        assert_eq!(
            dec.decode(&device, &whole_render_create(102, true))
                .unwrap(),
            Ok(())
        );
        let statuses: Vec<_> = replies
            .lock()
            .iter()
            .map(|r| (r.obj_id, r.status))
            .collect();
        assert_eq!(
            statuses,
            [
                (100, RGFX_PIPELINE_REFUSED),
                (101, RGFX_PIPELINE_REFUSED),
                (102, RGFX_PIPELINE_OK)
            ]
        );
    }

    /// A render create with more than eight colour attachments, or a vertex buffer or attribute
    /// index past 30, is malformed: no platform call, and a refused reply
    #[test]
    fn a_render_create_past_metal_s_arrays_is_malformed() {
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        let whole = whole_render_create(100, true);
        let edit = |f: &dyn Fn(&mut RgfxRenderPipelineCreate)| {
            let (mut m, _) = RgfxRenderPipelineCreate::read_from_prefix(&whole).unwrap();
            f(&mut m);
            let mut bytes = whole.clone();
            bytes[..size_of::<RgfxRenderPipelineCreate>()].copy_from_slice(m.as_bytes());
            bytes
        };
        let layouts_at = size_of::<RgfxRenderPipelineCreate>();
        let mut past_buffer = whole.clone();
        past_buffer[layouts_at..layouts_at + 4].copy_from_slice(&31u32.to_ne_bytes());
        let attributes_at = layouts_at + 2 * size_of::<RgfxVertexBufferLayout>();
        let mut past_attribute = whole.clone();
        past_attribute[attributes_at..attributes_at + 4].copy_from_slice(&31u32.to_ne_bytes());
        let m = p.call_log().mark();
        for bad in [
            edit(&|m| m.color_attachment_count = 9),
            edit(&|m| m.vertex_attribute_count = 99),
            past_buffer,
            past_attribute,
        ] {
            assert_eq!(
                dec.decode(&device, &bad).unwrap(),
                Err(DecodeError::Malformed)
            );
        }
        assert!(
            !p.call_log()
                .sels_since(m)
                .contains(&"newRenderPipelineStateWithDescriptor:error:")
        );
        assert!(
            replies
                .lock()
                .iter()
                .all(|r| r.status == RGFX_PIPELINE_REFUSED)
        );
        assert_eq!(replies.lock().len(), 4);
    }

    /// Every field of a compute create reaches the platform's creator: the threadgroup-size
    /// multiple, the maximum threads per threadgroup, the maximum call stack depth, indirect
    /// command buffer support and OpenCL mode
    #[test]
    fn a_compute_create_carries_its_whole_descriptor() {
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        let head = size_of::<RgfxComputePipelineCreate>() as u32;
        let name = b"cmain".as_slice();
        let total = (head as usize + name.len()).next_multiple_of(8);
        let m = RgfxComputePipelineCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_COMPUTE_PIPELINE_CREATE,
                size: total as u32,
                seqno: 3,
            },
            obj_id: 100,
            function_library_obj_id: 1,
            name_offset: head,
            name_len: name.len() as u32,
            flags: RGFX_COMPUTE_PIPELINE_TG_MULTIPLE_OF_EXEC_WIDTH
                | RGFX_COMPUTE_PIPELINE_SUPPORT_ICB
                | RGFX_COMPUTE_PIPELINE_OPENCL_MODE,
            max_total_threads_per_threadgroup: 256,
            max_call_stack_depth: 7,
            ..RgfxComputePipelineCreate::default()
        };
        let mut bytes = m.as_bytes().to_vec();
        bytes.extend_from_slice(name);
        bytes.resize(total, 0);
        assert_eq!(dec.decode(&device, &bytes).unwrap(), Ok(()));
        assert_eq!(replies.lock()[0].status, RGFX_PIPELINE_OK);
        let calls = p
            .call_log()
            .calls_to("newComputePipelineStateWithDescriptor:options:reflection:error:");
        let Arg::Val(logged) = &calls[0].args[0] else {
            panic!("{:?}", calls[0].args);
        };
        let part = "threadgroup_size_is_multiple_of_execution_width: true, \
                    max_total_threads_per_threadgroup: 256, max_call_stack_depth: 7, \
                    support_indirect_command_buffers: true, stage_input: None";
        assert!(logged.contains(part), "{logged}");
        assert!(logged.contains("open_cl_mode: true"), "{logged}");
    }

    /// A linked function [`append_linked`] appends: its name, list, `MTLFunctionOptions`, group
    /// name (empty for none), constants and specialized name (empty for none).
    pub(super) type LinkedSpec<'a> = (
        &'a str,
        u32,
        u32,
        &'a str,
        &'a [RgfxFunctionConstant],
        &'a str,
    );

    /// Appends to `bytes` the linked functions `specs` name ([`LinkedSpec`]), each of library
    /// `library`, then their records, and answers the records' offset and count; the message's
    /// size is set again, a multiple of 8.
    pub(super) fn append_linked(
        bytes: &mut Vec<u8>,
        library: u64,
        specs: &[LinkedSpec<'_>],
    ) -> (u32, u32) {
        let mut records = Vec::new();
        for &(name, list, options, group, constants, specialized) in specs {
            let name_offset = bytes.len() as u32;
            bytes.extend_from_slice(name.as_bytes());
            let group_offset = bytes.len() as u32;
            bytes.extend_from_slice(group.as_bytes());
            let specialized_offset = bytes.len() as u32;
            bytes.extend_from_slice(specialized.as_bytes());
            let constants_offset = bytes.len() as u32;
            bytes.extend_from_slice(constants.as_bytes());
            records.push(RgfxLinkedFunction {
                library_obj_id: library,
                name_offset,
                name_len: name.len() as u32,
                constants_offset,
                constant_count: constants.len() as u32,
                list,
                options,
                group_offset: if group.is_empty() { 0 } else { group_offset },
                group_len: group.len() as u32,
                specialized_name_offset: if specialized.is_empty() {
                    0
                } else {
                    specialized_offset
                },
                specialized_name_len: specialized.len() as u32,
            });
        }
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let at = bytes.len() as u32;
        bytes.extend_from_slice(records.as_bytes());
        let size = bytes.len() as u32;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        (at, specs.len() as u32)
    }

    /// `message` with its fixed head of `T` edited by `f`.
    pub(super) fn edit_head<T: FromBytes + IntoBytes + KnownLayout + Immutable>(
        message: &mut [u8],
        f: impl FnOnce(&mut T),
    ) {
        let (mut m, _) = T::read_from_prefix(message).unwrap();
        f(&mut m);
        message[..size_of::<T>()].copy_from_slice(m.as_bytes());
    }

    /// A compute create of library 1's `cmain`, with no field past its function set.
    pub(super) fn compute_create(obj_id: u64) -> Vec<u8> {
        compute_create_named(obj_id, "cmain")
    }

    /// [`compute_create`] of library 1's `name`.
    fn compute_create_named(obj_id: u64, name: &str) -> Vec<u8> {
        let head = size_of::<RgfxComputePipelineCreate>() as u32;
        let name = name.as_bytes();
        let total = (head as usize + name.len()).next_multiple_of(8);
        let m = RgfxComputePipelineCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_COMPUTE_PIPELINE_CREATE,
                size: total as u32,
                seqno: 4,
            },
            obj_id,
            function_library_obj_id: 1,
            name_offset: head,
            name_len: name.len() as u32,
            max_call_stack_depth: 1,
            ..RgfxComputePipelineCreate::default()
        };
        let mut bytes = m.as_bytes().to_vec();
        bytes.extend_from_slice(name);
        bytes.resize(total, 0);
        bytes
    }

    /// The `ObjId` numbers in `text` after `from`, in order.
    fn ids_after(text: &str, from: &str) -> Vec<u64> {
        let rest = &text[text
            .find(from)
            .unwrap_or_else(|| panic!("{text}\nlacks {from}"))..];
        rest.split("ObjId(")
            .skip(1)
            .map(|p| p[..p.find(')').unwrap()].parse().unwrap())
            .collect()
    }

    /// A compute create's linked functions reach the platform's creator in their lists, each
    /// made from its library with its constants, and with its options where it has any (a binary
    /// function compiled to a binary); its stage-input descriptor reaches it too, a dynamic
    /// stride as Metal's `MTLBufferLayoutStrideDynamic`
    #[test]
    fn a_compute_create_carries_its_linked_functions_and_stage_input() {
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        let mut bytes = compute_create(100);
        let constant = RgfxFunctionConstant {
            index: 2,
            data_type: 29,
            value: [7; 32],
        };
        let (linked_offset, linked_count) = append_linked(
            &mut bytes,
            1,
            &[
                ("fa", RGFX_LINKED_FUNCTIONS, 0, "", &[], ""),
                ("fb", RGFX_LINKED_BINARY_FUNCTIONS, 1, "", &[], ""),
                ("ga", RGFX_LINKED_GROUP, 0, "g", &[], ""),
                ("gb", RGFX_LINKED_GROUP, 0, "g", &[], ""),
                ("fp", RGFX_LINKED_PRIVATE_FUNCTIONS, 0, "", &[constant], ""),
            ],
        );
        let layouts_at = bytes.len() as u32;
        bytes.extend_from_slice(
            RgfxVertexBufferLayout {
                buffer_index: 1,
                stride: u32::MAX,
                step_function: 5,
                step_rate: 1,
            }
            .as_bytes(),
        );
        let attributes_at = bytes.len() as u32;
        bytes.extend_from_slice(
            RgfxVertexAttribute {
                attribute_index: 0,
                format: 36,
                offset: 0,
                buffer_index: 1,
            }
            .as_bytes(),
        );
        let size = bytes.len() as u32;
        edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
            m.header.size = size;
            m.linked_offset = linked_offset;
            m.linked_count = linked_count;
            m.stage_input_layouts_offset = layouts_at;
            m.stage_input_layout_count = 1;
            m.stage_input_attributes_offset = attributes_at;
            m.stage_input_attribute_count = 1;
            m.stage_input_index_type = 1;
            m.stage_input_index_buffer_index = 2;
        });
        let mark = p.call_log().mark();
        assert_eq!(dec.decode(&device, &bytes).unwrap(), Ok(()));
        assert_eq!(replies.lock()[0].status, RGFX_PIPELINE_OK);
        // Each function made in the wire's order with its constant values (none but fp's), the
        // binary one with its options.
        let made: Vec<_> = p
            .call_log()
            .since(mark)
            .into_iter()
            .filter(|c| c.sel.starts_with("newFunction"))
            .map(|c| (c.sel, c.args.clone()))
            .collect();
        let sels: Vec<_> = made.iter().map(|(sel, _)| *sel).collect();
        assert_eq!(
            sels,
            [
                "newFunctionWithName:constantValues:error:",
                "newFunctionWithName:constantValues:error:",
                "newFunctionWithDescriptor:error:",
                "newFunctionWithName:constantValues:error:",
                "newFunctionWithName:constantValues:error:",
                "newFunctionWithName:constantValues:error:",
            ]
        );
        assert_eq!(made[2].1[..2], [Arg::Str("fb".to_owned()), Arg::U64(1)]);
        assert_eq!(
            made[5].1[..3],
            [Arg::Str("fp".to_owned()), Arg::U64(2), Arg::U64(29)]
        );
        let calls = p
            .call_log()
            .calls_to("newComputePipelineStateWithDescriptor:options:reflection:error:");
        let Arg::Val(logged) = &calls[0].args[0] else {
            panic!("{:?}", calls[0].args);
        };
        // The kernel, then fa, fb, ga, gb and fp, each in its own list.
        let [kernel] = ids_after(logged, "function: ")[..1] else {
            unreachable!()
        };
        let lists = [
            "functions: [",
            "binary_functions: [",
            "groups: [(\"g\", [",
            "private_functions: [",
        ];
        let firsts: Vec<_> = lists.iter().map(|l| ids_after(logged, l)[0]).collect();
        assert!(kernel < firsts[0], "{logged}");
        assert!(firsts.windows(2).all(|w| w[0] < w[1]), "{logged}");
        assert!(logged.contains("groups: [(\"g\", [ObjId("), "{logged}");
        assert_eq!(
            ids_after(logged, "groups: [").len(),
            3,
            "two in g, then fp: {logged}"
        );
        let stage = "stage_input: Some(StageInputDesc { layouts: [BufferLayoutDesc { buffer_index: \
                     1, stride: 18446744073709551615, step_function: 5, step_rate: 1 }], \
                     attributes: [AttributeDesc { attribute_index: 0, format: 36, offset: 0, \
                     buffer_index: 1 }], index_type: 1, index_buffer_index: 2 })";
        assert!(logged.contains(stage), "{logged}");
    }

    /// A render create's vertex and fragment linked functions reach the platform's creator, each
    /// stage's its own
    #[test]
    fn a_render_create_carries_its_stages_linked_functions() {
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        let mut bytes = whole_render_create(100, true);
        let vertex = append_linked(
            &mut bytes,
            1,
            &[("va", RGFX_LINKED_FUNCTIONS, 0, "", &[], "")],
        );
        let fragment = append_linked(
            &mut bytes,
            1,
            &[("fa", RGFX_LINKED_PRIVATE_FUNCTIONS, 0, "", &[], "")],
        );
        edit_head(&mut bytes, |m: &mut RgfxRenderPipelineCreate| {
            (m.vertex_linked_offset, m.vertex_linked_count) = vertex;
            (m.fragment_linked_offset, m.fragment_linked_count) = fragment;
        });
        assert_eq!(dec.decode(&device, &bytes).unwrap(), Ok(()));
        assert_eq!(replies.lock()[0].status, RGFX_PIPELINE_OK);
        let calls = p
            .call_log()
            .calls_to("newRenderPipelineStateWithDescriptor:error:");
        let Arg::Val(logged) = &calls[0].args[0] else {
            panic!("{:?}", calls[0].args);
        };
        let vertex_part =
            &logged[logged.find("vertex_linked").unwrap()..logged.find("fragment_linked").unwrap()];
        assert_eq!(ids_after(vertex_part, "functions: [").len(), 1, "{logged}");
        assert!(vertex_part.contains("private_functions: []"), "{logged}");
        let fragment_part = &logged[logged.find("fragment_linked").unwrap()..];
        assert!(
            fragment_part.contains(
                "functions: [], binary_functions: [], groups: [], private_functions: [ObjId("
            ),
            "{logged}"
        );
    }

    /// A linked function naming no library is a bad reference and one in no list Metal has is
    /// malformed, neither reaching the platform; a linked function the platform ends the process
    /// at refuses the create
    #[test]
    fn a_create_s_bad_linked_function_makes_nothing() {
        use reims_vgpu_vulkan::core::testkit::faults::Fault;
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        let with = |obj_id, library, list| {
            let mut bytes = compute_create(obj_id);
            let linked = append_linked(&mut bytes, library, &[("fa", list, 1, "", &[], "")]);
            edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
                (m.linked_offset, m.linked_count) = linked;
            });
            bytes
        };
        let mark = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &with(100, 77, RGFX_LINKED_FUNCTIONS))
                .unwrap(),
            Err(DecodeError::BadReference)
        );
        assert_eq!(
            dec.decode(&device, &with(101, 1, 9)).unwrap(),
            Err(DecodeError::Malformed)
        );
        assert!(
            !p.call_log()
                .sels_since(mark)
                .iter()
                .any(|s| s.starts_with("newComputePipelineState"))
        );
        p.faults().at(
            "MTLLibrary",
            "newFunctionWithDescriptor:error:",
            0,
            Fault::Crash,
        );
        assert_eq!(
            dec.decode(&device, &with(102, 1, RGFX_LINKED_BINARY_FUNCTIONS))
                .unwrap(),
            Err(DecodeError::Refused)
        );
        let statuses: Vec<_> = replies
            .lock()
            .iter()
            .map(|r| (r.obj_id, r.status))
            .collect();
        assert_eq!(
            statuses,
            [
                (100, RGFX_PIPELINE_REFUSED),
                (101, RGFX_PIPELINE_REFUSED),
                (102, RGFX_PIPELINE_REFUSED)
            ]
        );
        assert_eq!(dec.object_count(), 1, "only the library");
    }

    /// No reason a refused create gives, which the host's log writes, names a function the
    /// guest named: a kernel the library makes none of, a linked function it makes none of, and a
    /// state the platform makes none of, each of functions named `secret_fn`, give their stage, a
    /// linked function's place among its stage's, and the constants, and no name
    #[test]
    fn a_refused_create_s_reason_names_no_function_of_the_guest_s() {
        use reims_vgpu_vulkan::core::testkit::faults::Fault;
        let (p, dec, _) = pipeline_decoder();
        let device = p.device();
        let secret = "secret_fn";
        let reason = |bytes: &[u8]| {
            let job = dec.prepare_pipeline(bytes).expect("a prepared create");
            let compiled = compile_refusing::<FakePlatform>(&device, job);
            compiled.refusal().expect("a refused create").to_owned()
        };
        let constant = RgfxFunctionConstant {
            index: 2,
            data_type: 29,
            value: [7; 32],
        };
        let linked = |obj_id| {
            let mut bytes = compute_create_named(obj_id, secret);
            let linked = append_linked(
                &mut bytes,
                1,
                &[(secret, RGFX_LINKED_FUNCTIONS, 0, "", &[constant], secret)],
            );
            edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
                (m.linked_offset, m.linked_count) = linked;
            });
            bytes
        };

        p.faults().at(
            "MTLLibrary",
            "newFunctionWithName:constantValues:error:",
            0,
            Fault::Nil,
        );
        let kernel = reason(&compute_create_named(100, secret));
        assert_eq!(
            kernel,
            "the library made no kernel function of its constants; its functions: kernel []"
        );
        p.faults().at(
            "MTLLibrary",
            "newFunctionWithDescriptor:error:",
            0,
            Fault::Nil,
        );
        let made_none = reason(&linked(101));
        assert!(
            made_none.starts_with(
                "the library made no linked function 0 of its constants and options; its \
                 functions: kernel [], linked [2:Int="
            ),
            "{made_none}"
        );
        p.faults().at(
            "MTLDevice",
            "newComputePipelineStateWithDescriptor:options:reflection:error:",
            0,
            Fault::Nil,
        );
        let state = reason(&linked(102));
        assert!(
            state.starts_with("the platform answered nil; its functions: kernel [], linked ["),
            "{state}"
        );
        for reason in [kernel, made_none, state] {
            assert!(!reason.contains(secret), "{reason}");
        }
    }

    /// A linked function the guest gave a specialized name is made by descriptor with that name,
    /// though its options are 0, and one with neither by its name and its constant values, none
    #[test]
    fn a_linked_function_s_specialized_name_reaches_the_platform() {
        let (p, mut dec, replies) = pipeline_decoder();
        let device = p.device();
        let mut bytes = compute_create(100);
        let linked = append_linked(
            &mut bytes,
            1,
            &[
                ("fp", RGFX_LINKED_PRIVATE_FUNCTIONS, 0, "", &[], "custom_fn"),
                ("fa", RGFX_LINKED_FUNCTIONS, 0, "", &[], ""),
            ],
        );
        edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
            (m.linked_offset, m.linked_count) = linked;
        });
        let mark = p.call_log().mark();
        assert_eq!(dec.decode(&device, &bytes).unwrap(), Ok(()));
        assert_eq!(replies.lock()[0].status, RGFX_PIPELINE_OK);
        let made: Vec<_> = p
            .call_log()
            .since(mark)
            .into_iter()
            .filter(|c| c.sel.starts_with("newFunction"))
            .map(|c| (c.sel, c.args))
            .collect();
        assert_eq!(
            made[1..],
            [
                (
                    "newFunctionWithDescriptor:error:",
                    vec![
                        Arg::Str("fp".to_owned()),
                        Arg::U64(0),
                        Arg::Str("custom_fn".to_owned())
                    ]
                ),
                (
                    "newFunctionWithName:constantValues:error:",
                    vec![Arg::Str("fa".to_owned())]
                ),
            ]
        );
    }

    /// From the wire: a kernel that calls `linked_add_one`, which its library only declares, is
    /// made with the callee library's `linked_add_two` linked as a private function made with the
    /// specialized name `linked_add_one`, and with `linked_add_one` itself; it is refused with
    /// `linked_add_two` linked under its own name, and with `linked_add_one` made under another,
    /// as Metal answers
    #[test]
    fn on_vulkan_a_linked_function_s_specialized_name_resolves_its_call() {
        a_linked_function_s_specialized_name_resolves_its_call::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// The cases of [`on_vulkan_a_linked_function_s_specialized_name_resolves_its_call`] on `P`.
    fn a_linked_function_s_specialized_name_resolves_its_call<P: crate::platform::ApiPlatform>() {
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let replies = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
        let sink_replies = Arc::clone(&replies);
        dec.set_reflection_sink(Arc::new(move |r: PipelineReply| {
            sink_replies
                .lock()
                .push((r.reflection.obj_id, r.reflection.status));
        }));
        let caller =
            include_bytes!("../../../../reims-vgpu-vulkan/metallibs/linked_caller.metallib");
        let callee =
            include_bytes!("../../../../reims-vgpu-vulkan/metallibs/linked_callee.metallib");
        for (obj_id, bytes) in [(1, caller.as_slice()), (2, callee.as_slice())] {
            let mut m = RgfxLibraryCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_LIBRARY_CREATE,
                    size: (RGFX_LIBRARY_BYTES_OFFSET as usize + bytes.len()).next_multiple_of(8)
                        as u32,
                    seqno: obj_id,
                },
                obj_id,
                byte_length: bytes.len() as u64,
                ..RgfxLibraryCreate::default()
            }
            .as_bytes()
            .to_vec();
            m.extend_from_slice(bytes);
            m.resize(m.len().next_multiple_of(8), 0);
            assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()));
        }
        let create = |obj_id: u64, linked: &str, specialized: &str| {
            let mut bytes = compute_create(obj_id);
            let name = b"linked_kernel";
            let at = bytes.len() as u32;
            bytes.extend_from_slice(name);
            bytes.resize(bytes.len().next_multiple_of(8), 0);
            let tail = append_linked(
                &mut bytes,
                2,
                &[(
                    linked,
                    RGFX_LINKED_PRIVATE_FUNCTIONS,
                    0,
                    "",
                    &[],
                    specialized,
                )],
            );
            edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
                (m.name_offset, m.name_len) = (at, name.len() as u32);
                (m.linked_offset, m.linked_count) = tail;
            });
            bytes
        };
        let cases = [
            (100, "linked_add_two", "linked_add_one", RGFX_PIPELINE_OK),
            (101, "linked_add_one", "", RGFX_PIPELINE_OK),
            (102, "linked_add_two", "", RGFX_PIPELINE_REFUSED),
            (103, "linked_add_one", "custom_fn", RGFX_PIPELINE_REFUSED),
        ];
        for (obj_id, linked, specialized, _) in cases {
            let made = dec
                .decode(&device, &create(obj_id, linked, specialized))
                .unwrap();
            assert!(
                made == Ok(()) || made == Err(DecodeError::Refused),
                "{linked} as {specialized:?}: {made:?}"
            );
        }
        let got: Vec<_> = replies.lock().clone();
        let want: Vec<_> = cases
            .iter()
            .map(|&(obj_id, _, _, status)| (obj_id, status))
            .collect();
        assert_eq!(got, want);
    }

    /// The shell tests' stitchable functions (guest/bundle/tests/stitchable.metal): `fused`, a
    /// stitched graph of two of them, is `(a + b) * c`, which `stitch_caller` writes of its inputs;
    /// `pair`, a graph of one, is `a + b`, which `stitch_caller_extra` writes of its inputs, calling
    /// it with one argument more than it takes.
    #[cfg(target_os = "macos")]
    const STITCHABLE: &str = include_str!("../../../../../guest/bundle/tests/stitchable.metal");

    /// `stitch_caller`'s and `stitch_caller_extra`'s inputs: `fused` makes 20 of them, and `pair` 5.
    const STITCH_INPUTS: [f32; 3] = [2.0, 3.0, 4.0];

    /// What the guest sends of a stitched library, made on this Mac as the guest's route makes it
    /// (the bundle's `RgfxStitchOverShadows`): the caller's library, compiled by Metal, and the
    /// library Metal's stitcher makes of the graphs `fused` and `pair` over that library's
    /// functions, each the bytes Metal answers for it (`libraryDataContents`); and Metal's own
    /// device and libraries.
    #[cfg(target_os = "macos")]
    struct Stitched {
        device: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
        caller: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLLibrary>>,
        stitched: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLLibrary>>,
        caller_bytes: Vec<u8>,
        stitched_bytes: Vec<u8>,
    }

    /// [`Stitched`], made on this Mac's default device.
    #[cfg(target_os = "macos")]
    fn stitched_on_metal() -> Stitched {
        use objc2::rc::Retained;
        use objc2::runtime::ProtocolObject;
        use objc2::{AnyThread as _, msg_send};
        use objc2_foundation::{NSArray, NSData, NSString};
        use objc2_metal::{
            MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLDevice as _,
            MTLFunctionStitchingAttribute, MTLFunctionStitchingFunctionNode,
            MTLFunctionStitchingGraph, MTLFunctionStitchingInputNode, MTLFunctionStitchingNode,
            MTLLibrary, MTLStitchedLibraryDescriptor,
        };
        let bytes = |library: &ProtocolObject<dyn MTLLibrary>| {
            // SAFETY: Metal's library answers its bytes to this selector (measured: macOS 27).
            let data: Retained<NSData> = unsafe { msg_send![library, libraryDataContents] };
            data.to_vec()
        };
        let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let caller = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(STITCHABLE),
                Some(&MTLCompileOptions::new()),
            )
            .unwrap();
        let input = |index| {
            let node = MTLFunctionStitchingInputNode::alloc();
            // SAFETY: an argument index of the graph's three.
            let node = unsafe { MTLFunctionStitchingInputNode::initWithArgumentIndex(node, index) };
            ProtocolObject::<dyn MTLFunctionStitchingNode>::from_retained(node)
        };
        let call =
            |name: &str, arguments: &[Retained<ProtocolObject<dyn MTLFunctionStitchingNode>>]| {
                MTLFunctionStitchingFunctionNode::initWithName_arguments_controlDependencies(
                    MTLFunctionStitchingFunctionNode::alloc(),
                    &NSString::from_str(name),
                    &NSArray::from_retained_slice(arguments),
                    &NSArray::new(),
                )
            };
        let sum = call("stitch_add", &[input(0), input(1)]);
        let product = call(
            "stitch_mul",
            &[ProtocolObject::from_retained(sum.clone()), input(2)],
        );
        let graph = MTLFunctionStitchingGraph::initWithFunctionName_nodes_outputNode_attributes(
            MTLFunctionStitchingGraph::alloc(),
            &NSString::from_str("fused"),
            &NSArray::from_retained_slice(&[sum]),
            Some(&product),
            &NSArray::<ProtocolObject<dyn MTLFunctionStitchingAttribute>>::new(),
        );
        let pair = MTLFunctionStitchingGraph::initWithFunctionName_nodes_outputNode_attributes(
            MTLFunctionStitchingGraph::alloc(),
            &NSString::from_str("pair"),
            &NSArray::new(),
            Some(&call("stitch_add", &[input(0), input(1)])),
            &NSArray::<ProtocolObject<dyn MTLFunctionStitchingAttribute>>::new(),
        );
        let function = |name: &str| {
            caller
                .newFunctionWithName(&NSString::from_str(name))
                .unwrap()
        };
        let descriptor = MTLStitchedLibraryDescriptor::new();
        descriptor.setFunctionGraphs(&NSArray::from_retained_slice(&[graph, pair]));
        // SAFETY: the functions are of a library of this device.
        unsafe {
            descriptor.setFunctions(&NSArray::from_retained_slice(&[
                function("stitch_add"),
                function("stitch_mul"),
            ]))
        };
        let stitched = device
            .newLibraryWithStitchedDescriptor_error(&descriptor)
            .unwrap();
        Stitched {
            caller_bytes: bytes(&caller),
            stitched_bytes: bytes(&stitched),
            device,
            caller,
            stitched,
        }
    }

    /// Where a compute pipeline links `fused` from: one of the lists of `MTLLinkedFunctions`, or
    /// none.
    const STITCH_LINKS: [Option<u32>; 3] = [
        Some(RGFX_LINKED_FUNCTIONS),
        Some(RGFX_LINKED_PRIVATE_FUNCTIONS),
        None,
    ];

    /// Metal's own answers: for each of [`STITCH_LINKS`], whether Metal makes the pipeline of the
    /// caller library's `kernel` with the stitched library's `linked` linked there, and what the
    /// pipeline writes of [`STITCH_INPUTS`].
    #[cfg(target_os = "macos")]
    fn metal_s_own_stitched_links(s: &Stitched, kernel: &str, linked: &str) -> Vec<Option<f32>> {
        use objc2_foundation::{NSArray, NSString};
        use objc2_metal::{
            MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _,
            MTLComputeCommandEncoder as _, MTLComputePipelineDescriptor, MTLDevice as _,
            MTLLibrary as _, MTLLinkedFunctions, MTLPipelineOption, MTLResourceOptions, MTLSize,
        };
        let kernel = s
            .caller
            .newFunctionWithName(&NSString::from_str(kernel))
            .unwrap();
        let fused = s
            .stitched
            .newFunctionWithName(&NSString::from_str(linked))
            .unwrap();
        STITCH_LINKS
            .iter()
            .map(|&list| {
                let d = MTLComputePipelineDescriptor::new();
                d.setComputeFunction(Some(&kernel));
                let linked = MTLLinkedFunctions::new();
                let one = NSArray::from_retained_slice(std::slice::from_ref(&fused));
                match list {
                    Some(RGFX_LINKED_FUNCTIONS) => linked.setFunctions(Some(&one)),
                    Some(_) => linked.setPrivateFunctions(Some(&one)),
                    None => {}
                }
                d.setLinkedFunctions(Some(&linked));
                let state = s
                    .device
                    .newComputePipelineStateWithDescriptor_options_reflection_error(
                        &d,
                        MTLPipelineOption::None,
                        None,
                    )
                    .ok()?;
                let input = STITCH_INPUTS.map(f32::to_le_bytes).concat();
                // SAFETY: `input` holds the length given.
                let inputs = unsafe {
                    s.device.newBufferWithBytes_length_options(
                        std::ptr::NonNull::new(input.as_ptr().cast_mut().cast()).unwrap(),
                        input.len(),
                        MTLResourceOptions::StorageModeShared,
                    )
                }
                .unwrap();
                let output = s
                    .device
                    .newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared)
                    .unwrap();
                let queue = s.device.newCommandQueue().unwrap();
                let cb = queue.commandBuffer().unwrap();
                let enc = cb.computeCommandEncoder().unwrap();
                enc.setComputePipelineState(&state);
                // SAFETY: the kernel's two buffers, at its indices.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&output), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&inputs), 0, 1);
                }
                let one = MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                };
                enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                // SAFETY: the GPU wrote the buffer's 4 bytes, and is done.
                Some(unsafe { output.contents().cast::<f32>().read() })
            })
            .collect()
    }

    /// What the guest's stitched library gets through the decoder on `P`: the two library creates
    /// the guest sends (`caller`'s bytes, then `stitched`'s), then for each of [`STITCH_LINKS`] a
    /// pipeline create of `caller`'s `kernel` linking `stitched`'s `linked`, and what each pipeline
    /// made writes of [`STITCH_INPUTS`], run on the platform; `None` for one refused.
    fn stitched_links_through_the_decoder<P: crate::platform::ApiPlatform>(
        (caller, stitched): (&[u8], &[u8]),
        kernel: &str,
        linked: &str,
    ) -> Vec<Option<f32>> {
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::types::{MtlSize, NsRange};
        use reims_vgpu_vulkan::core::platform::values::ComputePassDesc;
        use reims_vgpu_vulkan::core::raise::OnFault;
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let replies = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
        let sink_replies = Arc::clone(&replies);
        dec.set_reflection_sink(Arc::new(move |r: PipelineReply| {
            sink_replies
                .lock()
                .push((r.reflection.obj_id, r.reflection.status));
        }));
        for (obj_id, bytes) in [(1, caller), (2, stitched)] {
            let mut m = RgfxLibraryCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_LIBRARY_CREATE,
                    size: (RGFX_LIBRARY_BYTES_OFFSET as usize + bytes.len()).next_multiple_of(8)
                        as u32,
                    seqno: obj_id,
                },
                obj_id,
                byte_length: bytes.len() as u64,
                ..RgfxLibraryCreate::default()
            }
            .as_bytes()
            .to_vec();
            m.extend_from_slice(bytes);
            m.resize(m.len().next_multiple_of(8), 0);
            assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()));
        }
        let mut made = Vec::new();
        for (n, &list) in STITCH_LINKS.iter().enumerate() {
            let obj_id = 100 + n as u64;
            let mut bytes = compute_create(obj_id);
            let name = kernel.as_bytes();
            let at = bytes.len() as u32;
            bytes.extend_from_slice(name);
            bytes.resize(bytes.len().next_multiple_of(8), 0);
            let specs: Vec<LinkedSpec<'_>> = list
                .map(|list| (linked, list, 0, "", &[][..], ""))
                .into_iter()
                .collect();
            let tail = append_linked(&mut bytes, 2, &specs);
            edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
                (m.name_offset, m.name_len) = (at, name.len() as u32);
                (m.linked_offset, m.linked_count) = tail;
            });
            let decoded = dec.decode(&device, &bytes).unwrap();
            assert!(
                decoded == Ok(()) || decoded == Err(DecodeError::Refused),
                "{list:?}: {decoded:?}"
            );
            let status = replies
                .lock()
                .pop()
                .map(|(id, status)| (id == obj_id, status));
            let Some(ObjHandle::ComputePipeline(pipeline)) = dec.object(obj_id) else {
                assert_eq!(status, Some((true, RGFX_PIPELINE_REFUSED)), "{list:?}");
                made.push(None);
                continue;
            };
            assert_eq!(status, Some((true, RGFX_PIPELINE_OK)), "{list:?}");
            let buffer = |len| {
                device
                    .new_buffer_of_length(OnFault::Return, len, 0)
                    .unwrap()
                    .unwrap()
            };
            let (output, inputs) = (buffer(4), buffer(12));
            // SAFETY: the buffer is Shared and holds 12 bytes; the GPU has not started.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    STITCH_INPUTS.as_ptr(),
                    inputs.contents().as_ptr::<f32>(),
                    3,
                )
            };
            let queue = device.new_command_queue().unwrap();
            let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
            let enc = cb
                .compute_encoder_for_pass(&ComputePassDesc::default())
                .unwrap()
                .unwrap();
            let one = MtlSize::new(1, 1, 1);
            for cmd in [
                ComputeCmd::SetComputePipelineState {
                    state: Some(pipeline),
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&output), Some(&inputs)],
                    offsets: &[0, 0],
                    range: NsRange {
                        location: 0,
                        length: 2,
                    },
                },
                ComputeCmd::DispatchThreadgroups {
                    threadgroups_per_grid: one,
                    threads_per_threadgroup: one,
                },
                ComputeCmd::EndEncoding,
            ] {
                assert!(enc.encode(OnFault::Return, cmd).unwrap().recorded());
            }
            cb.commit(OnFault::Return).unwrap();
            cb.wait_until_completed(OnFault::Return).unwrap();
            // SAFETY: the GPU wrote the buffer's 4 bytes, and is done.
            made.push(Some(unsafe { output.contents().as_ptr::<f32>().read() }));
        }
        made
    }

    /// The Vulkan crate's metallibs of the shell tests' stitchable functions and of the library
    /// Metal's stitcher makes of them (that crate's build.rs, `stitched`), which a host without
    /// Metal takes.
    const COMMITTED_STITCHED: [&[u8]; 2] = [
        include_bytes!("../../../../reims-vgpu-vulkan/metallibs/stitchable.metallib"),
        include_bytes!("../../../../reims-vgpu-vulkan/metallibs/stitched.metallib"),
    ];

    /// On a Mac, a guest's stitched library is a library like any other: the library Metal's
    /// stitcher makes here, as in the guest, sent as its bytes, gives a function
    /// `stitch_caller`'s pipeline links from either list, as Metal's own does, and the pipeline
    /// writes what Metal's writes; with nothing linked, it is refused, as Metal refuses it
    #[cfg(target_os = "macos")]
    #[test]
    fn on_vulkan_made_here_a_stitched_function_links_and_computes_as_metal_s() {
        let s = stitched_on_metal();
        let metal = metal_s_own_stitched_links(&s, "stitch_caller", "fused");
        assert_eq!(metal, [Some(20.0), Some(20.0), None]);
        let made = (s.caller_bytes.as_slice(), s.stitched_bytes.as_slice());
        assert_eq!(
            stitched_links_through_the_decoder::<reims_vgpu_vulkan::RtPlatform>(
                made,
                "stitch_caller",
                "fused"
            ),
            metal
        );
    }

    /// On a Mac, a stitched function of fewer parameters than its call passes arguments links
    /// and computes: `stitch_caller_extra` calls `pair` with three arguments, Metal's stitcher
    /// makes it of the two its graph takes, and Metal's own pipeline drops the third and writes
    /// 2 + 3 from either list, as MPS's reduce_stitched calls the write_fn it stitches of two
    /// inputs with three. The library stitched here, sent as its bytes, gets the same answers
    /// through the decoder
    #[cfg(target_os = "macos")]
    #[test]
    fn on_vulkan_made_here_a_stitched_function_of_fewer_parameters_than_its_call_links_and_computes()
     {
        let s = stitched_on_metal();
        let metal = metal_s_own_stitched_links(&s, "stitch_caller_extra", "pair");
        assert_eq!(metal, [Some(5.0), Some(5.0), None]);
        let made = (s.caller_bytes.as_slice(), s.stitched_bytes.as_slice());
        assert_eq!(
            stitched_links_through_the_decoder::<reims_vgpu_vulkan::RtPlatform>(
                made,
                "stitch_caller_extra",
                "pair"
            ),
            metal
        );
    }

    /// On the Vulkan platform, a guest's stitched library gets Metal's answers
    /// (`on_vulkan_made_here_a_stitched_function_links_and_computes_as_metal_s`): the runtime
    /// links the function Metal's stitcher made like any other, from either list, and the
    /// pipeline writes 20; with nothing linked, it is refused. The one linked signature the
    /// runtime still refuses (Unsupported, Feature::Linking), a linked-constants signature on a
    /// module that still declares function constants, is not this library's: it declares none
    #[test]
    fn on_vulkan_a_stitched_function_links_and_computes_as_metal_s() {
        let [caller, stitched] = COMMITTED_STITCHED;
        assert_eq!(
            stitched_links_through_the_decoder::<reims_vgpu_vulkan::RtPlatform>(
                (caller, stitched),
                "stitch_caller",
                "fused"
            ),
            [Some(20.0), Some(20.0), None]
        );
    }

    /// On the Vulkan platform, a stitched function of fewer parameters than its call gets Metal's
    /// answers
    /// (`on_vulkan_made_here_a_stitched_function_of_fewer_parameters_than_its_call_links_and_computes`):
    /// the runtime links `pair`, made of the two parameters its graph takes, to
    /// `stitch_caller_extra`'s call of three by position, drops the third, and the pipeline writes
    /// 2 + 3 from either list; with nothing linked, it is refused
    #[test]
    fn on_vulkan_a_stitched_function_of_fewer_parameters_than_its_call_links_and_computes() {
        let [caller, stitched] = COMMITTED_STITCHED;
        assert_eq!(
            stitched_links_through_the_decoder::<reims_vgpu_vulkan::RtPlatform>(
                (caller, stitched),
                "stitch_caller_extra",
                "pair"
            ),
            [Some(5.0), Some(5.0), None]
        );
    }

    /// The Vulkan crate's metallib of a kernel that reads a function constant only where it is
    /// defined (its `optional_constant.metal`), which a host without Metal takes as a Mac does.
    const OPTIONAL_CONSTANT: &[u8] =
        include_bytes!("../../../../reims-vgpu-vulkan/metallibs/optional_constant.metallib");

    /// What [`OPTIONAL_CONSTANT`]'s `optional_constant` writes, made through the decoder on `P`
    /// from a compute create of each of `cases`' constants: `None` where the create is refused.
    fn optional_constant_through_the_decoder<P: crate::platform::ApiPlatform>(
        cases: &[&[RgfxFunctionConstant]],
    ) -> Vec<Option<i32>> {
        let creates = cases
            .iter()
            .enumerate()
            .map(|(n, constants)| {
                let mut bytes = compute_create(100 + n as u64);
                let name = b"optional_constant";
                let at = bytes.len() as u32;
                bytes.extend_from_slice(name);
                bytes.resize(bytes.len().next_multiple_of(8), 0);
                let constants_at = bytes.len() as u32;
                bytes.extend_from_slice(constants.as_bytes());
                let size = bytes.len() as u32;
                edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
                    m.header.size = size;
                    (m.name_offset, m.name_len) = (at, name.len() as u32);
                    (m.constants_offset, m.constant_count) = (constants_at, constants.len() as u32);
                });
                bytes
            })
            .collect();
        int_kernel_through_the_decoder::<P>(&[OPTIONAL_CONSTANT], creates)
    }

    /// The Vulkan crate's metallib of the kernel `linked_kernel`, which calls the visible
    /// function `linked_add_one` its library only declares (its `linked_caller.metal`).
    const LINKED_CALLER: &[u8] =
        include_bytes!("../../../../reims-vgpu-vulkan/metallibs/linked_caller.metallib");

    /// The tests' metallib of a visible function `linked_add_one` of a function constant it reads
    /// only where the constant is defined (`tests/shaders/linked_optional.metal`).
    const LINKED_OPTIONAL: &[u8] =
        include_bytes!("../../../../../tests/shaders/linked_optional.metallib");

    /// What [`LINKED_CALLER`]'s `linked_kernel` writes of 0, made through the decoder on `P` from
    /// a compute create of each of `cases`' constants for the function it links,
    /// [`LINKED_OPTIONAL`]'s `linked_add_one`, linked by its name alone (no options, no
    /// specialized name): `None` where the create is refused.
    fn linked_optional_through_the_decoder<P: crate::platform::ApiPlatform>(
        cases: &[&[RgfxFunctionConstant]],
    ) -> Vec<Option<i32>> {
        let creates = cases
            .iter()
            .enumerate()
            .map(|(n, constants)| {
                let mut bytes = compute_create(100 + n as u64);
                let name = b"linked_kernel";
                let at = bytes.len() as u32;
                bytes.extend_from_slice(name);
                bytes.resize(bytes.len().next_multiple_of(8), 0);
                let tail = append_linked(
                    &mut bytes,
                    2,
                    &[(
                        "linked_add_one",
                        RGFX_LINKED_FUNCTIONS,
                        0,
                        "",
                        constants,
                        "",
                    )],
                );
                edit_head(&mut bytes, |m: &mut RgfxComputePipelineCreate| {
                    (m.name_offset, m.name_len) = (at, name.len() as u32);
                    (m.linked_offset, m.linked_count) = tail;
                });
                bytes
            })
            .collect();
        int_kernel_through_the_decoder::<P>(&[LINKED_CALLER, LINKED_OPTIONAL], creates)
    }

    /// What the kernel of each of `creates` (compute creates of objects 100 and up, in order)
    /// writes to the first `int` of a buffer of zeros at its index 0, one thread, made through
    /// the decoder on `P` over `libraries` (objects 1 and up): `None` where the create is refused.
    fn int_kernel_through_the_decoder<P: crate::platform::ApiPlatform>(
        libraries: &[&[u8]],
        creates: Vec<Vec<u8>>,
    ) -> Vec<Option<i32>> {
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::types::{MtlSize, NsRange};
        use reims_vgpu_vulkan::core::platform::values::ComputePassDesc;
        use reims_vgpu_vulkan::core::raise::OnFault;
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let replies = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
        let sink_replies = Arc::clone(&replies);
        dec.set_reflection_sink(Arc::new(move |r: PipelineReply| {
            sink_replies
                .lock()
                .push((r.reflection.obj_id, r.reflection.status));
        }));
        for (n, bytes) in libraries.iter().enumerate() {
            let obj_id = 1 + n as u64;
            let mut m = RgfxLibraryCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_LIBRARY_CREATE,
                    size: (RGFX_LIBRARY_BYTES_OFFSET as usize + bytes.len()).next_multiple_of(8)
                        as u32,
                    seqno: obj_id,
                },
                obj_id,
                byte_length: bytes.len() as u64,
                ..RgfxLibraryCreate::default()
            }
            .as_bytes()
            .to_vec();
            m.extend_from_slice(bytes);
            m.resize(m.len().next_multiple_of(8), 0);
            assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()));
        }
        let mut made = Vec::new();
        for (n, bytes) in creates.iter().enumerate() {
            let obj_id = 100 + n as u64;
            let decoded = dec.decode(&device, bytes).unwrap();
            assert!(
                decoded == Ok(()) || decoded == Err(DecodeError::Refused),
                "create {n}: {decoded:?}"
            );
            let status = replies
                .lock()
                .pop()
                .map(|(id, status)| (id == obj_id, status));
            let Some(ObjHandle::ComputePipeline(pipeline)) = dec.object(obj_id) else {
                assert_eq!(status, Some((true, RGFX_PIPELINE_REFUSED)), "create {n}");
                made.push(None);
                continue;
            };
            assert_eq!(status, Some((true, RGFX_PIPELINE_OK)), "create {n}");
            let output = device
                .new_buffer_of_length(OnFault::Return, 4, 0)
                .unwrap()
                .unwrap();
            let queue = device.new_command_queue().unwrap();
            let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
            let enc = cb
                .compute_encoder_for_pass(&ComputePassDesc::default())
                .unwrap()
                .unwrap();
            let one = MtlSize::new(1, 1, 1);
            for cmd in [
                ComputeCmd::SetComputePipelineState {
                    state: Some(pipeline),
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&output)],
                    offsets: &[0],
                    range: NsRange {
                        location: 0,
                        length: 1,
                    },
                },
                ComputeCmd::DispatchThreadgroups {
                    threadgroups_per_grid: one,
                    threads_per_threadgroup: one,
                },
                ComputeCmd::EndEncoding,
            ] {
                assert!(enc.encode(OnFault::Return, cmd).unwrap().recorded());
            }
            cb.commit(OnFault::Return).unwrap();
            cb.wait_until_completed(OnFault::Return).unwrap();
            // SAFETY: the GPU wrote the buffer's 4 bytes, and is done.
            made.push(Some(unsafe { output.contents().as_ptr::<i32>().read() }));
        }
        made
    }

    /// The constants [`optional_constant_through_the_decoder`]'s creates send: none, as the guest
    /// sends a function made with constant values that set none of its constants, or by a
    /// descriptor without them; then its constant, an `int` (`MTLDataTypeInt`) of 5.
    fn optional_constant_cases() -> [Vec<RgfxFunctionConstant>; 2] {
        let mut value = [0; reims_vgpu_graphics::wire::RGFX_FUNCTION_CONSTANT_VALUE_BYTES];
        value[..4].copy_from_slice(&5i32.to_le_bytes());
        [
            Vec::new(),
            vec![RgfxFunctionConstant {
                index: 0,
                data_type: 29,
                value,
            }],
        ]
    }

    /// From the wire: a kernel that declares a function constant, sent with none, as the guest
    /// sends a function made with constant values that set none of its constants, is made, and
    /// reads it as undefined (7), as Metal makes one of such values; sent with it, it reads its
    /// value (5)
    #[test]
    fn on_vulkan_a_stage_function_sent_with_no_constants_is_made_with_them_undefined() {
        let cases = optional_constant_cases();
        let cases: Vec<&[RgfxFunctionConstant]> = cases.iter().map(Vec::as_slice).collect();
        assert_eq!(
            optional_constant_through_the_decoder::<reims_vgpu_vulkan::RtPlatform>(&cases),
            [Some(7), Some(5)]
        );
    }

    /// From the wire: a linked function that declares a function constant, linked by its name
    /// alone and sent with no constants, as the guest sends a function made with constant values
    /// that set none of its constants, is made, and reads it as undefined (0 + 7), as a stage's
    /// function is made; sent with it, it reads its value (0 + 5)
    #[test]
    fn on_vulkan_a_linked_function_sent_with_no_constants_is_made_with_them_undefined() {
        let cases = optional_constant_cases();
        let cases: Vec<&[RgfxFunctionConstant]> = cases.iter().map(Vec::as_slice).collect();
        assert_eq!(
            linked_optional_through_the_decoder::<reims_vgpu_vulkan::RtPlatform>(&cases),
            [Some(7), Some(5)]
        );
    }

    /// The Vulkan crate's metallib of the readers of a texture (its `ycbcr_probe.metal`), which a
    /// host without Metal takes as a Mac does.
    const PROBE_LIBRARY: &[u8] =
        include_bytes!("../../../../reims-vgpu-vulkan/metallibs/ycbcr_probe.metallib");

    /// What `kernel` of [`PROBE_LIBRARY`] reads of `texture` on `P`'s `device`, into floats: a
    /// texel for each of a grid of `grid`, with the sampler `sampler` and the probe bytes `probe`
    /// where given.
    fn kernel_reads<P: Platform>(
        device: &P::Device,
        kernel: &str,
        texture: &P::Texture,
        grid: (u64, u64),
        (sampler, probe): (Option<&P::SamplerState>, Option<&[u8]>),
    ) -> Vec<[f32; 4]> {
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
        use reims_vgpu_vulkan::core::platform::types::{MtlSize, NsRange};
        let _pool = reims_vgpu_vulkan::core::rt::Pool::here();
        let library = device.new_library(PROBE_LIBRARY).unwrap().unwrap().unwrap();
        let f = library.new_function(OnFault::Die, kernel).unwrap().unwrap();
        let state = device
            .new_compute_pipeline_state_for_function(Some(&f))
            .unwrap()
            .unwrap();
        let shared = |length: u64| {
            device
                .new_buffer_of_length(OnFault::Die, length, 0)
                .unwrap()
                .unwrap()
        };
        let length = grid.0 * grid.1 * 16;
        let out = shared(length);
        let probe = probe.map(|bytes| {
            let b = shared(bytes.len() as u64);
            // SAFETY: a Shared buffer of `bytes.len()` bytes, which no command uses yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    b.contents().as_ptr::<u8>(),
                    bytes.len(),
                )
            };
            b
        });
        let queue = device.new_command_queue().unwrap();
        let cb = queue.command_buffer(OnFault::Die).unwrap().unwrap();
        let e = cb.compute_encoder(OnFault::Die).unwrap().unwrap();
        let buffers = [Some(&out), probe.as_ref()];
        let bound = if probe.is_some() { 2 } else { 1 };
        let samplers = [sampler];
        let mut cmds = vec![
            ComputeCmd::SetComputePipelineState {
                state: Some(&state),
            },
            ComputeCmd::SetTexture {
                texture: Some(texture),
                index: 0,
            },
            ComputeCmd::SetBuffers {
                buffers: &buffers[..bound],
                offsets: &[0, 0][..bound],
                range: NsRange::new(0, bound as u64),
            },
        ];
        if sampler.is_some() {
            cmds.push(ComputeCmd::SetSamplerStates {
                samplers: &samplers,
                range: NsRange::new(0, 1),
            });
        }
        cmds.push(ComputeCmd::DispatchThreads {
            threads_per_grid: MtlSize::new(grid.0, grid.1, 1),
            threads_per_threadgroup: MtlSize::new(8, 8, 1),
        });
        cmds.push(ComputeCmd::EndEncoding);
        for cmd in cmds {
            assert!(e.encode(OnFault::Die, cmd).unwrap().recorded());
        }
        cb.commit(OnFault::Die).unwrap();
        cb.wait_until_completed(OnFault::Die).unwrap();
        assert!(cb.error().is_none(), "{:?}", cb.error());
        // SAFETY: a Shared buffer's bytes, read after the command buffer completed.
        let bytes =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), length as usize) };
        bytes
            .chunks(16)
            .map(|t| {
                std::array::from_fn(|i| f32::from_le_bytes(t[i * 4..][..4].try_into().unwrap()))
            })
            .collect()
    }

    /// A decoder on `P`'s process platform, the platform's default device, the guest's texture
    /// ids kept on it as a graphics device keeps them, and context 1's first chunk of resource ids
    /// granted. Each test runs in a process of its own, so this is the first use of the device's
    /// ids.
    fn surface_decoder<P: crate::platform::ApiPlatform>() -> (GraphicsDecoder<P>, P::Device) {
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        crate::graphics::reserve_guest_texture_ids(platform.as_ref(), &device, true);
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let grant = RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context: 1,
            chunk: 0,
        };
        assert_eq!(dec.decode(&device, grant.as_bytes()).unwrap(), Ok(()));
        (dec, device)
    }

    /// Context 1's object `n`.
    const fn context_obj(n: u64) -> u64 {
        (1 << RGFX_CONTEXT_OBJ_ID_SHIFT) | n
    }

    /// A Shared buffer of the decoder's, object `n`, holding `bytes` from its first.
    fn buffer_holding<P: Platform>(
        dec: &mut GraphicsDecoder<P>,
        device: &P::Device,
        n: u64,
        bytes: &[u8],
    ) {
        let create = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: context_obj(n),
            length: (bytes.len() as u64).next_multiple_of(0x4000),
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(device, create.as_bytes()).unwrap(), Ok(()));
        let Some(ObjHandle::Buffer(b)) = dec.object(context_obj(n)) else {
            panic!("no buffer {n}");
        };
        // SAFETY: a Shared buffer of at least `bytes.len()` bytes, which no command uses yet.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.contents().as_ptr::<u8>(), bytes.len())
        };
    }

    /// A 2D texture descriptor of the wire: `format`, `size`, one level, usage `ShaderRead`,
    /// options 0 (Shared), the identity swizzle, as WindowServer asks for its surfaces' textures.
    fn surface_desc(format: u32, (width, height): (u64, u64)) -> RgfxTextureDescriptor {
        RgfxTextureDescriptor {
            pixel_format: format,
            texture_type: 2,
            width: width as u32,
            height: height as u32,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage: 1,
            ..RgfxTextureDescriptor::default()
        }
    }

    /// The `TEXTURE_FROM_IOSURFACE` of texture `n` (resource id `n`) over plane 0 of buffer 10,
    /// at offset 0 with rows `bytes_per_row` apart, of `desc`, carrying `facts`.
    fn surface_texture_message(
        n: u64,
        desc: RgfxTextureDescriptor,
        bytes_per_row: u64,
        facts: &reims_vgpu_graphics::wire::RgfxSurfaceFacts,
    ) -> Vec<u8> {
        use reims_vgpu_graphics::wire::{RGFX_SURFACE_FACTS_OFFSET, RgfxSurfaceFacts};
        let m = RgfxTextureFromIOSurface {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                size: (RGFX_SURFACE_FACTS_OFFSET as usize + size_of::<RgfxSurfaceFacts>()) as u32,
                seqno: 0,
            },
            obj_id: context_obj(n),
            resource_id: n,
            buffer_obj_id: context_obj(10),
            offset: 0,
            bytes_per_row,
            iosurface_id: 0x40 + n as u32,
            plane: 0,
            desc,
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        };
        let mut bytes = m.as_bytes().to_vec();
        bytes.extend_from_slice(facts.as_bytes());
        bytes
    }

    /// What the guest's texture `n` of the decoder answers: its format, type, width, height,
    /// usage, resource options and storage mode, and the bits of every texel `read()` reads of it
    /// into floats.
    type TextureAnswer = ([u64; 7], Vec<[u32; 4]>);

    /// [`TextureAnswer`] of `texture`, of `size`, on `device`.
    fn texture_answer<P: Platform>(
        device: &P::Device,
        texture: &P::Texture,
        size: (u64, u64),
    ) -> TextureAnswer {
        use reims_vgpu_vulkan::core::platform::resource::{GpuResource as _, Texture as _};
        let t = texture;
        let getters = [
            t.pixel_format(),
            t.texture_type(),
            t.width(),
            t.height(),
            t.usage(),
            t.resource_options(),
            t.storage_mode(),
        ];
        let read = kernel_reads::<P>(device, "read_texels_float", t, size, (None, None));
        (getters, read.iter().map(|t| t.map(f32::to_bits)).collect())
    }

    /// The pin's textures: 16 x 8, of BGRA8 (80) over a 'BGRA' surface and of RGBA16F (115) over
    /// an 'RGhA' one, with the surfaces' OSTypes and bytes a texel.
    const PIN_CASES: [(u32, &[u8; 4], u64); 2] = [(80, b"BGRA", 4), (115, b"RGhA", 8)];

    /// The pin's size, and its rows: the bundle's copy of a surface without planes lays its rows
    /// 256 bytes apart (`alignUp(IOSurfaceGetBytesPerRow, 256)`).
    const PIN_SIZE: (u64, u64) = (16, 8);
    const PIN_ROW: u64 = 256;

    /// The pin's bytes: each a value of its place, every row whole, so a half's bits are no NaN
    /// (RGBA16F's exponents stay below 31).
    fn pin_bytes() -> Vec<u8> {
        (0..PIN_ROW * PIN_SIZE.1)
            .map(|i| ((i * 37 + i / 7) % 0x7b) as u8)
            .collect()
    }

    /// What a texture of each of [`PIN_CASES`] over a surface without planes answers through
    /// the decoder on `P`, both ways over the guest's copy of the surface, at offset 0 with rows
    /// [`PIN_ROW`] apart, options 0 (Shared): by today's buffer creator (`TEXTURE_FROM_BUFFER`),
    /// and by the IOSurface creator (`TEXTURE_FROM_IOSURFACE`, its facts saying no planes).
    fn surface_textures_without_planes<P: crate::platform::ApiPlatform>() -> Vec<[TextureAnswer; 2]>
    {
        use reims_vgpu_graphics::wire::RgfxSurfaceFacts;
        let (mut dec, device) = surface_decoder::<P>();
        buffer_holding(&mut dec, &device, 10, &pin_bytes());
        let answer = |dec: &GraphicsDecoder<P>, n: u64| {
            let Some(ObjHandle::Texture(t)) = dec.object(context_obj(n)) else {
                panic!("no texture {n}");
            };
            texture_answer::<P>(&device, t, PIN_SIZE)
        };
        let mut answers = Vec::new();
        for (k, &(format, ostype, texel)) in PIN_CASES.iter().enumerate() {
            let (n, desc) = (11 + 2 * k as u64, surface_desc(format, PIN_SIZE));
            let from_buffer = RgfxTextureFromBuffer {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_TEXTURE_FROM_BUFFER,
                    size: size_of::<RgfxTextureFromBuffer>() as u32,
                    seqno: 0,
                },
                obj_id: context_obj(n),
                resource_id: n,
                buffer_obj_id: context_obj(10),
                offset: 0,
                bytes_per_row: PIN_ROW,
                desc,
            };
            assert_eq!(dec.decode(&device, from_buffer.as_bytes()).unwrap(), Ok(()));
            let facts = RgfxSurfaceFacts {
                surface_pixel_format: u32::from_be_bytes(*ostype),
                plane_count: 0,
                width: PIN_SIZE.0 as u32,
                height: PIN_SIZE.1 as u32,
                ..RgfxSurfaceFacts::default()
            };
            assert!(PIN_SIZE.0 * texel <= PIN_ROW);
            let m = surface_texture_message(n + 1, desc, PIN_ROW, &facts);
            assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()), "{format}");
            answers.push([answer(&dec, n), answer(&dec, n + 1)]);
        }
        answers
    }

    /// The 505 texture's size (WindowServer's is 3840 x 2160; the layout is the same at any
    /// size), and the bundle's copy of its 'x420' surface: plane 0 at 0, plane 1 at
    /// [`YCBCR_CHROMA_AT`], each row `alignUp(IOSurfaceGetBytesPerRowOfPlane(k), 256)` apart, and
    /// each plane at a multiple of 256.
    const YCBCR_SIZE: (u64, u64) = (16, 8);
    const YCBCR_ROW: u64 = 256;
    const YCBCR_CHROMA_AT: u64 = YCBCR_ROW * YCBCR_SIZE.1;

    /// The bundle's copy of the 505 texture's surface: 10-bit luma codes in the top bits of 16-bit
    /// samples, then interleaved Cb and Cr codes, one pair per 2 x 2 block, of a fixed noise.
    fn ycbcr_bytes() -> Vec<u8> {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut code = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 20) % 1024) as u16
        };
        let (width, height) = YCBCR_SIZE;
        let mut bytes = vec![0u8; (YCBCR_CHROMA_AT + YCBCR_ROW * height / 2) as usize];
        let mut put = |at: u64, code: u16| {
            let at = at as usize;
            bytes[at..at + 2].copy_from_slice(&(code << 6).to_le_bytes());
        };
        for y in 0..height {
            for x in 0..width {
                put(y * YCBCR_ROW + x * 2, code());
            }
        }
        for y in 0..height / 2 {
            for x in 0..width / 2 {
                let at = YCBCR_CHROMA_AT + y * YCBCR_ROW + x * 4;
                put(at, code());
                put(at + 2, code());
            }
        }
        bytes
    }

    /// The probe WindowServer's composite is like: a linear sample in normalized coordinates of an
    /// 8 x 5 grid of positions from (0.375, 0.375) texels, 1.875 apart, which meet each weight
    /// between two texels of a multiple of 1/8 and the edges.
    const YCBCR_GRID: (u64, u64) = (8, 5);

    /// [`YCBCR_GRID`]'s bytes (`Probe` in `ycbcr_probe.metal`).
    fn ycbcr_probe() -> Vec<u8> {
        let floats = [0.375f32, 0.375, 1.875, 1.875].map(f32::to_le_bytes);
        let words = [YCBCR_GRID.0 as u32, YCBCR_GRID.1 as u32, 1, 0].map(u32::to_le_bytes);
        [floats.concat(), words.concat()].concat()
    }

    /// The linear, clamp-to-edge sampler of normalized coordinates the probe samples through.
    fn linear_sampler<P: Platform>(device: &P::Device) -> P::SamplerState {
        let desc = SamplerDesc {
            min_filter: Some(1),
            mag_filter: Some(1),
            s_address_mode: Some(0),
            t_address_mode: Some(0),
            normalized_coordinates: Some(true),
            ..SamplerDesc::default()
        };
        device.new_sampler_state(&desc).unwrap().unwrap()
    }

    /// What a texture of 505 over the bundle's copy of an 'x420' surface of BT.2020
    /// ([`ycbcr_bytes`]) samples through the probe ([`ycbcr_probe`]) through the decoder on `P`,
    /// with the surface's facts in its `TEXTURE_FROM_IOSURFACE`; `None` where the create is
    /// refused.
    fn ycbcr_through_the_decoder<P: crate::platform::ApiPlatform>() -> Option<Vec<[f32; 4]>> {
        use reims_vgpu_graphics::wire::{RGFX_YCBCR_MATRIX_ITU_R_2020, RgfxSurfaceFacts};
        let (mut dec, device) = surface_decoder::<P>();
        buffer_holding(&mut dec, &device, 10, &ycbcr_bytes());
        let facts = RgfxSurfaceFacts {
            surface_pixel_format: u32::from_be_bytes(*b"x420"),
            plane_count: 2,
            width: YCBCR_SIZE.0 as u32,
            height: YCBCR_SIZE.1 as u32,
            chroma_offset: YCBCR_CHROMA_AT,
            chroma_bytes_per_row: YCBCR_ROW,
            ycbcr_matrix: RGFX_YCBCR_MATRIX_ITU_R_2020,
            reserved_24: 0,
        };
        let m = surface_texture_message(11, surface_desc(505, YCBCR_SIZE), YCBCR_ROW, &facts);
        match dec.decode(&device, &m).unwrap() {
            Ok(()) => {}
            Err(DecodeError::Refused) => return None,
            Err(e) => panic!("{e:?}"),
        }
        let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
            panic!("no texture");
        };
        let sampler = linear_sampler::<P>(&device);
        let probe = ycbcr_probe();
        let read = (Some(&sampler), Some(&probe[..]));
        Some(kernel_reads::<P>(
            &device,
            "sample_texels_float",
            t,
            YCBCR_GRID,
            read,
        ))
    }

    /// Metal's answer to [`ycbcr_through_the_decoder`]'s probe of the same bytes over a real
    /// 'x420' surface of BT.2020, recorded on an Apple M3 Max under macOS 27.0.1: each sample's
    /// red, green and blue, as their bits, in the grid's rows; every alpha is 1. What the 505
    /// texture's samples on the Vulkan platform are compared with
    /// ([`on_vulkan_rt_s_505_texture_samples_metal_s_within_its_recorded_bound`]).
    const METAL_505: [[u32; 3]; 40] = [
        [0x3f800000, 0x3f16c000, 0x00000000],
        [0x3e1b8000, 0x3f0d0000, 0x3e398000],
        [0x3e88c000, 0x3eec4000, 0x3db10000],
        [0x3f800000, 0x3f14e000, 0x3f27e000],
        [0x3f53e000, 0x3cb80000, 0x3ed20000],
        [0x3f480000, 0x3dbf0000, 0x3dfb0000],
        [0x3f65e000, 0x3ef44000, 0x3f0b8000],
        [0x3f6d6000, 0x3f6c8000, 0x3f130000],
        [0x3f3ec000, 0x00000000, 0x3e1b8000],
        [0x3f0e0000, 0x3e8e4000, 0x3ecdc000],
        [0x3f22a000, 0x3f65a000, 0x3f672000],
        [0x3e980000, 0x3e320000, 0x3f050000],
        [0x3f1e4000, 0x3e9b0000, 0x3f0b0000],
        [0x3f6e6000, 0x3f368000, 0x3f2a2000],
        [0x3f16c000, 0x3df50000, 0x3e960000],
        [0x3f452000, 0x3f0c2000, 0x3dc50000],
        [0x3f788000, 0x3ec14000, 0x3f4b8000],
        [0x3f7c0000, 0x3e91c000, 0x3f07e000],
        [0x3ef34000, 0x3ebe0000, 0x3f154000],
        [0x3f0a8000, 0x3ec24000, 0x3f1fc000],
        [0x3f104000, 0x3f04e000, 0x3f3e4000],
        [0x3dc30000, 0x3f274000, 0x3f36a000],
        [0x3e3e8000, 0x3e960000, 0x3f366000],
        [0x3f7fa000, 0x3ed68000, 0x3f2fe000],
        [0x3f6b4000, 0x3e438000, 0x3f31a000],
        [0x3f498000, 0x3d8b0000, 0x3f17e000],
        [0x3f460000, 0x3eb3c000, 0x3f5da000],
        [0x3edb0000, 0x3e938000, 0x3eb60000],
        [0x3eb48000, 0x3f2e4000, 0x3f208000],
        [0x3ccc0000, 0x3f08a000, 0x3f58c000],
        [0x3eaf0000, 0x3f29c000, 0x3f474000],
        [0x3f000000, 0x3f2f4000, 0x3f236000],
        [0x3f0d8000, 0x00000000, 0x3f466000],
        [0x3f444000, 0x3dea0000, 0x3f800000],
        [0x3f518000, 0x3ea74000, 0x3f800000],
        [0x3e1f0000, 0x3e6d0000, 0x3eb38000],
        [0x00000000, 0x3eb90000, 0x3e7f0000],
        [0x3d3c0000, 0x3e9c0000, 0x3f026000],
        [0x3e924000, 0x3f036000, 0x3e790000],
        [0x3e728000, 0x3f800000, 0x3f194000],
    ];

    /// On the Vulkan platform, a texture of BGRA8 or RGBA16F over the guest's copy of a surface
    /// without planes answers by the runtime's IOSurface creator what it answers by the buffer's
    /// creator, as Metal's own two creators answer alike
    #[test]
    fn on_vulkan_surface_textures_without_planes_are_the_buffer_s() {
        let answers = surface_textures_without_planes::<reims_vgpu_vulkan::RtPlatform>();
        for (&(format, ..), [from_buffer, from_surface]) in PIN_CASES.iter().zip(&answers) {
            assert_eq!(from_buffer, from_surface, "{format}");
        }
    }

    /// The shared surface's size, its copy's rows, and the composite's target, whose size
    /// `render_ftex` takes (8 x 8): a copy of the bundle's lays a surface without planes in one
    /// block of the region, its rows 256 bytes apart, which every process holding the surface lies
    /// over (docs/graphics-kext/design.md, Decided 14, "The copy").
    const SHARED_SIZE: (u64, u64) = (32, 16);
    const SHARED_ROW: u64 = 256;
    const SHARED_BLOCK: u64 = 0x4000;
    const COMPOSITE_SIZE: u64 = 8;

    /// Where the shared surface's bytes lie ([`shared_surface_composites`]): in a block of the
    /// region both contexts hold, the bundle's copy of the surface; or in guest RAM, the surface's
    /// own pages, which a block both hold names (`SURFACE_PAGES`) and each lies over
    /// (`BUFFER_OVER_SURFACE_PAGES`).
    #[derive(Clone, Copy, Debug)]
    enum SharedPath {
        Copy,
        InPlace,
    }

    /// Context `context`'s object `n`.
    const fn object_of(context: u64, n: u64) -> u64 {
        (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n
    }

    /// A rectangle of texels, [x0, x1) x [y0, y1), and its premultiplied colour. Every component
    /// is 0, 1/8, 1/4, 3/4 or 1: a half holds each exactly, and each is an 8-bit code with no tie
    /// between two (0, 32, 64, 191, 255).
    type SharedRect = ([u64; 4], [f32; 4]);

    /// What the surface holds at each step: a colour over the whole of it, then rectangles over
    /// that, among them some on each edge row and column and in each corner, where a clamped read
    /// lands. Steps 0 and 3 are the guest's CPU's writes into the copy; 1 and 2 are drawn in the
    /// first context.
    fn shared_step(step: usize) -> ([f32; 4], Vec<SharedRect>) {
        let (w, h) = SHARED_SIZE;
        match step {
            0 => (
                [0.0, 0.0, 0.125, 1.0],
                vec![([8, 24, 4, 12], [0.125, 0.25, 0.0, 0.25])],
            ),
            1 => (
                [0.25, 0.125, 0.75, 1.0],
                vec![
                    ([5, 19, 3, 11], [0.75, 0.25, 0.125, 0.75]),
                    ([0, 4, 0, 2], [1.0, 0.0, 0.0, 1.0]),
                    ([w - 3, w, 0, 3], [0.0, 1.0, 0.0, 1.0]),
                    ([0, 3, h - 3, h], [0.0, 0.0, 1.0, 1.0]),
                    ([w - 4, w, h - 2, h], [1.0, 1.0, 1.0, 1.0]),
                    ([0, w, 7, 8], [0.125, 0.125, 0.125, 0.25]),
                    ([16, 17, 0, h], [0.0, 0.25, 0.25, 0.25]),
                ],
            ),
            2 => (
                [0.75, 0.75, 0.25, 0.75],
                vec![
                    ([0, w, 0, 1], [0.0, 0.125, 1.0, 1.0]),
                    ([0, 1, 0, h], [1.0, 0.75, 0.0, 1.0]),
                    ([0, w, h - 1, h], [0.25, 0.0, 0.25, 0.25]),
                    ([w - 1, w, 0, h], [0.125, 0.0, 0.0, 0.125]),
                    ([10, 30, 6, 13], [0.0, 0.0, 0.0, 0.0]),
                ],
            ),
            _ => (
                [1.0, 1.0, 1.0, 1.0],
                vec![
                    ([0, 2, 0, 2], [0.0, 0.0, 0.0, 1.0]),
                    ([w - 2, w, h - 2, h], [0.25, 0.25, 0.25, 0.25]),
                    ([12, 20, 0, h], [0.75, 0.0, 0.75, 0.75]),
                ],
            ),
        }
    }

    /// The colour of texel (`x`, `y`) at `step`: the last rectangle over it, else the step's
    /// colour.
    fn shared_texel(step: usize, x: u64, y: u64) -> [f32; 4] {
        let (clear, rects) = shared_step(step);
        rects
            .iter()
            .rev()
            .find(|([x0, x1, y0, y1], _)| (*x0..*x1).contains(&x) && (*y0..*y1).contains(&y))
            .map_or(clear, |&(_, colour)| colour)
    }

    /// The bits of the half `v` is, for a `v` a half holds exactly.
    fn exact_half(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let bits = v.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        assert!(
            bits & 0x1fff == 0 && (1..31).contains(&exponent),
            "{v} is no half"
        );
        ((bits >> 16) & 0x8000) as u16 | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
    }

    /// The copy's bytes at `step`, of BGRA8 (80) or RGBA16F (115): every texel in its row, the
    /// bytes past each row's texels 0.
    fn shared_bytes(format: u32, step: usize) -> Vec<u8> {
        let (w, h) = SHARED_SIZE;
        let mut bytes = vec![0u8; (SHARED_ROW * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let [r, g, b, a] = shared_texel(step, x, y);
                let texel: Vec<u8> = match format {
                    80 => [b, g, r, a].map(|v| (v * 255.0).round() as u8).to_vec(),
                    _ => [r, g, b, a].map(exact_half).as_bytes().to_vec(),
                };
                let at = (y * SHARED_ROW) as usize + x as usize * texel.len();
                bytes[at..at + texel.len()].copy_from_slice(&texel);
            }
        }
        bytes
    }

    /// One op of a command buffer: its header, then its body.
    fn shared_op(tag: u16, body: &[u8]) -> Vec<u8> {
        use reims_vgpu_graphics::ops::RgfxOpHeader;
        let mut v = RgfxOpHeader {
            tag,
            flags: 0,
            len: u32::try_from(8 + body.len()).unwrap(),
        }
        .as_bytes()
        .to_vec();
        v.extend_from_slice(body);
        v
    }

    /// The `COMMAND_BUFFER` of `ops` on context `context`'s queue (its object 1), command buffer
    /// `cb` of it, the queue's `seqno`th.
    fn shared_command_buffer(context: u64, cb: u64, seqno: u64, ops: &[u8]) -> Vec<u8> {
        use reims_vgpu_graphics::ops::{RGFX_COMMAND_BUFFER_OPS_OFFSET, RgfxCommandBuffer};
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_COMMAND_BUFFER,
                size: u32::try_from(RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len()).unwrap(),
                seqno,
            },
            queue_obj_id: object_of(context, 1),
            cb_obj_id: object_of(context, cb),
            op_bytes: ops.len() as u64,
        };
        let mut message = m.as_bytes().to_vec();
        message.extend_from_slice(ops);
        message
    }

    /// A render pass's ops over `target` of `size`, cleared to `clear`, with the pipeline
    /// `pipeline`, each draw a strip of 4 vertices at a 64-byte slot of buffer `positions`
    /// (`render_vbuf`'s buffer 0), its colour a 16-byte slot of buffer `colours` (its buffer 1),
    /// and, where given, fragment texture 0 and sampler 0.
    fn shared_pass(
        target: u64,
        size: (u64, u64),
        clear: [f32; 4],
        pipeline: u64,
        (positions, colours): (u64, u64),
        draws: &[(u64, u64)],
        sampled: Option<(u64, u64)>,
    ) -> Vec<u8> {
        use reims_vgpu_graphics::ops::render::{
            RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES,
            RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE, RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RGFX_OP_RENDER_SET_VERTEX_BUFFER, RgfxOpDrawPrimitives, RgfxOpSetFragmentSamplerStates,
            RgfxOpSetFragmentTexture, RgfxOpSetRenderPipelineState, RgfxOpSetVertexBuffer,
            RgfxSamplerBinding,
        };
        use reims_vgpu_graphics::ops::{
            RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END, RGFX_PASS_FLAG_RT_SIZE,
            RgfxRenderPassColorAttachment, RgfxRenderPassDesc,
        };
        let desc = RgfxRenderPassDesc {
            color_count: 1,
            flags: RGFX_PASS_FLAG_RT_SIZE,
            render_target_width: size.0 as u32,
            render_target_height: size.1 as u32,
            ..RgfxRenderPassDesc::default()
        };
        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: target,
            // Clear, then Store.
            load_action: 2,
            store_action: 1,
            clear_color_bits: clear.map(|v| f64::from(v).to_bits()),
            ..RgfxRenderPassColorAttachment::default()
        };
        let mut begin = desc.as_bytes().to_vec();
        begin.extend_from_slice(color.as_bytes());
        let mut ops = shared_op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin);
        let state = RgfxOpSetRenderPipelineState {
            pipeline_obj_id: pipeline,
        };
        ops.extend(shared_op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            state.as_bytes(),
        ));
        if let Some((texture, sampler)) = sampled {
            let texture = RgfxOpSetFragmentTexture {
                texture_obj_id: texture,
                index: 0,
            };
            ops.extend(shared_op(
                RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
                texture.as_bytes(),
            ));
            let mut samplers = RgfxOpSetFragmentSamplerStates {
                range_location: 0,
                range_length: 1,
            }
            .as_bytes()
            .to_vec();
            samplers.extend_from_slice(
                RgfxSamplerBinding {
                    sampler_obj_id: sampler,
                }
                .as_bytes(),
            );
            ops.extend(shared_op(
                RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES,
                &samplers,
            ));
        }
        for &(quad, colour) in draws {
            for (buffer, offset, index) in [(positions, quad * 64, 0), (colours, colour * 16, 1)] {
                let set = RgfxOpSetVertexBuffer {
                    buffer_obj_id: buffer,
                    offset,
                    index,
                };
                ops.extend(shared_op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, set.as_bytes()));
            }
            // A triangle strip.
            let draw = RgfxOpDrawPrimitives {
                primitive_type: 4,
                vertex_start: 0,
                vertex_count: 4,
            };
            ops.extend(shared_op(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()));
        }
        ops.extend(shared_op(RGFX_OP_ENCODER_END, &[]));
        ops
    }

    /// The 4 positions of a strip over texels [x0, x1) x [y0, y1) of a target of `size`, in
    /// normalized device coordinates (y up, row 0 at the top), each edge on a texel's.
    fn shared_quad([x0, x1, y0, y1]: [u64; 4], (w, h): (u64, u64)) -> [f32; 16] {
        let x = |v: u64| -1.0 + 2.0 * v as f32 / w as f32;
        let y = |v: u64| 1.0 - 2.0 * v as f32 / h as f32;
        [
            x(x0),
            y(y0),
            0.0,
            1.0,
            x(x1),
            y(y0),
            0.0,
            1.0,
            x(x0),
            y(y1),
            0.0,
            1.0,
            x(x1),
            y(y1),
            0.0,
            1.0,
        ]
    }

    /// A Shared buffer of `device` holding `bytes`.
    fn shared_buffer<P: Platform>(device: &P::Device, bytes: &[u8]) -> P::Buffer {
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        let length = (bytes.len() as u64).next_multiple_of(0x4000);
        let buffer = device
            .new_buffer_of_length(OnFault::Die, length, 0)
            .unwrap()
            .unwrap();
        // SAFETY: a Shared buffer of at least `bytes.len()` bytes, which no command uses yet.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buffer.contents().as_ptr::<u8>(),
                bytes.len(),
            )
        };
        buffer
    }

    /// The probe's minified linear read of the surface: 8 x 6 positions from texel (0, 0), the
    /// last at (32, 15), each about 4.6 texels from the next across and 3 down, so the first and
    /// last of each row and column lie on the surface's edges and each corner is read.
    fn shared_probe() -> (u64, u64, Vec<u8>) {
        let (columns, rows) = (8u32, 6u32);
        let floats = [0.0f32, 0.0, 32.0 / 7.0, 3.0].map(f32::to_le_bytes);
        let words = [columns, rows, 1, 0].map(u32::to_le_bytes);
        (
            u64::from(columns),
            u64::from(rows),
            [floats.concat(), words.concat()].concat(),
        )
    }

    /// What `texture` of the decoder answers at a step: every texel `read()` reads, the probe's
    /// samples through `sampler` ([`shared_probe`]), as their bits.
    fn shared_reads<P: Platform>(
        device: &P::Device,
        texture: &P::Texture,
        sampler: &P::SamplerState,
    ) -> [Vec<[u32; 4]>; 2] {
        let (columns, rows, probe) = shared_probe();
        let read = kernel_reads::<P>(
            device,
            "read_texels_float",
            texture,
            SHARED_SIZE,
            (None, None),
        );
        let sampled = kernel_reads::<P>(
            device,
            "sample_texels_float",
            texture,
            (columns, rows),
            (Some(sampler), Some(&probe[..])),
        );
        [read, sampled].map(|v| v.iter().map(|t| t.map(f32::to_bits)).collect())
    }

    /// A surface drawn on one context's queue and composited on another's, as an app's layer or
    /// WindowServer's own capture is drawn and then read as a backdrop, through the decoder on
    /// `P`, of `format` over a surface of `ostype`, its bytes where `path` lays them: each context
    /// has its own buffer over them (`BUFFER_OVER_HOST_MEMORY` over the copy's block, or
    /// `BUFFER_OVER_SURFACE_PAGES` over the block that names its pages) and its own texture over
    /// the buffer (`TEXTURE_FROM_IOSURFACE`), the first's a render target. At each step the
    /// surface takes new contents (the guest's CPU writes its bytes, or the first context draws
    /// it and its command buffer completes), and then the second context's command buffer
    /// composites it: a linear, minified read of the whole surface, clamped at its edges, over a
    /// target cleared to another colour, the target's border left uncovered. The same composite
    /// of a texture over a block the CPU wrote with what the surface should hold, made fresh for
    /// the step, is the reference. In place, the surface's pages are whole host pages, and the
    /// bytes past its own must stay as they were. `Err` says the first difference.
    fn shared_surface_composites<P: crate::platform::ApiPlatform>(
        format: u32,
        ostype: &[u8; 4],
        path: SharedPath,
    ) -> Result<(), String> {
        use std::sync::mpsc;
        use std::time::Duration;

        use reims_vgpu_graphics::wire::{
            RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, RGFX_CMD_SURFACE_PAGES,
            RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CURSOR_SPAN, RGFX_STATUS_OK,
            RgfxBufferOverSurfacePages, RgfxPageRun, RgfxSurfaceFacts, RgfxSurfacePages,
        };
        use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;

        use super::surface_pages::costs::{RAM, guest_ram};

        const STEPS: usize = 4;
        let blocks = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
        assert!(blocks.is_multiple_of(SHARED_BLOCK));
        // The shared block, then one reference block a step.
        let block_at = |k: u64| blocks + k * SHARED_BLOCK;
        let size = block_at(1 + STEPS as u64) + RGFX_CURSOR_SPAN;
        let platform = P::process();
        let region = Arc::new(crate::platform::test_region(&*platform, size as usize));
        let device = platform.metal_device(None).unwrap();
        crate::graphics::reserve_guest_texture_ids(platform.as_ref(), &device, true);
        // The guest's RAM, where the surface lies in place: mapped until it and the last lease on
        // it, which the decoder, its views and the platform's imports hold, have gone.
        let mut ram = None;
        let mut dec = GraphicsDecoder::<P>::new(Arc::clone(&platform), Arc::clone(&region));
        let (tx, completed) = mpsc::channel();
        let tx = reims_vgpu_vulkan::core::sync::Mutex::new(tx);
        dec.set_completion_sink(Arc::new(move |m| {
            let _ = tx.lock().send(m);
        }));
        // The first context draws, the second composites; each holds its resource ids.
        let (drawer, compositor) = (1u64, 2u64);
        dec.hold_resource_ids(drawer as u32, 0);
        dec.hold_resource_ids(compositor as u32, 1);
        let id_base = |context: u64| (context - 1) * RGFX_RESOURCE_ID_CHUNK;
        for context in [drawer, compositor] {
            region.share(context as u32, block_at(0), SHARED_BLOCK);
        }
        for k in 0..STEPS as u64 {
            region.grant(compositor as u32, block_at(1 + k), SHARED_BLOCK);
        }
        // Where the surface's bytes lie: in the shared block, a copy; or in guest RAM, which the
        // shared block names, in place: three host pages into the RAM, the surface's whole pages,
        // the bytes past its own a sentinel no step may change.
        let page = platform.vm().page_size().max(4096);
        let own = SHARED_ROW * SHARED_SIZE.1;
        let length = own.next_multiple_of(page);
        // Every byte of the RAM is this until written.
        const SENTINEL: u8 = 0x5a;
        let surface: *mut u8 = match path {
            // SAFETY: the shared block's bytes, in the region, which outlives every use here.
            SharedPath::Copy => unsafe { region.base().add(block_at(0) as usize) },
            SharedPath::InPlace => {
                let r = ram.insert(guest_ram(16 * page, true));
                let lease = r.lease(platform.guest_memory(&r.map));
                let core = CoreMemoryMap::new(Arc::clone(&platform), &r.map.to_core())
                    .expect("a memory map");
                dec.set_guest_memory(core, lease);
                if !dec.surface_pages_available() {
                    return Err(format!("no views of guest RAM on a host page of {page:#x}"));
                }
                // SAFETY: three pages into the RAM's `16 * page` bytes, which `ram` keeps mapped.
                unsafe { r.at.add((3 * page) as usize) }
            }
        };
        // SAFETY: `length` bytes at `surface`, which no command uses yet.
        let write_surface = |bytes: &[u8]| unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), surface, bytes.len())
        };
        // SAFETY: as above; read once the commands that wrote them completed.
        let read_surface =
            |n: u64| unsafe { std::slice::from_raw_parts(surface, n as usize).to_vec() };
        write_surface(&shared_bytes(format, 0));
        if let SharedPath::InPlace = path {
            let blocks = RgfxSurfacePages {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_SURFACE_PAGES,
                    size: 0,
                    seqno: 0,
                },
                context: compositor as u32,
                run_count: 1,
                block_offset: block_at(0),
                block_size: SHARED_BLOCK,
                runs_offset: block_at(0) + SHARED_BLOCK / 2,
                length,
            };
            let runs = [RgfxPageRun {
                address: RAM + 3 * page,
                length,
            }];
            dec.set_context(None);
            let answer = dec.surface_pages(&device, &blocks, &runs, 0);
            if answer != RGFX_STATUS_OK {
                return Err(format!(
                    "the surface's pages in place were answered {answer}"
                ));
            }
        }

        let decode = |dec: &mut GraphicsDecoder<P>, context: u64, message: &[u8]| {
            dec.set_context(Some(context as u32));
            let done = dec.decode(&device, message).unwrap();
            assert_eq!(
                done,
                Ok(()),
                "context {context}'s message {:?}",
                &message[..8]
            );
        };
        let insert = |dec: &mut GraphicsDecoder<P>, obj_id: u64, handle: ObjHandle<P>| {
            dec.set_context(Some((obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32));
            assert_eq!(dec.insert(obj_id, handle).unwrap(), Ok(()));
        };
        let over_block = |obj_id: u64, region_offset: u64| RgfxBufferOverHostMemory {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
                size: size_of::<RgfxBufferOverHostMemory>() as u32,
                seqno: 0,
            },
            obj_id,
            region_offset,
            length: SHARED_BLOCK,
            ..RgfxBufferOverHostMemory::default()
        };
        let facts = RgfxSurfaceFacts {
            surface_pixel_format: u32::from_be_bytes(*ostype),
            plane_count: 0,
            width: SHARED_SIZE.0 as u32,
            height: SHARED_SIZE.1 as u32,
            ..RgfxSurfaceFacts::default()
        };
        // Texture `n` of `context` over its buffer `buffer`, of surface `surface`, with `usage`.
        let over_surface = |context: u64, n: u64, buffer: u64, surface: u32, usage: u32| {
            use reims_vgpu_graphics::wire::RGFX_SURFACE_FACTS_OFFSET;
            let m = RgfxTextureFromIOSurface {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                    size: (RGFX_SURFACE_FACTS_OFFSET as usize + size_of::<RgfxSurfaceFacts>())
                        as u32,
                    seqno: 0,
                },
                obj_id: object_of(context, n),
                resource_id: id_base(context) + n,
                buffer_obj_id: object_of(context, buffer),
                offset: 0,
                bytes_per_row: SHARED_ROW,
                iosurface_id: surface,
                plane: 0,
                desc: RgfxTextureDescriptor {
                    usage,
                    ..surface_desc(format, SHARED_SIZE)
                },
                writers_offset: RGFX_SURFACE_NO_WRITERS,
            };
            let mut bytes = m.as_bytes().to_vec();
            bytes.extend_from_slice(facts.as_bytes());
            bytes
        };
        // `MTLTextureUsageShaderRead`, and `| RenderTarget`.
        let (sampled, target) = (1u32, 1u32 | 4);
        const SURFACE: u32 = 0x51;

        // Each context's queue, its buffer over the shared block and its texture over that, the
        // compositor's first, as WindowServer's backdrop texture outlives the frames drawn into
        // its surface.
        for context in [compositor, drawer] {
            let queue = RgfxQueueCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_QUEUE_CREATE,
                    size: size_of::<RgfxQueueCreate>() as u32,
                    seqno: 0,
                },
                obj_id: object_of(context, 1),
                ..RgfxQueueCreate::default()
            };
            decode(&mut dec, context, queue.as_bytes());
            match path {
                SharedPath::Copy => {
                    let buffer = over_block(object_of(context, 10), block_at(0));
                    decode(&mut dec, context, buffer.as_bytes());
                }
                SharedPath::InPlace => {
                    let buffer = RgfxBufferOverSurfacePages {
                        header: RgfxMsgHeader {
                            r#type: RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
                            size: size_of::<RgfxBufferOverSurfacePages>() as u32,
                            seqno: 0,
                        },
                        obj_id: object_of(context, 10),
                        block_offset: block_at(0),
                        block_size: SHARED_BLOCK,
                        length,
                        ..RgfxBufferOverSurfacePages::default()
                    };
                    decode(&mut dec, context, buffer.as_bytes());
                }
            }
            let usage = if context == drawer { target } else { sampled };
            decode(
                &mut dec,
                context,
                &over_surface(context, 11, 10, SURFACE, usage),
            );
        }

        // The drawer's pipeline (flat colours, no blending) and its quads: one strip a rectangle
        // of each drawn step, and the colours of each.
        let pipeline = |fragment: &str, color: ColorAttachmentDesc| {
            let vertex = super::draw_cost::fixture::<P>(&device, "render_vbuf");
            let fragment = super::draw_cost::fixture::<P>(&device, fragment);
            device
                .new_render_pipeline_state_full(&FullRenderPipelineDesc {
                    colors: vec![(0, color)],
                    ..FullRenderPipelineDesc::new(&vertex, Some(&fragment))
                })
                .unwrap()
                .unwrap()
        };
        let flat = ColorAttachmentDesc {
            pixel_format: u64::from(format),
            ..ColorAttachmentDesc::default()
        };
        let mut quads = Vec::new();
        let mut colours = Vec::new();
        let mut draws = vec![Vec::new(); STEPS];
        for (step, step_draws) in draws
            .iter_mut()
            .enumerate()
            .filter(|(s, _)| *s == 1 || *s == 2)
        {
            for (rect, colour) in shared_step(step).1 {
                step_draws.push((quads.len() as u64, colours.len() as u64));
                quads.push(shared_quad(rect, SHARED_SIZE));
                colours.push(colour);
            }
        }
        let positions = shared_buffer::<P>(&device, quads.as_bytes());
        let colours = shared_buffer::<P>(&device, colours.as_bytes());
        insert(
            &mut dec,
            object_of(drawer, 20),
            ObjHandle::RenderPipeline(pipeline("render_color", flat)),
        );
        insert(
            &mut dec,
            object_of(drawer, 21),
            ObjHandle::Buffer(positions),
        );
        insert(&mut dec, object_of(drawer, 22), ObjHandle::Buffer(colours));

        // The compositor's pipeline (the source over the target), its quad (the target less a
        // border of one texel), its sampler, and its two targets: one the surface is composited
        // into, one the reference is.
        let composite = (COMPOSITE_SIZE, COMPOSITE_SIZE);
        let inset = shared_quad([1, COMPOSITE_SIZE - 1, 1, COMPOSITE_SIZE - 1], composite);
        let backdrop = [0.0f32, 0.125, 0.25, 1.0];
        let over = super::draw_cost::over(u64::from(format));
        insert(
            &mut dec,
            object_of(compositor, 20),
            ObjHandle::RenderPipeline(pipeline("render_ftex", over)),
        );
        insert(
            &mut dec,
            object_of(compositor, 21),
            ObjHandle::Buffer(shared_buffer::<P>(&device, inset.as_bytes())),
        );
        insert(
            &mut dec,
            object_of(compositor, 22),
            ObjHandle::Buffer(shared_buffer::<P>(&device, &[0; 16])),
        );
        insert(
            &mut dec,
            object_of(compositor, 23),
            ObjHandle::Sampler(linear_sampler::<P>(&device)),
        );
        for n in [30, 31] {
            let desc = platform.texture_descriptor(&TextureDesc {
                pixel_format: u64::from(format),
                width: COMPOSITE_SIZE,
                height: COMPOSITE_SIZE,
                usage: u64::from(target),
                ..TextureDesc::default()
            });
            let texture = device.new_texture(OnFault::Die, &desc).unwrap().unwrap();
            insert(
                &mut dec,
                object_of(compositor, n),
                ObjHandle::Texture(texture),
            );
        }
        let sampler = linear_sampler::<P>(&device);

        let mut seqnos = [0u64; 3];
        let mut run = |dec: &mut GraphicsDecoder<P>, context: u64, ops: &[u8]| {
            let seqno = &mut seqnos[context as usize];
            *seqno += 1;
            let cb = 0x100 + *seqno;
            decode(
                dec,
                context,
                &shared_command_buffer(context, cb, *seqno, ops),
            );
            let record = completed
                .recv_timeout(Duration::from_secs(30))
                .unwrap_or_else(|_| {
                    panic!("context {context}'s command buffer {cb:#x} never completed")
                });
            assert_eq!(record.cb_obj_id, object_of(context, cb));
            assert_eq!(
                record.status, 0,
                "context {context}'s command buffer failed: {record:?}"
            );
        };
        let texture_of = |dec: &GraphicsDecoder<P>, n: u64| -> P::Texture {
            let Some(ObjHandle::Texture(t)) = dec.object(object_of(compositor, n)) else {
                panic!("no texture {n} of the compositor's");
            };
            t.clone_ref()
        };

        for (step, step_draws) in draws.iter().enumerate() {
            let expected = shared_bytes(format, step);
            if step_draws.is_empty() {
                // The guest's CPU writes the surface: its pages in place, or the copy, as the
                // bundle syncs it from the pages before a commit.
                write_surface(&expected);
            } else {
                let ops = shared_pass(
                    object_of(drawer, 11),
                    SHARED_SIZE,
                    shared_step(step).0,
                    object_of(drawer, 20),
                    (object_of(drawer, 21), object_of(drawer, 22)),
                    step_draws,
                    None,
                );
                run(&mut dec, drawer, &ops);
                // The draw is in the block when its command buffer is reported complete, where
                // the bundle writes the copy back to the surface's pages.
                let held = read_surface(expected.len() as u64);
                let texel = if format == 80 { 4 } else { 8 };
                for y in 0..SHARED_SIZE.1 {
                    let row = (y * SHARED_ROW) as usize
                        ..(y * SHARED_ROW + SHARED_SIZE.0 * texel) as usize;
                    if held[row.clone()] != expected[row.clone()] {
                        return Err(format!(
                            "step {step}: row {y} of the copy after the draw's completion is \
                             {:02x?}, not {:02x?}",
                            &held[row.clone()],
                            &expected[row]
                        ));
                    }
                }
            }
            // The reference: a block the CPU wrote, under a texture made after the write.
            let reference = block_at(1 + step as u64);
            assert!(region.write(reference, &expected));
            let (buffer, texture) = (40 + 2 * step as u64, 41 + 2 * step as u64);
            decode(
                &mut dec,
                compositor,
                over_block(object_of(compositor, buffer), reference).as_bytes(),
            );
            decode(
                &mut dec,
                compositor,
                &over_surface(compositor, texture, buffer, 0x60 + step as u32, sampled),
            );
            let mut ops = Vec::new();
            for (target, source) in [(30, 11), (31, texture)] {
                ops.extend(shared_pass(
                    object_of(compositor, target),
                    composite,
                    backdrop,
                    object_of(compositor, 20),
                    (object_of(compositor, 21), object_of(compositor, 22)),
                    &[(0, 0)],
                    Some((object_of(compositor, source), object_of(compositor, 23))),
                ));
            }
            run(&mut dec, compositor, &ops);
            dec.set_context(Some(compositor as u32));
            let read = |n: u64| {
                let t = texture_of(&dec, n);
                kernel_reads::<P>(&device, "read_texels_float", &t, composite, (None, None))
                    .iter()
                    .map(|t| t.map(f32::to_bits))
                    .collect::<Vec<_>>()
            };
            let (surface, wanted) = (read(30), read(31));
            if surface != wanted {
                return Err(format!(
                    "step {step}: the composite of the shared surface is {surface:08x?}, not the \
                     reference's {wanted:08x?}"
                ));
            }
            // The reference's composite reads the surface: its inside is not the backdrop.
            let backdrop_bits = backdrop.map(f32::to_bits);
            assert!(
                wanted.iter().any(|t| *t != backdrop_bits),
                "step {step}: an empty reference"
            );
            // The second context's texture itself, read texel by texel and sampled minified.
            let surface = texture_of(&dec, 11);
            let reference = texture_of(&dec, texture);
            let [read_s, sampled_s] = shared_reads::<P>(&device, &surface, &sampler);
            let [read_r, sampled_r] = shared_reads::<P>(&device, &reference, &sampler);
            if read_s != read_r {
                return Err(format!(
                    "step {step}: the second context's texture reads {read_s:08x?}, not the \
                     reference's {read_r:08x?}"
                ));
            }
            if sampled_s != sampled_r {
                return Err(format!(
                    "step {step}: the second context's texture samples {sampled_s:08x?}, not the \
                     reference's {sampled_r:08x?}"
                ));
            }
        }
        // In place, nothing wrote past the surface's own bytes in its last page.
        if ram.is_some() {
            let tail = read_surface(length);
            if let Some(at) = tail[own as usize..].iter().position(|&b| b != SENTINEL) {
                return Err(format!(
                    "the byte {:#x} past the surface's own {own:#x} in its page is {:#04x}",
                    own as usize + at,
                    tail[own as usize + at]
                ));
            }
        }
        Ok(())
    }

    /// [`shared_surface_composites`] on the Vulkan platform by `path`, of BGRA8 and of RGBA16F:
    /// every difference.
    fn shared_cases(path: SharedPath) {
        let mut failed = Vec::new();
        for &(format, ostype, _) in &PIN_CASES {
            let done =
                shared_surface_composites::<reims_vgpu_vulkan::RtPlatform>(format, ostype, path);
            if let Err(e) = done {
                failed.push(format!("{path:?} {format}: {e}"));
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// On the Vulkan platform, a surface's copy that one context draws and another composites
    /// reads in the second as the first drew it, and as the guest's CPU wrote it, of BGRA8 and of
    /// RGBA16F: texel by texel, sampled minified through a linear sampler, and composited over
    /// another colour with its edge rows and columns clamped into the corners
    #[test]
    fn on_vulkan_another_context_composites_a_surface_copy_as_it_was_drawn() {
        shared_cases(SharedPath::Copy);
    }

    /// On the Vulkan platform, a surface in place, its own pages of guest RAM, that one context
    /// draws and another composites reads in the second as the first drew it, and as the guest's
    /// CPU wrote its pages, as the copy does; and nothing lands past the surface's own bytes in its
    /// last page
    #[test]
    fn on_vulkan_another_context_composites_a_surface_in_place_as_it_was_drawn() {
        shared_cases(SharedPath::InPlace);
    }

    /// WindowServer's mipmapped tiled texture under the x86 Macs' feature profile (macOS 26): 54
    /// x 54 BGRA8Unorm of 6 levels, usage `ShaderRead`, over a 16384-byte Shared buffer at 256
    /// bytes a row, whose 40 bytes past each row's texels are padding.
    const TILED_SIZE: u64 = 54;
    const TILED_LEVELS: u32 = 6;
    const TILED_ROW: u64 = 256;
    const TILED_PAD: u8 = 0xee;

    /// What [`tiled_texture_levels`] read and the buffer held at each step.
    struct TiledLevels {
        /// The texture's level count.
        levels: u64,
        /// Level 0 read by a blit after the CPU wrote [`tiled_texel`]'s into the buffer's rows,
        /// the texture made: packed rows.
        first: Vec<u8>,
        /// Level 0 read by a blit after a blit wrote one colour into the whole of it: packed rows.
        first_written: Vec<u8>,
        /// The buffer's bytes after that write.
        after_first_written: Vec<u8>,
        /// Levels 1 to 5 read after `generateMipmapsForTexture:`, each packed rows.
        generated: Vec<Vec<u8>>,
        /// Level 3 read after a blit wrote [`tiled_texel`]'s of its size into it: packed rows.
        third: Vec<u8>,
        /// The buffer's bytes after that write.
        after_third_written: Vec<u8>,
    }

    /// The BGRA8 texel at (`x`, `y`) of a pattern apart at every place, made opaque.
    fn tiled_texel(x: u64, y: u64, seed: u8) -> [u8; 4] {
        [
            x as u8,
            y as u8,
            seed ^ (x as u8).wrapping_mul(7) ^ (y as u8),
            0xff,
        ]
    }

    /// The colour [`tiled_texture_levels`] writes into the whole of level 0.
    const TILED_COLOUR: [u8; 4] = [0x10, 0x20, 0x30, 0x40];

    /// Makes [`TILED_SIZE`]'s texture through the decoder on `P` (`TEXTURE_FROM_BUFFER` of
    /// [`TILED_LEVELS`] levels, as the bundle sends it from
    /// `newTiledTextureWithDescriptor:offset:bytesPerRow:`) over a buffer whose bytes past each
    /// row's texels are [`TILED_PAD`], then, in order: the CPU writes a pattern into the rows and a
    /// blit reads level 0; a blit writes [`TILED_COLOUR`] into level 0, which a blit reads, and the
    /// buffer is read;
    /// `generateMipmapsForTexture:` fills the other levels, which blits read; a blit writes a
    /// pattern into level 3, which a blit reads back, and the buffer is read again.
    fn tiled_texture_levels<P: crate::platform::ApiPlatform>() -> TiledLevels {
        use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Texture as _};
        use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
        let (mut dec, device) = surface_decoder::<P>();
        let length = 0x4000u64;
        buffer_holding(&mut dec, &device, 10, &vec![TILED_PAD; length as usize]);
        let m = RgfxTextureFromBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_BUFFER,
                size: size_of::<RgfxTextureFromBuffer>() as u32,
                seqno: 0,
            },
            obj_id: context_obj(11),
            resource_id: 11,
            buffer_obj_id: context_obj(10),
            offset: 0,
            bytes_per_row: TILED_ROW,
            desc: RgfxTextureDescriptor {
                mipmap_level_count: TILED_LEVELS,
                ..surface_desc(80, (TILED_SIZE, TILED_SIZE))
            },
        };
        assert_eq!(dec.decode(&device, m.as_bytes()).unwrap(), Ok(()));
        let Some(ObjHandle::Buffer(buffer)) = dec.object(context_obj(10)) else {
            panic!("no buffer");
        };
        let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
            panic!("no texture");
        };
        let contents = buffer.contents().as_ptr::<u8>();
        // SAFETY: the buffer's `length` bytes, which no command uses while they are read.
        let buffer_bytes =
            || unsafe { std::slice::from_raw_parts(contents, length as usize) }.to_vec();
        let queue = device.new_command_queue().unwrap();
        let run = |cmds: Vec<BlitCmd<'_, P>>| {
            let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
            let e = cb.blit_encoder(OnFault::Return).unwrap().unwrap();
            for cmd in cmds {
                e.encode(OnFault::Return, cmd).unwrap().go_on();
            }
            e.encode(OnFault::Return, BlitCmd::EndEncoding)
                .unwrap()
                .go_on();
            cb.commit(OnFault::Return).unwrap();
            cb.wait_until_completed(OnFault::Return).unwrap();
            assert!(cb.error().is_none(), "{:?}", cb.error());
        };
        let shared = |bytes: &[u8]| {
            let b = device
                .new_buffer_of_length(OnFault::Return, bytes.len() as u64, 0)
                .unwrap()
                .unwrap();
            // SAFETY: a Shared buffer of `bytes.len()` bytes, which no command uses yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    b.contents().as_ptr::<u8>(),
                    bytes.len(),
                )
            };
            b
        };
        let side = |level: u64| (TILED_SIZE >> level).max(1);
        let read_level = |level: u64| {
            let s = side(level);
            let out = shared(&vec![0; (s * s * 4) as usize]);
            run(vec![BlitCmd::CopyTextureToBuffer {
                source_texture: t,
                source_slice: 0,
                source_level: level,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: MtlSize::new(s, s, 1),
                destination_buffer: &out,
                destination_offset: 0,
                destination_bytes_per_row: s * 4,
                destination_bytes_per_image: s * s * 4,
            }]);
            // SAFETY: a Shared buffer's bytes, read after the blit completed.
            unsafe {
                std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), (s * s * 4) as usize)
            }
            .to_vec()
        };
        let write_level = |level: u64, texels: &[u8]| {
            let s = side(level);
            let source = shared(texels);
            run(vec![BlitCmd::CopyBufferToTexture {
                source_buffer: &source,
                source_offset: 0,
                source_bytes_per_row: s * 4,
                source_bytes_per_image: s * s * 4,
                source_size: MtlSize::new(s, s, 1),
                destination_texture: t,
                destination_slice: 0,
                destination_level: level,
                destination_origin: MtlOrigin::new(0, 0, 0),
            }]);
        };
        let pattern = |level: u64, seed: u8| {
            let s = side(level);
            (0..s * s)
                .flat_map(|i| tiled_texel(i % s, i / s, seed))
                .collect::<Vec<u8>>()
        };
        // The CPU's write of the rows, after the texture was made, as WindowServer draws a tile.
        for y in 0..TILED_SIZE {
            for x in 0..TILED_SIZE {
                let texel = tiled_texel(x, y, 0x5a);
                // SAFETY: inside the buffer's `length` bytes, which no command uses yet.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        texel.as_ptr(),
                        contents.add((y * TILED_ROW + x * 4) as usize),
                        4,
                    )
                };
            }
        }
        let levels = t.mipmap_level_count();
        let first = read_level(0);
        let colour: Vec<u8> = (0..TILED_SIZE * TILED_SIZE)
            .flat_map(|_| TILED_COLOUR)
            .collect();
        write_level(0, &colour);
        let first_written = read_level(0);
        let after_first_written = buffer_bytes();
        run(vec![BlitCmd::GenerateMipmaps { texture: Some(t) }]);
        let generated = (1..u64::from(TILED_LEVELS)).map(read_level).collect();
        write_level(3, &pattern(3, 0xa5));
        let third = read_level(3);
        let after_third_written = buffer_bytes();
        TiledLevels {
            levels,
            first,
            first_written,
            after_first_written,
            generated,
            third,
            after_third_written,
        }
    }

    /// Whether `bytes`, the buffer's, hold `texel(x, y)` at each texel of level 0's rows and
    /// [`TILED_PAD`] everywhere else; the first difference otherwise.
    fn tiled_buffer_holds(bytes: &[u8], texel: impl Fn(u64, u64) -> [u8; 4]) -> Result<(), String> {
        for (at, &byte) in bytes.iter().enumerate() {
            let (y, x) = (at as u64 / TILED_ROW, at as u64 % TILED_ROW / 4);
            let want = match y < TILED_SIZE && x < TILED_SIZE {
                true => texel(x, y)[at % 4],
                false => TILED_PAD,
            };
            if byte != want {
                return Err(format!(
                    "byte {at:#x} ({x}, {y}): {byte:#04x}, not {want:#04x}"
                ));
            }
        }
        Ok(())
    }

    /// On the rt platform, a tiled texture of 6 levels over a buffer has 6 levels, and its
    /// first level reads the texels the CPU wrote into the buffer's rows after it was made
    #[test]
    fn on_vulkan_rt_s_tiled_texture_s_first_level_reads_the_buffer_s_rows() {
        tiled_first_level_reads_the_rows::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// On `P`, a tiled texture of 6 levels over a buffer has 6 levels, and its first level reads
    /// the texels the CPU wrote into the buffer's rows after it was made.
    fn tiled_first_level_reads_the_rows<P: crate::platform::ApiPlatform>() {
        let r = tiled_texture_levels::<P>();
        assert_eq!(r.levels, u64::from(TILED_LEVELS));
        for (i, texel) in r.first.chunks(4).enumerate() {
            let (x, y) = (i as u64 % TILED_SIZE, i as u64 / TILED_SIZE);
            assert_eq!(texel, tiled_texel(x, y, 0x5a), "({x}, {y})");
        }
    }

    /// On the rt platform, a blit's write of a tiled texture's first level stays in the
    /// texture, which a blit reads back, and reaches none of the buffer's bytes, which keep the
    /// rows the CPU wrote and the bytes between them, as the x86 Macs' (docs/graphics-kext/
    /// dgpu-oracle.md, Q11: the texture is a copy of the bytes); nor does a write of its level 3
    #[test]
    fn on_vulkan_rt_s_blit_write_of_a_tiled_texture_s_first_level_stays_in_the_texture() {
        tiled_blit_writes_stay_in_the_texture::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// On `P`, a blit's write of a tiled texture's first level stays in the texture, which a blit
    /// reads back, and reaches none of the buffer's bytes; nor does a write of its level 3.
    fn tiled_blit_writes_stay_in_the_texture<P: crate::platform::ApiPlatform>() {
        let r = tiled_texture_levels::<P>();
        for (i, texel) in r.first_written.chunks(4).enumerate() {
            assert_eq!(texel, TILED_COLOUR, "texel {i}");
        }
        let written = |x, y| tiled_texel(x, y, 0x5a);
        tiled_buffer_holds(&r.after_first_written, written).unwrap();
        tiled_buffer_holds(&r.after_third_written, written).unwrap();
    }

    /// On the rt platform, a tiled texture's levels 1 and up are its own: generating its
    /// mipmaps fills each with its first level's colour, and a blit's write of level 3 reads back
    #[test]
    fn on_vulkan_rt_s_tiled_texture_s_other_levels_hold_what_blits_write() {
        tiled_other_levels_hold_what_blits_write::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// On `P`, a tiled texture's levels 1 and up are its own: generating its mipmaps fills each
    /// with its first level's colour, and a blit's write of level 3 reads back.
    fn tiled_other_levels_hold_what_blits_write<P: crate::platform::ApiPlatform>() {
        let r = tiled_texture_levels::<P>();
        for (k, level) in r.generated.iter().enumerate() {
            let side = (TILED_SIZE >> (k + 1)).max(1) as usize;
            assert_eq!(level.len(), side * side * 4);
            for (i, texel) in level.chunks(4).enumerate() {
                assert_eq!(texel, TILED_COLOUR, "level {} texel {i}", k + 1);
            }
        }
        let side = TILED_SIZE >> 3;
        for (i, texel) in r.third.chunks(4).enumerate() {
            let (x, y) = (i as u64 % side, i as u64 / side);
            assert_eq!(texel, tiled_texel(x, y, 0xa5), "level 3 ({x}, {y})");
        }
    }

    /// [`TILED_SIZE`]'s texture of [`TILED_LEVELS`] levels through the decoder on `P`, object 11
    /// (`TEXTURE_FROM_BUFFER`, as the bundle sends it from
    /// `newTiledTextureWithDescriptor:offset:bytesPerRow:`), over object 10, a 16384-byte Shared
    /// buffer of [`TILED_PAD`]'s bytes, from `offset`, rows `bytes_per_row` apart: the decoder, its
    /// device and what the decoder answered.
    fn tiled_made<P: crate::platform::ApiPlatform>(
        offset: u64,
        bytes_per_row: u64,
    ) -> (GraphicsDecoder<P>, P::Device, Result<(), DecodeError>) {
        tiled_made_as::<P>((offset, bytes_per_row), TILED_LEVELS, None)
    }

    /// [`tiled_made`]'s texture, but of `levels` levels, its message carrying `record` where
    /// given (a guest that took `TEXTURE_CREATOR`).
    fn tiled_made_as<P: crate::platform::ApiPlatform>(
        (offset, bytes_per_row): (u64, u64),
        levels: u32,
        record: Option<RgfxTextureFromBufferCreator>,
    ) -> (GraphicsDecoder<P>, P::Device, Result<(), DecodeError>) {
        let (mut dec, device) = surface_decoder::<P>();
        buffer_holding(&mut dec, &device, 10, &vec![TILED_PAD; 0x4000]);
        let desc = RgfxTextureDescriptor {
            mipmap_level_count: levels,
            ..surface_desc(80, (TILED_SIZE, TILED_SIZE))
        };
        let m = from_buffer_message(11, (10, offset, bytes_per_row), desc, record);
        let made = dec.decode(&device, &m).unwrap();
        (dec, device, made)
    }

    /// A `TEXTURE_FROM_BUFFER` of context 1's object `n`, resource id `n`, of `desc` over context
    /// 1's object `buffer` from `offset`, rows `bytes_per_row` apart, with `record` after its
    /// struct where given.
    fn from_buffer_message(
        n: u64,
        (buffer, offset, bytes_per_row): (u64, u64, u64),
        desc: RgfxTextureDescriptor,
        record: Option<RgfxTextureFromBufferCreator>,
    ) -> Vec<u8> {
        let size = size_of::<RgfxTextureFromBuffer>()
            + record.map_or(0, |_| size_of::<RgfxTextureFromBufferCreator>());
        let m = RgfxTextureFromBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_FROM_BUFFER,
                size: size as u32,
                seqno: 0,
            },
            obj_id: context_obj(n),
            resource_id: n,
            buffer_obj_id: context_obj(buffer),
            offset,
            bytes_per_row,
            desc,
        };
        let mut message = m.as_bytes().to_vec();
        if let Some(record) = record {
            message.extend_from_slice(record.as_bytes());
        }
        message
    }

    /// A `TEXTURE_DID_MODIFY_DATA` of context 1's object `n`, with `cause` after its struct where
    /// given.
    fn modified_message(n: u64, cause: Option<RgfxTextureDidModifyDataCause>) -> Vec<u8> {
        let size = size_of::<RgfxTextureDidModifyData>()
            + cause.map_or(0, |_| size_of::<RgfxTextureDidModifyDataCause>());
        let m = RgfxTextureDidModifyData {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_DID_MODIFY_DATA,
                size: size as u32,
                seqno: 0,
            },
            obj_id: context_obj(n),
        };
        let mut message = m.as_bytes().to_vec();
        if let Some(cause) = cause {
            message.extend_from_slice(cause.as_bytes());
        }
        message
    }

    /// The record a guest that took `TEXTURE_CREATOR` sends with a tiled texture of a Managed
    /// descriptor, over a buffer of no heap.
    const TILED_RECORD: RgfxTextureFromBufferCreator = RgfxTextureFromBufferCreator {
        creator: RGFX_TEXTURE_CREATOR_TILED,
        descriptor_storage_mode: 1,
        flags: 0,
    };

    /// The cause a guest that took `TEXTURE_CREATOR` sends with a tiled texture's `didModifyData`.
    const TILED_DID_MODIFY_DATA: RgfxTextureDidModifyDataCause = RgfxTextureDidModifyDataCause {
        cause: RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA,
        creator: RGFX_TEXTURE_CREATOR_TILED,
    };

    /// The CPU's write of `texel(x, y)` at each texel of [`tiled_made`]'s level 0 into its buffer's
    /// rows, [`TILED_ROW`] bytes apart from its first byte.
    fn tiled_write_rows<P: Platform>(
        dec: &GraphicsDecoder<P>,
        texel: impl Fn(u64, u64) -> [u8; 4],
    ) {
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        let Some(ObjHandle::Buffer(buffer)) = dec.object(context_obj(10)) else {
            panic!("no buffer");
        };
        let contents = buffer.contents().as_ptr::<u8>();
        for y in 0..TILED_SIZE {
            for x in 0..TILED_SIZE {
                let texel = texel(x, y);
                // SAFETY: inside the buffer's 0x4000 bytes, which no command uses meanwhile.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        texel.as_ptr(),
                        contents.add((y * TILED_ROW + x * 4) as usize),
                        4,
                    )
                };
            }
        }
    }

    /// The buffer's bytes under [`tiled_made`]'s texture, read by the CPU.
    fn tiled_buffer_bytes<P: Platform>(dec: &GraphicsDecoder<P>) -> Vec<u8> {
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        let Some(ObjHandle::Buffer(buffer)) = dec.object(context_obj(10)) else {
            panic!("no buffer");
        };
        // SAFETY: the buffer's 0x4000 bytes, which no command uses while they are read.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), 0x4000) }.to_vec()
    }

    /// [`tiled_made`]'s texture's levels 0 and 1, each read by a blit of a command buffer of
    /// `queue`'s: packed rows.
    fn tiled_read_two<P: Platform>(
        dec: &GraphicsDecoder<P>,
        device: &P::Device,
        queue: &P::CommandQueue,
    ) -> [Vec<u8>; 2] {
        tiled_read(dec, device, queue, [0, 1])
    }

    /// [`tiled_made`]'s texture's `levels`, each read by a blit of a command buffer of `queue`'s:
    /// packed rows.
    fn tiled_read<P: Platform, const N: usize>(
        dec: &GraphicsDecoder<P>,
        device: &P::Device,
        queue: &P::CommandQueue,
        levels: [u64; N],
    ) -> [Vec<u8>; N] {
        use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
        let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
            panic!("no texture");
        };
        levels.map(|level| {
            let s = (TILED_SIZE >> level).max(1);
            let out = device
                .new_buffer_of_length(OnFault::Return, s * s * 4, 0)
                .unwrap()
                .unwrap();
            let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
            let e = cb.blit_encoder(OnFault::Return).unwrap().unwrap();
            let copy = BlitCmd::CopyTextureToBuffer {
                source_texture: t,
                source_slice: 0,
                source_level: level,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: MtlSize::new(s, s, 1),
                destination_buffer: &out,
                destination_offset: 0,
                destination_bytes_per_row: s * 4,
                destination_bytes_per_image: s * s * 4,
            };
            e.encode(OnFault::Return, copy).unwrap().go_on();
            e.encode(OnFault::Return, BlitCmd::EndEncoding)
                .unwrap()
                .go_on();
            cb.commit(OnFault::Return).unwrap();
            cb.wait_until_completed(OnFault::Return).unwrap();
            assert!(cb.error().is_none(), "{:?}", cb.error());
            // SAFETY: a Shared buffer's bytes, read after the blit completed.
            unsafe {
                std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), (s * s * 4) as usize)
            }
            .to_vec()
        })
    }

    /// What [`tiled_modified_levels`] read of the texture's levels 0 and 1 at each step: packed
    /// rows.
    struct TiledModified {
        /// At its first use, after the CPU wrote the rows of seed 0x5a.
        first: [Vec<u8>; 2],
        /// After the CPU wrote the rows of seed 0xa5, with no `didModifyData`.
        unmarked: [Vec<u8>; 2],
        /// After a `TEXTURE_DID_MODIFY_DATA`, then the CPU's write of the rows of seed 0x3c before
        /// the next use.
        marked: [Vec<u8>; 2],
    }

    /// Makes [`TILED_SIZE`]'s texture through the decoder on `P`, as [`tiled_texture_levels`]
    /// does, then, in order: the CPU writes the rows of [`tiled_texel`]'s seed 0x5a, and blits read
    /// levels 0 and 1; the CPU writes those of seed 0xa5, and blits read them again; the decoder
    /// takes a `TEXTURE_DID_MODIFY_DATA` of the texture, the CPU writes the rows of seed 0x3c, and
    /// blits read them once more.
    fn tiled_modified_levels<P: crate::platform::ApiPlatform>() -> TiledModified {
        let (mut dec, device, made) = tiled_made::<P>(0, TILED_ROW);
        assert_eq!(made, Ok(()));
        let queue = device.new_command_queue().unwrap();
        let write_rows = |dec: &GraphicsDecoder<P>, seed: u8| {
            tiled_write_rows(dec, |x, y| tiled_texel(x, y, seed))
        };
        let read = |dec: &GraphicsDecoder<P>| tiled_read_two(dec, &device, &queue);
        write_rows(&dec, 0x5a);
        let first = read(&dec);
        write_rows(&dec, 0xa5);
        let unmarked = read(&dec);
        let modified = RgfxTextureDidModifyData {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_DID_MODIFY_DATA,
                size: size_of::<RgfxTextureDidModifyData>() as u32,
                seqno: 0,
            },
            obj_id: context_obj(11),
        };
        assert_eq!(dec.decode(&device, modified.as_bytes()).unwrap(), Ok(()));
        write_rows(&dec, 0x3c);
        let marked = read(&dec);
        TiledModified {
            first,
            unmarked,
            marked,
        }
    }

    /// Whether `level`, level 1 of [`TILED_SIZE`]'s texture read as packed rows, holds the
    /// average of each 2 x 2 texels of level 0 of [`tiled_texel`]'s `seed`, within 1 of each
    /// channel; the first difference otherwise.
    fn tiled_second_level_of(level: &[u8], seed: u8) -> Result<(), String> {
        tiled_second_level_from(level, |x, y| tiled_texel(x, y, seed))
    }

    /// Whether `level`, level 1 of [`TILED_SIZE`]'s texture read as packed rows, holds the
    /// average of each 2 x 2 texels of a level 0 of `texel(x, y)`'s, within 1 of each channel; the
    /// first difference otherwise.
    fn tiled_second_level_from(
        level: &[u8],
        texel: impl Fn(u64, u64) -> [u8; 4],
    ) -> Result<(), String> {
        let side = TILED_SIZE / 2;
        for (i, got) in level.chunks(4).enumerate() {
            let (x, y) = (i as u64 % side, i as u64 / side);
            for (c, &got) in got.iter().enumerate() {
                let sum: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|&(dx, dy)| u32::from(texel(2 * x + dx, 2 * y + dy)[c]))
                    .sum();
                let want = sum as f64 / 4.0;
                if (f64::from(got) - want).abs() > 1.0 {
                    return Err(format!("({x}, {y}) channel {c}: {got}, not {want}"));
                }
            }
        }
        Ok(())
    }

    /// On the rt platform, a tiled texture of more than one level is a copy of the buffer's rows
    /// taken at its first use, every level made from them, which a later CPU write reaches not; a
    /// `TEXTURE_DID_MODIFY_DATA` makes it take the rows again at its next use, the CPU's writes
    /// after the message among them, as the x86 Macs' `didModifyData`
    /// (docs/graphics-kext/dgpu-oracle.md, Q11). The take is at the commit of the first command
    /// buffer that uses the texture
    #[test]
    fn on_vulkan_rt_s_tiled_texture_takes_the_rows_again_after_did_modify_data() {
        tiled_takes_the_rows_again_after_did_modify_data::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// On `P`, a tiled texture of more than one level is a copy of the buffer's rows taken at its
    /// first use, every level made from them, which a later CPU write reaches not; a
    /// `TEXTURE_DID_MODIFY_DATA` makes it take the rows again at its next use, the CPU's writes
    /// after the message among them.
    fn tiled_takes_the_rows_again_after_did_modify_data<P: crate::platform::ApiPlatform>() {
        let r = tiled_modified_levels::<P>();
        let rows = |seed: u8| -> Vec<u8> {
            (0..TILED_SIZE * TILED_SIZE)
                .flat_map(|i| tiled_texel(i % TILED_SIZE, i / TILED_SIZE, seed))
                .collect()
        };
        assert_eq!(r.first[0], rows(0x5a), "level 0 at the first use");
        tiled_second_level_of(&r.first[1], 0x5a).unwrap();
        assert_eq!(
            r.unmarked[0],
            rows(0x5a),
            "level 0 after a write with no call"
        );
        assert_eq!(
            r.unmarked[1], r.first[1],
            "level 1 after a write with no call"
        );
        assert_eq!(r.marked[0], rows(0x3c), "level 0 after the message");
        tiled_second_level_of(&r.marked[1], 0x3c).unwrap();
    }

    /// On the rt platform, a tiled texture of one level that a guest which took `TEXTURE_CREATOR`
    /// names (its record, and its `didModifyData` forwarded with a cause) is the platform's tiled
    /// form, as the x86 Macs' is: a copy of the buffer's rows taken at its first use, which a CPU
    /// write with no call reaches not, taken again at its first use after the message, the CPU's
    /// writes before it among them (docs/graphics-kext/dgpu-oracle.md, Q11)
    #[test]
    fn on_vulkan_rt_s_one_level_tiled_texture_takes_its_rows_at_first_use_and_after_its_message() {
        one_level_tiled_takes_its_rows::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// On `P`, [`TILED_SIZE`]'s tiled texture of one level with [`TILED_RECORD`], read at each
    /// use: after the CPU's write of seed 0x5a, the rows of seed 0x5a; after a CPU write of seed
    /// 0xa5 with no call, still those of 0x5a; after a `TEXTURE_DID_MODIFY_DATA` with
    /// [`TILED_DID_MODIFY_DATA`], those of 0xa5.
    fn one_level_tiled_takes_its_rows<P: crate::platform::ApiPlatform>() {
        let (mut dec, device, made) = tiled_made_as::<P>((0, TILED_ROW), 1, Some(TILED_RECORD));
        assert_eq!(made, Ok(()));
        let queue = device.new_command_queue().unwrap();
        let rows = |seed: u8| -> Vec<u8> {
            (0..TILED_SIZE * TILED_SIZE)
                .flat_map(|i| tiled_texel(i % TILED_SIZE, i / TILED_SIZE, seed))
                .collect()
        };
        let read = |dec: &GraphicsDecoder<P>| {
            let [first] = tiled_read(dec, &device, &queue, [0]);
            first
        };
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0x5a));
        assert_eq!(read(&dec), rows(0x5a), "at the first use");
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0xa5));
        assert_eq!(read(&dec), rows(0x5a), "after a write with no call");
        let modified = modified_message(11, Some(TILED_DID_MODIFY_DATA));
        assert_eq!(dec.decode(&device, &modified).unwrap(), Ok(()));
        assert_eq!(read(&dec), rows(0xa5), "after the message");
    }

    /// On the rt platform, a texture of one level with no record (a guest that did not take
    /// `TEXTURE_CREATOR`) is the public form's, which reads the buffer's bytes as they lie at
    /// each use: a CPU write with no call is read at the next use
    #[test]
    fn on_vulkan_rt_s_one_level_texture_of_no_record_reads_its_bytes_as_they_lie() {
        one_level_unnamed_reads_its_bytes_as_they_lie::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// On `P`, [`TILED_SIZE`]'s texture of one level with no record reads the buffer's rows as
    /// they lie at each use: after the CPU's write of seed 0x5a, and after a CPU write of seed
    /// 0xa5 with no call.
    fn one_level_unnamed_reads_its_bytes_as_they_lie<P: crate::platform::ApiPlatform>() {
        let (dec, device, made) = tiled_made_as::<P>((0, TILED_ROW), 1, None);
        assert_eq!(made, Ok(()));
        let queue = device.new_command_queue().unwrap();
        let rows = |seed: u8| -> Vec<u8> {
            (0..TILED_SIZE * TILED_SIZE)
                .flat_map(|i| tiled_texel(i % TILED_SIZE, i / TILED_SIZE, seed))
                .collect()
        };
        let read = |dec: &GraphicsDecoder<P>| {
            let [first] = tiled_read(dec, &device, &queue, [0]);
            first
        };
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0x5a));
        assert_eq!(read(&dec), rows(0x5a), "at the first use");
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0xa5));
        assert_eq!(read(&dec), rows(0xa5), "after a write with no call");
    }

    /// On the rt platform, a blit's write of a one-level tiled texture stays in the texture,
    /// which a blit reads back, and reaches none of the buffer's bytes, which keep the rows the
    /// CPU wrote and the bytes between them. The guest's driver answers `getBytes:` of a texture
    /// over a buffer's level 0 from those bytes, as Metal's `getBytes:` of a tiled texture reads
    /// its buffer (the conformance crate's probe `linear_texture_pitches.m`): a GPU write into a
    /// one-level tiled texture is not in what `getBytes:` gives, as on the x86 Macs
    #[test]
    fn on_vulkan_rt_s_gpu_write_of_a_one_level_tiled_texture_is_not_in_its_bytes() {
        one_level_tiled_gpu_write_is_not_in_its_bytes::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// On `P`, [`TILED_SIZE`]'s tiled texture of one level with [`TILED_RECORD`]: the CPU writes
    /// the rows of seed 0x5a, a blit writes [`TILED_COLOUR`] into the whole level, which a blit
    /// reads back; the buffer then holds the rows of 0x5a and its padding.
    fn one_level_tiled_gpu_write_is_not_in_its_bytes<P: crate::platform::ApiPlatform>() {
        use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
        let (dec, device, made) = tiled_made_as::<P>((0, TILED_ROW), 1, Some(TILED_RECORD));
        assert_eq!(made, Ok(()));
        let queue = device.new_command_queue().unwrap();
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0x5a));
        let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
            panic!("no texture");
        };
        let colour: Vec<u8> = (0..TILED_SIZE * TILED_SIZE)
            .flat_map(|_| TILED_COLOUR)
            .collect();
        let source = device
            .new_buffer_of_length(OnFault::Return, colour.len() as u64, 0)
            .unwrap()
            .unwrap();
        // SAFETY: a Shared buffer of `colour.len()` bytes, which no command uses yet.
        unsafe {
            std::ptr::copy_nonoverlapping(
                colour.as_ptr(),
                source.contents().as_ptr::<u8>(),
                colour.len(),
            )
        };
        let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
        let e = cb.blit_encoder(OnFault::Return).unwrap().unwrap();
        let write = BlitCmd::CopyBufferToTexture {
            source_buffer: &source,
            source_offset: 0,
            source_bytes_per_row: TILED_SIZE * 4,
            source_bytes_per_image: TILED_SIZE * TILED_SIZE * 4,
            source_size: MtlSize::new(TILED_SIZE, TILED_SIZE, 1),
            destination_texture: t,
            destination_slice: 0,
            destination_level: 0,
            destination_origin: MtlOrigin::new(0, 0, 0),
        };
        e.encode(OnFault::Return, write).unwrap().go_on();
        e.encode(OnFault::Return, BlitCmd::EndEncoding)
            .unwrap()
            .go_on();
        cb.commit(OnFault::Return).unwrap();
        cb.wait_until_completed(OnFault::Return).unwrap();
        assert!(cb.error().is_none(), "{:?}", cb.error());
        let [read] = tiled_read(&dec, &device, &queue, [0]);
        for (i, texel) in read.chunks(4).enumerate() {
            assert_eq!(texel, TILED_COLOUR, "texel {i} read back");
        }
        let written = |x, y| tiled_texel(x, y, 0x5a);
        tiled_buffer_holds(&tiled_buffer_bytes(&dec), written).unwrap();
    }

    /// The region of level 0 [`tiled_replaced_levels`] replaces: 20 x 10 texels from (6, 3).
    const TILED_REPLACED: ([u64; 2], [u64; 2]) = ([6, 3], [20, 10]);

    /// Level 0's texel at (`x`, `y`) after [`tiled_replaced_levels`]'s `replaceRegion:`: of
    /// [`tiled_texel`]'s seed 0x3c inside [`TILED_REPLACED`], of seed 0x5a outside it.
    fn tiled_replaced_texel(x: u64, y: u64) -> [u8; 4] {
        let ([ox, oy], [w, h]) = TILED_REPLACED;
        let inside = (ox..ox + w).contains(&x) && (oy..oy + h).contains(&y);
        tiled_texel(x, y, if inside { 0x3c } else { 0x5a })
    }

    /// What [`tiled_replaced_levels`] read: the texture's levels 0 and 1 as packed rows, and the
    /// buffer's bytes.
    struct TiledReplaced {
        /// Levels 0 and 1 at the first use, after the CPU wrote the rows of seed 0x5a.
        first: [Vec<u8>; 2],
        /// The buffer's bytes after the `replaceRegion:`.
        buffer: Vec<u8>,
        /// Levels 0 and 1 at the next use.
        replaced: [Vec<u8>; 2],
    }

    /// Makes [`tiled_made`]'s texture on `P`, then, in order: the CPU writes the rows of
    /// [`tiled_texel`]'s seed 0x5a, and blits read levels 0 and 1; the platform's
    /// `replaceRegion:` of level 0 writes seed 0x3c's texels of [`TILED_REPLACED`], from packed
    /// rows; the CPU reads the buffer, and blits read the levels again.
    fn tiled_replaced_levels<P: crate::platform::ApiPlatform>() -> TiledReplaced {
        use reims_vgpu_vulkan::core::platform::resource::Texture as _;
        use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlRegion, MtlSize};
        let (dec, device, made) = tiled_made::<P>(0, TILED_ROW);
        assert_eq!(made, Ok(()));
        let queue = device.new_command_queue().unwrap();
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0x5a));
        let first = tiled_read_two(&dec, &device, &queue);
        let ([ox, oy], [w, h]) = TILED_REPLACED;
        let texels: Vec<u8> = (0..w * h)
            .flat_map(|i| tiled_texel(ox + i % w, oy + i / w, 0x3c))
            .collect();
        let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
            panic!("no texture");
        };
        let region = MtlRegion {
            origin: MtlOrigin::new(ox, oy, 0),
            size: MtlSize::new(w, h, 1),
        };
        (t.replace_region(region, 0, 0, HostRange::of_slice(&texels), w * 4, 0)).unwrap();
        let buffer = tiled_buffer_bytes(&dec);
        let replaced = tiled_read_two(&dec, &device, &queue);
        TiledReplaced {
            first,
            buffer,
            replaced,
        }
    }

    /// On the rt platform, `replaceRegion:` of a tiled texture's level 0 writes the buffer's
    /// bytes at the texture's rows, every other byte kept, and the next use takes them into every
    /// level, as the x86 Macs' does (docs/graphics-kext/dgpu-oracle.md, Q11)
    #[test]
    fn on_vulkan_rt_s_tiled_texture_s_replaced_first_level_is_the_buffer_s_and_taken_again() {
        tiled_replaced_first_level_is_the_buffer_s_and_taken_again::<reims_vgpu_vulkan::RtPlatform>(
        );
    }

    /// On `P`, `replaceRegion:` of a tiled texture's level 0 writes the buffer's bytes at the
    /// texture's rows, every other byte kept, and the next use takes them into every level.
    fn tiled_replaced_first_level_is_the_buffer_s_and_taken_again<
        P: crate::platform::ApiPlatform,
    >() {
        let r = tiled_replaced_levels::<P>();
        let packed = |texel: &dyn Fn(u64, u64) -> [u8; 4]| -> Vec<u8> {
            (0..TILED_SIZE * TILED_SIZE)
                .flat_map(|i| texel(i % TILED_SIZE, i / TILED_SIZE))
                .collect()
        };
        let before = |x, y| tiled_texel(x, y, 0x5a);
        assert_eq!(r.first[0], packed(&before), "level 0 at the first use");
        tiled_second_level_from(&r.first[1], before).unwrap();
        tiled_buffer_holds(&r.buffer, tiled_replaced_texel).unwrap();
        assert_eq!(
            r.replaced[0],
            packed(&tiled_replaced_texel),
            "level 0 at the next use"
        );
        tiled_second_level_from(&r.replaced[1], tiled_replaced_texel).unwrap();
    }

    /// The offsets and rows
    /// [`on_vulkan_rt_s_tiled_texture_over_rows_rt_refuses_is_refused_and_counted`] makes a
    /// texture of, and
    /// whether each is made: rows 4 bytes short of a row of texels; rows 258 bytes apart, no whole
    /// number of texels; an offset 2 bytes into a texel; rows from 4096 bytes in, whose last ends
    /// past the 16384-byte buffer; and, made, rows from 1024 bytes in, all within it.
    const TILED_LAYOUTS: [(u64, u64, bool); 5] = [
        (0, TILED_SIZE * 4 - 4, false),
        (0, TILED_ROW + 2, false),
        (2, TILED_ROW, false),
        (0x1000, TILED_ROW, false),
        (0x400, TILED_ROW, true),
    ];

    /// On the rt platform, a tiled texture over rows Metal's validation stops is not made, as rt's
    /// tiled form refuses it (`Refusal::BufferTextureLayout`), which the decoder answers as a
    /// refusal, counted under rt's kind: rows closer than a row of texels or apart by no whole
    /// number of texels, an offset into a texel, and rows past the buffer; a texture over rows
    /// within the buffer at an offset is made
    #[test]
    fn on_vulkan_rt_s_tiled_texture_over_rows_rt_refuses_is_refused_and_counted() {
        let refused = || {
            (reims_vgpu_vulkan::answer::degradation_counts().into_iter())
                .filter(|(code, _)| code.starts_with("rt-refused-"))
                .map(|(_, n)| n)
                .sum::<u64>()
        };
        let before = refused();
        tiled_over_rows_rt_refuses_is_refused::<reims_vgpu_vulkan::RtPlatform>();
        let stopped = TILED_LAYOUTS.iter().filter(|&&(_, _, made)| !made).count();
        assert_eq!(refused() - before, stopped as u64);
    }

    /// On `P`, each of [`TILED_LAYOUTS`]'s textures through the decoder: refused where it is not
    /// made, and holding [`TILED_LEVELS`] levels where it is.
    fn tiled_over_rows_rt_refuses_is_refused<P: crate::platform::ApiPlatform>() {
        use reims_vgpu_vulkan::core::platform::resource::Texture as _;
        for (offset, bytes_per_row, made) in TILED_LAYOUTS {
            let (dec, _device, answer) = tiled_made::<P>(offset, bytes_per_row);
            let what = format!("offset {offset}, rows {bytes_per_row} apart");
            match made {
                true => {
                    assert_eq!(answer, Ok(()), "{what}");
                    let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
                        panic!("no texture at {what}");
                    };
                    assert_eq!(t.mipmap_level_count(), u64::from(TILED_LEVELS), "{what}");
                }
                false => {
                    assert_eq!(answer, Err(DecodeError::Refused), "{what}");
                    assert!(dec.object(context_obj(11)).is_none(), "{what}");
                }
            }
        }
    }

    /// On the rt platform, a tiled texture over a `Managed` buffer, as the guest's driver sends one
    /// only where the device answers it `hasUnifiedMemory` (`RgfxBuffer.mm`,
    /// `newTiledTextureWithDescriptor:offset:bytesPerRow:`): made there, of storage `Managed`, as
    /// rt's tiled form makes one over a `Managed` buffer it keeps no device copy of and the Intel
    /// 630 makes one; refused elsewhere, counted under rt's kind, as rt refuses one over a buffer
    /// it keeps a device copy of (`Refusal::TiledTextureNotShared`) and the AMD 5300M answers nil.
    /// The device's answer to the guest and rt's form agree.
    #[test]
    fn on_vulkan_rt_s_tiled_texture_over_a_managed_buffer_is_made_where_memory_is_unified() {
        let refused = || {
            (reims_vgpu_vulkan::answer::degradation_counts().into_iter())
                .filter(|(code, _)| code.starts_with("rt-refused-"))
                .map(|(_, n)| n)
                .sum::<u64>()
        };
        let before = refused();
        let unified =
            tiled_over_a_managed_buffer_is_made_where_unified::<reims_vgpu_vulkan::RtPlatform>();
        assert_eq!(refused() - before, u64::from(!unified), "unified {unified}");
    }

    /// On `P`, a `Managed` buffer of the decoder's, object 10, and over it a one-level tiled
    /// texture of a `Managed` descriptor with [`TILED_RECORD`], object 11: made, of storage
    /// `Managed`, where the device answers `hasUnifiedMemory` (its identity's flag), and refused
    /// where it does not. Answers whether it does.
    fn tiled_over_a_managed_buffer_is_made_where_unified<P: crate::platform::ApiPlatform>() -> bool
    {
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::GpuResource as _;
        const MANAGED_OPTIONS: u32 = (STORAGE_MODE_MANAGED as u32) << 4;
        let (mut dec, device) = surface_decoder::<P>();
        let unified = device.identity_caps().flags.has_unified_memory == Some(true);
        let create = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: context_obj(10),
            length: 0x4000,
            options: MANAGED_OPTIONS,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        let desc = RgfxTextureDescriptor {
            options: MANAGED_OPTIONS,
            ..surface_desc(80, (TILED_SIZE, TILED_SIZE))
        };
        let m = from_buffer_message(11, (10, 0, TILED_ROW), desc, Some(TILED_RECORD));
        let answer = dec.decode(&device, &m).unwrap();
        match unified {
            true => {
                assert_eq!(answer, Ok(()));
                let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
                    panic!("no texture");
                };
                assert_eq!(t.storage_mode(), STORAGE_MODE_MANAGED);
            }
            false => {
                assert_eq!(answer, Err(DecodeError::Refused));
                assert!(dec.object(context_obj(11)).is_none());
            }
        }
        unified
    }

    /// The count of `code` among the process's degradation counts; 0 before its first.
    fn count_of(code: &str) -> u64 {
        (reims_vgpu_vulkan::answer::degradation_counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    }

    /// On the rt platform, a blit's copy into a buffer from a level past the first of a tiled
    /// texture is counted (`rt-tiled-level-reads`), each copy once, as the guest's driver answers
    /// `getBytes:` of such a level by one; a copy from its first level is not
    #[test]
    fn on_vulkan_rt_s_copy_from_a_tiled_texture_s_later_level_is_counted() {
        use reims_vgpu_vulkan::rt_platform::blit::TILED_LEVEL_READS_CODE;
        let before = count_of(TILED_LEVEL_READS_CODE);
        let levels = [0, 1, 3, 0];
        tiled_levels_copied::<reims_vgpu_vulkan::RtPlatform>(&levels);
        let later = levels.iter().filter(|&&level| level >= 1).count() as u64;
        assert_eq!(count_of(TILED_LEVEL_READS_CODE) - before, later);
    }

    /// On `P`, [`tiled_made`]'s texture of [`TILED_LEVELS`] levels, each of `levels` copied whole
    /// into a Shared buffer by a blit, in one command buffer, which completes with no error.
    fn tiled_levels_copied<P: crate::platform::ApiPlatform>(levels: &[u64]) {
        use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
        let (dec, device, made) = tiled_made::<P>(0, TILED_ROW);
        assert_eq!(made, Ok(()));
        let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
            panic!("no texture");
        };
        let out = (device
            .new_buffer_of_length(OnFault::Return, 0x4000, 0)
            .unwrap())
        .unwrap();
        let queue = device.new_command_queue().unwrap();
        let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
        let e = cb.blit_encoder(OnFault::Return).unwrap().unwrap();
        for &level in levels {
            let side = (TILED_SIZE >> level).max(1);
            let copy = BlitCmd::CopyTextureToBuffer {
                source_texture: t,
                source_slice: 0,
                source_level: level,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: MtlSize::new(side, side, 1),
                destination_buffer: &out,
                destination_offset: 0,
                destination_bytes_per_row: side * 4,
                destination_bytes_per_image: side * side * 4,
            };
            e.encode(OnFault::Return, copy).unwrap().go_on();
        }
        e.encode(OnFault::Return, BlitCmd::EndEncoding)
            .unwrap()
            .go_on();
        cb.commit(OnFault::Return).unwrap();
        cb.wait_until_completed(OnFault::Return).unwrap();
        assert!(cb.error().is_none(), "{:?}", cb.error());
    }

    /// On the rt platform, a tiled texture of more than one level of an integer format
    /// (`RGBA8Uint`) is rt's tiled form, neither the platform's own take nor counted as a gap
    /// (`rt-tiled-levels-gap`, `rt-tiled-takes`): level 0 reads the buffer's rows at its first
    /// use, and each texel of a later level is the bottom-right one of the 2x2 of the level above
    /// over it, as an AMD 5300M makes a tiled texture's integer levels (rt's
    /// `Buffer::TILED_LEVELS_NOTE`; docs/graphics-kext/dgpu-oracle.md, Q11)
    #[test]
    fn on_vulkan_rt_s_tiled_texture_of_integer_levels_takes_each_2x2_s_bottom_right_texel() {
        const RGBA8_UINT: u32 = 73;
        let before = tiled_gaps_and_takes();
        let [first, second, third] = tiled_levels_read::<reims_vgpu_vulkan::RtPlatform>(RGBA8_UINT);
        assert_eq!(tiled_gaps_and_takes(), before, "a gap or a take");
        let rows = |x, y| tiled_texel(x, y, 0x5a);
        assert_eq!(first, tiled_level(0, &rows), "level 0");
        let picked = |x, y| rows(2 * x + 1, 2 * y + 1);
        assert_eq!(second, tiled_level(1, &picked), "level 1");
        let picked_twice = |x, y| rows(4 * x + 3, 4 * y + 3);
        assert_eq!(third, tiled_level(2, &picked_twice), "level 2");
    }

    /// On the rt platform, a tiled texture of more than one level of `RGB9E5Float` is rt's tiled
    /// form, neither the platform's own take nor counted as a gap: level 0 reads the buffer's rows
    /// at its first use, and every later level is zero, as an AMD 5300M leaves them (rt's
    /// `Buffer::TILED_LEVELS_NOTE`)
    #[test]
    fn on_vulkan_rt_s_tiled_texture_of_rgb9e5_levels_is_zero_past_its_first() {
        const RGB9E5_FLOAT: u32 = 93;
        let before = tiled_gaps_and_takes();
        let [first, second, third] =
            tiled_levels_read::<reims_vgpu_vulkan::RtPlatform>(RGB9E5_FLOAT);
        assert_eq!(tiled_gaps_and_takes(), before, "a gap or a take");
        assert_eq!(
            first,
            tiled_level(0, &|x, y| tiled_texel(x, y, 0x5a)),
            "level 0"
        );
        assert_eq!(second, tiled_level(1, &|_, _| [0; 4]), "level 1");
        assert_eq!(third, tiled_level(2, &|_, _| [0; 4]), "level 2");
    }

    /// On the rt platform, a tiled texture of more than one level of an integer format
    /// (`RGBA8Uint`) or of `RGB9E5Float`, whose later levels rt makes as no answer of Metal's makes
    /// for every GPU, counts rt's note of them (`metal2vulkan-degrade-gpu-defined-tiled-levels`,
    /// rt's `Buffer::TILED_LEVELS_NOTE`), once a make; one of one level, one of a filterable format
    /// (`BGRA8Unorm`) and the platform's own take (`BGR10_XR`) count none
    #[test]
    fn on_vulkan_rt_s_tiled_texture_of_gpu_defined_levels_counts_rt_s_note() {
        const RGBA8_UINT: u32 = 73;
        const RGB9E5_FLOAT: u32 = 93;
        const BGRA8_UNORM: u32 = 80;
        const BGR10_XR: u32 = 554;
        let code = metal2vulkan_runtime::Buffer::TILED_LEVELS_NOTE.code();
        let before = count_of(code);
        let cases = [
            (RGBA8_UINT, TILED_LEVELS),
            (RGB9E5_FLOAT, TILED_LEVELS),
            (RGBA8_UINT, 1),
            (BGRA8_UNORM, TILED_LEVELS),
            (BGR10_XR, TILED_LEVELS),
        ];
        tiled_made_all::<reims_vgpu_vulkan::RtPlatform>(&cases);
        assert_eq!(count_of(code) - before, 2);
    }

    /// On `P`, through the decoder, a texture of each `(format, levels)` of `cases` with
    /// [`TILED_RECORD`] over a Shared buffer, rows [`TILED_ROW`] apart, each made.
    fn tiled_made_all<P: crate::platform::ApiPlatform>(cases: &[(u32, u32)]) {
        let (mut dec, device) = surface_decoder::<P>();
        buffer_holding(&mut dec, &device, 10, &vec![TILED_PAD; 0x4000]);
        for (n, &(format, levels)) in (20..).zip(cases) {
            let desc = RgfxTextureDescriptor {
                mipmap_level_count: levels,
                ..surface_desc(format, (TILED_SIZE, TILED_SIZE))
            };
            let m = from_buffer_message(n, (10, 0, TILED_ROW), desc, Some(TILED_RECORD));
            let answer = dec.decode(&device, &m).unwrap();
            assert_eq!(answer, Ok(()), "format {format}, {levels} levels");
        }
    }

    /// The counts of `rt-tiled-levels-gap` and `rt-tiled-takes`.
    fn tiled_gaps_and_takes() -> [u64; 2] {
        use reims_vgpu_vulkan::rt_platform::buffer::TILED_LEVELS_GAP_CODE;
        use reims_vgpu_vulkan::rt_platform::tiled::TAKES_CODE;
        [count_of(TILED_LEVELS_GAP_CODE), count_of(TAKES_CODE)]
    }

    /// Level `level` of a texture of [`TILED_SIZE`] whose texel at (`x`, `y`) of that level is
    /// `texel(x, y)`: packed rows of 4-byte texels.
    fn tiled_level(level: u32, texel: &dyn Fn(u64, u64) -> [u8; 4]) -> Vec<u8> {
        let side = (TILED_SIZE >> level).max(1);
        (0..side * side)
            .flat_map(|i| texel(i % side, i / side))
            .collect()
    }

    /// On `P`, through the decoder, a texture of `format`, 4 bytes a texel, of [`TILED_LEVELS`]
    /// levels with [`TILED_RECORD`], object 11, over object 10, a Shared buffer, rows
    /// [`TILED_ROW`] apart, made; then the CPU writes the rows of [`tiled_texel`]'s seed 0x5a, and
    /// blits read levels 0, 1 and 2. Answers the three reads, packed rows.
    fn tiled_levels_read<P: crate::platform::ApiPlatform>(format: u32) -> [Vec<u8>; 3] {
        let (mut dec, device) = surface_decoder::<P>();
        buffer_holding(&mut dec, &device, 10, &vec![TILED_PAD; 0x4000]);
        let desc = RgfxTextureDescriptor {
            mipmap_level_count: TILED_LEVELS,
            ..surface_desc(format, (TILED_SIZE, TILED_SIZE))
        };
        let m = from_buffer_message(11, (10, 0, TILED_ROW), desc, Some(TILED_RECORD));
        assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()), "format {format}");
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0x5a));
        let queue = device.new_command_queue().unwrap();
        tiled_read(&dec, &device, &queue, [0, 1, 2])
    }

    /// On the rt platform, a tiled texture of a block-compressed format (`BC1_RGBA`), of one level
    /// or more, is nil, counted as Metal's refusal (`rt-refused-metal`), as Metal's validation ends
    /// its make (rt's `Refusal::BufferTextureFormat`), and never the platform's own take
    #[test]
    fn on_vulkan_rt_s_compressed_tiled_texture_is_refused_as_metal_s() {
        const BC1_RGBA: u32 = 130;
        let counts = || {
            let [gaps, takes] = tiled_gaps_and_takes();
            [count_of("rt-refused-metal"), gaps, takes]
        };
        let before = counts();
        let cases = [(BC1_RGBA, TILED_LEVELS), (BC1_RGBA, 1)];
        tiled_refused::<reims_vgpu_vulkan::RtPlatform>(&cases);
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [cases.len() as u64, 0, 0]);
    }

    /// On the rt platform, a tiled texture of a format Metal makes no texture over a buffer of, of
    /// one level or more, is nil, counted as Metal's refusal (`rt-refused-metal`) and under its
    /// class's code, as Metal's validation ends its make (rt's `Refusal::BufferTextureFormat`):
    /// a block-compressed one's (`BC1_RGBA`) `rt-tiled-refused-compressed`, a depth one's
    /// (`Depth32Float`) `rt-tiled-refused-depth`, a stencil one's (`Stencil8`)
    /// `rt-tiled-refused-stencil`
    #[test]
    fn on_vulkan_rt_s_tiled_texture_metal_refuses_counts_its_class() {
        use reims_vgpu_vulkan::rt_platform::buffer::{
            TILED_REFUSED_COMPRESSED_CODE, TILED_REFUSED_DEPTH_CODE, TILED_REFUSED_STENCIL_CODE,
        };
        const BC1_RGBA: u32 = 130;
        const DEPTH32_FLOAT: u32 = 252;
        const STENCIL8: u32 = 253;
        let codes = [
            "rt-refused-metal",
            TILED_REFUSED_COMPRESSED_CODE,
            TILED_REFUSED_DEPTH_CODE,
            TILED_REFUSED_STENCIL_CODE,
        ];
        let counts = || codes.map(count_of);
        let before = counts();
        let cases = [
            (BC1_RGBA, TILED_LEVELS),
            (DEPTH32_FLOAT, TILED_LEVELS),
            (DEPTH32_FLOAT, 1),
            (STENCIL8, TILED_LEVELS),
            (STENCIL8, 1),
        ];
        tiled_refused::<reims_vgpu_vulkan::RtPlatform>(&cases);
        let rose: Vec<u64> = (counts().iter().zip(before)).map(|(a, b)| a - b).collect();
        assert_eq!(rose, [5, 1, 2, 2]);
    }

    /// On `P`, through the decoder, a texture of each `(format, levels)` of `cases` with
    /// [`TILED_RECORD`] over a Shared buffer, rows [`TILED_ROW`] apart, each refused.
    fn tiled_refused<P: crate::platform::ApiPlatform>(cases: &[(u32, u32)]) {
        let (mut dec, device) = surface_decoder::<P>();
        buffer_holding(&mut dec, &device, 10, &vec![TILED_PAD; 0x4000]);
        for (n, &(format, levels)) in (20..).zip(cases) {
            let desc = RgfxTextureDescriptor {
                mipmap_level_count: levels,
                ..surface_desc(format, (TILED_SIZE, TILED_SIZE))
            };
            let m = from_buffer_message(n, (10, 0, TILED_ROW), desc, Some(TILED_RECORD));
            let answer = dec.decode(&device, &m).unwrap();
            let what = format!("format {format}, {levels} levels");
            assert_eq!(answer, Err(DecodeError::Refused), "{what}");
            assert!(dec.object(context_obj(n)).is_none(), "{what}");
        }
    }

    /// On the rt platform, a tiled texture of more than one level of a format rt makes no such
    /// levels of (`BGR10_XR`, which every device holds through a conversion its blits do not
    /// filter: `Gap::MipmapFilter`), whose create is not answered (the guest's driver took no
    /// `SURFACE_HOLD`, as on every host whose GPU's memory is its own), is made by the platform's
    /// own take, counted (`rt-tiled-levels-gap`): its level 0 reads the buffer's rows at its
    /// first use, a CPU write with no call reaches it not, and it reads them again at its first
    /// use after a `TEXTURE_DID_MODIFY_DATA`, the CPU's writes after the message among them, as
    /// the x86 Macs' level 0 does (docs/graphics-kext/dgpu-oracle.md, Q11)
    #[test]
    fn on_vulkan_rt_s_unanswered_tiled_texture_of_levels_rt_makes_none_of_reads_its_rows() {
        use reims_vgpu_vulkan::rt_platform::buffer::TILED_LEVELS_GAP_CODE;
        let before = count_of(TILED_LEVELS_GAP_CODE);
        let r = tiled_gap_level_0::<reims_vgpu_vulkan::RtPlatform>();
        assert_eq!(count_of(TILED_LEVELS_GAP_CODE) - before, 1);
        let rows = |seed: u8| -> Vec<u8> {
            (0..TILED_SIZE * TILED_SIZE)
                .flat_map(|i| tiled_texel(i % TILED_SIZE, i / TILED_SIZE, seed))
                .collect()
        };
        assert_eq!(r[0], rows(0x5a), "level 0 at the first use");
        assert_eq!(r[1], rows(0x5a), "level 0 after a write with no call");
        assert_eq!(r[2], rows(0x3c), "level 0 after the message");
    }

    /// On `P`, through a decoder whose guest's driver took no `SURFACE_HOLD`, a `BGR10_XR`
    /// texture of [`TILED_LEVELS`] levels with [`TILED_RECORD`], object 11, over object 10, a
    /// Shared buffer, rows [`TILED_ROW`] apart, its create not answered; then, in order: the CPU
    /// writes the rows of [`tiled_texel`]'s seed 0x5a, and a blit reads level 0; the CPU writes
    /// those of seed 0xa5, and a blit reads it again; the decoder takes a
    /// `TEXTURE_DID_MODIFY_DATA` of the texture, the CPU writes the rows of seed 0x3c, and a blit
    /// reads it once more. Answers the three reads, packed rows.
    fn tiled_gap_level_0<P: crate::platform::ApiPlatform>() -> [Vec<u8>; 3] {
        const BGR10_XR: u32 = 554;
        let (mut dec, device) = surface_decoder::<P>();
        buffer_holding(&mut dec, &device, 10, &vec![TILED_PAD; 0x4000]);
        let desc = RgfxTextureDescriptor {
            mipmap_level_count: TILED_LEVELS,
            ..surface_desc(BGR10_XR, (TILED_SIZE, TILED_SIZE))
        };
        let m = from_buffer_message(11, (10, 0, TILED_ROW), desc, Some(TILED_RECORD));
        assert!(!dec.surface_hold_taken(), "the hold is taken");
        assert!(!dec.answers_create(&m), "the create is answered");
        assert_eq!(dec.decode(&device, &m).unwrap(), Ok(()));
        let queue = device.new_command_queue().unwrap();
        let read = |dec: &GraphicsDecoder<P>| {
            let [level_0] = tiled_read(dec, &device, &queue, [0]);
            level_0
        };
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0x5a));
        let first = read(&dec);
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0xa5));
        let unmarked = read(&dec);
        let modified = modified_message(11, Some(TILED_DID_MODIFY_DATA));
        assert_eq!(dec.decode(&device, &modified).unwrap(), Ok(()));
        tiled_write_rows(&dec, |x, y| tiled_texel(x, y, 0x3c));
        let marked = read(&dec);
        [first, unmarked, marked]
    }

    /// On the rt platform, a blit's copy into a buffer from a view of a tiled texture is counted
    /// (`rt-tiled-level-reads`) where the level it reads is past the texture's first, the view's
    /// first level counted in: a view of levels 1 to 5, its levels 0 and 2 (the texture's 1 and
    /// 3), and a view of every level, its level 1; that view's level 0 is not
    #[test]
    fn on_vulkan_rt_s_copy_from_a_view_of_a_tiled_texture_s_later_level_is_counted() {
        use reims_vgpu_vulkan::rt_platform::blit::TILED_LEVEL_READS_CODE;
        let before = count_of(TILED_LEVEL_READS_CODE);
        let copies = [(1, 0), (1, 2), (0, 0), (0, 1)];
        tiled_view_levels_copied::<reims_vgpu_vulkan::RtPlatform>(&copies);
        let later = (copies.iter())
            .filter(|&&(first, level)| first + level >= 1)
            .count() as u64;
        assert_eq!(count_of(TILED_LEVEL_READS_CODE) - before, later);
    }

    /// On `P`, [`tiled_made`]'s texture of [`TILED_LEVELS`] levels, and for each `(first, level)`
    /// of `copies` a view of it from level `first` to its last, whose level `level` a blit copies
    /// whole into a Shared buffer, in one command buffer, which completes with no error.
    fn tiled_view_levels_copied<P: crate::platform::ApiPlatform>(copies: &[(u64, u64)]) {
        use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use reims_vgpu_vulkan::core::platform::resource::Texture as _;
        use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize, NsRange};
        let (dec, device, made) = tiled_made::<P>(0, TILED_ROW);
        assert_eq!(made, Ok(()));
        let Some(ObjHandle::Texture(t)) = dec.object(context_obj(11)) else {
            panic!("no texture");
        };
        let views: Vec<_> = (copies.iter())
            .map(|&(first, _)| {
                let levels = NsRange {
                    location: first,
                    length: u64::from(TILED_LEVELS) - first,
                };
                let slices = NsRange {
                    location: 0,
                    length: 1,
                };
                (t.new_texture_subview(80, 2, levels, slices).unwrap()).expect("no view")
            })
            .collect();
        let out = (device
            .new_buffer_of_length(OnFault::Return, 0x4000, 0)
            .unwrap())
        .unwrap();
        let queue = device.new_command_queue().unwrap();
        let cb = queue.command_buffer(OnFault::Return).unwrap().unwrap();
        let e = cb.blit_encoder(OnFault::Return).unwrap().unwrap();
        for (view, &(first, level)) in views.iter().zip(copies) {
            let side = (TILED_SIZE >> (first + level)).max(1);
            let copy = BlitCmd::CopyTextureToBuffer {
                source_texture: view,
                source_slice: 0,
                source_level: level,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: MtlSize::new(side, side, 1),
                destination_buffer: &out,
                destination_offset: 0,
                destination_bytes_per_row: side * 4,
                destination_bytes_per_image: side * side * 4,
            };
            e.encode(OnFault::Return, copy).unwrap().go_on();
        }
        e.encode(OnFault::Return, BlitCmd::EndEncoding)
            .unwrap()
            .go_on();
        cb.commit(OnFault::Return).unwrap();
        cb.wait_until_completed(OnFault::Return).unwrap();
        assert!(cb.error().is_none(), "{:?}", cb.error());
    }

    /// What a `SAMPLER_CREATE` costs the host, through the decoder as the guest's waited create
    /// reaches it ([`GraphicsDecoder::sampler_state`]), with 1, 64 and 1000 of the context's
    /// samplers alive, and its `OBJECT_DESTROY` after it, so as many stay alive: each create a
    /// descriptor of its own, as the bundle's state cache sends one only for a descriptor it has
    /// not made. A measurement, run by hand (`--run-ignored only --no-capture`); it prints the
    /// mean, median and 99th percentile of each. `RVG_SAMPLER_BENCH_LIVE` (comma-separated) sets
    /// other live counts.
    fn sampler_create_cost<P: crate::platform::ApiPlatform>() {
        use reims_vgpu_vulkan::core::platform::os::Clock as _;
        let (mut dec, device) = surface_decoder::<P>();
        let platform = P::process();
        let now = || platform.clock().now_mono();
        let create = |obj_id, lod_max: f32| RgfxSamplerCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_SAMPLER_CREATE,
                size: size_of::<RgfxSamplerCreate>() as u32,
                seqno: 1,
            },
            obj_id,
            min_filter: 1,
            mag_filter: 1,
            max_anisotropy: 1,
            flags: 0b001,
            lod_max_clamp_bits: lod_max.to_bits(),
            ..RgfxSamplerCreate::default()
        };
        let destroy = |obj_id| RgfxObjectDestroy {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_OBJECT_DESTROY,
                size: size_of::<RgfxObjectDestroy>() as u32,
                seqno: 0,
            },
            obj_id,
        };
        let stats = |mut us: Vec<f64>| {
            us.sort_by(f64::total_cmp);
            let mean = us.iter().sum::<f64>() / us.len() as f64;
            (mean, us[us.len() / 2], us[us.len() * 99 / 100])
        };
        let mut lod = 1000.0f32;
        let mut next = 1u64;
        let mut alive = std::collections::VecDeque::new();
        const ROUNDS: usize = 2000;
        let counts: Vec<usize> = std::env::var("RVG_SAMPLER_BENCH_LIVE")
            .map(|v| v.split(',').map(|n| n.trim().parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![1, 64, 1000]);
        for live in counts {
            while alive.len() < live {
                lod -= 0.25;
                let answer = dec.sampler_state(&device, create(context_obj(next), lod).as_bytes());
                assert_eq!(answer.unwrap().unwrap().status, RGFX_STATUS_OK);
                dec.end_message();
                alive.push_back(next);
                next += 1;
            }
            let (mut made, mut dropped) = (Vec::new(), Vec::new());
            for _ in 0..ROUNDS {
                lod -= 0.25;
                let message = create(context_obj(next), lod);
                let t0 = now();
                let answer = dec.sampler_state(&device, message.as_bytes());
                let t1 = now();
                assert_eq!(answer.unwrap().unwrap().status, RGFX_STATUS_OK);
                dec.end_message();
                alive.push_back(next);
                next += 1;
                let gone = destroy(context_obj(alive.pop_front().unwrap()));
                let t2 = now();
                assert_eq!(dec.decode(&device, gone.as_bytes()).unwrap(), Ok(()));
                let t3 = now();
                dec.end_message();
                made.push(t1.saturating_duration_since(t0).as_secs_f64() * 1e6);
                dropped.push(t3.saturating_duration_since(t2).as_secs_f64() * 1e6);
            }
            let (m, p50, p99) = stats(made);
            let (dm, dp50, dp99) = stats(dropped);
            println!(
                "sampler_create_cost: {live} alive: create {m:.2} us (p50 {p50:.2}, p99 {p99:.2}), \
                 destroy {dm:.2} us (p50 {dp50:.2}, p99 {dp99:.2}), {ROUNDS} rounds"
            );
        }
    }

    /// [`sampler_create_cost`] on the Vulkan platform.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn on_vulkan_sampler_create_cost_by_live_samplers() {
        sampler_create_cost::<reims_vgpu_vulkan::RtPlatform>();
    }

    /// The bound of rt's `PlaneSampleConversion` note that metal2vulkan recorded for a linear
    /// sample of a `YCBCR10_420_2P` texture over a video-range 'x420' surface of BT.2020: the
    /// largest difference from Metal's sample over 12 x 6 texels of 10-bit noise codes under edge,
    /// border and repeat addressing (its docs/API.md at ce1d6ab05b).
    const BOUND_505_VIDEO_BT2020: f32 = 0.3320;

    /// On the rt platform, the 505 texture WindowServer composites the wallpaper's video frames
    /// through, over the bundle's copy of its 'x420' surface of BT.2020 with the surface's facts,
    /// is rt's texture over both planes: never counted as unbuilt, its make noted under rt's
    /// `PlaneSampleConversion` note (`metal2vulkan-degrade-plane-sample-conversion`). Its linear,
    /// clamp-to-edge samples of noise codes ([`ycbcr_bytes`], [`ycbcr_probe`]) each lie within
    /// that note's recorded bound for the surface's range and matrix
    /// ([`BOUND_505_VIDEO_BT2020`]) of Metal's ([`METAL_505`]), their alpha 1; the largest
    /// difference of each channel is printed. On a device whose limits hold no second-plane array
    /// rt refuses the make, counted as its gap, and the test says so.
    #[test]
    fn on_vulkan_rt_s_505_texture_samples_metal_s_within_its_recorded_bound() {
        let codes = [
            "rt-unbuilt-iosurface-texture",
            "rt-refused-gap",
            "metal2vulkan-degrade-plane-sample-conversion",
        ];
        let before = codes.map(crate::platform::counted);
        let ours = ycbcr_through_the_decoder::<reims_vgpu_vulkan::RtPlatform>();
        let after = codes.map(crate::platform::counted);
        let Some(ours) = ours else {
            assert_eq!(
                (after[0] - before[0], after[1] - before[1]),
                (0, 1),
                "the 505 texture: refused as rt's gap, never unbuilt"
            );
            eprintln!("SKIPPED 505: the device holds no second-plane array; refused, counted");
            return;
        };
        assert_eq!(
            after[0] - before[0],
            0,
            "the 505 texture: made, never unbuilt"
        );
        assert!(after[2] > before[2], "the 505 texture: its make noted");
        assert_eq!(ours.len(), METAL_505.len(), "a sample for each of Metal's");
        let mut largest = [0f32; 3];
        for (i, (got, metal)) in ours.iter().zip(&METAL_505).enumerate() {
            assert!(got[3] == 1.0, "sample {i}: alpha {}", got[3]);
            let channels = got.iter().zip(metal).zip(&mut largest);
            for (c, ((&sampled, &recorded), largest)) in channels.enumerate() {
                let recorded = f32::from_bits(recorded);
                let apart = (sampled - recorded).abs();
                *largest = largest.max(apart);
                assert!(
                    apart <= BOUND_505_VIDEO_BT2020,
                    "sample {i}, channel {c}: {sampled} where Metal's is {recorded}, {apart} apart"
                );
            }
        }
        let [r, g, b] = largest;
        println!(
            "505 over an 'x420' surface of BT.2020: the largest difference from Metal's sample, \
             red {r:.4}, green {g:.4}, blue {b:.4} (bound {BOUND_505_VIDEO_BT2020})"
        );
    }

    /// A render and a compute pipeline create each resolve their functions from a
    /// library, call the right platform creator, store the handle and emit a
    /// reflection reply keyed to the create's seqno; a pipeline that names a
    /// non-library is a bad reference and makes nothing.
    #[test]
    fn render_and_compute_pipeline_creates() {
        use reims_vgpu_vulkan::core::sync::Mutex;

        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );

        let replies = Arc::new(Mutex::new(Vec::<RgfxPipelineReflection>::new()));
        let sink_replies = Arc::clone(&replies);
        dec.set_reflection_sink(Arc::new(move |r: PipelineReply| {
            sink_replies.lock().push(r.reflection);
        }));

        // A library the pipelines draw their functions from.
        let air = [1u8, 2, 3, 4];
        let mut lib_msg = RgfxLibraryCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_LIBRARY_CREATE,
                size: (RGFX_LIBRARY_BYTES_OFFSET as usize + air.len()).next_multiple_of(8) as u32,
                seqno: 0,
            },
            obj_id: 1,
            byte_length: air.len() as u64,
            ..RgfxLibraryCreate::default()
        }
        .as_bytes()
        .to_vec();
        lib_msg.extend_from_slice(&air);
        assert_eq!(dec.decode(&device, &lib_msg).unwrap(), Ok(()));

        // A render pipeline: vertex and fragment names in the tail, colour
        // attachment 0 BGRA8Unorm with source-over blend.
        let render_msg = |obj_id: u64, seqno: u64, vlib: u64, flib: u64| {
            let head = size_of::<RgfxRenderPipelineCreate>() as u32;
            let (vn, fnm) = (b"vmain".as_slice(), b"fmain".as_slice());
            let mut colors = [RgfxColorAttachmentDesc::default(); 8];
            colors[0] = RgfxColorAttachmentDesc {
                pixel_format: 80,
                blending_enabled: 1,
                source_rgb_blend_factor: 1,
                destination_rgb_blend_factor: 5,
                rgb_blend_operation: 0,
                source_alpha_blend_factor: 1,
                destination_alpha_blend_factor: 5,
                alpha_blend_operation: 0,
                write_mask: 0xf,
                reserved_24: 0,
            };
            let total = (head as usize + vn.len() + fnm.len()).next_multiple_of(8);
            let m = RgfxRenderPipelineCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_RENDER_PIPELINE_CREATE,
                    size: total as u32,
                    seqno,
                },
                obj_id,
                vertex_library_obj_id: vlib,
                fragment_library_obj_id: flib,
                vertex_name_offset: head,
                vertex_name_len: vn.len() as u32,
                fragment_name_offset: head + vn.len() as u32,
                fragment_name_len: fnm.len() as u32,
                raster_sample_count: 1,
                color_attachment_count: 1,
                colors,
                ..RgfxRenderPipelineCreate::default()
            };
            let mut bytes = m.as_bytes().to_vec();
            bytes.extend_from_slice(vn);
            bytes.extend_from_slice(fnm);
            bytes.resize(total, 0);
            bytes
        };

        let m = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &render_msg(100, 7, 1, 1)).unwrap(),
            Ok(())
        );
        assert_eq!(
            p.call_log()
                .sels_since(m)
                .iter()
                .filter(|s| **s == "newRenderPipelineStateWithDescriptor:error:")
                .count(),
            1
        );
        {
            let r = replies.lock();
            assert_eq!(r.len(), 1);
            assert_eq!(r[0].header.seqno, 7);
            assert_eq!(r[0].obj_id, 100);
            assert_eq!(r[0].status, RGFX_PIPELINE_OK);
            assert_eq!(r[0].kind, RGFX_PIPELINE_KIND_RENDER);
            assert_eq!(r[0].max_total_threads_per_threadgroup, 1024);
        }

        // A compute pipeline from a function in the same library.
        let compute_msg = |obj_id: u64, seqno: u64, lib: u64| {
            let head = size_of::<RgfxComputePipelineCreate>() as u32;
            let name = b"cmain".as_slice();
            let total = (head as usize + name.len()).next_multiple_of(8);
            let m = RgfxComputePipelineCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_COMPUTE_PIPELINE_CREATE,
                    size: total as u32,
                    seqno,
                },
                obj_id,
                function_library_obj_id: lib,
                name_offset: head,
                name_len: name.len() as u32,
                ..RgfxComputePipelineCreate::default()
            };
            let mut bytes = m.as_bytes().to_vec();
            bytes.extend_from_slice(name);
            bytes.resize(total, 0);
            bytes
        };

        let m = p.call_log().mark();
        assert_eq!(
            dec.decode(&device, &compute_msg(101, 8, 1)).unwrap(),
            Ok(())
        );
        assert_eq!(
            p.call_log()
                .sels_since(m)
                .iter()
                .filter(|s| **s == "newComputePipelineStateWithDescriptor:options:reflection:error:")
                .count(),
            1
        );
        {
            let r = replies.lock();
            assert_eq!(r.len(), 2);
            assert_eq!(r[1].obj_id, 101);
            assert_eq!(r[1].kind, RGFX_PIPELINE_KIND_COMPUTE);
            assert_eq!(r[1].thread_execution_width, 32);
        }

        // Both pipelines are held alongside the library.
        assert_eq!(dec.object_count(), 3);

        // A render create that names a non-library is a bad reference: no handle, and a
        // refusal for its reply, which its process waits for.
        assert_eq!(
            dec.decode(&device, &render_msg(102, 9, 999, 999)).unwrap(),
            Err(DecodeError::BadReference)
        );
        assert_eq!(dec.object_count(), 3);
        let r = replies.lock();
        assert_eq!(r.len(), 3);
        assert_eq!((r[2].obj_id, r[2].header.seqno), (102, 9));
        assert_eq!(
            (r[2].status, r[2].kind),
            (RGFX_PIPELINE_REFUSED, RGFX_PIPELINE_KIND_RENDER)
        );
    }

    /// The walk of a decoder's tables at its device's loss lets go of the decoder's state, where
    /// the decoder went during the walk and its hold is the last, on a thread of its own, not on
    /// the walk's (rt's completion thread at a loss); where the decoder is still there, the walk
    /// lets go of nothing and starts no thread
    #[test]
    fn a_loss_walk_holding_a_decoder_s_state_last_lets_it_go_off_its_own_thread() {
        use std::sync::mpsc;
        use std::time::Duration;

        /// Sends the name of the thread it is dropped on.
        struct Tell(mpsc::Sender<Option<String>>);
        impl Drop for Tell {
            fn drop(&mut self) {
                let _ = self
                    .0
                    .send(std::thread::current().name().map(str::to_owned));
            }
        }

        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: 1,
            gpu_address: 0x4_0000,
            length: 65536,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        dec.end_message();
        // The state's drop drops the hook, which tells the thread it was dropped on.
        let (tx, rx) = mpsc::channel();
        let tell = Tell(tx);
        dec.set_walk_hook(Some(Arc::new(move |_: usize| {
            let _ = &tell;
        })));
        let walk = dec.table_walk();
        let spawned = |p: &FakePlatform| {
            (p.fake_threads().spawned().into_iter())
                .filter(|&(name, _)| name == TABLES_LET_GO)
                .count()
        };

        // The decoder outlives the walk: nothing is let go of, and no thread started.
        let mut seen = 0;
        let walked = walk.each(Duration::from_secs(5), &mut |_, _, _, _| seen += 1);
        assert_eq!((walked, seen), ((1, Vec::new(), false), 1));
        assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert_eq!(spawned(&p), 0);

        // The decoder goes during the walk: the walk's hold is the last, and the state goes on
        // the let-go thread once the walk is done.
        let mut held = Some(dec);
        let walked = walk.each(Duration::from_secs(5), &mut |_, _, _, _| drop(held.take()));
        assert_eq!(walked, (1, Vec::new(), false));
        assert!(held.is_none());
        let on = rx.recv_timeout(Duration::from_secs(10));
        assert_eq!(on, Ok(Some(TABLES_LET_GO.to_owned())));
        assert_eq!(spawned(&p), 1);
        assert!(!walk.is_live());
    }

    /// A Private block's give-back asks no device cache's buffer its address
    /// (`addresses_in_use`), so a cache whose address lies in the block given back does not keep
    /// it; a buffer the giver's guest placed there does, and another context's there does not.
    #[test]
    fn a_private_give_asks_no_cache_buffer_its_address() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        let buffer = || (device.new_buffer_of_length(OnFault::Return, 0x100, 0)).unwrap();
        let (cache, placed) = (buffer().unwrap(), buffer().unwrap());
        let (cache_at, placed_at) = (cache.gpu_address(), placed.gpu_address());
        dec.store(1, Entry::of(ObjHandle::Buffer(cache)).over_cache(true));
        assert!(
            !dec.addresses_in_use(0, cache_at, 0x100),
            "the cache's buffer"
        );
        dec.store(2, Entry::of(ObjHandle::Buffer(placed)));
        assert!(
            dec.addresses_in_use(0, placed_at, 0x100),
            "the guest's buffer"
        );
        assert!(
            !dec.addresses_in_use(1, placed_at, 0x100),
            "another context's buffer"
        );
    }

    /// A pin is named to the platform as a range of a Private block (`BufferDesc::pin_block`,
    /// `HeapDesc::pin_block`) only where its sender holds the block: a context's `BUFFER_CREATE`
    /// and `HEAP_CREATE` in the block it took carry the block's number, another context's at
    /// addresses in that block carry none, and so does a pin that runs past the block's end. The
    /// number goes to the platform's descriptor alone: each object's `gpuAddress` is the guest's
    /// pin, as the testkit's platform keeps every pin.
    #[test]
    fn a_pin_names_a_private_block_only_to_the_block_s_holder() {
        use crate::pool::{BlockError, BlockId, BlockInfo, BlockSource, MemoryClass};
        use reims_vgpu_graphics::wire::{RGFX_CONTEXT_OBJ_ID_SHIFT, RgfxHeapCreate};
        use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
        /// One Private block of 128 KiB at 2^40, number 7.
        struct Source;
        impl BlockSource for Source {
            fn take_block(&self, class: MemoryClass, len: u64) -> Result<BlockInfo, BlockError> {
                assert_eq!((class, len), (MemoryClass::Private, 0x2_0000));
                Ok(BlockInfo {
                    id: BlockId(7),
                    class,
                    len,
                    gpu_address: 1 << 40,
                    contents: None,
                })
            }
            fn release_block(&self, _: BlockId) -> Result<(), BlockError> {
                Ok(())
            }
        }
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        let now = Box::new(|| MonoTime::from_nanos(0));
        let ledger = PrivateBlocks::new(Some(Arc::new(Source)), now);
        dec.set_private_blocks(ledger.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        ledger.take(
            1,
            0x2_0000,
            Box::new(move |taken| {
                let _ = tx.send(taken);
            }),
        );
        let taken = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("answered");
        let block = 1 << 40;
        assert_eq!(taken, Ok((block, 0x2_0000)));
        let obj = |context: u64, n: u64| (context << RGFX_CONTEXT_OBJ_ID_SHIFT) | n;
        let buffer = |obj_id, gpu_address, length| RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id,
            gpu_address,
            length,
            options: 0x20,
            ..RgfxBufferCreate::default()
        };
        let heap = |obj_id, gpu_address| RgfxHeapCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_CREATE,
                size: size_of::<RgfxHeapCreate>() as u32,
                seqno: 0,
            },
            obj_id,
            gpu_address,
            size_bytes: 0x4000,
            options: 0x20,
            heap_type: 0,
        };
        // The block number each make's descriptor names.
        let named = |dec: &mut GraphicsDecoder<FakePlatform>, message: &[u8]| {
            let mark = p.call_log().mark();
            assert_eq!(dec.decode(&device, message).unwrap(), Ok(()));
            let calls = p.call_log().since(mark);
            let make = calls.iter().find(|c| c.sel.starts_with("new"));
            let Some(Arg::Val(desc)) = make.and_then(|c| c.args.last()) else {
                panic!("no descriptor: {calls:?}");
            };
            let at = desc.find("pin_block: ").unwrap() + "pin_block: ".len();
            desc[at..].split([',', ' ']).next().unwrap().to_owned()
        };
        let makes = [
            (
                1,
                buffer(obj(1, 1), block + 0x1000, 0x1000)
                    .as_bytes()
                    .to_vec(),
                "Some(7)",
            ),
            (
                1,
                heap(obj(1, 2), block + 0x1_0000).as_bytes().to_vec(),
                "Some(7)",
            ),
            (
                1,
                buffer(obj(1, 3), block + 0x1_f000, 0x2000)
                    .as_bytes()
                    .to_vec(),
                "None",
            ),
            (
                2,
                buffer(obj(2, 1), block + 0x8000, 0x1000)
                    .as_bytes()
                    .to_vec(),
                "None",
            ),
            (
                2,
                heap(obj(2, 2), block + 0x1_8000).as_bytes().to_vec(),
                "None",
            ),
        ];
        for (context, message, want) in &makes {
            dec.set_context(Some(*context));
            assert_eq!(named(&mut dec, message), *want, "context {context}");
        }
        dec.set_context(None);
        for (obj_id, pin) in [
            (obj(1, 1), block + 0x1000),
            (obj(1, 2), block + 0x1_0000),
            (obj(1, 3), block + 0x1_f000),
            (obj(2, 1), block + 0x8000),
            (obj(2, 2), block + 0x1_8000),
        ] {
            assert_eq!(dec.gpu_address_of(obj_id), Some(pin), "{obj_id:#x}");
        }
        ledger.close();
    }

    /// What a texture over a buffer asked is one kind for each creator, pixel format, size,
    /// levels, usage, bytes per row, offset's remainder of 256, storage mode and heap its record
    /// says, and what its buffer's bytes are ([`asked_pitch`]), and its line names each
    /// ([`asked_pitch_line`]).
    #[test]
    fn an_asked_pitch_names_its_creator_size_usage_row_and_offset_past_256() {
        let desc = RgfxTextureDescriptor {
            pixel_format: 80,
            width: 1000,
            height: 600,
            mipmap_level_count: 1,
            usage: 0x5,
            ..Default::default()
        };
        let named = creator::Named {
            creator: creator::Creator::Tiled,
            asked: creator::AskedStorage::Managed,
            in_heap: true,
        };
        let pages = creator::Under::Pages;
        let asked = asked_pitch("tiled", &desc, (0x1_0040, 4096), Some(named), pages);
        assert_eq!(
            asked,
            asked_pitch("tiled", &desc, (0x40, 4096), Some(named), pages)
        );
        for other in [
            asked_pitch("public", &desc, (0x40, 4096), Some(named), pages),
            asked_pitch("tiled", &desc, (0x40, 4000), Some(named), pages),
            asked_pitch("tiled", &desc, (0x40, 4096), None, pages),
            asked_pitch(
                "tiled",
                &RgfxTextureDescriptor { usage: 0x1, ..desc },
                (0x40, 4096),
                Some(named),
                pages,
            ),
            asked_pitch(
                "tiled",
                &desc,
                (0x40, 4096),
                Some(named),
                creator::Under::Scanout,
            ),
        ] {
            assert_ne!(asked, other);
        }
        assert_eq!(
            asked_pitch_line(asked),
            "a texture over a buffer asked, the first of its kind: creator tiled, pixel format 80, \
             1000 by 600, 1 level, usage 0x5, its descriptor Managed, over a heap's buffer, its \
             bytes in the process's own pages, 4096 bytes a row, its offset 64 past a multiple of \
             256"
        );
        let unnamed = RgfxTextureDescriptor {
            mipmap_level_count: 6,
            ..desc
        };
        assert_eq!(
            asked_pitch_line(asked_pitch(
                "unnamed",
                &unnamed,
                (0x40, 4096),
                None,
                creator::Under::Scanout
            )),
            "a texture over a buffer asked, the first of its kind: creator unnamed, pixel format \
             80, 1000 by 600, 6 levels, usage 0x5, its bytes in a display's scanout, 4096 bytes a \
             row, its offset 64 past a multiple of 256"
        );
    }

    /// A decoder on the fake platform with context 1's first chunk of resource ids and a 64 KiB
    /// buffer, context 1's object 10.
    fn creator_decoder() -> (
        Arc<FakePlatform>,
        <FakePlatform as Platform>::Device,
        GraphicsDecoder<FakePlatform>,
    ) {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(Region::new(0x10000).unwrap()),
        );
        let grant = RgfxResourceIdChunk {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_RESOURCE_ID_CHUNK,
                size: size_of::<RgfxResourceIdChunk>() as u32,
                seqno: 0,
            },
            context: 1,
            chunk: 0,
        };
        assert_eq!(dec.decode(&device, grant.as_bytes()).unwrap(), Ok(()));
        let buffer = RgfxBufferCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_BUFFER_CREATE,
                size: size_of::<RgfxBufferCreate>() as u32,
                seqno: 0,
            },
            obj_id: context_obj(10),
            length: 0x10000,
            ..RgfxBufferCreate::default()
        };
        assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        (p, device, dec)
    }

    /// A `TEXTURE_FROM_BUFFER` whose record names the tiled creator is made by the platform's
    /// tiled form, of one level too, and one whose record names the public creator by its public
    /// form; one of its struct alone (104 bytes, a guest that did not take `TEXTURE_CREATOR`) by
    /// its levels: of one level by the public form, of more by the tiled form. One past its struct
    /// by less than the record (105 to 111 bytes), and a public texture of more than one level,
    /// are malformed and make nothing. Each texture made counts under its creator: made,
    /// mipmapped, its descriptor's storage mode and its buffer a heap's. The buffer, one the
    /// device made, is the host's memory ([`creator::Under::Host`]), as is an object the context
    /// does not hold.
    #[test]
    fn a_texture_over_a_buffer_is_made_by_the_form_of_the_creator_it_names() {
        let (p, device, mut dec) = creator_decoder();
        assert_eq!(dec.under_of(context_obj(10)), creator::Under::Host);
        assert_eq!(dec.under_of(context_obj(99)), creator::Under::Host);
        let desc = |levels: u32| RgfxTextureDescriptor {
            mipmap_level_count: levels,
            ..surface_desc(80, (64, 64))
        };
        let public = RgfxTextureFromBufferCreator {
            creator: RGFX_TEXTURE_CREATOR_PUBLIC,
            descriptor_storage_mode: 0,
            flags: 0,
        };
        let in_heap = RgfxTextureFromBufferCreator {
            flags: RGFX_TEXTURE_CREATOR_IN_HEAP,
            ..TILED_RECORD
        };
        let codes = [
            "texture-over-buffer-made-unnamed",
            "texture-over-buffer-mipmapped-unnamed",
            "texture-over-buffer-made-tiled",
            "texture-over-buffer-mipmapped-tiled",
            "texture-over-buffer-asked-managed-tiled",
            "texture-over-buffer-in-heap-tiled",
            "texture-over-buffer-made-public",
            "texture-over-buffer-asked-shared-public",
        ];
        let before = codes.map(crate::platform::counted);
        let over = (10, 0, 64 * 4);
        let made = |dec: &mut GraphicsDecoder<FakePlatform>, message: &[u8]| {
            dec.decode(&device, message).unwrap()
        };
        assert_eq!(
            made(&mut dec, &from_buffer_message(11, over, desc(1), None)),
            Ok(())
        );
        assert_eq!(
            made(&mut dec, &from_buffer_message(12, over, desc(3), None)),
            Ok(())
        );
        let tiled_one = from_buffer_message(13, over, desc(1), Some(TILED_RECORD));
        assert_eq!(made(&mut dec, &tiled_one), Ok(()));
        let tiled_three = from_buffer_message(14, over, desc(3), Some(in_heap));
        assert_eq!(made(&mut dec, &tiled_three), Ok(()));
        let public_one = from_buffer_message(15, over, desc(1), Some(public));
        assert_eq!(made(&mut dec, &public_one), Ok(()));
        let log = p.call_log();
        let (one, tiled) = (
            "newTextureWithDescriptor:offset:bytesPerRow:",
            "newTiledTextureWithDescriptor:offset:bytesPerRow:",
        );
        // The public form: the one of one level with no record, and the public one; the tiled
        // form: the one of 3 levels with no record, and both tiled ones.
        assert_eq!(log.calls_to(one).len(), 2);
        assert_eq!(log.calls_to(tiled).len(), 3);

        // Malformed, with nothing made: a record cut short, and a public texture of 3 levels.
        for size in 105..112 {
            let mut cut = from_buffer_message(16, over, desc(1), Some(TILED_RECORD));
            cut.truncate(size);
            cut[4..8].copy_from_slice(&(size as u32).to_le_bytes());
            assert_eq!(
                made(&mut dec, &cut),
                Err(DecodeError::Malformed),
                "{size} bytes"
            );
        }
        let public_three = from_buffer_message(17, over, desc(3), Some(public));
        assert_eq!(made(&mut dec, &public_three), Err(DecodeError::Malformed));
        assert_eq!(log.calls_to(one).len(), 2);
        assert_eq!(log.calls_to(tiled).len(), 3);
        assert!(dec.object(context_obj(16)).is_none());
        assert!(dec.object(context_obj(17)).is_none());

        // Each made counted under its creator: two unnamed, one of 3 levels; two tiled, one of 3
        // levels, both of a Managed descriptor, one over a heap's buffer; one public, of a Shared
        // descriptor.
        let after = codes.map(crate::platform::counted);
        for ((code, before), (after, want)) in
            (codes.iter().zip(before)).zip(after.into_iter().zip([2, 1, 2, 1, 2, 1, 1, 1]))
        {
            assert!(after >= before + want, "{code}: {before} then {after}");
        }
    }

    /// A `TEXTURE_DID_MODIFY_DATA` with a cause is carried out as one of its struct alone (24
    /// bytes, a guest that did not take `TEXTURE_CREATOR`): the platform's `didModifyData` of the
    /// texture, once each. One past its struct by less than the cause (25 to 31 bytes) is
    /// malformed and calls nothing. Each counts by its cause and its texture's creator, or as
    /// unnamed.
    #[test]
    fn a_texture_s_modified_data_is_carried_out_alike_with_its_cause_or_none() {
        let (p, device, mut dec) = creator_decoder();
        let desc = surface_desc(80, (64, 64));
        let tiled = from_buffer_message(11, (10, 0, 64 * 4), desc, Some(TILED_RECORD));
        assert_eq!(dec.decode(&device, &tiled).unwrap(), Ok(()));
        let replaced = RgfxTextureDidModifyDataCause {
            cause: RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION,
            ..TILED_DID_MODIFY_DATA
        };
        let codes = [
            "texture-modified-unnamed",
            "texture-modified-did-modify-data-tiled",
            "texture-modified-replace-region-tiled",
        ];
        let before = codes.map(crate::platform::counted);
        for cause in [None, Some(TILED_DID_MODIFY_DATA), Some(replaced)] {
            let message = modified_message(11, cause);
            assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()), "{cause:?}");
        }
        let called = || p.call_log().calls_to("didModifyData").len();
        assert_eq!(called(), 3);
        for size in 25..32 {
            let mut cut = modified_message(11, Some(TILED_DID_MODIFY_DATA));
            cut.truncate(size);
            cut[4..8].copy_from_slice(&(size as u32).to_le_bytes());
            assert_eq!(
                dec.decode(&device, &cut).unwrap(),
                Err(DecodeError::Malformed),
                "{size} bytes"
            );
        }
        assert_eq!(called(), 3);
        let after = codes.map(crate::platform::counted);
        for ((code, before), after) in codes.iter().zip(before).zip(after) {
            assert!(after > before, "{code}: {before} then {after}");
        }
    }
}
