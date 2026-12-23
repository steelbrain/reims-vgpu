//! A fuzz of the decoder over the bytes a guest process controls: the messages its context sends
//! the decoder (creates, destroys, the region chunks they name, and the queries and creates ring 0
//! answers through the decoder's own calls outside `decode`) and the op streams of its command
//! buffers, which any process writes into its own rings. A panic there is a bug: the refusal
//! scope refuses its op in the product, logged as one, and under the test capture it passes every
//! scope (`refusals::refusing`), so it fails the target. The decoder must answer every input with
//! a result: carried out, refused, or a fault in the refusal scope (the decoder's `refusing`, as
//! `GraphicsDevice::handle_stage3` runs it).
//!
//! Each target is a plain `#[test]` over a seeded generator: inputs are made from words that lean
//! to the values the wire's fields take and the edges past them (object ids the decoder holds, ids
//! next to them, offsets at the context's block and at the region's end, sizes and counts around 0,
//! powers of two and the widths' maxima). A run is reproducible from its seed: case `i` of a
//! target is made from a seed of its own, a mix of the run's and `i`, and a failure prints both,
//! with the input's bytes. `RGFX_FUZZ_SEED` sets the run's seed (default fixed, so a check sees the
//! same inputs each run), `RGFX_FUZZ_CASES` the number of cases, `RGFX_FUZZ_INDEX` replays one
//! case.
//!
//! The command buffer target also checks what the decoder tells its guest of a command buffer: one
//! it carried out (`Ok(Ok(()))`) gets exactly one completion, and one it did not gets none from the
//! decoder (the device posts its failure: `GraphicsDevice::report`), so no buffer is answered twice
//! or left without an answer; and a stream holding an op of a tag the wire does not name, which no
//! group decodes, is never carried out. A quarter of its streams are seeded (`seeded_stream`): an
//! encoder of a seeded group whose ops are each well-formed over `setup`'s objects, which the
//! decoder carries out, as fuzzed ones rarely all are. It prints, by op tag, how many ops were in
//! buffers carried out. Before its cases it sends each op of a seeded group in a seeded stream of
//! its own (`seeded_stream_of`), and fails where one is not carried out. The answer target checks
//! that a command buffer answered on a doorbell's thread is carried out as one its queue's thread
//! takes unanswered: the same platform calls in the same order, so the same commits, and the same
//! outcomes and records, in the same order.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Duration;

use reims_vgpu_graphics::icb::{
    RGFX_ICB_OP_DISPATCH_THREADGROUPS, RGFX_ICB_OP_DRAW, RGFX_ICB_OP_KERNEL_BUFFER,
    RGFX_ICB_OP_VERTEX_BUFFER, RgfxIcbBuffer, RgfxIcbDispatch, RgfxIcbDraw, RgfxIcbRecord,
};
use reims_vgpu_graphics::ops::{
    RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_COMMIT_ORDER, RGFX_OP_ENCODER_BEGIN_BLIT,
    RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_BEGIN_VIDEO,
    RGFX_OP_ENCODER_END, RGFX_OP_GUEST_TIMES, RGFX_OP_SIGNAL_EVENT, RGFX_OP_SUBMITTED,
    RGFX_OP_SURFACE_ORDER, RGFX_OP_SURFACE_USE, RGFX_OP_UPLOADS_WRITTEN, RGFX_OP_WAIT_EVENT,
    RGFX_PASS_FLAG_RT_SIZE, RGFX_PASS_FLAG_VISIBILITY_RESULT, RGFX_SURFACE_USE_WRITES,
    RgfxCommandBuffer, RgfxOpEvent, RgfxOpHeader, RgfxOpSurfaceUse, RgfxOpVideoPass,
    RgfxRenderPassColorAttachment, RgfxRenderPassDesc, RgfxRenderPassVisibility,
    RgfxSurfaceOrderWait, RgfxUploadWritten,
};
use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::wire::{
    RGFX_ARGUMENT_SOURCE_DESCRIPTORS, RGFX_ARGUMENT_SOURCE_FUNCTION, RGFX_CMD_ARGUMENT_LAYOUT,
    RGFX_CMD_BUFFER_AT_OFFSET, RGFX_CMD_BUFFER_CREATE, RGFX_CMD_BUFFER_DID_MODIFY_RANGE,
    RGFX_CMD_BUFFER_ESCAPED, RGFX_CMD_BUFFER_MANAGED_AT_OFFSET, RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
    RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, RGFX_CMD_COMMAND_BUFFER,
    RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_DEPTH_STENCIL_CREATE,
    RGFX_CMD_DYNAMIC_LIBRARY_CREATE, RGFX_CMD_EVENT_CREATE, RGFX_CMD_FENCE_CREATE,
    RGFX_CMD_FUNCTION_HANDLE_CREATE, RGFX_CMD_FUNCTION_TABLE_CREATE, RGFX_CMD_FUNCTION_TABLE_SET,
    RGFX_CMD_HEAP_CREATE, RGFX_CMD_HEAP_OVER_HOST_MEMORY, RGFX_CMD_HEAP_OVER_PAGES,
    RGFX_CMD_HEAP_OVER_POOL, RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, RGFX_CMD_ICB_CREATE,
    RGFX_CMD_ICB_SLOTS_IN_PAGES, RGFX_CMD_ICB_WRITE, RGFX_CMD_LIBRARY_CREATE,
    RGFX_CMD_LIBRARY_FROM_REGION, RGFX_CMD_LIBRARY_LOOKUP, RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER,
    RGFX_CMD_MANAGED_BUFFER_CREATE, RGFX_CMD_MANAGED_TEXTURE_CREATE,
    RGFX_CMD_MANAGED_TEXTURE_PLACE, RGFX_CMD_MESH_RENDER_PIPELINE_CREATE,
    RGFX_CMD_PAGES_BUFFER_ADDRESS, RGFX_CMD_PIPELINE_ANSWERS, RGFX_CMD_QUEUE_CREATE,
    RGFX_CMD_RATE_MAP_CREATE, RGFX_CMD_RATE_MAP_QUERY, RGFX_CMD_RATE_MAP_RESET,
    RGFX_CMD_RENDER_PIPELINE_CREATE, RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_SHARED_EVENT_CREATE,
    RGFX_CMD_SHARED_EVENT_IMPORT, RGFX_CMD_SHARED_EVENT_NAME, RGFX_CMD_SHARED_EVENT_SET_VALUE,
    RGFX_CMD_SHARED_EVENT_UNNAME, RGFX_CMD_SHARED_TEXTURE_IMPORT, RGFX_CMD_SHARED_TEXTURE_NAME,
    RGFX_CMD_SHARED_TEXTURE_UNNAME, RGFX_CMD_SURFACE_PAGES, RGFX_CMD_TEXTURE_CREATE,
    RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_CMD_TEXTURE_FROM_IOSURFACE, RGFX_CMD_TEXTURE_REPLACE_REGION,
    RGFX_CMD_TEXTURE_VIEW, RGFX_CMD_VIDEO_SESSION_CREATE, RGFX_CONTEXT_ALLOCATIONS_OFFSET,
    RGFX_CURSOR_SPAN, RGFX_EVT_CB_SCHEDULED, RGFX_LIBRARY_FLAG_KEYED, RGFX_LINKED_FUNCTIONS,
    RGFX_MANAGED_TEXTURE_LINEAR, RGFX_RATE_MAP_QUERY_COPY_PARAMETER_DATA,
    RGFX_RATE_MAP_QUERY_PHYSICAL_SIZE, RGFX_RATE_MAP_QUERY_PHYSICAL_TO_SCREEN,
    RGFX_RATE_MAP_QUERY_SCREEN_TO_PHYSICAL, RGFX_STATUS_OK, RGFX_SURFACE_NO_WRITERS,
    RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_PRIVATE, RGFX_TEXTURE_VIEW_SUBRANGE,
    RGFX_TEXTURE_VIEW_SWIZZLE, RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_CODEC_VP9,
    RGFX_VIDEO_DECODE, RGFX_VIDEO_ENCODE, RGFX_YCBCR_MATRIX_NONE, RgfxArgumentDescriptor,
    RgfxArgumentLayoutQuery, RgfxBufferAtOffset, RgfxBufferCreate, RgfxBufferDidModifyRange,
    RgfxBufferEscaped, RgfxBufferManagedAtOffset, RgfxBufferOverHostMemory, RgfxBufferOverPages,
    RgfxBufferOverSurfacePages, RgfxCbScheduled, RgfxColorAttachmentDesc,
    RgfxComputePipelineCreate, RgfxDepthStencilCreate, RgfxDynamicLibraryCreate,
    RgfxFunctionHandleCreate, RgfxFunctionTableCreate, RgfxFunctionTableSet, RgfxHeapCreate,
    RgfxHeapOverHostMemory, RgfxHeapOverPages, RgfxIcbCreate, RgfxIcbWrite, RgfxLibraryCreate,
    RgfxLibraryFromRegion, RgfxLibraryLookup, RgfxLinearTextureFromBuffer, RgfxLinkedFunction,
    RgfxManagedBufferCreate, RgfxManagedTextureCreate, RgfxMeshRenderPipelineCreate, RgfxMsgHeader,
    RgfxObjectCreate, RgfxPageRun, RgfxPagesBufferAddress, RgfxQueueCreate, RgfxRateMapCreate,
    RgfxRateMapLayer, RgfxRateMapQuery, RgfxRenderPipelineCreate, RgfxSamplerCreate,
    RgfxSharedEventCreate, RgfxSharedEventImport, RgfxSharedEventName, RgfxSharedEventSetValue,
    RgfxStencilDescriptor, RgfxSurfaceFacts, RgfxSurfacePages, RgfxTextureCreate,
    RgfxTextureDescriptor, RgfxTextureFromBuffer, RgfxTextureFromIOSurface,
    RgfxTextureReplaceRegion, RgfxTextureView, RgfxVideoCodecCaps, RgfxVideoSessionCreate,
};
use reims_vgpu_vulkan::core::memory::descriptor::{GuestPhysicalRange, MemoryMapDescriptor};
use reims_vgpu_vulkan::core::memory::map::MemoryMap;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::event::EventRef;
use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::raise::RaiseResult;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
use reims_vgpu_vulkan::core::testkit::{FakePlatform, GuestRam};
use zerocopy::{FromBytes, IntoBytes};

use super::shares::ListenSink;
use super::{
    DecodeError, Decoded, GraphicsDecoder, GraphicsVideo, GraphicsVideoSession, ObjHandle, Sinks,
    VideoDecode, VideoEncode, refusing,
};
use crate::pool::{BlockSource, HostBlocks, Pool as SharedPool, PoolConfig, PoolHost, PoolLedger};

/// SplitMix64 (Steele, Lea and Flood, 2014): small, fast and seedable.
struct Rng(u64);

/// SplitMix64's output function, which mixes one word into another.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0)
    }

    /// A value in `0..n`.
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
}

/// The context the decoder's messages come from, and the block of the region it holds.
const CONTEXT: u32 = 0;
const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
const BLOCK_SIZE: u64 = 0x10_0000;
const REGION_SIZE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + BLOCK_SIZE + RGFX_CURSOR_SPAN;

/// The objects `setup` makes: queue 1, buffers 2 and 3, textures 4 and 5 (resource ids 4 and 5),
/// event 6, shared event 7, fence 8, library 9 (bytes the fake platform takes as a library, whose
/// every function name it finds), placement heap 10 ([`HEAP_SIZE`] bytes, Private), 11 to 24,
/// which the seeded messages name ([`seeded`]), 25 to 34, which the seeded ops bind
/// ([`seeded_op`]), and shared event 35, which the seeded messages name. A fuzzed create takes
/// the ids after them.
const OBJECTS: u64 = 35;

/// The bytes of buffers 2 and 3, the side of textures 4 and 5 (BGRA8), and fence 8, which `setup`
/// makes and the seeded ops name ([`seeded_op`]).
const BUFFER_LEN: u64 = 65536;
const TEXTURE_SIDE: u64 = 256;
const FENCE: u64 = 8;

/// The library and the heap `setup` makes, which the seeded creates name ([`seeded`]).
const LIBRARY: u64 = 9;
const HEAP: u64 = 10;
const HEAP_SIZE: u64 = 1 << 20;

/// The keyed library ([`keyed_library`]), which a `LIBRARY_LOOKUP` of its key finds.
const KEYED: u64 = 11;
/// A compute pipeline of the library's `cmain`, a visible function table of it of
/// [`TABLE_ENTRIES`] entries, and a function handle of it.
const PIPELINE: u64 = 12;
const TABLE: u64 = 13;
const TABLE_ENTRIES: u64 = 4;
const HANDLE: u64 = 14;
/// Indirect command buffers of [`ICB_COMMANDS`] commands: of dispatches, one kernel buffer bound,
/// and of draws, one vertex and one fragment buffer bound.
const COMPUTE_ICB: u64 = 15;
const RENDER_ICB: u64 = 16;
const ICB_COMMANDS: u64 = 4;
/// A buffer over the first [`PAGES_BUFFER_PAGES`] pages of the pages block of one run, and a heap
/// of one heap page ([`HEAP_PAGE`]) over that block's guest RAM.
const PAGES_BUFFER: u64 = 17;
const PAGES_BUFFER_PAGES: u64 = 4;
const PAGES_HEAP: u64 = 18;
/// A Shared heap and a Shared buffer over the context's block, [`MEMORY_SIZE`] bytes each: a
/// `Managed` buffer's CPU copy lies in the heap, and a `Managed` object's is the buffer.
const MEMORY_HEAP: u64 = 19;
const MEMORY_BUFFER: u64 = 20;
/// A buffer over the IOSurface block's pages ([`SURFACE_BUFFER_PAGES`] of the host's), which a
/// texture over the surface lies over.
const SURFACE_BUFFER: u64 = 21;
const SURFACE_BUFFER_PAGES: u64 = 4;
/// A `Managed` 32 by 32 BGRA8 texture whose CPU copy is the buffer over host memory, which a
/// `TEXTURE_REPLACE_REGION` brings over, and a rasterization rate map, which a `RATE_MAP_RESET`
/// compiles again and a `RATE_MAP_QUERY` asks.
const MANAGED_TEXTURE: u64 = 22;
const RATE_MAP: u64 = 23;
/// A `Managed` buffer of [`MANAGED_BUFFER_SIZE`] bytes whose CPU copy is the buffer over host
/// memory, which a `BUFFER_DID_MODIFY_RANGE` brings over.
const MANAGED_BUFFER: u64 = 24;
const MANAGED_BUFFER_SIZE: u64 = 0x4000;
/// A sampler of Metal's default descriptor, which the seeded compute and render ops bind; a
/// render pipeline of the library's `vmain` and `fmain` ([`render_pipeline`]), and a depth and
/// stencil state, which the seeded render ops set.
const SAMPLER: u64 = 25;
const RENDER_PIPELINE: u64 = 26;
const DEPTH_STENCIL: u64 = 27;
/// A buffer of [`BUFFER_LEN`] bytes, and a texture over each plane of an IOSurface of 64 by 64
/// pixels laid out in it, 4:2:0, 8 bits (`R8Unorm` luma at its start and `RG8Unorm` chroma after
/// it, 64 bytes a row), which the seeded video ops decode into and encode from; and a video
/// session of each codec in each direction the ops name ([`VIDEO_SESSIONS`]).
const VIDEO_PLANES: u64 = 28;
const LUMA: u64 = 29;
const CHROMA: u64 = 30;
/// The sessions `setup` makes, by object: of H.264 and of HEVC, decoding, then encoding.
const VIDEO_SESSIONS: [(u64, u32, u32); 4] = [
    (31, RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_DECODE),
    (32, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE),
    (33, RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE),
    (34, RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE),
];
/// The name `setup` gives shared event 7 device-wide, which a `SHARED_EVENT_IMPORT` of it finds.
const SHARED_NAME: u64 = 0x5247_4e00;
/// A shared event `setup` makes and leaves unnamed, which the seeded `SHARED_EVENT_NAME`s name,
/// with names no `SHARED_EVENT_IMPORT` asks for.
const UNNAMED_EVENT: u64 = 35;

/// `MTLResourceStorageModePrivate`, the heap's storage and its buffers', and
/// `MTLResourceStorageModeManaged`, the seeded `Managed` objects'.
const PRIVATE: u32 = 0x20;
const MANAGED: u32 = 0x10;

/// Where `setup` lays out the context's block: a library's bytes, which a `LIBRARY_FROM_REGION`
/// takes, and the word its ack is written to; two pages blocks, of one run of guest RAM and of
/// two, and an IOSurface's block, each [`PAGES_BLOCK_SIZE`] bytes; the bytes the heap and the
/// buffer over host memory lie over; and the block an `ARGUMENT_LAYOUT` is answered into.
const LIBRARY_BYTES: u64 = BLOCK + 0x8_0000;
const LIBRARY_ACK: u64 = BLOCK + 0x8_f000;
const ONE_RUN: u64 = BLOCK + 0xa_0000;
const TWO_RUNS: u64 = BLOCK + 0xa_4000;
const SURFACE: u64 = BLOCK + 0xa_8000;
const PAGES_BLOCK_SIZE: u64 = 0x2000;
/// The doorbell target's IOSurface block with a device cache, over the guest RAM's last
/// [`CACHED_SURFACE_PAGES`] pages, and its second command queue of the context
/// ([`doorbell_setup`]).
const CACHED_SURFACE: u64 = BLOCK + 0xb_0000;
const CACHED_SURFACE_PAGES: u64 = 2;
const QUEUE_2: u64 = 0x100;
const MEMORY_HEAP_AT: u64 = BLOCK + 0xc_0000;
const MEMORY_BUFFER_AT: u64 = BLOCK + 0xd_0000;
const MEMORY_SIZE: u64 = 0x1_0000;
const ARGUMENT_REPLY: u64 = BLOCK + 0xe_0000;
/// The first half of the context's block, which `setup` lays nothing out in: the seeded heaps and
/// buffers over host memory lie over its pages.
const HOST_SPAN: u64 = BLOCK;
const HOST_SPAN_SIZE: u64 = 0x8_0000;
const ARGUMENT_REPLY_SIZE: u64 = 0x1000;

/// The guest RAM behind the decoder's memory map: its first byte, and its pages, of the host's
/// page. The pages blocks' runs and the IOSurface's are pages of it.
const RAM: u64 = 0x10_0000;
const RAM_PAGES: u64 = 20;

/// The bytes of the context's block of the pool ([`FuzzPool`]).
const POOL_TAKE: u64 = 0x1_0000;

/// Metal's heap page: a heap over the guest's own memory takes whole ones.
const HEAP_PAGE: u64 = super::HEAP_PAGE;

/// A word of a fuzzed message or op: one of the values the wire's fields take, or an edge past
/// them, or any.
fn word(rng: &mut Rng) -> u64 {
    match rng.below(16) {
        // An object id, held or next to one.
        0..=3 => rng.below(OBJECTS + 4),
        // A small count, index or enum.
        4 => rng.below(64),
        // A power of two, and a mask or a width's maximum.
        5 => 1u64 << rng.below(64),
        6 => (1u64 << rng.below(64)).wrapping_sub(1),
        // An offset in (or just past) the context's block, and at the region's end.
        7 => BLOCK + 8 * rng.below(BLOCK_SIZE / 8 + 2),
        8 => REGION_SIZE.wrapping_sub(8 * rng.below(4)),
        // Near the top of 64 and of 32 bits.
        9 => u64::MAX - rng.below(4),
        10 => u64::from(u32::MAX) - rng.below(4),
        // A size or offset, and any 32-bit value.
        11 => rng.below(0x1_0000),
        12 => u64::from(rng.next() as u32),
        // An object id in the low of two 32-bit fields.
        13 => rng.below(OBJECTS + 4) | (rng.below(4) << 32),
        // A double's bits.
        14 => f64::from(rng.below(5000) as u32).to_bits(),
        _ => rng.next(),
    }
}

/// `n` fuzzed words, as bytes; one in four 32-bit halves is replaced by a small value, since many
/// fields are 32 bits wide.
fn words(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 8);
    for _ in 0..n {
        let mut w = word(rng);
        if rng.one_in(4) {
            w = (w & !0xffff_ffff) | rng.below(OBJECTS + 4);
        }
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn header(r#type: u32, size: usize) -> RgfxMsgHeader {
    RgfxMsgHeader {
        r#type,
        size: size as u32,
        seqno: 0,
    }
}

/// The record a decoder hands its sinks, kept in order.
type Seen = Arc<Mutex<Vec<(&'static str, u64)>>>;

/// A decoder for context 0, which holds its block of the region and resource-id chunk 0, over
/// guest RAM, with `setup`'s objects made and its block laid out for them, and command buffers
/// that complete at their commit; what its sinks were handed, by kind and command buffer.
fn setup() -> (Arc<FakePlatform>, GraphicsDecoder<FakePlatform>, Seen) {
    let (p, dec, seen, _) = setup_over(None);
    (p, dec, seen)
}

/// What the seeded messages name beside `setup`'s objects: the host's page, the context's
/// block of the pool, its pool offset and GPU address, where the decoder has a pool, and the
/// value the seeded `SHARED_EVENT_SET_VALUE`s last gave shared event 7, which each raises.
struct Made {
    page: u64,
    pool: Option<(u64, u64)>,
    value: std::cell::Cell<u64>,
}

/// [`setup`], the decoder taking `pool`, of which the context holds a block, where there is one.
fn setup_over(
    pool: Option<&FuzzPool>,
) -> (Arc<FakePlatform>, GraphicsDecoder<FakePlatform>, Seen, Made) {
    let p = Arc::new(FakePlatform::new());
    p.world().set_auto_complete(Some(CompleteOn::Thread));
    let region = Arc::new(Region::new(REGION_SIZE as usize).unwrap());
    region.grant(CONTEXT, BLOCK, BLOCK_SIZE);
    let (keyed, key) = keyed_library();
    assert!(region.write(LIBRARY_BYTES, keyed));
    let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
    let seen: Seen = Arc::default();
    let s = Arc::clone(&seen);
    dec.set_completion_sink(Arc::new(move |r| s.lock().push(("complete", r.cb_obj_id))));
    let s = Arc::clone(&seen);
    dec.set_scheduled_sink(Arc::new(move |r| s.lock().push(("scheduled", r.cb_obj_id))));
    let s = Arc::clone(&seen);
    dec.set_submitted_sink(Arc::new(move |r| s.lock().push(("submitted", r.cb_obj_id))));
    dec.set_signal_sink(Arc::new(|_| {}));
    dec.set_video(Arc::new(FuzzVideo(p.device())));
    dec.set_context(Some(CONTEXT));
    dec.hold_resource_ids(CONTEXT, 0);
    // The guest's RAM, which the views of its pages keep while they live.
    let page = p.vm().page_size();
    let ram = GuestRam::with_range(RAM, RAM_PAGES * page).unwrap();
    p.fake_vm().adopt(&ram);
    let mut desc = MemoryMapDescriptor::new();
    for r in ram.ranges() {
        desc.add_range(GuestPhysicalRange {
            physical_address: r.physical_address,
            physical_length: r.physical().physical_length,
            host_address: r.host(),
        });
    }
    let map = MemoryMap::new(Arc::clone(&p), &desc).unwrap();
    dec.set_guest_memory(map, Arc::new(ram));
    let device = p.device();
    let mut made = |bytes: &[u8]| {
        assert_eq!(dec.decode(&device, bytes).unwrap(), Ok(()));
    };
    made(
        RgfxQueueCreate {
            header: header(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>()),
            obj_id: 1,
            ..RgfxQueueCreate::default()
        }
        .as_bytes(),
    );
    for obj_id in [2, 3] {
        made(
            RgfxBufferCreate {
                header: header(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>()),
                obj_id,
                length: BUFFER_LEN,
                ..RgfxBufferCreate::default()
            }
            .as_bytes(),
        );
    }
    for obj_id in [4, 5] {
        made(
            RgfxTextureCreate {
                header: header(RGFX_CMD_TEXTURE_CREATE, size_of::<RgfxTextureCreate>()),
                obj_id,
                resource_id: obj_id,
                desc: RgfxTextureDescriptor {
                    pixel_format: 80, // BGRA8Unorm
                    texture_type: 2,  // 2D
                    width: TEXTURE_SIDE as u32,
                    height: TEXTURE_SIDE as u32,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 5, // ShaderRead | RenderTarget
                    ..RgfxTextureDescriptor::default()
                },
                ..RgfxTextureCreate::default()
            }
            .as_bytes(),
        );
    }
    let create = |r#type, obj_id| RgfxObjectCreate {
        header: header(r#type, size_of::<RgfxObjectCreate>()),
        obj_id,
    };
    made(create(RGFX_CMD_EVENT_CREATE, 6).as_bytes());
    made(
        RgfxSharedEventCreate {
            header: header(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
            ),
            obj_id: 7,
            ..RgfxSharedEventCreate::default()
        }
        .as_bytes(),
    );
    made(create(RGFX_CMD_FENCE_CREATE, FENCE).as_bytes());
    made(
        RgfxSharedEventCreate {
            header: header(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
            ),
            obj_id: UNNAMED_EVENT,
            ..RgfxSharedEventCreate::default()
        }
        .as_bytes(),
    );
    let air = [1u8, 2, 3, 4];
    let mut library = RgfxLibraryCreate {
        header: header(RGFX_CMD_LIBRARY_CREATE, 0),
        obj_id: LIBRARY,
        byte_length: air.len() as u64,
        ..RgfxLibraryCreate::default()
    }
    .as_bytes()
    .to_vec();
    library.extend_from_slice(&air);
    made(&sized(library));
    made(
        RgfxHeapCreate {
            header: header(RGFX_CMD_HEAP_CREATE, size_of::<RgfxHeapCreate>()),
            obj_id: HEAP,
            size_bytes: HEAP_SIZE,
            options: PRIVATE,
            heap_type: 1, // MTLHeapTypePlacement
            ..RgfxHeapCreate::default()
        }
        .as_bytes(),
    );
    // Two pages blocks, of one run of the guest's pages and of two, and an IOSurface's block,
    // each run given as its first page and its count.
    let pages = |block: u64, runs: &[(u64, u64)], flags: u32| {
        let runs: Vec<RgfxPageRun> = (runs.iter())
            .map(|&(at, n)| RgfxPageRun {
                address: RAM + at * page,
                length: n * page,
            })
            .collect();
        let m = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES, size_of::<RgfxSurfacePages>()),
            context: CONTEXT,
            run_count: runs.len() as u32,
            block_offset: block,
            block_size: PAGES_BLOCK_SIZE,
            runs_offset: block,
            length: runs.iter().map(|r| r.length).sum(),
        };
        let answer = dec.surface_pages(&device, &m, &runs, flags);
        assert_eq!(answer, RGFX_STATUS_OK, "the block at {block:#x}");
    };
    pages(ONE_RUN, &[(0, 8)], RGFX_SURFACE_PAGES_PRIVATE);
    pages(TWO_RUNS, &[(8, 2), (11, 2)], RGFX_SURFACE_PAGES_PRIVATE);
    pages(SURFACE, &[(14, SURFACE_BUFFER_PAGES)], 0);
    let mut made = |bytes: &[u8]| {
        let kind = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        assert_eq!(dec.decode(&device, bytes).unwrap(), Ok(()), "{kind:#x}");
    };
    let mut library = RgfxLibraryCreate {
        header: header(RGFX_CMD_LIBRARY_CREATE, 0),
        obj_id: KEYED,
        byte_length: keyed.len() as u64,
        flags: RGFX_LIBRARY_FLAG_KEYED,
        key: *key,
        ..RgfxLibraryCreate::default()
    }
    .as_bytes()
    .to_vec();
    library.extend_from_slice(keyed);
    made(&sized(library));
    made(&compute_pipeline(PIPELINE));
    // MTLIndirectCommandTypeConcurrentDispatch, which the Vulkan platform refuses, made as the
    // script answers, and MTLIndirectCommandTypeDrawIndexed, in the platform's form; each command
    // inheriting its pipeline state, with the vertex, fragment and kernel buffers they bind.
    let icbs = [(COMPUTE_ICB, 0x20, [0, 0, 1]), (RENDER_ICB, 2, [1, 1, 0])];
    for (obj_id, command_types, binds) in icbs {
        if command_types == 0x20 {
            p.script().push(
                "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
                reims_vgpu_vulkan::core::testkit::Step::value(()),
            );
        }
        made(
            RgfxIcbCreate {
                header: header(RGFX_CMD_ICB_CREATE, size_of::<RgfxIcbCreate>()),
                obj_id,
                max_command_count: ICB_COMMANDS,
                command_types,
                flags: reims_vgpu_graphics::wire::RGFX_ICB_INHERIT_PIPELINE_STATE,
                max_vertex_buffer_bind_count: binds[0],
                max_fragment_buffer_bind_count: binds[1],
                max_kernel_buffer_bind_count: binds[2],
                ..RgfxIcbCreate::default()
            }
            .as_bytes(),
        );
    }
    made(
        RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES, size_of::<RgfxBufferOverPages>()),
            obj_id: PAGES_BUFFER,
            gpu_address: 0,
            block_offset: ONE_RUN,
            block_size: PAGES_BLOCK_SIZE,
            offset: 0,
            length: PAGES_BUFFER_PAGES * page,
            options: 0,
            reserved_44: 0,
        }
        .as_bytes(),
    );
    made(
        RgfxHeapOverPages {
            header: header(RGFX_CMD_HEAP_OVER_PAGES, size_of::<RgfxHeapOverPages>()),
            obj_id: PAGES_HEAP,
            gpu_address: 0,
            block_offset: ONE_RUN,
            block_size: PAGES_BLOCK_SIZE,
            size_bytes: HEAP_PAGE,
            options: 0,
            heap_type: 1, // MTLHeapTypePlacement
        }
        .as_bytes(),
    );
    made(
        RgfxHeapOverHostMemory {
            header: header(
                RGFX_CMD_HEAP_OVER_HOST_MEMORY,
                size_of::<RgfxHeapOverHostMemory>(),
            ),
            obj_id: MEMORY_HEAP,
            gpu_address: 0,
            region_offset: MEMORY_HEAP_AT,
            size_bytes: MEMORY_SIZE,
            options: 0,
            heap_type: 1, // MTLHeapTypePlacement
        }
        .as_bytes(),
    );
    made(
        RgfxBufferOverHostMemory {
            header: header(
                RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
                size_of::<RgfxBufferOverHostMemory>(),
            ),
            obj_id: MEMORY_BUFFER,
            gpu_address: 0,
            region_offset: MEMORY_BUFFER_AT,
            length: MEMORY_SIZE,
            options: 0,
            reserved_34: 0,
        }
        .as_bytes(),
    );
    made(
        RgfxBufferOverSurfacePages {
            header: header(
                RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
                size_of::<RgfxBufferOverSurfacePages>(),
            ),
            obj_id: SURFACE_BUFFER,
            block_offset: SURFACE,
            block_size: 0x1000,
            length: SURFACE_BUFFER_PAGES * page,
            options: 0,
            reserved_34: 0,
        }
        .as_bytes(),
    );
    made(
        RgfxManagedTextureCreate {
            header: header(
                RGFX_CMD_MANAGED_TEXTURE_CREATE,
                size_of::<RgfxManagedTextureCreate>(),
            ),
            obj_id: MANAGED_TEXTURE,
            gpu_address: 0,
            resource_id: MANAGED_TEXTURE,
            cpu_buffer_obj_id: MEMORY_BUFFER,
            bytes_per_block: 4,
            block_width: 1,
            block_height: 1,
            flags: RGFX_MANAGED_TEXTURE_LINEAR,
            desc: RgfxTextureDescriptor {
                pixel_format: 80, // BGRA8Unorm
                texture_type: 2,  // 2D
                width: 32,
                height: 32,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 1, // ShaderRead
                options: MANAGED,
                ..RgfxTextureDescriptor::default()
            },
        }
        .as_bytes(),
    );
    made(
        RgfxManagedBufferCreate {
            header: header(
                RGFX_CMD_MANAGED_BUFFER_CREATE,
                size_of::<RgfxManagedBufferCreate>(),
            ),
            obj_id: MANAGED_BUFFER,
            gpu_address: 0,
            cpu_buffer_obj_id: MEMORY_BUFFER,
            length: MANAGED_BUFFER_SIZE,
            options: MANAGED,
            reserved_34: 0,
        }
        .as_bytes(),
    );
    for m in [
        function_table(TABLE, TABLE_ENTRIES),
        function_handle(HANDLE),
    ] {
        let answer = dec.function_pointer_state(&m).unwrap().unwrap();
        assert_eq!(answer.status, RGFX_STATUS_OK);
    }
    let map = rate_map(RGFX_CMD_RATE_MAP_CREATE, RATE_MAP, 2, 2);
    let state = dec.rate_map_state(&device, &map, false).unwrap().unwrap();
    assert_eq!(state.status, RGFX_STATUS_OK);
    let sampler = RgfxSamplerCreate {
        header: header(RGFX_CMD_SAMPLER_CREATE, size_of::<RgfxSamplerCreate>()),
        obj_id: SAMPLER,
        max_anisotropy: 1,
        lod_max_clamp_bits: f32::MAX.to_bits(),
        flags: 1, // normalizedCoordinates
        ..RgfxSamplerCreate::default()
    };
    assert_eq!(dec.decode(&device, sampler.as_bytes()).unwrap(), Ok(()));
    let pipeline = render_pipeline(RENDER_PIPELINE);
    assert_eq!(dec.decode(&device, &pipeline).unwrap(), Ok(()));
    // Depth tested `Less` and written, and stencil tested `Always`, keeping its values.
    let stencil = RgfxStencilDescriptor {
        stencil_compare: 7,
        read_mask: 0xff,
        write_mask: 0xff,
        ..RgfxStencilDescriptor::default()
    };
    let depth_stencil = RgfxDepthStencilCreate {
        header: header(
            RGFX_CMD_DEPTH_STENCIL_CREATE,
            size_of::<RgfxDepthStencilCreate>(),
        ),
        obj_id: DEPTH_STENCIL,
        depth_compare: 1,
        depth_write_enabled: 1,
        front: stencil,
        back: stencil,
    };
    assert_eq!(
        dec.decode(&device, depth_stencil.as_bytes()).unwrap(),
        Ok(())
    );
    let buffer = RgfxBufferCreate {
        header: header(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>()),
        obj_id: VIDEO_PLANES,
        length: BUFFER_LEN,
        ..RgfxBufferCreate::default()
    };
    assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
    // R8Unorm and RG8Unorm, 64 bytes a row each.
    let planes = [(LUMA, 0, 10, 64, 0), (CHROMA, 1, 30, 32, 64 * 64)];
    for (obj_id, plane, pixel_format, side, offset) in planes {
        let texture = RgfxTextureFromIOSurface {
            header: header(
                RGFX_CMD_TEXTURE_FROM_IOSURFACE,
                size_of::<RgfxTextureFromIOSurface>(),
            ),
            obj_id,
            resource_id: obj_id,
            buffer_obj_id: VIDEO_PLANES,
            offset,
            bytes_per_row: 64,
            iosurface_id: 0x99,
            plane,
            desc: RgfxTextureDescriptor {
                pixel_format,
                texture_type: 2, // 2D
                width: side,
                height: side,
                depth: 1,
                mipmap_level_count: 1,
                array_length: 1,
                sample_count: 1,
                usage: 3, // ShaderRead | ShaderWrite
                ..RgfxTextureDescriptor::default()
            },
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        };
        assert_eq!(dec.decode(&device, texture.as_bytes()).unwrap(), Ok(()));
    }
    for (obj_id, codec, direction) in VIDEO_SESSIONS {
        let session = RgfxVideoSessionCreate {
            header: header(
                RGFX_CMD_VIDEO_SESSION_CREATE,
                size_of::<RgfxVideoSessionCreate>(),
            ),
            obj_id,
            codec,
            direction,
        };
        assert_eq!(dec.decode(&device, session.as_bytes()).unwrap(), Ok(()));
    }
    // Shared event 7, named device-wide, the values others give it going to queue 1's ring.
    let name = RgfxSharedEventName {
        header: header(RGFX_CMD_SHARED_EVENT_NAME, size_of::<RgfxSharedEventName>()),
        obj_id: 7,
        name: SHARED_NAME,
        listen_queue_obj_id: 1,
    };
    let listen: ListenSink = Arc::new(|_| true);
    let named = dec.name_shared_event(name.as_bytes(), Some(listen)).1;
    assert_eq!(named, RGFX_STATUS_OK);
    let pool = pool.map(|pool| {
        dec.set_pool(pool.ledger.clone());
        pool.take()
    });
    let value = std::cell::Cell::new(0);
    (p, dec, seen, Made { page, pool, value })
}

/// The guest's Shared pool, over the process's own memory ([`HostBlocks`]), on a clock that stands
/// still, so no piece goes back: one for a run of cases, each of which takes a block of it for its
/// context ([`Self::take`]) and gives it back at its end ([`Self::give_back`]).
struct FuzzPool {
    ledger: PoolLedger,
    pool: SharedPool,
    /// The pieces the pool asked the host to add, which the take adds.
    adds: mpsc::Receiver<u64>,
}

impl FuzzPool {
    fn new() -> FuzzPool {
        let (added, adds) = mpsc::channel();
        let host = PoolHost {
            add: Arc::new(move |at, _, _| {
                let _ = added.send(at);
            }),
            remove: Arc::new(|_, _| {}),
        };
        let range = PoolConfig {
            physical_address: 52 << 30,
            physical_length: 4 << 30,
        };
        let source: Arc<dyn BlockSource> = Arc::new(HostBlocks::new());
        let now = Box::new(|| MonoTime::from_nanos(0));
        let pool = SharedPool::new(range, None, host, now, source).expect("a pool");
        FuzzPool {
            ledger: pool.ledger(),
            pool,
            adds,
        }
    }

    /// A block of [`POOL_TAKE`] bytes for the context: its pool offset and its GPU address. The
    /// pieces the pool asks the host to add meanwhile are added.
    fn take(&self) -> (u64, u64) {
        let (taken, takes) = mpsc::channel();
        let answer = Box::new(move |block| {
            let _ = taken.send(block);
        });
        self.ledger.take(CONTEXT, POOL_TAKE, answer).unwrap();
        // A minute at most.
        for _ in 0..6000 {
            while let Ok(at) = self.adds.try_recv() {
                self.pool.added(at).unwrap();
            }
            match takes.recv_timeout(Duration::from_millis(10)) {
                Ok(block) => {
                    let block = block.expect("a block of the pool");
                    return (block.offset, block.gpu_address);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(e) => panic!("the pool's take ended unanswered: {e}"),
            }
        }
        panic!("the pool answered no take in a minute");
    }

    /// The context's block given back, once the case's decoder let go of what lies over it.
    fn give_back(&self) {
        self.ledger.free(&self.ledger.context_closed(CONTEXT));
    }
}

/// The keyed library's bytes, a `.metallib` whose functions' hashes cover its bitcode, and its
/// key, which the device vouches for and keeps the library under.
fn keyed_library() -> &'static (Vec<u8>, [u8; 32]) {
    static KEYED_LIBRARY: OnceLock<(Vec<u8>, [u8; 32])> = OnceLock::new();
    KEYED_LIBRARY.get_or_init(|| {
        let bitcode = b"vertex-bitcode fragment-bitcode";
        let bytes = super::test_metallib(
            bitcode,
            &[
                (0, 15, super::test_sha(&bitcode[..15])),
                (15, 16, super::test_sha(&bitcode[15..])),
            ],
        );
        let key = super::test_key(&bytes).expect("the keyed library's key");
        (bytes, key)
    })
}

/// The codecs and directions [`FuzzVideo`] makes sessions of: every codec the wire names, decode
/// and encode.
const VIDEO_CODECS: [u32; 3] = [
    RGFX_VIDEO_CODEC_H264,
    RGFX_VIDEO_CODEC_HEVC,
    RGFX_VIDEO_CODEC_VP9,
];
const VIDEO_DIRECTIONS: [u32; 2] = [RGFX_VIDEO_DECODE, RGFX_VIDEO_ENCODE];

/// The host's video of the fuzz's decoder (`setup`): a session of each of [`VIDEO_CODECS`] in each
/// of [`VIDEO_DIRECTIONS`], so a `VIDEO_SESSION_CREATE` of one is carried out, and the command
/// buffers' video encoders that name its object reach the decoder's video work.
struct FuzzVideo(<FakePlatform as Platform>::Device);

/// A session of [`FuzzVideo`]'s: each decode and encode lands nothing and answers the next value
/// of the session's event, from 1.
struct FuzzSession {
    codec: u32,
    event: <FakePlatform as Platform>::SharedEvent,
    values: std::sync::atomic::AtomicU64,
}

impl FuzzSession {
    fn next(&self) -> u64 {
        self.values
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1
    }
}

impl GraphicsVideo<FakePlatform> for FuzzVideo {
    fn caps(&self) -> Vec<RgfxVideoCodecCaps> {
        Vec::new()
    }

    fn session(
        &self,
        codec: u32,
        direction: u32,
    ) -> Option<Arc<dyn GraphicsVideoSession<FakePlatform>>> {
        if !VIDEO_CODECS.contains(&codec) || !VIDEO_DIRECTIONS.contains(&direction) {
            return None;
        }
        Some(Arc::new(FuzzSession {
            codec,
            event: self.0.new_shared_event()?,
            values: std::sync::atomic::AtomicU64::new(0),
        }))
    }
}

impl GraphicsVideoSession<FakePlatform> for FuzzSession {
    fn event(&self) -> EventRef<'_, FakePlatform> {
        EventRef::Shared(&self.event)
    }

    fn codec(&self) -> u32 {
        self.codec
    }

    fn decode(&self, _decode: &VideoDecode<'_, FakePlatform>) -> RaiseResult<Decoded> {
        Ok(Decoded {
            value: self.next(),
            skipped: false,
            landed: None,
        })
    }

    fn encode(&self, _encode: &VideoEncode<'_, FakePlatform>) -> RaiseResult<u64> {
        Ok(self.next())
    }
}

/// `m` padded to whole words, its header's size its length.
fn sized(mut m: Vec<u8>) -> Vec<u8> {
    m.resize(m.len().next_multiple_of(8), 0);
    let size = m.len() as u32;
    m[4..8].copy_from_slice(&size.to_le_bytes());
    m
}

/// The messages whose fuzzed bytes the decoder refuses before they carry anything out: a
/// texture's resource id and pixel format, a heap's placement, a pipeline's functions and their
/// names, a library's bytes and key, a shared event's name, the block an answer is written into,
/// a video session's codec and direction, and the objects, guest pages, surface and pool a
/// message names are rarely right at random. The fuzz seeds its messages with them well-formed
/// ([`seeded`]), over `setup`'s objects and video, so each is carried out, and later messages are
/// mutated from them.
const SEEDED: [u32; 36] = [
    RGFX_CMD_TEXTURE_CREATE,
    RGFX_CMD_BUFFER_AT_OFFSET,
    RGFX_CMD_TEXTURE_FROM_BUFFER,
    RGFX_CMD_RENDER_PIPELINE_CREATE,
    RGFX_CMD_COMPUTE_PIPELINE_CREATE,
    RGFX_CMD_MESH_RENDER_PIPELINE_CREATE,
    // Over the guest's own memory: its pages, its surfaces and its pool.
    RGFX_CMD_BUFFER_OVER_PAGES,
    RGFX_CMD_HEAP_OVER_PAGES,
    RGFX_CMD_PAGES_BUFFER_ADDRESS,
    RGFX_CMD_MANAGED_TEXTURE_CREATE,
    RGFX_CMD_BUFFER_MANAGED_AT_OFFSET,
    RGFX_CMD_MANAGED_BUFFER_CREATE,
    RGFX_CMD_TEXTURE_FROM_IOSURFACE,
    RGFX_CMD_HEAP_OVER_POOL,
    RGFX_CMD_TEXTURE_REPLACE_REGION,
    RGFX_CMD_BUFFER_OVER_SURFACE_PAGES,
    RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER,
    RGFX_CMD_LIBRARY_FROM_REGION,
    RGFX_CMD_LIBRARY_LOOKUP,
    RGFX_CMD_TEXTURE_VIEW,
    RGFX_CMD_ICB_WRITE,
    RGFX_CMD_FUNCTION_HANDLE_CREATE,
    RGFX_CMD_FUNCTION_TABLE_CREATE,
    RGFX_CMD_FUNCTION_TABLE_SET,
    RGFX_CMD_ARGUMENT_LAYOUT,
    RGFX_CMD_SHARED_EVENT_IMPORT,
    RGFX_CMD_RATE_MAP_RESET,
    RGFX_CMD_RATE_MAP_QUERY,
    RGFX_CMD_BUFFER_ESCAPED,
    RGFX_CMD_BUFFER_DID_MODIFY_RANGE,
    RGFX_CMD_DYNAMIC_LIBRARY_CREATE,
    RGFX_CMD_VIDEO_SESSION_CREATE,
    RGFX_CMD_HEAP_OVER_HOST_MEMORY,
    RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
    RGFX_CMD_SHARED_EVENT_SET_VALUE,
    RGFX_CMD_SHARED_EVENT_NAME,
];

/// A well-formed message of one of [`SEEDED`], its create of an object after `setup`'s:
/// - a 2D BGRA8 texture (its resource id its object's), a Private buffer at a page of the heap,
///   a texture over the first of buffer 2's bytes, or a render, compute or mesh pipeline of the
///   library's functions;
/// - a buffer over pages of either pages block, at the guest's GPU address or the host's; a heap
///   over either, in the guest's RAM or the block's view; the pages buffer's GPU address; a
///   `Managed` texture or buffer whose CPU copy is the buffer over host memory or over pages, and
///   a `Managed` buffer in the heap over host memory or over pages; a texture over the IOSurface's
///   buffer, or buffer 2, with the surface's facts or without; a heap over a part of the
///   context's block of the pool; a region of a `Managed` texture's CPU copy brought over; a
///   buffer over the IOSurface's pages; and a linear texture over buffer 2's first bytes, 2D or
///   a 2D array of two slices;
/// - a library of the keyed library's bytes in the region, all of them or their first chunk,
///   keyed or not, and one of its key; a view of texture 4 or 5 in its format, whole, of its first
///   level and slice, or swizzled; a vertex buffer and a draw, or a kernel buffer and a dispatch,
///   encoded into a command of an indirect command buffer; and a function handle, a function
///   table, and a set of entries of the table to the handle or to none;
/// - the layout of an argument buffer of up to three descriptors, or of the library's `cmain`'s,
///   answered into the context's block; a shared event of the name shared event 7 was given, or
///   of a name no event has; the rate map compiled again with other samples, or asked a physical
///   size, a coordinate either way or a copy of its parameters into buffer 2; the buffer over
///   host memory or over pages noted as escaped by one of the acts; a range of the `Managed`
///   buffer's CPU copy brought over, of none of its bytes to all of them; and a dynamic library of
///   the library or of the keyed one;
/// - a video session of one of the codecs and directions `setup`'s video makes ([`FuzzVideo`]);
/// - a heap or a buffer over pages of [`HOST_SPAN`], at the guest's GPU address or the host's;
///   a value above the last for shared event 7; and a name for [`UNNAMED_EVENT`], the values
///   given it going to queue 1.
fn seeded(rng: &mut Rng, made: &Made) -> Vec<u8> {
    let obj_id = OBJECTS + 1 + rng.below(6);
    let page = made.page;
    // A GPU address the guest picked.
    let address = 0x3_0000_0000 + obj_id * 0x10_0000;
    let desc = |width, height, usage| RgfxTextureDescriptor {
        pixel_format: 80, // BGRA8Unorm
        texture_type: 2,  // 2D
        width,
        height,
        depth: 1,
        mipmap_level_count: 1,
        array_length: 1,
        sample_count: 1,
        usage,
        ..RgfxTextureDescriptor::default()
    };
    let mut colors = [RgfxColorAttachmentDesc::default(); 8];
    colors[0].pixel_format = 80;
    colors[0].write_mask = 0xf;
    let r#type = SEEDED[rng.below(SEEDED.len() as u64) as usize];
    let mut m = sized(match r#type {
        RGFX_CMD_TEXTURE_CREATE => RgfxTextureCreate {
            header: header(r#type, 0),
            obj_id,
            resource_id: obj_id,
            desc: desc(64, 64, 5), // ShaderRead | RenderTarget
            ..RgfxTextureCreate::default()
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_BUFFER_AT_OFFSET => RgfxBufferAtOffset {
            header: header(r#type, 0),
            obj_id,
            heap_obj_id: HEAP,
            offset: 0x1000 * rng.below(HEAP_SIZE / 0x1000),
            length: 0x1000,
            options: PRIVATE,
            ..RgfxBufferAtOffset::default()
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_TEXTURE_FROM_BUFFER => RgfxTextureFromBuffer {
            header: header(r#type, 0),
            obj_id,
            resource_id: obj_id,
            buffer_obj_id: 2,
            bytes_per_row: 64 * 4,
            desc: desc(64, 64, 1), // ShaderRead
            ..RgfxTextureFromBuffer::default()
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_RENDER_PIPELINE_CREATE => render_pipeline(obj_id),
        RGFX_CMD_VIDEO_SESSION_CREATE => RgfxVideoSessionCreate {
            header: header(r#type, 0),
            obj_id,
            codec: VIDEO_CODECS[rng.below(VIDEO_CODECS.len() as u64) as usize],
            direction: VIDEO_DIRECTIONS[rng.below(VIDEO_DIRECTIONS.len() as u64) as usize],
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_COMPUTE_PIPELINE_CREATE => compute_pipeline(obj_id),
        // One to four heap pages of the span, which a heap over host memory takes whole.
        RGFX_CMD_HEAP_OVER_HOST_MEMORY | RGFX_CMD_BUFFER_OVER_HOST_MEMORY => {
            let pages = 1 + rng.below(4);
            let at = HOST_SPAN + HEAP_PAGE * rng.below(HOST_SPAN_SIZE / HEAP_PAGE - pages + 1);
            let gpu_address = if rng.one_in(2) { 0 } else { address };
            if r#type == RGFX_CMD_HEAP_OVER_HOST_MEMORY {
                RgfxHeapOverHostMemory {
                    header: header(r#type, 0),
                    obj_id,
                    gpu_address,
                    region_offset: at,
                    size_bytes: pages * HEAP_PAGE,
                    options: 0,
                    heap_type: 1, // MTLHeapTypePlacement
                }
                .as_bytes()
                .to_vec()
            } else {
                RgfxBufferOverHostMemory {
                    header: header(r#type, 0),
                    obj_id,
                    gpu_address,
                    region_offset: at,
                    length: pages * HEAP_PAGE,
                    options: 0,
                    reserved_34: 0,
                }
                .as_bytes()
                .to_vec()
            }
        }
        RGFX_CMD_SHARED_EVENT_SET_VALUE => {
            made.value.set(made.value.get() + 1 + rng.below(16));
            RgfxSharedEventSetValue {
                header: header(r#type, 0),
                obj_id: 7,
                value: made.value.get(),
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_SHARED_EVENT_NAME => RgfxSharedEventName {
            header: header(r#type, 0),
            obj_id: UNNAMED_EVENT,
            name: SHARED_NAME + 2 + rng.below(4),
            listen_queue_obj_id: 1,
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_MESH_RENDER_PIPELINE_CREATE => {
            let head = size_of::<RgfxMeshRenderPipelineCreate>();
            let (spans, names) = tail(head, &[b"mmain", b"fmain"]);
            let mut m = RgfxMeshRenderPipelineCreate {
                header: header(r#type, 0),
                obj_id,
                mesh_library_obj_id: LIBRARY,
                fragment_library_obj_id: LIBRARY,
                mesh_name_offset: spans[0].0,
                mesh_name_len: spans[0].1,
                fragment_name_offset: spans[1].0,
                fragment_name_len: spans[1].1,
                raster_sample_count: 1,
                color_attachment_count: 1,
                colors,
                ..RgfxMeshRenderPipelineCreate::default()
            }
            .as_bytes()
            .to_vec();
            m.extend_from_slice(&names);
            m
        }
        RGFX_CMD_BUFFER_OVER_PAGES => RgfxBufferOverPages {
            header: header(r#type, 0),
            obj_id,
            gpu_address: if rng.one_in(2) { 0 } else { address },
            block_offset: if rng.one_in(2) { ONE_RUN } else { TWO_RUNS },
            block_size: PAGES_BLOCK_SIZE,
            offset: page * rng.below(2),
            length: page * (1 + rng.below(2)),
            options: 0,
            reserved_44: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_HEAP_OVER_PAGES => RgfxHeapOverPages {
            header: header(r#type, 0),
            obj_id,
            gpu_address: if rng.one_in(2) { 0 } else { address },
            block_offset: if rng.one_in(2) { ONE_RUN } else { TWO_RUNS },
            block_size: PAGES_BLOCK_SIZE,
            size_bytes: HEAP_PAGE,
            options: 0,
            heap_type: 1, // MTLHeapTypePlacement
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_PAGES_BUFFER_ADDRESS => RgfxPagesBufferAddress {
            header: header(r#type, 0),
            // One a seeded create may have made, the buffer over the context's region block, or
            // the pages buffer.
            obj_id: match rng.below(4) {
                0 => obj_id,
                1 => MEMORY_BUFFER,
                _ => PAGES_BUFFER,
            },
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_MANAGED_TEXTURE_CREATE => RgfxManagedTextureCreate {
            header: header(r#type, 0),
            obj_id,
            gpu_address: 0,
            resource_id: obj_id,
            cpu_buffer_obj_id: if rng.one_in(2) {
                MEMORY_BUFFER
            } else {
                PAGES_BUFFER
            },
            bytes_per_block: 4,
            block_width: 1,
            block_height: 1,
            flags: RGFX_MANAGED_TEXTURE_LINEAR,
            desc: RgfxTextureDescriptor {
                options: MANAGED,
                ..desc(32, 32, 1) // ShaderRead
            },
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_BUFFER_MANAGED_AT_OFFSET => RgfxBufferManagedAtOffset {
            header: header(r#type, 0),
            obj_id,
            gpu_address: 0,
            heap_obj_id: if rng.one_in(2) {
                MEMORY_HEAP
            } else {
                PAGES_HEAP
            },
            offset: 0x1000 * rng.below(HEAP_PAGE / 0x1000),
            length: 0x1000,
            options: MANAGED,
            reserved_3c: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_MANAGED_BUFFER_CREATE => RgfxManagedBufferCreate {
            header: header(r#type, 0),
            obj_id,
            gpu_address: 0,
            cpu_buffer_obj_id: if rng.one_in(2) {
                MEMORY_BUFFER
            } else {
                PAGES_BUFFER
            },
            length: 0x1000 * (1 + rng.below(4)),
            options: MANAGED,
            reserved_34: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_TEXTURE_FROM_IOSURFACE => {
            let mut m = RgfxTextureFromIOSurface {
                header: header(r#type, 0),
                obj_id,
                resource_id: obj_id,
                buffer_obj_id: if rng.one_in(4) { 2 } else { SURFACE_BUFFER },
                offset: 0,
                bytes_per_row: 64 * 4,
                iosurface_id: 1 + rng.below(64) as u32,
                plane: 0,
                desc: desc(64, 64, 1), // ShaderRead
                writers_offset: RGFX_SURFACE_NO_WRITERS,
            }
            .as_bytes()
            .to_vec();
            // The surface's facts follow the message's fields, or nothing does.
            if rng.one_in(2) {
                let facts = RgfxSurfaceFacts {
                    surface_pixel_format: u32::from_be_bytes(*b"BGRA"),
                    plane_count: 0,
                    width: 64,
                    height: 64,
                    chroma_offset: 0,
                    chroma_bytes_per_row: 0,
                    ycbcr_matrix: RGFX_YCBCR_MATRIX_NONE,
                    reserved_24: 0,
                };
                m.extend_from_slice(facts.as_bytes());
            }
            m
        }
        RGFX_CMD_HEAP_OVER_POOL => {
            let (at, gpu_address) = made.pool.unwrap_or_default();
            let offset = HEAP_PAGE * rng.below(POOL_TAKE / HEAP_PAGE);
            RgfxHeapOverHostMemory {
                header: header(r#type, 0),
                obj_id,
                gpu_address: if rng.one_in(2) {
                    0
                } else {
                    gpu_address + offset
                },
                region_offset: at + offset,
                size_bytes: HEAP_PAGE,
                options: 0,
                heap_type: 1, // MTLHeapTypePlacement
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_LIBRARY_FROM_REGION => {
            let (bytes, key) = keyed_library();
            let length = bytes.len() as u64;
            let keyed = rng.one_in(2);
            RgfxLibraryFromRegion {
                header: header(r#type, 0),
                obj_id,
                region_offset: LIBRARY_BYTES,
                // All of the library in one chunk, or its first chunk.
                byte_length: if rng.one_in(4) { length / 2 } else { length },
                total_length: length,
                chunk_offset: 0,
                ack_offset: LIBRARY_ACK,
                ack_value: rng.next(),
                flags: if keyed { RGFX_LIBRARY_FLAG_KEYED } else { 0 },
                reserved_4c: 0,
                key: if keyed { *key } else { [0; 32] },
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_LIBRARY_LOOKUP => {
            let (bytes, key) = keyed_library();
            RgfxLibraryLookup {
                header: header(r#type, 0),
                obj_id,
                slice_size: bytes.len() as u64,
                key: *key,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_TEXTURE_VIEW => {
            let subrange = RGFX_TEXTURE_VIEW_SUBRANGE;
            let flags = [0, subrange, subrange | RGFX_TEXTURE_VIEW_SWIZZLE][rng.below(3) as usize];
            let ranged = u32::from(flags != 0);
            RgfxTextureView {
                header: header(r#type, 0),
                obj_id,
                parent_obj_id: 4 + rng.below(2),
                resource_id: obj_id,
                pixel_format: 80, // BGRA8Unorm
                flags,
                texture_type: 2 * ranged, // 2D
                level_start: 0,
                level_count: ranged,
                slice_start: 0,
                slice_count: ranged,
                // Blue, green, red and alpha (`MTLTextureSwizzle`), red's lowest.
                swizzle: if flags & RGFX_TEXTURE_VIEW_SWIZZLE != 0 {
                    u32::from_le_bytes([4, 3, 2, 5])
                } else {
                    0
                },
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_ICB_WRITE => {
            let command_index = rng.below(ICB_COMMANDS) as u32;
            let record = |op: u16, body: &[u8]| {
                let size = (size_of::<RgfxIcbRecord>() + body.len()) as u16;
                let head = RgfxIcbRecord {
                    op,
                    size,
                    command_index,
                };
                [head.as_bytes(), body].concat()
            };
            let buffer = RgfxIcbBuffer {
                obj_id: 2,
                offset: 64 * rng.below(4),
                index: 0,
                reserved_14: 0,
            };
            let render = rng.one_in(2);
            let icb = if render { RENDER_ICB } else { COMPUTE_ICB };
            let mut m = RgfxIcbWrite {
                header: header(r#type, 0),
                obj_id: icb,
            }
            .as_bytes()
            .to_vec();
            if render {
                let draw = RgfxIcbDraw {
                    primitive_type: 3, // MTLPrimitiveTypeTriangle
                    vertex_start: 0,
                    vertex_count: 3,
                    instance_count: 1,
                    base_instance: 0,
                    reserved_14: 0,
                };
                m.extend(record(RGFX_ICB_OP_VERTEX_BUFFER, buffer.as_bytes()));
                m.extend(record(RGFX_ICB_OP_DRAW, draw.as_bytes()));
            } else {
                let dispatch = RgfxIcbDispatch {
                    grid: [1, 1, 1],
                    threadgroup: [32, 1, 1],
                };
                m.extend(record(RGFX_ICB_OP_KERNEL_BUFFER, buffer.as_bytes()));
                m.extend(record(
                    RGFX_ICB_OP_DISPATCH_THREADGROUPS,
                    dispatch.as_bytes(),
                ));
            }
            m
        }
        RGFX_CMD_FUNCTION_HANDLE_CREATE => function_handle(obj_id),
        RGFX_CMD_FUNCTION_TABLE_CREATE => function_table(obj_id, 1 + rng.below(2 * TABLE_ENTRIES)),
        RGFX_CMD_FUNCTION_TABLE_SET => {
            let first = rng.below(TABLE_ENTRIES);
            let count = 1 + rng.below(TABLE_ENTRIES - first);
            let mut m = RgfxFunctionTableSet {
                header: header(r#type, 0),
                obj_id: TABLE,
                first,
                count,
            }
            .as_bytes()
            .to_vec();
            for _ in 0..count {
                let handle = if rng.one_in(4) { 0 } else { HANDLE };
                m.extend_from_slice(&handle.to_le_bytes());
            }
            m
        }
        RGFX_CMD_TEXTURE_REPLACE_REGION => {
            let (x, y) = (rng.below(32), rng.below(32));
            RgfxTextureReplaceRegion {
                header: header(r#type, 0),
                // Setup's `Managed` texture, or one a seeded create may have made, 32 by 32 too.
                obj_id: if rng.one_in(4) {
                    obj_id
                } else {
                    MANAGED_TEXTURE
                },
                level: 0,
                slice: 0,
                origin: [x as u32, y as u32, 0],
                size: [
                    1 + rng.below(32 - x) as u32,
                    1 + rng.below(32 - y) as u32,
                    1,
                ],
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_BUFFER_OVER_SURFACE_PAGES => RgfxBufferOverSurfacePages {
            header: header(r#type, 0),
            obj_id,
            block_offset: SURFACE,
            block_size: 0x1000,
            length: page * (1 + rng.below(SURFACE_BUFFER_PAGES)),
            options: 0,
            reserved_34: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER => {
            let array = rng.one_in(2);
            RgfxLinearTextureFromBuffer {
                header: header(r#type, 0),
                obj_id,
                resource_id: obj_id,
                buffer_obj_id: 2,
                offset: 0,
                bytes_per_row: 64 * 4,
                bytes_per_image: 64 * 64 * 4,
                desc: RgfxTextureDescriptor {
                    texture_type: if array { 3 } else { 2 }, // 2D array, 2D
                    array_length: if array { 2 } else { 1 },
                    ..desc(64, 64, 1) // ShaderRead
                },
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_ARGUMENT_LAYOUT => {
            let head = size_of::<RgfxArgumentLayoutQuery>();
            // A texture, an array of four buffers and a float4 (`MTLDataType`), or the first of
            // them; or the argument buffer of the library's `cmain` at index 0.
            let all = [(58, 0, 0), (60, 1, 4), (6, 5, 0)];
            let function = rng.one_in(4);
            let count = if function { 0 } else { 1 + rng.below(3) };
            let mut tail = Vec::new();
            for &(data_type, index, array_length) in &all[..count as usize] {
                let d = RgfxArgumentDescriptor {
                    data_type,
                    index,
                    array_length,
                    texture_type: 2, // 2D
                    ..RgfxArgumentDescriptor::default()
                };
                tail.extend_from_slice(d.as_bytes());
            }
            let name_offset = (head + tail.len()) as u32;
            let name: &[u8] = if function { b"cmain" } else { b"" };
            tail.extend_from_slice(name);
            let mut m = RgfxArgumentLayoutQuery {
                header: header(r#type, 0),
                obj_id,
                reply_offset: ARGUMENT_REPLY,
                reply_length: ARGUMENT_REPLY_SIZE,
                library_obj_id: if function { LIBRARY } else { 0 },
                source: if function {
                    RGFX_ARGUMENT_SOURCE_FUNCTION
                } else {
                    RGFX_ARGUMENT_SOURCE_DESCRIPTORS
                },
                count: count as u32,
                descriptors_offset: head as u32,
                buffer_index: 0,
                name_offset,
                name_len: name.len() as u32,
                constants_offset: 0,
                constant_count: 0,
            }
            .as_bytes()
            .to_vec();
            m.extend_from_slice(&tail);
            m
        }
        RGFX_CMD_SHARED_EVENT_IMPORT => RgfxSharedEventImport {
            header: header(r#type, 0),
            obj_id,
            // The name shared event 7 was given, or one no event has.
            name: if rng.one_in(8) {
                SHARED_NAME + 1
            } else {
                SHARED_NAME
            },
            listen_queue_obj_id: 1,
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_RATE_MAP_RESET => {
            let samples = [1, 2, 4];
            let horizontal = samples[rng.below(3) as usize];
            let vertical = samples[rng.below(3) as usize];
            rate_map(r#type, RATE_MAP, horizontal, vertical)
        }
        RGFX_CMD_RATE_MAP_QUERY => {
            let queries = [
                RGFX_RATE_MAP_QUERY_PHYSICAL_SIZE,
                RGFX_RATE_MAP_QUERY_SCREEN_TO_PHYSICAL,
                RGFX_RATE_MAP_QUERY_PHYSICAL_TO_SCREEN,
                RGFX_RATE_MAP_QUERY_COPY_PARAMETER_DATA,
            ];
            let query = queries[rng.below(4) as usize];
            let copy = query == RGFX_RATE_MAP_QUERY_COPY_PARAMETER_DATA;
            let coordinate = query == RGFX_RATE_MAP_QUERY_SCREEN_TO_PHYSICAL
                || query == RGFX_RATE_MAP_QUERY_PHYSICAL_TO_SCREEN;
            // A coordinate's `f32` bits on the screen, for a query of one; 0 for the others.
            let mut bits = || {
                if coordinate {
                    (rng.below(64) as f32).to_bits()
                } else {
                    0
                }
            };
            let (x_bits, y_bits) = (bits(), bits());
            RgfxRateMapQuery {
                header: header(r#type, 0),
                obj_id: RATE_MAP,
                // Layer 0, or the buffer offset of a copy.
                at: if copy { 256 * rng.below(4) } else { 0 },
                buffer_obj_id: if copy { 2 } else { 0 },
                query,
                x_bits,
                y_bits,
                reserved_34: 0,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_BUFFER_ESCAPED => RgfxBufferEscaped {
            header: header(r#type, 0),
            // A no-copy buffer: over host memory, or over pages.
            obj_id: if rng.one_in(2) {
                MEMORY_BUFFER
            } else {
                PAGES_BUFFER
            },
            kind: rng.below(super::escape::ESCAPED_BY.len() as u64) as u32,
            reserved_1c: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_CMD_BUFFER_DID_MODIFY_RANGE => {
            let location = 0x100 * rng.below(MANAGED_BUFFER_SIZE / 0x100);
            RgfxBufferDidModifyRange {
                header: header(r#type, 0),
                obj_id: MANAGED_BUFFER,
                location,
                length: rng.below(MANAGED_BUFFER_SIZE - location + 1),
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_CMD_DYNAMIC_LIBRARY_CREATE => RgfxDynamicLibraryCreate {
            header: header(r#type, 0),
            obj_id,
            library_obj_id: if rng.one_in(2) { LIBRARY } else { KEYED },
        }
        .as_bytes()
        .to_vec(),
        _ => unreachable!("{:#x} is none of SEEDED", r#type),
    });
    m[8..16].copy_from_slice(&rng.below(1 << 20).to_le_bytes());
    m
}

/// Each name, at its offset from a message's start past its `head` bytes, and the names' bytes,
/// back to back.
fn tail(head: usize, names: &[&[u8]]) -> (Vec<(u32, u32)>, Vec<u8>) {
    let mut at = head as u32;
    let spans = (names.iter())
        .map(|name| {
            let span = (at, name.len() as u32);
            at += name.len() as u32;
            span
        })
        .collect();
    (spans, names.concat())
}

/// A `RATE_MAP_CREATE` (or a `RATE_MAP_RESET`) of map `obj_id` over a 64 by 64 screen, of one
/// layer of `horizontal` then `vertical` samples, each 1.0.
fn rate_map(r#type: u32, obj_id: u64, horizontal: u32, vertical: u32) -> Vec<u8> {
    let head = size_of::<RgfxRateMapCreate>();
    let layer = size_of::<RgfxRateMapLayer>();
    let mut m = RgfxRateMapCreate {
        header: header(r#type, 0),
        obj_id,
        screen_width: 64,
        screen_height: 64,
        screen_depth: 0,
        flags: 0,
        mutability: 0,
        layer_count: 1,
        layers_offset: head as u32,
    }
    .as_bytes()
    .to_vec();
    let samples = RgfxRateMapLayer {
        horizontal_count: horizontal,
        vertical_count: vertical,
        samples_offset: (head + layer) as u32,
        reserved_0c: 0,
    };
    m.extend_from_slice(samples.as_bytes());
    for _ in 0..horizontal + vertical {
        m.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
    }
    sized(m)
}

/// A `COMPUTE_PIPELINE_CREATE` of object `obj_id`, of the library's `cmain`.
fn compute_pipeline(obj_id: u64) -> Vec<u8> {
    let head = size_of::<RgfxComputePipelineCreate>();
    let (spans, names) = tail(head, &[b"cmain"]);
    let mut m = RgfxComputePipelineCreate {
        header: header(RGFX_CMD_COMPUTE_PIPELINE_CREATE, 0),
        obj_id,
        function_library_obj_id: LIBRARY,
        name_offset: spans[0].0,
        name_len: spans[0].1,
        ..RgfxComputePipelineCreate::default()
    }
    .as_bytes()
    .to_vec();
    m.extend_from_slice(&names);
    sized(m)
}

/// A `RENDER_PIPELINE_CREATE` of object `obj_id`, of the library's `vmain` and `fmain`, drawing
/// into one BGRA8 colour attachment.
fn render_pipeline(obj_id: u64) -> Vec<u8> {
    let head = size_of::<RgfxRenderPipelineCreate>();
    let (spans, names) = tail(head, &[b"vmain", b"fmain"]);
    let mut colors = [RgfxColorAttachmentDesc::default(); 8];
    colors[0].pixel_format = 80; // BGRA8Unorm
    colors[0].write_mask = 0xf;
    let mut m = RgfxRenderPipelineCreate {
        header: header(RGFX_CMD_RENDER_PIPELINE_CREATE, 0),
        obj_id,
        vertex_library_obj_id: LIBRARY,
        fragment_library_obj_id: LIBRARY,
        vertex_name_offset: spans[0].0,
        vertex_name_len: spans[0].1,
        fragment_name_offset: spans[1].0,
        fragment_name_len: spans[1].1,
        raster_sample_count: 1,
        color_attachment_count: 1,
        colors,
        ..RgfxRenderPipelineCreate::default()
    }
    .as_bytes()
    .to_vec();
    m.extend_from_slice(&names);
    sized(m)
}

/// A `FUNCTION_HANDLE_CREATE` of object `obj_id`: the compute pipeline's handle of the library's
/// `fmain`.
fn function_handle(obj_id: u64) -> Vec<u8> {
    let head = size_of::<RgfxFunctionHandleCreate>();
    let (spans, names) = tail(head, &[b"fmain"]);
    let mut m = RgfxFunctionHandleCreate {
        header: header(RGFX_CMD_FUNCTION_HANDLE_CREATE, 0),
        obj_id,
        pipeline_obj_id: PIPELINE,
        function: RgfxLinkedFunction {
            library_obj_id: LIBRARY,
            name_offset: spans[0].0,
            name_len: spans[0].1,
            list: RGFX_LINKED_FUNCTIONS,
            ..RgfxLinkedFunction::default()
        },
    }
    .as_bytes()
    .to_vec();
    m.extend_from_slice(&names);
    sized(m)
}

/// A `FUNCTION_TABLE_CREATE` of object `obj_id`: a visible function table of the compute
/// pipeline's, of `entries` entries.
fn function_table(obj_id: u64, entries: u64) -> Vec<u8> {
    RgfxFunctionTableCreate {
        header: header(
            RGFX_CMD_FUNCTION_TABLE_CREATE,
            size_of::<RgfxFunctionTableCreate>(),
        ),
        obj_id,
        pipeline_obj_id: PIPELINE,
        function_count: entries,
    }
    .as_bytes()
    .to_vec()
}

/// The wire's constants (reims-vgpu-graphics's `wire`), whose `pub const RGFX_CMD_…: u32` lines
/// name every message type; the decoder's own source, whose `decode` carries a context's messages
/// out; and the device's, whose `GraphicsControl::handle_stage3` routes ring 0's messages to it.
/// The types the fuzz picks are read from them as they are written ([`fuzzed_types`]).
const WIRE_SOURCE: &str = include_str!("../../../../reims-vgpu-graphics/src/wire.rs");
const DECODE_SOURCE: &str = include_str!("mod.rs");
const CONTROL_SOURCE: &str = include_str!("../../graphics.rs");

/// The value of each message type the wire names ([`WIRE_SOURCE`]), by its name.
fn wire_types() -> &'static HashMap<&'static str, u32> {
    static TYPES: OnceLock<HashMap<&'static str, u32>> = OnceLock::new();
    TYPES.get_or_init(|| {
        let mut types = HashMap::new();
        for line in WIRE_SOURCE.lines() {
            let Some(rest) = line.trim_start().strip_prefix("pub const ") else {
                continue;
            };
            let Some((name, value)) = rest.split_once(": u32 = ") else {
                continue;
            };
            if !name.starts_with("RGFX_CMD_") {
                continue;
            }
            let value = value.trim_end_matches(';').replace('_', "");
            let parsed = match value.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16),
                None => value.parse(),
            };
            let value = parsed.unwrap_or_else(|_| panic!("{name}'s value {value} is not a number"));
            types.insert(name, value);
        }
        types
    })
}

/// The message types the arms of the `match` in `source`'s function that opens on the line
/// `opens` take: the arms at `indent` spaces (a nested `match`'s are deeper), each type's name
/// before its `=>`, up to the function's end (its first line that is `    }`).
fn arm_types(source: &'static str, opens: &str, indent: usize) -> Vec<u32> {
    let body = source
        .split_once(opens)
        .unwrap_or_else(|| panic!("no {opens:?} in its source"))
        .1;
    let body = body.split_once("\n    }\n").map_or(body, |(body, _)| body);
    let mut types = Vec::new();
    for line in body.lines() {
        let Some(arm) = line.strip_prefix(&" ".repeat(indent)) else {
            continue;
        };
        let arm = arm.strip_prefix("| ").unwrap_or(arm);
        if !arm.starts_with("RGFX_CMD_") {
            continue;
        }
        let pattern = arm.split_once("=>").map_or(arm, |(pattern, _)| pattern);
        for name in pattern.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if name.starts_with("RGFX_CMD_") {
                let value = wire_types().get(name).copied();
                let value = value.unwrap_or_else(|| panic!("{name} is not a type the wire names"));
                types.push(value);
            }
        }
    }
    types
}

/// The types ring 0 carries out through the decoder's own calls outside `decode`, as
/// `GraphicsControl::handle_stage3` routes them: the queries and creates it answers at once, and
/// the creates the ICB worker answers ([`carry_out`]).
const ANSWERED: [u32; 19] = [
    RGFX_CMD_LIBRARY_LOOKUP,
    RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN,
    RGFX_CMD_ARGUMENT_LAYOUT,
    RGFX_CMD_PAGES_BUFFER_ADDRESS,
    RGFX_CMD_MANAGED_TEXTURE_PLACE,
    RGFX_CMD_RATE_MAP_CREATE,
    RGFX_CMD_RATE_MAP_RESET,
    RGFX_CMD_RATE_MAP_QUERY,
    RGFX_CMD_FUNCTION_HANDLE_CREATE,
    RGFX_CMD_FUNCTION_TABLE_CREATE,
    RGFX_CMD_DYNAMIC_LIBRARY_CREATE,
    RGFX_CMD_SAMPLER_CREATE,
    RGFX_CMD_ICB_CREATE,
    RGFX_CMD_SHARED_EVENT_NAME,
    RGFX_CMD_SHARED_EVENT_IMPORT,
    RGFX_CMD_SHARED_EVENT_UNNAME,
    RGFX_CMD_SHARED_TEXTURE_NAME,
    RGFX_CMD_SHARED_TEXTURE_IMPORT,
    RGFX_CMD_SHARED_TEXTURE_UNNAME,
];

/// The type `GraphicsControl::handle_stage3` routes to no decoder: a `PIPELINE_ANSWERS`, which
/// the device's kept pipeline answers reply to.
const NO_DECODER_S: [u32; 1] = [RGFX_CMD_PIPELINE_ANSWERS];

/// The types the fuzz's messages take: every one `decode` carries out ([`DECODE_SOURCE`]) and
/// every one ring 0 carries out through the decoder outside it ([`ANSWERED`]), read from the
/// source, so a type added to `decode` is fuzzed as it is written.
fn fuzzed_types() -> &'static [u32] {
    static TYPES: OnceLock<Vec<u32>> = OnceLock::new();
    TYPES.get_or_init(|| {
        let mut types = arm_types(DECODE_SOURCE, "    pub fn decode(", 12);
        types.extend(ANSWERED);
        types.sort_unstable();
        types.dedup();
        types
    })
}

/// The type of a context's message ([`fuzzed_types`]), and one in sixteen any type.
fn message_type(rng: &mut Rng) -> u32 {
    if rng.one_in(16) {
        return rng.next() as u32;
    }
    let types = fuzzed_types();
    types[rng.below(types.len() as u64) as usize]
}

/// `m` carried out as ring 0 carries it out (`GraphicsControl::handle_stage3`): one of
/// [`ANSWERED`] through the decoder's call that answers it, on a decoder of the sender's context
/// made for the call; the rest by `decode`, an `ICB_SLOTS_IN_PAGES` after the read of the
/// pipelines its slots name, which ring 0 waits for first. An answer of OK is carried out, one of
/// another status refused, and none (a message too short for its fields) malformed.
fn carry_out(
    dec: &mut GraphicsDecoder<FakePlatform>,
    device: &<FakePlatform as Platform>::Device,
    m: &[u8],
) -> RaiseResult<Result<(), DecodeError>> {
    let r#type = RgfxMsgHeader::read_from_prefix(m).map_or(0, |(h, _)| h.r#type);
    if !ANSWERED.contains(&r#type) {
        if r#type == RGFX_CMD_ICB_SLOTS_IN_PAGES {
            let sender = dec.sender(Some(CONTEXT), Sinks::default());
            // An id no slot sets, so every slot is read.
            let pending = std::collections::HashSet::from([0]);
            let _ = sender.icb_slots_in_pages_pipelines(device, m, pending);
        }
        return dec.decode(device, m);
    }
    let sender = dec.sender(Some(CONTEXT), Sinks::default());
    let listen: ListenSink = Arc::new(|_| true);
    let of = |status: Option<u32>| match status {
        Some(RGFX_STATUS_OK) => Ok(()),
        Some(_) => Err(DecodeError::Refused),
        None => Err(DecodeError::Malformed),
    };
    Ok(match r#type {
        RGFX_CMD_LIBRARY_LOOKUP => of(Some(sender.lookup_library(m).1)),
        RGFX_CMD_PAGES_BUFFER_ADDRESS => of(sender.pages_buffer_address(m).map(|a| a.status)),
        RGFX_CMD_MANAGED_TEXTURE_PLACE => of(sender.managed_texture_place(m).map(|a| a.1)),
        RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN => {
            let answer = sender.heap_texture_size_and_align(device, m);
            of(answer.map(|a| a.status))
        }
        RGFX_CMD_SHARED_EVENT_NAME => of(Some(sender.name_shared_event(m, Some(listen)).1)),
        RGFX_CMD_SHARED_EVENT_IMPORT => {
            let answer = sender.import_shared_event(m, Some(listen));
            of(answer.map(|a| a.status))
        }
        RGFX_CMD_SHARED_EVENT_UNNAME => {
            sender.unname_shared_event(m);
            Ok(())
        }
        RGFX_CMD_SHARED_TEXTURE_NAME => of(Some(sender.name_shared_texture(m).1)),
        RGFX_CMD_SHARED_TEXTURE_IMPORT => of(sender.import_shared_texture(m)?.map(|a| a.status)),
        RGFX_CMD_SHARED_TEXTURE_UNNAME => {
            sender.unname_shared_texture(m);
            Ok(())
        }
        RGFX_CMD_RATE_MAP_CREATE | RGFX_CMD_RATE_MAP_RESET => {
            let reset = r#type == RGFX_CMD_RATE_MAP_RESET;
            of(sender.rate_map_state(device, m, reset)?.map(|a| a.status))
        }
        RGFX_CMD_RATE_MAP_QUERY => of(sender.rate_map_answer(m)?.map(|a| a.status)),
        RGFX_CMD_FUNCTION_HANDLE_CREATE | RGFX_CMD_FUNCTION_TABLE_CREATE => {
            let _ = super::function_table_pipeline(m);
            of(sender.function_pointer_state(m)?.map(|a| a.status))
        }
        RGFX_CMD_DYNAMIC_LIBRARY_CREATE => {
            let answer = sender.dynamic_library_create(device, m)?;
            of(answer.map(|(_, status)| status))
        }
        RGFX_CMD_SAMPLER_CREATE => of(sender.sampler_state(device, m)?.map(|a| a.status)),
        RGFX_CMD_ICB_CREATE => of(sender.icb_state(device, m)?.map(|a| a.status)),
        RGFX_CMD_ARGUMENT_LAYOUT => of(Some(sender.argument_layout(device, m)?.1)),
        _ => unreachable!("{:#x} is none of ANSWERED", r#type),
    })
}

/// A fuzzed message: a header of `type`, its size the message's (one in eight another), and
/// fuzzed words, from none to a few hundred, one in eight a byte count that is not whole words.
fn message(rng: &mut Rng) -> Vec<u8> {
    let r#type = message_type(rng);
    let n = match rng.below(8) {
        0 => rng.below(4) as usize,
        1..=5 => rng.below(48) as usize,
        _ => rng.below(400) as usize,
    };
    let mut body = words(rng, n);
    if rng.one_in(8) {
        body.truncate(body.len().saturating_sub(rng.below(8) as usize));
    }
    let size = if rng.one_in(8) {
        word(rng) as u32
    } else {
        (size_of::<RgfxMsgHeader>() + body.len()) as u32
    };
    let mut m = RgfxMsgHeader {
        r#type,
        size,
        seqno: rng.below(1 << 20),
    }
    .as_bytes()
    .to_vec();
    m.extend_from_slice(&body);
    m
}

/// `from`, a message the decoder carried out earlier in the case, mutated: one to four of its words
/// fuzzed (its header's among them, its type with them), its type another, or its end cut or
/// grown, so the creates the decoder took lead to messages over the objects they made and to the
/// edges of the values it took.
fn mutated(rng: &mut Rng, from: &[u8]) -> Vec<u8> {
    let mut m = from.to_vec();
    match rng.below(4) {
        0 => {
            let t = message_type(rng);
            m[..4].copy_from_slice(&t.to_le_bytes());
        }
        1 => {
            let keep = rng.below(m.len() as u64 / 8 + 1) as usize * 8;
            m.truncate(keep.max(size_of::<RgfxMsgHeader>()));
            let more = rng.below(8) as usize;
            m.extend(words(rng, more));
            let size = m.len() as u32;
            m[4..8].copy_from_slice(&size.to_le_bytes());
        }
        _ => {
            for _ in 0..1 + rng.below(4) {
                let at = rng.below(m.len() as u64 / 8) as usize * 8;
                let w = if rng.one_in(2) {
                    word(rng)
                } else {
                    // A nearby value: an off-by-one, a doubling, a sign flip.
                    let old = u64::from_le_bytes(m[at..at + 8].try_into().unwrap());
                    match rng.below(4) {
                        0 => old.wrapping_add(1),
                        1 => old.wrapping_sub(1),
                        2 => old.wrapping_mul(2),
                        _ => old ^ (1 << 31),
                    }
                };
                // Mostly the low half alone, since many fields are 32 bits wide.
                let bytes = w.to_le_bytes();
                let n = if rng.one_in(2) { 4 } else { 8 };
                m[at..at + n].copy_from_slice(&bytes[..n]);
            }
        }
    }
    m
}

/// The wire's op modules (reims-vgpu-graphics's `ops`), whose `pub const RGFX_OP_…: u16` lines
/// name every op tag, the groups' own (`RGFX_OP_GROUP_…`) aside.
const OP_SOURCES: [&str; 5] = [
    include_str!("../../../../reims-vgpu-graphics/src/ops.rs"),
    include_str!("../../../../reims-vgpu-graphics/src/ops/render.rs"),
    include_str!("../../../../reims-vgpu-graphics/src/ops/compute.rs"),
    include_str!("../../../../reims-vgpu-graphics/src/ops/blit.rs"),
    include_str!("../../../../reims-vgpu-graphics/src/ops/video.rs"),
];

/// Every op tag the wire names, with its name, read from the op modules' own constants
/// ([`OP_SOURCES`]), the groups' own (`RGFX_OP_GROUP_…`) aside, in tag order.
fn named_tags() -> &'static [(u16, &'static str)] {
    static NAMED: OnceLock<Vec<(u16, &'static str)>> = OnceLock::new();
    NAMED.get_or_init(|| {
        let mut named = Vec::new();
        let lines: Vec<&'static str> = OP_SOURCES.into_iter().flat_map(str::lines).collect();
        for line in lines {
            let Some(rest) = line.trim_start().strip_prefix("pub const RGFX_OP_") else {
                continue;
            };
            let Some((name, value)) = rest.split_once(": u16 = ") else {
                continue;
            };
            if name.starts_with("GROUP_") {
                continue;
            }
            let hex = value
                .trim_end_matches(';')
                .trim_start_matches("0x")
                .replace('_', "");
            let tag = u16::from_str_radix(&hex, 16)
                .unwrap_or_else(|_| panic!("RGFX_OP_{name}'s value {value} is not a hex literal"));
            named.push((tag, name));
        }
        named.sort_unstable();
        named
    })
}

/// The highest tag the wire names in each op group (framing, render, compute, blit, video)
/// ([`named_tags`]), so an op added to a group is in its range as it is written. A tag in a group
/// of its own panics here, for a slot to be added.
fn last_tags() -> &'static [u16; 5] {
    static LAST: OnceLock<[u16; 5]> = OnceLock::new();
    LAST.get_or_init(|| {
        let mut last = [0u16; 5];
        for &(tag, _) in named_tags() {
            let group = usize::from(tag >> 12);
            last[group] = last[group].max(tag);
        }
        last
    })
}

/// One op: its header (its `len` the op's, one in sixteen another) and `body`.
fn op(rng: &mut Rng, tag: u16, body: &[u8]) -> Vec<u8> {
    let len = if rng.one_in(16) {
        word(rng) as u32
    } else {
        (8 + body.len()) as u32
    };
    let mut v = RgfxOpHeader { tag, flags: 0, len }.as_bytes().to_vec();
    v.extend_from_slice(body);
    v
}

/// A tag of `group` (0 framing, 1 render, ...): one it decodes, or one in sixteen past its last.
fn tag_of(rng: &mut Rng, group: u16) -> u16 {
    let base = group << 12;
    let last = last_tags()[group as usize] - base;
    // Framing has no tag 0.
    let first = u16::from(group == 0);
    if rng.one_in(16) {
        base + last + 1 + rng.below(0x40) as u16
    } else {
        base + first + rng.below(u64::from(last - first) + 1) as u16
    }
}

/// Whether `tag` is one the wire does not name ([`last_tags`]), which no group decodes.
fn unknown(tag: u16) -> bool {
    let group = (tag >> 12) as usize;
    group >= last_tags().len() || tag > last_tags()[group] || tag == 0
}

/// A render pass over texture 4 (colour, clear then store), 256 × 256.
fn render_pass() -> Vec<u8> {
    let mut body = RgfxRenderPassDesc {
        color_count: 1,
        flags: RGFX_PASS_FLAG_RT_SIZE,
        render_target_width: 256,
        render_target_height: 256,
        ..RgfxRenderPassDesc::default()
    }
    .as_bytes()
    .to_vec();
    body.extend_from_slice(
        RgfxRenderPassColorAttachment {
            texture_obj_id: 4,
            load_action: 2,
            store_action: 1,
            ..RgfxRenderPassColorAttachment::default()
        }
        .as_bytes(),
    );
    body
}

/// The op groups the seeded streams open ([`seeded_stream`]): render, compute, blit and video.
const SEEDED_GROUPS: [u16; 4] = [1, 2, 3, 4];

/// The ops of `group` the wire names, which [`seeded_op`] makes well-formed where the group is
/// one of [`SEEDED_GROUPS`]: all but `RENDER_RESET_STATE`, which every host faults, since none
/// offers its feature yet.
fn seeded_tags(group: u16) -> Vec<u16> {
    use reims_vgpu_graphics::ops::render::RGFX_OP_RENDER_RESET_STATE;
    (named_tags().iter())
        .map(|&(tag, _)| tag)
        .filter(|&tag| tag >> 12 == group && tag != RGFX_OP_RENDER_RESET_STATE)
        .collect()
}

/// The body of a well-formed op `tag` of [`SEEDED_GROUPS`] over `setup`'s objects, which the
/// decoder carries out.
fn seeded_op(rng: &mut Rng, tag: u16) -> Vec<u8> {
    match tag >> 12 {
        1 => seeded_render(rng, tag),
        2 => seeded_compute(rng, tag),
        3 => seeded_blit(rng, tag),
        4 => seeded_video(rng, tag),
        _ => unreachable!("{tag:#06x} is no op of SEEDED_GROUPS"),
    }
}

/// The body of a well-formed render op `tag` over `setup`'s objects ([`seeded_op`]), in a pass
/// over texture 4 whose visibility results go to buffer 3 ([`seeded_stream`]): the render
/// pipeline and the depth and stencil state set; buffers 2 and 3, or nil, bound to each stage at
/// offsets in them, with strides, and offsets moved; textures 4 and 5 and the `Managed` one, the
/// sampler, with LOD clamps, bound to each stage; viewports, scissor rects, vertex amplification,
/// and each fixed-function state; draws of up to 64 vertices or indices, of up to 4 instances,
/// given or read from buffer 2 or 3; patches, of a patch index buffer or none; mesh draws; tile
/// dispatches; texture 5 to resolve into; a tessellation factor buffer; buffers, textures and the
/// render indirect command buffer used, and the three heaps, of stages or not; a barrier between
/// stages; the fence updated or waited for at stages; a range of the render indirect command
/// buffer's commands carried out, given or read from buffer 2 or 3; visibility results counted
/// at offsets in buffer 3; and the depth and stencil attachments cleared.
fn seeded_render(rng: &mut Rng, tag: u16) -> Vec<u8> {
    use reims_vgpu_graphics::ops::render::*;
    let buffer = |rng: &mut Rng| -> u64 { if rng.one_in(2) { 2 } else { 3 } };
    // A buffer to bind: one in eight nil.
    let bound = |rng: &mut Rng| -> u64 { if rng.one_in(8) { 0 } else { buffer(rng) } };
    let texture = |rng: &mut Rng| -> u64 {
        match rng.below(3) {
            0 => 4,
            1 => 5,
            _ => MANAGED_TEXTURE,
        }
    };
    // An offset in a buffer, in words, that `bytes` fit after.
    let offset = |rng: &mut Rng, bytes: u64| 4 * rng.below((BUFFER_LEN - bytes) / 4 + 1);
    // A slot of a stage's, and a run of one to four of them.
    let index = |rng: &mut Rng| rng.below(8);
    let slots = |rng: &mut Rng| (rng.below(8), 1 + rng.below(4));
    // A float's bits: a whole number of quarters, above 0 and at most `n`.
    let float = |rng: &mut Rng, n: u64| ((1 + rng.below(4 * n)) as f32 / 4.0).to_bits();
    // `MTLPrimitiveType`: points, lines, line strips, triangles or triangle strips.
    let primitive = |rng: &mut Rng| rng.below(5);
    // `MTLIndexType`: 16 or 32 bits.
    let index_type = |rng: &mut Rng| rng.below(2);
    // `MTLRenderStages`: vertex, fragment or both.
    let stages = |rng: &mut Rng| 1 + rng.below(3);
    // A viewport in the 256 by 256 target, as `MTLViewport`'s doubles' bits.
    let viewport = |rng: &mut Rng| {
        let (x, y) = (rng.below(64), rng.below(64));
        let (w, h) = (1 + rng.below(256 - x), 1 + rng.below(256 - y));
        [x, y, w, h].map(|v| (v as f64).to_bits())
    };
    // A scissor rect in the target.
    let scissor = |rng: &mut Rng| {
        let (x, y) = (rng.below(192), rng.below(192));
        [x, y, 1 + rng.below(64), 1 + rng.below(64)]
    };
    // A resource of each kind, or nil.
    let resource = |rng: &mut Rng| {
        let (kind, obj_id) = match rng.below(4) {
            0 => (RGFX_RESOURCE_KIND_BUFFER, buffer(rng)),
            1 => (RGFX_RESOURCE_KIND_TEXTURE, texture(rng)),
            2 => (RGFX_RESOURCE_KIND_ICB, RENDER_ICB),
            _ => (RGFX_RESOURCE_KIND_NONE, 0),
        };
        RgfxResourceBinding {
            obj_id,
            kind,
            reserved_0c: 0,
        }
    };
    let heap = |rng: &mut Rng| [HEAP, PAGES_HEAP, MEMORY_HEAP][rng.below(3) as usize];
    // A threadgroup's threads.
    let threads = |rng: &mut Rng| [1 + rng.below(4), 1 + rng.below(4), 1 + rng.below(4)];
    /// An op's head, then `n` records of `record`'s.
    fn records(head: &[u8], n: u64, mut record: impl FnMut() -> Vec<u8>) -> Vec<u8> {
        let mut body = head.to_vec();
        for _ in 0..n {
            body.extend(record());
        }
        body
    }
    match tag {
        RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE => RENDER_PIPELINE.to_le_bytes().to_vec(),
        RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE => DEPTH_STENCIL.to_le_bytes().to_vec(),
        // The two stages' bodies are alike.
        RGFX_OP_RENDER_SET_VERTEX_BUFFER | RGFX_OP_RENDER_SET_FRAGMENT_BUFFER => {
            RgfxOpSetVertexBuffer {
                buffer_obj_id: bound(rng),
                offset: offset(rng, 4),
                index: index(rng),
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE => RgfxOpSetFragmentTexture {
            texture_obj_id: texture(rng),
            index: index(rng),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_VIEWPORT => {
            let [origin_x_bits, origin_y_bits, width_bits, height_bits] = viewport(rng);
            RgfxOpSetViewport {
                origin_x_bits,
                origin_y_bits,
                width_bits,
                height_bits,
                znear_bits: 0.0f64.to_bits(),
                zfar_bits: 1.0f64.to_bits(),
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_RENDER_SET_SCISSOR_RECT => {
            let [x, y, width, height] = scissor(rng);
            RgfxOpSetScissorRect {
                x,
                y,
                width,
                height,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_RENDER_DRAW_PRIMITIVES
        | RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES
        | RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE => {
            let m = RgfxOpDrawPrimitivesBase {
                primitive_type: primitive(rng),
                vertex_start: rng.below(64),
                vertex_count: 1 + rng.below(64),
                instance_count: 1 + rng.below(4),
                base_instance: rng.below(4),
            };
            // The plainer draws' bodies are this one's first words.
            let words = match tag {
                RGFX_OP_RENDER_DRAW_PRIMITIVES => 3,
                RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES => 4,
                _ => 5,
            };
            m.as_bytes()[..8 * words].to_vec()
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES
        | RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES
        | RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE => {
            let m = RgfxOpDrawIndexedPrimitivesBase {
                primitive_type: primitive(rng),
                index_count: 1 + rng.below(64),
                index_type: index_type(rng),
                index_buffer_obj_id: buffer(rng),
                index_buffer_offset: offset(rng, 4 * 64),
                instance_count: 1 + rng.below(4),
                base_vertex: rng.below(16) as i64,
                base_instance: rng.below(4),
            };
            let words = match tag {
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES => 5,
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES => 6,
                _ => 8,
            };
            m.as_bytes()[..8 * words].to_vec()
        }
        // `MTLDrawPrimitivesIndirectArguments`: four 32-bit words.
        RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT => RgfxOpDrawPrimitivesIndirect {
            primitive_type: primitive(rng),
            indirect_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 16),
        }
        .as_bytes()
        .to_vec(),
        // `MTLDrawIndexedPrimitivesIndirectArguments`: five 32-bit words.
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT => RgfxOpDrawIndexedPrimitivesIndirect {
            primitive_type: primitive(rng),
            index_type: index_type(rng),
            index_buffer_obj_id: buffer(rng),
            index_buffer_offset: offset(rng, 4 * 64),
            indirect_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 20),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_DRAW_PATCHES => RgfxOpDrawPatches {
            number_of_patch_control_points: 1 + rng.below(32),
            patch_start: rng.below(16),
            patch_count: 1 + rng.below(16),
            patch_index_buffer_obj_id: bound(rng),
            patch_index_buffer_offset: offset(rng, 4 * 32),
            instance_count: 1 + rng.below(4),
            base_instance: rng.below(4),
        }
        .as_bytes()
        .to_vec(),
        // `MTLDrawPatchIndirectArguments`: four 32-bit words.
        RGFX_OP_RENDER_DRAW_PATCHES_INDIRECT => RgfxOpDrawPatchesIndirect {
            number_of_patch_control_points: 1 + rng.below(32),
            patch_index_buffer_obj_id: bound(rng),
            patch_index_buffer_offset: offset(rng, 4 * 32),
            indirect_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 16),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_DRAW_INDEXED_PATCHES => RgfxOpDrawIndexedPatches {
            number_of_patch_control_points: 1 + rng.below(32),
            patch_start: rng.below(16),
            patch_count: 1 + rng.below(16),
            patch_index_buffer_obj_id: bound(rng),
            patch_index_buffer_offset: offset(rng, 4 * 32),
            control_point_index_buffer_obj_id: buffer(rng),
            control_point_index_buffer_offset: offset(rng, 4 * 32 * 32),
            instance_count: 1 + rng.below(4),
            base_instance: rng.below(4),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_DRAW_INDEXED_PATCHES_INDIRECT => RgfxOpDrawIndexedPatchesIndirect {
            number_of_patch_control_points: 1 + rng.below(32),
            patch_index_buffer_obj_id: bound(rng),
            patch_index_buffer_offset: offset(rng, 4 * 32),
            control_point_index_buffer_obj_id: buffer(rng),
            control_point_index_buffer_offset: offset(rng, 4 * 32 * 32),
            indirect_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 16),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE
        | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION
        | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION_INDEX => {
            let m = RgfxOpDispatchThreadsPerTileInRegionIndex {
                width: 1 + rng.below(16),
                height: 1 + rng.below(16),
                depth: 1,
                origin_x: rng.below(4),
                origin_y: rng.below(4),
                origin_z: 0,
                region_width: 1 + rng.below(4),
                region_height: 1 + rng.below(4),
                region_depth: 1,
                render_target_array_index: 0,
                reserved_4c: 0,
            };
            // The plainer dispatches' bodies are this one's first words.
            let words = match tag {
                RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE => 3,
                RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION => 9,
                _ => 10,
            };
            m.as_bytes()[..8 * words].to_vec()
        }
        RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER => {
            let range_location = rng.below(ICB_COMMANDS);
            RgfxOpExecuteCommandsInBuffer {
                indirect_command_buffer_obj_id: RENDER_ICB,
                range_location,
                range_length: 1 + rng.below(ICB_COMMANDS - range_location),
            }
            .as_bytes()
            .to_vec()
        }
        // `MTLIndirectCommandBufferExecutionRange`: two 32-bit words.
        RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT => RgfxOpExecuteCommandsIndirect {
            indirect_command_buffer_obj_id: RENDER_ICB,
            indirect_range_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 8),
        }
        .as_bytes()
        .to_vec(),
        // `MTLBarrierScopeBuffers`, `Textures` or both.
        RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE => RgfxOpMemoryBarrierWithScope {
            scope: 1 + rng.below(3),
            after: stages(rng),
            before: stages(rng),
        }
        .as_bytes()
        .to_vec(),
        // The two ops' bodies are alike.
        RGFX_OP_RENDER_UPDATE_FENCE | RGFX_OP_RENDER_WAIT_FOR_FENCE => RgfxOpUpdateFence {
            fence_obj_id: FENCE,
            stages: stages(rng),
        }
        .as_bytes()
        .to_vec(),
        // `MTLCullMode`: none, front or back.
        RGFX_OP_RENDER_SET_CULL_MODE => rng.below(3).to_le_bytes().to_vec(),
        // A choice of two: a winding, a fill mode, a depth clip mode, a provoking vertex, a store
        // action (`DontCare` or `Store`) or its options.
        RGFX_OP_RENDER_SET_FRONT_FACING_WINDING
        | RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE
        | RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI
        | RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE
        | RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION
        | RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION
        | RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS
        | RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION_OPTIONS => rng.below(2).to_le_bytes().to_vec(),
        // The colour attachment's, as both ops' bodies are.
        RGFX_OP_RENDER_SET_COLOR_STORE_ACTION | RGFX_OP_RENDER_SET_COLOR_STORE_ACTION_OPTIONS => {
            RgfxOpSetColorStoreAction {
                store_action: rng.below(2),
                color_attachment_index: 0,
            }
            .as_bytes()
            .to_vec()
        }
        // `Disabled`, `Boolean` or `Counting`, at a result in buffer 3.
        RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE => RgfxOpSetVisibilityResultMode {
            mode: rng.below(3),
            offset: 8 * rng.below(BUFFER_LEN / 8),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_MODE => RgfxOpSetVertexAmplificationMode {
            mode: rng.below(2),
            value: rng.below(2),
        }
        .as_bytes()
        .to_vec(),
        // The stages' bodies are alike.
        RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_TILE_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_OBJECT_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_MESH_BUFFER_OFFSET => RgfxOpSetVertexBufferOffset {
            offset: offset(rng, 4),
            index: index(rng),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET_ATTRIBUTE_STRIDE => {
            RgfxOpSetVertexBufferOffsetAttributeStride {
                offset: offset(rng, 4),
                stride: 4 * (1 + rng.below(16)),
                index: index(rng),
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_RENDER_SET_THREADGROUP_MEMORY_LENGTH => RgfxOpSetThreadgroupMemoryLength {
            length: 16 * (1 + rng.below(64)),
            offset: 16 * rng.below(4),
            index: rng.below(4),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_OBJECT_THREADGROUP_MEMORY_LENGTH => {
            RgfxOpSetObjectThreadgroupMemoryLength {
                length: 16 * (1 + rng.below(64)),
                index: rng.below(4),
            }
            .as_bytes()
            .to_vec()
        }
        // One float, as each of these ops' bodies is: up to 1, or up to 8.
        RGFX_OP_RENDER_SET_ALPHA_TEST_REFERENCE_VALUE => RgfxOpSetLineWidth {
            line_width_bits: float(rng, 1),
            reserved_04: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_LINE_WIDTH
        | RGFX_OP_RENDER_SET_POINT_SIZE
        | RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_SCALE => RgfxOpSetLineWidth {
            line_width_bits: float(rng, 8),
            reserved_04: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_BLEND_COLOR_RED => RgfxOpSetBlendColorRed {
            red_bits: float(rng, 1),
            green_bits: float(rng, 1),
            blue_bits: float(rng, 1),
            alpha_bits: float(rng, 1),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_DEPTH_BIAS => RgfxOpSetDepthBias {
            depth_bias_bits: float(rng, 8),
            slope_scale_bits: float(rng, 8),
            clamp_bits: float(rng, 1),
            reserved_0c: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_VIEWPORT_TRANSFORM_ENABLED => RgfxOpSetViewportTransformEnabled {
            enabled: rng.below(2) as u32,
            reserved_04: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED => RgfxOpSetPrimitiveRestartEnabled {
            index: if rng.one_in(2) { 0xffff } else { 0xffff_ffff },
            enabled: rng.below(2) as u32,
            reserved_0c: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE => RgfxOpSetStencilFrontReferenceValue {
            front_reference_value: rng.below(256) as u32,
            back_reference_value: rng.below(256) as u32,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_RENDER_SET_DEPTH_CLEARED | RGFX_OP_RENDER_SET_STENCIL_CLEARED => Vec::new(),
        RGFX_OP_RENDER_SET_COLOR_RESOLVE_TEXTURE => RgfxOpSetColorResolveTexture {
            texture_obj_id: 5,
            y_invert: rng.below(2) as u32,
            ..RgfxOpSetColorResolveTexture::default()
        }
        .as_bytes()
        .to_vec(),
        // The two attachments' bodies are alike.
        RGFX_OP_RENDER_SET_DEPTH_RESOLVE_TEXTURE | RGFX_OP_RENDER_SET_STENCIL_RESOLVE_TEXTURE => {
            RgfxOpSetDepthResolveTexture {
                texture_obj_id: 5,
                y_invert: rng.below(2) as u32,
                ..RgfxOpSetDepthResolveTexture::default()
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_BUFFER => RgfxOpSetTessellationFactorBuffer {
            buffer_obj_id: bound(rng),
            offset: offset(rng, 4 * 32),
            instance_stride: 4 * 32 * rng.below(2),
        }
        .as_bytes()
        .to_vec(),
        // The stages' bodies are alike.
        RGFX_OP_RENDER_SET_VERTEX_BUFFERS
        | RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS
        | RGFX_OP_RENDER_SET_TILE_BUFFERS
        | RGFX_OP_RENDER_SET_OBJECT_BUFFERS
        | RGFX_OP_RENDER_SET_MESH_BUFFERS => {
            let (range_location, range_length) = slots(rng);
            let head = RgfxOpSetVertexBuffers {
                range_location,
                range_length,
            };
            records(head.as_bytes(), range_length, || {
                RgfxBufferBinding {
                    buffer_obj_id: bound(rng),
                    offset: offset(rng, 4),
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES => {
            let (range_location, range_length) = slots(rng);
            let head = RgfxOpSetVertexBuffersAttributeStrides {
                range_location,
                range_length,
            };
            records(head.as_bytes(), range_length, || {
                RgfxBufferStrideBinding {
                    buffer_obj_id: bound(rng),
                    offset: offset(rng, 4),
                    stride: 4 * (1 + rng.below(16)),
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_RENDER_SET_VERTEX_TEXTURES
        | RGFX_OP_RENDER_SET_FRAGMENT_TEXTURES
        | RGFX_OP_RENDER_SET_TILE_TEXTURES
        | RGFX_OP_RENDER_SET_OBJECT_TEXTURES
        | RGFX_OP_RENDER_SET_MESH_TEXTURES => {
            let (range_location, range_length) = slots(rng);
            let head = RgfxOpSetVertexTextures {
                range_location,
                range_length,
            };
            records(head.as_bytes(), range_length, || {
                texture(rng).to_le_bytes().to_vec()
            })
        }
        RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES
        | RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES
        | RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES
        | RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES
        | RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES => {
            let (range_location, range_length) = slots(rng);
            let head = RgfxOpSetVertexSamplerStates {
                range_location,
                range_length,
            };
            records(head.as_bytes(), range_length, || {
                SAMPLER.to_le_bytes().to_vec()
            })
        }
        RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS
        | RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS
        | RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES_LOD_CLAMPS
        | RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS
        | RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS => {
            let (range_location, range_length) = slots(rng);
            let head = RgfxOpSetVertexSamplerStatesLodClamps {
                range_location,
                range_length,
            };
            records(head.as_bytes(), range_length, || {
                let min = rng.below(4) as f32;
                RgfxSamplerLodBinding {
                    sampler_obj_id: SAMPLER,
                    lod_min_clamp_bits: min.to_bits(),
                    lod_max_clamp_bits: (min + rng.below(13) as f32).to_bits(),
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_RENDER_SET_SCISSOR_RECTS => {
            let count = 1 + rng.below(2);
            let head = RgfxOpSetScissorRects { count };
            records(head.as_bytes(), count, || {
                let [x, y, width, height] = scissor(rng);
                RgfxScissorRectElem {
                    x,
                    y,
                    width,
                    height,
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_RENDER_SET_VIEWPORTS => {
            let count = 1 + rng.below(2);
            let head = RgfxOpSetViewports { count };
            records(head.as_bytes(), count, || {
                let [origin_x_bits, origin_y_bits, width_bits, height_bits] = viewport(rng);
                RgfxViewportElem {
                    origin_x_bits,
                    origin_y_bits,
                    width_bits,
                    height_bits,
                    znear_bits: 0.0f64.to_bits(),
                    zfar_bits: 1.0f64.to_bits(),
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_COUNT => {
            let count = 1 + rng.below(2);
            let head = RgfxOpSetVertexAmplificationCount { count };
            records(head.as_bytes(), count, || {
                RgfxViewMapping {
                    viewport_array_index_offset: rng.below(2) as u32,
                    render_target_array_index_offset: 0,
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_RENDER_USE_HEAPS => {
            let count = 1 + rng.below(3);
            let head = RgfxOpUseHeaps { count };
            records(head.as_bytes(), count, || heap(rng).to_le_bytes().to_vec())
        }
        RGFX_OP_RENDER_USE_HEAPS_STAGES => {
            let count = 1 + rng.below(3);
            let head = RgfxOpUseHeapsStages {
                count,
                stages: stages(rng),
            };
            records(head.as_bytes(), count, || heap(rng).to_le_bytes().to_vec())
        }
        // `MTLResourceUsageRead`, `Write` or both.
        RGFX_OP_RENDER_USE_RESOURCES => {
            let count = 1 + rng.below(4);
            let head = RgfxOpUseResources {
                count,
                usage: 1 + rng.below(3),
            };
            records(head.as_bytes(), count, || resource(rng).as_bytes().to_vec())
        }
        RGFX_OP_RENDER_USE_RESOURCES_STAGES => {
            let count = 1 + rng.below(4);
            let head = RgfxOpUseResourcesStages {
                count,
                usage: 1 + rng.below(3),
                stages: stages(rng),
            };
            records(head.as_bytes(), count, || resource(rng).as_bytes().to_vec())
        }
        // The two draws' bodies are alike: the grid's threadgroups, or its threads.
        RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS | RGFX_OP_RENDER_DRAW_MESH_THREADS => {
            RgfxOpDrawMeshThreadgroups {
                threadgroups_per_grid: threads(rng),
                threads_per_object_threadgroup: threads(rng),
                threads_per_mesh_threadgroup: threads(rng),
            }
            .as_bytes()
            .to_vec()
        }
        // `MTLDispatchThreadgroupsIndirectArguments`: three 32-bit words.
        RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT => RgfxOpDrawMeshThreadgroupsIndirect {
            indirect_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 12),
            threads_per_object_threadgroup: threads(rng),
            threads_per_mesh_threadgroup: threads(rng),
        }
        .as_bytes()
        .to_vec(),
        _ => unreachable!("{tag:#06x} is no render op seeded"),
    }
}

/// The body of a well-formed video op `tag` over `setup`'s objects ([`seeded_op`]), on a session
/// of its codec and direction ([`seeded_stream`]): a decode of an access unit in buffer 2 or 3,
/// with an SPS and a PPS or none, into the IOSurface's planes; an encode of the planes into
/// buffer 2 or 3, its result into the other, a keyframe or not, with settings or none.
fn seeded_video(rng: &mut Rng, tag: u16) -> Vec<u8> {
    use reims_vgpu_graphics::ops::video::*;
    let buffer = |rng: &mut Rng| -> u64 { if rng.one_in(2) { 2 } else { 3 } };
    match tag {
        // The two codecs' bodies are alike; the parameter sets are an SPS and a PPS NAL unit's
        // headers in Annex-B form, H.264's or HEVC's.
        RGFX_OP_VIDEO_DECODE_H264 | RGFX_OP_VIDEO_DECODE_H265 => {
            let sets: &[u8] = match (rng.one_in(2), tag) {
                (true, _) => &[],
                (false, RGFX_OP_VIDEO_DECODE_H264) => &[0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68],
                (false, _) => &[0, 0, 0, 1, 0x42, 0x01, 0, 0, 0, 1, 0x44, 0x01],
            };
            let bitstream_size = 1 + rng.below(0x1000);
            let mut body = RgfxVideoOpDecodeH264 {
                bitstream_buffer_obj_id: buffer(rng),
                bitstream_offset: rng.below(BUFFER_LEN - bitstream_size + 1),
                bitstream_size,
                luma_texture_obj_id: LUMA,
                chroma_texture_obj_id: CHROMA,
                parameter_sets_size: sets.len() as u32,
                output_rows: 64,
            }
            .as_bytes()
            .to_vec();
            body.extend_from_slice(sets);
            body
        }
        RGFX_OP_VIDEO_ENCODE_H264 | RGFX_OP_VIDEO_ENCODE_H265 => {
            let bitstream_capacity = 1 + rng.below(0x4000);
            let bitstream_buffer_obj_id = buffer(rng);
            let result = size_of::<RgfxVideoEncodeResult>() as u64;
            let settings = rng.one_in(2).then(|| RgfxVideoEncodeSettings {
                width: 64,
                height: 64,
                frame_rate_num: 30,
                frame_rate_den: 1,
                ..RgfxVideoEncodeSettings::default()
            });
            let mut body = RgfxVideoOpEncode {
                source_luma_texture_obj_id: LUMA,
                source_chroma_texture_obj_id: CHROMA,
                bitstream_buffer_obj_id,
                bitstream_offset: rng.below(BUFFER_LEN - bitstream_capacity + 1),
                bitstream_capacity,
                result_buffer_obj_id: 5 - bitstream_buffer_obj_id,
                result_offset: 8 * rng.below((BUFFER_LEN - result) / 8 + 1),
                frame_index: rng.below(64),
                flags: if rng.one_in(4) {
                    RGFX_VIDEO_ENCODE_FORCE_KEYFRAME
                } else {
                    0
                },
                settings_size: settings.map_or(0, |s| size_of_val(&s) as u32),
            }
            .as_bytes()
            .to_vec();
            if let Some(settings) = settings {
                body.extend_from_slice(settings.as_bytes());
            }
            body
        }
        _ => unreachable!("{tag:#06x} is no video op"),
    }
}

/// The body of a well-formed compute op `tag` over `setup`'s objects ([`seeded_op`]): the compute
/// pipeline set; buffers 2 and 3, or nil, bound at offsets in them, with strides, and offsets
/// moved; textures 4 and 5 and the `Managed` one bound, the sampler, with LOD clamps, and the
/// function table; threadgroup memory, a stage-in region, given or read from buffer 2 or 3, and an
/// imageblock size; dispatches of up to 8 by 8 by 8 threadgroups of up to 4 by 4 by 4 threads,
/// given or read from buffer 2 or 3; buffers, textures and the compute indirect command buffer used
/// or behind a barrier, and the three heaps used; a barrier of a scope; the fence updated or waited
/// for; a range of the compute indirect command buffer's commands carried out, given or read from
/// buffer 2 or 3; predication's starts, of a word of buffer 2 or 3 where they read one; and the
/// compressed textures' flush.
fn seeded_compute(rng: &mut Rng, tag: u16) -> Vec<u8> {
    use reims_vgpu_graphics::ops::compute::*;
    let buffer = |rng: &mut Rng| -> u64 { if rng.one_in(2) { 2 } else { 3 } };
    let texture = |rng: &mut Rng| -> u64 {
        match rng.below(3) {
            0 => 4,
            1 => 5,
            _ => MANAGED_TEXTURE,
        }
    };
    // An offset in a buffer, in words, that `bytes` fit after.
    let offset = |rng: &mut Rng, bytes: u64| 4 * rng.below((BUFFER_LEN - bytes) / 4 + 1);
    // A slot of the kernel's, and a run of one to four of them.
    let index = |rng: &mut Rng| rng.below(8);
    let slots = |rng: &mut Rng| (rng.below(8), 1 + rng.below(4));
    // A threadgroup's threads.
    let threads = |rng: &mut Rng| [1 + rng.below(4), 1 + rng.below(4), 1 + rng.below(4)];
    // A resource of each kind, or nil.
    let resource = |rng: &mut Rng| {
        let (kind, obj_id) = match rng.below(4) {
            0 => (RGFX_RESOURCE_KIND_BUFFER, buffer(rng)),
            1 => (RGFX_RESOURCE_KIND_TEXTURE, texture(rng)),
            2 => (RGFX_RESOURCE_KIND_ICB, COMPUTE_ICB),
            _ => (RGFX_RESOURCE_KIND_NONE, 0),
        };
        RgfxComputeResourceRef {
            kind,
            reserved_04: 0,
            obj_id,
        }
    };
    /// An op's head, then `n` records of `record`'s.
    fn records(head: &[u8], n: u64, mut record: impl FnMut() -> Vec<u8>) -> Vec<u8> {
        let mut body = head.to_vec();
        for _ in 0..n {
            body.extend(record());
        }
        body
    }
    match tag {
        RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE => RgfxComputeOpSetComputePipelineState {
            pipeline_obj_id: PIPELINE,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_SET_BUFFER_OFFSET => RgfxComputeOpSetBufferOffset {
            offset: offset(rng, 4),
            index: index(rng),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_SET_BUFFER_OFFSET_ATTRIBUTE_STRIDE => {
            RgfxComputeOpSetBufferOffsetAttributeStride {
                offset: offset(rng, 4),
                stride: 4 * (1 + rng.below(16)),
                index: index(rng),
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_COMPUTE_SET_BUFFERS => {
            let (location, length) = slots(rng);
            let head = RgfxComputeOpSetBuffers { location, length };
            records(head.as_bytes(), length, || {
                RgfxComputeBufferBinding {
                    buffer_obj_id: if rng.one_in(8) { 0 } else { buffer(rng) },
                    offset: offset(rng, 4),
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_COMPUTE_SET_BUFFERS_ATTRIBUTE_STRIDES => {
            let (location, length) = slots(rng);
            let head = RgfxComputeOpSetBuffersAttributeStrides { location, length };
            records(head.as_bytes(), length, || {
                RgfxComputeBufferStrideBinding {
                    buffer_obj_id: if rng.one_in(8) { 0 } else { buffer(rng) },
                    offset: offset(rng, 4),
                    stride: 4 * (1 + rng.below(16)),
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_COMPUTE_SET_TEXTURE => RgfxComputeOpSetTexture {
            texture_obj_id: texture(rng),
            index: index(rng),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_SET_TEXTURES => {
            let (location, length) = slots(rng);
            let head = RgfxComputeOpSetTextures { location, length };
            records(head.as_bytes(), length, || {
                texture(rng).to_le_bytes().to_vec()
            })
        }
        RGFX_OP_COMPUTE_SET_SAMPLER_STATES => {
            let (location, length) = slots(rng);
            let head = RgfxComputeOpSetSamplerStates { location, length };
            records(head.as_bytes(), length, || SAMPLER.to_le_bytes().to_vec())
        }
        RGFX_OP_COMPUTE_SET_SAMPLER_STATES_LOD_CLAMPS => {
            let (location, length) = slots(rng);
            let head = RgfxComputeOpSetSamplerStatesLodClamps { location, length };
            records(head.as_bytes(), length, || {
                let min = rng.below(4) as f32;
                RgfxComputeSamplerLodBinding {
                    sampler_obj_id: SAMPLER,
                    lod_min_clamp_bits: min.to_bits(),
                    lod_max_clamp_bits: (min + rng.below(13) as f32).to_bits(),
                }
                .as_bytes()
                .to_vec()
            })
        }
        RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH => RgfxComputeOpSetThreadgroupMemoryLength {
            length: 16 * (1 + rng.below(64)),
            index: rng.below(4),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_SET_STAGE_IN_REGION => RgfxComputeOpSetStageInRegion {
            origin_x: rng.below(64),
            origin_y: rng.below(64),
            origin_z: 0,
            width: 1 + rng.below(64),
            height: 1 + rng.below(64),
            depth: 1,
        }
        .as_bytes()
        .to_vec(),
        // `MTLStageInRegionIndirectArguments`: six words.
        RGFX_OP_COMPUTE_SET_STAGE_IN_REGION_INDIRECT => RgfxComputeOpSetStageInRegionIndirect {
            indirect_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 24),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH => {
            let side = [1, 8, 16, 32][rng.below(4) as usize];
            RgfxComputeOpSetImageblockWidth {
                width: side,
                height: side,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS => {
            let [threads_width, threads_height, threads_depth] = threads(rng);
            RgfxComputeOpDispatchThreadgroups {
                threadgroups_width: 1 + rng.below(8),
                threadgroups_height: 1 + rng.below(8),
                threadgroups_depth: 1 + rng.below(8),
                threads_width,
                threads_height,
                threads_depth,
            }
            .as_bytes()
            .to_vec()
        }
        // `MTLDispatchThreadgroupsIndirectArguments`: three words.
        RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT => {
            let [threads_width, threads_height, threads_depth] = threads(rng);
            RgfxComputeOpDispatchThreadgroupsIndirect {
                indirect_buffer_obj_id: buffer(rng),
                indirect_buffer_offset: offset(rng, 12),
                threads_width,
                threads_height,
                threads_depth,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_COMPUTE_DISPATCH_THREADS => {
            let [threads_width, threads_height, threads_depth] = threads(rng);
            RgfxComputeOpDispatchThreads {
                grid_width: 1 + rng.below(64),
                grid_height: 1 + rng.below(64),
                grid_depth: 1 + rng.below(4),
                threads_width,
                threads_height,
                threads_depth,
            }
            .as_bytes()
            .to_vec()
        }
        // `MTLDispatchThreadsIndirectArguments`: three words of grid, then three of threadgroup.
        RGFX_OP_COMPUTE_DISPATCH_THREADS_INDIRECT => RgfxComputeOpDispatchThreadsIndirect {
            indirect_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 24),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_USE_RESOURCES => {
            let count = 1 + rng.below(4);
            // `MTLResourceUsageRead`, `Write` or both.
            let head = RgfxComputeOpUseResources {
                count,
                usage: 1 + rng.below(3),
            };
            records(head.as_bytes(), count, || resource(rng).as_bytes().to_vec())
        }
        RGFX_OP_COMPUTE_USE_HEAPS => {
            let count = 1 + rng.below(3);
            let head = RgfxComputeOpUseHeaps { count };
            records(head.as_bytes(), count, || {
                let heap = [HEAP, PAGES_HEAP, MEMORY_HEAP][rng.below(3) as usize];
                heap.to_le_bytes().to_vec()
            })
        }
        RGFX_OP_COMPUTE_MEMORY_BARRIER_RESOURCES => {
            let count = 1 + rng.below(4);
            let head = RgfxComputeOpMemoryBarrierResources { count };
            records(head.as_bytes(), count, || resource(rng).as_bytes().to_vec())
        }
        // `MTLBarrierScopeBuffers`, `Textures` or both.
        RGFX_OP_COMPUTE_MEMORY_BARRIER_SCOPE => (1 + rng.below(3)).to_le_bytes().to_vec(),
        RGFX_OP_COMPUTE_UPDATE_FENCE | RGFX_OP_COMPUTE_WAIT_FOR_FENCE => {
            FENCE.to_le_bytes().to_vec()
        }
        // `MTLIndirectCommandBufferExecutionRange`: two 32-bit words.
        RGFX_OP_COMPUTE_EXECUTE_COMMANDS_INDIRECT => RgfxComputeOpExecuteCommandsIndirect {
            indirect_commandbuffer_obj_id: COMPUTE_ICB,
            indirect_range_buffer_obj_id: buffer(rng),
            indirect_buffer_offset: offset(rng, 8),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER => {
            let location = rng.below(ICB_COMMANDS);
            RgfxComputeOpExecuteCommandsInBuffer {
                indirect_command_buffer_obj_id: COMPUTE_ICB,
                location,
                length: 1 + rng.below(ICB_COMMANDS - location),
            }
            .as_bytes()
            .to_vec()
        }
        // The two starts' bodies are alike: a 32-bit word of a buffer, compared with a value by
        // an `MTLCompareFunction`.
        RGFX_OP_COMPUTE_ENCODE_START_IF | RGFX_OP_COMPUTE_ENCODE_START_WHILE => {
            RgfxComputeOpEncodeStartIf {
                buffer_obj_id: buffer(rng),
                offset: offset(rng, 4),
                comparison: rng.below(8),
                reference_value: rng.next() as u32,
                reserved_1c: 0,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_COMPUTE_ENCODE_START_ELSE
        | RGFX_OP_COMPUTE_ENCODE_START_DO_WHILE
        | RGFX_OP_COMPUTE_COMPRESSED_TEXTURE_REINTERPRETATION_FLUSH => Vec::new(),
        RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLE => RgfxComputeOpSetVisibleFunctionTable {
            table_obj_id: TABLE,
            index: index(rng),
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_COMPUTE_SET_VISIBLE_FUNCTION_TABLES => {
            let (location, length) = slots(rng);
            let head = RgfxComputeOpSetVisibleFunctionTables { location, length };
            records(head.as_bytes(), length, || TABLE.to_le_bytes().to_vec())
        }
        _ => unreachable!("{tag:#06x} is no compute op"),
    }
}

/// The body of a well-formed blit op `tag` over `setup`'s objects ([`seeded_op`]): copies between
/// buffers 2 and 3, between them and textures 4 and 5, and between the textures, within their bytes
/// and texels; a copy, an optimization and a reset of a range of an indirect command buffer's
/// commands; fills of a buffer's range and of a texture's region, with bytes or a colour; a
/// texture's mipmaps, invalidations and optimizations, whole or of its one slice and level;
/// synchronizations of the `Managed` buffer and texture, of buffer 2, texture 4, the compute
/// indirect command buffer or nil; and the fence updated or waited for.
fn seeded_blit(rng: &mut Rng, tag: u16) -> Vec<u8> {
    use reims_vgpu_graphics::ops::blit::*;
    let buffer = |rng: &mut Rng| -> u64 { if rng.one_in(2) { 2 } else { 3 } };
    let texture = |rng: &mut Rng| -> u64 { if rng.one_in(2) { 4 } else { 5 } };
    // A region of up to 64 by 64 texels in a texture: its origin and size.
    let region = |rng: &mut Rng| {
        let (w, h) = (1 + rng.below(64), 1 + rng.below(64));
        let (x, y) = (
            rng.below(TEXTURE_SIDE - w + 1),
            rng.below(TEXTURE_SIDE - h + 1),
        );
        (x, y, w, h)
    };
    // An offset in a buffer, in words, that `bytes` fit after.
    let offset = |rng: &mut Rng, bytes: u64| 4 * rng.below((BUFFER_LEN - bytes) / 4 + 1);
    // A range of an indirect command buffer's commands, of either kind.
    let commands = |rng: &mut Rng| {
        let icb = if rng.one_in(2) {
            COMPUTE_ICB
        } else {
            RENDER_ICB
        };
        let at = rng.below(ICB_COMMANDS);
        (icb, at, 1 + rng.below(ICB_COMMANDS - at))
    };
    match tag {
        RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER => {
            let size = 4 * (1 + rng.below(0x1000));
            let source_buffer_obj_id = buffer(rng);
            RgfxBlitOpCopyBufferToBuffer {
                source_buffer_obj_id,
                destination_buffer_obj_id: 5 - source_buffer_obj_id,
                source_offset: offset(rng, size),
                destination_offset: offset(rng, size),
                size,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE | RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE_OPTIONS => {
            let (x, y, w, h) = region(rng);
            let m = RgfxBlitOpCopyBufferToTextureOptions {
                source_buffer_obj_id: buffer(rng),
                destination_texture_obj_id: texture(rng),
                source_offset: offset(rng, 4 * w * h),
                source_bytes_per_row: 4 * w,
                source_bytes_per_image: 4 * w * h,
                source_size_width: w,
                source_size_height: h,
                source_size_depth: 1,
                destination_origin_x: x,
                destination_origin_y: y,
                ..RgfxBlitOpCopyBufferToTextureOptions::default()
            };
            let mut body = m.as_bytes().to_vec();
            if tag == RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE {
                body.truncate(size_of::<RgfxBlitOpCopyBufferToTexture>());
            }
            body
        }
        RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER | RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER_OPTIONS => {
            let (x, y, w, h) = region(rng);
            let m = RgfxBlitOpCopyTextureToBufferOptions {
                source_texture_obj_id: texture(rng),
                destination_buffer_obj_id: buffer(rng),
                source_origin_x: x,
                source_origin_y: y,
                source_size_width: w,
                source_size_height: h,
                source_size_depth: 1,
                destination_offset: offset(rng, 4 * w * h),
                destination_bytes_per_row: 4 * w,
                destination_bytes_per_image: 4 * w * h,
                ..RgfxBlitOpCopyTextureToBufferOptions::default()
            };
            let mut body = m.as_bytes().to_vec();
            if tag == RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER {
                body.truncate(size_of::<RgfxBlitOpCopyTextureToBuffer>());
            }
            body
        }
        RGFX_OP_BLIT_COPY_TEXTURE_REGION | RGFX_OP_BLIT_COPY_TEXTURE_REGION_OPTIONS => {
            let (x, y, w, h) = region(rng);
            let source_texture_obj_id = texture(rng);
            let m = RgfxBlitOpCopyTextureRegionOptions {
                source_texture_obj_id,
                destination_texture_obj_id: 9 - source_texture_obj_id,
                source_origin_x: x,
                source_origin_y: y,
                source_size_width: w,
                source_size_height: h,
                source_size_depth: 1,
                destination_origin_x: rng.below(TEXTURE_SIDE - w + 1),
                destination_origin_y: rng.below(TEXTURE_SIDE - h + 1),
                ..RgfxBlitOpCopyTextureRegionOptions::default()
            };
            let mut body = m.as_bytes().to_vec();
            if tag == RGFX_OP_BLIT_COPY_TEXTURE_REGION {
                body.truncate(size_of::<RgfxBlitOpCopyTextureRegion>());
            }
            body
        }
        RGFX_OP_BLIT_COPY_TEXTURE_SLICES => {
            let source_texture_obj_id = texture(rng);
            RgfxBlitOpCopyTextureSlices {
                source_texture_obj_id,
                destination_texture_obj_id: 9 - source_texture_obj_id,
                slice_count: 1,
                level_count: 1,
                ..RgfxBlitOpCopyTextureSlices::default()
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_BLIT_COPY_INDIRECT_COMMAND_BUFFER => {
            let (icb, at, n) = commands(rng);
            RgfxBlitOpCopyIndirectCommandBuffer {
                source_obj_id: icb,
                destination_obj_id: icb,
                source_range_location: at,
                source_range_length: n,
                destination_index: rng.below(ICB_COMMANDS - n + 1),
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_BLIT_OPTIMIZE_INDIRECT_COMMAND_BUFFER | RGFX_OP_BLIT_RESET_COMMANDS_IN_BUFFER => {
            let (icb_obj_id, range_location, range_length) = commands(rng);
            // The two ops' bodies are alike.
            RgfxBlitOpResetCommandsInBuffer {
                icb_obj_id,
                range_location,
                range_length,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_BLIT_FILL_BUFFER | RGFX_OP_BLIT_FILL_BUFFER_PATTERN4 => {
            let range_length = 4 * (1 + rng.below(0x1000));
            let m = RgfxBlitOpFillBufferPattern4 {
                buffer_obj_id: buffer(rng),
                range_location: offset(rng, range_length),
                range_length,
                pattern: rng.next() as u32,
                reserved_1c: 0,
            };
            let mut body = m.as_bytes().to_vec();
            if tag == RGFX_OP_BLIT_FILL_BUFFER {
                // FILL_BUFFER's one byte where PATTERN4's word lies, and its reserved bytes 0.
                body[25..].fill(0);
            }
            body
        }
        RGFX_OP_BLIT_FILL_TEXTURE => {
            let (x, y, w, h) = region(rng);
            let mut body = RgfxBlitOpFillTexture {
                texture_obj_id: texture(rng),
                region_origin_x: x,
                region_origin_y: y,
                region_size_width: w,
                region_size_height: h,
                region_size_depth: 1,
                // One BGRA8 texel's bytes.
                length: 4,
                ..RgfxBlitOpFillTexture::default()
            }
            .as_bytes()
            .to_vec();
            body.extend_from_slice(&(rng.next() as u32).to_le_bytes());
            body
        }
        RGFX_OP_BLIT_FILL_TEXTURE_COLOR => {
            let (x, y, w, h) = region(rng);
            let channel = |rng: &mut Rng| (rng.below(256) as f64 / 255.0).to_bits();
            RgfxBlitOpFillTextureColor {
                texture_obj_id: texture(rng),
                region_origin_x: x,
                region_origin_y: y,
                region_size_width: w,
                region_size_height: h,
                region_size_depth: 1,
                color_bits: [channel(rng), channel(rng), channel(rng), channel(rng)],
                pixel_format: 80, // BGRA8Unorm
                ..RgfxBlitOpFillTextureColor::default()
            }
            .as_bytes()
            .to_vec()
        }
        // A texture whole, as each of these ops' bodies starts.
        RGFX_OP_BLIT_GENERATE_MIPMAPS
        | RGFX_OP_BLIT_INVALIDATE_COMPRESSED_TEXTURE
        | RGFX_OP_BLIT_OPTIMIZE_FOR_CPU
        | RGFX_OP_BLIT_OPTIMIZE_FOR_GPU => texture(rng).to_le_bytes().to_vec(),
        // Its one slice and level, as these ops' bodies continue.
        RGFX_OP_BLIT_INVALIDATE_COMPRESSED_TEXTURE_SLICE
        | RGFX_OP_BLIT_OPTIMIZE_FOR_CPU_SLICE
        | RGFX_OP_BLIT_OPTIMIZE_FOR_GPU_SLICE => RgfxBlitOpOptimizeForGpuSlice {
            texture_obj_id: texture(rng),
            slice: 0,
            level: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE => {
            let (resource_kind, resource_obj_id) = match rng.below(6) {
                0 => (RGFX_BLIT_RESOURCE_NIL, 0),
                1 => (RGFX_BLIT_RESOURCE_BUFFER, MANAGED_BUFFER),
                2 => (RGFX_BLIT_RESOURCE_BUFFER, 2),
                3 => (RGFX_BLIT_RESOURCE_TEXTURE, MANAGED_TEXTURE),
                4 => (RGFX_BLIT_RESOURCE_TEXTURE, 4),
                _ => (RGFX_BLIT_RESOURCE_ICB, COMPUTE_ICB),
            };
            RgfxBlitOpSynchronizeResource {
                resource_obj_id,
                resource_kind,
                reserved_0c: 0,
            }
            .as_bytes()
            .to_vec()
        }
        RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE => RgfxBlitOpSynchronizeTexture {
            texture_obj_id: if rng.one_in(2) { MANAGED_TEXTURE } else { 4 },
            slice: 0,
            level: 0,
        }
        .as_bytes()
        .to_vec(),
        RGFX_OP_BLIT_UPDATE_FENCE | RGFX_OP_BLIT_WAIT_FOR_FENCE => FENCE.to_le_bytes().to_vec(),
        _ => unreachable!("{tag:#06x} is no blit op"),
    }
}

/// A stream the decoder carries out whole: an encoder of one of [`SEEDED_GROUPS`] (a render pass
/// over texture 4 whose visibility results go to buffer 3, a compute or a blit pass) holding one
/// to eight of its ops, each well-formed ([`seeded_op`]), every op's `len` its own; a render or a
/// compute pass sets its pipeline first, as the guest's do before they draw or dispatch. One in
/// two streams starts with an `UPLOADS_WRITTEN` ([`seeded_uploads`]), before its encoder, as the
/// bundle puts it.
fn seeded_stream(rng: &mut Rng) -> Vec<u8> {
    // A group as often as it has ops, so each op is seeded in about as many streams as any
    // other; a video op five times as often, as its stream holds it alone, where another
    // group's holds four and a half of its ops on average.
    let tags: Vec<u16> = (SEEDED_GROUPS.into_iter().flat_map(seeded_tags))
        .flat_map(|tag| std::iter::repeat_n(tag, if tag >> 12 == 4 { 5 } else { 1 }))
        .collect();
    let drawn = tags[rng.below(tags.len() as u64) as usize];
    seeded_stream_of(rng, drawn, false)
}

/// [`seeded_stream`]'s stream for op `drawn` of [`SEEDED_GROUPS`]: an encoder of its group, a
/// video one of its codec and direction. Where `holds`, it starts with an `UPLOADS_WRITTEN`, and
/// past the pipeline's op holds `drawn` alone.
fn seeded_stream_of(rng: &mut Rng, drawn: u16, holds: bool) -> Vec<u8> {
    use reims_vgpu_graphics::ops::compute::RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE;
    use reims_vgpu_graphics::ops::render::RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE;
    let exact = |tag: u16, mut body: Vec<u8>| {
        body.resize(body.len().next_multiple_of(8), 0);
        let len = (size_of::<RgfxOpHeader>() + body.len()) as u32;
        let mut v = RgfxOpHeader { tag, flags: 0, len }.as_bytes().to_vec();
        v.extend_from_slice(&body);
        v
    };
    let group = drawn >> 12;
    let (begin, body, first) = match group {
        1 => {
            let mut pass = render_pass();
            let flags = RgfxRenderPassDesc::read_from_prefix(&pass).unwrap().0.flags;
            let flags = flags | RGFX_PASS_FLAG_VISIBILITY_RESULT;
            pass[4..8].copy_from_slice(&flags.to_le_bytes());
            let results = RgfxRenderPassVisibility {
                buffer_obj_id: 3,
                ..RgfxRenderPassVisibility::default()
            };
            pass.extend_from_slice(results.as_bytes());
            let first = Some(RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE);
            (RGFX_OP_ENCODER_BEGIN_RENDER, pass, first)
        }
        2 => {
            let first = Some(RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE);
            (RGFX_OP_ENCODER_BEGIN_COMPUTE, Vec::new(), first)
        }
        3 => (RGFX_OP_ENCODER_BEGIN_BLIT, Vec::new(), None),
        // The session of the drawn op's codec and direction, in the order of the op tags'.
        _ => {
            let session_obj_id = VIDEO_SESSIONS[usize::from(drawn & 3)].0;
            let pass = RgfxOpVideoPass { session_obj_id };
            (RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes().to_vec(), None)
        }
    };
    let mut ops = Vec::new();
    if holds || rng.one_in(2) {
        ops.extend(exact(RGFX_OP_UPLOADS_WRITTEN, seeded_uploads(rng)));
    }
    ops.extend(exact(begin, body));
    if let Some(tag) = first {
        ops.extend(exact(tag, seeded_op(rng, tag)));
    }
    if holds {
        ops.extend(exact(drawn, seeded_op(rng, drawn)));
    }
    // A video encoder's ops are all of its session's codec and direction: the drawn op's.
    let tags = if group == 4 {
        vec![drawn]
    } else {
        seeded_tags(group)
    };
    let more = if holds { 0 } else { 1 + rng.below(8) };
    for _ in 0..more {
        let tag = tags[rng.below(tags.len() as u64) as usize];
        let body = seeded_op(rng, tag);
        ops.extend(exact(tag, body));
    }
    ops.extend(exact(RGFX_OP_ENCODER_END, Vec::new()));
    ops
}

/// The body of a well-formed `UPLOADS_WRITTEN`: one or two records of the bytes the buffer's
/// encoders put in the `Managed` buffer from its start, none to all of them.
fn seeded_uploads(rng: &mut Rng) -> Vec<u8> {
    (0..1 + rng.below(2))
        .flat_map(|_| {
            let written = RgfxUploadWritten {
                buffer_obj_id: MANAGED_BUFFER,
                length: rng.below(MANAGED_BUFFER_SIZE + 1),
            };
            written.as_bytes().to_vec()
        })
        .collect()
}

/// A fuzzed op stream. Half of them start with the guest's times of fuzzed stamps
/// (`GUEST_TIMES`), as the bundle puts them first. Most streams open
/// one encoder as the bundle does (a render pass over texture 4, a compute or a blit pass), then
/// carry fuzzed ops of its group, then end it; the rest are fuzzed ops of any group, framing ops
/// among them. No stream waits for an event or uses an IOSurface's device cache, so each buffer
/// the decoder carries out completes at its commit.
fn op_stream(rng: &mut Rng) -> Vec<u8> {
    if rng.one_in(4) {
        return seeded_stream(rng);
    }
    let mut ops = Vec::new();
    if rng.one_in(2) {
        let times = words(rng, 3);
        ops.extend(op(rng, RGFX_OP_GUEST_TIMES, &times));
    }
    let fuzzed = |rng: &mut Rng, group: u16, ops: &mut Vec<u8>| {
        // One in four of a seeded group's ops well-formed among the fuzzed ones.
        if SEEDED_GROUPS.contains(&group) && rng.one_in(4) {
            let tags = seeded_tags(group);
            let tag = tags[rng.below(tags.len() as u64) as usize];
            let body = seeded_op(rng, tag);
            ops.extend(op(rng, tag, &body));
            return;
        }
        let mut tag = tag_of(rng, group);
        // Framing's event, surface and order ops wait or fill, so a buffer that holds one need
        // not complete at its commit: none here.
        if matches!(
            tag,
            RGFX_OP_SIGNAL_EVENT
                | RGFX_OP_WAIT_EVENT
                | RGFX_OP_SURFACE_USE
                | RGFX_OP_SURFACE_ORDER
                | RGFX_OP_COMMIT_ORDER
        ) {
            tag = RGFX_OP_SUBMITTED;
        }
        let n = match rng.below(4) {
            0 => rng.below(3),
            _ => rng.below(24),
        } as usize;
        let body = words(rng, n);
        ops.extend(op(rng, tag, &body));
    };
    if rng.one_in(4) {
        for _ in 0..rng.below(24) {
            let group = rng.below(5) as u16;
            fuzzed(rng, group, &mut ops);
        }
    } else {
        let group = 1 + rng.below(3) as u16;
        let (begin, body) = match group {
            1 => (RGFX_OP_ENCODER_BEGIN_RENDER, render_pass()),
            2 => (RGFX_OP_ENCODER_BEGIN_COMPUTE, Vec::new()),
            _ => (RGFX_OP_ENCODER_BEGIN_BLIT, Vec::new()),
        };
        ops.extend(op(rng, begin, &body));
        for _ in 0..1 + rng.below(16) {
            fuzzed(rng, group, &mut ops);
        }
        if !rng.one_in(16) {
            ops.extend(op(rng, RGFX_OP_ENCODER_END, &[]));
        }
    }
    ops
}

/// The tags of the ops `ops` frames, as the decoder's walk reads them (each op's `len` whole
/// words, its header's at least, within the stream), or `None` where the framing breaks.
fn framed_tags(mut ops: &[u8]) -> Option<Vec<u16>> {
    let mut tags = Vec::new();
    while !ops.is_empty() {
        let head = ops.get(..8)?;
        let tag = u16::from_le_bytes([head[0], head[1]]);
        let len = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
        if len < 8 || !len.is_multiple_of(8) || len > ops.len() {
            return None;
        }
        tags.push(tag);
        ops = &ops[len..];
    }
    Some(tags)
}

/// A `COMMAND_BUFFER` on queue 1 (one in sixteen another queue) of command buffer `cb_obj_id`,
/// carrying `ops`; its `op_bytes` theirs, one in sixteen another.
fn command_buffer(rng: &mut Rng, cb_obj_id: u64, ops: &[u8]) -> Vec<u8> {
    command_buffer_on(rng, 1, 0, cb_obj_id, ops)
}

/// [`command_buffer`] on queue `queue` (one in sixteen another), at `seqno` on its ring.
fn command_buffer_on(rng: &mut Rng, queue: u64, seqno: u64, cb_obj_id: u64, ops: &[u8]) -> Vec<u8> {
    let op_bytes = if rng.one_in(16) {
        word(rng)
    } else {
        ops.len() as u64
    };
    let queue = if rng.one_in(16) { word(rng) } else { queue };
    command_buffer_as(queue, seqno, cb_obj_id, op_bytes, ops)
}

/// A `COMMAND_BUFFER` on queue `queue_obj_id`, at `seqno` on its ring, of command buffer
/// `cb_obj_id`, its `op_bytes` given, carrying `ops`.
fn command_buffer_as(
    queue_obj_id: u64,
    seqno: u64,
    cb_obj_id: u64,
    op_bytes: u64,
    ops: &[u8],
) -> Vec<u8> {
    let m = RgfxCommandBuffer {
        header: RgfxMsgHeader {
            seqno,
            ..header(
                RGFX_CMD_COMMAND_BUFFER,
                RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len(),
            )
        },
        queue_obj_id,
        cb_obj_id,
        op_bytes,
    };
    let mut bytes = m.as_bytes().to_vec();
    bytes.extend_from_slice(ops);
    bytes
}

/// The run's seed and case count, and the one case to replay, from the environment.
fn run(name: &str, default_cases: u64) -> (u64, std::ops::Range<u64>) {
    let var = |key: &str| {
        std::env::var(key).ok().map(|v| {
            let v = v.trim();
            match v.strip_prefix("0x") {
                Some(hex) => u64::from_str_radix(hex, 16),
                None => v.parse(),
            }
            .unwrap_or_else(|_| panic!("{key}={v} is not a number"))
        })
    };
    let seed = var("RGFX_FUZZ_SEED").unwrap_or(0x5247_4658);
    let cases = var("RGFX_FUZZ_CASES").unwrap_or(default_cases);
    let seed = name.bytes().fold(seed, |s, b| mix(s ^ u64::from(b)));
    match var("RGFX_FUZZ_INDEX") {
        Some(i) => (seed, i..i + 1),
        None => (seed, 0..cases),
    }
}

/// The input being decoded, printed where the decode panics: the test's thread unwinds through
/// it, and the panic's own message and backtrace follow.
struct Input<'m> {
    case: u64,
    case_seed: u64,
    what: &'static str,
    index: u64,
    bytes: &'m [u8],
}

impl Drop for Input<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!(
                "decoding case {} (RGFX_FUZZ_SEED's mix {:#x}), {} {}, panicked: {}",
                self.case,
                self.case_seed,
                self.what,
                self.index,
                hex(self.bytes)
            );
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Every message a context sends the decoder, in sequences of up to 48 over its objects, its guest
/// pages, its IOSurface and its block of the pool, half of them mutated from those it carried out
/// before and one in four of the rest a well-formed message of a type random bytes rarely carry
/// out ([`seeded`]), carried out as ring 0 carries it out ([`carry_out`]), is answered with a
/// result: none panics. Each type the fuzz picks is reached, and each seeded type is carried out.
#[test]
fn no_message_a_context_sends_ends_the_host() {
    let (seed, cases) = run("messages", 384);
    let mut outcomes = Outcomes::default();
    let pool = FuzzPool::new();
    for case in cases.clone() {
        let case_seed = mix(seed ^ case);
        let mut rng = Rng(case_seed);
        let (p, mut dec, _, made) = setup_over(Some(&pool));
        let device = p.device();
        // The case's messages the decoder carried out, which later ones are mutated from.
        let mut taken: Vec<Vec<u8>> = Vec::new();
        for i in 0..1 + rng.below(48) {
            let m = if !taken.is_empty() && rng.one_in(2) {
                let from = rng.below(taken.len() as u64) as usize;
                mutated(&mut rng, &taken[from])
            } else if rng.one_in(4) {
                seeded(&mut rng, &made)
            } else {
                message(&mut rng)
            };
            let input = Input {
                case,
                case_seed,
                what: "message",
                index: i,
                bytes: &m,
            };
            let outcome = refusing(|| carry_out(&mut dec, &device, &m));
            drop(input);
            outcomes.add(u32::from_le_bytes(m[..4].try_into().unwrap()), &outcome);
            if matches!(outcome, Ok(Ok(()))) && m.len() >= size_of::<RgfxMsgHeader>() + 8 {
                taken.push(m);
            }
        }
        // What lies over the context's block of the pool goes with the decoder, before the block.
        drop(dec);
        pool.give_back();
    }
    outcomes.print("messages");
    // The generator reaches every type it picks.
    if cases.end - cases.start > 100 {
        let unreached: Vec<String> = (fuzzed_types().iter())
            .filter(|t| !outcomes.0.contains_key(t))
            .map(|t| format!("{t:#x}"))
            .collect();
        assert!(
            unreached.is_empty(),
            "types the messages never took: {unreached:?}"
        );
        // And carries out each type it seeds.
        let unmade: Vec<String> = (SEEDED.iter())
            .filter(|t| outcomes.0.get(t).is_none_or(|[done, _, _]| *done == 0))
            .map(|t| format!("{t:#x}"))
            .collect();
        assert!(
            unmade.is_empty(),
            "seeded types the messages never carried out: {unmade:?}"
        );
    }
}

/// How many fuzzed inputs of each type were carried out, refused and faulted, printed with the
/// run's output (`--no-capture`), so a generator that stops reaching the decoder's work shows.
#[derive(Default)]
struct Outcomes(std::collections::BTreeMap<u32, [u64; 3]>);

impl Outcomes {
    fn add<E>(
        &mut self,
        r#type: u32,
        outcome: &reims_vgpu_vulkan::core::raise::RaiseResult<Result<(), E>>,
    ) {
        let r#type = if (0x200..0x400).contains(&r#type) {
            r#type
        } else {
            0
        };
        let at = match outcome {
            Ok(Ok(())) => 0,
            Ok(Err(_)) => 1,
            Err(_) => 2,
        };
        self.0.entry(r#type).or_default()[at] += 1;
    }

    fn print(&self, what: &str) {
        let line: Vec<String> = self
            .0
            .iter()
            .map(|(t, [done, refused, faulted])| format!("{t:#x} {done}/{refused}/{faulted}"))
            .collect();
        eprintln!(
            "{what}, by type (carried out/refused/faulted): {}",
            line.join(", ")
        );
    }
}

/// The command buffer target's cases where the run sets none.
const COMMAND_BUFFER_CASES: u64 = 768;

/// Every command buffer a context sends is answered with a result, none panicking: one carried
/// out gets exactly one completion from the decoder, and one not carried out none, which the
/// device then posts; a stream holding an op no group decodes is not carried out; and each op the
/// streams seed is carried out, in a stream of its group as the guest sends it; and a
/// `SCHEDULED_ASK` behind a buffer, of it or of none, at any seqno, ends nothing and completes no
/// buffer
#[test]
fn no_command_buffer_ends_the_host_or_goes_unanswered() {
    let (seed, cases) = run("command buffers", COMMAND_BUFFER_CASES);
    // Each seeded op, at any seed and any number of cases: in a stream of its group that holds it
    // and an `UPLOADS_WRITTEN` ([`seeded_stream_of`]), the one buffer of a setup of its own, its
    // message as the guest sends it.
    let mut rng = Rng(mix(!seed));
    for tag in SEEDED_GROUPS.into_iter().flat_map(seeded_tags) {
        let (p, mut dec, seen) = setup();
        let device = p.device();
        let ops = seeded_stream_of(&mut rng, tag, true);
        let m = command_buffer_as(1, 0, OBJECTS + 1, ops.len() as u64, &ops);
        let outcome = refusing(|| dec.decode(&device, &m));
        let completes = (seen.lock().iter())
            .filter(|&&(kind, cb)| kind == "complete" && cb == OBJECTS + 1)
            .count();
        let name = (named_tags().iter())
            .find(|&&(t, _)| t == tag)
            .map_or("", |&(_, name)| name);
        assert!(
            matches!(outcome, Ok(Ok(()))) && completes == 1,
            "the seeded op {tag:#06x} ({name}), in a stream of its group, was decoded {outcome:?} \
             and completed {completes} times (RGFX_FUZZ_SEED's mix {seed:#x}): {}",
            hex(&m)
        );
    }
    let mut carried = 0;
    let mut outcomes = Outcomes::default();
    // By op tag: the ops in buffers carried out, and in every buffer whose stream frames.
    let mut ops_seen: std::collections::BTreeMap<u16, [u64; 2]> = Default::default();
    for case in cases.clone() {
        let case_seed = mix(seed ^ case);
        let mut rng = Rng(case_seed);
        let (p, mut dec, seen) = setup();
        let device = p.device();
        // The case's scheduled asks, of a generator of their own, so the buffers are as before.
        let mut asks = Rng(mix(!case_seed));
        for i in 0..1 + rng.below(4) {
            let cb_obj_id = OBJECTS + 1 + i;
            let ops = op_stream(&mut rng);
            let m = command_buffer(&mut rng, cb_obj_id, &ops);
            // The ops the decoder walks: all of the message's, which its `op_bytes` must count
            // (`a_command_buffer_s_op_bytes_are_its_message_s_ops`).
            let op_bytes = RgfxCommandBuffer::read_from_prefix(&m).unwrap().0.op_bytes;
            let walked = &m[RGFX_COMMAND_BUFFER_OPS_OFFSET as usize..];
            let counted = op_bytes == walked.len() as u64;
            let holds_unknown =
                framed_tags(walked).is_some_and(|tags| tags.into_iter().any(unknown));
            let what = || {
                format!(
                    "case {case} (RGFX_FUZZ_SEED's mix {case_seed:#x}), command buffer {i}: {}",
                    hex(&m)
                )
            };
            let input = Input {
                case,
                case_seed,
                what: "command buffer",
                index: i,
                bytes: &m,
            };
            let outcome = refusing(|| dec.decode(&device, &m));
            drop(input);
            let done = matches!(outcome, Ok(Ok(())));
            carried += u64::from(done);
            for tag in framed_tags(walked).unwrap_or_default() {
                let [in_done, in_all] = ops_seen.entry(tag).or_default();
                *in_done += u64::from(done);
                *in_all += 1;
            }
            outcomes.add(RGFX_CMD_COMMAND_BUFFER, &outcome);
            let mut answers: HashMap<&str, usize> = HashMap::new();
            for (kind, cb) in seen.lock().drain(..) {
                if cb == cb_obj_id {
                    *answers.entry(kind).or_default() += 1;
                }
            }
            let completes = answers.get("complete").copied().unwrap_or(0);
            assert_eq!(
                completes,
                usize::from(done),
                "{}: decoded {outcome:?}, completed {completes} times",
                what()
            );
            assert!(
                !(done && holds_unknown),
                "{}: carried out, though an op's tag is none a group decodes",
                what()
            );
            assert!(
                !(done && !counted),
                "{}: carried out, though its op_bytes are not its ops",
                what()
            );
            if let Ok(Err(e)) = &outcome {
                assert_ne!(*e, DecodeError::UnknownCommand, "{}", what());
            }
            // A thread's `SCHEDULED_ASK` behind the buffer, of it or of none, at any seqno, the
            // greatest among them: it ends nothing and completes no buffer
            // ([`GraphicsDecoder::ask_scheduled`]).
            if asks.one_in(2) {
                let seqno = match asks.below(3) {
                    0 => word(&mut asks),
                    1 => u64::MAX,
                    _ => 0,
                };
                let asked = if asks.one_in(2) {
                    cb_obj_id
                } else {
                    word(&mut asks)
                };
                let bytes = [seqno.to_le_bytes(), asked.to_le_bytes()].concat();
                let input = Input {
                    case,
                    case_seed,
                    what: "scheduled ask (seqno, buffer)",
                    index: i,
                    bytes: &bytes,
                };
                dec.ask_scheduled(1, seqno, asked);
                drop(input);
                let completes = (seen.lock().drain(..))
                    .filter(|&(kind, _)| kind == "complete")
                    .count();
                assert_eq!(
                    completes,
                    0,
                    "{}: a scheduled ask of {asked:#x} at {seqno:#x} completed {completes} buffers",
                    what()
                );
            }
        }
    }
    outcomes.print("command buffers");
    let counts: Vec<String> = (named_tags().iter())
        .map(|&(tag, _)| {
            let [in_done, in_all] = ops_seen.get(&tag).copied().unwrap_or_default();
            format!("{tag:#06x} {in_done}/{in_all}")
        })
        .collect();
    println!(
        "command buffers' ops, by tag (in buffers carried out/in all): {}",
        counts.join(", ")
    );
    // The generator reaches the walk's end often enough to check its answers.
    if cases.end - cases.start > 100 {
        assert!(
            carried > 0,
            "no command buffer of {} cases was carried out",
            cases.end
        );
    }
}

/// A `COMMAND_BUFFER` whose `op_bytes` is fewer than the ops its message carries is not carried
/// out: the bundle writes a buffer's message as its fixed part and its whole op stream, `op_bytes`
/// the stream's length (`RgfxEncoder::finish`), so a message that disagrees is not one the guest
/// made, and carrying out the ops its `op_bytes` covers drops the rest without a word, the buffer
/// answered completed. Found by `no_command_buffer_ends_the_host_or_goes_unanswered`: a buffer
/// whose `op_bytes` read 0 was carried out as an empty one and completed, its blit pass dropped.
#[test]
fn a_command_buffer_s_op_bytes_are_its_message_s_ops() {
    let (p, mut dec, seen) = setup();
    let device = p.device();
    let plain = |tag: u16| {
        RgfxOpHeader {
            tag,
            flags: 0,
            len: 8,
        }
        .as_bytes()
        .to_vec()
    };
    let mut ops = plain(RGFX_OP_ENCODER_BEGIN_BLIT);
    ops.extend(plain(RGFX_OP_ENCODER_END));
    for op_bytes in [0, 8] {
        let cb_obj_id = 20 + op_bytes;
        let mut m = RgfxCommandBuffer {
            header: header(
                RGFX_CMD_COMMAND_BUFFER,
                RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len(),
            ),
            queue_obj_id: 1,
            cb_obj_id,
            op_bytes,
        }
        .as_bytes()
        .to_vec();
        m.extend_from_slice(&ops);
        let outcome = refusing(|| dec.decode(&device, &m));
        assert!(
            !matches!(outcome, Ok(Ok(()))),
            "op_bytes {op_bytes} of {} bytes of ops: carried out",
            ops.len()
        );
        assert!(!seen.lock().contains(&("complete", cb_obj_id)));
    }
}

/// The doorbell target's objects beside `setup`'s: queue [`QUEUE_2`], and the IOSurface block at
/// [`CACHED_SURFACE`] with its device cache.
fn doorbell_setup(p: &FakePlatform, dec: &mut GraphicsDecoder<FakePlatform>) {
    let device = p.device();
    let queue = RgfxQueueCreate {
        header: header(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>()),
        obj_id: QUEUE_2,
        ..RgfxQueueCreate::default()
    };
    assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
    let page = p.vm().page_size();
    let runs = [RgfxPageRun {
        address: RAM + (RAM_PAGES - CACHED_SURFACE_PAGES) * page,
        length: CACHED_SURFACE_PAGES * page,
    }];
    let m = RgfxSurfacePages {
        header: header(RGFX_CMD_SURFACE_PAGES, size_of::<RgfxSurfacePages>()),
        context: CONTEXT,
        run_count: 1,
        block_offset: CACHED_SURFACE,
        block_size: PAGES_BLOCK_SIZE,
        runs_offset: CACHED_SURFACE,
        length: CACHED_SURFACE_PAGES * page,
    };
    let answer = dec.surface_pages(&device, &m, &runs, RGFX_SURFACE_PAGES_CACHED);
    assert_eq!(answer, RGFX_STATUS_OK, "the cached block");
}

/// One op of `tag` with `body`, its `len` theirs.
fn framed(tag: u16, body: &[u8]) -> Vec<u8> {
    let len = (size_of::<RgfxOpHeader>() + body.len()) as u32;
    let mut v = RgfxOpHeader { tag, flags: 0, len }.as_bytes().to_vec();
    v.extend_from_slice(body);
    v
}

/// What a run of [`an_answer_at_the_doorbell_keeps_the_order_of_a_take`]'s case saw: the
/// platform's calls, in order; each message's outcome, in order; and what the decoder posted.
type Run = (Vec<&'static str>, Vec<String>, Vec<(&'static str, u64)>);

/// A command buffer answered on a doorbell's thread before its begin is carried out as one its
/// queue's thread begins unanswered. Over sequences of up to eight command buffers of queue 1,
/// half of which ask for their `CB_SUBMITTED`, with the context's other messages between them, run
/// once with each buffer begun as the queue's thread begins it (`begin_taken`) and once with each
/// offered to the answer first, its ring refusing one record in four as a busy or full ring does,
/// the platform sees the same calls in the same order (so the same commits, in the same order),
/// each message gets the same outcome, and the decoder posts the same records in the same order,
/// each buffer's `CB_SUBMITTED` once. One buffer in eight first waits for event 6 or shared event
/// 7, and none of those is answered: the answer takes only a buffer that waits for no event.
///
/// From a waiting buffer's commit on, the platform takes no buffer's work until a later step, as
/// Metal schedules a buffer that waits only once its event is signalled; one other buffer in three
/// holds the platform's take as well, as a platform may take a buffer's work after its commit. The
/// held work is taken at one step in four, and at the case's end, then completed. No buffer is
/// answered behind one of its queue that waits and is not yet scheduled, and an answer behind a
/// buffer of its queue that owes its `CB_SCHEDULED` posts no `CB_SCHEDULED` of its own. One case,
/// scripted ahead of the drawn ones, makes such an answer at any seed.
///
/// One buffer in four is of queue [`QUEUE_2`] ([`doorbell_setup`]), each queue's at seqnos rising
/// from 1, and a well-formed pass ([`seeded_stream`]) led by an empty `SURFACE_ORDER`, so that it
/// signals its queue's order as it ends. A buffer of queue 1 leads, one in three, with
/// a `SURFACE_USE` of the cached block [`CACHED_SURFACE`], at a generation that rises one use in
/// four; one in two, with a `SURFACE_ORDER` naming one or two buffers of queue 2 carried out; and
/// one in three, with a `COMMIT_ORDER` naming one. Three names in four are of a buffer already
/// finished, and none is of one not yet taken, whose wait at the take only another thread could
/// end. A buffer with any of them is a well-formed pass and asks for its `CB_SUBMITTED`, and the
/// buffers it names finish before its take, as a video op's wait on the CPU for them would
/// otherwise wait on this thread. No buffer is answered that uses the cache at a generation no
/// buffer taken before it used it at, which owes a fill, nor one whose `SURFACE_ORDER` names a
/// buffer of queue 2 not yet finished.
#[test]
fn an_answer_at_the_doorbell_keeps_the_order_of_a_take() {
    let (seed, cases) = run("answers", 256);
    let mut answered = 0;
    // Buffers that wait for an event, offered to the answer.
    let mut waiting = 0;
    // Buffers offered to the answer behind a waiting buffer of their queue not yet scheduled, and
    // buffers answered behind one of their queue that owes its `CB_SCHEDULED`.
    let (mut behind_held, mut behind_owed) = (0u64, 0u64);
    // Answered buffers whose `CB_SUBMITTED`, and whose `CB_SCHEDULED`, the ring refused.
    let mut refused = [0u64; 2];
    // Buffers offered to the answer that use the cache at a generation it owes a fill of, and that
    // name a buffer of queue 2 not yet finished; and answered buffers with a `SURFACE_USE`, a
    // `SURFACE_ORDER` and a `COMMIT_ORDER`.
    let (mut owing_fill, mut naming_unfinished) = (0u64, 0u64);
    let mut answered_framing = [0u64; 3];
    // One case scripted, at any seed: two buffers of queue 1, each an empty blit pass. The first
    // asks for no `CB_SUBMITTED`, so its `CB_SCHEDULED` waits for the platform's take, which the
    // platform holds from its commit; the second asks, and is offered while the first owes its
    // record. It is answered, posting its `CB_SUBMITTED` and no `CB_SCHEDULED`, and the platform
    // and the guest see what they see when it is taken.
    let scripted = |answering: bool| -> (Run, Option<(bool, bool, bool)>) {
        let (p, mut dec, seen) = setup();
        doorbell_setup(&p, &mut dec);
        p.world().set_auto_complete(Some(CompleteOn::Caller));
        let device = p.device();
        let from = p.call_log().mark();
        let mut outcomes = Vec::new();
        // The second buffer's offer: whether the line owed, whether it was answered, and whether
        // the answer offered a `CB_SCHEDULED`.
        let mut offer = None;
        let mut ops = framed(RGFX_OP_ENCODER_BEGIN_BLIT, &[]);
        ops.extend(framed(RGFX_OP_ENCODER_END, &[]));
        for seqno in [1, 2] {
            if seqno == 2 {
                ops.extend(framed(RGFX_OP_SUBMITTED, &[]));
            }
            let m = command_buffer_as(1, seqno, OBJECTS + seqno, ops.len() as u64, &ops);
            if seqno == 1 {
                p.world().hold_submissions();
            } else if answering {
                let owed = dec.queue_counts(1).is_some_and(|c| c.line.owes());
                let posted = Arc::clone(&seen);
                let scheduled_offered = std::cell::Cell::new(false);
                let offered_at = &scheduled_offered;
                let yes = dec
                    .decoders()
                    .answer_at_doorbell_unwanted(CONTEXT, &m, move |bytes| {
                        let m = RgfxCbScheduled::read_from_bytes(bytes).unwrap();
                        let scheduled = m.header.r#type == RGFX_EVT_CB_SCHEDULED;
                        offered_at.set(offered_at.get() || scheduled);
                        let kind = if scheduled { "scheduled" } else { "submitted" };
                        posted.lock().push((kind, m.cb_obj_id));
                        true
                    });
                offer = Some((owed, yes, scheduled_offered.get()));
            }
            let begun = refusing(|| dec.begin_taken(&device, &m, Some(1), false));
            let outcome = match begun {
                Ok(Ok(begun)) => refusing(|| dec.finish_command_buffer(&device, &m, begun)),
                Ok(Err(e)) => Ok(Err(e)),
                Err(raise) => Err(raise),
            };
            dec.end_message();
            outcomes.push(format!("{outcome:?}"));
        }
        p.world().release_submissions();
        p.world().complete_all(CompleteOn::Caller);
        let seen = seen.lock().clone();
        ((p.call_log().sels_since(from), outcomes, seen), offer)
    };
    let (taken, _) = scripted(false);
    let (answered_first, offer) = scripted(true);
    assert_eq!(
        taken, answered_first,
        "the scripted case: the answer changed what the platform or the guest sees"
    );
    assert_eq!(
        offer,
        Some((true, true, false)),
        "the scripted case: the second buffer's offer (the line owing, answered, a CB_SCHEDULED \
         offered) is not the one behind the first's owed CB_SCHEDULED"
    );
    behind_owed += 1;
    for case in cases.clone() {
        let case_seed = mix(seed ^ case);
        let mut run_case = |answering: bool| -> Run {
            let mut rng = Rng(case_seed);
            let (p, mut dec, seen) = setup();
            doorbell_setup(&p, &mut dec);
            p.world().set_auto_complete(Some(CompleteOn::Caller));
            let device = p.device();
            let from = p.call_log().mark();
            let mut outcomes = Vec::new();
            // Whether the platform holds the work of the buffers committed since a hold began.
            let mut held = false;
            // Each queue's last seqno; queue 2's buffers carried out, each with whether the
            // platform holds its work still; the cache's generation, and the highest a buffer
            // taken used it at.
            let mut seqnos = [0u64; 2];
            let mut carried_out: Vec<(u64, bool)> = Vec::new();
            let (mut generation, mut used_at) = (0u64, None::<u64>);
            for i in 0..1 + rng.below(8) {
                if held && rng.one_in(4) {
                    p.world().release_submissions();
                    p.world().complete_all(CompleteOn::Caller);
                    held = false;
                    carried_out.iter_mut().for_each(|(_, held)| *held = false);
                }
                if rng.one_in(3) {
                    let m = message(&mut rng);
                    outcomes.push(format!("{:?}", refusing(|| dec.decode(&device, &m))));
                    continue;
                }
                let cb_obj_id = OBJECTS + 1 + i;
                let (on, ring) = if rng.one_in(4) { (QUEUE_2, 1) } else { (1, 0) };
                // Queue 1's framing, which leads its stream.
                let mut framing = Vec::new();
                if on == QUEUE_2 {
                    // An empty `SURFACE_ORDER`, as the bundle sends for a buffer that uses
                    // IOSurfaces and names no buffer: it signals its queue's order as it ends, which
                    // a buffer that names it waits for.
                    framing.extend(framed(RGFX_OP_SURFACE_ORDER, &[]));
                }
                let mut uses = None;
                let mut orders = Vec::new();
                let mut commits = false;
                if on == 1 {
                    if rng.one_in(3) {
                        generation += u64::from(rng.one_in(4));
                        let use_of = RgfxOpSurfaceUse {
                            block_offset: CACHED_SURFACE,
                            cpu_gen: generation,
                            flags: if rng.one_in(2) {
                                RGFX_SURFACE_USE_WRITES
                            } else {
                                0
                            },
                            reserved_14: 0,
                        };
                        framing.extend(framed(RGFX_OP_SURFACE_USE, use_of.as_bytes()));
                        uses = Some(generation);
                    }
                    // Three in four name a buffer of queue 2 already finished, where there is one.
                    let named = |rng: &mut Rng| {
                        let finished: Vec<u64> = (carried_out.iter())
                            .filter(|(_, held)| !held)
                            .map(|&(seqno, _)| seqno)
                            .collect();
                        let seqno = if !finished.is_empty() && !rng.one_in(4) {
                            finished[rng.below(finished.len() as u64) as usize]
                        } else {
                            carried_out[rng.below(carried_out.len() as u64) as usize].0
                        };
                        RgfxSurfaceOrderWait {
                            queue_obj_id: QUEUE_2,
                            seqno,
                        }
                    };
                    if !carried_out.is_empty() && rng.one_in(2) {
                        let mut body = Vec::new();
                        for _ in 0..1 + rng.below(2) {
                            let wait = named(&mut rng);
                            orders.push(wait.seqno);
                            body.extend_from_slice(wait.as_bytes());
                        }
                        framing.extend(framed(RGFX_OP_SURFACE_ORDER, &body));
                    }
                    if !carried_out.is_empty() && rng.one_in(3) {
                        let wait = named(&mut rng);
                        framing.extend(framed(RGFX_OP_COMMIT_ORDER, wait.as_bytes()));
                        commits = true;
                    }
                }
                // Queue 2's buffers, and queue 1's with framing, are of well-formed passes, which
                // the walk carries out and an answer reads to their ask.
                let mut ops = if !framing.is_empty() {
                    seeded_stream(&mut rng)
                } else {
                    op_stream(&mut rng)
                };
                let waits = rng.one_in(8);
                if waits {
                    let event_obj_id = 6 + rng.below(2);
                    let value = rng.below(4);
                    let mut wait = RgfxOpHeader {
                        tag: RGFX_OP_WAIT_EVENT,
                        flags: 0,
                        len: (size_of::<RgfxOpHeader>() + size_of::<RgfxOpEvent>()) as u32,
                    }
                    .as_bytes()
                    .to_vec();
                    wait.extend_from_slice(
                        RgfxOpEvent {
                            event_obj_id,
                            value,
                        }
                        .as_bytes(),
                    );
                    wait.extend(ops);
                    ops = wait;
                }
                // A buffer of queue 1 with framing asks for its `CB_SUBMITTED`, so the answer reads
                // it.
                let framed = on == 1 && !framing.is_empty();
                framing.extend(ops);
                let mut ops = framing;
                if framed || rng.one_in(2) {
                    ops.extend(op(&mut rng, RGFX_OP_SUBMITTED, &[]));
                }
                let seqno = seqnos[ring] + 1;
                let m = command_buffer_on(&mut rng, on, seqno, cb_obj_id, &ops);
                let queue = RgfxCommandBuffer::read_from_prefix(&m)
                    .unwrap()
                    .0
                    .queue_obj_id;
                // A buffer runs on the queue whose ring carried it: queues 1 and 2 alone here.
                if queue != on {
                    continue;
                }
                seqnos[ring] = seqno;
                // Whether the ring takes the answer's `CB_SUBMITTED` and its `CB_SCHEDULED`, drawn
                // in both runs, so they draw the same cases.
                let takes = [!rng.one_in(4), !rng.one_in(4)];
                // A use of the cache at a generation no buffer taken before used it at, which owes
                // the cache a fill; a buffer of queue 2 named that is not yet finished, its work
                // held, while queue 2 lives.
                let owes_fill = uses.is_some_and(|at| used_at.is_none_or(|used| at > used));
                let unfinished = dec.queue_counts(QUEUE_2).is_some()
                    && (orders.iter()).any(|s| carried_out.contains(&(*s, true)));
                if answering {
                    let counts = dec.queue_counts(queue);
                    let queue_held = counts.is_some_and(|c| c.held.load(Ordering::Acquire) > 0);
                    let owed = counts.is_some_and(|c| c.line.owes());
                    let posted = Arc::clone(&seen);
                    let refusal = std::cell::Cell::new(None);
                    let refused_at = &refusal;
                    let scheduled_offered = std::cell::Cell::new(false);
                    let offered_at = &scheduled_offered;
                    let yes =
                        dec.decoders()
                            .answer_at_doorbell_unwanted(CONTEXT, &m, move |bytes| {
                                // A CB_SUBMITTED or a CB_SCHEDULED, which share a layout.
                                let m = RgfxCbScheduled::read_from_bytes(bytes).unwrap();
                                let (r#type, cb_obj_id) = (m.header.r#type, m.cb_obj_id);
                                let scheduled = r#type == RGFX_EVT_CB_SCHEDULED;
                                offered_at.set(offered_at.get() || scheduled);
                                if !takes[usize::from(scheduled)] {
                                    refused_at.set(Some(usize::from(scheduled)));
                                    return false;
                                }
                                let kind = if scheduled { "scheduled" } else { "submitted" };
                                posted.lock().push((kind, cb_obj_id));
                                true
                            });
                    answered += u64::from(yes);
                    if let (true, Some(record)) = (yes, refusal.get()) {
                        refused[record] += 1;
                    }
                    waiting += u64::from(waits);
                    assert!(
                        !(yes && waits),
                        "case {case} (RGFX_FUZZ_SEED's mix {case_seed:#x}): a buffer that waits \
                         for an event was answered at the doorbell"
                    );
                    behind_held += u64::from(queue_held);
                    behind_owed += u64::from(yes && owed);
                    assert!(
                        !(yes && queue_held),
                        "case {case} (RGFX_FUZZ_SEED's mix {case_seed:#x}): a buffer behind a \
                         waiting one of its queue not yet scheduled was answered at the doorbell"
                    );
                    assert!(
                        !(yes && owed && scheduled_offered.get()),
                        "case {case} (RGFX_FUZZ_SEED's mix {case_seed:#x}): an answer posted a \
                         CB_SCHEDULED ahead of one a buffer before it on its queue owes"
                    );
                    owing_fill += u64::from(owes_fill);
                    naming_unfinished += u64::from(unfinished);
                    let framing = [uses.is_some(), !orders.is_empty(), commits];
                    for (n, has) in answered_framing.iter_mut().zip(framing) {
                        *n += u64::from(yes && has);
                    }
                    assert!(
                        !(yes && owes_fill),
                        "case {case} (RGFX_FUZZ_SEED's mix {case_seed:#x}): a buffer that uses the \
                         cache at a generation it owes a fill of was answered at the doorbell"
                    );
                    assert!(
                        !(yes && unfinished),
                        "case {case} (RGFX_FUZZ_SEED's mix {case_seed:#x}): a buffer that names a \
                         buffer of another queue not yet finished was answered at the doorbell"
                    );
                }
                // The buffers it names finish before its take: work of its own off the GPU (a video
                // op's) waits on the CPU for them, which only this thread's release would end.
                if held && unfinished {
                    p.world().release_submissions();
                    p.world().complete_all(CompleteOn::Caller);
                    held = false;
                    carried_out.iter_mut().for_each(|(_, held)| *held = false);
                }
                let hold = waits || rng.one_in(3);
                if hold && !held {
                    p.world().hold_submissions();
                    held = true;
                }
                let begun = refusing(|| dec.begin_taken(&device, &m, Some(queue), false));
                let outcome = match begun {
                    Ok(Ok(begun)) => refusing(|| dec.finish_command_buffer(&device, &m, begun)),
                    Ok(Err(e)) => Ok(Err(e)),
                    Err(raise) => Err(raise),
                };
                let stood_in = !matches!(outcome, Ok(Ok(())))
                    && matches!(refusing(|| dec.stand_in_for_failed(&device, &m)), Ok(true));
                dec.end_message();
                if let Some(at) = uses {
                    used_at = Some(used_at.map_or(at, |used| used.max(at)));
                }
                if on == QUEUE_2 && matches!(outcome, Ok(Ok(()))) {
                    carried_out.push((seqno, held));
                }
                outcomes.push(format!("{outcome:?} {stood_in}"));
            }
            if held {
                p.world().release_submissions();
                p.world().complete_all(CompleteOn::Caller);
            }
            // What the answer kept on the queue, where its buffer was never begun, is let go of.
            let queue_left = matches!(dec.named(1), Some(ObjHandle::CommandQueue(_)));
            if queue_left {
                assert!(
                    dec.queue_counts(1).unwrap().answered.lock().is_none(),
                    "case {case}: an answer left on the queue"
                );
            }
            let seen = seen.lock().clone();
            (p.call_log().sels_since(from), outcomes, seen)
        };
        let taken = run_case(false);
        let answered_first = run_case(true);
        assert_eq!(
            taken, answered_first,
            "case {case} (RGFX_FUZZ_SEED's mix {case_seed:#x}): the answer changed what the \
             platform or the guest sees"
        );
    }
    println!(
        "answers: {answered} buffers answered, the ring refusing the CB_SUBMITTED of {} and the \
         CB_SCHEDULED of {}; {waiting} that wait for an event offered, none answered; \
         {behind_held} offered behind a waiting one not yet scheduled, none answered; \
         {behind_owed} answered behind one that owes its CB_SCHEDULED; {owing_fill} offered \
         owing the cache a fill and {naming_unfinished} naming a buffer not yet finished, none \
         answered; answered with a SURFACE_USE {}, a SURFACE_ORDER {}, a COMMIT_ORDER {}",
        refused[0], refused[1], answered_framing[0], answered_framing[1], answered_framing[2]
    );
    if cases.end - cases.start > 100 {
        assert!(
            answered > 0,
            "no command buffer of {} cases was answered",
            cases.end
        );
        assert!(
            refused.iter().all(|&n| n > 0),
            "no answered buffer of {} cases had its CB_SUBMITTED, or its CB_SCHEDULED, refused: \
             {refused:?}",
            cases.end
        );
        assert!(
            waiting > 0,
            "no buffer that waits for an event of {} cases was offered to the answer",
            cases.end
        );
        assert!(
            owing_fill > 0 && naming_unfinished > 0 && answered_framing.iter().all(|&n| n > 0),
            "of {} cases, {owing_fill} buffers were offered to the answer owing the cache a \
             fill, {naming_unfinished} naming a buffer not yet finished, and the answered ones \
             with a SURFACE_USE, a SURFACE_ORDER and a COMMIT_ORDER were {answered_framing:?}",
            cases.end
        );
        assert!(
            behind_held > 0 && behind_owed > 0,
            "of {} cases, {behind_held} buffers were offered to the answer behind a waiting one \
             not yet scheduled, and {behind_owed} answered behind one that owes its CB_SCHEDULED",
            cases.end
        );
    }
}

/// The tags the fuzz counts as known are the wire's own ([`last_tags`]): each group holds some, the
/// tag past each group's last is unknown, and framing's reaches the ops the walk takes or steps
/// past after `ENCODER_BEGIN_VIDEO` (`SURFACE_ORDER`, `COMMIT_ORDER`, `GUEST_TIMES`,
/// `UPLOADS_WRITTEN`).
#[test]
fn the_known_tags_are_the_wire_s() {
    let last = last_tags();
    for (group, &tag) in last.iter().enumerate() {
        assert_eq!(usize::from(tag >> 12), group, "{last:#x?}");
        assert!(!unknown(tag) && unknown(tag + 1), "{last:#x?}");
    }
    for tag in [
        RGFX_OP_SURFACE_ORDER,
        RGFX_OP_COMMIT_ORDER,
        RGFX_OP_GUEST_TIMES,
        RGFX_OP_UPLOADS_WRITTEN,
    ] {
        assert!(!unknown(tag), "{tag:#x}");
    }
}

/// The fuzz's messages reach every type ring 0 carries out through the decoder: each type
/// `decode`'s arms take and each `GraphicsControl::handle_stage3` routes ([`CONTROL_SOURCE`]),
/// but [`NO_DECODER_S`], is one [`fuzzed_types`] picks, and each of [`ANSWERED`] and
/// [`NO_DECODER_S`] is one `handle_stage3` routes.
#[test]
fn the_fuzz_s_types_are_every_one_ring_0_carries_out() {
    let fuzzed = fuzzed_types();
    let decoded = arm_types(DECODE_SOURCE, "    pub fn decode(", 12);
    let routed = arm_types(CONTROL_SOURCE, "    fn handle_stage3(", 12);
    assert!(
        decoded.contains(&RGFX_CMD_QUEUE_CREATE) && routed.contains(&RGFX_CMD_LIBRARY_LOOKUP),
        "the arms were not read: decode {decoded:#x?}, handle_stage3 {routed:#x?}"
    );
    let unfuzzed: Vec<String> = (decoded.iter().chain(&routed))
        .filter(|t| !fuzzed.contains(t) && !NO_DECODER_S.contains(t))
        .map(|t| format!("{t:#x}"))
        .collect();
    assert!(
        unfuzzed.is_empty(),
        "types ring 0 carries out that the fuzz never picks: {unfuzzed:?}"
    );
    for t in ANSWERED.into_iter().chain(NO_DECODER_S) {
        assert!(
            routed.contains(&t),
            "{t:#x} is no type handle_stage3 routes"
        );
    }
}
