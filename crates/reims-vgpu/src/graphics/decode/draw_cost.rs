//! What a draw costs the thread that decodes it, through the decoder as a queue's ring hands it a
//! `COMMAND_BUFFER`, against the same commands sent through the platform's core traits, on the rt
//! platform, and against the calls the platform makes of its runtime for them, made alone. A
//! measurement, run by hand in a release build, in a potluck job holding the host's
//! GPU (`--gpu`: `cargo nextest run -p reims-vgpu --release --run-ignored only -E
//! 'test(draw_cost)' --no-capture`).
//!
//! A command buffer is one render pass of draws, or, in a compositor's frame, many ([`Shape`],
//! [`Stream`]). In `draws.10k`'s stream
//! each draw of 3 vertices comes after a `setVertexBuffer:` at index 0 of an upload chunk at its
//! next 64-byte offset, as the bundle sends `setVertexBytes:` (a 64 KiB chunk, 1,024 draws a
//! chunk, [`Chunks`]), under the bench's own pipeline: its vertex function reads the draw's bytes
//! and its fragment function a colour set once a pass, each a `constant float4 &` at buffer 0
//! (`render_small` and `render_flat` of the tests' shaders), as an app binds its bytes.
//! In a compositor's, each
//! draw of a 4-vertex strip binds a texture of 16 and its own vertex and fragment bytes, under one
//! of 4 pipelines that change every 4 draws with the sampler set again. The command buffers go
//! back to back and are then waited for, as `draws.10k` commits them. Each path's figures are
//! the thread's CPU time, instructions and cycles a draw, from the first command buffer's begin
//! to the last one's commit: the decoder's include the message's take, its walk and its commit
//! with the decoder's handlers; the gaps between the paths are the decoder's share and the
//! platform's. Instructions are the figure a busy host leaves alone (measured on the M3 Max at a
//! load of 50: within 0.2% run to run, where CPU time moved 15%). Beside them, the allocations
//! and frees the thread made a draw over the same span, counted by the unit tests' allocator
//! (`crate::counted`; a reallocation is one of each): the system's here, where the library ships
//! jemalloc, so the calls are the library's and their cost the system allocator's. The bytes a
//! path is fed (the decoder's messages, the platform's commands) are made before its span.
//!
//! The environment picks what runs: `DRAW_COST_SHAPE` the shape (`10k`, the default; `many`, 64
//! command buffers of 16 draws, whose figures show a command buffer's own cost; `ws`, 8 of 500
//! draws of a compositor's stream; `mc`, 8 of WindowServer's Mission Control composites, each of
//! 92 render passes of 3 draws; `mc1`, the same ops in one pass a command buffer, whose gap to
//! `mc` is what 91 more passes cost; `fish`, one of 30,000 indexed draws, each after its uniforms,
//! as a WebGL page draws a school of fish; or `game`, one of 5,000 draws of a game's materials,
//! [`Stream::Materials`]), `DRAW_COST_RUNS` the runs (9), `DRAW_COST_ONLY` one path, for a profile
//! of it (`decoder`, `platform` or `runtime`), `DRAW_COST_SECONDS` a time to keep running that path
//! for, so a sampling profiler can attach, and `DRAW_COST_CHUNKS` where the upload chunks lie:
//! `pages`, the default where the host maps the guest's pages, else `heap`; or `buffer`
//! ([`Chunks`]).

use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use reims_vgpu_graphics::ops::render::{
    RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES, RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES,
    RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_SET_FRAGMENT_BUFFER,
    RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES, RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
    RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, RGFX_OP_RENDER_SET_VERTEX_BUFFER,
    RgfxOpDrawIndexedPrimitives, RgfxOpDrawIndexedPrimitivesInstances, RgfxOpDrawPrimitives,
    RgfxOpSetFragmentBuffer, RgfxOpSetFragmentSamplerStates, RgfxOpSetFragmentTexture,
    RgfxOpSetRenderPipelineState, RgfxOpSetVertexBuffer, RgfxSamplerBinding,
};
use reims_vgpu_graphics::ops::{
    RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END,
    RGFX_PASS_FLAG_RT_SIZE, RgfxCommandBuffer, RgfxOpHeader, RgfxRenderPassColorAttachment,
    RgfxRenderPassDesc,
};
use reims_vgpu_graphics::wire::{
    RGFX_CMD_BUFFER_AT_OFFSET, RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_COMMAND_BUFFER,
    RGFX_CMD_HEAP_OVER_HOST_MEMORY, RGFX_CMD_HEAP_OVER_PAGES, RGFX_CMD_QUEUE_CREATE,
    RGFX_CMD_SURFACE_PAGES, RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CONTEXT_VA_BASE,
    RGFX_CURSOR_SPAN, RGFX_STATUS_OK, RGFX_SURFACE_PAGES_PRIVATE, RgfxBufferAtOffset,
    RgfxBufferOverHostMemory, RgfxHeapOverHostMemory, RgfxHeapOverPages, RgfxMsgHeader,
    RgfxPageRun, RgfxQueueCreate, RgfxSurfacePages,
};
use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::descriptor::RenderPassDescriptor as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::render::{
    RenderCmd, RenderEncoder as _, VertexDraw, Vertices,
};
use reims_vgpu_vulkan::core::platform::resource::Library as _;
use reims_vgpu_vulkan::core::platform::types::NsRange;
use reims_vgpu_vulkan::core::platform::values::{
    ColorAttachmentDesc, ColorAttachmentSet, FullRenderPipelineDesc, SamplerDesc, TextureDesc,
};
use reims_vgpu_vulkan::core::raise::OnFault;
use zerocopy::IntoBytes;

use super::surface_pages::costs::{RAM, Ram, guest_ram};
use super::surface_pages::{GUEST_PAGE, Lease};
use super::{GraphicsDecoder, ObjHandle};
use crate::platform::ApiPlatform;

/// How a repetition's work is cut: command buffers, committed back to back and then waited for,
/// each of `draws` draws of `stream`'s in `groups` equal runs, each run after the pipeline and
/// the constant buffers are set, the runs in `passes` render passes.
#[derive(Debug, Clone, Copy)]
struct Shape {
    cbs: usize,
    draws: usize,
    stream: Stream,
    groups: usize,
    passes: usize,
}

/// What a command buffer's draws send ([`steps`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream {
    /// `draws.10k`'s: one pipeline, and each draw of 3 vertices after its `setVertexBytes:`.
    Bytes,
    /// A compositor's, as a frame of layers draws: each draw of a 4-vertex strip after its
    /// texture, its fragment bytes and its vertex bytes, under one of [`PIPELINES`] that change
    /// every [`RUN`] draws, the sampler set again with each. The textures are plain ones, not
    /// over surfaces.
    Layers,
    /// A school of fish as a WebGL page draws it: one pipeline, and each draw of [`FISH_INDICES`]
    /// indices of one buffer after the 208 bytes of its uniforms, 256 bytes past the last's.
    Fish,
    /// A game's opaque pass: each draw of a few instances of an indexed mesh after its vertex
    /// buffer, two textures, and its own fragment and vertex bytes, the pipeline and the sampler
    /// set again every [`RUN`] draws. The mix is made up, not counted from a game.
    Materials,
}

impl Shape {
    /// `draws.10k`'s: 3 command buffers of 10,000 draws.
    const TEN_K: Shape = Shape {
        cbs: 3,
        draws: 10_000,
        stream: Stream::Bytes,
        groups: 1,
        passes: 1,
    };
    /// Many short command buffers, as a guest's frame of 60 to 100 is cut: 64 of 16 draws.
    const MANY: Shape = Shape {
        cbs: 64,
        draws: 16,
        stream: Stream::Bytes,
        groups: 1,
        passes: 1,
    };
    /// A compositor's frames: 8 command buffers of 500 draws.
    const WS: Shape = Shape {
        cbs: 8,
        draws: 500,
        stream: Stream::Layers,
        groups: 1,
        passes: 1,
    };
    /// WindowServer's Mission Control composites as an RTX 5080 Laptop's car 13 boot counted them
    /// (c13-mission's P2, a median of 3,954: 92 encoders, 270 draws, 2,110 render ops, no use
    /// ops): 8 command buffers of 92 render passes of 3 draws of a compositor's stream, each pass
    /// after its pipeline and constant buffers, the first pass clearing the target and the rest
    /// loading it. The draws' binds are the compositor stream's, which the counts do not name:
    /// 17 render ops a pass here against the 23 counted, the attachments one target.
    const MC: Shape = Shape {
        cbs: 8,
        draws: 276,
        stream: Stream::Layers,
        groups: 92,
        passes: 92,
    };
    /// [`MC`](Shape::MC)'s ops in one render pass a command buffer.
    const MC1: Shape = Shape {
        passes: 1,
        ..Shape::MC
    };
    /// A WebGL page's frame of 30,000 fish.
    const FISH: Shape = Shape {
        cbs: 1,
        draws: 30_000,
        stream: Stream::Fish,
        groups: 1,
        passes: 1,
    };
    /// A game's frame of 5,000 draws.
    const GAME: Shape = Shape {
        cbs: 1,
        draws: 5_000,
        stream: Stream::Materials,
        groups: 1,
        passes: 1,
    };

    /// The 64-byte upload slots a draw takes: its vertex bytes, and its fragment bytes in a
    /// compositor's stream and a game's; a fish's take 4.
    fn slots(self) -> u64 {
        match self.stream {
            Stream::Bytes => 1,
            Stream::Layers | Stream::Materials => 2,
            Stream::Fish => 4,
        }
    }

    /// The upload chunks a command buffer's draws take.
    fn chunks_a_cb(self) -> u64 {
        (self.draws as u64 * self.slots() * ALIGN).div_ceil(CHUNK)
    }

    /// The chunks a repetition's command buffers take, each its own.
    fn chunks(self) -> u64 {
        self.chunks_a_cb() * self.cbs as u64
    }

    /// The slabs the chunks lie in.
    fn slabs(self) -> u64 {
        self.chunks().div_ceil(CHUNKS_A_SLAB)
    }

    /// The shape `DRAW_COST_SHAPE` names: `many`, `ws`, `mc`, `mc1`, `fish`, `game` or, by default,
    /// `10k`.
    fn chosen() -> Shape {
        match std::env::var("DRAW_COST_SHAPE").as_deref() {
            Ok("many") => Shape::MANY,
            Ok("ws") => Shape::WS,
            Ok("mc") => Shape::MC,
            Ok("mc1") => Shape::MC1,
            Ok("fish") => Shape::FISH,
            Ok("game") => Shape::GAME,
            _ => Shape::TEN_K,
        }
    }

    /// The load action of pass `pass` of a command buffer: the first clears the target, the
    /// rest load it.
    fn load(pass: usize) -> u64 {
        if pass == 0 { CLEAR } else { LOAD }
    }
}
/// Repetitions a run times, after [`WARM`] repetitions.
const REPS: usize = 6;
/// Repetitions run before the timed ones.
const WARM: usize = 2;
/// An upload chunk's bytes, and the alignment of each draw's bytes in it (the bundle's
/// `kUploadChunkSize` and `kUploadAlign`).
const CHUNK: u64 = 0x1_0000;
const ALIGN: u64 = 64;
/// A slab of the bundle's that holds chunks, and the chunks it holds: 2 MiB, as its pages slab
/// source takes them (`RgfxPagesSlabSource::kUnit`).
const SLAB: u64 = 2 << 20;
const CHUNKS_A_SLAB: u64 = SLAB / CHUNK;
/// A pages slab's block: a page, then the pages its runs ([`RgfxPageRun`]) take, one for each
/// chunk of the slab's pages, as the kext's 64 KiB chunks make a slab.
const PAGES_BLOCK: u64 =
    GUEST_PAGE + (CHUNKS_A_SLAB * size_of::<RgfxPageRun>() as u64).next_multiple_of(GUEST_PAGE);
/// The GPU address the first slab's heap is pinned at, the first of the guest's
/// (`RGFX_CONTEXT_VA_BASE`), each next one a slab's span further: the guest picks a heap's
/// address, a span of its pages and one guard page, rounded up to 32 KiB
/// (`RgfxIdSpace::addressSpan`), which Metal's space holds for a pin, so a heap pinned a bare
/// slab further meets the one before it and is nil.
const SLAB_ADDRESS: u64 = RGFX_CONTEXT_VA_BASE;
const SLAB_SPAN: u64 = SLAB + 0x8000;
/// `MTLResourceHazardTrackingModeTracked`, which the bundle resolves a slab's `Default` mode to
/// and gives its heap, as Metal resolves a buffer's.
const TRACKED: u32 = 2 << 8;
/// `MTLHeapTypePlacement`.
const PLACEMENT: i32 = 1;

/// Where the upload chunks lie, as the bundle takes them (`RgfxUploadPool::take`): each chunk a
/// buffer of the slabs, a `BUFFER_AT_OFFSET` in a slab's placement heap; the slab is 2 MiB of the
/// process's own pages, a `HEAP_OVER_PAGES` over a pages block of 32 runs of 64 KiB, where the
/// host maps the guest's pages (`Pages`), else a block of the region, a `HEAP_OVER_HOST_MEMORY`
/// (`Heap`). With no slabs, a chunk is a `BUFFER_OVER_HOST_MEMORY` of the region (`Buffer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Chunks {
    Pages,
    Heap,
    Buffer,
}

/// The object ids: the queue, the target, the per-draw constant buffers (vertex 1 and fragment
/// 0), the index buffer, the meshes' vertex buffers from [`MESH_ID`], the compositor's pipelines
/// from [`PIPELINE_ID`], `draws.10k`'s pipeline, the textures from [`TEXTURE_ID`], the sampler, the
/// slabs' heaps from [`HEAP_ID`], then the chunks from [`CHUNK_ID`].
const QUEUE_ID: u64 = 1;
const TARGET_ID: u64 = 2;
const CONSTANTS_ID: u64 = 4;
const INDICES_ID: u64 = 5;
const MESH_ID: u64 = 8;
const PIPELINE_ID: u64 = 0x10;
const SMALL_PIPELINE_ID: u64 = 0x18;
const TEXTURE_ID: u64 = 0x20;
const SAMPLER_ID: u64 = 0x40;
const HEAP_ID: u64 = 0x80;
const CHUNK_ID: u64 = 0x100;
/// A compositor's pipelines: a fragment buffer's colour and a texture's, each opaque and blended
/// over; its textures; and the draws a pipeline runs for.
const PIPELINES: u64 = 4;
const TEXTURES: u64 = 16;
const RUN: usize = 4;
/// The indices of a fish and of a game's mesh, a mesh's instances, and a game's meshes.
const FISH_INDICES: u64 = 138;
const MESH_INDICES: u64 = 36;
const INSTANCES: u64 = 2;
const MESHES: u64 = 4;

/// `MTLPixelFormatBGRA8Unorm`; `MTLTextureUsageShaderRead`, and `| RenderTarget`; `Clear`,
/// `Load`, `Store`; `MTLPrimitiveTypeTriangle` and `TriangleStrip`.
const BGRA8: u64 = 80;
const SAMPLED_USAGE: u64 = 1;
const TARGET_USAGE: u64 = 1 | 4;
const CLEAR: u64 = 2;
const LOAD: u64 = 1;
const STORE: u64 = 1;
const TRIANGLE: u64 = 3;
const TRIANGLE_STRIP: u64 = 4;
/// The target's side, and a texture's.
const SIDE: u64 = 512;
const TEXTURE_SIDE: u64 = 64;

/// This thread's CPU time in nanoseconds, the instructions it retired and its cycles, each as a
/// count that only grows; the counters are 0 where the host gives none.
pub(in crate::graphics) fn counts() -> Counts {
    let [instructions, cycles] = counters::now();
    Counts([thread_cpu_ns(), instructions, cycles])
}

/// This thread's CPU time in nanoseconds (`CLOCK_THREAD_CPUTIME_ID`).
#[cfg(unix)]
fn thread_cpu_ns() -> u64 {
    let mut at = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `at` is a timespec, which `clock_gettime` writes.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut at) },
        0
    );
    u64::try_from(at.tv_sec).unwrap() * 1_000_000_000 + u64::try_from(at.tv_nsec).unwrap()
}

/// [`thread_cpu_ns`] on Windows: this thread's kernel and user times (`GetThreadTimes`), kept in
/// 100 ns units.
#[cfg(windows)]
fn thread_cpu_ns() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let nanos =
        |t: FILETIME| ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) * 100;
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let [mut made, mut ended, mut kernel, mut user] = [zero; 4];
    // SAFETY: the running thread's pseudo-handle, and four live out-parameters.
    let ok = unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut made,
            &mut ended,
            &mut kernel,
            &mut user,
        )
    };
    assert_ne!(ok, 0);
    nanos(kernel) + nanos(user)
}

/// What [`counts`] answers, and the differences of two answers.
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::graphics) struct Counts(pub(in crate::graphics) [u64; 3]);

impl std::ops::Sub for Counts {
    type Output = Counts;
    fn sub(self, before: Counts) -> Counts {
        Counts([0, 1, 2].map(|i| self.0[i] - before.0[i]))
    }
}

impl std::ops::AddAssign for Counts {
    fn add_assign(&mut self, more: Counts) {
        for (s, m) in self.0.iter_mut().zip(more.0) {
            *s += m;
        }
    }
}

/// The names of [`Counts`]' figures.
pub(in crate::graphics) const FIGURES: [&str; 3] = ["CPU ns", "instructions", "cycles"];

/// What a path's repetition spent on its thread: its [`Counts`], and the allocations and frees it
/// made ([`crate::counted`]).
#[derive(Debug, Clone, Copy, Default)]
struct Spent {
    counts: Counts,
    calls: [u64; 2],
}

impl Spent {
    /// [`Counts`]' figures and the allocator's calls of `f`'s run on this thread, `f` answering
    /// the counts it spent.
    fn of(f: impl FnOnce() -> Counts) -> Spent {
        let (counts, (allocations, frees)) = crate::counted::allocator_calls_in(f);
        Spent {
            counts,
            calls: [allocations, frees],
        }
    }

    /// Its figures, in [`SPENT_FIGURES`]' order.
    fn figures(self) -> [u64; 5] {
        let [ns, instructions, cycles] = self.counts.0;
        let [allocations, frees] = self.calls;
        [ns, instructions, cycles, allocations, frees]
    }
}

impl std::ops::AddAssign for Spent {
    fn add_assign(&mut self, more: Spent) {
        self.counts += more.counts;
        for (s, m) in self.calls.iter_mut().zip(more.calls) {
            *s += m;
        }
    }
}

/// The names of [`Spent`]'s figures.
const SPENT_FIGURES: [&str; 5] = ["CPU ns", "instructions", "cycles", "allocations", "frees"];

/// This thread's instructions and cycles: on macOS from the kernel's own per-thread counters
/// (`thread_selfcounts`, which a process reads of its threads unprivileged).
#[cfg(target_os = "macos")]
mod counters {
    unsafe extern "C" {
        fn thread_selfcounts(kind: i32, buf: *mut u64, nbytes: usize) -> i32;
    }

    pub(super) fn now() -> [u64; 2] {
        let mut out = [0u64; 2];
        // SAFETY: kind 1 writes two `u64`s, the thread's instructions and cycles, into `out`.
        let r = unsafe { thread_selfcounts(1, out.as_mut_ptr(), size_of_val(&out)) };
        if r != 0 { [0, 0] } else { out }
    }
}

/// This thread's instructions and cycles: on Windows its cycles alone (`QueryThreadCycleTime`),
/// with no count of instructions, which stays 0.
#[cfg(windows)]
mod counters {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

    pub(super) fn now() -> [u64; 2] {
        let mut cycles = 0u64;
        // SAFETY: the running thread's pseudo-handle, and a live out-parameter.
        let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
        [0, if ok != 0 { cycles } else { 0 }]
    }
}

/// This thread's instructions and cycles: on Linux from two perf events of the thread's own,
/// counting user space, opened at its first read.
#[cfg(target_os = "linux")]
mod counters {
    use std::cell::Cell;

    thread_local! {
        static FDS: Cell<Option<[i32; 2]>> = const { Cell::new(None) };
    }

    /// `struct perf_event_attr` as far as the fields set here, at the size of its first version.
    #[repr(C)]
    #[derive(Default)]
    struct Attr {
        kind: u32,
        size: u32,
        config: u64,
        sample: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup: u32,
        bp_type: u32,
        config1: u64,
    }

    fn open(config: u64) -> i32 {
        let attr = Attr {
            kind: 0, // PERF_TYPE_HARDWARE
            size: size_of::<Attr>() as u32,
            config,
            // exclude_kernel (bit 5) and exclude_hv (bit 6).
            flags: (1 << 5) | (1 << 6),
            ..Attr::default()
        };
        // SAFETY: `attr` is a perf_event_attr of the size it names; pid 0 and cpu -1 count this
        // thread on any CPU.
        unsafe { libc::syscall(libc::SYS_perf_event_open, &attr, 0, -1, -1, 0) as i32 }
    }

    pub(super) fn now() -> [u64; 2] {
        let fds = FDS.with(|f| match f.get() {
            Some(fds) => fds,
            None => {
                let fds = [open(1), open(0)]; // PERF_COUNT_HW_INSTRUCTIONS, _CPU_CYCLES
                f.set(Some(fds));
                fds
            }
        });
        fds.map(|fd| {
            let mut v = 0u64;
            // SAFETY: a counting event's read writes one `u64`.
            let n = unsafe { libc::read(fd, (&raw mut v).cast(), 8) };
            if fd < 0 || n != 8 { 0 } else { v }
        })
    }
}

/// One op: its header, then its body.
fn op(tag: u16, body: &[u8]) -> Vec<u8> {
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

/// The chunk and offset of upload slot `slot` of command buffer `cb` of a repetition of `shape`.
fn upload_at(shape: Shape, cb: usize, slot: u64) -> (u64, u64) {
    let per_cb = shape.chunks_a_cb();
    let at = slot * ALIGN;
    (CHUNK_ID + cb as u64 * per_cb + at / CHUNK, at % CHUNK)
}

/// One render op of a command buffer's, by the ids of the objects it names.
#[derive(Debug, Clone, Copy)]
enum Step {
    /// `setRenderPipelineState:`.
    Pipeline(u64),
    /// `setVertexBuffer:offset:atIndex:` of a buffer, at an offset and an index.
    VertexBuffer(u64, u64, u64),
    /// `setFragmentBuffer:offset:atIndex:`.
    FragmentBuffer(u64, u64, u64),
    /// `setFragmentTexture:atIndex:`.
    FragmentTexture(u64, u64),
    /// `setFragmentSamplerState:atIndex:` at index 0, which the bundle sends as a range of one.
    FragmentSampler(u64),
    /// `drawPrimitives:vertexStart:vertexCount:` of a primitive type and a count, from vertex 0.
    Draw(u64, u64),
    /// An indexed draw of triangles of as many 16-bit indices from the index buffer's first, and
    /// as many instances: with one, the form that names no count of them.
    DrawIndexed(u64, u64),
}

/// Command buffer `cb`'s render ops, of a repetition of `shape`, a list a render pass: each of
/// the shape's groups the pipeline and the constant buffers, then its draws of the stream.
fn steps(shape: Shape, cb: usize) -> Vec<Vec<Step>> {
    assert!(shape.draws.is_multiple_of(shape.groups) && shape.groups.is_multiple_of(shape.passes));
    let a_group = shape.draws / shape.groups;
    let mut passes = vec![Vec::new(); shape.passes];
    let mut steps = Vec::new();
    for draw in 0..shape.draws {
        if draw.is_multiple_of(a_group) {
            if draw > 0 && (draw / a_group).is_multiple_of(shape.groups / shape.passes) {
                passes[draw / a_group / (shape.groups / shape.passes) - 1] =
                    std::mem::take(&mut steps);
            }
            match shape.stream {
                Stream::Bytes | Stream::Fish => steps.extend([
                    Step::Pipeline(SMALL_PIPELINE_ID),
                    Step::FragmentBuffer(CONSTANTS_ID, 0, 0),
                ]),
                Stream::Layers | Stream::Materials => steps.extend([
                    Step::Pipeline(PIPELINE_ID),
                    Step::VertexBuffer(CONSTANTS_ID, 0, 1),
                    Step::FragmentBuffer(CONSTANTS_ID, 0, 0),
                ]),
            }
        }
        let slot = draw as u64 * shape.slots();
        if matches!(shape.stream, Stream::Layers | Stream::Materials) && draw % RUN == 0 {
            let pipeline = (draw / RUN) as u64 % PIPELINES;
            steps.push(Step::Pipeline(PIPELINE_ID + pipeline));
            steps.push(Step::FragmentSampler(SAMPLER_ID));
        }
        match shape.stream {
            Stream::Bytes => {
                let (chunk, offset) = upload_at(shape, cb, slot);
                steps.push(Step::VertexBuffer(chunk, offset, 0));
                steps.push(Step::Draw(TRIANGLE, 3));
            }
            Stream::Fish => {
                let (chunk, offset) = upload_at(shape, cb, slot);
                steps.push(Step::VertexBuffer(chunk, offset, 0));
                steps.push(Step::DrawIndexed(FISH_INDICES, 1));
            }
            Stream::Materials => {
                let draw = draw as u64;
                steps.push(Step::VertexBuffer(MESH_ID + draw % MESHES, 0, 2));
                for index in 0..2 {
                    let texture = TEXTURE_ID + (draw + index) % TEXTURES;
                    steps.push(Step::FragmentTexture(texture, index));
                }
                let (chunk, offset) = upload_at(shape, cb, slot + 1);
                steps.push(Step::FragmentBuffer(chunk, offset, 0));
                let (chunk, offset) = upload_at(shape, cb, slot);
                steps.push(Step::VertexBuffer(chunk, offset, 0));
                steps.push(Step::DrawIndexed(MESH_INDICES, INSTANCES));
            }
            Stream::Layers => {
                steps.push(Step::FragmentTexture(
                    TEXTURE_ID + draw as u64 % TEXTURES,
                    0,
                ));
                let (chunk, offset) = upload_at(shape, cb, slot + 1);
                steps.push(Step::FragmentBuffer(chunk, offset, 0));
                let (chunk, offset) = upload_at(shape, cb, slot);
                steps.push(Step::VertexBuffer(chunk, offset, 0));
                steps.push(Step::Draw(TRIANGLE_STRIP, 4));
            }
        }
    }
    passes[shape.passes - 1] = steps;
    passes
}

/// The op the bundle sends for `step`.
fn step_op(step: Step) -> Vec<u8> {
    match step {
        Step::Pipeline(id) => op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RgfxOpSetRenderPipelineState {
                pipeline_obj_id: id,
            }
            .as_bytes(),
        ),
        Step::VertexBuffer(id, offset, index) => op(
            RGFX_OP_RENDER_SET_VERTEX_BUFFER,
            RgfxOpSetVertexBuffer {
                buffer_obj_id: id,
                offset,
                index,
            }
            .as_bytes(),
        ),
        Step::FragmentBuffer(id, offset, index) => op(
            RGFX_OP_RENDER_SET_FRAGMENT_BUFFER,
            RgfxOpSetFragmentBuffer {
                buffer_obj_id: id,
                offset,
                index,
            }
            .as_bytes(),
        ),
        Step::FragmentTexture(id, index) => op(
            RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
            RgfxOpSetFragmentTexture {
                texture_obj_id: id,
                index,
            }
            .as_bytes(),
        ),
        Step::FragmentSampler(id) => {
            let mut body = RgfxOpSetFragmentSamplerStates {
                range_location: 0,
                range_length: 1,
            }
            .as_bytes()
            .to_vec();
            body.extend_from_slice(RgfxSamplerBinding { sampler_obj_id: id }.as_bytes());
            op(RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES, &body)
        }
        Step::Draw(primitive_type, vertex_count) => op(
            RGFX_OP_RENDER_DRAW_PRIMITIVES,
            RgfxOpDrawPrimitives {
                primitive_type,
                vertex_start: 0,
                vertex_count,
            }
            .as_bytes(),
        ),
        Step::DrawIndexed(index_count, 1) => op(
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES,
            RgfxOpDrawIndexedPrimitives {
                primitive_type: TRIANGLE,
                index_count,
                index_type: 0,
                index_buffer_obj_id: INDICES_ID,
                index_buffer_offset: 0,
            }
            .as_bytes(),
        ),
        Step::DrawIndexed(index_count, instance_count) => op(
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES,
            RgfxOpDrawIndexedPrimitivesInstances {
                primitive_type: TRIANGLE,
                index_count,
                index_type: 0,
                index_buffer_obj_id: INDICES_ID,
                index_buffer_offset: 0,
                instance_count,
            }
            .as_bytes(),
        ),
    }
}

/// The `COMMAND_BUFFER` message of command buffer `cb` of a repetition of `shape`, as the bundle
/// sends its ops ([`steps`]).
fn command_buffer(shape: Shape, cb: usize, cb_obj_id: u64) -> Vec<u8> {
    let desc = RgfxRenderPassDesc {
        color_count: 1,
        flags: RGFX_PASS_FLAG_RT_SIZE,
        render_target_width: SIDE as u32,
        render_target_height: SIDE as u32,
        ..RgfxRenderPassDesc::default()
    };
    let mut ops = Vec::new();
    for (pass, steps) in steps(shape, cb).into_iter().enumerate() {
        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: TARGET_ID,
            load_action: Shape::load(pass) as u32,
            store_action: STORE as u32,
            clear_color_bits: [0, 0, 0, 1.0f64.to_bits()],
            ..RgfxRenderPassColorAttachment::default()
        };
        let mut begin = desc.as_bytes().to_vec();
        begin.extend_from_slice(color.as_bytes());
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin));
        for step in steps {
            ops.extend(step_op(step));
        }
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    }
    let m = RgfxCommandBuffer {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_COMMAND_BUFFER,
            size: u32::try_from(RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len()).unwrap(),
            seqno: cb_obj_id,
        },
        queue_obj_id: QUEUE_ID,
        cb_obj_id,
        op_bytes: ops.len() as u64,
    };
    let mut message = m.as_bytes().to_vec();
    message.extend(ops);
    message
}

/// The committed test shaders, `tests/shaders`, under the manifest directory
/// cargo or nextest gives the test as it runs, which a run of a nextest archive on another host
/// remaps to that host's tree.
pub(super) fn test_shaders() -> std::path::PathBuf {
    std::path::PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR")
            .expect("CARGO_MANIFEST_DIR: run the tests with cargo or nextest"),
    )
    .join("../../tests/shaders")
}

/// A colour attachment of `pixel_format` that blends each fragment, its colour premultiplied,
/// over the target by its alpha: both source factors `one` (1), both destination factors
/// `oneMinusSourceAlpha` (5).
pub(super) fn over(pixel_format: u64) -> ColorAttachmentDesc {
    ColorAttachmentDesc {
        pixel_format,
        blending_enabled: true,
        source_rgb_blend_factor: 1,
        destination_rgb_blend_factor: 5,
        source_alpha_blend_factor: 1,
        destination_alpha_blend_factor: 5,
        ..ColorAttachmentDesc::default()
    }
}

/// A function of the suite's fixture `name`.
pub(super) fn fixture<P: Platform>(d: &P::Device, name: &str) -> P::Function {
    let path = test_shaders().join(format!("{name}.metallib"));
    let library = d
        .new_library(&std::fs::read(path).unwrap())
        .unwrap()
        .unwrap()
        .unwrap();
    library.new_function(OnFault::Die, name).unwrap().unwrap()
}

/// The guest's RAM `shape`'s pages slabs lie in, as `decoder`'s guest memory, and the holds on
/// it: for each slab 32 runs of 64 KiB, a run's gap apart so no two make one, every page touched
/// as a running guest's RAM is.
fn guest_pages<P: ApiPlatform>(
    platform: &Arc<P>,
    decoder: &mut GraphicsDecoder<P>,
    shape: Shape,
) -> (Arc<CoreMemoryMap<P>>, Lease, Ram) {
    let ram = guest_ram(shape.slabs() * SLAB * 2, true);
    let lease = ram.lease(platform.guest_memory(&ram.map));
    let core = CoreMemoryMap::new(Arc::clone(platform), &ram.map.to_core()).expect("a memory map");
    decoder.set_guest_memory(Arc::clone(&core), Arc::clone(&lease));
    (core, lease, ram)
}

/// The guest's pages of pages slab `slab`: 32 runs of 64 KiB, as the kext's chunks make a slab,
/// each a run's gap past the one before, so no two make one run.
fn slab_runs(slab: u64) -> Vec<RgfxPageRun> {
    (0..CHUNKS_A_SLAB)
        .map(|r| RgfxPageRun {
            address: RAM + (slab * CHUNKS_A_SLAB + r) * 2 * CHUNK,
            length: CHUNK,
        })
        .collect()
}

/// Makes `shape`'s upload chunks of kind `chunks` on `decoder` ([`Chunks`]), whose guest memory
/// holds the pages slabs' ([`guest_pages`]).
fn make_chunks<P: ApiPlatform>(
    device: &P::Device,
    decoder: &mut GraphicsDecoder<P>,
    shape: Shape,
    chunks: Chunks,
) {
    let header = |r#type| RgfxMsgHeader {
        r#type,
        size: 0,
        seqno: 0,
    };
    let made = |decoder: &mut GraphicsDecoder<P>, m: &[u8]| {
        assert_eq!(decoder.decode(device, m).unwrap(), Ok(()));
    };
    if chunks == Chunks::Buffer {
        for n in 0..shape.chunks() {
            let chunk = RgfxBufferOverHostMemory {
                header: header(RGFX_CMD_BUFFER_OVER_HOST_MEMORY),
                obj_id: CHUNK_ID + n,
                region_offset: RGFX_CONTEXT_ALLOCATIONS_OFFSET + n * CHUNK,
                length: CHUNK,
                ..RgfxBufferOverHostMemory::default()
            };
            made(decoder, chunk.as_bytes());
        }
        return;
    }
    for slab in 0..shape.slabs() {
        let gpu_address = SLAB_ADDRESS + slab * SLAB_SPAN;
        if chunks == Chunks::Heap {
            let heap = RgfxHeapOverHostMemory {
                header: header(RGFX_CMD_HEAP_OVER_HOST_MEMORY),
                obj_id: HEAP_ID + slab,
                gpu_address,
                region_offset: RGFX_CONTEXT_ALLOCATIONS_OFFSET + slab * SLAB,
                size_bytes: SLAB,
                options: TRACKED,
                heap_type: PLACEMENT,
            };
            made(decoder, heap.as_bytes());
            continue;
        }
        let block = RGFX_CONTEXT_ALLOCATIONS_OFFSET + slab * PAGES_BLOCK;
        let runs = slab_runs(slab);
        let pages = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES),
            context: 0,
            run_count: runs.len() as u32,
            block_offset: block,
            block_size: PAGES_BLOCK,
            runs_offset: block + GUEST_PAGE,
            length: SLAB,
        };
        let status = decoder.surface_pages(device, &pages, &runs, RGFX_SURFACE_PAGES_PRIVATE);
        assert_eq!(status, RGFX_STATUS_OK, "slab {slab}'s SURFACE_PAGES");
        let heap = RgfxHeapOverPages {
            header: header(RGFX_CMD_HEAP_OVER_PAGES),
            obj_id: HEAP_ID + slab,
            gpu_address,
            block_offset: block,
            block_size: PAGES_BLOCK,
            size_bytes: SLAB,
            options: TRACKED,
            heap_type: PLACEMENT,
        };
        made(decoder, heap.as_bytes());
    }
    for n in 0..shape.chunks() {
        let chunk = RgfxBufferAtOffset {
            header: header(RGFX_CMD_BUFFER_AT_OFFSET),
            obj_id: CHUNK_ID + n,
            heap_obj_id: HEAP_ID + n / CHUNKS_A_SLAB,
            offset: n % CHUNKS_A_SLAB * CHUNK,
            length: CHUNK,
            options: 0,
            reserved_34: 0,
        };
        made(decoder, chunk.as_bytes());
    }
}

/// A decoder on `P`'s system device, holding the objects [`command_buffer`] names, and the
/// channel its completions come on.
struct Bench<P: ApiPlatform> {
    shape: Shape,
    chunks: Chunks,
    platform: Arc<P>,
    device: P::Device,
    decoder: GraphicsDecoder<P>,
    completed: mpsc::Receiver<u64>,
    /// The guest's RAM the pages slabs lie in, and the holds on it, let go after the decoder.
    _guest: Option<(Arc<CoreMemoryMap<P>>, Lease, Ram)>,
}

impl<P: ApiPlatform> Bench<P> {
    fn new(shape: Shape) -> Bench<P> {
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        // Room for the chunks of any kind: a slab of the region a heap, or its pages block.
        let region_size = RGFX_CONTEXT_ALLOCATIONS_OFFSET + shape.slabs() * SLAB + RGFX_CURSOR_SPAN;
        let region = crate::platform::test_region(&*platform, region_size as usize);
        let mut decoder = GraphicsDecoder::<P>::new(Arc::clone(&platform), Arc::new(region));
        let (tx, completed) = mpsc::channel();
        let tx = reims_vgpu_vulkan::core::sync::Mutex::new(tx);
        decoder.set_completion_sink(Arc::new(move |m| {
            let _ = tx.lock().send(m.cb_obj_id);
        }));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_QUEUE_CREATE,
                size: size_of::<RgfxQueueCreate>() as u32,
                seqno: 0,
            },
            obj_id: QUEUE_ID,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(decoder.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        let asked = std::env::var("DRAW_COST_CHUNKS").ok();
        let guest = match asked.as_deref() {
            Some("heap" | "buffer") => None,
            _ => Some(guest_pages(&platform, &mut decoder, shape)),
        };
        let chunks = match asked.as_deref() {
            Some("buffer") => Chunks::Buffer,
            Some("heap") => Chunks::Heap,
            _ if decoder.surface_pages_available() => Chunks::Pages,
            _ => Chunks::Heap,
        };
        make_chunks(&device, &mut decoder, shape, chunks);
        let target = platform.texture_descriptor(&TextureDesc {
            pixel_format: BGRA8,
            width: SIDE,
            height: SIDE,
            usage: TARGET_USAGE,
            ..TextureDesc::default()
        });
        let target = device.new_texture(OnFault::Die, &target).unwrap().unwrap();
        let vertex = fixture::<P>(&device, "render_vbuf");
        let colours = [
            fixture::<P>(&device, "render_fbuf"),
            fixture::<P>(&device, "render_ftex"),
        ];
        for n in 0..PIPELINES {
            let color = if n >= 2 {
                over(BGRA8)
            } else {
                ColorAttachmentDesc {
                    pixel_format: BGRA8,
                    ..ColorAttachmentDesc::default()
                }
            };
            let pipeline = device
                .new_render_pipeline_state_full(&FullRenderPipelineDesc {
                    colors: vec![(0, color)],
                    ..FullRenderPipelineDesc::new(&vertex, Some(&colours[(n % 2) as usize]))
                })
                .unwrap()
                .unwrap();
            let handle = ObjHandle::RenderPipeline(pipeline);
            assert_eq!(decoder.insert(PIPELINE_ID + n, handle).unwrap(), Ok(()));
        }
        let small = device
            .new_render_pipeline_state_full(&FullRenderPipelineDesc {
                colors: vec![(
                    0,
                    ColorAttachmentDesc {
                        pixel_format: BGRA8,
                        ..ColorAttachmentDesc::default()
                    },
                )],
                ..FullRenderPipelineDesc::new(
                    &fixture::<P>(&device, "render_small"),
                    Some(&fixture::<P>(&device, "render_flat")),
                )
            })
            .unwrap()
            .unwrap();
        let handle = ObjHandle::RenderPipeline(small);
        assert_eq!(decoder.insert(SMALL_PIPELINE_ID, handle).unwrap(), Ok(()));
        let sampled = platform.texture_descriptor(&TextureDesc {
            pixel_format: BGRA8,
            width: TEXTURE_SIDE,
            height: TEXTURE_SIDE,
            usage: SAMPLED_USAGE,
            ..TextureDesc::default()
        });
        for n in 0..TEXTURES {
            let texture = device.new_texture(OnFault::Die, &sampled).unwrap().unwrap();
            let handle = ObjHandle::Texture(texture);
            assert_eq!(decoder.insert(TEXTURE_ID + n, handle).unwrap(), Ok(()));
        }
        let sampler = device
            .new_sampler_state(&SamplerDesc::default())
            .unwrap()
            .unwrap();
        // The indices are all 0, so the indexed draws draw no pixel.
        for id in [CONSTANTS_ID, INDICES_ID]
            .into_iter()
            .chain(MESH_ID..MESH_ID + MESHES)
        {
            let buffer = device
                .new_buffer_of_length(OnFault::Die, 4096, 0)
                .unwrap()
                .unwrap();
            let handle = ObjHandle::Buffer(buffer);
            assert_eq!(decoder.insert(id, handle).unwrap(), Ok(()));
        }
        for (id, handle) in [
            (TARGET_ID, ObjHandle::Texture(target)),
            (SAMPLER_ID, ObjHandle::Sampler(sampler)),
        ] {
            assert_eq!(decoder.insert(id, handle).unwrap(), Ok(()));
        }
        Bench {
            shape,
            chunks,
            platform,
            device,
            decoder,
            completed,
            _guest: guest,
        }
    }

    /// A buffer the decoder holds.
    fn buffer(&self, id: u64) -> &P::Buffer {
        match self.decoder.object(id) {
            Some(ObjHandle::Buffer(b)) => b,
            _ => panic!("no buffer {id}"),
        }
    }

    /// The queue, and the pass's target.
    fn queue_and_target(&self) -> (&P::CommandQueue, &P::Texture) {
        let Some(ObjHandle::CommandQueue(queue)) = self.decoder.object(QUEUE_ID) else {
            panic!("no queue");
        };
        let Some(ObjHandle::Texture(target)) = self.decoder.object(TARGET_ID) else {
            panic!("no target");
        };
        (queue, target)
    }

    /// The sampler.
    fn sampler(&self) -> &P::SamplerState {
        let Some(ObjHandle::Sampler(sampler)) = self.decoder.object(SAMPLER_ID) else {
            panic!("no sampler");
        };
        sampler
    }

    /// Each command buffer's render ops of a repetition, a list a pass, their objects looked
    /// up: made before a count starts.
    fn bound(&self) -> Vec<Vec<Vec<Bound<'_, P>>>> {
        let named = |step: Step| match step {
            Step::Pipeline(id) => match self.decoder.object(id) {
                Some(ObjHandle::RenderPipeline(p)) => Bound::Pipeline(p),
                _ => panic!("no pipeline {id}"),
            },
            Step::VertexBuffer(id, offset, index) => {
                Bound::VertexBuffer(self.buffer(id), offset, index)
            }
            Step::FragmentBuffer(id, offset, index) => {
                Bound::FragmentBuffer(self.buffer(id), offset, index)
            }
            Step::FragmentTexture(id, index) => match self.decoder.object(id) {
                Some(ObjHandle::Texture(t)) => Bound::FragmentTexture(t, index),
                _ => panic!("no texture {id}"),
            },
            Step::FragmentSampler(_) => Bound::FragmentSampler,
            Step::Draw(primitive_type, count) => Bound::Draw(primitive_type, count),
            Step::DrawIndexed(count, instances) => {
                Bound::DrawIndexed(self.buffer(INDICES_ID), count, instances)
            }
        };
        (0..self.shape.cbs)
            .map(|cb| {
                steps(self.shape, cb)
                    .into_iter()
                    .map(|pass| pass.into_iter().map(named).collect())
                    .collect()
            })
            .collect()
    }

    /// What the decoder's walk sends the platform for `bound`: each op's command, but for a
    /// `setVertexBuffer:` and the draw after it, which go with the draws beside them, as many
    /// at once as the walk holds. `samplers` is the list of the bench's one sampler.
    fn sent<'a>(
        bound: &[Bound<'a, P>],
        samplers: &'a [Option<&'a P::SamplerState>],
    ) -> Vec<Sent<'a, P>> {
        let mut sent = Vec::new();
        let mut held = Vec::new();
        let mut at = 0;
        while at < bound.len() {
            let drawn = match bound.get(at + 1) {
                Some(&Bound::Draw(primitive, count)) => {
                    Some((primitive, Vertices::Run { start: 0, count }))
                }
                Some(&Bound::DrawIndexed(buffer, count, 1)) => Some((
                    TRIANGLE,
                    Vertices::Indexed {
                        count,
                        index_type: 0,
                        buffer,
                        offset: 0,
                    },
                )),
                _ => None,
            };
            if let (Bound::VertexBuffer(buffer, offset, index), Some((primitive_type, vertices))) =
                (bound[at], drawn)
            {
                if held.len() == super::cmdbuf::DRAWS_HELD {
                    sent.push(Sent::Draws(std::mem::take(&mut held)));
                }
                held.push(VertexDraw {
                    buffer: Some(buffer),
                    offset,
                    index,
                    primitive_type,
                    vertices,
                });
                at += 2;
                continue;
            }
            if !held.is_empty() {
                sent.push(Sent::Draws(std::mem::take(&mut held)));
            }
            sent.push(Sent::Cmd(match bound[at] {
                Bound::Pipeline(p) => RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(p),
                },
                Bound::VertexBuffer(buffer, offset, index) => RenderCmd::SetVertexBuffer {
                    buffer: Some(buffer),
                    offset,
                    index,
                },
                Bound::FragmentBuffer(buffer, offset, index) => RenderCmd::SetFragmentBuffer {
                    buffer: Some(buffer),
                    offset,
                    index,
                },
                Bound::FragmentTexture(texture, index) => RenderCmd::SetFragmentTexture {
                    texture: Some(texture),
                    index,
                },
                Bound::FragmentSampler => RenderCmd::SetFragmentSamplerStates {
                    samplers,
                    range: NsRange {
                        location: 0,
                        length: 1,
                    },
                },
                Bound::Draw(primitive_type, vertex_count) => RenderCmd::DrawPrimitives {
                    primitive_type,
                    vertex_start: 0,
                    vertex_count,
                },
                Bound::DrawIndexed(index_buffer, index_count, 1) => {
                    RenderCmd::DrawIndexedPrimitives {
                        primitive_type: TRIANGLE,
                        index_count,
                        index_type: 0,
                        index_buffer,
                        index_buffer_offset: 0,
                    }
                }
                Bound::DrawIndexed(index_buffer, index_count, instance_count) => {
                    RenderCmd::DrawIndexedPrimitivesInstances {
                        primitive_type: TRIANGLE,
                        index_count,
                        index_type: 0,
                        index_buffer,
                        index_buffer_offset: 0,
                        instance_count,
                    }
                }
            }));
            at += 1;
        }
        if !held.is_empty() {
            sent.push(Sent::Draws(held));
        }
        sent
    }

    /// One repetition through the decoder: what the thread spent from the first message's take
    /// to the last one's commit.
    fn through_decoder(&mut self, messages: &[Vec<u8>]) -> Spent {
        let spent = Spent::of(|| {
            let start = counts();
            for m in messages {
                assert_eq!(self.decoder.decode(&self.device, m).unwrap(), Ok(()));
            }
            counts() - start
        });
        for _ in messages {
            self.completed
                .recv_timeout(Duration::from_secs(30))
                .expect("a command buffer never completed");
        }
        spent
    }

    /// One repetition through the platform's core traits, on the decoder's objects: what the
    /// thread spent from the first command buffer's make to the last one's commit.
    fn through_platform(&self) -> Spent {
        let o = OnFault::Die;
        let (queue, target) = self.queue_and_target();
        let samplers = [Some(self.sampler())];
        // Each command buffer's commands, made before the count starts; the draws' lists are
        // kept until it ends, so their frees fall outside it.
        let bound = self.bound();
        let mut sent: Vec<Vec<Vec<Sent<'_, P>>>> = bound
            .iter()
            .map(|cb| cb.iter().map(|b| Self::sent(b, &samplers)).collect())
            .collect();
        let mut kept = Vec::with_capacity(sent.iter().flatten().map(Vec::len).sum());
        let (tx, rx) = mpsc::channel();
        let spent = Spent::of(|| {
            let start = counts();
            for cb_sent in &mut sent {
                let cb = queue.command_buffer(o).unwrap().unwrap();
                for (p, pass_sent) in cb_sent.iter_mut().enumerate() {
                    let pass = self.platform.render_pass_descriptor();
                    let attachment = ColorAttachmentSet {
                        texture: Some(Some(target)),
                        load_action: Some(Shape::load(p)),
                        store_action: Some(STORE),
                        ..ColorAttachmentSet::default()
                    };
                    pass.set_color_attachment(o, 0, &attachment).unwrap();
                    let e = cb.render_encoder(o, &pass).unwrap().unwrap();
                    e.encoding(|| {
                        for s in pass_sent.drain(..) {
                            match s {
                                Sent::Cmd(cmd) => e.encode(o, cmd).unwrap().go_on(),
                                Sent::Draws(draws) => {
                                    e.encode_draws(o, &draws).unwrap().go_on();
                                    kept.push(draws);
                                }
                            }
                        }
                    });
                    e.encode(o, RenderCmd::EndEncoding).unwrap().go_on();
                }
                let tx = tx.clone();
                cb.add_completed_handler(o, Box::new(move |_| tx.send(()).unwrap()))
                    .unwrap();
                cb.commit(o).unwrap();
            }
            counts() - start
        });
        for _ in 0..self.shape.cbs {
            rx.recv_timeout(Duration::from_secs(30))
                .expect("a command buffer never completed");
        }
        spent
    }
}

/// A render op of [`Step`]'s with its objects looked up.
enum Bound<'a, P: Platform> {
    Pipeline(&'a P::RenderPipeline),
    VertexBuffer(&'a P::Buffer, u64, u64),
    FragmentBuffer(&'a P::Buffer, u64, u64),
    FragmentTexture(&'a P::Texture, u64),
    FragmentSampler,
    Draw(u64, u64),
    DrawIndexed(&'a P::Buffer, u64, u64),
}

impl<P: Platform> Clone for Bound<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for Bound<'_, P> {}

/// What the decoder's walk sends the platform ([`Bench::sent`]): a command, or draws together.
enum Sent<'a, P: Platform> {
    Cmd(RenderCmd<'a, P>),
    Draws(Vec<VertexDraw<'a, P>>),
}

/// One repetition through the platform's runtime alone, on `bench`'s objects: the calls the
/// platform makes of it for each command, in their order, their arguments in the runtime's own
/// types and the two passes' descriptors made before the count. What the thread spent from the
/// first command buffer's make to the last one's commit.
fn through_runtime(bench: &Bench<reims_vgpu_vulkan::RtPlatform>) -> Spent {
    use metal2vulkan_runtime::{IndexBuffer, IndexType, PrimitiveType};
    let small = |v: u64| u32::try_from(v).unwrap();
    let primitive = |raw| match raw {
        TRIANGLE => PrimitiveType::Triangle,
        _ => PrimitiveType::TriangleStrip,
    };
    let (queue, target) = bench.queue_and_target();
    let passes = [0, 1].map(|p| {
        let pass = bench.platform.render_pass_descriptor();
        let attachment = ColorAttachmentSet {
            texture: Some(Some(target)),
            load_action: Some(Shape::load(p)),
            store_action: Some(STORE),
            ..ColorAttachmentSet::default()
        };
        pass.set_color_attachment(OnFault::Die, 0, &attachment)
            .unwrap();
        pass.rt_pass().unwrap()
    });
    let sampler = bench.sampler().rt();
    let bound = bench.bound();
    let (tx, rx) = mpsc::channel();
    let spent = Spent::of(|| {
        let start = counts();
        for cb_bound in &bound {
            let cb = queue.rt().command_buffer().unwrap();
            for (p, pass_bound) in cb_bound.iter().enumerate() {
                let mut e = cb.render_command_encoder(&passes[p.min(1)]).unwrap();
                for &b in pass_bound {
                    match b {
                        Bound::Pipeline(p) => e.set_render_pipeline_state(p.rt()),
                        Bound::VertexBuffer(buffer, offset, index) => {
                            e.set_vertex_buffer(Some(buffer.rt()), offset, small(index))
                        }
                        Bound::FragmentBuffer(buffer, offset, index) => {
                            e.set_fragment_buffer(Some(buffer.rt()), offset, small(index))
                        }
                        Bound::FragmentTexture(texture, index) => {
                            e.set_fragment_texture(Some(texture.rt()), small(index))
                        }
                        Bound::FragmentSampler => e.set_fragment_sampler_state(Some(sampler), 0),
                        Bound::Draw(kind, count) => {
                            e.draw_primitives(primitive(kind), 0, small(count), 1, 0)
                        }
                        Bound::DrawIndexed(buffer, count, instances) => {
                            let indices = IndexBuffer {
                                buffer: buffer.rt(),
                                offset: 0,
                                index_type: IndexType::UInt16,
                            };
                            let (count, instances) = (small(count), small(instances));
                            e.draw_indexed_primitives(
                                PrimitiveType::Triangle,
                                count,
                                indices,
                                instances,
                                0,
                                0,
                            )
                        }
                    }
                    .unwrap();
                }
                e.end_encoding();
            }
            let tx = tx.clone();
            cb.add_completed_handler(move |_| tx.send(()).unwrap())
                .unwrap();
            cb.commit().unwrap();
        }
        counts() - start
    });
    for _ in 0..bench.shape.cbs {
        rx.recv_timeout(Duration::from_secs(30))
            .expect("a command buffer never completed");
    }
    spent
}

/// The median, lowest and highest of `values`.
pub(super) fn spread(values: &mut [f64]) -> [f64; 3] {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let median = if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    };
    [median, values[0], values[n - 1]]
}

/// Runs the paths of `bench`, `runtime` the platform's runtime alone, and prints each one's figures
/// a draw.
#[allow(clippy::disallowed_methods)] // a measurement: real time decides how long a profile runs
fn measure<P: ApiPlatform>(name: &str, mut bench: Bench<P>, runtime: fn(&Bench<P>) -> Spent) {
    let runs: usize = std::env::var("DRAW_COST_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9);
    let only = std::env::var("DRAW_COST_ONLY").ok();
    let only = only.as_deref();
    let seconds: Option<u64> = std::env::var("DRAW_COST_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok());
    let shape = bench.shape;
    let mut seqno = 0x1000u64;
    let mut messages = || {
        (0..shape.cbs)
            .map(|cb| {
                seqno += 1;
                command_buffer(shape, cb, seqno)
            })
            .collect::<Vec<_>>()
    };
    let _pool = reims_vgpu_vulkan::core::rt::Pool::here();
    // On a Mac, the thread asks for the performance cores, which an efficiency core's slower
    // draws would otherwise mix into the figures.
    #[cfg(target_os = "macos")]
    // SAFETY: sets this thread's own class, which takes no pointer.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
    let a_draw = |s: Spent, reps: u64| {
        s.figures()
            .map(|v| v as f64 / (reps * (shape.cbs * shape.draws) as u64) as f64)
    };
    let paths = ["decoder", "platform", "runtime"];
    // Whether path `p` runs; the decoder's alone is fed messages, made before its span.
    let runs_path = |p: usize| only.is_none_or(|o| o == paths[p]);
    if let Some(seconds) = seconds {
        let until = Instant::now() + Duration::from_secs(seconds);
        let mut reps = 0u64;
        let mut spent = Spent::default();
        while Instant::now() < until {
            spent += match only {
                Some("platform") => bench.through_platform(),
                Some("runtime") => runtime(&bench),
                _ => bench.through_decoder(&messages()),
            };
            reps += 1;
        }
        let [ns, instructions, cycles, allocations, frees] = a_draw(spent, reps);
        println!(
            "{name}: {} for {seconds} s: {reps} repetitions, a draw {ns:.1} ns, {instructions:.0} \
             instructions, {cycles:.0} cycles, {allocations:.2} allocations, {frees:.2} frees, the \
             upload chunks {:?}",
            only.unwrap_or("decoder"),
            bench.chunks,
        );
        return;
    }
    // Each path's figures a draw, by run.
    let mut seen: [Vec<[f64; 5]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for _ in 0..runs {
        let mut totals = [Spent::default(); 3];
        for rep in 0..WARM + REPS {
            let mut spent = [Spent::default(); 3];
            if runs_path(0) {
                spent[0] = bench.through_decoder(&messages());
            }
            if runs_path(1) {
                spent[1] = bench.through_platform();
            }
            if runs_path(2) {
                spent[2] = runtime(&bench);
            }
            if rep >= WARM {
                for (t, s) in totals.iter_mut().zip(spent) {
                    *t += s;
                }
            }
        }
        for (seen, total) in seen.iter_mut().zip(totals) {
            seen.push(a_draw(total, REPS as u64));
        }
    }
    let ops: usize = steps(shape, 0).iter().map(|p| p.len() + 2).sum();
    println!(
        "{name}: a draw on the decoding thread, median [lowest, highest] of {runs} runs of {REPS} \
         repetitions of {} command buffers of {} draws of {:?} in {} passes, {ops} ops (a command \
         buffer's: {} times as much), the upload chunks {:?}",
        shape.cbs, shape.draws, shape.stream, shape.passes, shape.draws, bench.chunks,
    );
    for (f, figure) in SPENT_FIGURES.iter().enumerate() {
        // The counters are 0 where the host gives none; the allocator's calls are counted
        // everywhere, and may be none.
        let calls = f >= FIGURES.len();
        let mut medians = [None; 3];
        for (p, path) in paths.iter().enumerate() {
            let mut values: Vec<f64> = seen[p].iter().map(|v| v[f]).collect();
            if !runs_path(p) || (!calls && values.iter().all(|&v| v == 0.0)) {
                continue;
            }
            let [median, lowest, highest] = spread(&mut values);
            medians[p] = Some(median);
            println!("  {figure:>12} {path:>9}: {median:9.1} [{lowest:.1}, {highest:.1}]");
        }
        for (p, below) in paths.iter().enumerate().skip(1) {
            if let (Some(above), Some(median)) = (medians[p - 1], medians[p]) {
                println!(
                    "  {figure:>12} {} above {below}: {:.1}",
                    paths[p - 1],
                    above - median
                );
            }
        }
    }
}

/// The mc shapes' command buffers: in `mc`, 92 passes of 3 draws, each pass's ops beginning with
/// its pipeline and constant buffers; in `mc1`, the same ops in one pass. The other shapes keep
/// one pass, `draws.10k`'s under the bench's pipeline.
#[test]
fn the_mc_shapes_cut_their_draws_into_passes() {
    let draws = |pass: &Vec<Step>| {
        (pass.iter())
            .filter(|s| matches!(s, Step::Draw(..) | Step::DrawIndexed(..)))
            .count()
    };
    let mc = steps(Shape::MC, 0);
    assert_eq!(mc.len(), 92);
    for pass in &mc {
        assert_eq!(draws(pass), 3);
        assert!(matches!(pass[0], Step::Pipeline(PIPELINE_ID)));
    }
    let mc1 = steps(Shape::MC1, 0);
    assert_eq!(mc1.len(), 1);
    assert_eq!(mc1[0].len(), mc.iter().map(Vec::len).sum::<usize>());
    for shape in [
        Shape::TEN_K,
        Shape::MANY,
        Shape::WS,
        Shape::FISH,
        Shape::GAME,
    ] {
        let one = steps(shape, 0);
        assert_eq!(one.len(), 1);
        assert_eq!(draws(&one[0]), shape.draws);
    }
    // `draws.10k`'s stream runs under the bench's own pipeline.
    assert!(matches!(
        steps(Shape::TEN_K, 0)[0][..2],
        [
            Step::Pipeline(SMALL_PIPELINE_ID),
            Step::FragmentBuffer(CONSTANTS_ID, 0, 0)
        ]
    ));
}

/// A pages slab is 32 runs of 64 KiB of the guest's RAM, as the kext's chunks make the bundle's
/// 2 MiB slab, no two of them one run, inside the RAM [`guest_pages`] maps; its block holds their
/// list after its first page; and each command buffer's chunks lie in the shape's slabs, 32 a
/// slab, at their 64 KiB offsets.
#[test]
fn pages_slabs_are_the_bundle_s() {
    for shape in [
        Shape::TEN_K,
        Shape::MANY,
        Shape::WS,
        Shape::MC,
        Shape::FISH,
        Shape::GAME,
    ] {
        let ram = shape.slabs() * SLAB * 2;
        for slab in 0..shape.slabs() {
            let runs = slab_runs(slab);
            assert_eq!(runs.len() as u64, CHUNKS_A_SLAB);
            assert_eq!(runs.iter().map(|r| r.length).sum::<u64>(), SLAB);
            for pair in runs.windows(2) {
                assert!(
                    pair[0].address + pair[0].length < pair[1].address,
                    "{pair:?}"
                );
            }
            let last = runs.last().unwrap();
            assert!(last.address + last.length <= RAM + ram);
        }
        assert!(GUEST_PAGE + CHUNKS_A_SLAB * size_of::<RgfxPageRun>() as u64 <= PAGES_BLOCK);
        assert!(shape.chunks() <= shape.slabs() * CHUNKS_A_SLAB);
        assert!(shape.slabs() * PAGES_BLOCK <= shape.slabs() * SLAB);
    }
    // A heap's pin holds its pages, one 16 KiB guard page and the rounding up to 32 KiB.
    assert_eq!(SLAB_SPAN, (SLAB + 0x4000).next_multiple_of(0x8000));
}

/// On the rt platform: the decoder, the platform and its runtime alone, whose gaps are the
/// decoder's share and the platform's.
#[test]
#[ignore = "a measurement, run by hand in a release build holding the GPU: prints a draw's cost"]
fn on_rt_draw_cost() {
    let bench = Bench::<reims_vgpu_vulkan::RtPlatform>::new(Shape::chosen());
    measure("rt", bench, through_runtime);
}
