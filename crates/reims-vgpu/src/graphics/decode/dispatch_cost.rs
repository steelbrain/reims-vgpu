//! What a compute dispatch costs the thread that decodes it, through the decoder as a queue's ring
//! hands it a `COMMAND_BUFFER`, against the same commands sent through the platform's core traits,
//! on the rt platform. A measurement, run by hand in a release build, in a potluck job holding the
//! host's GPU (`--gpu`: `cargo nextest run -p reims-vgpu --release --run-ignored only -E
//! 'test(dispatch_cost)' --no-capture`).
//!
//! Its default shape is Geekbench 7's Fluid Simulation as the trace of a timed pass on a Radeon
//! 780M counted it (perfscout4's gbr-780m, its 20 big command buffers): a command buffer of 2,600
//! compute encoders of one dispatch each. The trace names neither the dispatches' bindings nor
//! their sizes, so each encoder here binds what a kernel over a grid of textures with its
//! parameters as bytes would: its pipeline state, two textures, a sampler, an output buffer and
//! 16 bytes of `setBytes:`, which the bundle sends as a `setBuffers:` of one upload chunk at its
//! next 64-byte offset (a 64 KiB `BUFFER_OVER_HOST_MEMORY` chunk of the region, 1,021 dispatches
//! a chunk), then dispatches one threadgroup of 32 threads ([`Shape`]). The command buffers of a
//! repetition go back to back and are then waited for. Each path's figures are the thread's CPU
//! time, instructions and cycles a dispatch, from the first command buffer's begin to the last
//! one's commit: the decoder's include the message's take, its walk and its commit with the
//! decoder's handlers; the gap between the paths is the decoder's share.
//!
//! Each path's latency too: a repetition's wall time from its first command buffer's begin to its
//! last one's completion, which the guest waits for before it commits the next. The decoder's
//! messages are a process's, of context 0, as a queue's ring hands them, so its walk commits a
//! command buffer in parts where it may ([`super::split`]); the platform's path commits its whole.
//!
//! The environment picks what runs: `DISPATCH_COST_SHAPE` the shape (`fluid`, the default; `one`,
//! the same dispatches in one encoder, each after its bindings, whose gap to `fluid` is what an
//! encoder a dispatch costs; `small`, 64 command buffers of 5 encoders, the median of the pass's
//! other command buffers; `heavy`, `fluid` with dispatches whose GPU work outlasts their walk;
//! `long`, `heavy` with a first dispatch of `DISPATCH_COST_FIRST` times (64) the others' threads;
//! or `long-light`, `fluid` after that same first dispatch, whose GPU work then does not),
//! `DISPATCH_COST_RUNS` the runs (5), `DISPATCH_COST_ONLY` one path, for a profile of it
//! (`decoder` or `platform`), `DISPATCH_COST_SECONDS` a time to keep running that path
//! for, so a sampling profiler can attach, and `DISPATCH_COST_SPLIT_US` how long a part of a
//! command buffer is walked before the walk commits it (the decoder's own `SPLIT_AFTER` where
//! unset; one longer than the walk keeps it whole).

use std::cell::Cell;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use reims_vgpu_graphics::ops::compute::{
    RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RGFX_OP_COMPUTE_SET_BUFFERS,
    RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RGFX_OP_COMPUTE_SET_SAMPLER_STATES,
    RGFX_OP_COMPUTE_SET_TEXTURE, RgfxBufferBinding, RgfxComputeOpDispatchThreadgroups,
    RgfxOpBindRange, RgfxOpSetPipelineState, RgfxOpSetTexture, RgfxSamplerBinding,
};
use reims_vgpu_graphics::ops::{
    RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END,
    RgfxCommandBuffer, RgfxOpHeader,
};
use reims_vgpu_graphics::wire::{
    RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_QUEUE_CREATE,
    RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CURSOR_SPAN, RgfxBufferOverHostMemory, RgfxMsgHeader,
    RgfxQueueCreate,
};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::Library as _;
use reims_vgpu_vulkan::core::platform::types::{MtlSize, NsRange};
use reims_vgpu_vulkan::core::platform::values::{ComputePassDesc, SamplerDesc, TextureDesc};
use zerocopy::IntoBytes;

use super::draw_cost::{Counts, FIGURES, counts, spread, test_shaders};
use super::{GraphicsDecoder, ObjHandle};
use crate::platform::ApiPlatform;

/// How a repetition's work is cut: `cbs` command buffers, committed back to back and then waited
/// for, each of `dispatches` dispatches in `encoders` compute encoders of as many each, each
/// dispatch of `groups` threadgroups, but a command buffer's first of `first` rows of
/// [`HEAVY_GROUPS`] where that is not 0.
#[derive(Debug, Clone, Copy)]
struct Shape {
    cbs: usize,
    dispatches: usize,
    encoders: usize,
    groups: u64,
    first: u64,
}

impl Shape {
    /// Fluid Simulation's big command buffers: 2,600 encoders of one dispatch.
    const FLUID: Shape = Shape {
        cbs: 1,
        dispatches: 2600,
        encoders: 2600,
        groups: 1,
        first: 0,
    };
    /// Fluid's command buffer whose GPU work outlasts its walk, as Fluid Simulation's does on a
    /// Radeon 780M (perfscout4's gbr-780m: about 200 µs of the GPU's a dispatch against a walk of
    /// 12 to 20 µs): each dispatch of [`HEAVY_GROUPS`] threadgroups.
    const HEAVY: Shape = Shape {
        groups: HEAVY_GROUPS,
        ..Shape::FLUID
    };
    /// The same dispatches in one encoder.
    const ONE: Shape = Shape {
        encoders: 1,
        ..Shape::FLUID
    };
    /// The pass's other command buffers: 64 of 5 encoders of one dispatch.
    const SMALL: Shape = Shape {
        cbs: 64,
        dispatches: 5,
        encoders: 5,
        groups: 1,
        first: 0,
    };

    /// The heavy one with a first dispatch that alone runs long on the GPU.
    const LONG: Shape = Shape {
        first: 64,
        ..Shape::HEAVY
    };

    /// Fluid's command buffer after that first dispatch.
    const LONG_LIGHT: Shape = Shape {
        first: Shape::LONG.first,
        ..Shape::FLUID
    };

    /// The shape `DISPATCH_COST_SHAPE` names: `one`, `small`, `heavy`, `long`, `long-light` or, by
    /// default, `fluid`.
    fn chosen() -> Shape {
        let first = (std::env::var("DISPATCH_COST_FIRST").ok()).and_then(|v| v.parse().ok());
        match std::env::var("DISPATCH_COST_SHAPE").as_deref() {
            Ok("one") => Shape::ONE,
            Ok("small") => Shape::SMALL,
            Ok("heavy") => Shape::HEAVY,
            Ok("long") => Shape {
                first: first.unwrap_or(Shape::LONG.first),
                ..Shape::LONG
            },
            Ok("long-light") => Shape {
                first: first.unwrap_or(Shape::LONG.first),
                ..Shape::LONG_LIGHT
            },
            _ => Shape::FLUID,
        }
    }

    /// The threadgroups of dispatch `dispatch` of a command buffer, a row's and the rows.
    fn grid(self, dispatch: usize) -> (u64, u64) {
        match (dispatch, self.first) {
            (0, 1..) => (HEAVY_GROUPS, self.first),
            _ => (self.groups, 1),
        }
    }

    /// The upload chunks a command buffer's bytes take.
    fn chunks_a_cb(self) -> u64 {
        (self.dispatches as u64).div_ceil(SLOTS_A_CHUNK)
    }

    /// The chunks the region holds: a repetition's command buffers each take their own.
    fn chunks(self) -> u64 {
        self.chunks_a_cb() * self.cbs as u64
    }
}

/// Repetitions a run times, after [`WARM`] repetitions.
const REPS: usize = 6;
const WARM: usize = 2;
/// An upload chunk's bytes, and the alignment of each dispatch's bytes in it (the bundle's
/// `kUploadChunkSize` and `kUploadAlign`).
const CHUNK: u64 = 0x1_0000;
const ALIGN: u64 = 64;
/// The dispatches whose bytes a chunk holds: each has 192 bytes of the chunk free behind it (the
/// bundle's `kUploadSlack`).
const SLOTS_A_CHUNK: u64 = (CHUNK - 256) / ALIGN + 1;
/// The object ids: the queue, the pipeline, the two textures, the sampler, the output buffer,
/// then the chunks from [`CHUNK_ID`].
const QUEUE_ID: u64 = 1;
const PIPELINE_ID: u64 = 2;
const TEXTURE_ID: u64 = 3;
const SAMPLER_ID: u64 = 5;
const OUTPUT_ID: u64 = 6;
const CHUNK_ID: u64 = 0x100;
/// `MTLPixelFormatRGBA8Unorm`, `MTLTextureUsageShaderRead`, and a texture's side.
const RGBA8: u64 = 70;
const SAMPLED_USAGE: u64 = 1;
const SIDE: u64 = 64;
/// The threads of the threadgroup each dispatch runs.
const THREADS: u64 = 32;
/// The threadgroups of each dispatch of [`Shape::HEAVY`]: a million threads, each sampling a
/// texel and writing 4 bytes of the output buffer.
const HEAVY_GROUPS: u64 = 32768;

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

/// The chunk and offset of the bytes of dispatch `dispatch` of command buffer `cb`.
fn upload_at(shape: Shape, cb: usize, dispatch: usize) -> (u64, u64) {
    let slot = dispatch as u64;
    (
        CHUNK_ID + cb as u64 * shape.chunks_a_cb() + slot / SLOTS_A_CHUNK,
        slot % SLOTS_A_CHUNK * ALIGN,
    )
}

/// One compute op of a command buffer's, by the ids of the objects it names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// The encoder's begin.
    Begin,
    /// `setComputePipelineState:`.
    Pipeline,
    /// `setTexture:atIndex:` of a texture at an index.
    Texture(u64, u64),
    /// `setSamplerState:atIndex:` at index 0, which the bundle sends as a range of one.
    Sampler,
    /// `setBuffer:offset:atIndex:` (or `setBytes:length:atIndex:`, an upload chunk at its offset),
    /// which the bundle sends as a `setBuffers:` of one.
    Buffer(u64, u64, u64),
    /// `dispatchThreadgroups:threadsPerThreadgroup:` of so many threadgroups a row, and rows.
    Dispatch(u64, u64),
    /// The encoder's end.
    End,
}

/// Command buffer `cb`'s ops, of a repetition of `shape`: each encoder's begin, then each of its
/// dispatches after its bindings, then its end.
fn steps(shape: Shape, cb: usize) -> Vec<Step> {
    assert!(shape.dispatches.is_multiple_of(shape.encoders));
    let a_encoder = shape.dispatches / shape.encoders;
    let mut steps = Vec::new();
    for dispatch in 0..shape.dispatches {
        if dispatch.is_multiple_of(a_encoder) {
            steps.push(Step::Begin);
        }
        let (chunk, offset) = upload_at(shape, cb, dispatch);
        steps.extend([
            Step::Pipeline,
            Step::Texture(TEXTURE_ID, 0),
            Step::Texture(TEXTURE_ID + 1, 1),
            Step::Sampler,
            Step::Buffer(OUTPUT_ID, 0, 0),
            Step::Buffer(chunk, offset, 1),
            Step::Dispatch(shape.grid(dispatch).0, shape.grid(dispatch).1),
        ]);
        if (dispatch + 1).is_multiple_of(a_encoder) {
            steps.push(Step::End);
        }
    }
    steps
}

/// The op the bundle sends for `step`.
fn step_op(step: Step) -> Vec<u8> {
    match step {
        Step::Begin => op(RGFX_OP_ENCODER_BEGIN_COMPUTE, &[]),
        Step::End => op(RGFX_OP_ENCODER_END, &[]),
        Step::Pipeline => op(
            RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
            RgfxOpSetPipelineState {
                pipeline_obj_id: PIPELINE_ID,
            }
            .as_bytes(),
        ),
        Step::Texture(id, index) => op(
            RGFX_OP_COMPUTE_SET_TEXTURE,
            RgfxOpSetTexture {
                texture_obj_id: id,
                index,
            }
            .as_bytes(),
        ),
        Step::Sampler => {
            let mut body = RgfxOpBindRange {
                location: 0,
                length: 1,
            }
            .as_bytes()
            .to_vec();
            body.extend_from_slice(
                RgfxSamplerBinding {
                    sampler_obj_id: SAMPLER_ID,
                }
                .as_bytes(),
            );
            op(RGFX_OP_COMPUTE_SET_SAMPLER_STATES, &body)
        }
        Step::Buffer(id, offset, index) => {
            let mut body = RgfxOpBindRange {
                location: index,
                length: 1,
            }
            .as_bytes()
            .to_vec();
            body.extend_from_slice(
                RgfxBufferBinding {
                    buffer_obj_id: id,
                    offset,
                }
                .as_bytes(),
            );
            op(RGFX_OP_COMPUTE_SET_BUFFERS, &body)
        }
        Step::Dispatch(groups, rows) => op(
            RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS,
            RgfxComputeOpDispatchThreadgroups {
                threadgroups_width: groups,
                threadgroups_height: rows,
                threadgroups_depth: 1,
                threads_width: THREADS,
                threads_height: 1,
                threads_depth: 1,
            }
            .as_bytes(),
        ),
    }
}

/// The `COMMAND_BUFFER` message of command buffer `cb` of a repetition of `shape`, as the bundle
/// sends its ops ([`steps`]).
fn command_buffer(shape: Shape, cb: usize, cb_obj_id: u64) -> Vec<u8> {
    let ops: Vec<u8> = (steps(shape, cb).into_iter())
        .flat_map(|step| step_op(step))
        .collect();
    let m = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(
            RGFX_CMD_COMMAND_BUFFER,
            RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len(),
            cb_obj_id,
        ),
        queue_obj_id: QUEUE_ID,
        cb_obj_id,
        op_bytes: ops.len() as u64,
    };
    let mut message = m.as_bytes().to_vec();
    message.extend(ops);
    message
}

/// A decoder on `P`'s system device, holding the objects [`command_buffer`] names, and the
/// channel its completions come on.
struct Bench<P: ApiPlatform> {
    shape: Shape,
    device: P::Device,
    decoder: GraphicsDecoder<P>,
    completed: mpsc::Receiver<u64>,
    /// The last repetition's latency, of whichever path ran it.
    latency: Cell<Duration>,
}

impl<P: ApiPlatform> Bench<P> {
    fn new(shape: Shape) -> Bench<P> {
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let region_size =
            RGFX_CONTEXT_ALLOCATIONS_OFFSET + shape.chunks() * CHUNK + RGFX_CURSOR_SPAN;
        let region = crate::platform::test_region(&*platform, region_size as usize);
        let mut decoder = GraphicsDecoder::<P>::new(Arc::clone(&platform), Arc::new(region));
        let (tx, completed) = mpsc::channel();
        let tx = reims_vgpu_vulkan::core::sync::Mutex::new(tx);
        decoder.set_completion_sink(Arc::new(move |m| {
            let _ = tx.lock().send(m.cb_obj_id);
        }));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: QUEUE_ID,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(decoder.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        for n in 0..shape.chunks() {
            let chunk = RgfxBufferOverHostMemory {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
                    size_of::<RgfxBufferOverHostMemory>(),
                    0,
                ),
                obj_id: CHUNK_ID + n,
                region_offset: RGFX_CONTEXT_ALLOCATIONS_OFFSET + n * CHUNK,
                length: CHUNK,
                ..RgfxBufferOverHostMemory::default()
            };
            assert_eq!(decoder.decode(&device, chunk.as_bytes()).unwrap(), Ok(()));
        }
        let library = device
            .new_library(&std::fs::read(test_shaders().join("compute_sample.metallib")).unwrap())
            .unwrap()
            .unwrap();
        let kernel = library.new_function("sample_k").unwrap();
        let pipeline = device
            .new_compute_pipeline_state_for_function(Some(&kernel))
            .unwrap()
            .unwrap();
        let sampled = platform.texture_descriptor(&TextureDesc {
            pixel_format: RGBA8,
            width: SIDE,
            height: SIDE,
            usage: SAMPLED_USAGE,
            ..TextureDesc::default()
        });
        for n in 0..2 {
            let texture = device.new_texture(&sampled).unwrap();
            let handle = ObjHandle::Texture(texture);
            decoder.insert(TEXTURE_ID + n, handle).unwrap();
        }
        let sampler = device.new_sampler_state(&SamplerDesc::default()).unwrap();
        let output = device
            .new_buffer_of_length(THREADS * shape.groups.max(shape.grid(0).0) * 4, 0)
            .unwrap();
        for (id, handle) in [
            (PIPELINE_ID, ObjHandle::ComputePipeline(pipeline)),
            (SAMPLER_ID, ObjHandle::Sampler(sampler)),
            (OUTPUT_ID, ObjHandle::Buffer(output)),
        ] {
            decoder.insert(id, handle).unwrap();
        }
        // Its messages are a process's, in context 0, whose objects the ids above are.
        decoder.set_context(Some(0));
        // Its walks paced as a lane's thread's are ([`super::split`], "How far ahead of the GPU").
        decoder.set_pace_anywhere(true);
        let split_us = std::env::var("DISPATCH_COST_SPLIT_US").ok();
        if let Some(us) = split_us.and_then(|v| v.parse().ok()) {
            decoder.set_split_after(Some(Duration::from_micros(us)));
        }
        Bench {
            shape,
            device,
            decoder,
            completed,
            latency: Cell::new(Duration::ZERO),
        }
    }

    /// The queue.
    fn queue(&self) -> &P::CommandQueue {
        let Some(ObjHandle::CommandQueue(queue)) = self.decoder.object(QUEUE_ID) else {
            panic!("no queue");
        };
        queue
    }

    /// Each command buffer's ops of a repetition, their objects looked up: made before a count
    /// starts.
    fn bound(&self) -> Vec<Vec<Bound<'_, P>>> {
        let named = |step: Step| match (
            step,
            self.decoder.object(match step {
                Step::Pipeline => PIPELINE_ID,
                Step::Texture(id, _) | Step::Buffer(id, _, _) => id,
                Step::Sampler => SAMPLER_ID,
                Step::Begin | Step::Dispatch(..) | Step::End => 0,
            }),
        ) {
            (Step::Begin, _) => Bound::Begin,
            (Step::End, _) => Bound::End,
            (Step::Dispatch(groups, rows), _) => Bound::Dispatch(groups, rows),
            (Step::Pipeline, Some(ObjHandle::ComputePipeline(p))) => Bound::Pipeline(p),
            (Step::Texture(_, index), Some(ObjHandle::Texture(t))) => Bound::Texture(t, index),
            (Step::Sampler, Some(ObjHandle::Sampler(s))) => Bound::Sampler(s),
            (Step::Buffer(_, offset, index), Some(ObjHandle::Buffer(b))) => {
                Bound::Buffer(b, offset, index)
            }
            (step, _) => panic!("no object for {step:?}"),
        };
        (0..self.shape.cbs)
            .map(|cb| steps(self.shape, cb).into_iter().map(named).collect())
            .collect()
    }

    /// One repetition through the decoder: the thread's CPU time from the first message's take
    /// to the last one's commit.
    #[allow(clippy::disallowed_methods)] // a measurement: real time is what it measures
    fn through_decoder(&mut self, messages: &[Vec<u8>]) -> Counts {
        let began = Instant::now();
        let start = counts();
        for m in messages {
            assert_eq!(self.decoder.decode(&self.device, m).unwrap(), Ok(()));
        }
        let spent = counts() - start;
        for _ in messages {
            self.completed
                .recv_timeout(Duration::from_secs(30))
                .expect("a command buffer never completed");
        }
        self.latency.set(began.elapsed());
        spent
    }

    /// One repetition through the platform's core traits, on the decoder's objects, each op's
    /// command as the decoder sends it.
    #[allow(clippy::disallowed_methods)] // a measurement: real time is what it measures
    fn through_platform(&self) -> Counts {
        let queue = self.queue();
        let bound = self.bound();
        let (tx, rx) = mpsc::channel();
        let began = Instant::now();
        let start = counts();
        for cb_bound in &bound {
            let cb = queue.command_buffer().unwrap();
            let mut enc = None;
            for &b in cb_bound {
                if let Bound::Begin = b {
                    enc = cb.compute_encoder_for_pass(&ComputePassDesc::default());
                    continue;
                }
                let e = enc.as_ref().unwrap();
                match b {
                    Bound::Begin => unreachable!(),
                    Bound::End => {
                        e.encode(ComputeCmd::EndEncoding).go_on();
                        enc = None;
                    }
                    Bound::Pipeline(p) => e
                        .encode(ComputeCmd::SetComputePipelineState { state: Some(p) })
                        .go_on(),
                    Bound::Texture(t, index) => e
                        .encode(ComputeCmd::SetTexture {
                            texture: Some(t),
                            index,
                        })
                        .go_on(),
                    Bound::Sampler(s) => e
                        .encode(ComputeCmd::SetSamplerStates {
                            samplers: &[Some(s)],
                            range: NsRange::new(0, 1),
                        })
                        .go_on(),
                    Bound::Buffer(buffer, offset, index) => e
                        .encode(ComputeCmd::SetBuffers {
                            buffers: &[Some(buffer)],
                            offsets: &[offset],
                            range: NsRange::new(index, 1),
                        })
                        .go_on(),
                    Bound::Dispatch(groups, rows) => e
                        .encode(ComputeCmd::DispatchThreadgroups {
                            threadgroups_per_grid: MtlSize::new(groups, rows, 1),
                            threads_per_threadgroup: MtlSize::new(THREADS, 1, 1),
                        })
                        .go_on(),
                }
            }
            let tx = tx.clone();
            cb.add_completed_handler(Box::new(move |_| tx.send(()).unwrap()));
            cb.commit().unwrap();
        }
        let spent = counts() - start;
        for _ in 0..self.shape.cbs {
            rx.recv_timeout(Duration::from_secs(30))
                .expect("a command buffer never completed");
        }
        self.latency.set(began.elapsed());
        spent
    }
}

/// A compute op of [`Step`]'s with its objects looked up.
enum Bound<'a, P: Platform> {
    Begin,
    Pipeline(&'a P::ComputePipeline),
    Texture(&'a P::Texture, u64),
    Sampler(&'a P::SamplerState),
    Buffer(&'a P::Buffer, u64, u64),
    Dispatch(u64, u64),
    End,
}

impl<P: Platform> Clone for Bound<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for Bound<'_, P> {}

/// Runs the paths of `bench` and prints each one's figures a dispatch.
#[allow(clippy::disallowed_methods)] // a measurement: real time decides how long a profile runs
fn measure<P: ApiPlatform>(name: &str, mut bench: Bench<P>) {
    let runs: usize = std::env::var("DISPATCH_COST_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let only = std::env::var("DISPATCH_COST_ONLY").ok();
    let only = only.as_deref();
    let seconds: Option<u64> = std::env::var("DISPATCH_COST_SECONDS")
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
    let _pool = reims_vgpu_vulkan::core::work::Pool::here();
    // On a Mac, the thread asks for the performance cores, which an efficiency core's slower
    // dispatches would otherwise mix into the figures.
    #[cfg(target_os = "macos")]
    // SAFETY: sets this thread's own class, which takes no pointer.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
    let a_dispatch = |c: Counts, reps: u64| {
        c.0.map(|v| v as f64 / (reps * (shape.cbs * shape.dispatches) as u64) as f64)
    };
    if let Some(seconds) = seconds {
        let until = Instant::now() + Duration::from_secs(seconds);
        let mut reps = 0u64;
        let mut spent = Counts::default();
        while Instant::now() < until {
            let m = messages();
            spent += match only {
                Some("platform") => bench.through_platform(),
                _ => bench.through_decoder(&m),
            };
            reps += 1;
        }
        let [ns, instructions, cycles] = a_dispatch(spent, reps);
        println!(
            "{name}: {} for {seconds} s: {reps} repetitions, a dispatch {ns:.1} ns, \
             {instructions:.0} instructions, {cycles:.0} cycles",
            only.unwrap_or("decoder"),
        );
        return;
    }
    let paths = ["decoder", "platform"];
    // Each path's figures a dispatch, by run, and its latencies in milliseconds, by repetition.
    let mut seen: [Vec<[f64; 3]>; 2] = [Vec::new(), Vec::new()];
    let mut late: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    // The parts the decoder's walks committed before their buffers' last, over the timed
    // repetitions.
    let mut cut = 0u64;
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    for _ in 0..runs {
        let mut totals = [Counts::default(); 2];
        for rep in 0..WARM + REPS {
            let m = messages();
            let mut spent = [Counts::default(); 2];
            let mut took = [None; 2];
            if only.is_none_or(|o| o == "decoder") {
                let before = bench.decoder.parts_cut();
                spent[0] = bench.through_decoder(&m);
                took[0] = Some(ms(bench.latency.get()));
                if rep >= WARM {
                    cut += bench.decoder.parts_cut() - before;
                }
            }
            if only.is_none_or(|o| o == "platform") {
                spent[1] = bench.through_platform();
                took[1] = Some(ms(bench.latency.get()));
            }
            if rep >= WARM {
                for (t, s) in totals.iter_mut().zip(spent) {
                    *t += s;
                }
                for (l, t) in late.iter_mut().zip(took) {
                    l.extend(t);
                }
            }
        }
        for (seen, total) in seen.iter_mut().zip(totals) {
            seen.push(a_dispatch(total, REPS as u64));
        }
    }
    println!(
        "{name}: a dispatch on the decoding thread, median [lowest, highest] of {runs} runs of \
         {REPS} repetitions of {} command buffers of {} dispatches in {} encoders, {} ops a \
         command buffer",
        shape.cbs,
        shape.dispatches,
        shape.encoders,
        steps(shape, 0).len()
    );
    for (f, figure) in FIGURES.iter().enumerate() {
        let mut medians = [0.0f64; 2];
        for (p, path) in paths.iter().enumerate() {
            let mut values: Vec<f64> = seen[p].iter().map(|v| v[f]).collect();
            if values.iter().all(|&v| v == 0.0) {
                continue;
            }
            let [median, lowest, highest] = spread(&mut values);
            medians[p] = median;
            println!("  {figure:>12} {path:>9}: {median:9.1} [{lowest:.1}, {highest:.1}]");
        }
        if medians[0] > 0.0 && medians[1] > 0.0 {
            println!(
                "  {figure:>12} decoder above platform: {:.1}",
                medians[0] - medians[1]
            );
        }
    }
    println!(
        "  a repetition's latency, its first command buffer's begin to its last one's \
         completion, ms (the decoder's walk commits parts after {} us; {:.1} parts a command \
         buffer; {} long buffers in all, warm ones too):",
        bench.decoder.split_after().as_micros(),
        1.0 + cut as f64 / (runs * REPS * shape.cbs) as f64,
        reims_vgpu_vulkan::answer::counted("long-buffers"),
    );
    for (path, late) in paths.iter().zip(&mut late) {
        if late.is_empty() {
            continue;
        }
        let [median, lowest, highest] = spread(late);
        println!(
            "  {:>12} {path:>9}: {median:9.3} [{lowest:.3}, {highest:.3}]",
            "latency"
        );
    }
}

/// The fluid shape holds an encoder a dispatch, each dispatch after its pipeline and its five
/// bindings, its bytes at its own 64-byte offset; the one shape holds the same ops in one encoder,
/// the heavy shape the same ops as fluid, each dispatch of [`HEAVY_GROUPS`] threadgroups, and the
/// long shapes the heavy one's and fluid's but for the first dispatch, of 64 rows of them.
#[test]
fn the_fluid_shape_holds_an_encoder_a_dispatch() {
    let fluid = steps(Shape::FLUID, 0);
    let count = |steps: &[Step], want: Step| steps.iter().filter(|s| **s == want).count();
    assert_eq!(count(&fluid, Step::Begin), 2600);
    assert_eq!(count(&fluid, Step::End), 2600);
    assert_eq!(count(&fluid, Step::Dispatch(1, 1)), 2600);
    assert_eq!(fluid.len(), 2600 * 9);
    assert_eq!(fluid[..9][0], Step::Begin);
    assert_eq!(fluid[..9][7], Step::Dispatch(1, 1));
    assert_eq!(fluid[..9][6], Step::Buffer(CHUNK_ID, 0, 1));
    assert_eq!(fluid[9 * 1022 + 6], Step::Buffer(CHUNK_ID + 1, ALIGN, 1));
    let one = steps(Shape::ONE, 0);
    assert_eq!(count(&one, Step::Begin), 1);
    assert_eq!(one.len(), 2600 * 7 + 2);
    assert_eq!(Shape::SMALL.chunks(), 64);
    let heavy = steps(Shape::HEAVY, 0);
    assert_eq!(heavy.len(), fluid.len());
    assert_eq!(count(&heavy, Step::Dispatch(HEAVY_GROUPS, 1)), 2600);
    for (shape, rest) in [(Shape::LONG, &heavy), (Shape::LONG_LIGHT, &fluid)] {
        let long = steps(shape, 0);
        assert_eq!(long[7], Step::Dispatch(HEAVY_GROUPS, 64));
        assert_eq!((&long[..7], &long[8..]), (&rest[..7], &rest[8..]));
    }
    let sides = step_op(Step::Dispatch(HEAVY_GROUPS, 64))[8..24].to_vec();
    assert_eq!(
        sides,
        [HEAVY_GROUPS.to_le_bytes(), 64u64.to_le_bytes()].concat()
    );
}

/// On the rt platform: the decoder and the platform, whose gap is the decoder's share.
#[test]
#[ignore = "a measurement, run by hand in a release build holding the GPU: prints a dispatch's cost"]
fn on_rt_dispatch_cost() {
    let bench = Bench::<reims_vgpu_vulkan::RtPlatform>::new(Shape::chosen());
    measure("rt", bench);
}
