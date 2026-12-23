//! Tests on the rt platform, through the decoder, that a command buffer dealt to two threads
//! (`split`, "Two threads at once") leaves the pixels, and runs its encoders in the order, of the
//! same buffer walked on one: one buffer a kind of op a deal takes beside plain draws ([`Kind`]),
//! each walked both ways on one device ([`same_either_way`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::ops::blit::{
    RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RgfxBlitOpCopyTextureToBuffer,
};
use reims_vgpu_graphics::ops::compute::{
    RGFX_OP_COMPUTE_DISPATCH_THREADS, RGFX_OP_COMPUTE_SET_BUFFERS,
    RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxComputeBufferBinding,
    RgfxComputeOpDispatchThreads, RgfxComputeOpSetBuffers, RgfxComputeOpSetComputePipelineState,
};
use reims_vgpu_graphics::ops::render::{
    RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER,
    RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, RGFX_OP_RENDER_SET_VERTEX_BUFFER,
    RGFX_OP_RENDER_USE_RESOURCES, RGFX_OP_RENDER_USE_RESOURCES_STAGES, RgfxOpDrawPrimitives,
    RgfxOpExecuteCommandsInBuffer, RgfxOpSetRenderPipelineState, RgfxOpSetVertexBuffer,
    RgfxOpUseResources, RgfxOpUseResourcesStages, RgfxResourceBinding,
};
use reims_vgpu_graphics::ops::{
    RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_BEGIN_COMPUTE,
    RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END, RGFX_RESOURCE_KIND_BUFFER,
    RgfxCommandBuffer, RgfxComputePassDesc, RgfxOpHeader, RgfxRenderPassColorAttachment,
    RgfxRenderPassDesc,
};
use reims_vgpu_graphics::wire::{
    RGFX_CB_OK, RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_QUEUE_CREATE, RgfxMsgHeader, RgfxQueueCreate,
};
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::icb::{
    IcbRenderCmd, IndirectCommandBuffer as _, IndirectRenderCommand as _,
};
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Library as _};
use reims_vgpu_vulkan::core::platform::values::{
    ColorAttachmentDesc, FullRenderPipelineDesc, IcbDesc, TextureDesc,
};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::core::sync::Mutex;
use zerocopy::IntoBytes;

use super::draw_cost::fixture;
use super::{GraphicsDecoder, ObjHandle};
use crate::platform::ApiPlatform as _;

const QUEUE: u64 = 1;
const POSITIONS: u64 = 2;
const COLOURS: u64 = 3;
const OUT: u64 = 4;
const TARGET: u64 = 5;
const DRAW: u64 = 6;
const ICB: u64 = 7;
const SEEDS: u64 = 8;
const ADD: u64 = 9;

/// The target's width and height.
const SIDE: u64 = 64;
/// The render passes of a buffer.
const PASSES: u64 = 12;
/// How many columns right of the pass before it a pass draws from.
const STEP: u64 = 5;

/// What a pass of the buffer does beside its draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// It declares the buffers its draw reads (`useResources:count:usage:`, and the form that
    /// names stages, by turns).
    Residency,
    /// Its draw is a command of an indirect command buffer it executes.
    Commands,
    /// A compute encoder before it writes its colour over the one before.
    Dispatches,
}

/// One op: its header, then its body.
fn op(tag: u16, body: &[u8]) -> Vec<u8> {
    let header = RgfxOpHeader {
        tag,
        flags: 0,
        len: (size_of::<RgfxOpHeader>() + body.len()) as u32,
    };
    [header.as_bytes(), body].concat()
}

/// The compute encoder that writes pass `i`'s colour into the first place of [`COLOURS`]:
/// `compute_add.metal`'s kernel adds 1 to each word of the seeds' `i`th.
fn dispatch(i: u64) -> Vec<u8> {
    let state = RgfxComputeOpSetComputePipelineState {
        pipeline_obj_id: ADD,
    };
    let head = RgfxComputeOpSetBuffers {
        location: 0,
        length: 2,
    };
    let bound =
        [(COLOURS, 0), (SEEDS, 16 * i)].map(|(buffer_obj_id, offset)| RgfxComputeBufferBinding {
            buffer_obj_id,
            offset,
        });
    let threads = RgfxComputeOpDispatchThreads {
        grid_width: 4,
        grid_height: 1,
        grid_depth: 1,
        threads_width: 4,
        threads_height: 1,
        threads_depth: 1,
    };
    [
        op(
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RgfxComputePassDesc::default().as_bytes(),
        ),
        op(RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, state.as_bytes()),
        op(
            RGFX_OP_COMPUTE_SET_BUFFERS,
            &[head.as_bytes(), bound.as_bytes()].concat(),
        ),
        op(RGFX_OP_COMPUTE_DISPATCH_THREADS, threads.as_bytes()),
        op(RGFX_OP_ENCODER_END, &[]),
    ]
    .concat()
}

/// Pass `i`'s colour, RGBA8.
fn colour(i: u64) -> [u8; 4] {
    [(16 * i) as u8, (255 - 16 * i) as u8, 0x80, 0xff]
}

/// The buffer of `kind`: [`PASSES`] passes over one target, the first clearing it and each later
/// one loading what the one before it left, pass `i` drawing its colour from column `STEP * i` to
/// the right edge; then a copy of the target into [`OUT`]. A column so holds the colour of the
/// last pass that covers it only where the passes run in their order.
fn ops(kind: Kind) -> Vec<u8> {
    let mut ops = Vec::new();
    for i in 0..PASSES {
        // Where the pass's colour lies in its buffer.
        let mut colour_at = 16 * i;
        if kind == Kind::Dispatches {
            ops.extend(dispatch(i));
            colour_at = 0;
        }
        let pass = RgfxRenderPassDesc {
            color_count: 1,
            ..RgfxRenderPassDesc::default()
        };
        let target = RgfxRenderPassColorAttachment {
            texture_obj_id: TARGET,
            load_action: if i == 0 { 2 } else { 1 }, // Clear, or Load
            store_action: 1,                         // Store
            ..RgfxRenderPassColorAttachment::default()
        };
        let begin = [pass.as_bytes(), target.as_bytes()].concat();
        ops.extend(op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin));
        let state = RgfxOpSetRenderPipelineState {
            pipeline_obj_id: DRAW,
        };
        ops.extend(op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            state.as_bytes(),
        ));
        if kind == Kind::Residency {
            let reads = [POSITIONS, COLOURS].map(|obj_id| RgfxResourceBinding {
                obj_id,
                kind: RGFX_RESOURCE_KIND_BUFFER,
                reserved_0c: 0,
            });
            let (count, usage) = (reads.len() as u64, 1); // MTLResourceUsageRead
            ops.extend(if i % 2 == 0 {
                let head = RgfxOpUseResources { count, usage };
                let body = [head.as_bytes(), reads.as_bytes()].concat();
                op(RGFX_OP_RENDER_USE_RESOURCES, &body)
            } else {
                let head = RgfxOpUseResourcesStages {
                    count,
                    usage,
                    stages: 1, // MTLRenderStageVertex
                };
                let body = [head.as_bytes(), reads.as_bytes()].concat();
                op(RGFX_OP_RENDER_USE_RESOURCES_STAGES, &body)
            });
        }
        for (buffer_obj_id, offset, index) in [(POSITIONS, 0, 0), (COLOURS, colour_at, 1)] {
            let bind = RgfxOpSetVertexBuffer {
                buffer_obj_id,
                offset,
                index,
            };
            ops.extend(op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes()));
        }
        ops.extend(if kind == Kind::Commands {
            let execute = RgfxOpExecuteCommandsInBuffer {
                indirect_command_buffer_obj_id: ICB,
                range_location: i,
                range_length: 1,
            };
            op(
                RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER,
                execute.as_bytes(),
            )
        } else {
            let draw = RgfxOpDrawPrimitives {
                primitive_type: 3, // Triangle
                vertex_start: 6 * i,
                vertex_count: 6,
            };
            op(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes())
        });
        ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    }
    let copy = RgfxBlitOpCopyTextureToBuffer {
        source_texture_obj_id: TARGET,
        destination_buffer_obj_id: OUT,
        source_size_width: SIDE,
        source_size_height: SIDE,
        source_size_depth: 1,
        destination_bytes_per_row: SIDE * 4,
        destination_bytes_per_image: SIDE * SIDE * 4,
        ..RgfxBlitOpCopyTextureToBuffer::default()
    };
    ops.extend(op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]));
    ops.extend(op(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, copy.as_bytes()));
    ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    ops
}

/// The buffer of `kind` ([`ops`]) walked on one thread, then dealt to two, a chunk an encoder,
/// the helper's chunks begun first: both complete, and the target holds the pixels of its passes
/// in their order after each. Where rt makes no indirect command buffer on the device, its gap,
/// [`Kind::Commands`] stops there.
fn same_either_way(kind: Kind) {
    let _pool = reims_vgpu_vulkan::core::rt::Pool::here();
    let on = OnFault::Die;
    // A platform of the test's own, whose device goes before the process exits.
    let platform = crate::rt_test_end::platform();
    let device = platform.metal_device(None).unwrap();
    // A Shared buffer that holds `bytes`.
    let shared = |bytes: &[u8]| {
        let made = device.new_buffer_of_length(on, bytes.len() as u64, 0);
        let made = made.unwrap().unwrap();
        // SAFETY: the Shared buffer's contents are mapped, `bytes` long, and no command uses the
        // buffer yet.
        unsafe {
            let at = made.contents().as_ptr::<u8>();
            at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        made
    };
    let mut positions: Vec<[f32; 4]> = Vec::new();
    for i in 0..PASSES {
        let left = (STEP * i) as f32 / (SIDE as f32 / 2.0) - 1.0;
        let corner = |x: f32, y: f32| [x, y, 0.5, 1.0];
        positions.extend([corner(left, -1.0), corner(1.0, -1.0), corner(left, 1.0)]);
        positions.extend([corner(left, 1.0), corner(1.0, -1.0), corner(1.0, 1.0)]);
    }
    let mut colours: Vec<[f32; 4]> = (0..PASSES)
        .map(|i| colour(i).map(|c| f32::from(c) / 255.0))
        .collect();
    // Each word of the colours less 1, which the kernel adds.
    let seeds: Vec<u32> = (colours.as_flattened().iter())
        .map(|c| c.to_bits().wrapping_sub(1))
        .collect();
    if kind == Kind::Dispatches {
        colours.fill([0.0; 4]);
    }
    let target = platform.texture_descriptor(&TextureDesc {
        width: SIDE,
        height: SIDE,
        usage: 1 | 4, // ShaderRead | RenderTarget
        ..TextureDesc::default()
    });
    let target = device.new_texture(on, &target).unwrap().unwrap();
    let vertex = fixture::<RtPlatform>(&device, "render_vbuf");
    let fragment = fixture::<RtPlatform>(&device, "render_color");
    let mut desc = FullRenderPipelineDesc::<RtPlatform>::new(&vertex, Some(&fragment));
    desc.colors = vec![(
        0,
        ColorAttachmentDesc {
            pixel_format: 70, // RGBA8Unorm
            ..ColorAttachmentDesc::default()
        },
    )];
    desc.support_indirect_command_buffers = kind == Kind::Commands;
    let draw = device.new_render_pipeline_state_full(&desc);
    let mut handles = vec![
        (POSITIONS, ObjHandle::Buffer(shared(positions.as_bytes()))),
        (COLOURS, ObjHandle::Buffer(shared(colours.as_bytes()))),
        (
            OUT,
            ObjHandle::Buffer(shared(&vec![0; (SIDE * SIDE * 4) as usize])),
        ),
        (TARGET, ObjHandle::Texture(target)),
        (DRAW, ObjHandle::RenderPipeline(draw.unwrap().unwrap())),
    ];
    if kind == Kind::Dispatches {
        let library = include_bytes!("../../../../../tests/shaders/compute_add.metallib");
        let library = device.new_library(library).unwrap().unwrap().unwrap();
        let add = library.new_function(on, "add_one").unwrap().unwrap();
        let add = device.new_compute_pipeline_state_for_function(Some(&add));
        handles.push((ADD, ObjHandle::ComputePipeline(add.unwrap().unwrap())));
        handles.push((SEEDS, ObjHandle::Buffer(shared(seeds.as_bytes()))));
    }
    if kind == Kind::Commands {
        let commands = IcbDesc {
            command_types: 1, // MTLIndirectCommandTypeDraw
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDesc::default()
        };
        let made = device.new_indirect_command_buffer(&commands, PASSES, 0);
        let Some(icb) = made.unwrap() else {
            println!("rt makes no indirect command buffer on this device: nil, its gap");
            return;
        };
        for i in 0..PASSES {
            let draw = IcbRenderCmd::DrawPrimitives {
                primitive_type: 3, // Triangle
                vertex_start: 6 * i,
                vertex_count: 6,
                instance_count: 1,
                base_instance: 0,
            };
            let command = icb.render_command(i).unwrap().unwrap();
            command.encode(draw).unwrap();
        }
        handles.push((ICB, ObjHandle::Icb(icb)));
    }

    let mut dec = GraphicsDecoder::<RtPlatform>::new(
        Arc::clone(&platform),
        Arc::new(crate::platform::test_region(&*platform, 0x10000)),
    );
    // Only a context's buffers are cut or dealt.
    dec.set_context(Some(0));
    let completed = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&completed);
    dec.set_completion_sink(Arc::new(move |m| sink.lock().push((m.cb_obj_id, m.status))));
    let queue = RgfxQueueCreate {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_QUEUE_CREATE,
            size: size_of::<RgfxQueueCreate>() as u32,
            seqno: 0,
        },
        obj_id: QUEUE,
        ..RgfxQueueCreate::default()
    };
    assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
    for (obj_id, handle) in handles {
        assert_eq!(dec.insert(obj_id, handle).unwrap(), Ok(()));
    }
    // The ops a helper walked, but for its passes' render ops, whose runs call no hook.
    let helped = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&helped);
    dec.set_walk_hook(Some(Arc::new(move |_| {
        if std::thread::current().name() == Some("reims-vgpu.graphics-helper") {
            count.fetch_add(1, Ordering::Relaxed);
        }
    })));
    // No cut by the walk's time, and a deal of a chunk an encoder, whatever is still running.
    dec.set_split_after(Some(Duration::from_secs(3600)));
    dec.set_deal_chunk_bytes(Some(0));
    dec.set_helper_first(true);
    dec.set_cut_behind_work(true);

    let ops = ops(kind);
    for (cb_obj_id, dealt) in [(100, false), (101, true)] {
        dec.set_deal_min_bytes(Some(if dealt { 0 } else { usize::MAX }));
        let Some(ObjHandle::Buffer(out)) = dec.object(OUT) else {
            panic!("no buffer {OUT}");
        };
        let out = out.contents().as_ptr::<u8>();
        let length = (SIDE * SIDE * 4) as usize;
        // SAFETY: a Shared buffer of `length` bytes, which no command under way uses.
        unsafe { out.write_bytes(0xee, length) };
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_COMMAND_BUFFER,
                size: (RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len()) as u32,
                seqno: cb_obj_id,
            },
            queue_obj_id: QUEUE,
            cb_obj_id,
            op_bytes: ops.len() as u64,
        };
        let message = [m.as_bytes(), ops.as_slice()].concat();
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let done = || completed.lock().iter().any(|&(id, _)| id == cb_obj_id);
        assert!(
            crate::graphics::tests::eventually(done),
            "{kind:?}: buffer {cb_obj_id} never completed"
        );
        assert_eq!(completed.lock().last(), Some(&(cb_obj_id, RGFX_CB_OK)));
        assert_eq!(
            helped.load(Ordering::Relaxed) > 0,
            dealt,
            "{kind:?}: a helper walked chunks of the dealt buffer alone"
        );
        // SAFETY: as above, the buffer that wrote it completed.
        let bytes = unsafe { std::slice::from_raw_parts(out, length) };
        let (texels, _) = bytes.as_chunks::<4>();
        for (at, texel) in texels.iter().enumerate() {
            let column = at as u64 % SIDE;
            let last = (column / STEP).min(PASSES - 1);
            assert_eq!(
                *texel,
                colour(last),
                "{kind:?}, dealt {dealt}: column {column} of row {}",
                at as u64 / SIDE
            );
        }
    }
}

/// Passes that each declare the buffers they read (`useResource:`) draw the same on two threads.
#[test]
fn on_vulkan_a_dealt_buffer_of_residencies_draws_as_on_one_thread() {
    same_either_way(Kind::Residency);
}

/// Passes that each execute a command of one indirect command buffer draw the same on two threads.
#[test]
fn on_vulkan_a_dealt_buffer_of_indirect_commands_draws_as_on_one_thread() {
    same_either_way(Kind::Commands);
}

/// Passes that each draw with what a compute encoder before it wrote, over what the last one read,
/// draw the same on two threads.
#[test]
fn on_vulkan_a_dealt_buffer_of_dispatches_and_passes_draws_as_on_one_thread() {
    same_either_way(Kind::Dispatches);
}
