//! What a frame of tens of thousands of small indexed draws costs the thread that decodes it, and
//! the GPU: the draws a WebGL page makes of a school of fish, one mesh drawn 30,000 times, each
//! draw after its own uniforms (WebGL Samples' aquarium at its most fish). A measurement, run by
//! hand as [`super`]'s is (`-E 'test(fish_cost)'`).
//!
//! A frame is one command buffer of one pass. For each of [`SPECIES`] the pipeline, five vertex
//! buffers, one an attribute, the fragment's constants, a texture and a sampler are set, then its
//! fish are drawn: each a `setVertexBuffer:offset:atIndex:` of an upload chunk at its next
//! 256-byte offset, at [`UNIFORMS`], as the bundle sends the `setVertexBytes:` of ANGLE's Metal
//! backend, then a `drawIndexedPrimitives:` of the species' 16-bit indices. The mesh has
//! [`VERTICES`] vertices, each indexed once, as the aquarium's small fish has. The CPU writes each
//! frame's uniforms into the chunks before the frame, as the guest does, outside the count.
//!
//! The pass clears and stores a colour and a depth attachment, each [`side`] texels wide and
//! [`height`] high. What it draws into them is `FISH_COST_CASE`'s ([`CASES`]): what a cut's store
//! and load of the attachments cost can follow how well the GPU packs their texels, so the cases
//! differ in that.
//!
//! The arms ([`ARMS`]) take turns, a frame each, in one process, so what else the host does falls
//! on all alike. They differ in where the walk cuts the pass in parts ([`cmdbuf::EVEN_CUTS`]).
//! `FISH_COST_DRAWS` sets the draws a frame (30,000), `FISH_COST_SIDE` the attachments' width
//! (1024), `FISH_COST_HEIGHT` their height (as wide), and `FISH_COST_FRAMES` the frames of each arm
//! counted (60).

use reims_vgpu_graphics::ops::render::{
    RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES, RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE,
    RgfxOpDrawIndexedPrimitives, RgfxOpSetDepthStencilState,
};
use reims_vgpu_graphics::ops::{
    RGFX_OP_UPLOADS_WRITTEN, RgfxRenderPassDepthAttachment, RgfxUploadWritten,
};
use reims_vgpu_graphics::wire::{
    RGFX_CMD_MANAGED_BUFFER_CREATE, RgfxCbComplete, RgfxManagedBufferCreate,
};
use reims_vgpu_vulkan::core::platform::host_range::HostRange;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Texture as _};
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlRegion, MtlSize, NsRange};
use reims_vgpu_vulkan::core::platform::values::{
    AttributeDesc, BufferLayoutDesc, DepthStencilDesc, VertexDesc,
};

use zerocopy::FromBytes as _;

use super::super::cmdbuf;
use super::super::surface_pages::costs::env_u64;
use super::*;

/// The species a frame draws, one after another, of as many fish each.
const SPECIES: u64 = 5;
/// A mesh's vertices and indices.
const VERTICES: u64 = 138;
/// The vertex buffer index of a draw's uniforms, and their bytes (`draw_fish`'s `Placed`).
const UNIFORMS: u64 = 19;
const PLACED: usize = 208;
/// How far a draw's uniforms lie past the last's: as the bundle places so many bytes.
const STEP: u64 = (PLACED as u64).next_multiple_of(ALIGN);
/// Each attribute's `MTLVertexFormat` (`Float3`, but the texture coordinate's `Float2`) and size,
/// in its index's order: position, normal, texture coordinate, tangent, binormal.
const ATTRIBUTES: [(u64, u64); 5] = [(30, 12), (30, 12), (29, 8), (30, 12), (30, 12)];
/// `MTLPixelFormatDepth32Float`.
const DEPTH32: u64 = 252;
/// `MTLResourceStorageModeManaged`, and `MTLVertexStepFunctionPerVertex`.
const MANAGED: u64 = 1 << 4;
const PER_VERTEX: u64 = 1;
/// `MTLResourceStorageModePrivate`; `MTLCompareFunctionLess` and `Always`; and
/// `MTLBlendFactorOneMinusSourceColor`.
const PRIVATE: u64 = 2 << 4;
const LESS: u64 = 1;
const ALWAYS: u64 = 7;
const ONE_MINUS_SOURCE_COLOR: u64 = 3;
/// `MTLStoreActionStoreAndMultisampleResolve`, and `MTLTextureType2DMultisample`.
const STORE_AND_RESOLVE: u64 = 3;
const MULTISAMPLE: u64 = 4;

/// The ids: the canvas, the depth attachment, the pipeline, then the `Managed` buffers over the chunks and the meshes'
/// buffers, a species' attributes and then its indices.
const CANVAS_ID: u64 = 3;
const DEPTH_ID: u64 = 5;
const FISH_PIPELINE_ID: u64 = 0x19;
/// The depth state, the colour attachments past the first, and the pipeline that draws each full.
const DEPTH_STATE_ID: u64 = 0x1a;
const MORE_ID: u64 = 0x30;
const FULL_PIPELINE_ID: u64 = 0x38;
/// What the canvas resolves into.
const RESOLVED_ID: u64 = 0x1b;
const MANAGED_CHUNK_ID: u64 = 0x1000;
const MANAGED_MESH_ID: u64 = 0x2000;
const MESH_BUFFERS: u64 = ATTRIBUTES.len() as u64 + 1;

/// One way of walking a frame.
#[derive(Debug, Clone, Copy)]
struct Arm {
    name: &'static str,
    /// How many times the walk cuts the pass ([`cmdbuf::EVEN_CUTS`]).
    cuts: Option<usize>,
}

const ARMS: [Arm; 5] = [
    Arm {
        name: "whole",
        cuts: Some(0),
    },
    Arm {
        name: "one cut",
        cuts: Some(1),
    },
    Arm {
        name: "three cuts",
        cuts: Some(3),
    },
    Arm {
        name: "seven cuts",
        cuts: Some(7),
    },
    Arm {
        name: "the rule's cuts",
        cuts: None,
    },
];

/// What a frame draws into its attachments.
#[derive(Debug, Clone, Copy)]
struct Case {
    name: &'static str,
    /// The colour attachments past the first: each has a frame's fish drawn into it before the
    /// first frame, and each frame loads and stores it and draws nothing into it.
    more: &'static [u64],
    /// How large each fish is against the plain case's.
    scale: f32,
    /// Whether each fragment's colour is added to what is there (`One`, `OneMinusSourceColor`).
    blended: bool,
    /// Where a fish hides those behind it, how its depth follows its place among the draws.
    depths: Depths,
    /// The first colour attachment's clear colour.
    clear: [f64; 4],
    /// Each attachment's samples.
    samples: u64,
    /// Whether the pass resolves the first colour attachment into a texture of one sample, as a
    /// page's antialiased canvas is.
    resolves: bool,
}

impl Case {
    /// The attachments' bytes a pixel.
    fn bytes(&self) -> u64 {
        let colour = |&format: &u64| if format == 115 { 8 } else { 4 };
        (8 + self.more.iter().map(colour).sum::<u64>()) * self.samples
    }
}

/// The fish's depths.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Depths {
    /// None tested and none written: the attachment stays as it was cleared.
    Unused,
    /// In no order.
    Mixed,
    /// The nearest first, so most fragments are behind what is there.
    NearestFirst,
}

/// A clear colour of zeros and ones, and one of neither.
const BLACK: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
const TEAL: [f64; 4] = [0.13, 0.52, 0.47, 0.61];

/// `MTLPixelFormatRGBA8Unorm`, `RGB10A2Unorm` and `RGBA16Float`.
const MORE_COLOURS: [u64; 3] = [70, 90, 115];

const CASES: [Case; 8] = [
    Case {
        name: "plain",
        more: &[],
        scale: 1.0,
        blended: false,
        depths: Depths::Unused,
        clear: BLACK,
        samples: 1,
        resolves: false,
    },
    Case {
        name: "depths",
        more: &[],
        scale: 3.0,
        blended: false,
        depths: Depths::Mixed,
        clear: BLACK,
        samples: 1,
        resolves: false,
    },
    Case {
        name: "cleared to teal",
        more: &[],
        scale: 3.0,
        blended: false,
        depths: Depths::Mixed,
        clear: TEAL,
        samples: 1,
        resolves: false,
    },
    Case {
        name: "nearest first",
        more: &[],
        scale: 3.0,
        blended: false,
        depths: Depths::NearestFirst,
        clear: BLACK,
        samples: 1,
        resolves: false,
    },
    Case {
        name: "blended",
        more: &[],
        scale: 3.0,
        blended: true,
        depths: Depths::Unused,
        clear: BLACK,
        samples: 1,
        resolves: false,
    },
    Case {
        name: "four colours",
        more: &MORE_COLOURS,
        scale: 3.0,
        blended: true,
        depths: Depths::Mixed,
        clear: TEAL,
        samples: 1,
        resolves: false,
    },
    Case {
        name: "four samples",
        more: &[],
        scale: 3.0,
        blended: false,
        depths: Depths::Mixed,
        clear: BLACK,
        samples: 4,
        resolves: false,
    },
    Case {
        name: "four samples resolved",
        more: &[],
        scale: 3.0,
        blended: false,
        depths: Depths::Mixed,
        clear: BLACK,
        samples: 4,
        resolves: true,
    },
];

/// The attachments' width.
fn side() -> u64 {
    env_u64("FISH_COST_SIDE", 1024)
}

/// The attachments' height.
fn height() -> u64 {
    env_u64("FISH_COST_HEIGHT", side())
}

/// The ops of a frame of `shape.draws` fish in `case`.
fn frame_ops(shape: Shape, case: &Case) -> Vec<u8> {
    let more = (0..case.more.len() as u64).map(|n| (MORE_ID + n, None));
    let colours: Vec<_> = std::iter::once((CANVAS_ID, Some(case.clear)))
        .chain(more)
        .collect();
    let resolved = case.resolves.then_some(RESOLVED_ID);
    pass_ops(shape, &colours, resolved, FISH_PIPELINE_ID)
}

/// The ops of a pass of `shape.draws` fish drawn with pipeline `pipeline`, into `colours`: each its
/// texture's id and what it is cleared to, loaded where that is `None`. The first resolves into
/// `resolved`, where that is a texture's id.
fn pass_ops(
    shape: Shape,
    colours: &[(u64, Option<[f64; 4]>)],
    resolved: Option<u64>,
    pipeline: u64,
) -> Vec<u8> {
    let mut ops = Vec::new();
    let bytes = shape.draws as u64 * STEP;
    let written: Vec<u8> = (0..shape.chunks())
        .map(|n| RgfxUploadWritten {
            buffer_obj_id: MANAGED_CHUNK_ID + n,
            length: (bytes - n * CHUNK).min(CHUNK),
        })
        .flat_map(|w| w.as_bytes().to_vec())
        .collect();
    ops.extend(op(RGFX_OP_UPLOADS_WRITTEN, &written));
    let depth = RgfxRenderPassDepthAttachment {
        texture_obj_id: DEPTH_ID,
        load_action: CLEAR as u32,
        store_action: STORE as u32,
        clear_depth_bits: 1.0f64.to_bits(),
        ..RgfxRenderPassDepthAttachment::default()
    };
    let desc = RgfxRenderPassDesc {
        color_count: colours.len() as u32,
        flags: RGFX_PASS_FLAG_RT_SIZE,
        render_target_width: side() as u32,
        render_target_height: height() as u32,
        depth,
        ..RgfxRenderPassDesc::default()
    };
    let mut begin = desc.as_bytes().to_vec();
    for (n, &(texture, clear)) in colours.iter().enumerate() {
        let resolved = resolved.filter(|_| n == 0);
        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: texture,
            load_action: if clear.is_some() { CLEAR } else { LOAD } as u32,
            store_action: resolved.map_or(STORE, |_| STORE_AND_RESOLVE) as u32,
            resolve_texture_obj_id: resolved.unwrap_or(0),
            clear_color_bits: clear.unwrap_or_default().map(f64::to_bits),
            ..RgfxRenderPassColorAttachment::default()
        };
        begin.extend_from_slice(color.as_bytes());
    }
    ops.extend(op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin));
    let a_species = (shape.draws as u64).div_ceil(SPECIES);
    for fish in 0..shape.draws as u64 {
        let mesh = MANAGED_MESH_ID + fish / a_species * MESH_BUFFERS;
        if fish.is_multiple_of(a_species) {
            ops.extend(step_op(Step::Pipeline(pipeline)));
            ops.extend(op(
                RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE,
                RgfxOpSetDepthStencilState {
                    depth_stencil_state_obj_id: DEPTH_STATE_ID,
                }
                .as_bytes(),
            ));
            for index in 0..ATTRIBUTES.len() as u64 {
                ops.extend(step_op(Step::VertexBuffer(mesh + index, 0, index)));
            }
            ops.extend(step_op(Step::FragmentBuffer(CONSTANTS_ID, 0, 0)));
            let skin = TEXTURE_ID + fish / a_species;
            ops.extend(step_op(Step::FragmentTexture(skin, 0)));
            ops.extend(step_op(Step::FragmentSampler(SAMPLER_ID)));
        }
        let at = fish * STEP;
        let chunk = MANAGED_CHUNK_ID + at / CHUNK;
        ops.extend(step_op(Step::VertexBuffer(chunk, at % CHUNK, UNIFORMS)));
        ops.extend(op(
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES,
            RgfxOpDrawIndexedPrimitives {
                primitive_type: TRIANGLE,
                index_count: VERTICES,
                index_type: 0,
                index_buffer_obj_id: mesh + ATTRIBUTES.len() as u64,
                index_buffer_offset: 0,
            }
            .as_bytes(),
        ));
    }
    ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    ops
}

/// The `COMMAND_BUFFER` of `ops`, command buffer `cb_obj_id`.
fn message(ops: &[u8], cb_obj_id: u64) -> Vec<u8> {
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
    [m.as_bytes(), ops].concat()
}

/// The uniforms of fish `fish` of `draws` in frame `frame` of `case`: a row and a column of its own
/// of the canvas, no perspective, turned a little further each frame.
fn placed(case: &Case, fish: u64, draws: u64, frame: u64) -> [f32; PLACED / 4] {
    let side = (draws as f32).sqrt().ceil();
    let (row, column) = ((fish as f32 / side).floor(), fish as f32 % side);
    let turned = frame as f32 * 0.05 + fish as f32;
    let mut out = [0.0; PLACED / 4];
    // The two matrices: the identity, the depth halved into the clip volume.
    for matrix in [0, 16] {
        for n in 0..4 {
            out[matrix + n * 5] = 1.0;
        }
    }
    out[10] = 0.25;
    out[14] = 0.5;
    out[32..36].copy_from_slice(&[0.0, 4.0, 4.0, 1.0]);
    let at = |n: f32| (n + 0.5) / side * 2.0 - 1.0;
    // Each its own place between the nearest and the farthest.
    let nth = |n: u64| (n as f32 + 0.5) / draws as f32 * 3.0 - 1.5;
    let away = match case.depths {
        Depths::Unused => 0.0,
        Depths::Mixed => nth(fish * 7_919 % draws),
        Depths::NearestFirst => nth(fish),
    };
    out[36..40].copy_from_slice(&[at(column), at(row), away, 1.0]);
    out[40..44].copy_from_slice(&[turned.sin(), 0.1, turned.cos(), 0.0]);
    out[44..48].copy_from_slice(&[3.0, 0.1, 0.0, 0.0]);
    out[48..52].copy_from_slice(&[1.5 * case.scale / side, turned, 0.0, 0.0]);
    out
}

/// A species' buffers' bytes, its attributes' and then its indices': [`VERTICES`] / 3 triangles
/// along a unit's length, each vertex its own.
fn mesh_bytes(species: u64) -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new(); MESH_BUFFERS as usize];
    for v in 0..VERTICES {
        let along = (v / 3) as f32 / (VERTICES / 3) as f32 * 2.0 - 1.0;
        let around = (v % 3) as f32 * 2.1 + species as f32;
        let (y, x) = around.sin_cos();
        let position = [x * 0.3 * (1.0 - along.abs()), y * 0.5, along];
        for (at, values) in [
            &position[..],
            &[x, y, 0.0],
            &[along * 0.5 + 0.5, x],
            &[0.0, 0.0, 1.0],
            &[y, x, 0.0],
        ]
        .into_iter()
        .enumerate()
        {
            out[at].extend(values.iter().flat_map(|f| f.to_le_bytes()));
        }
        out[ATTRIBUTES.len()].extend((v as u16).to_le_bytes());
    }
    out
}

/// A decoder on `P`'s system device holding the objects [`frame_ops`] names, and the channel its
/// completions come on.
struct Fish<P: ApiPlatform> {
    shape: Shape,
    case: &'static Case,
    chunks: Chunks,
    /// Whether the GPU shares the CPU's memory.
    unified: bool,
    device: P::Device,
    decoder: GraphicsDecoder<P>,
    completed: mpsc::Receiver<(RgfxCbComplete, Instant)>,
    /// Where the CPU writes each upload chunk's bytes.
    bytes: Vec<*mut u8>,
    _guest: Option<(Arc<CoreMemoryMap<P>>, Lease, Ram)>,
}

impl<P: ApiPlatform> Fish<P> {
    #[allow(clippy::disallowed_methods)] // a measurement: real time is what it measures
    fn new(shape: Shape, case: &'static Case) -> Fish<P> {
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let region_size = RGFX_CONTEXT_ALLOCATIONS_OFFSET + shape.slabs() * SLAB + RGFX_CURSOR_SPAN;
        let region = Arc::new(crate::platform::test_region(
            &*platform,
            region_size as usize,
        ));
        let mut decoder = GraphicsDecoder::<P>::new(Arc::clone(&platform), Arc::clone(&region));
        // As the graphics device sets it (`graphics.rs`).
        let unified = (device.identity_caps().flags.has_unified_memory).unwrap_or(false);
        decoder.set_unified_memory(unified);
        let (tx, completed) = mpsc::channel();
        let tx = reims_vgpu_vulkan::core::sync::Mutex::new(tx);
        decoder.set_completion_sink(Arc::new(move |m| {
            let _ = tx.lock().send((m, Instant::now()));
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
        let guest = guest_pages(&platform, &mut decoder, shape);
        let chunks = match decoder.surface_pages_available() {
            true => Chunks::Pages,
            false => Chunks::Heap,
        };
        make_chunks(&device, &mut decoder, shape, chunks);
        let bytes = (0..shape.chunks())
            .map(|n| match chunks {
                Chunks::Pages => {
                    let run = slab_runs(n / CHUNKS_A_SLAB)[(n % CHUNKS_A_SLAB) as usize];
                    guest.2.at.wrapping_add((run.address - RAM) as usize)
                }
                _ => (region.base())
                    .wrapping_add((RGFX_CONTEXT_ALLOCATIONS_OFFSET + n * CHUNK) as usize),
            })
            .collect();
        for n in 0..shape.chunks() {
            let managed = RgfxManagedBufferCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_MANAGED_BUFFER_CREATE,
                    size: size_of::<RgfxManagedBufferCreate>() as u32,
                    seqno: 0,
                },
                obj_id: MANAGED_CHUNK_ID + n,
                gpu_address: 0,
                cpu_buffer_obj_id: CHUNK_ID + n,
                length: CHUNK,
                options: MANAGED as u32,
                reserved_34: 0,
            };
            assert_eq!(decoder.decode(&device, managed.as_bytes()).unwrap(), Ok(()));
        }
        let handles = objects(&*platform, &device, case);
        for (id, handle) in handles {
            assert_eq!(decoder.insert(id, handle).unwrap(), Ok(()));
        }
        // Its frames are a process's, in context 0, whose objects the ids above are, so its walks
        // may commit them in parts ([`super::super::split`]).
        decoder.set_context(Some(0));
        Fish {
            shape,
            case,
            chunks,
            unified,
            device,
            decoder,
            completed,
            bytes,
            _guest: Some(guest),
        }
    }

    /// Draws a frame's fish into each colour attachment past the first ([`Case::more`]).
    fn fill(&mut self) {
        self.place(0);
        for n in 0..self.case.more.len() as u64 {
            let colour = [(MORE_ID + n, Some(self.case.clear))];
            let ops = pass_ops(self.shape, &colour, None, FULL_PIPELINE_ID + n);
            let filled = self.decoder.decode(&self.device, &message(&ops, 1 + n));
            assert_eq!(filled.unwrap(), Ok(()));
            let (record, _) = (self.completed)
                .recv_timeout(Duration::from_secs(30))
                .expect("an attachment never filled");
            assert_eq!((record.cb_obj_id, record.status), (1 + n, 0));
        }
    }

    /// Writes frame `frame`'s uniforms into the chunks, as the guest's CPU does.
    fn place(&self, frame: u64) {
        let draws = self.shape.draws as u64;
        for fish in 0..draws {
            let at = fish * STEP;
            let bytes = placed(self.case, fish, draws, frame);
            let to = self.bytes[(at / CHUNK) as usize].wrapping_add((at % CHUNK) as usize);
            // SAFETY: the slot lies in the fish's chunk, in memory this bench maps, and no frame
            // that reads it is under way.
            unsafe { to.copy_from_nonoverlapping(bytes.as_bytes().as_ptr(), PLACED) };
        }
    }
}

/// The objects the frames name but the queue and the chunks.
fn objects<P: ApiPlatform>(
    platform: &P,
    device: &P::Device,
    case: &Case,
) -> Vec<(u64, ObjHandle<P>)> {
    let on = OnFault::Die;
    let mut out = Vec::new();
    // The attachments `Private`, as a guest makes them for the GPU alone.
    let texture = |pixel_format, (width, height), samples, usage, options| {
        let desc = platform.texture_descriptor(&TextureDesc {
            texture_type: match samples {
                1 => TextureDesc::default().texture_type,
                _ => MULTISAMPLE,
            },
            sample_count: samples,
            pixel_format,
            width,
            height,
            usage,
            resource_options: options,
            ..TextureDesc::default()
        });
        device.new_texture(on, &desc).unwrap().unwrap()
    };
    let target = |format| {
        let size = (side(), height());
        let texture = texture(format, size, case.samples, TARGET_USAGE, Some(PRIVATE));
        ObjHandle::Texture(texture)
    };
    if case.resolves {
        let one = texture(BGRA8, (side(), height()), 1, TARGET_USAGE, Some(PRIVATE));
        out.push((RESOLVED_ID, ObjHandle::Texture(one)));
    }
    out.push((CANVAS_ID, target(BGRA8)));
    out.push((DEPTH_ID, target(DEPTH32)));
    for (n, &format) in (0u64..).zip(case.more) {
        out.push((MORE_ID + n, target(format)));
    }
    // The skins: noise, which no GPU packs, of a sequence of its own each.
    let mut noise = 0x9e37_79b9_u32;
    for n in 0..SPECIES {
        let skin = texture(BGRA8, (TEXTURE_SIDE, TEXTURE_SIDE), 1, SAMPLED_USAGE, None);
        let mut texels = vec![0u8; (TEXTURE_SIDE * TEXTURE_SIDE * 4) as usize];
        for texel in texels.as_chunks_mut::<4>().0 {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            texel.copy_from_slice(&noise.to_le_bytes());
        }
        let region = MtlRegion {
            origin: MtlOrigin::default(),
            size: MtlSize::new(TEXTURE_SIDE, TEXTURE_SIDE, 1),
        };
        let row = TEXTURE_SIDE * 4;
        (skin.replace_region(region, 0, 0, HostRange::of_slice(&texels), row, 0)).unwrap();
        out.push((TEXTURE_ID + n, ObjHandle::Texture(skin)));
    }
    let library = test_shaders().join("draw_fish.metallib");
    let library = device
        .new_library(&std::fs::read(library).unwrap())
        .unwrap()
        .unwrap()
        .unwrap();
    let function = |name| library.new_function(on, name).unwrap().unwrap();
    let (vertex, fragment) = (function("draw_fish"), function("draw_fish_shaded"));
    let index = |n: usize| n as u64;
    let pipeline = |colors: Vec<(u64, ColorAttachmentDesc)>| {
        let made = device.new_render_pipeline_state_full(&FullRenderPipelineDesc {
            colors,
            vertex_descriptor: Some(VertexDesc {
                layouts: (ATTRIBUTES.iter().enumerate())
                    .map(|(n, &(_, stride))| BufferLayoutDesc {
                        buffer_index: index(n),
                        stride,
                        step_function: PER_VERTEX,
                        step_rate: 1,
                    })
                    .collect(),
                attributes: (ATTRIBUTES.iter().enumerate())
                    .map(|(n, &(format, _))| AttributeDesc {
                        attribute_index: index(n),
                        format,
                        offset: 0,
                        buffer_index: index(n),
                    })
                    .collect(),
            }),
            depth_pixel_format: DEPTH32,
            raster_sample_count: case.samples,
            ..FullRenderPipelineDesc::new(&vertex, Some(&fragment))
        });
        ObjHandle::RenderPipeline(made.unwrap().unwrap())
    };
    let drawn = |pixel_format| ColorAttachmentDesc {
        pixel_format,
        blending_enabled: case.blended,
        destination_rgb_blend_factor: ONE_MINUS_SOURCE_COLOR,
        destination_alpha_blend_factor: ONE_MINUS_SOURCE_COLOR,
        ..ColorAttachmentDesc::default()
    };
    let kept = |pixel_format| ColorAttachmentDesc {
        pixel_format,
        write_mask: 0,
        ..ColorAttachmentDesc::default()
    };
    let colors = std::iter::once((0, drawn(BGRA8)))
        .chain((1..).zip(case.more.iter().map(|&format| kept(format))))
        .collect();
    out.push((FISH_PIPELINE_ID, pipeline(colors)));
    for (n, &format) in (0u64..).zip(case.more) {
        out.push((FULL_PIPELINE_ID + n, pipeline(vec![(0, drawn(format))])));
    }
    let tested = case.depths != Depths::Unused;
    let depth_state = device
        .new_depth_stencil_state(&DepthStencilDesc {
            depth_compare_function: Some(if tested { LESS } else { ALWAYS }),
            depth_write_enabled: Some(tested),
            ..DepthStencilDesc::default()
        })
        .unwrap()
        .unwrap();
    out.push((DEPTH_STATE_ID, ObjHandle::DepthStencil(depth_state)));
    let sampler = device
        .new_sampler_state(&SamplerDesc::default())
        .unwrap()
        .unwrap();
    out.push((SAMPLER_ID, ObjHandle::Sampler(sampler)));
    let buffer = |bytes: &[u8], options| {
        let length = bytes.len() as u64;
        let buffer = (device.new_buffer_of_length(on, length, options))
            .unwrap()
            .unwrap();
        // SAFETY: the buffer's contents are mapped, `length` long, and nothing reads them yet.
        unsafe {
            let to = buffer.contents().as_ptr::<u8>();
            to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        if options == MANAGED {
            let range = NsRange {
                location: 0,
                length,
            };
            buffer.did_modify_range(on, range).unwrap();
        }
        ObjHandle::Buffer(buffer)
    };
    let ambient = [0.2f32, 0.3, 0.4, 1.0];
    out.push((CONSTANTS_ID, buffer(ambient.as_bytes(), 0)));
    for species in 0..SPECIES {
        for (n, bytes) in mesh_bytes(species).iter().enumerate() {
            let at = species * MESH_BUFFERS + index(n);
            out.push((MANAGED_MESH_ID + at, buffer(bytes, MANAGED)));
        }
    }
    out
}

/// Frames each arm runs before those counted.
const WARM_FRAMES: u64 = 8;

/// The figures of a frame.
const FRAME_FIGURES: [&str; 6] = [
    "walk CPU ms",
    "walk ms",
    "instructions a draw",
    "GPU ms",
    "begin to done ms",
    "cuts",
];

/// Runs the arms' frames in turn and prints each one's figures, the median, lowest and highest.
#[allow(clippy::disallowed_methods)] // a measurement: real time is what it measures
fn measure_fish<P: ApiPlatform>(name: &str, mut bench: Fish<P>) {
    let frames = env_u64("FISH_COST_FRAMES", 60);
    let shape = bench.shape;
    let _pool = reims_vgpu_vulkan::core::rt::Pool::here();
    let ops = frame_ops(shape, bench.case);
    bench.fill();
    // The arms cut a pass of four samples too, which the rule keeps whole.
    reims_vgpu_vulkan::core::testkit::CUT_SAMPLES.set(true);
    let mut seen = ARMS.map(|_| FRAME_FIGURES.map(|_| Vec::new()));
    let mut cb_obj_id = 0x10_0000;
    for frame in 0..WARM_FRAMES + frames {
        for (n, arm) in ARMS.iter().enumerate() {
            cb_obj_id += 1;
            let message = message(&ops, cb_obj_id);
            bench.place(frame);
            cmdbuf::EVEN_CUTS.set(arm.cuts);
            let parts = bench.decoder.parts_cut();
            let start = Instant::now();
            let before = counts();
            let answer = bench.decoder.decode(&bench.device, &message).unwrap();
            let spent = counts() - before;
            let walked = start.elapsed();
            cmdbuf::EVEN_CUTS.set(None);
            let cut = bench.decoder.parts_cut() - parts;
            assert!(
                arm.cuts.is_none_or(|n| n as u64 == cut),
                "{arm:?}: {cut} cuts"
            );
            assert_eq!(answer, Ok(()));
            let (record, at) = (bench.completed)
                .recv_timeout(Duration::from_secs(30))
                .expect("a frame never completed");
            assert_eq!((record.cb_obj_id, record.status), (cb_obj_id, 0));
            if frame < WARM_FRAMES {
                continue;
            }
            let gpu_ns = record.gpu_end_ns.saturating_sub(record.gpu_start_ns);
            for (values, value) in seen[n].iter_mut().zip([
                spent.0[0] as f64 / 1e6,
                walked.as_secs_f64() * 1e3,
                spent.0[1] as f64 / shape.draws as f64,
                gpu_ns as f64 / 1e6,
                (at - start).as_secs_f64() * 1e3,
                cut as f64,
            ]) {
                values.push(value);
            }
        }
    }
    println!(
        "{name}: {} in {frames} frames an arm, in turn, of {} indexed draws in one pass of {} x {}, \
         {}, {} bytes of attachments, the chunks {:?}, unified memory {}",
        bench.device.caps().name.as_deref().unwrap_or("?"),
        shape.draws,
        side(),
        height(),
        bench.case.name,
        bench.case.bytes() * side() * height(),
        bench.chunks,
        bench.unified
    );
    for (arm, figures) in ARMS.iter().zip(&mut seen) {
        println!("  {}", arm.name);
        for (figure, values) in FRAME_FIGURES.iter().zip(figures) {
            let [median, lowest, highest] = spread(values);
            println!("    {figure:>20}: {median:9.3} [{lowest:.3}, {highest:.3}]");
        }
    }
}

/// Every frame binds each fish's uniforms 256 bytes after the fish's before it, in a new chunk
/// every 256, and draws it with an index buffer that changes with the species alone; it names
/// every written byte of its chunks once. Each object it names has an id of its own.
#[test]
fn a_frame_binds_and_draws_each_fish() {
    let ops = frame_ops(shape(700), &CASES[0]);
    let (mut rest, mut binds, mut draws, mut written) = (&ops[..], Vec::new(), Vec::new(), 0);
    while !rest.is_empty() {
        let (header, _) = RgfxOpHeader::read_from_prefix(rest).unwrap();
        let body = &rest[8..header.len as usize];
        match header.tag {
            RGFX_OP_RENDER_SET_VERTEX_BUFFER => {
                let bind = RgfxOpSetVertexBuffer::read_from_bytes(body).unwrap();
                if bind.index == UNIFORMS {
                    binds.push((bind.buffer_obj_id, bind.offset));
                }
            }
            RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES => {
                let draw = RgfxOpDrawIndexedPrimitives::read_from_bytes(body).unwrap();
                draws.push(draw.index_buffer_obj_id);
            }
            RGFX_OP_UPLOADS_WRITTEN => {
                written += (body.chunks(size_of::<RgfxUploadWritten>()))
                    .map(|w| RgfxUploadWritten::read_from_bytes(w).unwrap().length)
                    .sum::<u64>();
            }
            _ => {}
        }
        rest = &rest[header.len as usize..];
    }
    let expected: Vec<_> = (0..700)
        .map(|n| (MANAGED_CHUNK_ID + n / 256, n % 256 * STEP))
        .collect();
    assert_eq!(binds, expected);
    assert_eq!(draws.len(), 700);
    draws.dedup();
    assert_eq!(draws.len() as u64, SPECIES);
    assert_eq!(written, 700 * STEP);
    let chunks = shape(30_000).chunks();
    let mut ids = vec![QUEUE_ID, CANVAS_ID, DEPTH_ID, CONSTANTS_ID, SAMPLER_ID];
    ids.extend([FISH_PIPELINE_ID, DEPTH_STATE_ID, RESOLVED_ID]);
    ids.extend((0..MORE_COLOURS.len() as u64).flat_map(|n| [MORE_ID + n, FULL_PIPELINE_ID + n]));
    ids.extend((0..SPECIES).map(|n| TEXTURE_ID + n));
    ids.extend((0..shape(30_000).slabs()).map(|n| HEAP_ID + n));
    ids.extend((0..chunks).flat_map(|n| [CHUNK_ID + n, MANAGED_CHUNK_ID + n]));
    ids.extend((0..SPECIES * MESH_BUFFERS).map(|n| MANAGED_MESH_ID + n));
    let named = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), named, "an id names two objects");
}

/// A frame of `draws` fish.
fn shape(draws: usize) -> Shape {
    Shape {
        cbs: 1,
        draws,
        stream: Stream::Fish,
        groups: 1,
        passes: 1,
    }
}

/// On the rt platform.
#[test]
#[ignore = "a measurement, run by hand in a release build holding the GPU: prints a frame's times"]
fn on_rt_fish_cost() {
    let draws = env_u64("FISH_COST_DRAWS", 30_000) as usize;
    let case = std::env::var("FISH_COST_CASE").unwrap_or_else(|_| CASES[0].name.to_owned());
    let case = (CASES.iter().find(|c| c.name == case)).expect("FISH_COST_CASE: one of CASES");
    measure_fish(
        "rt",
        Fish::<reims_vgpu_vulkan::RtPlatform>::new(shape(draws), case),
    );
}
