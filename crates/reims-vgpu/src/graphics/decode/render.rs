//! The render-encoder op decoder: one arm per [`reims_vgpu_graphics::ops::render`] op,
//! turning a wire op into a `RenderCmd` on the open `P::RenderEncoder`
//! (docs/graphics-kext/design.md, "Stage 3 wire protocol"). The command-buffer
//! walk ([`super::cmdbuf`]) routes every render-group op
//! (`tag >> 12 == `[`RGFX_OP_GROUP_RENDER`](reims_vgpu_graphics::ops::RGFX_OP_GROUP_RENDER))
//! here.
//!
//! Each arm reads its op's body with zerocopy, resolves its object references
//! through the [object-resolution API](super) (`require_*`/`get_*`), and sends the
//! matching [`RenderCmd`] with [`RenderEncoder::encode`]. A body too short for its
//! op faults the exec ([`super::op_fault`]); a bad reference faults through the
//! resolution API.
//!
//! This covers the whole `RenderCommand` set: the state setters, every draw,
//! indexed draw, patch draw and indirect draw, the per-tile dispatches, the
//! `useResource(s)`/`useHeap(s)` binds, the memory barrier, fence update and wait,
//! `executeCommands`, the colour/depth/stencil store actions and resolve textures,
//! tessellation, the viewport and scissor arrays, amplification and visibility. One
//! command — `endEncoding` — has no op here: it is the framing `ENCODER_END`, which
//! the command-buffer walk ([`super::cmdbuf`]) sends when it drops the encoder.
//!
//! The array-tailed binds (`setVertexBuffers:`, `useResources:`, `setViewports:`, …)
//! read a fixed head then the trailing element array ([`tail`]), resolve each
//! element's reference, and pass the encode a local slice ([`Listed`]) of the decoder's
//! handles, borrowed for the op.

use std::cell::Cell;
use std::marker::PhantomData;

// The render-op tags and body structs (`Rgfx*`): the whole render group, so a glob.
use reims_vgpu_graphics::ops::render::*;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::blit::ResourceRef;
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder};
use reims_vgpu_vulkan::core::platform::types::{
    MtlOrigin, MtlRegion, MtlScissorRect, MtlSize, MtlViewport, NsRange,
    VertexAmplificationViewMapping,
};
use reims_vgpu_vulkan::core::raise::{OnFault, Raise, RaiseResult};
use zerocopy::{FromBytes, Immutable};

use super::refused::{self, Bound, Marks, Slot, Stage};
use super::{GraphicsDecoder, op_fault};

/// Reads op body `T` from `payload`, or an exec fault when it is too short.
#[inline]
fn body<T: FromBytes>(tag: u16, payload: &[u8]) -> RaiseResult<T> {
    match T::read_from_prefix(payload) {
        Ok((t, _)) => Ok(t),
        Err(_) => Err(short_body(tag)),
    }
}

/// The exec fault of render op `tag`, whose body is too short: out of line, as no well-formed
/// op meets it.
#[cold]
#[inline(never)]
fn short_body(tag: u16) -> Raise {
    op_fault(format_args!("render op {tag:#06x}: body too short"))
}

/// The `count` trailing elements of `E` in `payload` starting at `head`, read in place without
/// heap allocation, or an exec fault when the body is too short for them.
#[inline]
fn tail<E: FromBytes + Immutable>(
    tag: u16,
    payload: &[u8],
    head: usize,
    count: usize,
) -> RaiseResult<Tail<'_, E>> {
    let stride = size_of::<E>();
    let Some(span) = count.checked_mul(stride) else {
        return Err(short_array(tag, count));
    };
    let Some(end) = head.checked_add(span) else {
        return Err(short_array(tag, count));
    };
    let Some(bytes) = payload.get(head..end) else {
        return Err(short_array(tag, count));
    };
    Ok(Tail {
        bytes,
        count,
        record: PhantomData,
    })
}

/// The exec fault of render op `tag`, whose body is too short for its trailing array.
#[cold]
#[inline(never)]
fn short_array(tag: u16, count: usize) -> Raise {
    op_fault(format_args!(
        "render op {tag:#06x}: body too short for its {count}-element array"
    ))
}

/// Trailing array elements of `E` inside an op payload, iterated zero-copy.
struct Tail<'p, E> {
    bytes: &'p [u8],
    count: usize,
    record: PhantomData<E>,
}

impl<'p, E: FromBytes + Immutable> Tail<'p, E> {
    /// How many elements it holds.
    #[inline]
    fn len(&self) -> usize {
        self.count
    }

    /// Each element, in order.
    #[inline]
    fn iter(&self) -> impl Iterator<Item = E> + 'p {
        (self.bytes.chunks_exact(size_of::<E>())).filter_map(|r| E::read_from_bytes(r).ok())
    }
}

/// Stack capacity for resolved render array bindings before spilling to the heap.
const ON_STACK: usize = 16;

/// Stack-backed slice buffer for array-tailed render ops so typical binds (<= 16 slots) avoid
/// heap allocation entirely.
enum Listed<T> {
    Stack { items: [T; ON_STACK], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy + Default> Listed<T> {
    /// An empty buffer sized for `count` entries.
    #[inline]
    fn new(count: usize) -> Listed<T> {
        if count <= ON_STACK {
            Listed::Stack {
                items: [T::default(); ON_STACK],
                len: 0,
            }
        } else {
            Listed::Heap(Vec::with_capacity(count))
        }
    }

    /// Appends `entry`.
    #[inline]
    fn push(&mut self, entry: T) {
        match self {
            Listed::Stack { items, len } if *len < ON_STACK => {
                items[*len] = entry;
                *len += 1;
            }
            Listed::Stack { items, len } => {
                let mut all = Vec::with_capacity(*len + 1);
                all.extend_from_slice(&items[..*len]);
                all.push(entry);
                *self = Listed::Heap(all);
            }
            Listed::Heap(all) => all.push(entry),
        }
    }

    /// Its entries, in order.
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Listed::Stack { items, len } => &items[..*len],
            Listed::Heap(all) => all,
        }
    }
}

/// Resolves one resource-array element: `None` for 0, else the object its
/// [kind](reims_vgpu_graphics::ops::render::RGFX_RESOURCE_KIND_BUFFER) names (a miss or an
/// unknown kind faults); `None` too for an object whose create the host refused, which no draw
/// reads ([`refused`]).
fn resolve_resource<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    e: &RgfxResourceBinding,
) -> RaiseResult<Option<ResourceRef<'a, P>>> {
    if e.obj_id == 0 {
        return Ok(None);
    }
    match e.kind {
        RGFX_RESOURCE_KIND_NONE => Ok(None),
        RGFX_RESOURCE_KIND_BUFFER => {
            refused::some_or_nil(objs.require_buffer(e.obj_id).map(ResourceRef::Buffer))
        }
        RGFX_RESOURCE_KIND_TEXTURE => {
            refused::some_or_nil(objs.require_texture(e.obj_id).map(ResourceRef::Texture))
        }
        RGFX_RESOURCE_KIND_ICB => refused::some_or_nil(
            objs.require_indirect_command_buffer(e.obj_id)
                .map(ResourceRef::Icb),
        ),
        other => Err(op_fault(format_args!(
            "useResources: resource {} has unknown kind {other}",
            e.obj_id
        ))),
    }
}

/// Resolves a buffer-binding array of `stage`'s from slot `first` into its objects (nil for 0)
/// and their offsets, in order: an object whose create the host refused is nil, and marks its
/// slot in `marks` ([`refused`]).
#[allow(clippy::type_complexity)] // the pair mirrors the `buffers`/`offsets` arguments
fn resolve_buffers<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    es: &Tail<'_, RgfxBufferBinding>,
    (marks, stage, first): (&Marks, Stage, u64),
) -> RaiseResult<(Listed<Option<&'a P::Buffer>>, Listed<u64>)> {
    let mut named = Listed::new(es.len());
    let mut offsets = Listed::new(es.len());
    for (i, e) in (0u64..).zip(es.iter()) {
        named.push(refused::bind!(
            marks,
            Slot::new(stage, Bound::Buffer, first.wrapping_add(i)),
            objs.slot_buffer(stage, e.buffer_obj_id)
        ));
        offsets.push(e.offset);
    }
    Ok((named, offsets))
}

/// Resolves a texture-binding array of `stage`'s from slot `first` into its objects (nil for
/// 0), in order, as [`resolve_buffers`] does, each bound at its slot
/// ([`GraphicsDecoder::slot_texture`]).
fn resolve_textures<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    es: &Tail<'_, RgfxTextureBinding>,
    (marks, stage, first): (&Marks, Stage, u64),
) -> RaiseResult<Listed<Option<&'a P::Texture>>> {
    let mut named = Listed::new(es.len());
    for (i, e) in (0u64..).zip(es.iter()) {
        let index = first.wrapping_add(i);
        named.push(refused::bind!(
            marks,
            Slot::new(stage, Bound::Texture, index),
            objs.slot_texture((stage, index), e.texture_obj_id)
        ));
    }
    Ok(named)
}

/// Resolves a sampler-binding array of `stage`'s from slot `first` into its objects (nil for
/// 0), in order, as [`resolve_buffers`] does.
fn resolve_samplers<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    es: &Tail<'_, RgfxSamplerBinding>,
    (marks, stage, first): (&Marks, Stage, u64),
) -> RaiseResult<Listed<Option<&'a P::SamplerState>>> {
    let mut named = Listed::new(es.len());
    for (i, e) in (0u64..).zip(es.iter()) {
        named.push(refused::bind!(
            marks,
            Slot::new(stage, Bound::Sampler, first.wrapping_add(i)),
            objs.get_sampler(e.sampler_obj_id)
        ));
    }
    Ok(named)
}

/// Resolves a sampler-with-LOD-clamps array of `stage`'s from slot `first` into its objects
/// (nil for 0) and the min and max LOD clamps, each in order, as [`resolve_buffers`] does.
#[allow(clippy::type_complexity)] // the triple mirrors the three array arguments
fn resolve_samplers_lod<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    es: &Tail<'_, RgfxSamplerLodBinding>,
    (marks, stage, first): (&Marks, Stage, u64),
) -> RaiseResult<(
    Listed<Option<&'a P::SamplerState>>,
    Listed<f32>,
    Listed<f32>,
)> {
    let mut named = Listed::new(es.len());
    let mut mins = Listed::new(es.len());
    let mut maxs = Listed::new(es.len());
    for (i, e) in (0u64..).zip(es.iter()) {
        named.push(refused::bind!(
            marks,
            Slot::new(stage, Bound::Sampler, first.wrapping_add(i)),
            objs.get_sampler(e.sampler_obj_id)
        ));
        mins.push(f32::from_bits(e.lod_min_clamp_bits));
        maxs.push(f32::from_bits(e.lod_max_clamp_bits));
    }
    Ok((named, mins, maxs))
}

/// Resolves a heap array into its objects (nil for 0, and for a heap whose create the host
/// refused), in order.
fn resolve_heaps<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    es: &Tail<'_, RgfxHeapBinding>,
) -> RaiseResult<Listed<Option<&'a P::Heap>>> {
    let mut named = Listed::new(es.len());
    for e in es.iter() {
        named.push(refused::or_nil(objs.get_heap(e.heap_obj_id))?);
    }
    Ok(named)
}

/// Resolves a resource array into the objects it names, in order.
fn resolve_resources<'a, P: Platform>(
    objs: &'a GraphicsDecoder<P>,
    es: &Tail<'_, RgfxResourceBinding>,
) -> RaiseResult<Listed<Option<ResourceRef<'a, P>>>> {
    let mut resources = Listed::new(es.len());
    for e in es.iter() {
        resources.push(resolve_resource(objs, &e)?);
    }
    Ok(resources)
}

/// Whether render op `tag` draws (or dispatches its tiles, or executes an indirect command
/// buffer): one dropped while a slot of its encoder's state holds an object whose create the
/// host refused ([`refused`]).
pub(crate) fn draws(tag: u16) -> bool {
    matches!(
        tag,
        RGFX_OP_RENDER_DRAW_PRIMITIVES
            | RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES
            | RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES
            | RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE
            | RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT
            | RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES
            | RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE
            | RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT
            | RGFX_OP_RENDER_DRAW_PATCHES
            | RGFX_OP_RENDER_DRAW_PATCHES_INDIRECT
            | RGFX_OP_RENDER_DRAW_INDEXED_PATCHES
            | RGFX_OP_RENDER_DRAW_INDEXED_PATCHES_INDIRECT
            | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE
            | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION
            | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION_INDEX
            | RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER
            | RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT
            | RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS
            | RGFX_OP_RENDER_DRAW_MESH_THREADS
            | RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT
    )
}

/// The objects render op `tag` names, read from its body `payload` with the types [`decode_op`]
/// reads it with, for a walk to find them in its view of the table before it reaches them
/// (`cmdbuf`'s `find_named`), as `compute::names` reads a compute op's: each id but nil goes to
/// `found`, in the order the op names them, until it answers false. `None` for a tag
/// [`decode_op`] does not decode; `Some(false)` where `found` answered false, or the body is too
/// short for what it names, where the walk faults; else `Some(true)`. Each op [`decode_op`]
/// decodes has an arm here, those that name no object among them
/// (`every_render_op_decoded_is_read_for_its_names`).
pub(super) fn names(tag: u16, payload: &[u8], found: &mut impl FnMut(u64) -> bool) -> Option<bool> {
    /// Op body `T`, as [`body`] reads it.
    fn head<T: FromBytes>(payload: &[u8]) -> Option<T> {
        T::read_from_prefix(payload).ok().map(|(t, _)| t)
    }
    /// The `count` elements of `E` after head `H`, as [`tail`] reads them: `None` where the body
    /// is too short for them.
    fn run<H, E: FromBytes>(payload: &[u8], count: u64) -> Option<impl Iterator<Item = E>> {
        let count = usize::try_from(count).ok()?;
        let stride = size_of::<E>();
        let tail = payload.get(size_of::<H>()..)?;
        if count > tail.len() / stride {
            return None;
        }
        Some(
            tail.chunks_exact(stride)
                .take(count)
                .filter_map(|e| E::read_from_bytes(e).ok()),
        )
    }
    /// Each of `ids` but nil to `found`: whether it wants more.
    fn each(found: &mut impl FnMut(u64) -> bool, ids: impl IntoIterator<Item = u64>) -> bool {
        ids.into_iter().filter(|&id| id != 0).all(found)
    }
    /// The buffers of buffer-binding array op `H`, whose head holds the array's length.
    fn buffers<H: FromBytes>(
        payload: &[u8],
        length: impl Fn(&H) -> u64,
        found: &mut impl FnMut(u64) -> bool,
    ) -> Option<bool> {
        head::<H>(payload)
            .and_then(|m| run::<H, RgfxBufferBinding>(payload, length(&m)))
            .map(|r| each(found, r.map(|e| e.buffer_obj_id)))
    }
    /// The textures of texture-binding array op `H`, as [`buffers`] reads its buffers.
    fn textures<H: FromBytes>(
        payload: &[u8],
        length: impl Fn(&H) -> u64,
        found: &mut impl FnMut(u64) -> bool,
    ) -> Option<bool> {
        head::<H>(payload)
            .and_then(|m| run::<H, RgfxTextureBinding>(payload, length(&m)))
            .map(|r| each(found, r.map(|e| e.texture_obj_id)))
    }
    /// The samplers of sampler-binding array op `H`, as [`buffers`] reads its buffers.
    fn samplers<H: FromBytes>(
        payload: &[u8],
        length: impl Fn(&H) -> u64,
        found: &mut impl FnMut(u64) -> bool,
    ) -> Option<bool> {
        head::<H>(payload)
            .and_then(|m| run::<H, RgfxSamplerBinding>(payload, length(&m)))
            .map(|r| each(found, r.map(|e| e.sampler_obj_id)))
    }
    /// The samplers of sampler-with-LOD-clamps array op `H`, as [`buffers`] reads its buffers.
    fn samplers_lod<H: FromBytes>(
        payload: &[u8],
        length: impl Fn(&H) -> u64,
        found: &mut impl FnMut(u64) -> bool,
    ) -> Option<bool> {
        head::<H>(payload)
            .and_then(|m| run::<H, RgfxSamplerLodBinding>(payload, length(&m)))
            .map(|r| each(found, r.map(|e| e.sampler_obj_id)))
    }
    /// The heaps of heap array op `H`, whose head holds the array's count.
    fn heaps<H: FromBytes>(
        payload: &[u8],
        count: impl Fn(&H) -> u64,
        found: &mut impl FnMut(u64) -> bool,
    ) -> Option<bool> {
        head::<H>(payload)
            .and_then(|m| run::<H, RgfxHeapBinding>(payload, count(&m)))
            .map(|r| each(found, r.map(|e| e.heap_obj_id)))
    }
    /// The objects of resource array op `H`, as [`resolve_resource`] resolves them: a nil kind
    /// names none.
    fn resources<H: FromBytes>(
        payload: &[u8],
        count: impl Fn(&H) -> u64,
        found: &mut impl FnMut(u64) -> bool,
    ) -> Option<bool> {
        head::<H>(payload)
            .and_then(|m| run::<H, RgfxResourceBinding>(payload, count(&m)))
            .map(|r| {
                each(
                    found,
                    r.filter(|e| e.kind != RGFX_RESOURCE_KIND_NONE)
                        .map(|e| e.obj_id),
                )
            })
    }
    let more = match tag {
        RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE => {
            head::<RgfxOpSetRenderPipelineState>(payload).map(|m| each(found, [m.pipeline_obj_id]))
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFER => {
            head::<RgfxOpSetVertexBuffer>(payload).map(|m| each(found, [m.buffer_obj_id]))
        }
        RGFX_OP_RENDER_SET_FRAGMENT_BUFFER => {
            head::<RgfxOpSetFragmentBuffer>(payload).map(|m| each(found, [m.buffer_obj_id]))
        }
        RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE => {
            head::<RgfxOpSetFragmentTexture>(payload).map(|m| each(found, [m.texture_obj_id]))
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES => head::<RgfxOpDrawIndexedPrimitives>(payload)
            .map(|m| each(found, [m.index_buffer_obj_id])),
        RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT => head::<RgfxOpDrawPrimitivesIndirect>(payload)
            .map(|m| each(found, [m.indirect_buffer_obj_id])),
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES => {
            head::<RgfxOpDrawIndexedPrimitivesInstances>(payload)
                .map(|m| each(found, [m.index_buffer_obj_id]))
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE => {
            head::<RgfxOpDrawIndexedPrimitivesBase>(payload)
                .map(|m| each(found, [m.index_buffer_obj_id]))
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT => {
            head::<RgfxOpDrawIndexedPrimitivesIndirect>(payload)
                .map(|m| each(found, [m.index_buffer_obj_id, m.indirect_buffer_obj_id]))
        }
        RGFX_OP_RENDER_DRAW_PATCHES => {
            head::<RgfxOpDrawPatches>(payload).map(|m| each(found, [m.patch_index_buffer_obj_id]))
        }
        RGFX_OP_RENDER_DRAW_PATCHES_INDIRECT => {
            head::<RgfxOpDrawPatchesIndirect>(payload).map(|m| {
                each(
                    found,
                    [m.patch_index_buffer_obj_id, m.indirect_buffer_obj_id],
                )
            })
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PATCHES => head::<RgfxOpDrawIndexedPatches>(payload).map(|m| {
            each(
                found,
                [
                    m.patch_index_buffer_obj_id,
                    m.control_point_index_buffer_obj_id,
                ],
            )
        }),
        RGFX_OP_RENDER_DRAW_INDEXED_PATCHES_INDIRECT => {
            head::<RgfxOpDrawIndexedPatchesIndirect>(payload).map(|m| {
                each(
                    found,
                    [
                        m.patch_index_buffer_obj_id,
                        m.control_point_index_buffer_obj_id,
                        m.indirect_buffer_obj_id,
                    ],
                )
            })
        }
        RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER => head::<RgfxOpExecuteCommandsInBuffer>(payload)
            .map(|m| each(found, [m.indirect_command_buffer_obj_id])),
        RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT => head::<RgfxOpExecuteCommandsIndirect>(payload)
            .map(|m| {
                each(
                    found,
                    [
                        m.indirect_command_buffer_obj_id,
                        m.indirect_range_buffer_obj_id,
                    ],
                )
            }),
        RGFX_OP_RENDER_UPDATE_FENCE => {
            head::<RgfxOpUpdateFence>(payload).map(|m| each(found, [m.fence_obj_id]))
        }
        RGFX_OP_RENDER_WAIT_FOR_FENCE => {
            head::<RgfxOpWaitForFence>(payload).map(|m| each(found, [m.fence_obj_id]))
        }
        RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE => head::<RgfxOpSetDepthStencilState>(payload)
            .map(|m| each(found, [m.depth_stencil_state_obj_id])),
        RGFX_OP_RENDER_SET_COLOR_RESOLVE_TEXTURE => {
            head::<RgfxOpSetColorResolveTexture>(payload).map(|m| each(found, [m.texture_obj_id]))
        }
        RGFX_OP_RENDER_SET_DEPTH_RESOLVE_TEXTURE => {
            head::<RgfxOpSetDepthResolveTexture>(payload).map(|m| each(found, [m.texture_obj_id]))
        }
        RGFX_OP_RENDER_SET_STENCIL_RESOLVE_TEXTURE => {
            head::<RgfxOpSetStencilResolveTexture>(payload).map(|m| each(found, [m.texture_obj_id]))
        }
        RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_BUFFER => {
            head::<RgfxOpSetTessellationFactorBuffer>(payload)
                .map(|m| each(found, [m.buffer_obj_id]))
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFERS => {
            buffers(payload, |m: &RgfxOpSetVertexBuffers| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS => buffers(
            payload,
            |m: &RgfxOpSetFragmentBuffers| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_TILE_BUFFERS => {
            buffers(payload, |m: &RgfxOpSetTileBuffers| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_OBJECT_BUFFERS => {
            buffers(payload, |m: &RgfxOpSetObjectBuffers| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_MESH_BUFFERS => {
            buffers(payload, |m: &RgfxOpSetMeshBuffers| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES => {
            head::<RgfxOpSetVertexBuffersAttributeStrides>(payload)
                .and_then(|m| {
                    run::<RgfxOpSetVertexBuffersAttributeStrides, RgfxBufferStrideBinding>(
                        payload,
                        m.range_length,
                    )
                })
                .map(|r| each(found, r.map(|e| e.buffer_obj_id)))
        }
        RGFX_OP_RENDER_SET_VERTEX_TEXTURES => {
            textures(payload, |m: &RgfxOpSetVertexTextures| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_FRAGMENT_TEXTURES => textures(
            payload,
            |m: &RgfxOpSetFragmentTextures| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_TILE_TEXTURES => {
            textures(payload, |m: &RgfxOpSetTileTextures| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_OBJECT_TEXTURES => {
            textures(payload, |m: &RgfxOpSetObjectTextures| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_MESH_TEXTURES => {
            textures(payload, |m: &RgfxOpSetMeshTextures| m.range_length, found)
        }
        RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES => samplers(
            payload,
            |m: &RgfxOpSetVertexSamplerStates| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES => samplers(
            payload,
            |m: &RgfxOpSetFragmentSamplerStates| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES => samplers(
            payload,
            |m: &RgfxOpSetTileSamplerStates| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES => samplers(
            payload,
            |m: &RgfxOpSetObjectSamplerStates| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES => samplers(
            payload,
            |m: &RgfxOpSetMeshSamplerStates| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS => samplers_lod(
            payload,
            |m: &RgfxOpSetVertexSamplerStatesLodClamps| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS => samplers_lod(
            payload,
            |m: &RgfxOpSetFragmentSamplerStatesLodClamps| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES_LOD_CLAMPS => samplers_lod(
            payload,
            |m: &RgfxOpSetTileSamplerStatesLodClamps| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS => samplers_lod(
            payload,
            |m: &RgfxOpSetObjectSamplerStatesLodClamps| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS => samplers_lod(
            payload,
            |m: &RgfxOpSetMeshSamplerStatesLodClamps| m.range_length,
            found,
        ),
        RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT => {
            head::<RgfxOpDrawMeshThreadgroupsIndirect>(payload)
                .map(|m| each(found, [m.indirect_buffer_obj_id]))
        }
        RGFX_OP_RENDER_USE_HEAPS => heaps(payload, |m: &RgfxOpUseHeaps| m.count, found),
        RGFX_OP_RENDER_USE_HEAPS_STAGES => {
            heaps(payload, |m: &RgfxOpUseHeapsStages| m.count, found)
        }
        RGFX_OP_RENDER_USE_RESOURCES => resources(payload, |m: &RgfxOpUseResources| m.count, found),
        RGFX_OP_RENDER_USE_RESOURCES_STAGES => {
            resources(payload, |m: &RgfxOpUseResourcesStages| m.count, found)
        }
        // The ops that name no object.
        RGFX_OP_RENDER_SET_VIEWPORT
        | RGFX_OP_RENDER_SET_SCISSOR_RECT
        | RGFX_OP_RENDER_DRAW_PRIMITIVES
        | RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES
        | RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE
        | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE
        | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION
        | RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION_INDEX
        | RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE
        | RGFX_OP_RENDER_SET_CULL_MODE
        | RGFX_OP_RENDER_SET_FRONT_FACING_WINDING
        | RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE
        | RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI
        | RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE
        | RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION
        | RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION
        | RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION_OPTIONS
        | RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS
        | RGFX_OP_RENDER_SET_COLOR_STORE_ACTION
        | RGFX_OP_RENDER_SET_COLOR_STORE_ACTION_OPTIONS
        | RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE
        | RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_MODE
        | RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_TILE_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET_ATTRIBUTE_STRIDE
        | RGFX_OP_RENDER_SET_THREADGROUP_MEMORY_LENGTH
        | RGFX_OP_RENDER_SET_ALPHA_TEST_REFERENCE_VALUE
        | RGFX_OP_RENDER_SET_LINE_WIDTH
        | RGFX_OP_RENDER_SET_POINT_SIZE
        | RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_SCALE
        | RGFX_OP_RENDER_SET_BLEND_COLOR_RED
        | RGFX_OP_RENDER_SET_DEPTH_BIAS
        | RGFX_OP_RENDER_SET_VIEWPORT_TRANSFORM_ENABLED
        | RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED
        | RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE
        | RGFX_OP_RENDER_SET_DEPTH_CLEARED
        | RGFX_OP_RENDER_SET_STENCIL_CLEARED
        | RGFX_OP_RENDER_SET_OBJECT_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_MESH_BUFFER_OFFSET
        | RGFX_OP_RENDER_SET_OBJECT_THREADGROUP_MEMORY_LENGTH
        | RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS
        | RGFX_OP_RENDER_DRAW_MESH_THREADS
        | RGFX_OP_RENDER_SET_SCISSOR_RECTS
        | RGFX_OP_RENDER_SET_VIEWPORTS
        | RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_COUNT => Some(true),
        _ => return None,
    };
    Some(more.unwrap_or(false))
}

/// A grid or threadgroup size of the wire (width, height, depth) as Metal's `MTLSize`.
fn size([width, height, depth]: [u64; 3]) -> MtlSize {
    MtlSize::new(width, height, depth)
}

/// What the render ops' checks read of the open encoder's pass, which its
/// `ENCODER_BEGIN_RENDER` describes, and what they keep of the ops before them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PassFacts {
    /// The length of the pass's visibility result buffer, `None` where it has none.
    pub(crate) visibility_length: Option<u64>,
    /// The offset of the last `Counting` or `Boolean` visibility result mode the pass's ops set,
    /// `None` before one ([`visibility_offset`]).
    pub(crate) result_offset: Cell<Option<u64>>,
    /// The encoder's slots that hold an object whose create the host refused ([`refused`]).
    pub(crate) refused: Marks,
}

/// The bytes of one visibility result.
const VISIBILITY_RESULT_BYTES: u64 = 8;

/// Whether `setVisibilityResultMode:offset:` of `mode` at `offset` is refused in a pass `pass`
/// describes, and why: a mode other than `Disabled` in a pass without a visibility result
/// buffer, where plain Metal's process ends (SIGSEGV; metal2vulkan's measurement on the M3 Max,
/// macOS 27.0.1), or one whose 8 bytes run past the buffer's length, which the GPU would write
/// outside the buffer and which only Metal's validation stops. `Disabled` writes nothing at its
/// offset on the AMD Radeon Pro 5300M and the Intel UHD 630 under macOS 26.7.1 (measured), so
/// any offset is taken, with a buffer or none.
fn visibility_refused(pass: &PassFacts, mode: u64, offset: u64) -> Option<&'static str> {
    if mode == 0 {
        return None;
    }
    match pass.visibility_length {
        None => Some("a visibility result mode in a pass with no visibility result buffer"),
        Some(length) => offset
            .checked_add(VISIBILITY_RESULT_BYTES)
            .is_none_or(|end| end > length)
            .then_some("a visibility result offset whose 8 bytes run past the buffer's end"),
    }
}

/// The offset `setVisibilityResultMode:offset:` of `mode` at `offset` is sent at, in the pass
/// `pass` describes, which keeps it: a `Counting` or `Boolean` mode's own, and a `Disabled` one's
/// own until the pass's ops set one of those, then the offset of the last such one. Once a mode
/// was set in an encoder, draws under `Disabled` at offsets no mode was set at make the M3 Max
/// under macOS 27 write 0 at the last of them, and at an offset a mode was set at it leaves the
/// result there as it was (measured: 0 at 8 after `Counting` at 0, and at 24 after `Disabled` at
/// 0 then at 24); the AMD Radeon Pro 5300M and the Intel UHD 630 under macOS 26.7.1, and
/// metal2vulkan's runtime, write nothing at either (measured). So a draw under `Disabled` writes
/// nothing on any host: that of a parallel pass's later sub-encoder among them, which the bundle
/// starts at `Disabled` at 0 where the one before set a mode, and whose draws write nothing on
/// any Mac.
fn visibility_offset(pass: &PassFacts, mode: u64, offset: u64) -> u64 {
    if mode != 0 {
        pass.result_offset.set(Some(offset));
        return offset;
    }
    pass.result_offset.get().unwrap_or(offset)
}

/// Decodes one render-encoder op: `tag` its op, `payload` its body (the bytes
/// after the [`RgfxOpHeader`](reims_vgpu_graphics::ops::RgfxOpHeader)). `objs` resolves
/// object references, `enc` is the open render encoder, `pass` what its ops' checks read of
/// its pass, and `on` says how an encode's raise is taken. `Ok(true)` when the op was handled,
/// `Ok(false)` for an unknown tag (the walk then faults); a platform raise, a bad reference or
/// an op the pass refuses propagates as `Err`.
pub(crate) fn decode_op<P: Platform>(
    tag: u16,
    payload: &[u8],
    objs: &GraphicsDecoder<P>,
    enc: &P::RenderEncoder,
    pass: &PassFacts,
    on: OnFault,
) -> RaiseResult<bool> {
    match tag {
        RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE => {
            let m: RgfxOpSetRenderPipelineState = body(tag, payload)?;
            let slot = Slot::state(Bound::Pipeline);
            let pipeline = refused::bind!(
                pass.refused,
                slot,
                objs.get_render_pipeline(m.pipeline_obj_id)
            );
            // A refused pipeline is not set: the encoder's draws are dropped until the next
            // ([`refused`]).
            if pass.refused.holds(slot) {
                objs.pipeline_bound(0);
                return Ok(true);
            }
            enc.encode(
                on,
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: pipeline,
                },
            )?
            .go_on();
            objs.pipeline_bound(m.pipeline_obj_id);
            objs.pipeline_set(true, m.pipeline_obj_id);
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFER => {
            let m: RgfxOpSetVertexBuffer = body(tag, payload)?;
            let buffer = refused::bind!(
                pass.refused,
                Slot::new(Stage::Vertex, Bound::Buffer, m.index),
                objs.slot_buffer(Stage::Vertex, m.buffer_obj_id)
            );
            enc.encode(
                on,
                RenderCmd::SetVertexBuffer {
                    buffer,
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRAGMENT_BUFFER => {
            let m: RgfxOpSetFragmentBuffer = body(tag, payload)?;
            let buffer = refused::bind!(
                pass.refused,
                Slot::new(Stage::Fragment, Bound::Buffer, m.index),
                objs.slot_buffer(Stage::Fragment, m.buffer_obj_id)
            );
            enc.encode(
                on,
                RenderCmd::SetFragmentBuffer {
                    buffer,
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE => {
            let m: RgfxOpSetFragmentTexture = body(tag, payload)?;
            let texture = refused::bind!(
                pass.refused,
                Slot::new(Stage::Fragment, Bound::Texture, m.index),
                objs.slot_texture((Stage::Fragment, m.index), m.texture_obj_id)
            );
            enc.encode(
                on,
                RenderCmd::SetFragmentTexture {
                    texture,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VIEWPORT => {
            let m: RgfxOpSetViewport = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetViewport {
                    viewport: MtlViewport {
                        origin_x: f64::from_bits(m.origin_x_bits),
                        origin_y: f64::from_bits(m.origin_y_bits),
                        width: f64::from_bits(m.width_bits),
                        height: f64::from_bits(m.height_bits),
                        znear: f64::from_bits(m.znear_bits),
                        zfar: f64::from_bits(m.zfar_bits),
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_SCISSOR_RECT => {
            let m: RgfxOpSetScissorRect = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetScissorRect {
                    rect: MtlScissorRect {
                        x: m.x,
                        y: m.y,
                        width: m.width,
                        height: m.height,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_PRIMITIVES => {
            let m: RgfxOpDrawPrimitives = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DrawPrimitives {
                    primitive_type: m.primitive_type,
                    vertex_start: m.vertex_start,
                    vertex_count: m.vertex_count,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES => {
            let m: RgfxOpDrawIndexedPrimitives = body(tag, payload)?;
            // The index buffer must name an object (an indexed draw without one).
            let index_buffer = objs.require_buffer(m.index_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawIndexedPrimitives {
                    primitive_type: m.primitive_type,
                    index_count: m.index_count,
                    index_type: m.index_type,
                    index_buffer,
                    index_buffer_offset: m.index_buffer_offset,
                },
            )?
            .go_on();
        }

        // ---- Draws ----
        RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES => {
            let m: RgfxOpDrawPrimitivesInstances = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DrawPrimitivesInstances {
                    primitive_type: m.primitive_type,
                    vertex_start: m.vertex_start,
                    vertex_count: m.vertex_count,
                    instance_count: m.instance_count,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE => {
            let m: RgfxOpDrawPrimitivesBase = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DrawPrimitivesBase {
                    primitive_type: m.primitive_type,
                    vertex_start: m.vertex_start,
                    vertex_count: m.vertex_count,
                    instance_count: m.instance_count,
                    base_instance: m.base_instance,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT => {
            let m: RgfxOpDrawPrimitivesIndirect = body(tag, payload)?;
            // The indirect buffer must name an object.
            let indirect_buffer = objs.require_buffer(m.indirect_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawPrimitivesIndirect {
                    primitive_type: m.primitive_type,
                    indirect_buffer,
                    indirect_buffer_offset: m.indirect_buffer_offset,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES => {
            let m: RgfxOpDrawIndexedPrimitivesInstances = body(tag, payload)?;
            let index_buffer = objs.require_buffer(m.index_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawIndexedPrimitivesInstances {
                    primitive_type: m.primitive_type,
                    index_count: m.index_count,
                    index_type: m.index_type,
                    index_buffer,
                    index_buffer_offset: m.index_buffer_offset,
                    instance_count: m.instance_count,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE => {
            let m: RgfxOpDrawIndexedPrimitivesBase = body(tag, payload)?;
            let index_buffer = objs.require_buffer(m.index_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawIndexedPrimitivesBase {
                    primitive_type: m.primitive_type,
                    index_count: m.index_count,
                    index_type: m.index_type,
                    index_buffer,
                    index_buffer_offset: m.index_buffer_offset,
                    instance_count: m.instance_count,
                    base_vertex: m.base_vertex,
                    base_instance: m.base_instance,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT => {
            let m: RgfxOpDrawIndexedPrimitivesIndirect = body(tag, payload)?;
            let index_buffer = objs.require_buffer(m.index_buffer_obj_id)?;
            let indirect_buffer = objs.require_buffer(m.indirect_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawIndexedPrimitivesIndirect {
                    primitive_type: m.primitive_type,
                    index_type: m.index_type,
                    index_buffer,
                    index_buffer_offset: m.index_buffer_offset,
                    indirect_buffer,
                    indirect_buffer_offset: m.indirect_buffer_offset,
                },
            )?
            .go_on();
        }

        // ---- Patches ----
        RGFX_OP_RENDER_DRAW_PATCHES => {
            let m: RgfxOpDrawPatches = body(tag, payload)?;
            let patch_index_buffer = objs.get_buffer(m.patch_index_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawPatches {
                    number_of_patch_control_points: m.number_of_patch_control_points,
                    patch_start: m.patch_start,
                    patch_count: m.patch_count,
                    patch_index_buffer,
                    patch_index_buffer_offset: m.patch_index_buffer_offset,
                    instance_count: m.instance_count,
                    base_instance: m.base_instance,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_PATCHES_INDIRECT => {
            let m: RgfxOpDrawPatchesIndirect = body(tag, payload)?;
            let patch_index_buffer = objs.get_buffer(m.patch_index_buffer_obj_id)?;
            let indirect_buffer = objs.require_buffer(m.indirect_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawPatchesIndirect {
                    number_of_patch_control_points: m.number_of_patch_control_points,
                    patch_index_buffer,
                    patch_index_buffer_offset: m.patch_index_buffer_offset,
                    indirect_buffer,
                    indirect_buffer_offset: m.indirect_buffer_offset,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PATCHES => {
            let m: RgfxOpDrawIndexedPatches = body(tag, payload)?;
            let patch_index_buffer = objs.get_buffer(m.patch_index_buffer_obj_id)?;
            let control_point_index_buffer =
                objs.require_buffer(m.control_point_index_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawIndexedPatches {
                    number_of_patch_control_points: m.number_of_patch_control_points,
                    patch_start: m.patch_start,
                    patch_count: m.patch_count,
                    patch_index_buffer,
                    patch_index_buffer_offset: m.patch_index_buffer_offset,
                    control_point_index_buffer,
                    control_point_index_buffer_offset: m.control_point_index_buffer_offset,
                    instance_count: m.instance_count,
                    base_instance: m.base_instance,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_INDEXED_PATCHES_INDIRECT => {
            let m: RgfxOpDrawIndexedPatchesIndirect = body(tag, payload)?;
            let patch_index_buffer = objs.get_buffer(m.patch_index_buffer_obj_id)?;
            let control_point_index_buffer =
                objs.require_buffer(m.control_point_index_buffer_obj_id)?;
            let indirect_buffer = objs.require_buffer(m.indirect_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawIndexedPatchesIndirect {
                    number_of_patch_control_points: m.number_of_patch_control_points,
                    patch_index_buffer,
                    patch_index_buffer_offset: m.patch_index_buffer_offset,
                    control_point_index_buffer,
                    control_point_index_buffer_offset: m.control_point_index_buffer_offset,
                    indirect_buffer,
                    indirect_buffer_offset: m.indirect_buffer_offset,
                },
            )?
            .go_on();
        }

        // ---- Dispatch threads per tile ----
        RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE => {
            let m: RgfxOpDispatchThreadsPerTile = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DispatchThreadsPerTile {
                    threads_per_tile: MtlSize {
                        width: m.width,
                        height: m.height,
                        depth: m.depth,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION => {
            let m: RgfxOpDispatchThreadsPerTileInRegion = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DispatchThreadsPerTileInRegion {
                    threads_per_tile: MtlSize {
                        width: m.width,
                        height: m.height,
                        depth: m.depth,
                    },
                    region: MtlRegion {
                        origin: MtlOrigin {
                            x: m.origin_x,
                            y: m.origin_y,
                            z: m.origin_z,
                        },
                        size: MtlSize {
                            width: m.region_width,
                            height: m.region_height,
                            depth: m.region_depth,
                        },
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION_INDEX => {
            let m: RgfxOpDispatchThreadsPerTileInRegionIndex = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DispatchThreadsPerTileInRegionIndex {
                    threads_per_tile: MtlSize {
                        width: m.width,
                        height: m.height,
                        depth: m.depth,
                    },
                    region: MtlRegion {
                        origin: MtlOrigin {
                            x: m.origin_x,
                            y: m.origin_y,
                            z: m.origin_z,
                        },
                        size: MtlSize {
                            width: m.region_width,
                            height: m.region_height,
                            depth: m.region_depth,
                        },
                    },
                    render_target_array_index: m.render_target_array_index,
                },
            )?
            .go_on();
        }

        // ---- Execute indirect command buffers ----
        RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER => {
            let m: RgfxOpExecuteCommandsInBuffer = body(tag, payload)?;
            let icb = objs.require_indirect_command_buffer(m.indirect_command_buffer_obj_id)?;
            let range = (m.range_location, m.range_length);
            objs.note_icb_execute(m.indirect_command_buffer_obj_id, range.0, range.1);
            enc.encode(
                on,
                RenderCmd::ExecuteCommandsInBuffer {
                    indirect_command_buffer: icb,
                    execution_range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT => {
            let m: RgfxOpExecuteCommandsIndirect = body(tag, payload)?;
            let icb = objs.require_indirect_command_buffer(m.indirect_command_buffer_obj_id)?;
            let range_buffer = objs.require_buffer(m.indirect_range_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::ExecuteCommandsIndirect {
                    indirect_commandbuffer: icb,
                    indirect_range_buffer: range_buffer,
                    indirect_buffer_offset: m.indirect_buffer_offset,
                },
            )?
            .go_on();
        }

        // ---- Barrier and fences ----
        RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE => {
            let m: RgfxOpMemoryBarrierWithScope = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::MemoryBarrierWithScope {
                    scope: m.scope,
                    after: m.after,
                    before: m.before,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_UPDATE_FENCE => {
            let m: RgfxOpUpdateFence = body(tag, payload)?;
            // The fence must name an object (core gets it from a non-nil getter).
            let fence = objs.require_fence(m.fence_obj_id)?;
            enc.encode(
                on,
                RenderCmd::UpdateFence {
                    fence,
                    stages: m.stages,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_WAIT_FOR_FENCE => {
            let m: RgfxOpWaitForFence = body(tag, payload)?;
            let fence = objs.require_fence(m.fence_obj_id)?;
            enc.encode(
                on,
                RenderCmd::WaitForFence {
                    fence,
                    stages: m.stages,
                },
            )?
            .go_on();
        }

        // ---- Scalar state setters ----
        RGFX_OP_RENDER_SET_CULL_MODE => {
            let m: RgfxOpSetCullMode = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetCullMode {
                    cull_mode: m.cull_mode,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRONT_FACING_WINDING => {
            let m: RgfxOpSetFrontFacingWinding = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetFrontFacingWinding {
                    front_facing_winding: m.front_facing_winding,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE => {
            let m: RgfxOpSetTriangleFillMode = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetTriangleFillMode {
                    fill_mode: m.fill_mode,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI => {
            let m: RgfxOpSetDepthClipModeSpi = body(tag, payload)?;
            enc.encode(on, RenderCmd::SetDepthClipModeSpi { mode: m.mode })?
                .go_on();
        }
        RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE => {
            let m: RgfxOpSetProvokingVertexMode = body(tag, payload)?;
            enc.encode(on, RenderCmd::SetProvokingVertexMode { mode: m.mode })?
                .go_on();
        }
        RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION => {
            let m: RgfxOpSetDepthStoreAction = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetDepthStoreAction {
                    store_action: m.store_action,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION => {
            let m: RgfxOpSetStencilStoreAction = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetStencilStoreAction {
                    store_action: m.store_action,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION_OPTIONS => {
            let m: RgfxOpSetStencilStoreActionOptions = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetStencilStoreActionOptions {
                    store_action_options: m.store_action_options,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS => {
            let m: RgfxOpSetDepthStoreActionOptions = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetDepthStoreActionOptions {
                    store_action_options: m.store_action_options,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_COLOR_STORE_ACTION => {
            let m: RgfxOpSetColorStoreAction = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetColorStoreAction {
                    store_action: m.store_action,
                    color_attachment_index: m.color_attachment_index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_COLOR_STORE_ACTION_OPTIONS => {
            let m: RgfxOpSetColorStoreActionOptions = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetColorStoreActionOptions {
                    store_action_options: m.store_action_options,
                    color_attachment_index: m.color_attachment_index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE => {
            let m: RgfxOpSetVisibilityResultMode = body(tag, payload)?;
            if let Some(why) = visibility_refused(pass, m.mode, m.offset) {
                return Err(op_fault(format_args!(
                    "setVisibilityResultMode:offset: of mode {} at {}: {why}",
                    m.mode, m.offset
                )));
            }
            enc.encode(
                on,
                RenderCmd::SetVisibilityResultMode {
                    mode: m.mode,
                    offset: visibility_offset(pass, m.mode, m.offset),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_MODE => {
            let m: RgfxOpSetVertexAmplificationMode = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetVertexAmplificationMode {
                    mode: m.mode,
                    value: m.value,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET => {
            let m: RgfxOpSetVertexBufferOffset = body(tag, payload)?;
            // The slot holds nil for a refused buffer ([`refused`]): nothing to offset.
            if pass
                .refused
                .holds(Slot::new(Stage::Vertex, Bound::Buffer, m.index))
            {
                return Ok(true);
            }
            enc.encode(
                on,
                RenderCmd::SetVertexBufferOffset {
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET => {
            let m: RgfxOpSetFragmentBufferOffset = body(tag, payload)?;
            // The slot holds nil for a refused buffer ([`refused`]): nothing to offset.
            if pass
                .refused
                .holds(Slot::new(Stage::Fragment, Bound::Buffer, m.index))
            {
                return Ok(true);
            }
            enc.encode(
                on,
                RenderCmd::SetFragmentBufferOffset {
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TILE_BUFFER_OFFSET => {
            let m: RgfxOpSetTileBufferOffset = body(tag, payload)?;
            // The slot holds nil for a refused buffer ([`refused`]): nothing to offset.
            if pass
                .refused
                .holds(Slot::new(Stage::Tile, Bound::Buffer, m.index))
            {
                return Ok(true);
            }
            enc.encode(
                on,
                RenderCmd::SetTileBufferOffset {
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET_ATTRIBUTE_STRIDE => {
            let m: RgfxOpSetVertexBufferOffsetAttributeStride = body(tag, payload)?;
            // The slot holds nil for a refused buffer ([`refused`]): nothing to offset.
            if pass
                .refused
                .holds(Slot::new(Stage::Vertex, Bound::Buffer, m.index))
            {
                return Ok(true);
            }
            enc.encode(
                on,
                RenderCmd::SetVertexBufferOffsetAttributeStride {
                    offset: m.offset,
                    stride: m.stride,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_THREADGROUP_MEMORY_LENGTH => {
            let m: RgfxOpSetThreadgroupMemoryLength = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetThreadgroupMemoryLength {
                    length: m.length,
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }

        // ---- Float setters (arguments as `f32` bits) ----
        RGFX_OP_RENDER_SET_ALPHA_TEST_REFERENCE_VALUE => {
            let m: RgfxOpSetAlphaTestReferenceValue = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetAlphaTestReferenceValue {
                    reference_value: f32::from_bits(m.reference_value_bits),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_LINE_WIDTH => {
            let m: RgfxOpSetLineWidth = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetLineWidth {
                    line_width: f32::from_bits(m.line_width_bits),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_POINT_SIZE => {
            let m: RgfxOpSetPointSize = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetPointSize {
                    point_size: f32::from_bits(m.point_size_bits),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_SCALE => {
            let m: RgfxOpSetTessellationFactorScale = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetTessellationFactorScale {
                    scale: f32::from_bits(m.scale_bits),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_BLEND_COLOR_RED => {
            let m: RgfxOpSetBlendColorRed = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetBlendColorRed {
                    red: f32::from_bits(m.red_bits),
                    green: f32::from_bits(m.green_bits),
                    blue: f32::from_bits(m.blue_bits),
                    alpha: f32::from_bits(m.alpha_bits),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_DEPTH_BIAS => {
            let m: RgfxOpSetDepthBias = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetDepthBias {
                    depth_bias: f32::from_bits(m.depth_bias_bits),
                    slope_scale: f32::from_bits(m.slope_scale_bits),
                    clamp: f32::from_bits(m.clamp_bits),
                },
            )?
            .go_on();
        }

        // ---- Boolean setters ----
        RGFX_OP_RENDER_SET_VIEWPORT_TRANSFORM_ENABLED => {
            let m: RgfxOpSetViewportTransformEnabled = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetViewportTransformEnabled {
                    enabled: m.enabled != 0,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED => {
            let m: RgfxOpSetPrimitiveRestartEnabled = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetPrimitiveRestartEnabled {
                    enabled: m.enabled != 0,
                    index: m.index,
                },
            )?
            .go_on();
        }

        // ---- Stencil reference and clear flags ----
        RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE => {
            let m: RgfxOpSetStencilFrontReferenceValue = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetStencilFrontReferenceValue {
                    front_reference_value: m.front_reference_value,
                    back_reference_value: m.back_reference_value,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_DEPTH_CLEARED => {
            enc.encode(on, RenderCmd::SetDepthCleared)?.go_on();
        }
        RGFX_OP_RENDER_SET_STENCIL_CLEARED => {
            enc.encode(on, RenderCmd::SetStencilCleared)?.go_on();
        }

        // ---- Depth/stencil state and resolve textures ----
        RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE => {
            let m: RgfxOpSetDepthStencilState = body(tag, payload)?;
            let state = refused::bind!(
                pass.refused,
                Slot::state(Bound::DepthStencil),
                objs.get_depth_stencil(m.depth_stencil_state_obj_id)
            );
            enc.encode(
                on,
                RenderCmd::SetDepthStencilState {
                    depth_stencil_state: state,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_COLOR_RESOLVE_TEXTURE => {
            let m: RgfxOpSetColorResolveTexture = body(tag, payload)?;
            let texture = objs.get_texture(m.texture_obj_id)?;
            // The pass writes its resolve texture as it ends.
            objs.texture_written(m.texture_obj_id);
            enc.encode(
                on,
                RenderCmd::SetColorResolveTexture {
                    texture,
                    slice: m.slice,
                    depth_plane: m.depth_plane,
                    level: m.level,
                    y_invert: m.y_invert != 0,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_DEPTH_RESOLVE_TEXTURE => {
            let m: RgfxOpSetDepthResolveTexture = body(tag, payload)?;
            let texture = objs.get_texture(m.texture_obj_id)?;
            // The pass writes its resolve texture as it ends.
            objs.texture_written(m.texture_obj_id);
            enc.encode(
                on,
                RenderCmd::SetDepthResolveTexture {
                    texture,
                    slice: m.slice,
                    depth_plane: m.depth_plane,
                    level: m.level,
                    y_invert: m.y_invert != 0,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_STENCIL_RESOLVE_TEXTURE => {
            let m: RgfxOpSetStencilResolveTexture = body(tag, payload)?;
            let texture = objs.get_texture(m.texture_obj_id)?;
            // The pass writes its resolve texture as it ends.
            objs.texture_written(m.texture_obj_id);
            enc.encode(
                on,
                RenderCmd::SetStencilResolveTexture {
                    texture,
                    slice: m.slice,
                    depth_plane: m.depth_plane,
                    level: m.level,
                    y_invert: m.y_invert != 0,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_BUFFER => {
            let m: RgfxOpSetTessellationFactorBuffer = body(tag, payload)?;
            let buffer = refused::bind!(
                pass.refused,
                Slot::state(Bound::TessellationFactors),
                objs.get_buffer(m.buffer_obj_id)
            );
            enc.encode(
                on,
                RenderCmd::SetTessellationFactorBuffer {
                    buffer,
                    offset: m.offset,
                    instance_stride: m.instance_stride,
                },
            )?
            .go_on();
        }

        // ---- Array-tailed: buffers ----
        RGFX_OP_RENDER_SET_VERTEX_BUFFERS => {
            let m: RgfxOpSetVertexBuffers = body(tag, payload)?;
            let es: Tail<'_, RgfxBufferBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetVertexBuffers>(),
                m.range_length as usize,
            )?;
            let (buffers, offsets) =
                resolve_buffers(objs, &es, (&pass.refused, Stage::Vertex, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetVertexBuffers {
                    buffers: buffers.as_slice(),
                    offsets: offsets.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS => {
            let m: RgfxOpSetFragmentBuffers = body(tag, payload)?;
            let es: Tail<'_, RgfxBufferBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetFragmentBuffers>(),
                m.range_length as usize,
            )?;
            let (buffers, offsets) = resolve_buffers(
                objs,
                &es,
                (&pass.refused, Stage::Fragment, m.range_location),
            )?;
            enc.encode(
                on,
                RenderCmd::SetFragmentBuffers {
                    buffers: buffers.as_slice(),
                    offsets: offsets.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TILE_BUFFERS => {
            let m: RgfxOpSetTileBuffers = body(tag, payload)?;
            let es: Tail<'_, RgfxBufferBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetTileBuffers>(),
                m.range_length as usize,
            )?;
            let (buffers, offsets) =
                resolve_buffers(objs, &es, (&pass.refused, Stage::Tile, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetTileBuffers {
                    buffers: buffers.as_slice(),
                    offsets: offsets.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES => {
            let m: RgfxOpSetVertexBuffersAttributeStrides = body(tag, payload)?;
            let es: Tail<'_, RgfxBufferStrideBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetVertexBuffersAttributeStrides>(),
                m.range_length as usize,
            )?;
            let mut buffers = Listed::new(es.len());
            let mut offsets = Listed::new(es.len());
            let mut strides = Listed::new(es.len());
            for (i, e) in (0u64..).zip(es.iter()) {
                buffers.push(refused::bind!(
                    pass.refused,
                    Slot::new(
                        Stage::Vertex,
                        Bound::Buffer,
                        m.range_location.wrapping_add(i),
                    ),
                    objs.slot_buffer(Stage::Vertex, e.buffer_obj_id)
                ));
                offsets.push(e.offset);
                strides.push(e.stride);
            }
            enc.encode(
                on,
                RenderCmd::SetVertexBuffersAttributeStrides {
                    buffers: buffers.as_slice(),
                    offsets: offsets.as_slice(),
                    strides: strides.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }

        // ---- Array-tailed: textures ----
        RGFX_OP_RENDER_SET_VERTEX_TEXTURES => {
            let m: RgfxOpSetVertexTextures = body(tag, payload)?;
            let es: Tail<'_, RgfxTextureBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetVertexTextures>(),
                m.range_length as usize,
            )?;
            let textures =
                resolve_textures(objs, &es, (&pass.refused, Stage::Vertex, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetVertexTextures {
                    textures: textures.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRAGMENT_TEXTURES => {
            let m: RgfxOpSetFragmentTextures = body(tag, payload)?;
            let es: Tail<'_, RgfxTextureBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetFragmentTextures>(),
                m.range_length as usize,
            )?;
            let textures = resolve_textures(
                objs,
                &es,
                (&pass.refused, Stage::Fragment, m.range_location),
            )?;
            enc.encode(
                on,
                RenderCmd::SetFragmentTextures {
                    textures: textures.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TILE_TEXTURES => {
            let m: RgfxOpSetTileTextures = body(tag, payload)?;
            let es: Tail<'_, RgfxTextureBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetTileTextures>(),
                m.range_length as usize,
            )?;
            let textures =
                resolve_textures(objs, &es, (&pass.refused, Stage::Tile, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetTileTextures {
                    textures: textures.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }

        // ---- Array-tailed: samplers ----
        RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES => {
            let m: RgfxOpSetVertexSamplerStates = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetVertexSamplerStates>(),
                m.range_length as usize,
            )?;
            let samplers =
                resolve_samplers(objs, &es, (&pass.refused, Stage::Vertex, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetVertexSamplerStates {
                    samplers: samplers.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES => {
            let m: RgfxOpSetFragmentSamplerStates = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetFragmentSamplerStates>(),
                m.range_length as usize,
            )?;
            let samplers = resolve_samplers(
                objs,
                &es,
                (&pass.refused, Stage::Fragment, m.range_location),
            )?;
            enc.encode(
                on,
                RenderCmd::SetFragmentSamplerStates {
                    samplers: samplers.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES => {
            let m: RgfxOpSetTileSamplerStates = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetTileSamplerStates>(),
                m.range_length as usize,
            )?;
            let samplers =
                resolve_samplers(objs, &es, (&pass.refused, Stage::Tile, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetTileSamplerStates {
                    samplers: samplers.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS => {
            let m: RgfxOpSetVertexSamplerStatesLodClamps = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerLodBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetVertexSamplerStatesLodClamps>(),
                m.range_length as usize,
            )?;
            let (samplers, mins, maxs) =
                resolve_samplers_lod(objs, &es, (&pass.refused, Stage::Vertex, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetVertexSamplerStatesLodClamps {
                    samplers: samplers.as_slice(),
                    lod_min_clamps: mins.as_slice(),
                    lod_max_clamps: maxs.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS => {
            let m: RgfxOpSetFragmentSamplerStatesLodClamps = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerLodBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetFragmentSamplerStatesLodClamps>(),
                m.range_length as usize,
            )?;
            let (samplers, mins, maxs) = resolve_samplers_lod(
                objs,
                &es,
                (&pass.refused, Stage::Fragment, m.range_location),
            )?;
            enc.encode(
                on,
                RenderCmd::SetFragmentSamplerStatesLodClamps {
                    samplers: samplers.as_slice(),
                    lod_min_clamps: mins.as_slice(),
                    lod_max_clamps: maxs.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES_LOD_CLAMPS => {
            let m: RgfxOpSetTileSamplerStatesLodClamps = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerLodBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetTileSamplerStatesLodClamps>(),
                m.range_length as usize,
            )?;
            let (samplers, mins, maxs) =
                resolve_samplers_lod(objs, &es, (&pass.refused, Stage::Tile, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetTileSamplerStatesLodClamps {
                    samplers: samplers.as_slice(),
                    lod_min_clamps: mins.as_slice(),
                    lod_max_clamps: maxs.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }

        // ---- The object and mesh stages, and the mesh draws ----
        RGFX_OP_RENDER_SET_OBJECT_BUFFER_OFFSET => {
            let m: RgfxOpSetObjectBufferOffset = body(tag, payload)?;
            // The slot holds nil for a refused buffer ([`refused`]): nothing to offset.
            if pass
                .refused
                .holds(Slot::new(Stage::Object, Bound::Buffer, m.index))
            {
                return Ok(true);
            }
            enc.encode(
                on,
                RenderCmd::SetObjectBufferOffset {
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_OBJECT_BUFFERS => {
            let m: RgfxOpSetObjectBuffers = body(tag, payload)?;
            let es: Tail<'_, RgfxBufferBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetObjectBuffers>(),
                m.range_length as usize,
            )?;
            let (buffers, offsets) =
                resolve_buffers(objs, &es, (&pass.refused, Stage::Object, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetObjectBuffers {
                    buffers: buffers.as_slice(),
                    offsets: offsets.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_OBJECT_TEXTURES => {
            let m: RgfxOpSetObjectTextures = body(tag, payload)?;
            let es: Tail<'_, RgfxTextureBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetObjectTextures>(),
                m.range_length as usize,
            )?;
            let textures =
                resolve_textures(objs, &es, (&pass.refused, Stage::Object, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetObjectTextures {
                    textures: textures.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES => {
            let m: RgfxOpSetObjectSamplerStates = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetObjectSamplerStates>(),
                m.range_length as usize,
            )?;
            let samplers =
                resolve_samplers(objs, &es, (&pass.refused, Stage::Object, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetObjectSamplerStates {
                    samplers: samplers.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS => {
            let m: RgfxOpSetObjectSamplerStatesLodClamps = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerLodBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetObjectSamplerStatesLodClamps>(),
                m.range_length as usize,
            )?;
            let (samplers, mins, maxs) =
                resolve_samplers_lod(objs, &es, (&pass.refused, Stage::Object, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetObjectSamplerStatesLodClamps {
                    samplers: samplers.as_slice(),
                    lod_min_clamps: mins.as_slice(),
                    lod_max_clamps: maxs.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_MESH_BUFFER_OFFSET => {
            let m: RgfxOpSetMeshBufferOffset = body(tag, payload)?;
            // The slot holds nil for a refused buffer ([`refused`]): nothing to offset.
            if pass
                .refused
                .holds(Slot::new(Stage::Mesh, Bound::Buffer, m.index))
            {
                return Ok(true);
            }
            enc.encode(
                on,
                RenderCmd::SetMeshBufferOffset {
                    offset: m.offset,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_MESH_BUFFERS => {
            let m: RgfxOpSetMeshBuffers = body(tag, payload)?;
            let es: Tail<'_, RgfxBufferBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetMeshBuffers>(),
                m.range_length as usize,
            )?;
            let (buffers, offsets) =
                resolve_buffers(objs, &es, (&pass.refused, Stage::Mesh, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetMeshBuffers {
                    buffers: buffers.as_slice(),
                    offsets: offsets.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_MESH_TEXTURES => {
            let m: RgfxOpSetMeshTextures = body(tag, payload)?;
            let es: Tail<'_, RgfxTextureBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetMeshTextures>(),
                m.range_length as usize,
            )?;
            let textures =
                resolve_textures(objs, &es, (&pass.refused, Stage::Mesh, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetMeshTextures {
                    textures: textures.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES => {
            let m: RgfxOpSetMeshSamplerStates = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetMeshSamplerStates>(),
                m.range_length as usize,
            )?;
            let samplers =
                resolve_samplers(objs, &es, (&pass.refused, Stage::Mesh, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetMeshSamplerStates {
                    samplers: samplers.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS => {
            let m: RgfxOpSetMeshSamplerStatesLodClamps = body(tag, payload)?;
            let es: Tail<'_, RgfxSamplerLodBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetMeshSamplerStatesLodClamps>(),
                m.range_length as usize,
            )?;
            let (samplers, mins, maxs) =
                resolve_samplers_lod(objs, &es, (&pass.refused, Stage::Mesh, m.range_location))?;
            enc.encode(
                on,
                RenderCmd::SetMeshSamplerStatesLodClamps {
                    samplers: samplers.as_slice(),
                    lod_min_clamps: mins.as_slice(),
                    lod_max_clamps: maxs.as_slice(),
                    range: NsRange {
                        location: m.range_location,
                        length: m.range_length,
                    },
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_OBJECT_THREADGROUP_MEMORY_LENGTH => {
            let m: RgfxOpSetObjectThreadgroupMemoryLength = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::SetObjectThreadgroupMemoryLength {
                    length: m.length,
                    index: m.index,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS => {
            let m: RgfxOpDrawMeshThreadgroups = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DrawMeshThreadgroups {
                    threadgroups_per_grid: size(m.threadgroups_per_grid),
                    threads_per_object_threadgroup: size(m.threads_per_object_threadgroup),
                    threads_per_mesh_threadgroup: size(m.threads_per_mesh_threadgroup),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_MESH_THREADS => {
            let m: RgfxOpDrawMeshThreads = body(tag, payload)?;
            enc.encode(
                on,
                RenderCmd::DrawMeshThreads {
                    threads_per_grid: size(m.threads_per_grid),
                    threads_per_object_threadgroup: size(m.threads_per_object_threadgroup),
                    threads_per_mesh_threadgroup: size(m.threads_per_mesh_threadgroup),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT => {
            let m: RgfxOpDrawMeshThreadgroupsIndirect = body(tag, payload)?;
            // The indirect buffer must name an object.
            let indirect_buffer = objs.require_buffer(m.indirect_buffer_obj_id)?;
            enc.encode(
                on,
                RenderCmd::DrawMeshThreadgroupsIndirect {
                    indirect_buffer,
                    indirect_buffer_offset: m.indirect_buffer_offset,
                    threads_per_object_threadgroup: size(m.threads_per_object_threadgroup),
                    threads_per_mesh_threadgroup: size(m.threads_per_mesh_threadgroup),
                },
            )?
            .go_on();
        }

        // ---- Array-tailed: viewports, scissor rects, amplification ----
        RGFX_OP_RENDER_SET_SCISSOR_RECTS => {
            let m: RgfxOpSetScissorRects = body(tag, payload)?;
            let es: Tail<'_, RgfxScissorRectElem> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetScissorRects>(),
                m.count as usize,
            )?;
            let mut rects = Listed::new(es.len());
            for e in es.iter() {
                rects.push(MtlScissorRect {
                    x: e.x,
                    y: e.y,
                    width: e.width,
                    height: e.height,
                });
            }
            enc.encode(
                on,
                RenderCmd::SetScissorRects {
                    scissor_rects: rects.as_slice(),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VIEWPORTS => {
            let m: RgfxOpSetViewports = body(tag, payload)?;
            let es: Tail<'_, RgfxViewportElem> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetViewports>(),
                m.count as usize,
            )?;
            let mut viewports = Listed::new(es.len());
            for e in es.iter() {
                viewports.push(MtlViewport {
                    origin_x: f64::from_bits(e.origin_x_bits),
                    origin_y: f64::from_bits(e.origin_y_bits),
                    width: f64::from_bits(e.width_bits),
                    height: f64::from_bits(e.height_bits),
                    znear: f64::from_bits(e.znear_bits),
                    zfar: f64::from_bits(e.zfar_bits),
                });
            }
            enc.encode(
                on,
                RenderCmd::SetViewports {
                    viewports: viewports.as_slice(),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_COUNT => {
            let m: RgfxOpSetVertexAmplificationCount = body(tag, payload)?;
            let es: Tail<'_, RgfxViewMapping> = tail(
                tag,
                payload,
                size_of::<RgfxOpSetVertexAmplificationCount>(),
                m.count as usize,
            )?;
            let mut view_mappings = Listed::new(es.len());
            for e in es.iter() {
                view_mappings.push(VertexAmplificationViewMapping {
                    viewport_array_index_offset: e.viewport_array_index_offset,
                    render_target_array_index_offset: e.render_target_array_index_offset,
                });
            }
            enc.encode(
                on,
                RenderCmd::SetVertexAmplificationCount {
                    view_mappings: view_mappings.as_slice(),
                },
            )?
            .go_on();
        }

        // ---- Array-tailed: heaps and resources ----
        RGFX_OP_RENDER_USE_HEAPS => {
            let m: RgfxOpUseHeaps = body(tag, payload)?;
            let es: Tail<'_, RgfxHeapBinding> =
                tail(tag, payload, size_of::<RgfxOpUseHeaps>(), m.count as usize)?;
            let heaps = resolve_heaps(objs, &es)?;
            enc.encode(
                on,
                RenderCmd::UseHeaps {
                    heaps: heaps.as_slice(),
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_USE_HEAPS_STAGES => {
            let m: RgfxOpUseHeapsStages = body(tag, payload)?;
            let es: Tail<'_, RgfxHeapBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpUseHeapsStages>(),
                m.count as usize,
            )?;
            let heaps = resolve_heaps(objs, &es)?;
            enc.encode(
                on,
                RenderCmd::UseHeapsStages {
                    heaps: heaps.as_slice(),
                    stages: m.stages,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_USE_RESOURCES => {
            let m: RgfxOpUseResources = body(tag, payload)?;
            let es: Tail<'_, RgfxResourceBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpUseResources>(),
                m.count as usize,
            )?;
            let resources = resolve_resources(objs, &es)?;
            enc.encode(
                on,
                RenderCmd::UseResources {
                    resources: resources.as_slice(),
                    usage: m.usage,
                },
            )?
            .go_on();
        }
        RGFX_OP_RENDER_USE_RESOURCES_STAGES => {
            let m: RgfxOpUseResourcesStages = body(tag, payload)?;
            let es: Tail<'_, RgfxResourceBinding> = tail(
                tag,
                payload,
                size_of::<RgfxOpUseResourcesStages>(),
                m.count as usize,
            )?;
            let resources = resolve_resources(objs, &es)?;
            enc.encode(
                on,
                RenderCmd::UseResourcesStages {
                    resources: resources.as_slice(),
                    usage: m.usage,
                    stages: m.stages,
                },
            )?
            .go_on();
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_graphics::wire::{
        RGFX_CMD_BUFFER_CREATE, RGFX_CMD_DEPTH_STENCIL_CREATE, RGFX_CMD_FENCE_CREATE,
        RGFX_CMD_HEAP_CREATE, RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_TEXTURE_CREATE, RgfxBufferCreate,
        RgfxDepthStencilCreate, RgfxHeapCreate, RgfxMsgHeader, RgfxObjectCreate, RgfxSamplerCreate,
        RgfxTextureCreate, RgfxTextureDescriptor,
    };
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer, CommandQueue};
    use reims_vgpu_vulkan::core::platform::device::GpuDevice;
    use reims_vgpu_vulkan::core::platform::{Handle, Platform};
    use reims_vgpu_vulkan::core::testkit::impls::icb::made_desc;
    use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform};
    use zerocopy::IntoBytes;

    use super::super::ObjHandle;
    use super::*;

    /// The op decode's fault policy, as the walk passes it.
    const ON: OnFault = OnFault::Return;

    /// A pass without a visibility result buffer.
    fn no_pass() -> PassFacts {
        PassFacts::default()
    }

    /// A pass whose visibility result buffer holds `n` results.
    fn results(n: u64) -> PassFacts {
        PassFacts {
            visibility_length: Some(n * VISIBILITY_RESULT_BYTES),
            ..PassFacts::default()
        }
    }

    type Fp = FakePlatform;

    /// Object ids the setup creates in the decoder's table.
    const BUF_VERTEX: u64 = 2;
    const BUF_INDEX: u64 = 3;
    const BUF_INDIRECT: u64 = 4;
    const BUF_AUX: u64 = 5;
    const TEX_A: u64 = 10;
    const TEX_B: u64 = 11;
    const SAMP_A: u64 = 20;
    const SAMP_B: u64 = 21;
    const DEPTH_STENCIL: u64 = 30;
    const FENCE: u64 = 40;
    const HEAP: u64 = 45;
    const ICB: u64 = 50;

    /// A decoder whose table holds the objects the ops below reference: four
    /// buffers, two textures, two samplers, a depth/stencil state, a fence, a heap
    /// and an indirect command buffer. Everything the op stream can create goes
    /// through [`GraphicsDecoder::decode`]; the indirect command buffer, which the
    /// control ring cannot yet create, is placed straight into the table.
    fn setup() -> (Arc<Fp>, GraphicsDecoder<Fp>) {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<Fp>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );

        for id in [BUF_VERTEX, BUF_INDEX, BUF_INDIRECT, BUF_AUX] {
            let b = RgfxBufferCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_BUFFER_CREATE,
                    size: size_of::<RgfxBufferCreate>() as u32,
                    seqno: 0,
                },
                obj_id: id,
                length: 65536,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, b.as_bytes()).unwrap(), Ok(()));
        }
        // The textures' resource ids are their object ids, in chunk 0.
        dec.hold_resource_ids(0, 0);
        for id in [TEX_A, TEX_B] {
            let t = RgfxTextureCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_TEXTURE_CREATE,
                    size: size_of::<RgfxTextureCreate>() as u32,
                    seqno: 0,
                },
                obj_id: id,
                desc: RgfxTextureDescriptor {
                    pixel_format: 80,
                    texture_type: 2,
                    width: 256,
                    height: 256,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 5,
                    ..RgfxTextureDescriptor::default()
                },
                resource_id: id,
                ..RgfxTextureCreate::default()
            };
            assert_eq!(dec.decode(&device, t.as_bytes()).unwrap(), Ok(()));
        }
        for id in [SAMP_A, SAMP_B] {
            let s = RgfxSamplerCreate {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_SAMPLER_CREATE,
                    size: size_of::<RgfxSamplerCreate>() as u32,
                    seqno: 0,
                },
                obj_id: id,
                max_anisotropy: 1,
                lod_max_clamp_bits: f32::MAX.to_bits(),
                ..RgfxSamplerCreate::default()
            };
            assert_eq!(dec.decode(&device, s.as_bytes()).unwrap(), Ok(()));
        }
        let ds = RgfxDepthStencilCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_DEPTH_STENCIL_CREATE,
                size: size_of::<RgfxDepthStencilCreate>() as u32,
                seqno: 0,
            },
            obj_id: DEPTH_STENCIL,
            ..RgfxDepthStencilCreate::default()
        };
        assert_eq!(dec.decode(&device, ds.as_bytes()).unwrap(), Ok(()));
        let fence = RgfxObjectCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_FENCE_CREATE,
                size: size_of::<RgfxObjectCreate>() as u32,
                seqno: 0,
            },
            obj_id: FENCE,
        };
        assert_eq!(dec.decode(&device, fence.as_bytes()).unwrap(), Ok(()));
        let heap = RgfxHeapCreate {
            header: RgfxMsgHeader {
                r#type: RGFX_CMD_HEAP_CREATE,
                size: size_of::<RgfxHeapCreate>() as u32,
                seqno: 0,
            },
            obj_id: HEAP,
            size_bytes: 1 << 20,
            heap_type: 1,
            ..RgfxHeapCreate::default()
        };
        assert_eq!(dec.decode(&device, heap.as_bytes()).unwrap(), Ok(()));

        // The control ring cannot yet create an indirect command buffer; place one
        // in the table directly so the execute and useResources ops can name it.
        let icb = device
            .new_indirect_command_buffer(&made_desc(1, 1), 4, 0)
            .unwrap()
            .unwrap();
        dec.insert(ICB, ObjHandle::Icb(icb)).unwrap().unwrap();

        (p, dec)
    }

    /// A render encoder to decode ops onto, and the command buffer that holds it
    /// open (returned so it outlives the encoder).
    fn encoder(
        p: &Arc<Fp>,
    ) -> (
        <Fp as Platform>::CommandBuffer,
        <Fp as Platform>::RenderEncoder,
    ) {
        let q = p.device().new_command_queue().unwrap();
        let cb = q.command_buffer(ON).unwrap().unwrap();
        let pass = p.new_sized_pass();
        let enc = cb.render_encoder(ON, &pass).unwrap().unwrap();
        (cb, enc)
    }

    /// Concatenates an array-tailed op's head and its element records.
    fn tailed(head: &[u8], elems: &[&[u8]]) -> Vec<u8> {
        let mut v = head.to_vec();
        for e in elems {
            v.extend_from_slice(e);
        }
        v
    }

    /// Every render op the decoder now covers drives exactly its selector, in order.
    #[test]
    fn every_render_op_drives_its_selector() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);

        let range = RgfxOpSetVertexBuffers {
            range_location: 0,
            range_length: 1,
        };
        // Each entry is (tag, body, the selector the op must send).
        let entries: Vec<(u16, Vec<u8>, &str)> = vec![
            (
                RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES,
                RgfxOpDrawPrimitivesInstances {
                    primitive_type: 3,
                    vertex_start: 0,
                    vertex_count: 3,
                    instance_count: 2,
                }
                .as_bytes()
                .to_vec(),
                "drawPrimitives:vertexStart:vertexCount:instanceCount:",
            ),
            (
                RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE,
                RgfxOpDrawPrimitivesBase {
                    primitive_type: 3,
                    vertex_start: 0,
                    vertex_count: 3,
                    instance_count: 2,
                    base_instance: 1,
                }
                .as_bytes()
                .to_vec(),
                "drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:",
            ),
            (
                RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT,
                RgfxOpDrawPrimitivesIndirect {
                    primitive_type: 3,
                    indirect_buffer_obj_id: BUF_INDIRECT,
                    indirect_buffer_offset: 0,
                }
                .as_bytes()
                .to_vec(),
                "drawPrimitives:indirectBuffer:indirectBufferOffset:",
            ),
            (
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES,
                RgfxOpDrawIndexedPrimitivesInstances {
                    primitive_type: 3,
                    index_count: 6,
                    index_type: 1,
                    index_buffer_obj_id: BUF_INDEX,
                    index_buffer_offset: 0,
                    instance_count: 2,
                }
                .as_bytes()
                .to_vec(),
                "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:",
            ),
            (
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE,
                RgfxOpDrawIndexedPrimitivesBase {
                    primitive_type: 3,
                    index_count: 6,
                    index_type: 1,
                    index_buffer_obj_id: BUF_INDEX,
                    index_buffer_offset: 0,
                    instance_count: 2,
                    base_vertex: -3,
                    base_instance: 1,
                }
                .as_bytes()
                .to_vec(),
                "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:",
            ),
            (
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT,
                RgfxOpDrawIndexedPrimitivesIndirect {
                    primitive_type: 3,
                    index_type: 1,
                    index_buffer_obj_id: BUF_INDEX,
                    index_buffer_offset: 0,
                    indirect_buffer_obj_id: BUF_INDIRECT,
                    indirect_buffer_offset: 0,
                }
                .as_bytes()
                .to_vec(),
                "drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:",
            ),
            (
                RGFX_OP_RENDER_DRAW_PATCHES,
                RgfxOpDrawPatches {
                    number_of_patch_control_points: 3,
                    patch_start: 0,
                    patch_count: 1,
                    patch_index_buffer_obj_id: 0,
                    patch_index_buffer_offset: 0,
                    instance_count: 1,
                    base_instance: 0,
                }
                .as_bytes()
                .to_vec(),
                "drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:",
            ),
            (
                RGFX_OP_RENDER_DRAW_PATCHES_INDIRECT,
                RgfxOpDrawPatchesIndirect {
                    number_of_patch_control_points: 3,
                    patch_index_buffer_obj_id: BUF_AUX,
                    patch_index_buffer_offset: 0,
                    indirect_buffer_obj_id: BUF_INDIRECT,
                    indirect_buffer_offset: 0,
                }
                .as_bytes()
                .to_vec(),
                "drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:",
            ),
            (
                RGFX_OP_RENDER_DRAW_INDEXED_PATCHES,
                RgfxOpDrawIndexedPatches {
                    number_of_patch_control_points: 3,
                    patch_start: 0,
                    patch_count: 1,
                    patch_index_buffer_obj_id: 0,
                    patch_index_buffer_offset: 0,
                    control_point_index_buffer_obj_id: BUF_AUX,
                    control_point_index_buffer_offset: 0,
                    instance_count: 1,
                    base_instance: 0,
                }
                .as_bytes()
                .to_vec(),
                "drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:",
            ),
            (
                RGFX_OP_RENDER_DRAW_INDEXED_PATCHES_INDIRECT,
                RgfxOpDrawIndexedPatchesIndirect {
                    number_of_patch_control_points: 3,
                    patch_index_buffer_obj_id: 0,
                    patch_index_buffer_offset: 0,
                    control_point_index_buffer_obj_id: BUF_AUX,
                    control_point_index_buffer_offset: 0,
                    indirect_buffer_obj_id: BUF_INDIRECT,
                    indirect_buffer_offset: 0,
                }
                .as_bytes()
                .to_vec(),
                "drawIndexedPatches:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:indirectBuffer:indirectBufferOffset:",
            ),
            (
                RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE,
                RgfxOpDispatchThreadsPerTile {
                    width: 16,
                    height: 16,
                    depth: 1,
                }
                .as_bytes()
                .to_vec(),
                "dispatchThreadsPerTile:",
            ),
            (
                RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION,
                RgfxOpDispatchThreadsPerTileInRegion {
                    width: 16,
                    height: 16,
                    depth: 1,
                    origin_x: 0,
                    origin_y: 0,
                    origin_z: 0,
                    region_width: 64,
                    region_height: 64,
                    region_depth: 1,
                }
                .as_bytes()
                .to_vec(),
                "dispatchThreadsPerTile:inRegion:",
            ),
            (
                RGFX_OP_RENDER_DISPATCH_THREADS_PER_TILE_IN_REGION_INDEX,
                RgfxOpDispatchThreadsPerTileInRegionIndex {
                    width: 16,
                    height: 16,
                    depth: 1,
                    origin_x: 0,
                    origin_y: 0,
                    origin_z: 0,
                    region_width: 64,
                    region_height: 64,
                    region_depth: 1,
                    render_target_array_index: 2,
                    reserved_4c: 0,
                }
                .as_bytes()
                .to_vec(),
                "dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:",
            ),
            (
                RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER,
                RgfxOpExecuteCommandsInBuffer {
                    indirect_command_buffer_obj_id: ICB,
                    range_location: 0,
                    range_length: 2,
                }
                .as_bytes()
                .to_vec(),
                "executeCommandsInBuffer:withRange:",
            ),
            (
                RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
                RgfxOpExecuteCommandsIndirect {
                    indirect_command_buffer_obj_id: ICB,
                    indirect_range_buffer_obj_id: BUF_AUX,
                    indirect_buffer_offset: 0,
                }
                .as_bytes()
                .to_vec(),
                "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:",
            ),
            (
                RGFX_OP_RENDER_MEMORY_BARRIER_WITH_SCOPE,
                RgfxOpMemoryBarrierWithScope {
                    scope: 1,
                    after: 2,
                    before: 4,
                }
                .as_bytes()
                .to_vec(),
                "memoryBarrierWithScope:afterStages:beforeStages:",
            ),
            (
                RGFX_OP_RENDER_UPDATE_FENCE,
                RgfxOpUpdateFence {
                    fence_obj_id: FENCE,
                    stages: 1,
                }
                .as_bytes()
                .to_vec(),
                "updateFence:afterStages:",
            ),
            (
                RGFX_OP_RENDER_WAIT_FOR_FENCE,
                RgfxOpWaitForFence {
                    fence_obj_id: FENCE,
                    stages: 1,
                }
                .as_bytes()
                .to_vec(),
                "waitForFence:beforeStages:",
            ),
            (
                RGFX_OP_RENDER_SET_CULL_MODE,
                RgfxOpSetCullMode { cull_mode: 2 }.as_bytes().to_vec(),
                "setCullMode:",
            ),
            (
                RGFX_OP_RENDER_SET_FRONT_FACING_WINDING,
                RgfxOpSetFrontFacingWinding {
                    front_facing_winding: 1,
                }
                .as_bytes()
                .to_vec(),
                "setFrontFacingWinding:",
            ),
            (
                RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE,
                RgfxOpSetTriangleFillMode { fill_mode: 1 }
                    .as_bytes()
                    .to_vec(),
                "setTriangleFillMode:",
            ),
            (
                RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI,
                RgfxOpSetDepthClipModeSpi { mode: 1 }.as_bytes().to_vec(),
                "setDepthClipModeSPI:",
            ),
            (
                RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE,
                RgfxOpSetProvokingVertexMode { mode: 1 }.as_bytes().to_vec(),
                "setProvokingVertexMode:",
            ),
            (
                RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION,
                RgfxOpSetDepthStoreAction { store_action: 1 }
                    .as_bytes()
                    .to_vec(),
                "setDepthStoreAction:",
            ),
            (
                RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION,
                RgfxOpSetStencilStoreAction { store_action: 1 }
                    .as_bytes()
                    .to_vec(),
                "setStencilStoreAction:",
            ),
            (
                RGFX_OP_RENDER_SET_STENCIL_STORE_ACTION_OPTIONS,
                RgfxOpSetStencilStoreActionOptions {
                    store_action_options: 1,
                }
                .as_bytes()
                .to_vec(),
                "setStencilStoreActionOptions:",
            ),
            (
                RGFX_OP_RENDER_SET_DEPTH_STORE_ACTION_OPTIONS,
                RgfxOpSetDepthStoreActionOptions {
                    store_action_options: 1,
                }
                .as_bytes()
                .to_vec(),
                "setDepthStoreActionOptions:",
            ),
            (
                RGFX_OP_RENDER_SET_COLOR_STORE_ACTION,
                RgfxOpSetColorStoreAction {
                    store_action: 1,
                    color_attachment_index: 0,
                }
                .as_bytes()
                .to_vec(),
                "setColorStoreAction:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_COLOR_STORE_ACTION_OPTIONS,
                RgfxOpSetColorStoreActionOptions {
                    store_action_options: 1,
                    color_attachment_index: 0,
                }
                .as_bytes()
                .to_vec(),
                "setColorStoreActionOptions:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE,
                RgfxOpSetVisibilityResultMode { mode: 1, offset: 8 }
                    .as_bytes()
                    .to_vec(),
                "setVisibilityResultMode:offset:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_MODE,
                RgfxOpSetVertexAmplificationMode { mode: 1, value: 2 }
                    .as_bytes()
                    .to_vec(),
                "setVertexAmplificationMode:value:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET,
                RgfxOpSetVertexBufferOffset {
                    offset: 32,
                    index: 1,
                }
                .as_bytes()
                .to_vec(),
                "setVertexBufferOffset:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET,
                RgfxOpSetFragmentBufferOffset {
                    offset: 32,
                    index: 1,
                }
                .as_bytes()
                .to_vec(),
                "setFragmentBufferOffset:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_TILE_BUFFER_OFFSET,
                RgfxOpSetTileBufferOffset {
                    offset: 32,
                    index: 1,
                }
                .as_bytes()
                .to_vec(),
                "setTileBufferOffset:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET_ATTRIBUTE_STRIDE,
                RgfxOpSetVertexBufferOffsetAttributeStride {
                    offset: 32,
                    stride: 16,
                    index: 1,
                }
                .as_bytes()
                .to_vec(),
                "setVertexBufferOffset:attributeStride:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_THREADGROUP_MEMORY_LENGTH,
                RgfxOpSetThreadgroupMemoryLength {
                    length: 256,
                    offset: 0,
                    index: 0,
                }
                .as_bytes()
                .to_vec(),
                "setThreadgroupMemoryLength:offset:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_ALPHA_TEST_REFERENCE_VALUE,
                RgfxOpSetAlphaTestReferenceValue {
                    reference_value_bits: 0.5f32.to_bits(),
                    reserved_04: 0,
                }
                .as_bytes()
                .to_vec(),
                "setAlphaTestReferenceValue:",
            ),
            (
                RGFX_OP_RENDER_SET_LINE_WIDTH,
                RgfxOpSetLineWidth {
                    line_width_bits: 2.0f32.to_bits(),
                    reserved_04: 0,
                }
                .as_bytes()
                .to_vec(),
                "setLineWidth:",
            ),
            (
                RGFX_OP_RENDER_SET_POINT_SIZE,
                RgfxOpSetPointSize {
                    point_size_bits: 3.0f32.to_bits(),
                    reserved_04: 0,
                }
                .as_bytes()
                .to_vec(),
                "setPointSize:",
            ),
            (
                RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_SCALE,
                RgfxOpSetTessellationFactorScale {
                    scale_bits: 1.5f32.to_bits(),
                    reserved_04: 0,
                }
                .as_bytes()
                .to_vec(),
                "setTessellationFactorScale:",
            ),
            (
                RGFX_OP_RENDER_SET_BLEND_COLOR_RED,
                RgfxOpSetBlendColorRed {
                    red_bits: 1.0f32.to_bits(),
                    green_bits: 0.0f32.to_bits(),
                    blue_bits: 0.0f32.to_bits(),
                    alpha_bits: 1.0f32.to_bits(),
                }
                .as_bytes()
                .to_vec(),
                "setBlendColorRed:green:blue:alpha:",
            ),
            (
                RGFX_OP_RENDER_SET_DEPTH_BIAS,
                RgfxOpSetDepthBias {
                    depth_bias_bits: 0.1f32.to_bits(),
                    slope_scale_bits: 1.0f32.to_bits(),
                    clamp_bits: 0.0f32.to_bits(),
                    reserved_0c: 0,
                }
                .as_bytes()
                .to_vec(),
                "setDepthBias:slopeScale:clamp:",
            ),
            (
                RGFX_OP_RENDER_SET_VIEWPORT_TRANSFORM_ENABLED,
                RgfxOpSetViewportTransformEnabled {
                    enabled: 1,
                    reserved_04: 0,
                }
                .as_bytes()
                .to_vec(),
                "setViewportTransformEnabled:",
            ),
            (
                RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED,
                RgfxOpSetPrimitiveRestartEnabled {
                    index: 0xffff,
                    enabled: 1,
                    reserved_0c: 0,
                }
                .as_bytes()
                .to_vec(),
                "setPrimitiveRestartEnabled:index:",
            ),
            (
                RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE,
                RgfxOpSetStencilFrontReferenceValue {
                    front_reference_value: 1,
                    back_reference_value: 2,
                }
                .as_bytes()
                .to_vec(),
                "setStencilFrontReferenceValue:backReferenceValue:",
            ),
            (
                RGFX_OP_RENDER_SET_DEPTH_CLEARED,
                Vec::new(),
                "setDepthCleared",
            ),
            (
                RGFX_OP_RENDER_SET_STENCIL_CLEARED,
                Vec::new(),
                "setStencilCleared",
            ),
            (
                RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE,
                RgfxOpSetDepthStencilState {
                    depth_stencil_state_obj_id: DEPTH_STENCIL,
                }
                .as_bytes()
                .to_vec(),
                "setDepthStencilState:",
            ),
            (
                RGFX_OP_RENDER_SET_COLOR_RESOLVE_TEXTURE,
                RgfxOpSetColorResolveTexture {
                    texture_obj_id: TEX_A,
                    slice: 0,
                    depth_plane: 0,
                    level: 0,
                    index: 0,
                    y_invert: 1,
                    reserved_2c: 0,
                }
                .as_bytes()
                .to_vec(),
                "setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_DEPTH_RESOLVE_TEXTURE,
                RgfxOpSetDepthResolveTexture {
                    texture_obj_id: TEX_A,
                    slice: 0,
                    depth_plane: 0,
                    level: 0,
                    y_invert: 0,
                    reserved_24: 0,
                }
                .as_bytes()
                .to_vec(),
                "setDepthResolveTexture:slice:depthPlane:level:yInvert:",
            ),
            (
                RGFX_OP_RENDER_SET_STENCIL_RESOLVE_TEXTURE,
                RgfxOpSetStencilResolveTexture {
                    texture_obj_id: TEX_B,
                    slice: 0,
                    depth_plane: 0,
                    level: 0,
                    y_invert: 0,
                    reserved_24: 0,
                }
                .as_bytes()
                .to_vec(),
                "setStencilResolveTexture:slice:depthPlane:level:yInvert:",
            ),
            (
                RGFX_OP_RENDER_SET_TESSELLATION_FACTOR_BUFFER,
                RgfxOpSetTessellationFactorBuffer {
                    buffer_obj_id: BUF_AUX,
                    offset: 0,
                    instance_stride: 0,
                }
                .as_bytes()
                .to_vec(),
                "setTessellationFactorBuffer:offset:instanceStride:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_BUFFERS,
                tailed(
                    range.as_bytes(),
                    &[RgfxBufferBinding {
                        buffer_obj_id: BUF_VERTEX,
                        offset: 0,
                    }
                    .as_bytes()],
                ),
                "setVertexBuffers:offsets:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS,
                tailed(
                    range.as_bytes(),
                    &[RgfxBufferBinding {
                        buffer_obj_id: BUF_VERTEX,
                        offset: 32,
                    }
                    .as_bytes()],
                ),
                "setFragmentBuffers:offsets:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_TILE_BUFFERS,
                tailed(
                    range.as_bytes(),
                    &[RgfxBufferBinding {
                        buffer_obj_id: BUF_VERTEX,
                        offset: 0,
                    }
                    .as_bytes()],
                ),
                "setTileBuffers:offsets:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_BUFFERS_ATTRIBUTE_STRIDES,
                tailed(
                    range.as_bytes(),
                    &[RgfxBufferStrideBinding {
                        buffer_obj_id: BUF_VERTEX,
                        offset: 0,
                        stride: 16,
                    }
                    .as_bytes()],
                ),
                "setVertexBuffers:offsets:attributeStrides:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_TEXTURES,
                tailed(
                    range.as_bytes(),
                    &[RgfxTextureBinding {
                        texture_obj_id: TEX_A,
                    }
                    .as_bytes()],
                ),
                "setVertexTextures:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_FRAGMENT_TEXTURES,
                tailed(
                    range.as_bytes(),
                    &[RgfxTextureBinding {
                        texture_obj_id: TEX_B,
                    }
                    .as_bytes()],
                ),
                "setFragmentTextures:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_TILE_TEXTURES,
                tailed(
                    range.as_bytes(),
                    &[RgfxTextureBinding {
                        texture_obj_id: TEX_A,
                    }
                    .as_bytes()],
                ),
                "setTileTextures:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerBinding {
                        sampler_obj_id: SAMP_A,
                    }
                    .as_bytes()],
                ),
                "setVertexSamplerStates:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerBinding {
                        sampler_obj_id: SAMP_B,
                    }
                    .as_bytes()],
                ),
                "setFragmentSamplerStates:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerBinding {
                        sampler_obj_id: SAMP_A,
                    }
                    .as_bytes()],
                ),
                "setTileSamplerStates:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerLodBinding {
                        sampler_obj_id: SAMP_A,
                        lod_min_clamp_bits: 0.0f32.to_bits(),
                        lod_max_clamp_bits: 8.0f32.to_bits(),
                    }
                    .as_bytes()],
                ),
                "setVertexSamplerStates:lodMinClamps:lodMaxClamps:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerLodBinding {
                        sampler_obj_id: SAMP_B,
                        lod_min_clamp_bits: 0.0f32.to_bits(),
                        lod_max_clamp_bits: 8.0f32.to_bits(),
                    }
                    .as_bytes()],
                ),
                "setFragmentSamplerStates:lodMinClamps:lodMaxClamps:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_TILE_SAMPLER_STATES_LOD_CLAMPS,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerLodBinding {
                        sampler_obj_id: SAMP_A,
                        lod_min_clamp_bits: 0.0f32.to_bits(),
                        lod_max_clamp_bits: 8.0f32.to_bits(),
                    }
                    .as_bytes()],
                ),
                "setTileSamplerStates:lodMinClamps:lodMaxClamps:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_SCISSOR_RECTS,
                tailed(
                    RgfxOpSetScissorRects { count: 1 }.as_bytes(),
                    &[RgfxScissorRectElem {
                        x: 0,
                        y: 0,
                        width: 100,
                        height: 100,
                    }
                    .as_bytes()],
                ),
                "setScissorRects:count:",
            ),
            (
                RGFX_OP_RENDER_SET_VIEWPORTS,
                tailed(
                    RgfxOpSetViewports { count: 1 }.as_bytes(),
                    &[RgfxViewportElem {
                        origin_x_bits: 0.0f64.to_bits(),
                        origin_y_bits: 0.0f64.to_bits(),
                        width_bits: 640.0f64.to_bits(),
                        height_bits: 480.0f64.to_bits(),
                        znear_bits: 0.0f64.to_bits(),
                        zfar_bits: 1.0f64.to_bits(),
                    }
                    .as_bytes()],
                ),
                "setViewports:count:",
            ),
            (
                RGFX_OP_RENDER_SET_VERTEX_AMPLIFICATION_COUNT,
                tailed(
                    RgfxOpSetVertexAmplificationCount { count: 2 }.as_bytes(),
                    &[
                        RgfxViewMapping {
                            viewport_array_index_offset: 0,
                            render_target_array_index_offset: 0,
                        }
                        .as_bytes(),
                        RgfxViewMapping {
                            viewport_array_index_offset: 1,
                            render_target_array_index_offset: 1,
                        }
                        .as_bytes(),
                    ],
                ),
                "setVertexAmplificationCount:viewMappings:",
            ),
            (
                RGFX_OP_RENDER_USE_HEAPS,
                tailed(
                    RgfxOpUseHeaps { count: 1 }.as_bytes(),
                    &[RgfxHeapBinding { heap_obj_id: HEAP }.as_bytes()],
                ),
                "useHeaps:count:",
            ),
            (
                RGFX_OP_RENDER_USE_HEAPS_STAGES,
                tailed(
                    RgfxOpUseHeapsStages {
                        count: 1,
                        stages: 1,
                    }
                    .as_bytes(),
                    &[RgfxHeapBinding { heap_obj_id: HEAP }.as_bytes()],
                ),
                "useHeaps:count:stages:",
            ),
            (
                RGFX_OP_RENDER_USE_RESOURCES,
                tailed(
                    RgfxOpUseResources { count: 3, usage: 1 }.as_bytes(),
                    &[
                        RgfxResourceBinding {
                            obj_id: BUF_VERTEX,
                            kind: RGFX_RESOURCE_KIND_BUFFER,
                            reserved_0c: 0,
                        }
                        .as_bytes(),
                        RgfxResourceBinding {
                            obj_id: TEX_A,
                            kind: RGFX_RESOURCE_KIND_TEXTURE,
                            reserved_0c: 0,
                        }
                        .as_bytes(),
                        RgfxResourceBinding {
                            obj_id: ICB,
                            kind: RGFX_RESOURCE_KIND_ICB,
                            reserved_0c: 0,
                        }
                        .as_bytes(),
                    ],
                ),
                "useResources:count:usage:",
            ),
            (
                RGFX_OP_RENDER_USE_RESOURCES_STAGES,
                tailed(
                    RgfxOpUseResourcesStages {
                        count: 1,
                        usage: 1,
                        stages: 1,
                    }
                    .as_bytes(),
                    &[RgfxResourceBinding {
                        obj_id: BUF_AUX,
                        kind: RGFX_RESOURCE_KIND_BUFFER,
                        reserved_0c: 0,
                    }
                    .as_bytes()],
                ),
                "useResources:count:usage:stages:",
            ),
            // The object and mesh stages', and the mesh draws.
            (
                RGFX_OP_RENDER_SET_OBJECT_BUFFERS,
                tailed(
                    range.as_bytes(),
                    &[RgfxBufferBinding {
                        buffer_obj_id: BUF_VERTEX,
                        offset: 0,
                    }
                    .as_bytes()],
                ),
                "setObjectBuffers:offsets:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_MESH_BUFFERS,
                tailed(
                    range.as_bytes(),
                    &[RgfxBufferBinding {
                        buffer_obj_id: BUF_VERTEX,
                        offset: 16,
                    }
                    .as_bytes()],
                ),
                "setMeshBuffers:offsets:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_OBJECT_BUFFER_OFFSET,
                RgfxOpSetObjectBufferOffset {
                    offset: 32,
                    index: 0,
                }
                .as_bytes()
                .to_vec(),
                "setObjectBufferOffset:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_MESH_BUFFER_OFFSET,
                RgfxOpSetMeshBufferOffset {
                    offset: 48,
                    index: 0,
                }
                .as_bytes()
                .to_vec(),
                "setMeshBufferOffset:atIndex:",
            ),
            (
                RGFX_OP_RENDER_SET_OBJECT_TEXTURES,
                tailed(
                    range.as_bytes(),
                    &[RgfxTextureBinding {
                        texture_obj_id: TEX_A,
                    }
                    .as_bytes()],
                ),
                "setObjectTextures:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_MESH_TEXTURES,
                tailed(
                    range.as_bytes(),
                    &[RgfxTextureBinding {
                        texture_obj_id: TEX_B,
                    }
                    .as_bytes()],
                ),
                "setMeshTextures:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerBinding {
                        sampler_obj_id: SAMP_A,
                    }
                    .as_bytes()],
                ),
                "setObjectSamplerStates:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerBinding {
                        sampler_obj_id: SAMP_B,
                    }
                    .as_bytes()],
                ),
                "setMeshSamplerStates:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_OBJECT_SAMPLER_STATES_LOD_CLAMPS,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerLodBinding {
                        sampler_obj_id: SAMP_A,
                        lod_min_clamp_bits: 0.0f32.to_bits(),
                        lod_max_clamp_bits: 8.0f32.to_bits(),
                    }
                    .as_bytes()],
                ),
                "setObjectSamplerStates:lodMinClamps:lodMaxClamps:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_MESH_SAMPLER_STATES_LOD_CLAMPS,
                tailed(
                    range.as_bytes(),
                    &[RgfxSamplerLodBinding {
                        sampler_obj_id: SAMP_B,
                        lod_min_clamp_bits: 1.0f32.to_bits(),
                        lod_max_clamp_bits: 4.0f32.to_bits(),
                    }
                    .as_bytes()],
                ),
                "setMeshSamplerStates:lodMinClamps:lodMaxClamps:withRange:",
            ),
            (
                RGFX_OP_RENDER_SET_OBJECT_THREADGROUP_MEMORY_LENGTH,
                RgfxOpSetObjectThreadgroupMemoryLength {
                    length: 256,
                    index: 0,
                }
                .as_bytes()
                .to_vec(),
                "setObjectThreadgroupMemoryLength:atIndex:",
            ),
            (
                RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS,
                RgfxOpDrawMeshThreadgroups {
                    threadgroups_per_grid: [4, 1, 1],
                    threads_per_object_threadgroup: [32, 1, 1],
                    threads_per_mesh_threadgroup: [64, 1, 1],
                }
                .as_bytes()
                .to_vec(),
                "drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
            ),
            (
                RGFX_OP_RENDER_DRAW_MESH_THREADS,
                RgfxOpDrawMeshThreads {
                    threads_per_grid: [128, 1, 1],
                    threads_per_object_threadgroup: [32, 1, 1],
                    threads_per_mesh_threadgroup: [64, 1, 1],
                }
                .as_bytes()
                .to_vec(),
                "drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
            ),
            (
                RGFX_OP_RENDER_DRAW_MESH_THREADGROUPS_INDIRECT,
                RgfxOpDrawMeshThreadgroupsIndirect {
                    indirect_buffer_obj_id: BUF_INDIRECT,
                    indirect_buffer_offset: 0,
                    threads_per_object_threadgroup: [32, 1, 1],
                    threads_per_mesh_threadgroup: [64, 1, 1],
                }
                .as_bytes()
                .to_vec(),
                "drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
            ),
        ];

        let mark = p.call_log().mark();
        let mut expected = Vec::new();
        for (tag, body, sel) in &entries {
            assert!(
                decode_op(*tag, body, &dec, &enc, &results(2), ON).unwrap(),
                "op {tag:#06x} ({sel}) was not handled",
            );
            expected.push(*sel);
        }

        let got = p.call_log().sels_since(mark);
        assert_eq!(got, expected);
        // The whole remaining set was exercised.
        assert_eq!(expected.len(), 86);
    }

    /// An array-tailed op resolves each element and passes the slices through: the
    /// buffers (by identity, a nil kept), the offsets and the range.
    #[test]
    fn set_vertex_buffers_passes_its_elements() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);

        let body = tailed(
            RgfxOpSetVertexBuffers {
                range_location: 3,
                range_length: 2,
            }
            .as_bytes(),
            &[
                RgfxBufferBinding {
                    buffer_obj_id: BUF_VERTEX,
                    offset: 16,
                }
                .as_bytes(),
                RgfxBufferBinding {
                    buffer_obj_id: 0,
                    offset: 0,
                }
                .as_bytes(),
            ],
        );
        let mark = p.call_log().mark();
        assert!(
            decode_op(
                RGFX_OP_RENDER_SET_VERTEX_BUFFERS,
                &body,
                &dec,
                &enc,
                &no_pass(),
                ON
            )
            .unwrap()
        );

        let vertex_id = dec.get_buffer(BUF_VERTEX).unwrap().unwrap().id();
        let calls = p.call_log().since(mark);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].sel, "setVertexBuffers:offsets:withRange:");
        assert_eq!(
            calls[0].args,
            vec![
                Arg::Objs(vec![Some(vertex_id), None]),
                Arg::U64s(vec![16, 0]),
                Arg::val(&NsRange {
                    location: 3,
                    length: 2,
                }),
            ],
        );
    }

    /// A `useResources:` array resolves a buffer, a texture and an indirect command
    /// buffer each by its kind, keeping their identities and the usage.
    #[test]
    fn use_resources_resolves_each_kind() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);

        let body = tailed(
            RgfxOpUseResources { count: 3, usage: 3 }.as_bytes(),
            &[
                RgfxResourceBinding {
                    obj_id: BUF_VERTEX,
                    kind: RGFX_RESOURCE_KIND_BUFFER,
                    reserved_0c: 0,
                }
                .as_bytes(),
                RgfxResourceBinding {
                    obj_id: TEX_A,
                    kind: RGFX_RESOURCE_KIND_TEXTURE,
                    reserved_0c: 0,
                }
                .as_bytes(),
                RgfxResourceBinding {
                    obj_id: ICB,
                    kind: RGFX_RESOURCE_KIND_ICB,
                    reserved_0c: 0,
                }
                .as_bytes(),
            ],
        );
        let mark = p.call_log().mark();
        assert!(
            decode_op(
                RGFX_OP_RENDER_USE_RESOURCES,
                &body,
                &dec,
                &enc,
                &no_pass(),
                ON
            )
            .unwrap()
        );

        let buf_id = dec.get_buffer(BUF_VERTEX).unwrap().unwrap().id();
        let tex_id = dec.get_texture(TEX_A).unwrap().unwrap().id();
        let icb_id = dec.require_indirect_command_buffer(ICB).unwrap().id();
        let calls = p.call_log().since(mark);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].sel, "useResources:count:usage:");
        assert_eq!(
            calls[0].args,
            vec![
                Arg::Objs(vec![Some(buf_id), Some(tex_id), Some(icb_id)]),
                Arg::U64(3),
            ],
        );
    }

    /// `setVisibilityResultMode:offset:` of `Boolean` or `Counting` is sent where its 8 bytes lie
    /// in the pass's visibility result buffer, the last 8 among them, and refused, nothing sent,
    /// past the buffer's end (an offset whose end overflows among them) or in a pass with no
    /// buffer; `Disabled` is sent at any offset, with a buffer or none
    #[test]
    fn a_visibility_mode_is_refused_past_its_buffer() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);
        let set = |pass: &PassFacts, mode: u64, offset: u64| {
            let mark = p.call_log().mark();
            let body = RgfxOpSetVisibilityResultMode { mode, offset };
            let r = decode_op(
                RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE,
                body.as_bytes(),
                &dec,
                &enc,
                pass,
                ON,
            );
            let sent = p.call_log().sels_since(mark) == ["setVisibilityResultMode:offset:"];
            assert_eq!(r.is_ok(), sent, "mode {mode} at {offset}");
            sent
        };
        for mode in [1, 2] {
            assert!(set(&results(2), mode, 0));
            assert!(set(&results(2), mode, 8));
            assert!(!set(&results(2), mode, 9));
            assert!(!set(&results(2), mode, 16));
            assert!(!set(&results(2), mode, u64::MAX - 3));
            assert!(!set(&no_pass(), mode, 0));
        }
        for offset in [0, 16, u64::MAX] {
            assert!(set(&results(2), 0, offset));
            assert!(set(&no_pass(), 0, offset));
        }
    }

    /// `Disabled` is sent at its own offset until the pass's ops set `Counting` or `Boolean`, then
    /// at the offset of the last of those, where a draw under it writes nothing on any host
    /// ([`visibility_offset`]); `Counting` and `Boolean` at their own
    #[test]
    fn a_disabled_mode_after_a_counted_one_is_sent_at_its_offset() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);
        let pass = results(4);
        let sent: Vec<(u64, u64)> = [(0, 24), (1, 8), (0, 0), (2, 16), (0, 24), (0, 0)]
            .into_iter()
            .map(|(mode, offset)| {
                let mark = p.call_log().mark();
                let body = RgfxOpSetVisibilityResultMode { mode, offset };
                let tag = RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE;
                assert!(decode_op(tag, body.as_bytes(), &dec, &enc, &pass, ON).unwrap());
                let calls = p.call_log().since(mark);
                assert_eq!(calls.len(), 1);
                match calls[0].args[..] {
                    [Arg::U64(mode), Arg::U64(offset)] => (mode, offset),
                    ref args => panic!("{args:?}"),
                }
            })
            .collect();
        assert_eq!(sent, [(0, 24), (1, 8), (0, 8), (2, 16), (0, 16), (0, 16)]);
    }

    /// A body too short for its op faults the exec, and no command is sent.
    #[test]
    fn a_short_body_faults() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);
        let mark = p.call_log().mark();
        // `DrawPrimitivesInstances` needs 32 bytes; give it 16.
        let short = vec![0u8; 16];
        assert!(
            decode_op(
                RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES,
                &short,
                &dec,
                &enc,
                &no_pass(),
                ON
            )
            .is_err()
        );
        // An array op whose head claims more elements than the body carries.
        let claims_two = tailed(
            RgfxOpSetVertexBuffers {
                range_location: 0,
                range_length: 2,
            }
            .as_bytes(),
            &[RgfxBufferBinding {
                buffer_obj_id: BUF_VERTEX,
                offset: 0,
            }
            .as_bytes()],
        );
        assert!(
            decode_op(
                RGFX_OP_RENDER_SET_VERTEX_BUFFERS,
                &claims_two,
                &dec,
                &enc,
                &no_pass(),
                ON
            )
            .is_err()
        );
        assert!(p.call_log().since(mark).is_empty());
    }

    /// A reference the host does not hold faults the exec: a required buffer, a
    /// required fence, and a resource array element.
    #[test]
    fn a_bad_reference_raises() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);

        let indirect = RgfxOpDrawPrimitivesIndirect {
            primitive_type: 3,
            indirect_buffer_obj_id: 999,
            indirect_buffer_offset: 0,
        };
        assert!(
            decode_op(
                RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT,
                indirect.as_bytes(),
                &dec,
                &enc,
                &no_pass(),
                ON,
            )
            .is_err()
        );

        let fence = RgfxOpUpdateFence {
            fence_obj_id: 999,
            stages: 1,
        };
        assert!(
            decode_op(
                RGFX_OP_RENDER_UPDATE_FENCE,
                fence.as_bytes(),
                &dec,
                &enc,
                &no_pass(),
                ON
            )
            .is_err()
        );

        // A resource array whose element names no object of its kind.
        let bad_res = tailed(
            RgfxOpUseResources { count: 1, usage: 1 }.as_bytes(),
            &[RgfxResourceBinding {
                obj_id: 999,
                kind: RGFX_RESOURCE_KIND_BUFFER,
                reserved_0c: 0,
            }
            .as_bytes()],
        );
        assert!(
            decode_op(
                RGFX_OP_RENDER_USE_RESOURCES,
                &bad_res,
                &dec,
                &enc,
                &no_pass(),
                ON
            )
            .is_err()
        );

        // An unknown resource kind also faults.
        let bad_kind = tailed(
            RgfxOpUseResources { count: 1, usage: 1 }.as_bytes(),
            &[RgfxResourceBinding {
                obj_id: BUF_VERTEX,
                kind: 7,
                reserved_0c: 0,
            }
            .as_bytes()],
        );
        assert!(
            decode_op(
                RGFX_OP_RENDER_USE_RESOURCES,
                &bad_kind,
                &dec,
                &enc,
                &no_pass(),
                ON
            )
            .is_err()
        );
    }

    /// A tag the render decoder does not know is unhandled (the walk then faults).
    #[test]
    fn an_unknown_tag_is_not_handled() {
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);
        assert!(!decode_op(0x1fff, &[], &dec, &enc, &no_pass(), ON).unwrap());
    }

    /// Each render op [`decode_op`] decodes, [`names`] reads for the objects it names or lists as
    /// naming none, and it reads none that [`decode_op`] does not decode: a new op fails here until
    /// its names are read with its body's types, or it is listed as naming none.
    #[test]
    fn every_render_op_decoded_is_read_for_its_names() {
        use reims_vgpu_graphics::ops::RGFX_OP_GROUP_RENDER;
        let (p, dec) = setup();
        let (_cb, enc) = encoder(&p);
        let zeros = [0u8; 512];
        let first = RGFX_OP_GROUP_RENDER << 12;
        let mut decoded = 0;
        for tag in first..=first | 0xfff {
            let decodes = !matches!(
                decode_op(tag, &zeros, &dec, &enc, &no_pass(), ON),
                Ok(false)
            );
            let read = names(tag, &zeros, &mut |_| true);
            assert_eq!(decodes, read.is_some(), "render op {tag:#06x}");
            decoded += usize::from(decodes);
        }
        assert!(decoded >= 94, "the render ops decode: {decoded}");
    }

    /// [`names`] reads each id a render op names, in its order, nil and a nil resource kind left
    /// out; stops where its body is too short for the elements its head counts; and stops at once
    /// where `found` answers false.
    #[test]
    fn names_reads_a_render_op_s_ids_in_its_order() {
        let read = |tag, body: &[u8]| {
            let mut ids = Vec::new();
            let more = names(tag, body, &mut |id| {
                ids.push(id);
                true
            });
            (more, ids)
        };
        let uses = tailed(
            RgfxOpUseResources { count: 3, usage: 1 }.as_bytes(),
            &[
                RgfxResourceBinding {
                    obj_id: 21,
                    kind: RGFX_RESOURCE_KIND_BUFFER,
                    reserved_0c: 0,
                }
                .as_bytes(),
                RgfxResourceBinding {
                    obj_id: 99,
                    kind: RGFX_RESOURCE_KIND_NONE,
                    reserved_0c: 0,
                }
                .as_bytes(),
                RgfxResourceBinding {
                    obj_id: 22,
                    kind: RGFX_RESOURCE_KIND_TEXTURE,
                    reserved_0c: 0,
                }
                .as_bytes(),
            ],
        );
        assert_eq!(
            read(RGFX_OP_RENDER_USE_RESOURCES, &uses),
            (Some(true), vec![21, 22])
        );
        let binding = |buffer_obj_id| RgfxBufferBinding {
            buffer_obj_id,
            offset: 256,
        };
        let (b11, b0, b12) = (binding(11), binding(0), binding(12));
        let binds = tailed(
            RgfxOpSetFragmentBuffers {
                range_location: 0,
                range_length: 3,
            }
            .as_bytes(),
            &[b11.as_bytes(), b0.as_bytes(), b12.as_bytes()],
        );
        assert_eq!(
            read(RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS, &binds),
            (Some(true), vec![11, 12])
        );
        let short = &binds[..binds.len() - 8];
        assert_eq!(
            read(RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS, short),
            (Some(false), vec![]),
            "its elements run past its body"
        );
        let draw = RgfxOpDrawIndexedPrimitivesIndirect {
            index_buffer_obj_id: 3,
            indirect_buffer_obj_id: 4,
            ..RgfxOpDrawIndexedPrimitivesIndirect::default()
        };
        assert_eq!(
            read(
                RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT,
                draw.as_bytes()
            ),
            (Some(true), vec![3, 4])
        );
        assert_eq!(
            read(
                RGFX_OP_RENDER_SET_VERTEX_BUFFER,
                &RgfxOpSetVertexBuffer::default().as_bytes()[..8]
            ),
            (Some(false), vec![]),
            "a head too short"
        );
        let mut first = Vec::new();
        let more = names(RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS, &binds, &mut |id| {
            first.push(id);
            false
        });
        assert_eq!((more, first), (Some(false), vec![11]));
    }
}
