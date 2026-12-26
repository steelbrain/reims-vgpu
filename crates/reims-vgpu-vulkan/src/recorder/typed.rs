//! The hottest calls' arguments as values, read from their fields where their `Debug` text would
//! be formatted and read back ([`super::debug_value`]): each value is the one that text reads as,
//! field for field, which the tests hold for every command and argument type read here.
//!
//! - **Commands** ([`Command`]): the encoder commands the window-drag walk's stream holds most of
//!   (its recorder's counts by selector: binds, draws, fences, barriers, scissors, viewports,
//!   pipeline and sampler states). Any other command answers `None`, and is read from its text.
//!   Every render command of an indirect command buffer is read here ([`icb_command`]).
//! - **A render pass's sets** (`m2v.setPass`, `m2v.set*Attachment`): what the pass gives, a
//!   number of the pass's own at Metal's default of 0 and a property the pass has no field of nil,
//!   which a player leaves as they are.
//! - **A restart of strips at their all-ones index**, which the device's op writes as a
//!   `setPrimitiveRestartEnabled:index:` that is not enabled of an index other than 0
//!   ([`RenderCmd::SetPrimitiveRestartEnabled`]), is a `setPrimitiveRestartEnabled:`: a player plays
//!   the other that is not enabled as no restart, which Metal has no call for. One whose lists
//!   restart too has a third argument, YES.
//! - **Objects** are their stream ids where the stream made them, else nil, counted as the text's
//!   `Unrecorded(..)` and `ObjId(..)` of an unknown pointer are.

use super::format::Value;
use crate::core::platform::blit::BlitCmd;
use crate::core::platform::compute::ComputeCmd;
use crate::core::platform::icb::{IcbComputeCmd, IcbRenderCmd};
use crate::core::platform::render::{Instances, RenderCmd, RenderStage, Vertices};
use crate::core::platform::types::{
    ClearColor, MtlRegion, MtlScissorRect, MtlSize, MtlViewport, NsRange,
};
use crate::core::platform::values::{AttachmentDesc, RenderPassDesc};
use crate::core::platform::{Handle, Platform};

/// What a read needs besides the arguments: the stream id of the object at a pointer, and the
/// count of objects the stream never made.
pub struct Cx<'a> {
    ids: &'a dyn Fn(u64) -> Option<u64>,
    /// Objects named that the stream never made, read as nil.
    pub unrecorded: u64,
}

impl<'a> Cx<'a> {
    /// A read whose objects' ids `ids` gives by pointer.
    pub fn new(ids: &'a dyn Fn(u64) -> Option<u64>) -> Cx<'a> {
        Cx { ids, unrecorded: 0 }
    }

    /// The object at `ptr`: `ObjRef(id)` or `ObjId(ptr)` read, or `Unrecorded(..)`.
    fn ptr(&mut self, ptr: u64) -> Value {
        match (self.ids)(ptr) {
            Some(id) => Value::Object(id),
            None => {
                self.unrecorded += 1;
                Value::Nil
            }
        }
    }

    fn obj<H: Handle>(&mut self, h: &H) -> Value {
        self.ptr(h.id().0)
    }

    /// `Option<&H>`: `Some(x)` is `x`.
    fn opt<H: Handle>(&mut self, h: Option<&H>) -> Value {
        h.map_or(Value::Nil, |h| self.obj(h))
    }

    /// `&[Option<&H>]`: a list.
    fn objs<H: Handle>(&mut self, hs: &[Option<&H>]) -> Value {
        Value::List(hs.iter().map(|h| self.opt(*h)).collect())
    }
}

/// An unsigned integer.
pub fn uint(v: u64) -> Value {
    Value::Uint(v)
}

/// A signed integer: unsigned where it is not negative, as its text reads.
pub fn sint(v: i64) -> Value {
    u64::try_from(v).map_or(Value::Sint(v), Value::Uint)
}

/// A double: any NaN is the one NaN, as `NaN` reads.
pub fn double(v: f64) -> Value {
    Value::F64(if v.is_nan() { f64::NAN } else { v })
}

fn uints(v: &[u64]) -> Value {
    Value::List(v.iter().copied().map(uint).collect())
}

fn map<const N: usize>(pairs: [(&str, Value); N]) -> Value {
    Value::Map(pairs.map(|(k, v)| (k.to_owned(), v)).into())
}

fn size(s: MtlSize) -> Value {
    map([
        ("width", uint(s.width)),
        ("height", uint(s.height)),
        ("depth", uint(s.depth)),
    ])
}

fn region(r: MtlRegion) -> Value {
    map([
        (
            "origin",
            map([
                ("x", uint(r.origin.x)),
                ("y", uint(r.origin.y)),
                ("z", uint(r.origin.z)),
            ]),
        ),
        ("size", size(r.size)),
    ])
}

/// `NSRange`: its location and length.
pub fn ns_range(r: NsRange) -> Value {
    map([("location", uint(r.location)), ("length", uint(r.length))])
}

fn scissor(r: MtlScissorRect) -> Value {
    map([
        ("x", uint(r.x)),
        ("y", uint(r.y)),
        ("width", uint(r.width)),
        ("height", uint(r.height)),
    ])
}

fn viewport(v: MtlViewport) -> Value {
    map([
        ("originX", double(v.origin_x)),
        ("originY", double(v.origin_y)),
        ("width", double(v.width)),
        ("height", double(v.height)),
        ("znear", double(v.znear)),
        ("zfar", double(v.zfar)),
    ])
}

fn clear_color(c: ClearColor) -> Value {
    map([
        ("red", double(c.red)),
        ("green", double(c.green)),
        ("blue", double(c.blue)),
        ("alpha", double(c.alpha)),
    ])
}

/// An encoder's command: its selector, and its arguments where they are read from its fields.
pub trait Command {
    /// Metal's selector.
    fn sel(&self) -> &'static str;
    /// Its arguments, its variant's fields in order; `None` for a command read from its text.
    fn typed(&self, cx: &mut Cx<'_>) -> Option<Vec<Value>>;
}

impl<P: Platform> Command for RenderCmd<'_, P> {
    fn sel(&self) -> &'static str {
        match self {
            Self::SetPrimitiveRestartEnabled {
                enabled: false,
                index: 1..,
                ..
            } => "setPrimitiveRestartEnabled:",
            _ => self.selector(),
        }
    }

    fn typed(&self, cx: &mut Cx<'_>) -> Option<Vec<Value>> {
        use RenderCmd as C;
        Some(match self {
            C::Draw(draw) => {
                let mut args = vec![uint(draw.primitive_type)];
                let indexed = match draw.vertices {
                    Vertices::Run { start, count } => {
                        args.extend([uint(start), uint(count)]);
                        false
                    }
                    Vertices::Indexed {
                        count,
                        index_type,
                        buffer,
                        offset,
                    } => {
                        args.extend([uint(count), uint(index_type), cx.obj(buffer), uint(offset)]);
                        true
                    }
                };
                match draw.instances {
                    Instances::One => {}
                    Instances::Count(count) => args.push(uint(count)),
                    Instances::Based {
                        count,
                        base_vertex,
                        base_instance,
                    } => {
                        args.push(uint(count));
                        args.extend(indexed.then(|| sint(base_vertex)));
                        args.push(uint(base_instance));
                    }
                }
                args
            }
            C::EndEncoding => vec![],
            C::MemoryBarrierWithScope {
                scope,
                after,
                before,
            } => vec![uint(*scope), uint(*after), uint(*before)],
            C::SetCullMode { cull_mode } => vec![uint(*cull_mode)],
            C::SetDepthStencilState {
                depth_stencil_state,
            } => vec![cx.opt(*depth_stencil_state)],
            C::SetFragmentBuffer {
                buffer,
                offset,
                index,
            }
            | C::SetVertexBuffer {
                buffer,
                offset,
                index,
            } => vec![cx.opt(*buffer), uint(*offset), uint(*index)],
            // The object, mesh and tile stages' are not typed.
            C::SetBufferOffset { stage, .. }
            | C::SetBuffers { stage, .. }
            | C::SetSamplerStates { stage, .. }
            | C::SetTextures { stage, .. }
                if !matches!(stage, RenderStage::Vertex | RenderStage::Fragment) =>
            {
                return None;
            }
            C::SetBufferOffset { offset, index, .. } => vec![uint(*offset), uint(*index)],
            C::SetBuffers {
                stage: _,
                buffers,
                offsets,
                range,
            } => vec![cx.objs(buffers), uints(offsets), ns_range(*range)],
            C::SetSamplerStates {
                samplers, range, ..
            } => {
                vec![cx.objs(samplers), ns_range(*range)]
            }
            C::SetFragmentTexture { texture, index } => vec![cx.opt(*texture), uint(*index)],
            C::SetTextures {
                textures, range, ..
            } => {
                vec![cx.objs(textures), ns_range(*range)]
            }
            C::SetPrimitiveRestartEnabled {
                enabled: false,
                index: 1..,
                ..
            } => vec![Value::Bool(false)],
            C::SetPrimitiveRestartEnabled {
                enabled,
                index,
                lists: false,
            } => vec![Value::Bool(*enabled), uint(*index)],
            C::SetPrimitiveRestartEnabled {
                enabled,
                index,
                lists: true,
            } => vec![Value::Bool(*enabled), uint(*index), Value::Bool(true)],
            C::SetFrontFacingWinding {
                front_facing_winding,
            } => vec![uint(*front_facing_winding)],
            C::SetRenderPipelineState { pipeline_state } => vec![cx.opt(*pipeline_state)],
            C::SetScissorRect { rect } => vec![scissor(*rect)],
            C::SetStencilFrontReferenceValue {
                front_reference_value,
                back_reference_value,
            } => vec![
                uint(u64::from(*front_reference_value)),
                uint(u64::from(*back_reference_value)),
            ],
            C::SetTriangleFillMode { fill_mode } => vec![uint(*fill_mode)],
            C::SetViewport { viewport: v } => vec![viewport(*v)],
            C::UpdateFence { fence, stages } | C::WaitForFence { fence, stages } => {
                vec![cx.obj(*fence), uint(*stages)]
            }
            _ => return None,
        })
    }
}

impl<P: Platform> Command for ComputeCmd<'_, P> {
    fn sel(&self) -> &'static str {
        self.selector()
    }

    fn typed(&self, cx: &mut Cx<'_>) -> Option<Vec<Value>> {
        use ComputeCmd as C;
        Some(match self {
            C::DispatchThreadgroups {
                threadgroups_per_grid,
                threads_per_threadgroup,
            } => vec![size(*threadgroups_per_grid), size(*threads_per_threadgroup)],
            C::DispatchThreads {
                threads_per_grid,
                threads_per_threadgroup,
            } => vec![size(*threads_per_grid), size(*threads_per_threadgroup)],
            C::EndEncoding => vec![],
            C::MemoryBarrierWithScope { scope } => vec![uint(*scope)],
            C::SetBufferOffset { offset, index } => vec![uint(*offset), uint(*index)],
            C::SetBuffers {
                buffers,
                offsets,
                range,
            } => vec![cx.objs(buffers), uints(offsets), ns_range(*range)],
            C::SetComputePipelineState { state } => vec![cx.opt(*state)],
            C::SetSamplerStates { samplers, range } => vec![cx.objs(samplers), ns_range(*range)],
            C::SetStageInRegion { region: r } => vec![region(*r)],
            C::SetTexture { texture, index } => vec![cx.opt(*texture), uint(*index)],
            C::SetTextures { textures, range } => vec![cx.objs(textures), ns_range(*range)],
            C::SetThreadgroupMemoryLength { length, index } => vec![uint(*length), uint(*index)],
            C::UpdateFence { fence } | C::WaitForFence { fence } => vec![cx.obj(*fence)],
            _ => return None,
        })
    }
}

impl<P: Platform> Command for BlitCmd<'_, P> {
    fn sel(&self) -> &'static str {
        self.selector()
    }

    fn typed(&self, cx: &mut Cx<'_>) -> Option<Vec<Value>> {
        use BlitCmd as C;
        Some(match self {
            C::EndEncoding => vec![],
            C::UpdateFence { fence } | C::WaitForFence { fence } => vec![cx.obj(*fence)],
            _ => return None,
        })
    }
}

impl<P: Platform> Command for IcbRenderCmd<'_, P> {
    fn sel(&self) -> &'static str {
        self.selector()
    }

    fn typed(&self, cx: &mut Cx<'_>) -> Option<Vec<Value>> {
        use IcbRenderCmd as C;
        Some(match self {
            C::ClearBarrier | C::Reset | C::SetBarrier => vec![],
            C::DrawIndexedPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                control_point_index_buffer,
                control_point_index_buffer_offset,
                instance_count,
                base_instance,
                buffer,
                offset,
                instance_stride,
            } => vec![
                uint(*number_of_patch_control_points),
                uint(*patch_start),
                uint(*patch_count),
                cx.opt(*patch_index_buffer),
                uint(*patch_index_buffer_offset),
                cx.opt(*control_point_index_buffer),
                uint(*control_point_index_buffer_offset),
                uint(*instance_count),
                uint(*base_instance),
                cx.opt(*buffer),
                uint(*offset),
                uint(*instance_stride),
            ],
            C::DrawIndexedPrimitives {
                primitive_type,
                index_count,
                index_type,
                index_buffer,
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
            } => vec![
                uint(*primitive_type),
                uint(*index_count),
                uint(*index_type),
                cx.opt(*index_buffer),
                uint(*index_buffer_offset),
                uint(*instance_count),
                sint(*base_vertex),
                uint(*base_instance),
            ],
            C::DrawPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                instance_count,
                base_instance,
                buffer,
                offset,
                instance_stride,
            } => vec![
                uint(*number_of_patch_control_points),
                uint(*patch_start),
                uint(*patch_count),
                cx.opt(*patch_index_buffer),
                uint(*patch_index_buffer_offset),
                uint(*instance_count),
                uint(*base_instance),
                cx.opt(*buffer),
                uint(*offset),
                uint(*instance_stride),
            ],
            C::DrawPrimitives {
                primitive_type,
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            } => vec![
                uint(*primitive_type),
                uint(*vertex_start),
                uint(*vertex_count),
                uint(*instance_count),
                uint(*base_instance),
            ],
            C::SetFragmentBuffer {
                buffer,
                offset,
                index,
            }
            | C::SetVertexBuffer {
                buffer,
                offset,
                index,
            } => vec![cx.opt(*buffer), uint(*offset), uint(*index)],
            C::SetRenderPipelineState { pipeline_state } => vec![cx.opt(*pipeline_state)],
            C::SetVertexBufferAttributeStride {
                buffer,
                offset,
                stride,
                index,
            } => vec![cx.opt(*buffer), uint(*offset), uint(*stride), uint(*index)],
        })
    }
}

impl<P: Platform> Command for IcbComputeCmd<'_, P> {
    fn sel(&self) -> &'static str {
        self.selector()
    }

    fn typed(&self, cx: &mut Cx<'_>) -> Option<Vec<Value>> {
        use IcbComputeCmd as C;
        Some(match self {
            C::ClearBarrier | C::Reset | C::SetBarrier => vec![],
            C::ConcurrentDispatchThreadgroups {
                threadgroups_per_grid,
                threads_per_threadgroup,
            } => vec![size(*threadgroups_per_grid), size(*threads_per_threadgroup)],
            C::ConcurrentDispatchThreads {
                threads_per_grid,
                threads_per_threadgroup,
            } => vec![size(*threads_per_grid), size(*threads_per_threadgroup)],
            C::SetComputePipelineState { pipeline_state } => vec![cx.opt(*pipeline_state)],
            C::SetImageblockWidth { width, height } => vec![uint(*width), uint(*height)],
            C::SetKernelBuffer {
                buffer,
                offset,
                index,
            } => vec![cx.opt(*buffer), uint(*offset), uint(*index)],
            C::SetKernelBufferAttributeStride {
                buffer,
                offset,
                stride,
                index,
            } => vec![cx.opt(*buffer), uint(*offset), uint(*stride), uint(*index)],
            C::SetStageInRegion { region: r } => vec![region(*r)],
            C::SetThreadgroupMemoryLength { length, index } => vec![uint(*length), uint(*index)],
        })
    }
}

/// An indirect command buffer's command as an element of its record's list of them
/// ([`super::IcbCommands`]): a map of one pair, its selector and the list of its arguments.
pub fn icb_command<C: Command>(cmd: &C, cx: &mut Cx<'_>) -> Value {
    let args = cmd.typed(cx).unwrap_or_default();
    Value::Map(vec![(cmd.sel().to_owned(), Value::List(args))])
}

/// `m2v.setPass`'s set: the objects, then the values. `openGlModeEnabled` is there only for a pass
/// in OpenGL's mode, so a stream with none plays in a player that does not know the key.
pub fn pass_set<P: Platform>(s: &RenderPassDesc<'_, P>, cx: &mut Cx<'_>) -> Value {
    let given = |v: u32| {
        if v == 0 {
            Value::Nil
        } else {
            uint(u64::from(v))
        }
    };
    let mut set = map([
        ("visibilityResultBuffer", cx.opt(s.visibility_result_buffer)),
        ("rasterizationRateMap", cx.opt(s.rasterization_rate_map)),
        ("visibilityResultType", given(s.visibility_result_type)),
        (
            "renderTargetArrayLength",
            given(s.render_target_array_length),
        ),
        ("renderTargetWidth", given(s.render_target_width)),
        ("renderTargetHeight", given(s.render_target_height)),
        (
            "defaultRasterSampleCount",
            given(s.default_raster_sample_count),
        ),
        ("defaultColorSampleCount", Value::Nil),
        ("imageblockSampleLength", Value::Nil),
        ("threadgroupMemoryLength", Value::Nil),
        ("tileWidth", Value::Nil),
        ("tileHeight", Value::Nil),
    ]);
    if let (true, Value::Map(pairs)) = (s.open_gl_mode_enabled, &mut set) {
        pairs.push(("openGlModeEnabled".to_owned(), Value::Bool(true)));
    }
    set
}

/// An attachment's set: the two textures, the values every attachment has, then its own.
fn attachment<P: Platform, C, const N: usize>(
    s: &AttachmentDesc<'_, P, C>,
    own: [(&str, Value); N],
    cx: &mut Cx<'_>,
) -> Value {
    let word = |v: u32| uint(u64::from(v));
    let into = s.resolve.as_ref();
    let place = |v: Option<u32>| v.map_or(Value::Nil, word);
    let common = [
        ("texture", cx.obj(s.texture)),
        ("resolveTexture", cx.opt(into.map(|r| r.texture))),
        ("level", word(s.level)),
        ("slice", word(s.slice)),
        ("depthPlane", word(s.depth_plane)),
        ("resolveLevel", place(into.map(|r| r.level))),
        ("resolveSlice", place(into.map(|r| r.slice))),
        ("resolveDepthPlane", place(into.map(|r| r.depth_plane))),
        ("loadAction", word(s.load_action)),
        ("storeAction", word(s.store_action)),
        ("storeActionOptions", word(s.store_action_options)),
    ];
    let pairs = common.into_iter().chain(own);
    Value::Map(pairs.map(|(k, v)| (k.to_owned(), v)).collect())
}

/// `m2v.setColorAttachment`'s set.
pub fn color_attachment<P: Platform>(
    s: &AttachmentDesc<'_, P, ClearColor>,
    cx: &mut Cx<'_>,
) -> Value {
    attachment(s, [("clearColor", clear_color(s.clear))], cx)
}

/// `m2v.setDepthAttachment`'s set.
pub fn depth_attachment<P: Platform>(s: &AttachmentDesc<'_, P, f64>, cx: &mut Cx<'_>) -> Value {
    let filter = uint(u64::from(s.resolve_filter));
    let own = [
        ("clearDepth", double(s.clear)),
        ("depthResolveFilter", filter),
    ];
    attachment(s, own, cx)
}

/// `m2v.setStencilAttachment`'s set.
pub fn stencil_attachment<P: Platform>(s: &AttachmentDesc<'_, P, u32>, cx: &mut Cx<'_>) -> Value {
    let word = |v: u32| uint(u64::from(v));
    let own = [
        ("clearStencil", word(s.clear)),
        ("stencilResolveFilter", word(s.resolve_filter)),
    ];
    attachment(s, own, cx)
}
