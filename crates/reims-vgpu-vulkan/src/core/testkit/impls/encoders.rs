//! Fake: what a render or a compute encoder keeps ([`EncoderModel`]), and the commands of it the
//! Vulkan platform refuses, which the fake answers refused, recording nothing, as the rt platform
//! answers them (`rt_platform/compute.rs` and `rt_platform/render.rs`, over metal2vulkan-runtime's
//! encoders). A refused command changes nothing its encoder keeps, but an `endEncoding`, which
//! ends the encoder whatever it answers.
//!
//! - **After `endEncoding`**: every command, `endEncoding` again among them.
//! - **No pipeline state**: a dispatch, a draw and an execution of an indirect command buffer with
//!   no pipeline state set, or with nil set since.
//! - **No buffer**: `setBufferOffset:atIndex:` and the render encoder's vertex and fragment forms,
//!   with an attribute stride or none, at a slot no buffer is bound at (the runtime's
//!   `NoBufferAtIndex`). A visible function table binds its slot as a buffer does, and nil unbinds
//!   it.
//! - **Past 32 bits**: an index, a count, a base, a length or a size past rt's 32 bits, and a
//!   base vertex past its 32 signed bits.
//! - **Metal's values**: a primitive or index type, a cull mode, a winding, a fill mode, a depth
//!   clip mode, a store action or a visibility result mode no Metal enumeration has, and a
//!   resource usage with a bit past sample (4).
//! - **Lists**: a list of another length than its range, which binds nothing, and one whose range
//!   runs past the runtime's slots (31 buffers, 128 textures, 16 samplers), whose entries before
//!   it bind; and a single bind past them.
//! - **Unbuilt**: an indirect `dispatchThreads`, command predication (`encodeStart*`), a stage-in
//!   region read from a buffer, mesh draws, tile dispatches, a resolve texture, and the settings
//!   rt keeps none of at other than Metal's default (a point size, the provoking vertex, an
//!   attachment marked cleared, vertex amplification, a line width other than 1, a tessellation
//!   factor scale other than 1, primitive restart or the viewport transform disabled); none or
//!   more than 16 viewports or scissor rectangles, and a viewport with a field NaN or infinite
//!   (but its x origin, which rt reads as 0 where it is NaN, its width with it).
//! - **The compute encoder's own**: an execution of an indirect command buffer, which holds draws
//!   alone on rt; an imageblock whose sides are not powers of two or of more than 1024 cells; a
//!   nil indirect buffer; and a nil resource in a concurrent encoder's `useResources:`. A compute
//!   pass of a dispatch type no `MTLDispatchType` is makes no encoder.
//! - **Buffers**: an indirect dispatch's or draw's arguments at an offset not a multiple of 4 or
//!   without their 12, 16 or 20 bytes after it in the buffer; an indexed draw's indices at an
//!   offset not a multiple of the index size, or running past the buffer (an indirect draw's
//!   first); a patch index buffer offset not a multiple of 4; tessellation factors at an odd
//!   address; an execution's range past the indirect command buffer's commands, or a range buffer
//!   offset not a multiple of 4 or without 8 bytes after it.
//! - **The pass**: a `Boolean` or `Counting` visibility result mode in a pass with no visibility
//!   result buffer, at an offset not a multiple of 8 or whose 8 bytes run past the buffer, or at
//!   an offset the encoder took before; and a store action set for an attachment of the pass that
//!   the rendering could not have begun with: one that resolves an attachment with no resolve
//!   texture, one that does not of an attachment with one, and `CustomSampleDepthStore`.

use std::collections::{BTreeMap, BTreeSet};

use metal2vulkan::metal::{
    CullMode, DepthClipMode, IndexType, PrimitiveType, TriangleFillMode, Winding,
};

use super::super::objects::{AnyHandle, Fk, Kind, Model, kind};
use super::super::platform::FakePlatform;
use super::descriptor::PassModel;
use super::icb::IcbModel;
use crate::core::platform::compute::ComputeCmd;
use crate::core::platform::render::{RenderCmd, RenderStage};
use crate::core::platform::types::{MtlSize, MtlViewport, NsRange};
use crate::core::platform::values::ComputePassDesc;
use crate::core::platform::{Encoded, ObjId};

/// A compute encoder's buffer table, and a render encoder's vertex buffer table.
const VERTEX: u8 = 0;
/// A render encoder's fragment buffer table.
const FRAGMENT: u8 = 1;
/// The runtime's buffer slots.
const BUFFER_SLOTS: u64 = 31;
/// The runtime's texture slots.
const TEXTURE_SLOTS: u64 = 128;
/// The runtime's sampler slots.
const SAMPLER_SLOTS: u64 = 16;
/// The runtime's most viewports and scissor rectangles.
const MAX_VIEWPORTS: usize = 16;
/// Metal's most cells of an imageblock.
const IMAGEBLOCK_CELLS: u64 = 1024;
/// The depth attachment's key in [`EncoderModel::attachments`].
pub const DEPTH: u64 = u64::MAX - 1;
/// The stencil attachment's key in [`EncoderModel::attachments`].
pub const STENCIL: u64 = u64::MAX;

/// What a fake render or compute encoder keeps that the refusals of its commands read (the
/// module's docs).
#[derive(Debug, Default)]
pub struct EncoderModel {
    /// The command buffer that made it.
    pub made_by: ObjId,
    /// Whether `endEncoding` ended it.
    pub ended: bool,
    /// Whether a pipeline state is set: none before one is, or once nil is.
    pub pipeline: bool,
    /// The buffer slots a buffer is bound at, by table and index.
    pub buffers: BTreeSet<(u8, u64)>,
    /// Whether its dispatch type is concurrent (a compute encoder's).
    pub concurrent: bool,
    /// The length of its pass's visibility result buffer, where it has one (a render encoder's).
    pub visibility: Option<u64>,
    /// The visibility result offsets a `Boolean` or `Counting` mode took.
    pub taken: BTreeSet<u64>,
    /// Its pass's attachments that name a texture, by colour index, [`DEPTH`] and [`STENCIL`],
    /// and whether each names a resolve texture.
    pub attachments: BTreeMap<u64, bool>,
    /// What a compute encoder's dispatches' stand-ins read ([`super::super::stand_in`]).
    pub(crate) stand_in: super::super::stand_in::Bindings,
}

impl EncoderModel {
    /// The model of an encoder that the command buffer `made_by` made.
    pub fn made_by(made_by: ObjId) -> EncoderModel {
        EncoderModel {
            made_by,
            ..EncoderModel::default()
        }
    }

    /// The model of a compute encoder that the command buffer `made_by` made for `desc`; none
    /// where `desc`'s dispatch type is no `MTLDispatchType`, of which the platform makes no
    /// encoder.
    pub fn for_pass(made_by: ObjId, desc: &ComputePassDesc) -> Option<EncoderModel> {
        let concurrent = match desc.dispatch_type {
            None | Some(0) => false,
            Some(1) => true,
            Some(_) => return None,
        };
        Some(EncoderModel {
            concurrent,
            ..EncoderModel::made_by(made_by)
        })
    }

    /// The model of a render encoder that the command buffer `made_by` made for `pass`: its
    /// visibility result buffer's length and its attachments.
    pub fn for_render_pass(made_by: ObjId, pass: &Fk<kind::RenderPassDescriptor>) -> EncoderModel {
        let (visibility, attachments) = pass.with_model(|m: &PassModel| {
            let named = |h: &Option<Option<AnyHandle>>| matches!(h, Some(Some(_)));
            let visibility = match &m.visibility_result_buffer {
                Some(Some(buffer)) => Some(buffer.clone_ref()),
                _ => None,
            };
            let colors = m.colors.iter().map(|(&index, a)| (index, a));
            let all = colors.chain([(DEPTH, &m.depth), (STENCIL, &m.stencil)]);
            let attachments = (all.filter(|(_, a)| named(&a.texture)))
                .map(|(at, a)| (at, named(&a.resolve_texture)))
                .collect();
            (visibility, attachments)
        });
        EncoderModel {
            visibility: visibility.map(|buffer| any_length(&buffer)),
            attachments,
            ..EncoderModel::made_by(made_by)
        }
    }

    /// Keeps what a recorded command changes.
    fn keep(&mut self, kept: Kept) {
        if let Some(set) = kept.pipeline {
            self.pipeline = set;
        }
        if let Some(offset) = kept.taken {
            self.taken.insert(offset);
        }
        self.bind(kept.binds);
    }

    /// Binds or unbinds each slot of `binds`, below the runtime's slots.
    fn bind(&mut self, binds: Vec<(u8, u64, bool)>) {
        for (table, index, bound) in binds.into_iter().filter(|b| b.1 < BUFFER_SLOTS) {
            match bound {
                true => self.buffers.insert((table, index)),
                false => self.buffers.remove(&(table, index)),
            };
        }
    }
}

/// Why the Vulkan platform refuses a command (the module's docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// A command after `endEncoding`.
    Ended,
    /// A dispatch, a draw or an execution with no pipeline state set.
    NoPipeline,
    /// A buffer offset set at a slot no buffer is bound at.
    NoBuffer,
    /// An index, a count, a base, a length or a size past rt's 32 bits.
    Wide,
    /// A value no Metal enumeration has, or a usage with a bit past sample.
    Value,
    /// A list of another length than its range.
    List,
    /// An index past the runtime's slots; a list's entries before it bind.
    Slot,
    /// What rt has not built, or keeps none of.
    Unbuilt,
    /// An execution of an indirect command buffer in a compute encoder.
    ComputeExecution,
    /// An imageblock whose sides are not powers of two, or of more than 1024 cells.
    Imageblock,
    /// A nil indirect buffer, or a nil resource in a concurrent encoder's `useResources:`.
    Nil,
    /// Indirect arguments, indices, factors or a range off their buffer's rule.
    Buffer,
    /// A visibility result mode or a store action its pass does not take.
    Pass,
}

/// What a command changes of what its encoder keeps.
#[derive(Debug, Default)]
pub(super) struct Kept {
    /// It is `endEncoding`.
    ended: bool,
    /// The pipeline state it sets, some or nil.
    pipeline: Option<bool>,
    /// The buffer slots it binds or unbinds: table, index, and whether it binds.
    binds: Vec<(u8, u64, bool)>,
    /// The visibility result offset it takes.
    taken: Option<u64>,
}

impl Kept {
    /// A command that sets a pipeline state, or nil.
    fn pipeline(set: bool) -> Kept {
        Kept {
            pipeline: Some(set),
            ..Kept::default()
        }
    }

    /// A command that binds each slot of `range` of `table` to a buffer where `bound` says so,
    /// and unbinds it otherwise.
    fn binds(table: u8, range: NsRange, bound: impl IntoIterator<Item = bool>) -> Kept {
        let mut at = Some(range.location);
        let mut binds = Vec::new();
        for bound in bound {
            let Some(index) = at else {
                break;
            };
            binds.push((table, index, bound));
            at = index.checked_add(1);
        }
        Kept {
            binds,
            ..Kept::default()
        }
    }
}

/// Runs `f` on what `encoder` keeps. An encoder whose model is not one, which the fake makes
/// none of, keeps a new one for the call.
pub(super) fn with_encoder<K: Kind, T>(
    encoder: &Fk<K>,
    f: impl FnOnce(&mut EncoderModel) -> T,
) -> T {
    let mut state = encoder.state();
    match &mut state.model {
        Model::ComputeEncoder(m) | Model::RenderEncoder(m) | Model::BlitEncoder(m) => f(m),
        _ => f(&mut EncoderModel::default()),
    }
}

/// The answer to a command of `encoder` the script answered `encoded`, of which the platform's
/// refusal is `refusal`: refused where either refuses it, else recorded, what it changes `kept`;
/// an `endEncoding` ends the encoder whatever it answers.
pub(super) fn answered<K: Kind>(
    encoder: &Fk<K>,
    refusal: Option<Refusal>,
    kept: Kept,
    encoded: Encoded,
) -> Encoded {
    let recorded = encoded.recorded() && refusal.is_none();
    let partly = encoded.recorded() && refusal == Some(Refusal::Slot);
    with_encoder(encoder, |m| {
        m.ended |= kept.ended;
        if recorded {
            m.keep(kept);
        } else if partly {
            m.bind(kept.binds);
        }
    });
    match recorded {
        true => Encoded::RECORDED,
        false => Encoded::REFUSED,
    }
}

/// Whether `value` is past rt's 32 bits.
fn wide(value: u64) -> bool {
    u32::try_from(value).is_err()
}

/// [`Refusal::Wide`] where any of `values` is past rt's 32 bits.
fn any_wide(values: &[u64]) -> Option<Refusal> {
    values.iter().any(|&v| wide(v)).then_some(Refusal::Wide)
}

/// [`Refusal::Wide`] where a side of `size` is past rt's 32 bits.
fn wide_size(size: MtlSize) -> Option<Refusal> {
    any_wide(&[size.width, size.height, size.depth])
}

/// [`Refusal::Value`] where the Metal enumeration `T` has no value `raw`.
fn named<T: TryFrom<u32>>(raw: u64) -> Option<Refusal> {
    let value = u32::try_from(raw)
        .ok()
        .and_then(|raw| T::try_from(raw).ok());
    value.is_none().then_some(Refusal::Value)
}

/// [`Refusal::Wide`] or [`Refusal::Slot`] for a single bind at `index` of `slots`.
fn slot(index: u64, slots: u64) -> Option<Refusal> {
    match index {
        i if wide(i) => Some(Refusal::Wide),
        i if i >= slots => Some(Refusal::Slot),
        _ => None,
    }
}

/// The refusal of a list bound at `range` of `slots`, each of its lists of `lengths`: another
/// length than the range's, or a range past 32 bits, binds nothing; a range past the slots binds
/// the entries before them.
fn list(range: NsRange, lengths: &[usize], slots: u64) -> Option<Refusal> {
    if (lengths.iter()).any(|&n| u64::try_from(n).ok() != Some(range.length)) {
        return Some(Refusal::List);
    }
    let end = range.location.checked_add(range.length);
    match end {
        Some(end) if !wide(end) => (range.length > 0 && end > slots).then_some(Refusal::Slot),
        _ => Some(Refusal::Wide),
    }
}

/// [`Refusal::Value`] for a resource usage with a bit past sample (4).
fn usage(usage: u64) -> Option<Refusal> {
    (usage & !7 != 0).then_some(Refusal::Value)
}

/// [`Refusal::Unbuilt`] where a setting rt keeps none of is not at Metal's default.
fn unbuilt_unless(at_default: bool) -> Option<Refusal> {
    (!at_default).then_some(Refusal::Unbuilt)
}

/// Whether rt takes a viewport's fields: each finite but the x origin, which rt reads as 0 where
/// it is NaN, and the width with it.
fn finite(v: &MtlViewport) -> bool {
    let nan = v.origin_x.is_nan();
    let (x, width) = if nan {
        (0.0, 0.0)
    } else {
        (v.origin_x, v.width)
    };
    [x, v.origin_y, width, v.height, v.znear, v.zfar]
        .iter()
        .all(|f| f.is_finite())
}

/// [`Refusal::Unbuilt`] for none or more than 16 viewports or scissor rectangles.
fn viewports(count: usize) -> Option<Refusal> {
    (count == 0 || count > MAX_VIEWPORTS).then_some(Refusal::Unbuilt)
}

/// A buffer's length.
fn length_of(buffer: &Fk<kind::Buffer>) -> u64 {
    match &buffer.state().model {
        Model::Buffer(m) => m.length,
        _ => 0,
    }
}

/// A buffer's length, of any handle to it.
fn any_length(buffer: &AnyHandle) -> u64 {
    match &buffer.obj().state().model {
        Model::Buffer(m) => m.length,
        _ => 0,
    }
}

/// What the buffers a command names hold, which its refusals read: its index buffer's length, its
/// indirect arguments' or range's buffer's length, its indirect command buffer's commands, and its
/// tessellation factor buffer's address.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Lengths {
    index: u64,
    indirect: u64,
    commands: u64,
    factors: u64,
}

impl Lengths {
    /// What the compute command `cmd` names.
    pub(super) fn compute(cmd: &ComputeCmd<'_, FakePlatform>) -> Lengths {
        match cmd {
            ComputeCmd::DispatchThreadgroupsIndirect {
                indirect_buffer: Some(buffer),
                ..
            } => Lengths {
                indirect: length_of(buffer),
                ..Lengths::default()
            },
            _ => Lengths::default(),
        }
    }

    /// What the render command `cmd` names.
    pub(super) fn render(cmd: &RenderCmd<'_, FakePlatform>) -> Lengths {
        let indirect = |buffer| Lengths {
            indirect: length_of(buffer),
            ..Lengths::default()
        };
        match *cmd {
            RenderCmd::DrawIndexedPrimitives { index_buffer, .. }
            | RenderCmd::DrawIndexedPrimitivesInstances { index_buffer, .. }
            | RenderCmd::DrawIndexedPrimitivesBase { index_buffer, .. } => Lengths {
                index: length_of(index_buffer),
                ..Lengths::default()
            },
            RenderCmd::DrawIndexedPrimitivesIndirect {
                index_buffer,
                indirect_buffer,
                ..
            } => Lengths {
                index: length_of(index_buffer),
                ..indirect(indirect_buffer)
            },
            RenderCmd::DrawPrimitivesIndirect {
                indirect_buffer, ..
            }
            | RenderCmd::DrawPatchesIndirect {
                indirect_buffer, ..
            }
            | RenderCmd::DrawIndexedPatchesIndirect {
                indirect_buffer, ..
            } => indirect(indirect_buffer),
            RenderCmd::ExecuteCommandsIndirect {
                indirect_range_buffer,
                ..
            } => indirect(indirect_range_buffer),
            RenderCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer,
                ..
            } => Lengths {
                commands: indirect_command_buffer.with_model(|m: &IcbModel| m.size),
                ..Lengths::default()
            },
            RenderCmd::SetTessellationFactorBuffer {
                buffer: Some(buffer),
                ..
            } => Lengths {
                factors: match &buffer.state().model {
                    Model::Buffer(m) => m.gpu_address,
                    _ => 0,
                },
                ..Lengths::default()
            },
            _ => Lengths::default(),
        }
    }
}

/// [`Refusal::Buffer`] for indirect arguments of `bytes` at `offset` of a buffer of `length`: an
/// offset not a multiple of 4, or without the bytes after it.
fn arguments(offset: u64, bytes: u64, length: u64) -> Option<Refusal> {
    let past = offset.checked_add(bytes).is_none_or(|end| end > length);
    (!offset.is_multiple_of(4) || past).then_some(Refusal::Buffer)
}

/// [`Refusal::Buffer`] for `count` indices of `MTLIndexType` `index_type` at `offset` of a buffer
/// of `length`: an offset not a multiple of the index size, or indices past the buffer.
fn indices(index_type: u64, offset: u64, count: u64, length: u64) -> Option<Refusal> {
    let size = if index_type == 0 { 2 } else { 4 };
    let end = count
        .checked_mul(size)
        .and_then(|bytes| offset.checked_add(bytes));
    let past = end.is_none_or(|end| end > length);
    (!offset.is_multiple_of(size) || past).then_some(Refusal::Buffer)
}

/// [`Refusal::Buffer`] for a patch index buffer at `offset` not a multiple of 4.
fn patch_indices<T>(buffer: Option<T>, offset: u64) -> Option<Refusal> {
    (buffer.is_some() && !offset.is_multiple_of(4)).then_some(Refusal::Buffer)
}

/// [`Refusal::Pass`] for a store action `action` set for the attachment `at` of the pass of an
/// encoder that keeps `m`, which its rendering could not have begun with (the module's docs); an
/// attachment the pass does not name takes any.
fn store(m: &EncoderModel, action: u64, at: u64) -> Option<Refusal> {
    let resolves = *m.attachments.get(&at)?;
    match action {
        5 => Some(Refusal::Pass),
        2 | 3 => (!resolves).then_some(Refusal::Pass),
        0 | 1 => resolves.then_some(Refusal::Pass),
        _ => None,
    }
}

/// [`Refusal::Pass`] for a visibility result mode `mode` at `offset` in the pass of an encoder that
/// keeps `m` (the module's docs).
fn visibility(m: &EncoderModel, mode: u64, offset: u64) -> Option<Refusal> {
    if mode == 0 {
        return None;
    }
    let Some(length) = m.visibility else {
        return Some(Refusal::Pass);
    };
    let past = offset.checked_add(8).is_none_or(|end| end > length);
    let taken = m.taken.contains(&offset);
    (!offset.is_multiple_of(8) || past || taken).then_some(Refusal::Pass)
}

/// Whether `index` of `table` holds no buffer.
fn no_buffer(m: &EncoderModel, table: u8, index: u64) -> Option<Refusal> {
    (!m.buffers.contains(&(table, index))).then_some(Refusal::NoBuffer)
}

/// The platform's refusal of the compute command `cmd` of an encoder that keeps `m`, if any.
pub(super) fn compute_refusal(
    m: &EncoderModel,
    cmd: &ComputeCmd<'_, FakePlatform>,
    lengths: Lengths,
) -> Option<Refusal> {
    if m.ended {
        return Some(Refusal::Ended);
    }
    let pipeline = (!m.pipeline).then_some(Refusal::NoPipeline);
    match *cmd {
        ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid: grid,
            threads_per_threadgroup: threads,
        }
        | ComputeCmd::DispatchThreads {
            threads_per_grid: grid,
            threads_per_threadgroup: threads,
        } => pipeline.or(wide_size(grid)).or(wide_size(threads)),
        ComputeCmd::DispatchThreadgroupsIndirect {
            indirect_buffer,
            indirect_buffer_offset,
            threads_per_threadgroup,
        } => (indirect_buffer.is_none().then_some(Refusal::Nil))
            .or(pipeline)
            .or(wide_size(threads_per_threadgroup))
            .or(arguments(indirect_buffer_offset, 12, lengths.indirect)),
        ComputeCmd::DispatchThreadsIndirect { .. }
        | ComputeCmd::EncodeStartDoWhile
        | ComputeCmd::EncodeStartElse
        | ComputeCmd::EncodeStartIf { .. }
        | ComputeCmd::EncodeStartWhile { .. }
        | ComputeCmd::SetStageInRegionIndirect { .. } => Some(Refusal::Unbuilt),
        ComputeCmd::ExecuteCommandsIndirect { .. } | ComputeCmd::ExecuteCommandsInBuffer { .. } => {
            Some(Refusal::ComputeExecution)
        }
        ComputeCmd::SetBufferOffset { index, .. }
        | ComputeCmd::SetBufferOffsetAttributeStride { index, .. } => {
            slot(index, BUFFER_SLOTS).or(no_buffer(m, VERTEX, index))
        }
        ComputeCmd::SetBuffersAttributeStrides {
            buffers,
            offsets,
            strides,
            range,
        } => list(
            range,
            &[buffers.len(), offsets.len(), strides.len()],
            BUFFER_SLOTS,
        ),
        ComputeCmd::SetBuffers {
            buffers,
            offsets,
            range,
        } => list(range, &[buffers.len(), offsets.len()], BUFFER_SLOTS),
        ComputeCmd::SetSamplerStatesLodClamps {
            samplers,
            lod_min_clamps,
            lod_max_clamps,
            range,
        } => {
            let lengths = [samplers.len(), lod_min_clamps.len(), lod_max_clamps.len()];
            list(range, &lengths, SAMPLER_SLOTS)
        }
        ComputeCmd::SetSamplerStates { samplers, range } => {
            list(range, &[samplers.len()], SAMPLER_SLOTS)
        }
        ComputeCmd::SetStageInRegion { region } => {
            let o = region.origin;
            any_wide(&[o.x, o.y, o.z]).or(wide_size(region.size))
        }
        ComputeCmd::SetTexture { index, .. } => slot(index, TEXTURE_SLOTS),
        ComputeCmd::SetTextures { textures, range } => {
            list(range, &[textures.len()], TEXTURE_SLOTS)
        }
        ComputeCmd::SetImageblockWidth { width, height } => any_wide(&[width, height]).or({
            let cells = width.saturating_mul(height);
            let sides = width.is_power_of_two() && height.is_power_of_two();
            (!sides || cells > IMAGEBLOCK_CELLS).then_some(Refusal::Imageblock)
        }),
        ComputeCmd::SetThreadgroupMemoryLength { length, index } => {
            any_wide(&[length]).or(slot(index, BUFFER_SLOTS))
        }
        ComputeCmd::SetVisibleFunctionTable { buffer_index, .. } => {
            slot(buffer_index, BUFFER_SLOTS)
        }
        ComputeCmd::SetVisibleFunctionTables {
            function_tables,
            range,
        } => list(range, &[function_tables.len()], BUFFER_SLOTS),
        ComputeCmd::UseResources {
            resources,
            usage: used,
        } => usage(used).or({
            let nil = m.concurrent && resources.iter().any(Option::is_none);
            nil.then_some(Refusal::Nil)
        }),
        ComputeCmd::EndEncoding
        | ComputeCmd::BarrierAfterQueueStages { .. }
        | ComputeCmd::CompressedTextureReinterpretationFlush
        | ComputeCmd::MemoryBarrierWithResources { .. }
        | ComputeCmd::MemoryBarrierWithScope { .. }
        | ComputeCmd::SetComputePipelineState { .. }
        | ComputeCmd::UpdateFence { .. }
        | ComputeCmd::WaitForFence { .. }
        | ComputeCmd::UseHeaps { .. } => None,
    }
}

/// What the compute command `cmd`, recorded, changes of what its encoder keeps.
pub(super) fn compute_kept(cmd: &ComputeCmd<'_, FakePlatform>) -> Kept {
    match cmd {
        ComputeCmd::EndEncoding => Kept {
            ended: true,
            ..Kept::default()
        },
        ComputeCmd::SetComputePipelineState { state } => Kept::pipeline(state.is_some()),
        ComputeCmd::SetBuffers { buffers, range, .. }
        | ComputeCmd::SetBuffersAttributeStrides { buffers, range, .. } => {
            Kept::binds(VERTEX, *range, buffers.iter().map(Option::is_some))
        }
        ComputeCmd::SetVisibleFunctionTable {
            function_table,
            buffer_index,
        } => Kept::binds(
            VERTEX,
            NsRange::new(*buffer_index, 1),
            [function_table.is_some()],
        ),
        ComputeCmd::SetVisibleFunctionTables {
            function_tables,
            range,
        } => Kept::binds(VERTEX, *range, function_tables.iter().map(Option::is_some)),
        _ => Kept::default(),
    }
}

/// The platform's refusal of the render command `cmd` of an encoder that keeps `m`, if any.
pub(super) fn render_refusal(
    m: &EncoderModel,
    cmd: &RenderCmd<'_, FakePlatform>,
    lengths: Lengths,
) -> Option<Refusal> {
    if m.ended {
        return Some(Refusal::Ended);
    }
    let pipeline = (!m.pipeline).then_some(Refusal::NoPipeline);
    let primitive = named::<PrimitiveType>;
    match *cmd {
        RenderCmd::DrawPrimitives {
            primitive_type,
            vertex_start,
            vertex_count,
        } => pipeline
            .or(any_wide(&[vertex_start, vertex_count]))
            .or(primitive(primitive_type)),
        RenderCmd::DrawPrimitivesInstances {
            primitive_type,
            vertex_start,
            vertex_count,
            instance_count,
        } => pipeline
            .or(any_wide(&[vertex_start, vertex_count, instance_count]))
            .or(primitive(primitive_type)),
        RenderCmd::DrawPrimitivesBase {
            primitive_type,
            vertex_start,
            vertex_count,
            instance_count,
            base_instance,
        } => pipeline
            .or(any_wide(&[
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            ]))
            .or(primitive(primitive_type)),
        RenderCmd::DrawIndexedPrimitives {
            primitive_type,
            index_count,
            index_type,
            index_buffer_offset: offset,
            ..
        } => pipeline
            .or(any_wide(&[index_count]))
            .or(primitive(primitive_type))
            .or(named::<IndexType>(index_type))
            .or(indices(index_type, offset, index_count, lengths.index)),
        RenderCmd::DrawIndexedPrimitivesInstances {
            primitive_type,
            index_count,
            index_type,
            index_buffer_offset: offset,
            instance_count,
            ..
        } => pipeline
            .or(any_wide(&[index_count, instance_count]))
            .or(primitive(primitive_type))
            .or(named::<IndexType>(index_type))
            .or(indices(index_type, offset, index_count, lengths.index)),
        RenderCmd::DrawIndexedPrimitivesBase {
            primitive_type,
            index_count,
            index_type,
            instance_count,
            base_vertex,
            base_instance,
            index_buffer_offset: offset,
            ..
        } => pipeline
            .or(any_wide(&[index_count, instance_count, base_instance]))
            .or(i32::try_from(base_vertex).is_err().then_some(Refusal::Wide))
            .or(primitive(primitive_type))
            .or(named::<IndexType>(index_type))
            .or(indices(index_type, offset, index_count, lengths.index)),
        RenderCmd::DrawPrimitivesIndirect {
            primitive_type,
            indirect_buffer_offset: offset,
            ..
        } => pipeline
            .or(primitive(primitive_type))
            .or(arguments(offset, 16, lengths.indirect)),
        RenderCmd::DrawIndexedPrimitivesIndirect {
            primitive_type,
            index_type,
            index_buffer_offset,
            indirect_buffer_offset,
            ..
        } => pipeline
            .or(primitive(primitive_type))
            .or(named::<IndexType>(index_type))
            .or(indices(index_type, index_buffer_offset, 1, lengths.index))
            .or(arguments(indirect_buffer_offset, 20, lengths.indirect)),
        RenderCmd::DrawPatches {
            number_of_patch_control_points: points,
            patch_start: start,
            patch_count: count,
            patch_index_buffer: patches,
            patch_index_buffer_offset: offset,
            instance_count: instances,
            base_instance: base,
        }
        | RenderCmd::DrawIndexedPatches {
            number_of_patch_control_points: points,
            patch_start: start,
            patch_count: count,
            patch_index_buffer: patches,
            patch_index_buffer_offset: offset,
            instance_count: instances,
            base_instance: base,
            ..
        } => pipeline
            .or(any_wide(&[points, start, count, instances, base]))
            .or(patch_indices(patches, offset)),
        RenderCmd::DrawPatchesIndirect {
            number_of_patch_control_points: points,
            patch_index_buffer: patches,
            patch_index_buffer_offset: offset,
            indirect_buffer_offset,
            ..
        }
        | RenderCmd::DrawIndexedPatchesIndirect {
            number_of_patch_control_points: points,
            patch_index_buffer: patches,
            patch_index_buffer_offset: offset,
            indirect_buffer_offset,
            ..
        } => pipeline
            .or(any_wide(&[points]))
            .or(patch_indices(patches, offset))
            .or(arguments(indirect_buffer_offset, 16, lengths.indirect)),
        RenderCmd::ExecuteCommandsIndirect {
            indirect_buffer_offset: offset,
            ..
        } => pipeline.or(arguments(offset, 8, lengths.indirect)),
        RenderCmd::ExecuteCommandsInBuffer {
            execution_range: range,
            ..
        } => pipeline.or({
            let end = range.location.saturating_add(range.length);
            (any_wide(&[range.location, end]))
                .or((end > lengths.commands).then_some(Refusal::Buffer))
        }),
        RenderCmd::DrawMeshThreadgroups { .. }
        | RenderCmd::DrawMeshThreadgroupsIndirect { .. }
        | RenderCmd::DrawMeshThreads { .. }
        | RenderCmd::DispatchThreadsPerTile { .. }
        | RenderCmd::DispatchThreadsPerTileInRegion { .. }
        | RenderCmd::DispatchThreadsPerTileInRegionIndex { .. }
        | RenderCmd::SetPointSize { .. }
        | RenderCmd::SetProvokingVertexMode { .. }
        | RenderCmd::SetVertexAmplificationMode { .. }
        | RenderCmd::SetDepthCleared
        | RenderCmd::SetStencilCleared => Some(Refusal::Unbuilt),
        RenderCmd::SetColorResolveTexture { texture, .. }
        | RenderCmd::SetDepthResolveTexture { texture, .. }
        | RenderCmd::SetStencilResolveTexture { texture, .. } => unbuilt_unless(texture.is_none()),
        RenderCmd::SetLineWidth { line_width } => unbuilt_unless(line_width == 1.0),
        RenderCmd::SetPrimitiveRestartEnabled { enabled, .. }
        | RenderCmd::SetViewportTransformEnabled { enabled } => unbuilt_unless(enabled),
        RenderCmd::SetVertexAmplificationCount { view_mappings } => {
            unbuilt_unless(view_mappings.len() <= 1)
        }
        RenderCmd::SetVisibilityResultMode { mode, offset } => (mode > 2)
            .then_some(Refusal::Value)
            .or(visibility(m, mode, offset)),
        RenderCmd::UseResources { usage: used, .. }
        | RenderCmd::UseResourcesStages { usage: used, .. } => usage(used),
        RenderCmd::SetColorStoreAction {
            store_action,
            color_attachment_index: at,
        } => (store_action > 5)
            .then_some(Refusal::Value)
            .or(store(m, store_action, at)),
        RenderCmd::SetDepthStoreAction { store_action } => (store_action > 5)
            .then_some(Refusal::Value)
            .or(store(m, store_action, DEPTH)),
        RenderCmd::SetStencilStoreAction { store_action } => (store_action > 5)
            .then_some(Refusal::Value)
            .or(store(m, store_action, STENCIL)),
        RenderCmd::SetTessellationFactorBuffer {
            buffer: Some(_),
            offset,
            ..
        } => {
            let at = lengths.factors.wrapping_add(offset);
            (!at.is_multiple_of(2)).then_some(Refusal::Buffer)
        }
        RenderCmd::SetCullMode { cull_mode } => named::<CullMode>(cull_mode),
        RenderCmd::SetFrontFacingWinding {
            front_facing_winding,
        } => named::<Winding>(front_facing_winding),
        RenderCmd::SetTriangleFillMode { fill_mode } => named::<TriangleFillMode>(fill_mode),
        RenderCmd::SetDepthClipModeSpi { mode } => named::<DepthClipMode>(mode),
        RenderCmd::SetScissorRects { scissor_rects } => viewports(scissor_rects.len()),
        RenderCmd::SetViewport { viewport } => unbuilt_unless(finite(&viewport)),
        RenderCmd::SetViewports { viewports: all } => {
            viewports(all.len()).or(unbuilt_unless(all.iter().all(finite)))
        }
        RenderCmd::SetVertexBuffer { index, .. } | RenderCmd::SetFragmentBuffer { index, .. } => {
            slot(index, BUFFER_SLOTS)
        }
        RenderCmd::SetBufferOffset {
            stage: RenderStage::Vertex,
            index,
            ..
        }
        | RenderCmd::SetVertexBufferOffsetAttributeStride { index, .. } => {
            slot(index, BUFFER_SLOTS).or(no_buffer(m, VERTEX, index))
        }
        RenderCmd::SetBufferOffset {
            stage: RenderStage::Fragment,
            index,
            ..
        } => slot(index, BUFFER_SLOTS).or(no_buffer(m, FRAGMENT, index)),
        RenderCmd::SetBuffers {
            stage: RenderStage::Vertex | RenderStage::Fragment,
            buffers,
            offsets,
            range,
        } => list(range, &[buffers.len(), offsets.len()], BUFFER_SLOTS),
        RenderCmd::SetVertexBuffersAttributeStrides {
            buffers,
            offsets,
            strides,
            range,
        } => list(
            range,
            &[buffers.len(), offsets.len(), strides.len()],
            BUFFER_SLOTS,
        ),
        RenderCmd::SetFragmentTexture { index, .. } => slot(index, TEXTURE_SLOTS),
        RenderCmd::SetTextures {
            stage: RenderStage::Vertex | RenderStage::Fragment,
            textures,
            range,
        } => list(range, &[textures.len()], TEXTURE_SLOTS),
        RenderCmd::SetSamplerStates {
            stage: RenderStage::Vertex | RenderStage::Fragment,
            samplers,
            range,
        } => list(range, &[samplers.len()], SAMPLER_SLOTS),
        RenderCmd::SetSamplerStatesLodClamps {
            stage: RenderStage::Vertex | RenderStage::Fragment,
            samplers,
            lod_min_clamps,
            lod_max_clamps,
            range,
        } => {
            let lengths = [samplers.len(), lod_min_clamps.len(), lod_max_clamps.len()];
            list(range, &lengths, SAMPLER_SLOTS)
        }
        _ => None,
    }
}

/// What the render command `cmd`, recorded, changes of what its encoder keeps.
pub(super) fn render_kept(cmd: &RenderCmd<'_, FakePlatform>) -> Kept {
    let one = |index: u64| NsRange::new(index, 1);
    match cmd {
        RenderCmd::EndEncoding => Kept {
            ended: true,
            ..Kept::default()
        },
        RenderCmd::SetRenderPipelineState { pipeline_state } => {
            Kept::pipeline(pipeline_state.is_some())
        }
        RenderCmd::SetVisibilityResultMode { mode, offset } if *mode != 0 => Kept {
            taken: Some(*offset),
            ..Kept::default()
        },
        RenderCmd::SetVertexBuffer { buffer, index, .. } => {
            Kept::binds(VERTEX, one(*index), [buffer.is_some()])
        }
        RenderCmd::SetFragmentBuffer { buffer, index, .. } => {
            Kept::binds(FRAGMENT, one(*index), [buffer.is_some()])
        }
        RenderCmd::SetBuffers {
            stage: RenderStage::Vertex,
            buffers,
            range,
            ..
        }
        | RenderCmd::SetVertexBuffersAttributeStrides { buffers, range, .. } => {
            Kept::binds(VERTEX, *range, buffers.iter().map(Option::is_some))
        }
        RenderCmd::SetBuffers {
            stage: RenderStage::Fragment,
            buffers,
            range,
            ..
        } => Kept::binds(FRAGMENT, *range, buffers.iter().map(Option::is_some)),
        _ => Kept::default(),
    }
}
