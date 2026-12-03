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

use std::collections::BTreeSet;

use super::super::objects::{Fk, Kind, Model};
use super::super::platform::FakePlatform;
use crate::core::platform::compute::ComputeCmd;
use crate::core::platform::render::RenderCmd;
use crate::core::platform::types::NsRange;
use crate::core::platform::{Encoded, ObjId};

/// A compute encoder's buffer table, and a render encoder's vertex buffer table.
const VERTEX: u8 = 0;
/// A render encoder's fragment buffer table.
const FRAGMENT: u8 = 1;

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
}

impl EncoderModel {
    /// The model of an encoder that the command buffer `made_by` made.
    pub fn made_by(made_by: ObjId) -> EncoderModel {
        EncoderModel {
            made_by,
            ..EncoderModel::default()
        }
    }

    /// Keeps what a recorded command changes.
    fn keep(&mut self, kept: Kept) {
        if let Some(set) = kept.pipeline {
            self.pipeline = set;
        }
        for (table, index, bound) in kept.binds {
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
        Model::ComputeEncoder(m) | Model::RenderEncoder(m) => f(m),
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
    with_encoder(encoder, |m| {
        m.ended |= kept.ended;
        if recorded {
            m.keep(kept);
        }
    });
    match recorded {
        true => Encoded::RECORDED,
        false => Encoded::REFUSED,
    }
}

/// Whether `index` of `table` holds no buffer.
fn no_buffer(m: &EncoderModel, table: u8, index: u64) -> Option<Refusal> {
    (!m.buffers.contains(&(table, index))).then_some(Refusal::NoBuffer)
}

/// The platform's refusal of the compute command `cmd` of an encoder that keeps `m`, if any.
pub(super) fn compute_refusal(
    m: &EncoderModel,
    cmd: &ComputeCmd<'_, FakePlatform>,
) -> Option<Refusal> {
    if m.ended {
        return Some(Refusal::Ended);
    }
    match cmd {
        ComputeCmd::DispatchThreadgroups { .. }
        | ComputeCmd::DispatchThreadgroupsIndirect { .. }
        | ComputeCmd::DispatchThreads { .. } => (!m.pipeline).then_some(Refusal::NoPipeline),
        ComputeCmd::SetBufferOffset { index, .. }
        | ComputeCmd::SetBufferOffsetAttributeStride { index, .. } => no_buffer(m, VERTEX, *index),
        _ => None,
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
) -> Option<Refusal> {
    if m.ended {
        return Some(Refusal::Ended);
    }
    match cmd {
        RenderCmd::DrawPrimitives { .. }
        | RenderCmd::DrawPrimitivesInstances { .. }
        | RenderCmd::DrawPrimitivesBase { .. }
        | RenderCmd::DrawPrimitivesIndirect { .. }
        | RenderCmd::DrawIndexedPrimitives { .. }
        | RenderCmd::DrawIndexedPrimitivesInstances { .. }
        | RenderCmd::DrawIndexedPrimitivesBase { .. }
        | RenderCmd::DrawIndexedPrimitivesIndirect { .. }
        | RenderCmd::DrawPatches { .. }
        | RenderCmd::DrawPatchesIndirect { .. }
        | RenderCmd::DrawIndexedPatches { .. }
        | RenderCmd::DrawIndexedPatchesIndirect { .. }
        | RenderCmd::ExecuteCommandsIndirect { .. }
        | RenderCmd::ExecuteCommandsInBuffer { .. } => (!m.pipeline).then_some(Refusal::NoPipeline),
        RenderCmd::SetVertexBufferOffset { index, .. }
        | RenderCmd::SetVertexBufferOffsetAttributeStride { index, .. } => {
            no_buffer(m, VERTEX, *index)
        }
        RenderCmd::SetFragmentBufferOffset { index, .. } => no_buffer(m, FRAGMENT, *index),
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
        RenderCmd::SetVertexBuffer { buffer, index, .. } => {
            Kept::binds(VERTEX, one(*index), [buffer.is_some()])
        }
        RenderCmd::SetFragmentBuffer { buffer, index, .. } => {
            Kept::binds(FRAGMENT, one(*index), [buffer.is_some()])
        }
        RenderCmd::SetVertexBuffers { buffers, range, .. }
        | RenderCmd::SetVertexBuffersAttributeStrides { buffers, range, .. } => {
            Kept::binds(VERTEX, *range, buffers.iter().map(Option::is_some))
        }
        RenderCmd::SetFragmentBuffers { buffers, range, .. } => {
            Kept::binds(FRAGMENT, *range, buffers.iter().map(Option::is_some))
        }
        _ => Kept::default(),
    }
}
