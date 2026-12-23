//! Fake: what a render or a compute encoder keeps ([`EncoderModel`]), and the commands of it the
//! fake refuses, recording nothing, as the rt platform does: every command after `endEncoding`,
//! `endEncoding` again among them, and a draw or a dispatch with no pipeline state set, or with
//! nil set since. `endEncoding` ends the encoder whatever it answers.
//!
//! What else the rt platform refuses (an index past its slots, a value Metal has none of, what rt
//! has not built) the fake records. The decoder goes on after a guest's render or compute command
//! whatever the answer (`Encoded::go_on`), and the host's own commands ask for none of it: a test
//! of a refusal of theirs scripts it ([`Step::Nil`]). A test of what rt refuses runs on rt.
//!
//! [`Step::Nil`]: crate::core::testkit::Step::Nil

use super::super::objects::{Fk, Kind, Model};
use super::super::platform::FakePlatform;
use crate::core::platform::compute::ComputeCmd;
use crate::core::platform::render::RenderCmd;
use crate::core::platform::{Encoded, ObjId};
use crate::core::testkit::script::Step;

/// What a fake encoder keeps (the module's docs).
#[derive(Debug, Default)]
pub struct EncoderModel {
    /// The command buffer that made it.
    pub made_by: ObjId,
    /// Whether `endEncoding` ended it.
    pub ended: bool,
    /// Whether a pipeline state is set: none before one is, or once nil is.
    pub pipeline: bool,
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
}

/// What a command is to what its encoder keeps.
#[derive(Clone, Copy)]
pub(super) enum Sent {
    /// `endEncoding`.
    End,
    /// A pipeline state set, some or nil.
    Pipeline(bool),
    /// A draw or a dispatch.
    Run,
    /// Any other.
    Other,
}

impl Sent {
    /// What the compute command `cmd` is.
    pub(super) fn compute(cmd: &ComputeCmd<'_, FakePlatform>) -> Sent {
        match cmd {
            ComputeCmd::EndEncoding => Sent::End,
            ComputeCmd::SetComputePipelineState { state } => Sent::Pipeline(state.is_some()),
            ComputeCmd::DispatchThreadgroups { .. }
            | ComputeCmd::DispatchThreadgroupsIndirect { .. }
            | ComputeCmd::DispatchThreads { .. } => Sent::Run,
            _ => Sent::Other,
        }
    }

    /// What the render command `cmd` is. An execution of an indirect command buffer is no draw
    /// here: its commands may set pipeline states of their own.
    pub(super) fn render(cmd: &RenderCmd<'_, FakePlatform>) -> Sent {
        match cmd {
            RenderCmd::EndEncoding => Sent::End,
            RenderCmd::SetRenderPipelineState { pipeline_state } => {
                Sent::Pipeline(pipeline_state.is_some())
            }
            RenderCmd::Draw(_)
            | RenderCmd::DrawPrimitivesIndirect { .. }
            | RenderCmd::DrawIndexedPrimitivesIndirect { .. }
            | RenderCmd::DrawPatches { .. }
            | RenderCmd::DrawPatchesIndirect { .. }
            | RenderCmd::DrawIndexedPatches { .. }
            | RenderCmd::DrawIndexedPatchesIndirect { .. }
            | RenderCmd::DrawMeshThreadgroups { .. }
            | RenderCmd::DrawMeshThreadgroupsIndirect { .. }
            | RenderCmd::DrawMeshThreads { .. } => Sent::Run,
            _ => Sent::Other,
        }
    }

    /// Whether `encoder` refuses it (the module's docs).
    pub(super) fn refused_by<K: Kind>(self, encoder: &Fk<K>) -> bool {
        with_encoder(encoder, |m| {
            m.ended || (matches!(self, Sent::Run) && !m.pipeline)
        })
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

/// The answer a script's `step` gives a command: refused where it is nil, an [`Encoded`] it holds,
/// else recorded.
pub(super) fn scripted(step: &Step) -> Encoded {
    let nil = step.is_nil().then_some(Encoded::REFUSED);
    nil.or_else(|| step.get()).unwrap_or(Encoded::RECORDED)
}

/// The answer to the command `sent` of `encoder`, which the script answered `encoded` and the
/// encoder refuses where `refused` says so: refused where the encoder refuses it, else as the
/// script answered it, a pipeline state it sets kept where it is recorded.
pub(super) fn answered<K: Kind>(
    encoder: &Fk<K>,
    sent: Sent,
    refused: bool,
    encoded: Encoded,
) -> Encoded {
    let recorded = encoded.recorded() && !refused;
    with_encoder(encoder, |m| match sent {
        Sent::End => m.ended = true,
        Sent::Pipeline(set) if recorded => m.pipeline = set,
        _ => {}
    });
    match refused {
        true => Encoded::REFUSED,
        false => encoded,
    }
}
