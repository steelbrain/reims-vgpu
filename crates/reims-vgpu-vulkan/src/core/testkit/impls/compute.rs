//! Fake: the `platform/compute.rs` traits over the fake models (architecture 13.2).
//!
//! Every compute command is ordered: each logs its selector and arguments (`fake::calllog`) and
//! consults the script (`fake::script`); see `fake::impls` for the outcome channels.

use super::super::calllog::Arg;
use super::super::objects::{Fk, Model, kind};
use super::super::platform::FakePlatform;
use super::super::stand_in::Change;
use super::encoders::{Lengths, answered, compute_kept, compute_refusal, with_encoder};
use super::res_ids;
use crate::core::platform::compute::*;
use crate::core::platform::stage::{FillEnd, held};
use crate::core::platform::types::NsErrorText;
use crate::core::platform::{Encoded, Platform};
use crate::core::raise::{OnFault, RaiseResult};
use crate::core::testkit::script::{Policy, Step};

/// The description of the error a dispatch its stage's fill skipped fails its buffer with.
const SKIPPED: &str = "a dispatch of it was skipped: its stage's fill failed or breached";

impl Fk<kind::ComputeEncoder> {
    /// A compute command: logged, with the script's death or raise answered as [`Fk::act`]
    /// answers them; refused, recording nothing, where the script answers nil for it
    /// ([`Step::Nil`], the platform's refusal of the command), else recorded.
    fn compute_act(
        &self,
        policy: Policy,
        sel: &'static str,
        args: Vec<Arg>,
    ) -> RaiseResult<Encoded> {
        let step = self.call(sel, args);
        step.throws(policy, sel)?;
        Ok(if step.is_nil() {
            Encoded::REFUSED
        } else {
            Encoded::RECORDED
        })
    }

    /// A dispatch, logged: the script's outcome, as [`Self::compute_act`]'s. One refused for a
    /// stage ([`Step::Stage`]) waits for the stage's fill and is made once more after the fill
    /// filled the store, as the rt platform's dispatch ([`held`]); otherwise it is answered as
    /// refused, encoding nothing
    /// ([`FakeStages::refused`](crate::core::testkit::stages::FakeStages::refused)), and after a
    /// fill that failed or breached its command buffer fails, as the rt platform's
    /// ([`Self::fail_its_command_buffer`]). One the platform refuses by what the encoder keeps
    /// (`refused`, [`super::encoders`]) waits for no fill, as the rt platform's.
    fn dispatch(&self, sel: &'static str, args: Vec<Arg>, refused: bool) -> RaiseResult<Encoded> {
        let stage = match self.call(sel, args) {
            Step::Stage(stage) if !refused => stage,
            step => {
                step.throws(Policy::Caught, sel)?;
                return Ok(if step.is_nil() {
                    Encoded::REFUSED
                } else {
                    Encoded::RECORDED
                });
            }
        };
        let stages = self.world().stages();
        let mut refusal = Some(stage);
        let made = held(
            stages.fills(),
            || refusal.take().map_or(Ok(()), Err),
            |&stage| Some(stage),
        );
        if let Err(refused) = made {
            stages.note_refused(sel, refused.error);
            if let Some(FillEnd::Failed | FillEnd::Breached) = refused.fill {
                self.fail_its_command_buffer();
            }
            return Ok(Encoded::REFUSED);
        }
        Ok(Encoded::RECORDED)
    }

    /// Fails the command buffer that made it with Metal's `MTLCommandBufferErrorInternal` (1),
    /// unless a command failed it before: its completion with no error of its own ends with
    /// that one ([`CommandBufferModel::failed`]).
    ///
    /// [`CommandBufferModel::failed`]: super::super::objects::CommandBufferModel::failed
    /// Keeps what a recorded command changes of its dispatches' stand-ins' bindings, and a
    /// dispatch of a function a stand-in names for its command buffer to run at its completion
    /// ([`super::super::stand_in`]).
    fn stand_in_change(&self, change: Change) {
        let world = self.world();
        let (pending, made_by) = match &mut self.state().model {
            Model::ComputeEncoder(m) => (change.apply(&mut m.stand_in, world), m.made_by),
            _ => return,
        };
        let Some(pending) = pending else {
            return;
        };
        if let Some(cb) = world.find(made_by)
            && let Model::CommandBuffer(m) = &mut cb.obj().state().model
        {
            m.stand_ins.push(pending);
        }
    }

    fn fail_its_command_buffer(&self) {
        let made_by = match &self.state().model {
            Model::ComputeEncoder(m) => m.made_by,
            _ => return,
        };
        let Some(cb) = self.world().find(made_by) else {
            return;
        };
        if let Model::CommandBuffer(m) = &mut cb.obj().state().model
            && m.failed.is_none()
        {
            m.failed = Some(NsErrorText {
                domain: "MTLCommandBufferErrorDomain".into(),
                code: 1,
                description: SKIPPED.into(),
            });
        }
    }
}

impl ComputeEncoder<FakePlatform> for Fk<kind::ComputeEncoder> {
    /// Logged as [`Self::encode`] logs `updateFence:`, with the script's death or raise answered
    /// as [`Fk::act`] answers them; refused, recording nothing, where the script answers nil for
    /// it ([`Step::Nil`], the platform's refusal of the command), else recorded.
    fn update_fence(
        &self,
        on: OnFault,
        fence: &<FakePlatform as Platform>::Fence,
    ) -> RaiseResult<Encoded> {
        let _ = on;
        let cmd = ComputeCmd::UpdateFence { fence };
        let lengths = Lengths::compute(&cmd);
        let (refusal, kept) = (
            with_encoder(self, |m| compute_refusal(m, &cmd, lengths)),
            compute_kept(&cmd),
        );
        let step = self.call("updateFence:", vec![Arg::obj(fence)]);
        step.throws(Policy::Caught, "updateFence:")?;
        let encoded = if step.is_nil() {
            Encoded::REFUSED
        } else {
            Encoded::RECORDED
        };
        Ok(answered(self, refusal, kept, encoded))
    }

    /// Each command is logged, then answered as the script says ([`Self::compute_act`]), and
    /// refused where the Vulkan platform refuses it by what the encoder keeps
    /// ([`super::encoders`]).
    fn encode(&self, on: OnFault, cmd: ComputeCmd<'_, FakePlatform>) -> RaiseResult<Encoded> {
        let change = Change::of(&cmd);
        let lengths = Lengths::compute(&cmd);
        let (refusal, kept) = (
            with_encoder(self, |m| compute_refusal(m, &cmd, lengths)),
            compute_kept(&cmd),
        );
        let sel = cmd.selector();
        let encoded = match cmd {
            ComputeCmd::BarrierAfterQueueStages {
                after_queue_stages,
                before_stages,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::U64(after_queue_stages), Arg::U64(before_stages)],
            ),
            ComputeCmd::DispatchThreadgroups {
                threadgroups_per_grid,
                threads_per_threadgroup,
            } => self.dispatch(
                sel,
                vec![
                    Arg::val(&threadgroups_per_grid),
                    Arg::val(&threads_per_threadgroup),
                ],
                refusal.is_some(),
            ),
            ComputeCmd::DispatchThreadgroupsIndirect {
                indirect_buffer,
                indirect_buffer_offset,
                threads_per_threadgroup,
            } => self.dispatch(
                sel,
                vec![
                    Arg::opt(indirect_buffer),
                    Arg::U64(indirect_buffer_offset),
                    Arg::val(&threads_per_threadgroup),
                ],
                refusal.is_some(),
            ),
            ComputeCmd::DispatchThreads {
                threads_per_grid,
                threads_per_threadgroup,
            } => self.dispatch(
                sel,
                vec![
                    Arg::val(&threads_per_grid),
                    Arg::val(&threads_per_threadgroup),
                ],
                refusal.is_some(),
            ),
            ComputeCmd::DispatchThreadsIndirect {
                indirect_buffer,
                indirect_buffer_offset,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::opt(indirect_buffer), Arg::U64(indirect_buffer_offset)],
            ),
            ComputeCmd::EncodeStartDoWhile => self.compute_act(Policy::Caught, sel, vec![]),
            ComputeCmd::EncodeStartElse => self.compute_act(Policy::Caught, sel, vec![]),
            ComputeCmd::EncodeStartIf {
                buffer,
                offset,
                comparison,
                reference_value,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(buffer),
                    Arg::U64(offset),
                    Arg::U64(comparison),
                    Arg::U32(reference_value),
                ],
            ),
            ComputeCmd::EncodeStartWhile {
                buffer,
                offset,
                comparison,
                reference_value,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::opt(buffer),
                    Arg::U64(offset),
                    Arg::U64(comparison),
                    Arg::U32(reference_value),
                ],
            ),
            ComputeCmd::EndEncoding => self.compute_act(Policy::On(on), sel, vec![]),
            ComputeCmd::ExecuteCommandsIndirect {
                indirect_commandbuffer,
                indirect_range_buffer,
                indirect_buffer_offset,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(indirect_commandbuffer),
                    Arg::obj(indirect_range_buffer),
                    Arg::U64(indirect_buffer_offset),
                ],
            ),
            ComputeCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer,
                execution_range,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::obj(indirect_command_buffer),
                    Arg::val(&execution_range),
                ],
            ),
            ComputeCmd::CompressedTextureReinterpretationFlush => {
                self.compute_act(Policy::Caught, sel, vec![])
            }
            ComputeCmd::MemoryBarrierWithResources { resources } => {
                self.compute_act(Policy::Caught, sel, vec![res_ids(resources)])
            }
            ComputeCmd::MemoryBarrierWithScope { scope } => self.compute_act(
                Policy::Caught,
                "memoryBarrierWithScope:",
                vec![Arg::U64(scope)],
            ),
            ComputeCmd::SetBufferOffset { offset, index } => {
                self.compute_act(Policy::Caught, sel, vec![Arg::U64(offset), Arg::U64(index)])
            }
            ComputeCmd::SetBufferOffsetAttributeStride {
                offset,
                stride,
                index,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::U64(offset), Arg::U64(stride), Arg::U64(index)],
            ),
            ComputeCmd::SetBuffersAttributeStrides {
                buffers,
                offsets,
                strides,
                range,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::objs(buffers),
                    Arg::U64s(offsets.to_vec()),
                    Arg::U64s(strides.to_vec()),
                    Arg::val(&range),
                ],
            ),
            ComputeCmd::SetBuffers {
                buffers,
                offsets,
                range,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::objs(buffers),
                    Arg::U64s(offsets.to_vec()),
                    Arg::val(&range),
                ],
            ),
            ComputeCmd::SetComputePipelineState { state } => {
                self.compute_act(Policy::Caught, sel, vec![Arg::opt(state)])
            }
            ComputeCmd::SetImageblockWidth { width, height } => {
                self.compute_act(Policy::Caught, sel, vec![Arg::U64(width), Arg::U64(height)])
            }
            ComputeCmd::SetSamplerStatesLodClamps {
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![
                    Arg::objs(samplers),
                    Arg::F32s(lod_min_clamps.to_vec()),
                    Arg::F32s(lod_max_clamps.to_vec()),
                    Arg::val(&range),
                ],
            ),
            ComputeCmd::SetSamplerStates { samplers, range } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::objs(samplers), Arg::val(&range)],
            ),
            ComputeCmd::SetStageInRegion { region } => {
                self.compute_act(Policy::Caught, sel, vec![Arg::val(&region)])
            }
            ComputeCmd::SetStageInRegionIndirect {
                indirect_buffer,
                indirect_buffer_offset,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::obj(indirect_buffer), Arg::U64(indirect_buffer_offset)],
            ),
            ComputeCmd::SetTexture { texture, index } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::opt(texture), Arg::U64(index)],
            ),
            ComputeCmd::SetTextures { textures, range } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::objs(textures), Arg::val(&range)],
            ),
            ComputeCmd::SetThreadgroupMemoryLength { length, index } => {
                self.compute_act(Policy::Caught, sel, vec![Arg::U64(length), Arg::U64(index)])
            }
            ComputeCmd::SetVisibleFunctionTable {
                function_table,
                buffer_index,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::opt(function_table), Arg::U64(buffer_index)],
            ),
            ComputeCmd::SetVisibleFunctionTables {
                function_tables,
                range,
            } => self.compute_act(
                Policy::Caught,
                sel,
                vec![Arg::objs(function_tables), Arg::val(&range)],
            ),
            ComputeCmd::UpdateFence { fence } => {
                self.compute_act(Policy::Caught, "updateFence:", vec![Arg::obj(fence)])
            }
            ComputeCmd::UseHeaps { heaps } => {
                self.compute_act(Policy::Caught, sel, vec![Arg::objs(heaps)])
            }
            ComputeCmd::UseResources { resources, usage } => self.compute_act(
                Policy::Caught,
                sel,
                vec![res_ids(resources), Arg::U64(usage)],
            ),
            ComputeCmd::WaitForFence { fence } => {
                self.compute_act(Policy::Caught, "waitForFence:", vec![Arg::obj(fence)])
            }
        }?;
        let encoded = answered(self, refusal, kept, encoded);
        if encoded.recorded()
            && let Some(change) = change
        {
            self.stand_in_change(change);
        }
        Ok(encoded)
    }

    /// NO, as the Vulkan platform answers: it builds no command predication, so none is open
    /// (`rt_platform/compute.rs`).
    fn encode_end_do_while(
        &self,
        buffer: Option<&<FakePlatform as Platform>::Buffer>,
        offset: u64,
        comparison: u64,
        reference_value: u32,
    ) -> RaiseResult<bool> {
        self.thr(
            Policy::Caught,
            "encodeEndDoWhile:offset:comparison:referenceValue:",
            vec![
                Arg::opt(buffer),
                Arg::U64(offset),
                Arg::U64(comparison),
                Arg::U32(reference_value),
            ],
            || false,
        )
    }

    /// NO, as [`Self::encode_end_do_while`].
    fn encode_end_if(&self) -> RaiseResult<bool> {
        self.thr(Policy::Caught, "encodeEndIf", vec![], || false)
    }

    /// NO, as [`Self::encode_end_do_while`].
    fn encode_end_while(&self) -> RaiseResult<bool> {
        self.thr(Policy::Caught, "encodeEndWhile", vec![], || false)
    }
}
