//! Fake: the `platform/command.rs` traits over the fake models (architecture 13.2).
//!
//! The queue's and command buffer's ordered calls log their selector and arguments
//! (`fake::calllog`) and consult the script (`fake::script`) before the model; `status`, `error`
//! and `device` are free and read the model.

use std::sync::Arc;

use super::super::calllog::Arg;
use super::super::objects::{CommandBufferModel, Fk, Model, completion_read, kind};
use super::super::platform::FakePlatform;
use super::encoders::EncoderModel;
use super::fatal;
use crate::core::platform::command::*;
use crate::core::platform::types::{CommandBufferStatus, NsErrorText};
use crate::core::platform::{EventRef, Platform};
use crate::core::raise::{OnFault, RaiseResult};
use crate::core::testkit::script::Policy;

impl CommandQueue<FakePlatform> for Fk<kind::CommandQueue> {
    fn command_buffer(
        &self,
        on: OnFault,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::CommandBuffer>> {
        self.make(Policy::On(on), "commandBuffer", vec![], |w| {
            Some(w.new_obj::<kind::CommandBuffer>(Model::CommandBuffer(
                CommandBufferModel::default(),
            )))
        })
    }

    fn set_label(&self, label: &str) {
        fatal(self.act(Policy::Fatal, "setLabel:", vec![Arg::Str(label.to_owned())]));
    }
}

/// The name the fake logs [`CommandBuffer::fail_out_of_memory`] under: no selector of Metal's
/// names it.
pub const FAIL_OUT_OF_MEMORY: &str = "failOutOfMemory";

/// The name the fake logs [`CommandBuffer::fail_internal`] under: no selector of Metal's names it.
pub const FAIL_INTERNAL: &str = "failInternal";

/// `to`, a command buffer made from `from` (`split`, `part`), keeps the names of `from`'s work, as
/// the Vulkan platform's parts do ([`CommandBuffer::names_work`]).
fn names_on(from: &Fk<kind::CommandBuffer>, to: &Fk<kind::CommandBuffer>) {
    let names = match &from.state().model {
        Model::CommandBuffer(m) => m.work_names.clone(),
        _ => None,
    };
    if let (Some(names), Model::CommandBuffer(m)) = (names, &mut to.state().model) {
        m.work_names = Some(names);
    }
}

impl CommandBuffer<FakePlatform> for Fk<kind::CommandBuffer> {
    /// As the Vulkan platform does: the read of the buffer and `block` run in the refusal scope the
    /// handler was added in, where it was added in one (`run_completed`), so a read that dies
    /// ([`World::complete_dying_read`]) hands `block` the buffer refused there.
    ///
    /// [`World::complete_dying_read`]: super::super::objects::World::complete_dying_read
    fn add_completed_handler(&self, on: OnFault, block: CompletedHandler) -> RaiseResult<()> {
        self.act(
            Policy::On(on),
            "addCompletedHandler:",
            vec![Arg::Block(true)],
        )?;
        let carried = crate::core::raise::refusals::carry();
        let block: CompletedHandler = Box::new(move |info| {
            run_completed(carried, || completion_read(info), block);
        });
        if let Model::CommandBuffer(m) = &mut self.state().model {
            m.handlers.push(block);
        }
        Ok(())
    }

    /// Run at commit, on the committing thread, before the buffer can complete
    /// ([`commit_obj`](super::super::objects::commit_obj)).
    fn add_scheduled_handler(&self, on: OnFault, block: ScheduledHandler) -> RaiseResult<()> {
        self.act(
            Policy::On(on),
            "addScheduledHandler:",
            vec![Arg::Block(true)],
        )?;
        if let Model::CommandBuffer(m) = &mut self.state().model {
            m.scheduled.push(block);
        }
        Ok(())
    }

    /// Run at commit, on the committing thread, before its scheduled handlers, as the fake takes
    /// a buffer's work as it is committed ([`commit_obj`](super::super::objects::commit_obj)).
    fn add_submission_handler(&self, on: OnFault, block: ScheduledHandler) -> RaiseResult<()> {
        self.act(
            Policy::On(on),
            "addSubmissionHandler",
            vec![Arg::Block(true)],
        )?;
        if let Model::CommandBuffer(m) = &mut self.state().model {
            m.submission.push(block);
        }
        Ok(())
    }

    /// Run where the buffer completes, before its completed handlers, the read and `block` in
    /// the refusal scope it was added in, as a completed handler's are
    /// ([`complete_obj`](super::super::objects::complete_obj)).
    fn add_completion_seen_handler(&self, on: OnFault, block: CompletedHandler) -> RaiseResult<()> {
        self.act(
            Policy::On(on),
            "addCompletionSeenHandler",
            vec![Arg::Block(true)],
        )?;
        let carried = crate::core::raise::refusals::carry();
        let block: CompletedHandler = Box::new(move |info| {
            run_completed(carried, || completion_read(info), block);
        });
        if let Model::CommandBuffer(m) = &mut self.state().model {
            m.seen.push(block);
        }
        Ok(())
    }

    fn blit_encoder(
        &self,
        on: OnFault,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::BlitEncoder>> {
        self.make(Policy::On(on), "blitCommandEncoder", vec![], |w| {
            Some(w.new_obj::<kind::BlitEncoder>(Model::None))
        })
    }

    /// Its submission handlers, and those of the buffers the world takes at this commit
    /// ([`World::release_submissions_at_next_commit`]), run inside the call, marked so
    /// ([`crate::core::platform::command::committing`]), as the Vulkan platform's runtime runs them.
    ///
    /// [`World::release_submissions_at_next_commit`]: crate::core::testkit::objects::World::release_submissions_at_next_commit
    fn commit(&self, on: OnFault) -> RaiseResult<()> {
        self.act(Policy::On(on), "commit", vec![])?;
        crate::core::platform::command::committing(|| {
            super::super::objects::commit_obj(self.obj())
        });
        Ok(())
    }

    fn compute_encoder(
        &self,
        on: OnFault,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::ComputeEncoder>> {
        let made_by = self.obj().id();
        self.make(Policy::On(on), "computeCommandEncoder", vec![], |w| {
            let model = Model::ComputeEncoder(EncoderModel::made_by(made_by));
            Some(w.new_obj::<kind::ComputeEncoder>(model))
        })
    }

    fn device(&self) -> Option<<FakePlatform as Platform>::Device> {
        self.device_handle()
    }

    /// `None`, logging nothing, until the world splits command buffers
    /// ([`World::split_command_buffers`]); then logged, the buffer committed as at `commit`, and a
    /// new command buffer answered.
    ///
    /// [`World::split_command_buffers`]: super::super::objects::World::split_command_buffers
    fn split(&self, on: OnFault) -> RaiseResult<Option<<FakePlatform as Platform>::CommandBuffer>> {
        if !self.world().splits() {
            return Ok(None);
        }
        let next = self.make(Policy::On(on), "split", vec![], |w| {
            Some(w.new_obj::<kind::CommandBuffer>(Model::CommandBuffer(
                CommandBufferModel::default(),
            )))
        })?;
        if let Some(next) = &next {
            names_on(self, next);
            super::super::objects::commit_obj(self.obj());
        }
        Ok(next)
    }

    /// `None`, logging nothing, until the world splits command buffers, as [`Self::split`]; then
    /// logged, and a new command buffer answered, uncommitted.
    fn part(&self, on: OnFault) -> RaiseResult<Option<<FakePlatform as Platform>::CommandBuffer>> {
        if !self.world().splits() {
            return Ok(None);
        }
        let next = self.make(Policy::On(on), "part", vec![], |w| {
            Some(w.new_obj::<kind::CommandBuffer>(Model::CommandBuffer(
                CommandBufferModel::default(),
            )))
        })?;
        if let Some(next) = &next {
            names_on(self, next);
        }
        Ok(next)
    }

    /// Logged: as scripted ([`PartCut`], [`crate::core::testkit::script::Step::value`]), else
    /// [`PartCut::Cut`] while the world splits command buffers, and otherwise
    /// [`PartCut::Whole`] as for a command buffer committed, where `part` makes none; committed
    /// as at `commit` where it answers [`PartCut::Cut`].
    fn commit_part(&self, on: OnFault) -> RaiseResult<PartCut> {
        let splits = self.world().splits();
        let cut = self.thr(Policy::On(on), "commitPart", vec![], || match splits {
            true => PartCut::Cut,
            false => PartCut::Whole(KeptWhole::Committed),
        })?;
        if cut == PartCut::Cut {
            super::super::objects::commit_obj(self.obj());
        }
        Ok(cut)
    }

    /// Logged, with `later`'s id; `later` let go of.
    fn fold(&self, later: <FakePlatform as Platform>::CommandBuffer) {
        fatal(self.act(Policy::Fatal, "fold", vec![Arg::obj(&later)]));
    }

    /// Logged with `joins`, and kept on the model ([`World::joins_next`]): taken, as by the
    /// Vulkan platform's runtime, until the buffer is committed. The fake completes a marked
    /// buffer as told all the same; a test completes the parts as a grouped submission would.
    ///
    /// [`World::joins_next`]: super::super::objects::World::joins_next
    fn set_completion_joins_next(&self, joins: bool) -> bool {
        fatal(self.act(
            Policy::Fatal,
            "setCompletionJoinsNext",
            vec![Arg::Bool(joins)],
        ));
        // A buffer the world holds unsubmitted still reads `NotEnqueued`, so its commit is read
        // from the world's list.
        let committed = self.world().committed().contains(&self.obj().id());
        match &mut self.state().model {
            Model::CommandBuffer(m)
                if m.status == CommandBufferStatus::NOT_ENQUEUED && !committed =>
            {
                m.joins_next = joins;
                true
            }
            _ => false,
        }
    }

    /// Logged under [`FAIL_OUT_OF_MEMORY`], as no selector of Metal's names it; the test completes
    /// the buffer as it scripts.
    fn fail_out_of_memory(&self) {
        self.set_logged(FAIL_OUT_OF_MEMORY, vec![]);
    }

    /// Logged under [`FAIL_INTERNAL`], as no selector of Metal's names it; the test completes the
    /// buffer as it scripts.
    fn fail_internal(&self) {
        self.set_logged(FAIL_INTERNAL, vec![]);
    }

    /// Not logged, as no selector of Metal's names it and it changes nothing the buffer does:
    /// kept on the model, the first named alone, and handed on to the command buffers `split` and
    /// `part` make from it, as the Vulkan platform keeps them
    /// ([`World::work_names`](super::super::objects::World::work_names)).
    fn names_work(&self, names: &Arc<WorkNames>) {
        if let Model::CommandBuffer(m) = &mut self.state().model
            && m.work_names.is_none()
        {
            m.work_names = Some(Arc::clone(names));
        }
    }

    fn encode_signal(
        &self,
        event: Option<EventRef<'_, FakePlatform>>,
        value: u64,
    ) -> RaiseResult<()> {
        let ev = event.map(|e| match e {
            EventRef::Event(x) => x.erase(),
            EventRef::Shared(x) => x.erase(),
        });
        self.act(
            Policy::Caught,
            "encodeSignalEvent:value:",
            vec![Arg::Obj(event.map(|e| e.id())), Arg::U64(value)],
        )?;
        if let (Some(ev), Model::CommandBuffer(m)) = (ev, &mut self.state().model) {
            m.signal_on_complete.push((ev, value));
        }
        Ok(())
    }

    fn encode_signal_when_scheduled(
        &self,
        signal_event_scheduled: Option<&<FakePlatform as Platform>::SharedEvent>,
        value: u64,
    ) -> RaiseResult<()> {
        self.act(
            Policy::Caught,
            "encodeSignalEventScheduled:value:",
            vec![Arg::opt(signal_event_scheduled), Arg::U64(value)],
        )?;
        if let (Some(ev), Model::CommandBuffer(m)) = (
            signal_event_scheduled.map(Fk::erase),
            &mut self.state().model,
        ) {
            m.signal_on_schedule.push((ev, value));
        }
        Ok(())
    }

    fn encode_wait(
        &self,
        event: Option<EventRef<'_, FakePlatform>>,
        value: u64,
    ) -> RaiseResult<()> {
        self.act(
            Policy::Caught,
            "encodeWaitForEvent:value:",
            vec![Arg::Obj(event.map(|e| e.id())), Arg::U64(value)],
        )
    }

    fn error(&self) -> Option<NsErrorText> {
        match &self.state().model {
            Model::CommandBuffer(m) => m.error.clone(),
            _ => None,
        }
    }

    fn render_encoder(
        &self,
        on: OnFault,
        render_pass_descriptor: &<FakePlatform as Platform>::RenderPassDescriptor,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::RenderEncoder>> {
        let made_by = self.obj().id();
        self.make(
            Policy::On(on),
            "renderCommandEncoderWithDescriptor:",
            vec![Arg::obj(render_pass_descriptor)],
            |w| {
                let model = Model::RenderEncoder(EncoderModel::made_by(made_by));
                Some(w.new_obj::<kind::RenderEncoder>(model))
            },
        )
    }

    fn set_protection_options(&self, on: OnFault, options: u64) -> RaiseResult<()> {
        self.act(
            Policy::On(on),
            "setProtectionOptions:",
            vec![Arg::U64(options)],
        )
    }

    fn status(&self) -> CommandBufferStatus {
        match &self.state().model {
            Model::CommandBuffer(m) => m.status,
            _ => CommandBufferStatus::default(),
        }
    }

    fn wait_until_completed(&self, on: OnFault) -> RaiseResult<()> {
        self.act(Policy::On(on), "waitUntilCompleted", vec![])?;
        super::super::objects::wait_status(self.obj(), CommandBufferStatus::COMPLETED);
        Ok(())
    }

    fn wait_until_scheduled(&self) -> RaiseResult<()> {
        self.act(Policy::Caught, "waitUntilScheduled", vec![])?;
        super::super::objects::wait_status(self.obj(), CommandBufferStatus::SCHEDULED);
        Ok(())
    }

    /// A new encoder, with the value in the log.
    fn compute_encoder_for_pass(
        &self,
        desc: &crate::core::platform::values::ComputePassDesc,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::ComputeEncoder>> {
        let made_by = self.obj().id();
        self.make(
            Policy::Caught,
            "computeCommandEncoderWithDescriptor:",
            vec![Arg::val(desc)],
            |w| {
                let model = EncoderModel::for_pass(made_by, desc)?;
                Some(w.new_obj::<kind::ComputeEncoder>(Model::ComputeEncoder(model)))
            },
        )
    }
}
