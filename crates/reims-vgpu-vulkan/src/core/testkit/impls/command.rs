//! Fake: the `platform/command.rs` traits over the fake models (architecture 13.2).
//!
//! The queue's and command buffer's ordered calls log their selector and arguments
//! (`testkit::calllog`) and consult the script (`testkit::script`) before the model; `status`,
//! `error` and `device` are free and read the model.
//!
//! A command buffer's encoder makes, signals and waits are refused where the Vulkan platform
//! refuses them ([`recording_refused`]), as rt's command buffer answers `EncoderOpen` and
//! `Committed`: an encoder answers nil, and a signal or a wait, its call still logged, does
//! nothing. So does a render encoder of a pass the platform refuses ([`super::pass`]).

use std::sync::{Arc, Weak};

use super::super::calllog::Arg;
use super::super::objects::{CommandBufferModel, FakeObj, Fk, Kind, Model, completion_read, kind};
use super::super::platform::FakePlatform;
use super::encoders::EncoderModel;
use super::fatal;
use crate::core::platform::command::*;
use crate::core::platform::types::{CommandBufferStatus, NsErrorText};
use crate::core::platform::values::RenderPassDesc;
use crate::core::platform::{EventRef, Platform};
use crate::core::raise::{OnFault, Raise, RaiseId, RaiseResult};
use crate::core::testkit::script::Policy;

/// Whether the Vulkan platform refuses what `cb` records next (an encoder, a signal, a wait): one
/// of its encoders is open, made and not ended while it lives (`EncoderOpen`), or `cb` is
/// committed (`Committed`). An encoder dropped unended ends, as rt's does.
fn recording_refused(cb: &Fk<kind::CommandBuffer>) -> bool {
    let (committed, encoder) = match &cb.state().model {
        Model::CommandBuffer(m) => (
            m.status.raw() >= CommandBufferStatus::COMMITTED.raw(),
            m.encoder.as_ref().and_then(Weak::upgrade),
        ),
        _ => (false, None),
    };
    committed || encoder.is_some_and(|e| open(&e))
}

/// Whether `encoder` is open: made, and not ended.
fn open(encoder: &FakeObj) -> bool {
    matches!(
        &encoder.state().model,
        Model::BlitEncoder(m) | Model::ComputeEncoder(m) | Model::RenderEncoder(m) if !m.ended
    )
}

/// Notes `made`, an encoder `cb` made, as its last ([`CommandBufferModel::encoder`]).
fn note_encoder<K: Kind>(cb: &Fk<kind::CommandBuffer>, made: &Option<Fk<K>>) {
    if let (Some(e), Model::CommandBuffer(m)) = (made, &mut cb.state().model) {
        m.encoder = Some(Arc::downgrade(e.obj()));
    }
}

impl CommandQueue<FakePlatform> for Fk<kind::CommandQueue> {
    /// Waits while the queue holds its most command buffers made and not completed, as Metal's
    /// does, and fails the test where none completes in time ([`QueueRoom`]).
    ///
    /// [`QueueRoom`]: super::super::objects::QueueRoom
    fn command_buffer(
        &self,
        on: OnFault,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::CommandBuffer>> {
        let room = match &self.state().model {
            Model::Queue(room) => Some(Arc::clone(room)),
            _ => None,
        };
        self.make(Policy::On(on), "commandBuffer", vec![], |w| {
            Some(
                w.new_obj::<kind::CommandBuffer>(Model::CommandBuffer(CommandBufferModel {
                    place: room.map(|room| room.place()),
                    ..CommandBufferModel::default()
                })),
            )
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

    /// Nil where the Vulkan platform refuses it ([`recording_refused`]).
    fn blit_encoder(
        &self,
        on: OnFault,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::BlitEncoder>> {
        let refused = recording_refused(self);
        let made_by = self.obj().id();
        let made = self.make(Policy::On(on), "blitCommandEncoder", vec![], |w| {
            let model = Model::BlitEncoder(EncoderModel::made_by(made_by));
            (!refused).then(|| w.new_obj::<kind::BlitEncoder>(model))
        })?;
        note_encoder(self, &made);
        Ok(made)
    }

    /// Its submission handlers run inside the call, where the Vulkan platform's runtime runs them
    /// on a thread of its own.
    fn commit(&self, on: OnFault) -> RaiseResult<()> {
        self.act(Policy::On(on), "commit", vec![])?;
        super::super::objects::commit_obj(self.obj());
        Ok(())
    }

    /// Logged and scripted as `commit`. One refused is listed for completion all the same, which
    /// ends it in error ([`CommandBufferModel::failed`]).
    fn commit_or_end(&self) -> Option<Raise> {
        let raise = self
            .act(Policy::On(OnFault::Return), "commit", vec![])
            .err();
        if let Some(raise) = &raise {
            let unrun = match &mut self.state().model {
                Model::CommandBuffer(m) => {
                    let code = match raise.id() {
                        RaiseId::Memory => 8,
                        _ => 1,
                    };
                    m.failed.get_or_insert_with(|| NsErrorText {
                        domain: "MTLCommandBufferErrorDomain".to_owned(),
                        code,
                        description: "its commit was refused".to_owned(),
                    });
                    Some((
                        std::mem::take(&mut m.submission),
                        std::mem::take(&mut m.scheduled),
                    ))
                }
                _ => None,
            };
            drop(unrun);
        }
        super::super::objects::commit_obj(self.obj());
        raise
    }

    /// Nil where the Vulkan platform refuses it ([`recording_refused`]).
    fn compute_encoder(
        &self,
        on: OnFault,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::ComputeEncoder>> {
        let refused = recording_refused(self);
        let made_by = self.obj().id();
        let made = self.make(Policy::On(on), "computeCommandEncoder", vec![], |w| {
            let model = Model::ComputeEncoder(EncoderModel::made_by(made_by));
            (!refused).then(|| w.new_obj::<kind::ComputeEncoder>(model))
        })?;
        note_encoder(self, &made);
        Ok(made)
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

    /// `None`, that it may be cut, once the world splits command buffers, while `encoder` is its
    /// open one; logs nothing.
    fn pass_kept_whole(
        &self,
        encoder: &<FakePlatform as Platform>::RenderEncoder,
    ) -> Option<PassWhole> {
        if !self.world().splits() {
            return Some(PassWhole::Unbuilt);
        }
        let last = match &self.state().model {
            Model::CommandBuffer(m) => m.encoder.as_ref().and_then(Weak::upgrade),
            _ => None,
        };
        let its = last.is_some_and(|e| Arc::ptr_eq(&e, encoder.obj()) && open(&e));
        (!its).then_some(PassWhole::CommandBuffer)
    }

    /// As [`Self::split`], logged as `splitPass`, `encoder` the new command buffer's from then on.
    fn split_pass(
        &self,
        on: OnFault,
        encoder: &<FakePlatform as Platform>::RenderEncoder,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::CommandBuffer>> {
        if self.pass_kept_whole(encoder).is_some() {
            return Ok(None);
        }
        let next = self.make(Policy::On(on), "splitPass", vec![Arg::obj(encoder)], |w| {
            Some(w.new_obj::<kind::CommandBuffer>(Model::CommandBuffer(
                CommandBufferModel::default(),
            )))
        })?;
        if let Some(next) = &next {
            names_on(self, next);
            if let Model::CommandBuffer(m) = &mut self.state().model {
                m.encoder = None;
            }
            if let Model::CommandBuffer(m) = &mut next.state().model {
                m.encoder = Some(Arc::downgrade(encoder.obj()));
            }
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

    /// Logged, and committed as at `commit`; raises as scripted.
    fn commit_part(&self, on: OnFault) -> RaiseResult<()> {
        self.act(Policy::On(on), "commitPart", vec![])?;
        super::super::objects::commit_obj(self.obj());
        Ok(())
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

    /// Signals nothing where the Vulkan platform refuses it ([`recording_refused`]).
    fn encode_signal(
        &self,
        event: Option<EventRef<'_, FakePlatform>>,
        value: u64,
    ) -> RaiseResult<()> {
        let ev = event.map(|e| match e {
            EventRef::Event(x) => x.erase(),
            EventRef::Shared(x) => x.erase(),
        });
        let refused = recording_refused(self);
        self.act(
            Policy::Caught,
            "encodeSignalEvent:value:",
            vec![Arg::Obj(event.map(|e| e.id())), Arg::U64(value)],
        )?;
        if refused {
            return Ok(());
        }
        if let (Some(ev), Model::CommandBuffer(m)) = (ev, &mut self.state().model) {
            m.signal_on_complete.push((ev, value));
        }
        Ok(())
    }

    /// Logged; the fake waits for nothing, whether or not the Vulkan platform refuses it
    /// ([`recording_refused`]).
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

    /// Nil where the Vulkan platform refuses it ([`recording_refused`]), or its pass is refused
    /// ([`super::pass::refused`]).
    fn render_encoder(
        &self,
        on: OnFault,
        pass: &RenderPassDesc<'_, FakePlatform>,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::RenderEncoder>> {
        let made_by = self.obj().id();
        let refused = recording_refused(self) || super::pass::refused(pass);
        let made = self.make(
            Policy::On(on),
            "renderCommandEncoderWithDescriptor:",
            vec![Arg::val(pass)],
            |w| {
                let model = Model::RenderEncoder(EncoderModel::made_by(made_by));
                (!refused).then(|| w.new_obj::<kind::RenderEncoder>(model))
            },
        )?;
        note_encoder(self, &made);
        Ok(made)
    }

    fn status(&self) -> CommandBufferStatus {
        match &self.state().model {
            Model::CommandBuffer(m) => m.status,
            _ => CommandBufferStatus::default(),
        }
    }

    /// Waits for the command buffer's completion; a scripted `false` (`Step::value(false)`)
    /// returns at once instead, the command buffer as it stands, perhaps unfinished: the rt
    /// platform's answer to a wait rt refuses (on rt's completion thread, or in a scheduled
    /// handler), which it counts and returns from.
    fn wait_until_completed(&self, on: OnFault) -> RaiseResult<()> {
        if self.thr(Policy::On(on), "waitUntilCompleted", vec![], || true)? {
            super::super::objects::wait_status(self.obj(), CommandBufferStatus::COMPLETED);
        }
        Ok(())
    }

    /// A new encoder, with the value in the log; nil where the Vulkan platform refuses it
    /// ([`recording_refused`]).
    fn compute_encoder_for_pass(
        &self,
        desc: &crate::core::platform::values::ComputePassDesc,
    ) -> RaiseResult<Option<<FakePlatform as Platform>::ComputeEncoder>> {
        let made_by = self.obj().id();
        let refused = recording_refused(self);
        let made = self.make(
            Policy::Caught,
            "computeCommandEncoderWithDescriptor:",
            vec![Arg::val(desc)],
            |w| {
                let model = Model::ComputeEncoder(EncoderModel::made_by(made_by));
                (!refused).then(|| w.new_obj::<kind::ComputeEncoder>(model))
            },
        )?;
        note_encoder(self, &made);
        Ok(made)
    }
}
