//! Platform trait: `CommandQueue`, `CommandBuffer`: queue and command-buffer selectors.

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use super::event::EventRef;
use super::icb::LiveCommands;
use super::types::{CommandBufferStatus, NsErrorText};
use super::values::{ComputePassDesc, RenderPassDesc};
use super::{Handle, Platform};
use crate::core::raise::{Raise, RaiseResult};
use crate::core::sync::Mutex;

/// No Metal counterpart: a copy of host pages the platform keeps for a buffer over them, as
/// [`Buffer::escaped_copy`](super::resource::Buffer::escaped_copy) answers it: the platform's own,
/// which only it reads.
pub type EscapedCopy = Arc<dyn Any + Send + Sync>;

/// No Metal counterpart: a process's escaped copies, those under its objects whose identity left
/// its Metal with no message naming them (`reims-vgpu`'s `decode/escape.rs`): a buffer whose
/// `gpuAddress` the app read, that an argument encoder wrote, under a texture whose `gpuResourceID`
/// the app read, or that joined a residency set. The GPU may reach each through memory with no use
/// naming it, so each commit of the process's command buffers brings each up to date
/// ([`CommandBuffer::reaches_escaped`]). A copy is held once however many of its objects escaped,
/// until the last of them goes; the list is the process's, so a use costs no pass over the copies
/// of others.
#[derive(Clone, Default)]
pub struct EscapedCopies(Arc<Mutex<Vec<(EscapedCopy, usize)>>>);

impl EscapedCopies {
    /// One more escaped object over `copy`.
    pub fn add(&self, copy: &EscapedCopy) {
        let mut held = self.0.lock();
        match held.iter_mut().find(|(c, _)| Arc::ptr_eq(c, copy)) {
            Some((_, objects)) => *objects += 1,
            None => held.push((Arc::clone(copy), 1)),
        }
    }

    /// One escaped object over `copy` gone: the copy leaves with the last.
    pub fn remove(&self, copy: &EscapedCopy) {
        let mut held = self.0.lock();
        let Some(at) = held.iter().position(|(c, _)| Arc::ptr_eq(c, copy)) else {
            return;
        };
        let last = held.get_mut(at).is_some_and(|(_, objects)| {
            *objects -= 1;
            *objects == 0
        });
        if last {
            held.swap_remove(at);
        }
    }

    /// How many copies are held.
    pub fn len(&self) -> usize {
        self.0.lock().len()
    }

    /// Whether none is.
    pub fn is_empty(&self) -> bool {
        self.0.lock().is_empty()
    }

    /// The copies held now.
    pub fn copies(&self) -> Vec<EscapedCopy> {
        self.0.lock().iter().map(|(c, _)| Arc::clone(c)).collect()
    }
}

/// No Metal counterpart: the guest's names for a command buffer's work, which the platform's line
/// for a command buffer it loses in flight gives (the Vulkan platform's `rt_platform/command.rs`,
/// "A lost device's line"): the command buffer's object id, and the object ids of the first
/// compute and the first render pipeline state its encoders' ops set, in their order, 0 while
/// none is noted. The caller makes them at the command buffer's begin and names them to the
/// platform before any encoder ([`CommandBuffer::names_work`]), which keeps them, as each part
/// cut from the buffer does; it notes the firsts ([`Self::note_firsts`]) from one thread at a
/// time, before it commits the work that set them, so a part's commit carries what was noted
/// before it to the thread that sees the part fail.
#[derive(Debug)]
pub struct WorkNames {
    /// The command buffer's object id.
    cb: u64,
    /// The first compute pipeline state its encoders set, 0 for none yet.
    first_compute: AtomicU64,
    /// The first render pipeline state its encoders set, 0 for none yet.
    first_render: AtomicU64,
    /// Whether the platform gave its line: once however many of its parts it loses.
    told: AtomicBool,
}

impl WorkNames {
    /// The names of command buffer `cb`'s work, with no pipeline state noted.
    pub fn new(cb: u64) -> WorkNames {
        WorkNames {
            cb,
            first_compute: AtomicU64::new(0),
            first_render: AtomicU64::new(0),
            told: AtomicBool::new(false),
        }
    }

    /// The command buffer's object id.
    pub fn cb(&self) -> u64 {
        self.cb
    }

    /// Notes `compute` and `render`, each 0 for none, as the first compute and render pipeline
    /// states set where none of its kind is noted yet: the caller notes them in its encoders'
    /// order. A load each, and a store for a first.
    pub fn note_firsts(&self, compute: u64, render: u64) {
        for (first, id) in [(&self.first_compute, compute), (&self.first_render, render)] {
            if id != 0 && first.load(Ordering::Relaxed) == 0 {
                first.store(id, Ordering::Relaxed);
            }
        }
    }

    /// The first compute and the first render pipeline state noted, each 0 for none.
    pub fn firsts(&self) -> (u64, u64) {
        (
            self.first_compute.load(Ordering::Relaxed),
            self.first_render.load(Ordering::Relaxed),
        )
    }

    /// Whether this is the first ask, after which the platform has given the command buffer's
    /// line: it gives it once, however many of its parts it loses.
    pub fn first_told(&self) -> bool {
        !self.told.swap(true, Ordering::Relaxed)
    }
}

/// What a completed handler learns of its buffer: core's handlers read `status`, `error` and the
/// GPU times of the buffer they were added to, on Metal's completion thread. The platform reads
/// them when the handler runs; no getter has an effect.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompletedInfo {
    /// `-[MTLCommandBuffer status]` when the handler runs.
    pub status: CommandBufferStatus,
    /// `-[MTLCommandBuffer error]` when the handler runs; `None` for nil.
    pub error: Option<NsErrorText>,
    /// `-[MTLCommandBuffer GPUStartTime]` and `GPUEndTime` when the handler runs, in nanoseconds
    /// of the platform's host clock ([`CompletedInfo::gpu_times`]); `None` where the platform
    /// answers none. Only the graphics lane reads them, into its guest's `CB_COMPLETE`.
    pub gpu_times_ns: Option<(u64, u64)>,
    /// When it went to the GPU, on the clock of [`gpu_times_ns`](Self::gpu_times_ns): its
    /// `kernelEndTime`. One that waits for an event on the GPU goes there once the command buffer
    /// that signals it has. `None` where the platform tells none. For the log alone.
    pub submitted_ns: Option<u64>,
}

/// Why an open render pass may not be cut ([`CommandBuffer::pass_kept_whole`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassWhole {
    /// The platform cuts no pass, or none now.
    Unbuilt,
    /// Its command buffer may not be cut (it was committed, or another of its encoders is open), or
    /// has failed already.
    CommandBuffer,
    /// Its command buffer uses a copy of host pages, which each part would sync on its own.
    Copies,
    /// It resolves an attachment as it ends: each part would, where the last alone is to.
    Resolves,
    /// An attachment's contents last for one pass (`Memoryless`).
    Memoryless,
    /// It counts the samples of its draws now (`setVisibilityResultMode:offset:`).
    Visibility,
    /// A draw of it read one of its attachments.
    AttachmentRead,
    /// An attachment is rendered through another image, which it takes as the pass ends.
    Planes,
}

impl PassWhole {
    /// The code a pass that a walk would cut and that stays whole for this reason counts under
    /// (docs/conventions.md).
    pub fn code(self) -> &'static str {
        match self {
            PassWhole::Unbuilt => "pass-cut-kept-unbuilt",
            PassWhole::CommandBuffer => "pass-cut-kept-command-buffer",
            PassWhole::Copies => "pass-cut-kept-copies",
            PassWhole::Resolves => "pass-cut-kept-resolves",
            PassWhole::Memoryless => "pass-cut-kept-memoryless",
            PassWhole::Visibility => "pass-cut-kept-visibility",
            PassWhole::AttachmentRead => "pass-cut-kept-attachment-read",
            PassWhole::Planes => "pass-cut-kept-planes",
        }
    }
}

/// What a cut of an open render pass has the GPU move ([`CommandBuffer::pass_moved`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassMoved {
    /// The bytes of its attachments, every sample's, which the earlier part stores and the later
    /// one loads.
    pub attachments: u64,
    /// The bytes its resolves read and write: each part resolves as it ends, so a cut runs each
    /// once more.
    pub resolves: u64,
}

/// The domain of the error a command buffer completes with where the platform's read of it, as
/// its completed handler ran, died in the refusal scope the handler's registration carried
/// ([`crate::core::raise::refusals::carry`]): the platform failed it there, where outside every scope
/// the death ends the process. Not Metal's: only the graphics lane's handlers see it.
pub const REFUSED_DOMAIN: &str = "reims-vgpu.refused";

/// `MTLCommandBufferErrorInternal`, the code of a refused command buffer's error.
const ERROR_INTERNAL: i64 = 1;

impl CompletedInfo {
    /// What a completed handler learns of a command buffer whose read the platform refused
    /// ([`REFUSED_DOMAIN`]): status `Error`, and an internal error naming the refusal.
    pub fn refused(refusal: &crate::core::raise::refusals::Refusal) -> CompletedInfo {
        CompletedInfo {
            status: CommandBufferStatus::ERROR,
            error: Some(NsErrorText {
                domain: REFUSED_DOMAIN.to_owned(),
                code: ERROR_INTERNAL,
                description: refusal.to_string(),
            }),
            gpu_times_ns: None,
            submitted_ns: None,
        }
    }

    /// [`CompletedInfo::gpu_times_ns`] of a buffer whose `GPUStartTime` and `GPUEndTime` are
    /// `start` and `end`, in seconds of host time: `None` where either is 0 (Metal's answer for a
    /// buffer the GPU did not run) or not finite, or the run ends before it starts.
    pub fn gpu_times(start: f64, end: f64) -> Option<(u64, u64)> {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a finite positive f64 to u64 rounds, saturating at u64::MAX"
        )]
        let ns = |t: f64| (t.is_finite() && t > 0.0).then(|| (t * 1e9).round() as u64);
        let (start, end) = (ns(start)?, ns(end)?);
        (end >= start).then_some((start, end))
    }

    /// Whether the platform refused the command buffer's read ([`CompletedInfo::refused`]).
    pub fn is_refused(&self) -> bool {
        self.error
            .as_ref()
            .is_some_and(|e| e.domain == REFUSED_DOMAIN)
    }
}

/// Runs completed handler `block` with what `read` finds of its command buffer, in the scope
/// `carried` names, the one the handler's registration carried ([`crate::core::raise::refusals::carry`]):
/// a death in `read` hands `block` [`CompletedInfo::refused`] instead, and a death in `block` ends
/// only `block`, each logged. Outside every scope `read` and `block` run plainly, one after the
/// other, as they always did.
pub fn run_completed(
    carried: crate::core::raise::refusals::Carried,
    read: impl FnOnce() -> CompletedInfo,
    block: CompletedHandler,
) {
    let info = carried.run(read).unwrap_or_else(|refusal| {
        log::warn!(
            target: "reims_vgpu::refused", kind:% = refusal;
            "a command buffer's completion was refused, and the command buffer failed: {refusal}"
        );
        CompletedInfo::refused(&refusal)
    });
    if let Err(refusal) = carried.run(|| block(info)) {
        log::warn!(
            target: "reims_vgpu::refused", kind:% = refusal;
            "a command buffer's completed handler was refused: {refusal}"
        );
    }
}

/// A completed handler (`addCompletedHandler:`'s block). Runs once, on a Metal thread (4.2 item 6).
/// Where it is added inside a refusal scope, the platform runs its read of the buffer and the
/// handler in that scope ([`crate::core::raise::refusals::Carried`]): a death in the read hands the
/// handler [`CompletedInfo::refused`], and a death in the handler ends only the handler.
pub type CompletedHandler = Box<dyn FnOnce(CompletedInfo) + Send>;

/// A scheduled handler (`addScheduledHandler:`'s block): runs once, on a platform thread, once
/// the command buffer is scheduled (every wait of it satisfied and its work submitted), before
/// its completed handlers.
pub type ScheduledHandler = Box<dyn FnOnce() + Send>;

/// `id<MTLCommandQueue>`. Core never nil-checks one.
pub trait CommandQueue<P: Platform>: Handle {
    /// sel: commandBuffer — core never checks for nil; later sends
    /// go to nil.
    fn command_buffer(&self) -> Option<P::CommandBuffer>;
    /// The platform's own, no Metal call, before any command buffer: the queue is of the guest
    /// process that holds `commands`, which its command buffers' encoders may ask for. The first
    /// alone is kept. Nothing by default, for a platform that needs none.
    fn runs_for(&self, commands: Weak<dyn LiveCommands<P>>) {
        let _ = commands;
    }
    /// sel: setLabel: — for the queues of the host's video. No path reaches it under a handler: a
    /// raise inside it dies at the send.
    fn set_label(&self, label: &str);
}

/// What the entire command buffer, all parts included, can access.
/// The platform may use this only to decide whether work already
/// committed to another queue needs to be sent now.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SplitAccess {
    /// Direct dispatches confined to their bound buffers.
    Buffers,
    /// A whole render over standalone Private textures.
    Images,
}

/// `id<MTLCommandBuffer>` (`MTLCommandBufferSPI` included).
pub trait CommandBuffer<P: Platform>: Handle {
    /// Whether it is worth checking this render's bindings against
    /// earlier buffer work. False for work with any indirect access.
    fn check_images(&self) -> bool {
        false
    }

    /// The decoder proved this before the final commit. No host wait
    /// or handler changes with it.
    fn split_access(&self, _access: SplitAccess) {}

    /// sel: addCompletedHandler:
    /// The handler runs on a Metal thread after completion or error; a thread with no handler
    /// (6.2).
    fn add_completed_handler(&self, block: CompletedHandler);
    /// sel: addScheduledHandler:
    /// The handler runs on a platform thread once the buffer is scheduled, before its
    /// completed handlers.
    fn add_scheduled_handler(&self, block: ScheduledHandler);
    /// The platform's submission point, no Metal call: the handler runs once the platform has
    /// taken the buffer's work for the GPU, its place in its queue's order fixed, on the thread
    /// that took it, before the buffer is scheduled and before it can complete; a buffer that
    /// fails before then may run none. It must be short, and wait for no GPU work. Metal tells of
    /// no point before scheduling, so its scheduled handler stands for it there.
    fn add_submission_handler(&self, block: ScheduledHandler);
    /// The platform's hand-over to the GPU, no Metal call: the handler runs once the last of the
    /// buffer's work has gone to the GPU's queue, so that whatever is committed after it, on any
    /// command queue, runs behind that work. A buffer may be scheduled well before, while it is
    /// held for room. It runs on the thread that hands every queue's work over, which hands
    /// nothing more over until it returns: it only marks, or wakes a thread. A buffer that ends
    /// before then runs none, and its completed handlers tell of its end. Metal tells of no such
    /// point: a completed handler stands for it there.
    fn add_taken_handler(&self, block: ScheduledHandler);
    /// The platform's completion as seen, no Metal call: the handler runs once the buffer
    /// completed or failed, with what a completed handler is given, on the platform's thread
    /// that saw it, before the buffer's completed handlers, in its queue's commit order; a buffer
    /// with such handlers and no completed handler wakes no handler thread. It must be short and
    /// never block. Metal tells of a completion only on its completed handlers' thread, so a
    /// completed handler stands for it there.
    fn add_completion_seen_handler(&self, block: CompletedHandler);
    /// No Metal call: `work` is owed by the command buffer to those that complete behind it. It
    /// runs once, where the command buffer completes with no error, before its handlers, or before
    /// that before the handlers of a command buffer of another queue that completed once the GPU
    /// had passed this one's end, whose handlers the platform may run first. It must be short and
    /// never block. Before the commit alone.
    fn owes(&self, work: Box<dyn FnOnce() + Send>);
    /// sel: blitCommandEncoder — May return nil, which core never
    /// checks (the blit decoder's init); later sends to it are no-ops.
    fn blit_encoder(&self) -> Option<P::BlitEncoder>;
    /// sel: commit
    fn commit(&self) -> RaiseResult<()>;
    /// The platform's own, no Metal call: [`Self::commit`] for a command buffer whose handlers
    /// or signals the caller's work waits for, with nothing to stand in for it. Metal ends one it
    /// has no memory for in error; so does this, where the platform refuses the commit: none of
    /// the work runs, and once the queue's earlier command buffers have ended, its signals are
    /// made and its completion-seen and completed handlers run with the error, on the platform's
    /// threads. Its waits hold nothing back then, and its submission and scheduled handlers never
    /// run. The raise it was refused with, `None` where it was committed. Reached both under a
    /// handler and with none.
    fn commit_or_end(&self) -> Option<Raise>;
    /// sel: computeCommandEncoder
    fn compute_encoder(&self) -> Option<P::ComputeEncoder>;
    /// sel: device
    fn device(&self) -> Option<P::Device>;
    /// sel: encodeSignalEvent:value:
    /// Signals `value` when the buffer completes.
    fn encode_signal(&self, event: Option<EventRef<'_, P>>, value: u64);
    /// sel: encodeWaitForEvent:value:
    fn encode_wait(&self, event: Option<EventRef<'_, P>>, value: u64) -> RaiseResult<()>;
    /// sel: error — `None` for nil.
    fn error(&self) -> Option<NsErrorText>;
    /// sel: renderCommandEncoderWithDescriptor:
    /// Core throws on nil. aborts: Metal's validation on some descriptors (a pass with no render
    /// target, measured).
    fn render_encoder(&self, pass: &RenderPassDesc<'_, P>) -> Option<P::RenderEncoder>;
    /// sel: status — Raw `MTLCommandBufferStatus`.
    fn status(&self) -> CommandBufferStatus;
    /// sel: waitUntilCompleted
    /// Blocks.
    fn wait_until_completed(&self);
    /// sel: computeCommandEncoderWithDescriptor: — from a compute pass descriptor made from
    /// `desc`.
    fn compute_encoder_for_pass(&self, desc: &ComputePassDesc) -> Option<P::ComputeEncoder>;
    /// The platform's own, no Metal call: hands the GPU the work encoded so far, with no encoder
    /// open, as a part of the command buffer committed on its queue now, and answers the command
    /// buffer of the same queue that goes on from it, which the caller encodes the rest into and
    /// commits as the last part. The parts run in their order on the queue, as the encoders of
    /// one command buffer do; each part completes on its own, and the caller makes of them the
    /// one command buffer's outcome: its handlers go on the last part, every part's failure is
    /// the command buffer's. `None` where the platform keeps the command buffer whole, which it
    /// then is, unchanged: the default, as Metal's commit starts the GPU's work at once; and where
    /// it cannot make the next part.
    fn split(&self) -> RaiseResult<Option<P::CommandBuffer>> {
        Ok(None)
    }
    /// As [`Self::split`], for a burst that must finish committing to
    /// let another queue through. Where possible keep the part's GPU
    /// progress separate from the next one's.
    fn split_for_peer(&self) -> RaiseResult<Option<P::CommandBuffer>> {
        self.split()
    }
    /// The platform's own, no Metal call: why [`Self::split_pass`] would keep the pass of
    /// `encoder`, open in this command buffer, whole now; `None` where it would cut it. By
    /// default, a platform that cuts none.
    fn pass_kept_whole(&self, encoder: &P::RenderEncoder) -> Option<PassWhole> {
        let _ = encoder;
        Some(PassWhole::Unbuilt)
    }
    /// The platform's own, no Metal call: what a cut of the pass of `encoder` has the GPU move.
    /// Nothing by default, for a platform that cuts none.
    fn pass_moved(&self, encoder: &P::RenderEncoder) -> PassMoved {
        let _ = encoder;
        PassMoved::default()
    }
    /// The platform's own, no Metal call: [`Self::split`] inside the render pass of `encoder`,
    /// this command buffer's one open encoder. The pass ends in this one, its attachments stored,
    /// and goes on in the command buffer answered, which loads them; `encoder` is the later one's
    /// from then on, with everything set on it as it was, and every command sent it does what it
    /// would have done in the pass whole. `None` where the platform keeps the pass whole
    /// ([`Self::pass_kept_whole`]), nothing then changed. Its make waits as `split`'s does.
    fn split_pass(&self, encoder: &P::RenderEncoder) -> RaiseResult<Option<P::CommandBuffer>> {
        let _ = encoder;
        Ok(None)
    }
    /// The platform's own, no Metal call: a command buffer of the same queue, made now and not
    /// committed, for the caller to encode a later range of this one's work into, on this thread
    /// or another while this one's is encoded, and to commit after this one is committed as a
    /// part ([`Self::commit_part`]), as a part itself or as the last. `None` where [`Self::split`]
    /// answers it. Its make waits as `split`'s does; the caller leaves room.
    fn part(&self) -> Option<P::CommandBuffer>;
    /// The platform's own, no Metal call, at the end of the range encoded into this one before
    /// the one [`Self::part`] made: commits this one as a part, as [`Self::split`] does. An
    /// encoder open, or a commit before this one, is a fault of the caller's and raises: the
    /// later ranges are in other command buffers, so this one cannot go on as the whole.
    fn commit_part(&self) -> RaiseResult<()>;
    /// The platform's own, no Metal call, before the commit: the command buffer ends with
    /// Metal's `MTLCommandBufferErrorOutOfMemory` (8) in `MTLCommandBufferErrorDomain`, its status
    /// an error, whatever its work does, unless it ends with an error of its own: a command of it
    /// named a buffer made deferred whose memory the platform refused at that use
    /// ([`Buffer::make_memory`](super::resource::Buffer::make_memory)), and was dropped. Nothing
    /// by default, for a platform that defers no buffer's memory.
    fn fail_out_of_memory(&self) {}
    /// The platform's own, no Metal call, before the commit: the command buffer ends with
    /// Metal's `MTLCommandBufferErrorInternal` (1) in `MTLCommandBufferErrorDomain`, its status
    /// an error, whatever its work does, unless it ends with an error of its own, or was failed
    /// already ([`Self::fail_out_of_memory`]), the first kept: the platform dropped a blit or
    /// compute command of the guest's ([`Encoded::DROPPED`](super::Encoded::DROPPED)), or refused
    /// one the caller added to it for itself, which its work relies on (`reims-vgpu`'s surface
    /// caches, "Refused copies"). Nothing by default.
    fn fail_internal(&self) {}
    /// The platform's own, no Metal call: before any encoder, the caller's word that the buffer
    /// is of the process whose escaped copies are `escapes`: each commit of it, and of each part
    /// cut from it ([`Self::split`], [`Self::part`]), brings up to date each copy `escapes`
    /// holds at that commit, as one its encoders use: copied in at the commit, and merged back or
    /// its GPU writes dropped. Nothing by default, where the platform keeps no copy.
    fn reaches_escaped(&self, escapes: &EscapedCopies) {
        let _ = escapes;
    }
    /// The platform's own, no Metal call: before any encoder, the caller's names for the buffer's
    /// work ([`WorkNames`]), which it keeps, as each part cut from it does ([`Self::split`],
    /// [`Self::part`]), for the line it gives where it loses the buffer in flight. Nothing by
    /// default, for a platform that gives no such line.
    fn names_work(&self, names: &Arc<WorkNames>) {
        let _ = names;
    }
}
