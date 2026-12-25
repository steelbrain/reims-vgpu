//! Command buffers whose first ops come before they are committed.
//!
//! A guest that took `COMMAND_BUFFER_PIECES` sends the ops of a command buffer it still encodes in
//! pieces (`RGFX_CMD_COMMAND_BUFFER_PIECE`), and its `COMMAND_BUFFER` carries the rest. The host
//! records a piece's ops as it comes, on the queue's lane, into a command buffer of its own made on
//! the queue, so at the commit only the ops after them are left to walk. To the guest, the
//! buffer is the one its message would have been had it held every op:
//!
//! - **Its place** in its queue's order, its turn, its answers, the fills of the device caches it
//!   uses and its waits for other queues' buffers are its `COMMAND_BUFFER`'s, taken as that comes.
//!   A piece takes none of them, waits for nothing and is answered nothing.
//! - **Its place comes early** where every piece was handed to its recording
//!   ([`EarlyBuffers::recorded_whole`]): a doorbell's thread, or the queue's thread as it takes the
//!   `COMMAND_BUFFER`, then gives the buffer its place and its `CB_SUBMITTED` ahead of its begin, as
//!   for one of no pieces ([`super::Decoders::answer_at_doorbell`],
//!   [`super::Decoders::place_at_take`]). What its message holds is read there for a wait, and a
//!   recorded piece holds none. Any other buffer of pieces gets both at its begin.
//! - **Its fills and waits come first.** Where its begin put any in its command buffer, that one is
//!   committed ahead of the recorded one, as a part of the buffer ([`super::split`]); an empty one
//!   is dropped.
//! - **What a piece may hold** is what records the same before the commit as after it: render
//!   encoders and their ops. The first piece that holds anything else ([`records`]) ends the
//!   recording: an indirect command buffer's commands, which the walk reads as they stand, and a
//!   pipeline still compiling, which the walk would wait for. A fence's op records the same: the
//!   runtime reads which buffer updated it as the buffer is submitted. The ops of the piece that
//!   ends it, and those of the pieces after it, are kept, and walked at the commit ahead of the
//!   message's own.
//! - **A fault** of a piece's ops is the buffer's: it shows at its commit, and stands in for the
//!   buffer as one its message's ops made would. A buffer answered before its begin has its
//!   `CB_SUBMITTED` by then, and its failure follows it, as after any walk that faults.
//! - **What it names** is what stands as the piece is taken, as a message's ops name what stands
//!   as it is taken: its view of its context's table is taken there ([`super::tables`]), and let go
//!   of once its ops are walked. The platform's command buffer keeps what they used. Where a
//!   `Managed` texture was given a texture of the platform's own between the first piece and the
//!   buffer's place ([`super::own_copy`]), what is recorded may name the one in place: it is let go
//!   of, and the buffer's walk records those ops again ([`Early::outdated`]).
//! - **One a queue.** A queue records one buffer at a time, and none while it holds
//!   [`TAKE_IN_FLIGHT_MAX`] command buffers made and not completed, so no make of one waits. The
//!   pieces of any other are kept for its commit.
//! - **What a queue keeps** is bounded, as a guest may open buffers and commit none: at most
//!   [`RGFX_PIECED_BUFFERS_MAX`] of them, whose pieces hold [`RGFX_PIECED_BYTES_MAX`] bytes of ops
//!   in all. The buffer of a piece past either fails at its commit, and its ops are let go of.
//! - **Let go of**: at its commit, at the piece that abandons it, at its queue's end, its context's
//!   close or a reset. Its encoder is ended and its command buffer dropped, never committed.
//! - **In a save** ([`EarlyBuffers::saved`]) a buffer is its pieces' ops: its recording ends, and a
//!   load keeps them for its commit ([`EarlyBuffers::restore`]).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::ops::render::{
    RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER, RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
};
use reims_vgpu_graphics::ops::{
    RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END,
    RGFX_OP_GROUP_FRAMING, RGFX_OP_GROUP_RENDER, RGFX_OP_PIECES_BEFORE, RGFX_OP_UPLOADS_WRITTEN,
    RgfxCommandBuffer, RgfxOpPiecesBefore, op_group,
};
use reims_vgpu_graphics::wire::{
    RGFX_PIECED_BUFFERS_MAX, RGFX_PIECED_BYTES_MAX, RgfxCommandBufferPiece,
};
use reims_vgpu_vulkan::answer::Counter;
use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::command::CommandQueue as _;
use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;
use reims_vgpu_vulkan::core::raise::RaiseResult;
use reims_vgpu_vulkan::core::sync::Mutex;
use zerocopy::IntoBytes as _;

use super::cmdbuf::{
    EventOps, InFlight, OpenEncoder, TAKE_IN_FLIGHT_MAX, end_abandoned, next_op, op_bodies,
};
use super::lane::Lane;
use super::tables::View;
use super::{DecodeError, GraphicsDecoder, ObjHandle, context_of, read, refusing};

/// The measure of the command buffers recorded from their pieces before their commits.
static RECORDED: Counter = Counter::new("command-buffers-recorded-early");

/// The measure of the recordings let go of for a texture changed since, whose ops were recorded
/// again at the commit ([`Early::outdated`]).
const RECORDED_AGAIN: &str = "command-buffers-recorded-again";

/// The buffers whose pieces came and which are not committed yet, by their queue and their id.
pub(crate) struct EarlyBuffers<P: Platform> {
    open: Mutex<Open<P>>,
}

struct Open<P: Platform> {
    buffers: HashMap<(u64, u64), Arc<Early<P>>>,
    /// The buffer each queue records, or recorded until its commit.
    recorded: HashMap<u64, u64>,
}

/// A buffer not committed yet, as a save holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SavedEarly {
    pub(crate) queue_obj_id: u64,
    pub(crate) cb_obj_id: u64,
    /// Its pieces' ops, one after another.
    pub(crate) ops: Vec<u8>,
}

/// One buffer's pieces.
pub(crate) struct Early<P: Platform> {
    /// What came of them: the queue's service thread's, and a save's.
    taken: Mutex<Taken>,
    /// The pieces to record, in their order.
    waiting: Mutex<Waiting<P>>,
    /// What is recorded of them, held while a piece is walked.
    recording: Mutex<Option<Recording<P>>>,
}

/// The ops of a buffer's pieces as they came.
#[derive(Default)]
struct Taken {
    ops: Vec<u8>,
    /// How many of their first bytes were handed to its recording; the others are walked at its
    /// commit.
    recorded: usize,
    /// The pieces from now on are kept, not recorded.
    ended: bool,
    /// A piece did not follow those before it, or was past what the queue keeps: the buffer
    /// fails at its commit, and none of its ops is kept.
    broken: bool,
}

struct Waiting<P: Platform> {
    pieces: VecDeque<Piece<P>>,
    /// A job of the lane's records them, or is to.
    job: bool,
}

/// A piece to record: its ops, and what stood as it was taken.
struct Piece<P: Platform> {
    ops: Vec<u8>,
    views: Vec<View<P>>,
}

/// A buffer's pieces recorded, in a command buffer not committed.
pub(super) struct Recording<P: Platform> {
    /// The handle they are walked on, whose notes the buffer's commit takes over
    /// ([`GraphicsDecoder::take_over`]).
    pub(super) decoder: GraphicsDecoder<P>,
    /// The encoder their ops left open. Ahead of its command buffer, which outlives it.
    pub(super) encoder: Option<OpenEncoder<P>>,
    pub(super) cb: Option<P::CommandBuffer>,
    /// The command buffer's place among its queue's.
    pub(super) place: Option<InFlight>,
    /// How long their walks took.
    pub(super) walked: Duration,
    /// How the first of them that was not carried out ended.
    pub(super) fault: Option<RaiseResult<DecodeError>>,
    /// How many textures its process's buffers had changed before its first piece was taken
    /// ([`super::own_copy::Places::changes`]).
    changes: u64,
}

impl<P: Platform> Drop for Recording<P> {
    /// An encoder left open is ended before its command buffer goes, as Metal asserts on one
    /// released without its end.
    fn drop(&mut self) {
        if let Some(open) = self.encoder.take() {
            end_abandoned(open);
        }
    }
}

impl<P: Platform> Recording<P> {
    /// Walks `piece` into its command buffer. Nothing after a fault is walked.
    fn walk(&mut self, piece: Piece<P>) {
        let Some(cb) = self.cb.as_mut().filter(|_| self.fault.is_none()) else {
            return;
        };
        let decoder = &self.decoder;
        let began = decoder.platform.clock().now_mono();
        decoder.name_through(piece.views);
        decoder.find_named(&piece.ops);
        let (mut events, mut split) = (EventOps::default(), None);
        let encoder = &mut self.encoder;
        let walked =
            refusing(|| decoder.walk_open(&piece.ops, cb, encoder, &mut events, &mut split));
        self.fault = match walked {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(Ok(e)),
            Err(raise) => Some(Err(raise)),
        };
        decoder.name_through(Vec::new());
        let took = (decoder.platform.clock().now_mono()).saturating_duration_since(began);
        self.walked = self.walked.saturating_add(took);
    }
}

/// Whether the ops of a piece record the same before the buffer's commit as at it (the module
/// doc); false too for one with an op the walk cannot step past, which the commit's walk reports.
pub(crate) fn records(mut ops: &[u8]) -> bool {
    while !ops.is_empty() {
        let Some((tag, _, len)) = next_op(ops) else {
            return false;
        };
        let taken = match op_group(tag) {
            RGFX_OP_GROUP_FRAMING => matches!(
                tag,
                RGFX_OP_ENCODER_BEGIN_RENDER | RGFX_OP_ENCODER_END | RGFX_OP_UPLOADS_WRITTEN
            ),
            RGFX_OP_GROUP_RENDER => !matches!(
                tag,
                RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER
                    | RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT
            ),
            _ => false,
        };
        if !taken {
            return false;
        }
        ops = &ops[len..];
    }
    true
}

/// The bytes of ops the pieces of the `COMMAND_BUFFER` `message` hold, by its `PIECES_BEFORE`;
/// `None` for a buffer of no pieces. Read among the ops before its first encoder's.
pub(crate) fn pieces_before(message: &[u8]) -> Option<u64> {
    let ops = message.get(RGFX_COMMAND_BUFFER_OPS_OFFSET as usize..)?;
    (op_bodies(ops))
        .take_while(|(tag, _)| {
            op_group(*tag) == RGFX_OP_GROUP_FRAMING
                && !matches!(*tag, RGFX_OP_ENCODER_BEGIN_RENDER | RGFX_OP_ENCODER_END)
        })
        .find(|(tag, _)| *tag == RGFX_OP_PIECES_BEFORE)
        .and_then(|(_, body)| read::<RgfxOpPiecesBefore>(body))
        .map(|pieces| pieces.op_bytes)
}

impl<P: Platform> Default for EarlyBuffers<P> {
    fn default() -> Self {
        EarlyBuffers {
            open: Mutex::new(Open {
                buffers: HashMap::new(),
                recorded: HashMap::new(),
            }),
        }
    }
}

impl<P: Platform> Early<P> {
    /// A buffer whose pieces hold `ops` so far, none recorded.
    fn holding(ops: Vec<u8>) -> Early<P> {
        Early {
            taken: Mutex::new(Taken {
                ended: !ops.is_empty(),
                ops,
                ..Taken::default()
            }),
            waiting: Mutex::new(Waiting {
                pieces: VecDeque::new(),
                job: false,
            }),
            recording: Mutex::new(None),
        }
    }

    /// Records the pieces waiting, on the lane, until none is.
    pub(crate) fn record(&self) {
        loop {
            // Each taken and walked with the recording held, so the commit, which takes the
            // recording, finds every piece walked or waiting.
            let mut recording = self.recording.lock();
            let Some(recording) = recording.as_mut() else {
                return;
            };
            let next = {
                let mut waiting = self.waiting.lock();
                let next = waiting.pieces.pop_front();
                waiting.job = next.is_some();
                next
            };
            let Some(piece) = next else {
                return;
            };
            recording.walk(piece);
        }
    }

    /// Whether no piece waits to be recorded and none is being recorded: the commit then waits for
    /// no walk of another thread's, and walks none of them itself.
    pub(crate) fn idle(&self) -> bool {
        self.waiting.lock().pieces.is_empty() && self.recording.try_lock().is_some()
    }

    /// What is recorded of the buffer, at its commit, each piece still waiting walked here first;
    /// `None` where none was.
    pub(super) fn finish(&self) -> Option<Recording<P>> {
        let (mut recording, waiting) = {
            let mut recording = self.recording.lock();
            (
                recording.take()?,
                std::mem::take(&mut self.waiting.lock().pieces),
            )
        };
        for piece in waiting {
            recording.walk(piece);
        }
        RECORDED.count();
        Some(recording)
    }

    /// The ops recorded, where the buffer is to record them again at its commit: `changes`, its
    /// process's changed textures at its place, says that one was changed since its first piece.
    /// Lets go of what is recorded then.
    pub(super) fn outdated(&self, changes: u64) -> Option<Vec<u8>> {
        let outdated = (self.recording.lock().as_ref()).is_some_and(|r| r.changes != changes);
        outdated.then(|| {
            reims_vgpu_vulkan::answer::count_measure(RECORDED_AGAIN);
            self.drop_recording();
            std::mem::take(&mut self.taken.lock().ops)
        })
    }

    /// Lets go of what is recorded, once the walk under way has ended.
    fn drop_recording(&self) {
        let recorded = {
            let mut recording = self.recording.lock();
            self.waiting.lock().pieces.clear();
            recording.take()
        };
        let _ = refusing(|| {
            drop(recorded);
            Ok(())
        });
    }
}

impl<P: Platform> EarlyBuffers<P> {
    /// Takes the ops of `piece` of a buffer of queue `queue`, on the queue's service thread, with
    /// `decoder` a handle of the piece's own; `compiles` whether they name a pipeline still
    /// compiling. The buffer and its queue's lane, where a job of the lane's is to be made that
    /// records it ([`Early::record`]); `None` where one is under way already, or the piece is kept
    /// for the buffer's commit, or its context has closed.
    pub(crate) fn take(
        &self,
        decoder: &GraphicsDecoder<P>,
        queue: u64,
        piece: &RgfxCommandBufferPiece,
        ops: Vec<u8>,
        compiles: bool,
    ) -> Option<(Arc<Early<P>>, Arc<Lane>)> {
        // Ahead of the view, so no change its ops do not see is missed.
        let changes = (decoder.context_state(context_of(queue)))?.places.changes();
        // The view its ops name through is taken at this look, so before what it names can go.
        let lane = Arc::clone(&decoder.queue_counts(queue)?.lane);
        let mut open = self.open.lock();
        // A close marks its context closed before it drops the buffers here ([`Self::close`]).
        if decoder.closed_since() {
            return None;
        }
        let of = (queue, piece.cb_obj_id);
        // What the queue's buffers hold with this piece. A new buffer past the bound is not kept,
        // so its commit finds none.
        let (mut buffers, mut bytes) = (0, ops.len());
        for (&(q, _), early) in &open.buffers {
            if q == queue {
                buffers += 1;
                bytes = bytes.saturating_add(early.taken.lock().ops.len());
            }
        }
        let known = open.buffers.contains_key(&of);
        let fits = bytes <= RGFX_PIECED_BYTES_MAX.to_usize();
        if !known && (!fits || buffers >= RGFX_PIECED_BUFFERS_MAX) {
            return None;
        }
        let made = || Arc::new(Early::holding(Vec::new()));
        let early = Arc::clone(open.buffers.entry(of).or_insert_with(made));
        let mut taken = early.taken.lock();
        if taken.broken || !fits || piece.before != taken.ops.len().to_u64() {
            taken.broken = true;
            taken.ops = Vec::new();
            return None;
        }
        let first = taken.ops.is_empty();
        taken.ops.extend_from_slice(&ops);
        if first {
            let free = !open.recorded.contains_key(&queue);
            let recording = (free && !compiles && records(&ops))
                .then(|| decoder.recording(queue, changes))
                .flatten();
            if recording.is_some() {
                open.recorded.insert(queue, piece.cb_obj_id);
            }
            taken.ended = recording.is_none();
            *early.recording.lock() = recording;
        }
        drop(open);
        taken.ended = taken.ended || compiles || !records(&ops);
        if taken.ended {
            return None;
        }
        taken.recorded = taken.ops.len();
        drop(taken);
        let views = decoder.take_views();
        let mut waiting = early.waiting.lock();
        waiting.pieces.push_back(Piece { ops, views });
        let made = std::mem::replace(&mut waiting.job, true);
        drop(waiting);
        (!made).then_some((early, lane))
    }

    /// Buffer `cb_obj_id` of `queue`, no longer kept here.
    fn remove(&self, queue: u64, cb_obj_id: u64) -> Option<Arc<Early<P>>> {
        let mut open = self.open.lock();
        if open.recorded.get(&queue) == Some(&cb_obj_id) {
            open.recorded.remove(&queue);
        }
        open.buffers.remove(&(queue, cb_obj_id))
    }

    /// The `COMMAND_BUFFER` `message` came on `queue`'s ring: `message` with the ops of its pieces
    /// that are not recorded ahead of its own, and the buffer, for its walk
    /// ([`Begun::pieces`](super::Begun::pieces)). `message` as it is for one of no pieces, and with
    /// no buffer where what came of its pieces is not what it says: its walk then faults at its
    /// `PIECES_BEFORE`.
    pub(crate) fn commit(
        &self,
        queue: u64,
        mut message: Vec<u8>,
    ) -> (Vec<u8>, Option<Arc<Early<P>>>) {
        let (Some(before), Some(m)) =
            (pieces_before(&message), read::<RgfxCommandBuffer>(&message))
        else {
            return (message, None);
        };
        let Some(early) = self.remove(queue, m.cb_obj_id) else {
            return (message, None);
        };
        let kept = {
            let mut taken = early.taken.lock();
            if taken.broken || taken.ops.len().to_u64() != before {
                drop(taken);
                early.drop_recording();
                return (message, None);
            }
            let recorded = taken.recorded;
            // The ops recorded stay with the buffer, for [`Early::outdated`].
            taken.ops.split_off(recorded)
        };
        if !kept.is_empty() {
            let mut whole = m;
            let added = u32::try_from(kept.len()).unwrap_or(u32::MAX);
            whole.header.size = whole.header.size.saturating_add(added);
            whole.op_bytes = whole.op_bytes.saturating_add(kept.len().to_u64());
            let at = RGFX_COMMAND_BUFFER_OPS_OFFSET.to_usize();
            message.splice(at..at, kept);
            message[..size_of::<RgfxCommandBuffer>()].copy_from_slice(whole.as_bytes());
        }
        (message, Some(early))
    }

    /// Whether every op of the pieces of the `COMMAND_BUFFER` `message` of `queue`'s ring was handed
    /// to its recording, so its message alone holds what its begin may wait for; true for a buffer
    /// of no pieces. On a doorbell's thread, or the queue's as it takes the message: false where a
    /// lock is taken, each tried, and nothing is allocated.
    pub(crate) fn recorded_whole(&self, queue: u64, message: &[u8]) -> bool {
        let Some(before) = pieces_before(message) else {
            return true;
        };
        let (Some(m), Some(open)) = (read::<RgfxCommandBuffer>(message), self.open.try_lock())
        else {
            return false;
        };
        let taken = (open.buffers.get(&(queue, m.cb_obj_id))).and_then(|e| e.taken.try_lock());
        taken.is_some_and(|taken| {
            let bytes = taken.ops.len();
            !taken.broken && taken.recorded == bytes && bytes.to_u64() == before
        })
    }

    /// Buffer `cb_obj_id` of `queue` will not be committed.
    pub(crate) fn abandon(&self, queue: u64, cb_obj_id: u64) {
        if let Some(early) = self.remove(queue, cb_obj_id) {
            early.drop_recording();
        }
    }

    /// Lets go of every buffer of the queues `ended` picks: a queue's destroy, its context's close
    /// or a reset, after which no piece of them is taken.
    pub(crate) fn end(&self, ended: impl Fn(u64) -> bool) {
        let gone: Vec<Arc<Early<P>>> = {
            let mut open = self.open.lock();
            open.recorded.retain(|&queue, _| !ended(queue));
            let gone = (open.buffers).extract_if(|&(queue, _), _| ended(queue));
            gone.map(|(_, early)| early).collect()
        };
        for early in gone {
            early.drop_recording();
        }
    }

    /// Lets go of every buffer of context `context`, which was marked closed first.
    pub(crate) fn close(&self, context: u32) {
        self.end(|queue| context_of(queue) == context);
    }

    /// Ends every buffer's recording, for a save, with the rings stopped: their pieces' ops are
    /// walked at their commits, here or in the process that loads them.
    pub(crate) fn end_recordings(&self) {
        let all: Vec<Arc<Early<P>>> = {
            let mut open = self.open.lock();
            open.recorded.clear();
            open.buffers.values().map(Arc::clone).collect()
        };
        for early in all {
            {
                let mut taken = early.taken.lock();
                taken.ended = true;
                taken.recorded = 0;
            }
            early.drop_recording();
        }
    }

    /// The buffers a save writes, by their queue and id; one that fails at its commit has no ops,
    /// and fails there after a load too.
    pub(crate) fn saved(&self) -> Vec<SavedEarly> {
        let open = self.open.lock();
        let mut saved: Vec<SavedEarly> = (open.buffers.iter())
            .map(|(&(queue_obj_id, cb_obj_id), early)| SavedEarly {
                queue_obj_id,
                cb_obj_id,
                ops: early.taken.lock().ops.clone(),
            })
            .collect();
        saved.sort_by_key(|early| (early.queue_obj_id, early.cb_obj_id));
        saved
    }

    /// Keeps `saved`, a save's, for their commits.
    pub(crate) fn restore(&self, saved: &[SavedEarly]) {
        let mut open = self.open.lock();
        for early in saved {
            let of = (early.queue_obj_id, early.cb_obj_id);
            let held = Arc::new(Early::holding(early.ops.clone()));
            open.buffers.insert(of, held);
        }
    }

    /// How many buffers are kept, and how many of them recorded (for the tests).
    #[cfg(test)]
    pub(crate) fn counts(&self) -> (usize, usize) {
        let open = self.open.lock();
        (open.buffers.len(), open.recorded.len())
    }
}

impl<P: Platform> GraphicsDecoder<P> {
    /// A recording of a buffer of queue `queue`, for the pieces it is about to take, begun with
    /// `changes` of its process's textures changed: `None` where the queue has no room for one
    /// ([`TAKE_IN_FLIGHT_MAX`]) or makes no command buffer.
    fn recording(&self, queue: u64, changes: u64) -> Option<Recording<P>> {
        let counts = self.queue_counts(queue)?;
        let Some(ObjHandle::CommandQueue(of)) = self.named(queue) else {
            return None;
        };
        let made = counts.in_flight.load(std::sync::atomic::Ordering::Acquire);
        if made >= TAKE_IN_FLIGHT_MAX {
            return None;
        }
        let cb = of.command_buffer()?;
        Some(Recording {
            decoder: self.for_pieces(queue),
            encoder: None,
            cb: Some(cb),
            place: Some(InFlight::new(
                &counts.in_flight,
                &counts.out,
                &self.shared.stands,
            )),
            walked: Duration::ZERO,
            fault: None,
            changes,
        })
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_BEGIN_VIDEO,
        RGFX_OP_QUEUE_BARRIER, RGFX_OP_SIGNAL_EVENT, RGFX_OP_SURFACE_USE, RGFX_OP_WAIT_EVENT,
    };
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::testkit::calllog::Arg;
    use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;

    use super::super::Sinks;
    use super::super::cmdbuf::tests::{
        command_buffer_message, draw_ops, op, pass_of, render_ops, setup,
    };
    use super::*;

    const QUEUE: u64 = 1;
    const BUFFER: u64 = 100;

    /// A decoder of context 0's queue 1, and the buffers it keeps.
    struct Rig {
        p: Arc<FakePlatform>,
        dec: GraphicsDecoder<FakePlatform>,
        early: EarlyBuffers<FakePlatform>,
    }

    impl Rig {
        fn new() -> Rig {
            let (p, mut dec) = setup();
            dec.set_context(Some(0));
            Rig {
                p,
                dec,
                early: EarlyBuffers::default(),
            }
        }

        /// Takes `ops` as the piece of buffer `cb_obj_id` after its `before` bytes, recorded here
        /// where a job of the lane's would record it. Whether it was.
        fn piece(&self, cb_obj_id: u64, before: usize, ops: &[u8], compiles: bool) -> bool {
            let piece = RgfxCommandBufferPiece {
                cb_obj_id,
                before: before as u64,
                op_bytes: ops.len() as u32,
                ..RgfxCommandBufferPiece::default()
            };
            let decoder = self.dec.sender(Some(0), Sinks::default());
            let taken = (self.early).take(&decoder, QUEUE, &piece, ops.to_vec(), compiles);
            let recorded = taken.is_some();
            if let Some((early, _)) = taken {
                early.record();
            }
            recorded
        }

        /// Carries out the `COMMAND_BUFFER` of buffer `cb_obj_id`, whose pieces hold `before`
        /// bytes and which holds `ops` itself, as its queue's service thread and lane do: its
        /// answer.
        fn commit(&mut self, cb_obj_id: u64, before: usize, ops: &[u8]) -> String {
            let pieces = RgfxOpPiecesBefore {
                op_bytes: before as u64,
            };
            let ops = [op(RGFX_OP_PIECES_BEFORE, pieces.as_bytes()), ops.to_vec()].concat();
            let message = command_buffer_message(cb_obj_id, 1, &ops);
            let (message, early) = self.early.commit(QUEUE, message);
            let device = self.p.device();
            self.dec.end_message();
            let begun = refusing(|| self.dec.begin_command_buffer(&device, &message, None));
            let answer = match begun {
                Ok(Ok(mut begun)) => {
                    if let Some(early) = early {
                        begun.pieces(early);
                    }
                    refusing(|| self.dec.finish_command_buffer(&device, &message, begun))
                }
                Ok(Err(e)) => Ok(Err(e)),
                Err(raise) => Err(raise),
            };
            self.dec.end_message();
            format!("{answer:?}")
        }

        fn count(&self, sel: &str) -> usize {
            self.p.call_log().calls_to(sel).len()
        }

        /// The command buffers queue 1 holds made and not completed.
        fn in_flight(&self) -> usize {
            let decoder = self.dec.sender(Some(0), Sinks::default());
            let counts = decoder.queue_counts(QUEUE).unwrap();
            counts.in_flight.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    /// The ops of `ops` one by one.
    fn each(mut ops: &[u8]) -> Vec<Vec<u8>> {
        let mut each = Vec::new();
        while let Some((_, _, len)) = next_op(ops) {
            each.push(ops[..len].to_vec());
            ops = &ops[len..];
        }
        each
    }

    /// What the platform is sent for a buffer of `ops`: whole, or in pieces that end after each op
    /// `cuts` counts, the rest in its message, and its answer. The `commandBuffer` the begin of a
    /// buffer of pieces makes and drops empty is left out.
    fn sent(ops: &[u8], cuts: &[usize]) -> (String, Vec<(&'static str, Vec<Arg>)>, usize) {
        let mut rig = Rig::new();
        let device = rig.p.device();
        let mark = rig.p.call_log().mark();
        let answer = if cuts.is_empty() {
            let message = command_buffer_message(BUFFER, 1, ops);
            format!("{:?}", refusing(|| rig.dec.decode(&device, &message)))
        } else {
            let each = each(ops);
            let (mut before, mut from) = (0, 0);
            for &cut in cuts {
                let piece = each[from..cut].concat();
                rig.piece(BUFFER, before, &piece, false);
                before += piece.len();
                from = cut;
            }
            rig.commit(BUFFER, before, &each[from..].concat())
        };
        let encoders = rig.count("renderCommandEncoderWithDescriptor:");
        rig.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(rig.in_flight(), 0, "a command buffer of it is still held");
        assert_eq!(rig.early.counts(), (0, 0));
        let calls = rig.p.call_log().since(mark).into_iter();
        let calls = calls.filter(|c| c.sel != "commandBuffer");
        let calls = calls.map(|c| (c.sel, c.args)).collect();
        (answer, calls, encoders)
    }

    /// A buffer sent in pieces is the platform's calls, with their arguments and in their order,
    /// that one sent whole is, and its answer, wherever its pieces end: inside a pass, between two
    /// and after its last op
    #[test]
    fn a_buffer_in_pieces_is_submitted_as_the_whole() {
        let draws: Vec<u8> = (0..70).flat_map(|k| draw_ops(2, 16 * k, 3 * k)).collect();
        let ops = [render_ops(), pass_of(&draws), render_ops()].concat();
        let n = each(&ops).len();
        let whole = sent(&ops, &[]);
        assert_eq!(whole.0, "Ok(Ok(()))");
        for cuts in [
            vec![1],
            vec![4, 9],
            vec![9, 40, 41, 100],
            (1..n).collect(),
            vec![n],
        ] {
            assert_eq!(sent(&ops, &cuts), whole, "cut after {cuts:?}");
        }
    }

    /// Each op that would not record the same before the commit ends the recording at its piece,
    /// and so does a pipeline still compiling: what came before it stays recorded, and it and the
    /// ops after it are walked at the commit, in their place
    #[test]
    fn a_piece_that_cannot_be_recorded_early_waits_for_the_commit() {
        for tag in [
            RGFX_OP_RENDER_EXECUTE_COMMANDS_IN_BUFFER,
            RGFX_OP_RENDER_EXECUTE_COMMANDS_INDIRECT,
            RGFX_OP_ENCODER_BEGIN_BLIT,
            RGFX_OP_ENCODER_BEGIN_COMPUTE,
            RGFX_OP_ENCODER_BEGIN_VIDEO,
            RGFX_OP_SIGNAL_EVENT,
            RGFX_OP_WAIT_EVENT,
            RGFX_OP_QUEUE_BARRIER,
            RGFX_OP_SURFACE_USE,
            RGFX_OP_PIECES_BEFORE,
            0x2000,
        ] {
            assert!(!records(&op(tag, &[0; 64])), "op {tag:#x}");
        }
        assert!(records(&render_ops()));
        assert!(!records(&render_ops()[..12]), "an op cut short");

        // A blit encoder between two passes, in the second of four pieces.
        let blit = [
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(RGFX_OP_ENCODER_END, &[]),
        ];
        let ops = [render_ops(), blit.concat(), render_ops(), render_ops()].concat();
        let pass = each(&render_ops()).len();
        let whole = sent(&ops, &[]);
        assert_eq!(whole.0, "Ok(Ok(()))");
        assert_eq!(whole.2, 3);
        assert_eq!(sent(&ops, &[pass, pass + 2, 2 * pass + 2]), whole);
        let mut rig = Rig::new();
        let pass = render_ops();
        assert!(rig.piece(BUFFER, 0, &pass, false));
        assert!(!rig.piece(BUFFER, pass.len(), &blit.concat(), false));
        let before = pass.len() + blit.concat().len();
        assert!(!rig.piece(BUFFER, before, &pass, false));
        assert_eq!(rig.count("renderCommandEncoderWithDescriptor:"), 1);
        assert_eq!(rig.count("blitCommandEncoder"), 0);
        assert_eq!(rig.commit(BUFFER, before + pass.len(), &[]), "Ok(Ok(()))");
        assert_eq!(rig.count("renderCommandEncoderWithDescriptor:"), 2);

        // A pipeline still compiling, named by the first piece: nothing is recorded.
        let mut rig = Rig::new();
        assert!(!rig.piece(BUFFER, 0, &pass, true));
        assert!(!rig.piece(BUFFER, pass.len(), &pass, false));
        assert_eq!(rig.count("commandBuffer"), 0);
        assert_eq!(rig.commit(BUFFER, 2 * pass.len(), &pass), "Ok(Ok(()))");
        assert_eq!(rig.count("renderCommandEncoderWithDescriptor:"), 3);
    }

    /// A buffer abandoned inside a pass, or whose queue, context or device ends, leaves nothing:
    /// its encoder is ended, its command buffer dropped, uncommitted, and its place among its
    /// queue's given back; and the queue's next buffer is recorded in its turn. A queue records one
    /// at a time
    #[test]
    fn an_abandoned_buffer_leaves_nothing_behind() {
        let whole = render_ops();
        let open = &whole[..whole.len() - 8];
        type End = fn(&EarlyBuffers<FakePlatform>);
        let ends: [End; 4] = [
            |early| early.abandon(QUEUE, BUFFER),
            |early| early.end(|queue| queue == QUEUE),
            |early| early.close(0),
            |early| early.end(|_| true),
        ];
        for end in ends {
            let mut rig = Rig::new();
            assert!(rig.piece(BUFFER, 0, open, false));
            assert!(
                !rig.piece(BUFFER + 1, 0, open, false),
                "a second recorded beside it"
            );
            rig.early.abandon(QUEUE, BUFFER + 1);
            assert_eq!((rig.early.counts(), rig.in_flight()), ((1, 1), 1));
            end(&rig.early);
            assert_eq!((rig.early.counts(), rig.in_flight()), ((0, 0), 0));
            assert_eq!(rig.count("endEncoding"), 1);
            assert_eq!(rig.count("commit"), 0);
            assert!(rig.piece(BUFFER + 2, 0, &whole, false));
            assert_eq!(rig.commit(BUFFER + 2, whole.len(), &whole), "Ok(Ok(()))");
            assert_eq!(rig.count("commit"), 1);
        }
    }

    /// A fault of a piece's ops shows at its buffer's commit alone, as the fault of the same op in
    /// a buffer sent whole does, and nothing after it reaches the platform; a buffer sent beside it
    /// goes on. A piece that does not follow those before it, and a message that counts other
    /// pieces than came, fail the buffer there too
    #[test]
    fn a_piece_s_fault_shows_at_the_commit() {
        // The second draw names a buffer the process does not hold.
        let draws = [draw_ops(2, 0, 0), draw_ops(77, 0, 0), draw_ops(2, 16, 3)].concat();
        let ops = pass_of(&draws);
        let whole = sent(&ops, &[]);
        assert!(whole.0.starts_with("Err("), "{}", whole.0);
        for cuts in [vec![3], vec![6], vec![6, 7]] {
            assert_eq!(sent(&ops, &cuts), whole, "cut after {cuts:?}");
        }
        let pass = render_ops();
        let faults = |answer: &str| answer.starts_with("Err(") && answer.contains("PIECES_BEFORE");
        let mut rig = Rig::new();
        assert!(rig.piece(BUFFER, 0, &pass, false));
        assert!(!rig.piece(BUFFER, 8, &pass, false));
        let answer = rig.commit(BUFFER, 2 * pass.len(), &[]);
        assert!(faults(&answer), "{answer}");
        assert!(rig.piece(BUFFER + 1, 0, &pass, false));
        let answer = rig.commit(BUFFER + 1, 8, &[]);
        assert!(faults(&answer), "{answer}");
        let answer = rig.commit(BUFFER + 2, 8, &[]);
        assert!(faults(&answer), "no piece came: {answer}");
        assert_eq!((rig.early.counts(), rig.in_flight()), ((0, 0), 0));
        assert_eq!(rig.count("commit"), 0);
    }

    /// What a queue keeps of buffers never committed is bounded: one more buffer than it may have,
    /// and one whose pieces hold more bytes than it may, is not kept, and fails at its commit,
    /// while the others are carried out
    #[test]
    fn a_queue_keeps_a_bounded_number_and_size_of_open_buffers() {
        let pass = render_ops();
        let faults = |answer: &str| answer.starts_with("Err(") && answer.contains("PIECES_BEFORE");
        let max = u64::from(RGFX_PIECED_BUFFERS_MAX);
        let mut rig = Rig::new();
        for k in 0..=max {
            rig.piece(BUFFER + k, 0, &pass, false);
        }
        assert_eq!(rig.early.counts(), (max.to_usize(), 1));
        let answer = rig.commit(BUFFER + max, pass.len(), &[]);
        assert!(faults(&answer), "{answer}");
        for k in 0..max {
            assert_eq!(rig.commit(BUFFER + k, pass.len(), &[]), "Ok(Ok(()))");
        }
        rig.p.world().complete_all(CompleteOn::Caller);

        // One as large as the queue may keep: no other fits beside it, nor a piece more of it.
        let one = render_ops();
        let most = RGFX_PIECED_BYTES_MAX.to_usize() / one.len();
        let large = one.repeat(most);
        rig.piece(BUFFER, 0, &large, true);
        rig.piece(BUFFER + 1, 0, &one, false);
        assert_eq!(
            rig.early.counts(),
            (1, 0),
            "a buffer past the bytes was kept"
        );
        rig.piece(BUFFER, large.len(), &one, false);
        assert_eq!(
            rig.early.saved()[0].ops.len(),
            0,
            "a failed buffer's ops stay"
        );
        let answer = rig.commit(BUFFER, large.len() + one.len(), &[]);
        assert!(faults(&answer), "{answer}");
        assert_eq!((rig.early.counts(), rig.in_flight()), ((0, 0), 0));
    }

    /// A save holds a buffer still encoded as its pieces' ops, its recording ended, and a load of
    /// it carries the buffer out whole at its commit
    #[test]
    fn a_save_keeps_a_buffer_s_pieces_for_its_commit() {
        let pass = render_ops();
        let rig = Rig::new();
        assert!(rig.piece(BUFFER, 0, &pass, false));
        rig.early.end_recordings();
        assert_eq!((rig.early.counts(), rig.in_flight()), ((1, 0), 0));
        let saved = rig.early.saved();
        assert_eq!(
            saved,
            [SavedEarly {
                queue_obj_id: QUEUE,
                cb_obj_id: BUFFER,
                ops: pass.clone(),
            }]
        );
        let loaded = Rig::new();
        loaded.early.restore(&saved);
        for mut rig in [rig, loaded] {
            // A piece that comes after it is kept too.
            assert!(!rig.piece(BUFFER, pass.len(), &pass, false));
            let made = rig.count("renderCommandEncoderWithDescriptor:");
            assert_eq!(rig.commit(BUFFER, 2 * pass.len(), &pass), "Ok(Ok(()))");
            let more = rig.count("renderCommandEncoderWithDescriptor:") - made;
            assert_eq!(more, 3);
            assert_eq!(rig.count("commit"), 1);
        }
    }

    /// On `P`: 64 squares, each in a colour of its own, drawn in one pass over a target of 64 by 64
    /// texels, whose colours a buffer of the same queue, committed right before the pass's, copies
    /// into the buffer the draws read: the target's texels. With `pieces` the pass is recorded in
    /// two, each on a thread of its own, before the copy's buffer is begun, and only its end and
    /// the read-back come with its commit.
    #[allow(clippy::disallowed_methods)] // test scaffolding: threads, and waits for the GPU's work
    fn squares<P: crate::platform::ApiPlatform>(pieces: bool) -> Vec<[u8; 4]> {
        use std::time::Instant;

        use reims_vgpu_graphics::ops::blit::{
            RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER,
            RgfxBlitOpCopyBufferToBuffer, RgfxBlitOpCopyTextureToBuffer,
        };
        use reims_vgpu_graphics::ops::render::{
            RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RGFX_OP_RENDER_SET_VERTEX_BUFFER, RgfxOpDrawPrimitives, RgfxOpSetBuffer,
            RgfxOpSetPipelineState,
        };
        use reims_vgpu_graphics::ops::{RgfxRenderPassColorAttachment, RgfxRenderPassDesc};
        use reims_vgpu_graphics::wire::{
            RGFX_CB_OK, RGFX_CMD_BUFFER_CREATE, RGFX_CMD_QUEUE_CREATE, RgfxBufferCreate,
            RgfxMsgHeader, RgfxQueueCreate,
        };
        use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
        use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
        use reims_vgpu_vulkan::core::platform::values::{RenderPipelineDesc, TextureDesc};

        use super::super::draw_cost::fixture;

        const SIDE: u64 = 64;
        const BGRA8: u64 = 80;
        const SQUARES: u64 = 64;
        let _pool = reims_vgpu_vulkan::core::work::Pool::here();
        let platform = P::process();
        let device = platform.metal_device(None).unwrap();
        let mut dec = GraphicsDecoder::<P>::new(
            Arc::clone(&platform),
            Arc::new(crate::platform::test_region(&*platform, 0x10000)),
        );
        let completed = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completed);
        dec.set_completion_sink(Arc::new(move |m| sink.lock().push((m.cb_obj_id, m.status))));
        let queue = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: QUEUE,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(dec.decode(&device, queue.as_bytes()).unwrap(), Ok(()));
        // The squares' corners, the colours the draws read, the colours to copy there, and the
        // target's texels.
        let texels = SIDE * SIDE * 4;
        for (obj_id, length) in [
            (11, SQUARES * 64),
            (12, SQUARES * 16),
            (13, SQUARES * 16),
            (14, texels),
        ] {
            let buffer = RgfxBufferCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, size_of::<RgfxBufferCreate>(), 0),
                obj_id,
                length,
                ..RgfxBufferCreate::default()
            };
            assert_eq!(dec.decode(&device, buffer.as_bytes()).unwrap(), Ok(()));
        }
        let fill = |obj_id: u64, bytes: &[u8]| {
            let Some(ObjHandle::Buffer(b)) = dec.object(obj_id) else {
                panic!("no buffer {obj_id}");
            };
            // SAFETY: a Shared buffer at least `bytes.len()` long, which no command uses yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    b.contents().as_ptr::<u8>(),
                    bytes.len(),
                );
            }
        };
        let at = |k: u64| (k % 8) as f32 * 0.25 - 1.0;
        let corners: Vec<[f32; 4]> = (0..SQUARES)
            .flat_map(|k| {
                let (x, y) = (at(k), at(k / 8));
                [(0.0, 0.0), (0.25, 0.0), (0.0, 0.25), (0.25, 0.25)]
                    .map(|(dx, dy)| [x + dx, y + dy, 0.5, 1.0])
            })
            .collect();
        fill(11, corners.as_bytes());
        fill(12, &[0; SQUARES as usize * 16]);
        let colors: Vec<[f32; 4]> = (0..SQUARES)
            .map(|k| [(k + 1) as f32 / 255.0, (2 * k) as f32 / 255.0, 1.0, 1.0])
            .collect();
        fill(13, colors.as_bytes());
        let target = platform.texture_descriptor(&TextureDesc {
            pixel_format: BGRA8,
            width: SIDE,
            height: SIDE,
            usage: 1 | 4, // ShaderRead | RenderTarget
            ..TextureDesc::default()
        });
        let target = device.new_texture(&target).unwrap();
        dec.insert(4, ObjHandle::Texture(target)).unwrap();
        let pipeline = device
            .new_render_pipeline_state(&RenderPipelineDesc {
                label: None,
                vertex: &fixture::<P>(&device, "render_vbuf"),
                fragment: &fixture::<P>(&device, "render_color"),
                color0_pixel_format: BGRA8,
                resource_index: None,
            })
            .unwrap()
            .unwrap();
        dec.insert(5, ObjHandle::RenderPipeline(pipeline)).unwrap();
        dec.set_context(Some(0));

        let mut begin = RgfxRenderPassDesc {
            color_count: 1,
            ..RgfxRenderPassDesc::default()
        }
        .as_bytes()
        .to_vec();
        begin.extend_from_slice(
            RgfxRenderPassColorAttachment {
                texture_obj_id: 4,
                load_action: 2,  // Clear
                store_action: 1, // Store
                ..RgfxRenderPassColorAttachment::default()
            }
            .as_bytes(),
        );
        let mut first = op(RGFX_OP_ENCODER_BEGIN_RENDER, &begin);
        first.extend(op(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            RgfxOpSetPipelineState { pipeline_obj_id: 5 }.as_bytes(),
        ));
        let mut second = Vec::new();
        for k in 0..SQUARES {
            let ops = if k < 40 { &mut first } else { &mut second };
            for (buffer_obj_id, offset, index) in [(11, 64 * k, 0), (12, 16 * k, 1)] {
                let bind = RgfxOpSetBuffer {
                    buffer_obj_id,
                    offset,
                    index,
                };
                ops.extend(op(RGFX_OP_RENDER_SET_VERTEX_BUFFER, bind.as_bytes()));
            }
            let draw = RgfxOpDrawPrimitives {
                primitive_type: 4, // TriangleStrip
                vertex_start: 0,
                vertex_count: 4,
            };
            ops.extend(op(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()));
        }
        let read = RgfxBlitOpCopyTextureToBuffer {
            source_texture_obj_id: 4,
            destination_buffer_obj_id: 14,
            source_size_width: SIDE,
            source_size_height: SIDE,
            source_size_depth: 1,
            destination_bytes_per_row: SIDE * 4,
            destination_bytes_per_image: texels,
            ..RgfxBlitOpCopyTextureToBuffer::default()
        };
        let last = [
            op(RGFX_OP_ENCODER_END, &[]),
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, read.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();

        let early = EarlyBuffers::<P>::default();
        let mut before = 0;
        for ops in [&first, &second].into_iter().filter(|_| pieces) {
            let piece = RgfxCommandBufferPiece {
                cb_obj_id: BUFFER,
                before,
                op_bytes: ops.len() as u32,
                ..RgfxCommandBufferPiece::default()
            };
            before += ops.len() as u64;
            let decoder = dec.sender(Some(0), Sinks::default());
            let taken = early.take(&decoder, QUEUE, &piece, ops.to_vec(), false);
            let (recorded, _) = taken.expect("a piece of a pass is recorded");
            std::thread::scope(|on| {
                on.spawn(|| {
                    let _pool = reims_vgpu_vulkan::core::work::Pool::here();
                    recorded.record();
                });
            });
        }

        let copy = RgfxBlitOpCopyBufferToBuffer {
            source_buffer_obj_id: 13,
            destination_buffer_obj_id: 12,
            source_offset: 0,
            destination_offset: 0,
            size: SQUARES * 16,
        };
        let ops = [
            op(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op(RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER, copy.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ];
        let message = command_buffer_message(BUFFER + 1, 1, &ops.concat());
        assert_eq!(dec.decode(&device, &message).unwrap(), Ok(()));
        let ops = if !pieces {
            [first, second, last].concat()
        } else {
            let pieces = RgfxOpPiecesBefore { op_bytes: before };
            [op(RGFX_OP_PIECES_BEFORE, pieces.as_bytes()), last].concat()
        };
        let message = command_buffer_message(BUFFER, 2, &ops);
        let (message, early) = early.commit(QUEUE, message);
        assert_eq!(early.is_some(), pieces);
        dec.end_message();
        let begun = refusing(|| dec.begin_command_buffer(&device, &message, None));
        let mut begun = begun.unwrap().unwrap();
        if let Some(early) = early {
            begun.pieces(early);
        }
        let finished = refusing(|| dec.finish_command_buffer(&device, &message, begun));
        assert_eq!(finished.unwrap(), Ok(()));
        dec.end_message();
        let start = Instant::now();
        while completed.lock().len() < 2 {
            assert!(start.elapsed() < Duration::from_secs(10), "never finished");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            *completed.lock(),
            [(BUFFER + 1, RGFX_CB_OK), (BUFFER, RGFX_CB_OK)]
        );
        let Some(ObjHandle::Buffer(out)) = dec.object(14) else {
            panic!("no buffer 14");
        };
        // SAFETY: a Shared buffer of `texels` bytes, read after the copy into it finished.
        let bytes =
            unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), texels as usize) };
        bytes.as_chunks::<4>().0.to_vec()
    }

    /// On rt, a pass recorded before a buffer its queue commits in between, on other threads than
    /// the one that commits it, draws what the pass sent whole draws: each draw reads what the
    /// buffer committed in between wrote, as the guest's queue orders the two
    #[test]
    fn on_vulkan_a_pass_recorded_early_draws_what_the_buffers_committed_before_it_wrote() {
        type Rt = reims_vgpu_vulkan::RtPlatform;
        let whole = squares::<Rt>(false);
        for k in 0..64usize {
            // Square k's middle texel; rows run down from the top, squares up from the bottom.
            let texel = whole[(63 - (k / 8 * 8 + 4)) * 64 + k % 8 * 8 + 4];
            assert_eq!(texel, [255, 2 * k as u8, k as u8 + 1, 255], "square {k}");
        }
        assert!(
            squares::<Rt>(true) == whole,
            "the pass in pieces drew other texels"
        );
    }
}
