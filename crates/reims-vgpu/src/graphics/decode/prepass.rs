//! A command buffer's dispatch pre-pass: what its compute dispatches make at their first use,
//! made ahead of its walk on the device's compile threads.
//!
//! Where the platform makes a kernel's pipeline per dispatch shape (the rt platform: the state's
//! make lowers every variant, but a kernel's `VkPipeline` depends on the threadgroup size, the
//! threadgroup memory lengths, the imageblock size and the grid's tiles, which come with each
//! dispatch), the first dispatch of each shape made it on the walk's thread, and the buffer's
//! commit, and its process's wait for it, waited the make out. The pre-pass reads a buffer's
//! dispatches before its walk, and hands each pipeline not handed before to the compile pool
//! (`CompileKind::Prepass`, `graphics::compile`, "Turns"), whose threads make it
//! ([`ComputePipeline::prepare_dispatch`]) while the walk goes on; a dispatch then finds it made,
//! or waits for the one thread making it.
//!
//! - **Where it reads.** On the queue's service thread as it begins the buffer, where what the
//!   read finds may have the buffer walked there (below, "Whether every dispatch is made"): one
//!   walked in its turn, or a short one. Any other buffer, which goes to its lane whatever the
//!   read finds, is read as its job starts there, before its walk, so the queue's next take waits
//!   for none of the read: a read takes about 0.3 us a dispatch (`graphics.rs`'s
//!   `begin_command_buffer`). Two jobs of one queue's lane may read at once, so the compiles of
//!   one queue may be handed in either order; the memo below is the device's, locked, so each key
//!   is still handed once, and a buffer's walk makes, at its first dispatch, the shapes its own
//!   read handed that no thread took, which its read handed before the walk began.
//! - **What it reads.** Each compute encoder's `dispatchThreads`, `dispatchThreadgroups` and
//!   indirect `dispatchThreadgroups`, in stream order, with the compute state set before it, the
//!   threadgroup memory lengths its encoder set before it (each index once, in the order first
//!   set, at its last length) and the imageblock size it set last (`setImageblockWidth:height:`;
//!   1 by 1 where it set none, `IMAGEBLOCK_UNSET`). A size the encoder refuses leaves its size
//!   as it was, where the read takes the guest's: the rt platform answers no key of a dispatch at
//!   such a size of a kernel that reaches an imageblock, so it hands nothing (below), and the walk
//!   makes its pipeline. Not read: a dispatch with no state set, or of an id its view of the
//!   table holds no compute state for (refused, or never made: the walk drops or faults it), an
//!   indirect dispatch of no buffer (the walk faults it), the indirect `dispatchThreads`, which
//!   the platform's make ahead takes no grid of, and the dispatches an indirect command buffer
//!   holds, which its own writes encode.
//! - **Each pipeline once.** The platform names the pipeline a dispatch runs by a key
//!   ([`ComputePipeline::dispatch_variant`]): dispatches of equal keys, of one compute state or of
//!   several, run one pipeline. The device keeps the last [`MEMO`] keys handed, of every state
//!   ([`Handed`]): a dispatch whose key is there hands nothing, so neither does another shape of a
//!   pipeline handed (a grid of more whole threadgroups) nor another state's dispatch of it, and
//!   once a run's pipelines are made its buffers hand nothing and the pool is given nothing. A
//!   key the platform answers made (its pipeline made at its state's make, or by a make ahead
//!   or a dispatch before) enters the memo as handed and hands nothing: it takes no place of
//!   the buffer's [`MOST`] and gives the pool nothing. A key not made is handed as above. A
//!   dispatch with no key, one the platform would make nothing for, hands nothing, counted
//!   (`dispatch-prepass-no-variant`). A buffer hands [`MOST`] at the most, as many keys as the
//!   memo holds; the rest are counted (`dispatch-prepass-past-most`) and left to the walk.
//! - **One memo for the device.** The rt platform's key is of the kernel's compiled content,
//!   which every state of one kernel shares with its `VkPipeline`s, and names no other content's
//!   pipeline even once its own is gone. So one memo serves every state: the states the guest's
//!   processes each make of one kernel hand its pipelines once between them, not once a state,
//!   and the memo's bound holds its memory whatever the number of states. It forgets the oldest
//!   key first: a key of a pipeline gone stays until then, and a key forgotten and met again is
//!   handed once more, where the platform finds it made and returns.
//! - **The walk waits for none of it.** Each shape is one compile of the pool's, taken in the
//!   order handed by the first free thread. The walk waits for no thread to take one: it makes
//!   those no thread took by its first dispatch itself (below), and a thread that takes one later
//!   finds it made.
//! - **The walk makes the rest.** At its first dispatch, the walk's thread makes the shapes no
//!   compile thread took yet, one after another in the order handed ([`Untaken`]), beside the
//!   compile threads making those they took; then it dispatches, finding each shape made or
//!   waiting for the thread making it. Each shape handed is of one of the buffer's dispatches,
//!   whose commit waits for it in any case, so its makes run on one thread more, instead of the
//!   walk waiting at each dispatch whose shape is still queued. The makes it ran are counted
//!   (`dispatch-prepass-made-on-walk`), and a walk that ran any logs them at debug. Without it,
//!   a cold boot's dispatches waited 1044.5 ms in 31 waits for their pipelines before the
//!   desktop came up: 659.9 ms in 16 waits at makes running on a compile thread, which took the
//!   boot's 52 makes ahead three at a time, after 4265.6 ms of queueing in all, and 384.6 ms in
//!   15 at makes the walk ran itself, one at each dispatch, while the compile threads were idle,
//!   those of the 15 shapes past the 32 a buffer then handed at the most, of one buffer of 452
//!   dispatches with 47 new shapes (an RTX 2080, m3-max-65818; measured).
//! - **Closed at the walk's end.** Right after the buffer's walk and commit, before the message's
//!   views of the table close, the pre-pass is closed ([`Prepass::close`]): the shapes no thread
//!   took are dropped (`dispatch-prepass-dropped`), and the walk's thread waits for those being
//!   made. So nothing the pre-pass holds outlives the views: a compute state the guest destroyed
//!   during the walk is let go of as without the pre-pass, where its view closes, and the indices
//!   it gives back go back in their order. A shape still being made at the walk's end is one the
//!   walk did not dispatch (a binding the platform refused, or the walk refused or faulted before
//!   it), or did a moment before; each walk end that waited is counted
//!   (`dispatch-prepass-waited`, with its nanoseconds, `dispatch-prepass-wait-ns`, and the
//!   longest, `dispatch-prepass-wait-max-ns`), and its first of each kind, the walk's end, logged
//!   at info.
//! - **Not across a reset.** A reset of the device ends the wait of a walk's end at once, as it
//!   begins, as it ends the walks' other waits (`super::Decoders::resetting`, [`Closes`]): the
//!   walk, which holds the reset's gate to its end, then goes on, so the reset waits for no make
//!   in the process through the gate, as it waits for no compile (`graphics::compile`). The makes
//!   still running go on on their threads, each holding its compute state until it ends; the
//!   reset drops the guest's objects meanwhile.
//! - **Nothing the guest sees changes.** A make ahead reports nothing: every result, error and
//!   value is its dispatch's own, decided in the walk as before; only how soon the walk has it
//!   changes. One the platform refuses with a death ends there, logged ([`Prepass::job`]), and
//!   counts as ended ([`Making`]), so the walk's end waits for it no longer.
//! - **Whether every dispatch is made.** The read also says whether each dispatch it read runs a
//!   pipeline the platform answered made, and the buffer runs no compute command it does not read
//!   (an indirect `dispatchThreads`, or an indirect command buffer's commands): such a buffer's
//!   walk waits for no make, nor for a stage's fill (`reims_vgpu_vulkan::core::platform::stage`),
//!   which only a pipeline not made can be refused for. Only such a buffer is walked on its
//!   queue's service thread, which takes the queue's next messages once it is done
//!   (`graphics.rs`'s `carry_out`); any other goes to its queue's lane, whose thread steps out of
//!   the lane's walks while it waits (`decode::lane`).
//! - **Before the buffer is answered.** A buffer that uses an IOSurface is read before its begin
//!   where a compute state it names never ran with nothing to make ([`Entry::dispatched`],
//!   [`GraphicsDecoder::read_before_answer`]). Where a dispatch's pipeline is not made, it is
//!   answered as one that names a pipeline still compiling: once the make has ended
//!   (`super::cmdbuf`, "Submission"). A state is noted once a read of a buffer that names it finds
//!   nothing to make, so a process whose states all ran pays a look at a flag a state set, and
//!   none of the read. A later new shape of a noted state is not looked for: its buffer is
//!   answered as it is taken, as before.
//! - **What a make ahead made**, in the compile's end line where that line is on
//!   (`graphics::compile`, "The compile in flight"): the platform's key of the pipeline
//!   ([`ComputePipeline::dispatch_variant`], as the platform's `Debug` writes it) and the shape it
//!   was made for: the threadgroup size, the threadgroup memory lengths, the imageblock size and
//!   the grid, as the read took them ([`made_text`]). A diagnostic, read and written only where
//!   the line is on: a reader makes the same pipeline again from them, apart from the guest.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use reims_vgpu_graphics::ops::compute::{
    RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS, RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT,
    RGFX_OP_COMPUTE_DISPATCH_THREADS, RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER,
    RGFX_OP_COMPUTE_EXECUTE_COMMANDS_INDIRECT, RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
    RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH, RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH,
    RgfxComputeOpDispatchThreadgroups, RgfxComputeOpDispatchThreadgroupsIndirect,
    RgfxComputeOpDispatchThreads, RgfxComputeOpSetComputePipelineState,
    RgfxComputeOpSetImageblockWidth, RgfxComputeOpSetThreadgroupMemoryLength,
};
use reims_vgpu_graphics::ops::{
    RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_ORDER, RgfxCommandBuffer,
};
use reims_vgpu_vulkan::core::platform::compute::{Dispatch, IMAGEBLOCK_UNSET};
use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::platform::resource::ComputePipeline;
use reims_vgpu_vulkan::core::platform::types::MtlSize;
use reims_vgpu_vulkan::core::platform::{Handle, Platform};
use reims_vgpu_vulkan::core::raise::{RaiseResult, refusals};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};

use super::super::compile::{NotedJob, made_line_on};
use super::cmdbuf::{op_bodies, ops_of};
use super::tables::Entry;
use super::{DecodeError, GraphicsDecoder, ObjHandle, context_of, read};

/// Whether the op stream `ops` uses an IOSurface: a `SURFACE_ORDER`, which comes before its first
/// encoder. So does one that follows an upload of its process's, which names the upload there.
pub(crate) fn orders_surfaces(ops: &[u8]) -> bool {
    (op_bodies(ops))
        .take_while(|(tag, _)| *tag != RGFX_OP_ENCODER_BEGIN_COMPUTE)
        .any(|(tag, _)| tag == RGFX_OP_SURFACE_ORDER)
}

/// The compute states the op stream `ops` sets, in stream order.
pub(crate) fn states_named(ops: &[u8]) -> impl Iterator<Item = u64> + '_ {
    (op_bodies(ops))
        .filter(|(tag, _)| *tag == RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE)
        .filter_map(|(_, body)| read::<RgfxComputeOpSetComputePipelineState>(body))
        .map(|op| op.pipeline_obj_id)
        .filter(|&id| id != 0)
}

/// The most shapes one command buffer hands over: as many keys as the device's memo holds
/// ([`MEMO`]), past which a buffer's later keys would push its first out.
pub(crate) const MOST: usize = MEMO;

/// The most keys of pipelines handed that the device remembers, of every compute state
/// ([`Handed`]). A pipeline whose key it forgot is handed again at its next dispatch, one make
/// ahead that finds it made.
pub(crate) const MEMO: usize = 1024;

/// The target of the pre-pass's lines.
const LOG_TARGET: &str = "reims_vgpu::graphics::prepass";

/// Codes counted ([`reims_vgpu_vulkan::answer::count_measure`]).
const HANDED: &str = "dispatch-prepass-handed";
const NO_VARIANT: &str = "dispatch-prepass-no-variant";
const PAST_MOST: &str = "dispatch-prepass-past-most";
const DROPPED: &str = "dispatch-prepass-dropped";
const MADE_ON_WALK: &str = "dispatch-prepass-made-on-walk";
const WAITED: &str = "dispatch-prepass-waited";
const WAIT_NS: &str = "dispatch-prepass-wait-ns";
const WAIT_MAX_NS: &str = "dispatch-prepass-wait-max-ns";

/// The longest wait a walk's end counted, in nanoseconds.
static WAIT_MOST: AtomicU64 = AtomicU64::new(0);

/// A dispatch's shape: its arguments as the platform's make ahead takes them.
#[derive(Debug)]
struct Shape {
    dispatch: Dispatch,
    threads: MtlSize,
    lengths: Box<[(u64, u64)]>,
    imageblock: [u64; 2],
}

/// The keys of the pipelines the device's pre-passes handed, the latest [`MEMO`], of every
/// compute state (the module doc, "Each pipeline once" and "One memo for the device").
pub(crate) struct Handed<V>(Mutex<Memo<V>>);

/// [`Handed`]'s keys, and the order they were handed in.
struct Memo<V> {
    keys: HashSet<V>,
    order: VecDeque<V>,
}

impl<V> Default for Handed<V> {
    fn default() -> Self {
        Handed(Mutex::new(Memo {
            keys: HashSet::new(),
            order: VecDeque::new(),
        }))
    }
}

impl<V: Copy + Eq + Hash> Handed<V> {
    /// Whether `key` was not handed since the latest [`MEMO`]: where it was not, and `note`, it is
    /// noted as handed now, the oldest past [`MEMO`] forgotten.
    fn is_new(&self, key: V, note: bool) -> bool {
        let mut memo = self.0.lock();
        if memo.keys.contains(&key) {
            return false;
        }
        if note {
            if memo.order.len() == MEMO
                && let Some(oldest) = memo.order.pop_front()
            {
                memo.keys.remove(&oldest);
            }
            memo.order.push_back(key);
            memo.keys.insert(key);
        }
        true
    }
}

/// A shape handed over: the compute state it is of, by its handle and its guest id.
struct Item<P: Platform> {
    state: P::ComputePipeline,
    obj_id: u64,
    shape: Shape,
}

/// What a running make is of, for the line of a walk's end that waits for it.
#[derive(Clone, Copy, Debug)]
struct Running {
    /// Its number among its pre-pass's makes, which its end names: the makes of one compute state
    /// run together.
    n: u64,
    obj_id: u64,
    dispatch: Dispatch,
    threads: MtlSize,
}

/// What a command buffer's pre-pass and the compile threads share.
struct Shared<P: Platform> {
    state: Mutex<State<P>>,
    /// Notified as the last make running ends once the pre-pass is closed, and as a reset of the
    /// device begins while the close waits ([`Closes::cut`]).
    ended: Condvar,
}

/// The shapes not taken yet, in the order handed, those being made, and whether the walk's end
/// closed the pre-pass.
struct State<P: Platform> {
    items: VecDeque<Item<P>>,
    /// The makes begun so far: the next one's number.
    begun: u64,
    running: Vec<Running>,
    closed: bool,
}

/// How a command buffer's walk ended, as its pre-pass's close names it: the kind of the line of a
/// close that waited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalkEnd {
    /// It was walked and committed: a shape still being made is one a dispatch skipped (the
    /// platform refused a binding of its) or reached a moment before.
    Committed,
    /// It was not carried out ([`DecodeError`]), before the dispatches still being made.
    Refused,
    /// A raise ended it, before them.
    Faulted,
    /// It was never walked: its work was dropped unrun.
    Unwalked,
}

impl WalkEnd {
    /// How the walk whose result is `outcome` ended.
    pub(crate) fn of(outcome: &RaiseResult<Result<(), DecodeError>>) -> WalkEnd {
        match outcome {
            Ok(Ok(())) => WalkEnd::Committed,
            Ok(Err(_)) => WalkEnd::Refused,
            Err(_) => WalkEnd::Faulted,
        }
    }
}

impl fmt::Display for WalkEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            WalkEnd::Committed => "committed",
            WalkEnd::Refused => "refused",
            WalkEnd::Faulted => "faulted",
            WalkEnd::Unwalked => "unwalked",
        })
    }
}

/// A command buffer's pre-pass, held by its walk, which closes it at its end ([`Self::close`]);
/// dropped unclosed, it closes as a walk that never ran ([`WalkEnd::Unwalked`]).
pub(crate) struct Prepass<P: Platform> {
    shared: Arc<Shared<P>>,
    /// The decoder's, whose resets end the close's wait ([`Closes`]).
    decoder: Arc<super::Shared<P>>,
    cb_obj_id: u64,
    handed: usize,
    closed: bool,
}

impl<P: Platform> Prepass<P> {
    /// The guest's id of its command buffer.
    pub(crate) fn cb_obj_id(&self) -> u64 {
        self.cb_obj_id
    }

    /// How many shapes it handed over: one compile of the pool's each.
    pub(crate) fn handed(&self) -> usize {
        self.handed
    }

    /// One compile of the pool's: the next shape no thread took yet, made on the calling thread,
    /// or nothing, where none is left or the pre-pass is closed; noting what it made for the
    /// compile's end line, where that line is on (the module doc, "What a make ahead made"). An
    /// entry of its own on the compile thread, in a refusal scope, as a create's compile is: a
    /// death in the make refuses it alone, logged, and its dispatch makes the pipeline itself.
    pub(crate) fn job(&self) -> NotedJob {
        let shared = Arc::clone(&self.shared);
        let cb_obj_id = self.cb_obj_id;
        Box::new(move || {
            crate::entry::run(|| {
                let made = refusals::refusing(|| make_next(&shared, made_line_on()));
                made.unwrap_or_else(|refusal| {
                    log::warn!(
                        target: LOG_TARGET, kind:% = refusal;
                        "a pipeline of command buffer {cb_obj_id:#x}'s dispatches was not made \
                         ahead, its make refused: {refusal}"
                    );
                    None
                })
                .flatten()
            })
        })
    }

    /// The shapes no thread took yet, for the walk to make at its first dispatch (the module
    /// doc, "The walk makes the rest").
    pub(crate) fn untaken(&self) -> Untaken<P> {
        Untaken {
            shared: Arc::clone(&self.shared),
            cb_obj_id: self.cb_obj_id,
        }
    }

    /// The walk's end, `end`: the shapes no thread took are dropped, and the calling thread waits
    /// for those being made, the wait counted and its first line of each kind logged, timed with
    /// `now` (the module doc, "Closed at the walk's end").
    pub(crate) fn close(mut self, end: WalkEnd, now: impl Fn() -> MonoTime) {
        self.close_as(end, &now);
    }

    fn close_as(&mut self, end: WalkEnd, now: &dyn Fn() -> MonoTime) {
        if self.closed {
            return;
        }
        self.closed = true;
        let mut state = self.shared.state.lock();
        state.closed = true;
        let untaken = std::mem::take(&mut state.items);
        let waited = (!state.running.is_empty()).then(|| (now(), state.running.clone()));
        let cut = waited.is_some() && self.wait_running(&mut state);
        drop(state);
        reims_vgpu_vulkan::answer::count_measure_by(DROPPED, untaken.len() as u64);
        drop(untaken);
        let Some((began, running)) = waited else {
            return;
        };
        let took = now().saturating_duration_since(began);
        let ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        reims_vgpu_vulkan::answer::count_measure(WAITED);
        reims_vgpu_vulkan::answer::count_measure_by(WAIT_NS, ns);
        let was = WAIT_MOST.fetch_max(ns, Ordering::Relaxed);
        reims_vgpu_vulkan::answer::count_measure_by(WAIT_MAX_NS, ns.saturating_sub(was));
        let first = running[0];
        let reset = match cut {
            true => ", until the device's reset ended the wait",
            false => "",
        };
        log::info!(
            target: LOG_TARGET, kind:% = end;
            "command buffer {:#x}'s walk ended ({end}) with {} of its dispatches still being made \
             ahead, the first of compute state {:#x} ({:?}, {}x{}x{} threads a threadgroup): its \
             thread waited {:.1} µs for them{}",
            self.cb_obj_id,
            running.len(),
            first.obj_id,
            first.dispatch,
            first.threads.width,
            first.threads.height,
            first.threads.depth,
            took.as_secs_f64() * 1e6,
            reset,
        );
    }

    /// Waits, with the pre-pass's lock `state` let go of meanwhile, until no make runs, or a reset
    /// of the device is under way or came since the wait began, which ends it at once (the module
    /// doc, "Not across a reset"): whether a reset ended it.
    fn wait_running(&self, state: &mut MutexGuard<'_, State<P>>) -> bool {
        let cancel = &self.decoder.commit_cancel;
        let begun = cancel.now();
        let closes = &self.decoder.prepass_closes;
        closes.waiting(&self.shared);
        let cut = loop {
            if state.running.is_empty() {
                break false;
            }
            if cancel.cut_since(begun) {
                break true;
            }
            self.shared.ended.wait(state);
        };
        closes.done(&self.shared);
        cut
    }
}

/// The pre-passes whose close waits for makes still running, of the decoder's command buffers,
/// for a reset of the device to wake as it begins ([`Self::cut`]): a close's wait ends where a
/// reset is under way or came since it began ([`Prepass::close`]).
pub(crate) struct Closes<P: Platform>(Mutex<Vec<Weak<Shared<P>>>>);

impl<P: Platform> Default for Closes<P> {
    fn default() -> Self {
        Closes(Mutex::new(Vec::new()))
    }
}

impl<P: Platform> Closes<P> {
    /// A close of `shared`'s waits.
    fn waiting(&self, shared: &Arc<Shared<P>>) {
        self.0.lock().push(Arc::downgrade(shared));
    }

    /// The close of `shared`'s wait has ended.
    fn done(&self, shared: &Arc<Shared<P>>) {
        let shared = Arc::downgrade(shared);
        self.0.lock().retain(|w| !w.ptr_eq(&shared));
    }

    /// How many closes wait (for the tests).
    #[cfg(test)]
    pub(crate) fn waiting_now(&self) -> usize {
        self.0.lock().len()
    }

    /// A reset of the device began, its cancel's count moved (`super::Decoders::resetting`):
    /// every close waiting wakes, under its pre-pass's lock, so one that looked at the count
    /// before it moved is waiting by then, and finds the reset.
    pub(crate) fn cut(&self) {
        let waiting: Vec<Arc<Shared<P>>> = self.0.lock().iter().filter_map(Weak::upgrade).collect();
        for shared in waiting {
            drop(shared.state.lock());
            shared.ended.notify_all();
        }
    }
}

impl<P: Platform> Drop for Prepass<P> {
    fn drop(&mut self) {
        // Dropped with the work of a walk that never ran, where no clock is at hand: its wait
        // is counted, not timed.
        self.close_as(WalkEnd::Unwalked, &MonoTime::default);
    }
}

/// What a command buffer's walk makes of its pre-pass at its first dispatch ([`Prepass::untaken`]):
/// the shapes no thread took yet. It holds the pre-pass's queue, whose shapes its close takes
/// from it, so nothing of them outlives the close however long it is kept.
pub(crate) struct Untaken<P: Platform> {
    shared: Arc<Shared<P>>,
    cb_obj_id: u64,
}

impl<P: Platform> Untaken<P> {
    /// Makes each shape no thread took yet on the calling thread, the walk's, in the order handed,
    /// until none is left or the pre-pass is closed; the makes are counted, and logged at debug
    /// with their time, read with `now`.
    pub(crate) fn make(self, now: impl Fn() -> MonoTime) {
        let began = now();
        let mut made = 0u64;
        while make_next(&self.shared, false).is_some() {
            made += 1;
        }
        if made == 0 {
            return;
        }
        reims_vgpu_vulkan::answer::count_measure_by(MADE_ON_WALK, made);
        log::debug!(
            target: LOG_TARGET,
            "command buffer {:#x}'s walk made {made} of its dispatches' pipelines no compile \
             thread took, in {:.1} ms",
            self.cb_obj_id,
            now().saturating_duration_since(began).as_secs_f64() * 1e3,
        );
    }
}

/// A make running, `n` of its pre-pass's, until this drops, its make done or unwound: it counts
/// as ended then, and the last one wakes a close that waits.
struct Making<'a, P: Platform> {
    shared: &'a Shared<P>,
    n: u64,
}

impl<P: Platform> Drop for Making<'_, P> {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock();
        state.running.retain(|r| r.n != self.n);
        if state.closed && state.running.is_empty() {
            self.shared.ended.notify_all();
        }
    }
}

/// A compile of the pool's ([`Prepass::job`]), or one of the walk's ([`Untaken::make`]): the next
/// shape no thread took, made here, and let go of before it counts as ended, so a close that
/// waited for it holds none of it; `None` where there was none, else, where `note`, what it made
/// ([`made_text`]).
fn make_next<P: Platform>(shared: &Shared<P>, note: bool) -> Option<Option<String>> {
    let mut state = shared.state.lock();
    if state.closed {
        return None;
    }
    let item = state.items.pop_front()?;
    let n = state.begun;
    state.begun += 1;
    let running = Running {
        n,
        obj_id: item.obj_id,
        dispatch: item.shape.dispatch,
        threads: item.shape.threads,
    };
    state.running.push(running);
    drop(state);
    let making = Making { shared, n };
    // Let go of before the make counts as ended, returned or unwound.
    let Item {
        state: pipeline,
        shape,
        ..
    } = item;
    pipeline.prepare_dispatch(
        shape.dispatch,
        shape.threads,
        &shape.lengths,
        shape.imageblock,
    );
    let made = note.then(|| {
        let key = pipeline.dispatch_variant(
            shape.dispatch,
            shape.threads,
            &shape.lengths,
            shape.imageblock,
        );
        made_text(key.map(|(key, _)| key), &shape)
    });
    drop((pipeline, shape));
    drop(making);
    Some(made)
}

/// What a make ahead made, for the compile's end line (the module doc, "What a make ahead
/// made"): the platform's key of the pipeline, `none` where it answers none, and `shape`.
fn made_text<V: fmt::Debug>(key: Option<V>, shape: &Shape) -> String {
    let size = |s: MtlSize| format!("{}x{}x{}", s.width, s.height, s.depth);
    let grid = match shape.dispatch {
        Dispatch::Threads(s) => format!("{} threads", size(s)),
        Dispatch::Threadgroups(s) => format!("{} threadgroups", size(s)),
        Dispatch::ThreadgroupsIndirect => "indirect threadgroups".to_owned(),
    };
    let lengths = match shape.lengths.is_empty() {
        true => "none".to_owned(),
        false => (shape.lengths.iter())
            .map(|(index, length)| format!("{index}: {length}"))
            .collect::<Vec<_>>()
            .join(", "),
    };
    format!(
        "made: key {}; threadgroup {}, threadgroup memory {lengths}, imageblock {}x{}, grid \
         {grid}",
        key.map_or_else(|| "none".to_owned(), |key| format!("{key:?}")),
        size(shape.threads),
        shape.imageblock[0],
        shape.imageblock[1],
    )
}

/// A command buffer's dispatches as its pre-pass read them ([`GraphicsDecoder::prepass`]).
pub(crate) struct Ahead<P: Platform> {
    /// The shapes it hands over, where it hands any.
    pub(crate) prepass: Option<Prepass<P>>,
    /// Every dispatch it read runs a pipeline the platform answered made, and it runs no compute
    /// command the read skips (the module doc, "Whether every dispatch is made"): false for a
    /// message the read cannot read.
    pub(crate) made: bool,
    /// A dispatch it read runs a pipeline the platform names and answered not made: its walk waits
    /// for that make. False where only `made`'s other reasons hold.
    pub(crate) unmade: bool,
}

impl<P: Platform> GraphicsDecoder<P> {
    /// The pre-pass of the `COMMAND_BUFFER` `message` (the module doc): the shapes of its
    /// dispatches whose pipelines no buffer handed before, read through the message's views of the
    /// table, and whether every dispatch it runs is made.
    pub(crate) fn prepass(&self, message: &[u8]) -> Ahead<P> {
        let unread = Ahead {
            prepass: None,
            made: false,
            unmade: false,
        };
        let Some(m) = read::<RgfxCommandBuffer>(message) else {
            return unread;
        };
        let Some(ops) = ops_of(message, &m) else {
            return unread;
        };
        let (mut made, mut unmade) = (true, false);
        // The compute states it names that no buffer ran with nothing to make.
        let mut first: Vec<&Entry<P>> = Vec::new();
        let mut items = VecDeque::new();
        let mut state: Option<(u64, &Entry<P>)> = None;
        let mut lengths: Vec<(u64, u64)> = Vec::new();
        let mut imageblock = IMAGEBLOCK_UNSET;
        // The last dispatch's state, dispatch and threads, while the lengths and the imageblock
        // size stay as they were: a run of the same dispatch looks its key up once.
        let mut last: Option<(u64, Dispatch, MtlSize)> = None;
        let mut past_most = 0u64;
        let mut no_variant = 0u64;
        for (tag, body) in op_bodies(ops) {
            let dispatch = match tag {
                RGFX_OP_ENCODER_BEGIN_COMPUTE | RGFX_OP_ENCODER_END => {
                    state = None;
                    lengths.clear();
                    imageblock = IMAGEBLOCK_UNSET;
                    last = None;
                    None
                }
                RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE => {
                    state = read::<RgfxComputeOpSetComputePipelineState>(body)
                        .map(|op| op.pipeline_obj_id)
                        .filter(|&id| id != 0)
                        .and_then(|id| Some(id).zip(self.entry(id)))
                        .filter(|(_, e)| matches!(e.handle, ObjHandle::ComputePipeline(_)));
                    first.extend(
                        state
                            .map(|(_, e)| e)
                            .filter(|e| !e.dispatched.load(Ordering::Relaxed)),
                    );
                    None
                }
                RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH => {
                    if let Some(op) = read::<RgfxComputeOpSetThreadgroupMemoryLength>(body) {
                        match lengths.iter_mut().find(|(index, _)| *index == op.index) {
                            Some((_, length)) => *length = op.length,
                            None => lengths.push((op.index, op.length)),
                        }
                        last = None;
                    }
                    None
                }
                RGFX_OP_COMPUTE_SET_IMAGEBLOCK_WIDTH => {
                    if let Some(op) = read::<RgfxComputeOpSetImageblockWidth>(body) {
                        imageblock = [op.width, op.height];
                        last = None;
                    }
                    None
                }
                RGFX_OP_COMPUTE_DISPATCH_THREADS => {
                    read::<RgfxComputeOpDispatchThreads>(body).map(|op| {
                        let grid = MtlSize::new(op.grid_width, op.grid_height, op.grid_depth);
                        let threads =
                            MtlSize::new(op.threads_width, op.threads_height, op.threads_depth);
                        (Dispatch::Threads(grid), threads)
                    })
                }
                RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS => {
                    read::<RgfxComputeOpDispatchThreadgroups>(body).map(|op| {
                        let groups = MtlSize::new(
                            op.threadgroups_width,
                            op.threadgroups_height,
                            op.threadgroups_depth,
                        );
                        let threads =
                            MtlSize::new(op.threads_width, op.threads_height, op.threads_depth);
                        (Dispatch::Threadgroups(groups), threads)
                    })
                }
                RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT => {
                    read::<RgfxComputeOpDispatchThreadgroupsIndirect>(body)
                        .filter(|op| op.indirect_buffer_obj_id != 0)
                        .map(|op| {
                            let threads =
                                MtlSize::new(op.threads_width, op.threads_height, op.threads_depth);
                            (Dispatch::ThreadgroupsIndirect, threads)
                        })
                }
                RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER
                | RGFX_OP_COMPUTE_EXECUTE_COMMANDS_INDIRECT => {
                    made = false;
                    None
                }
                _ => None,
            };
            let (Some((dispatch, threads)), Some((obj_id, entry))) = (dispatch, state) else {
                continue;
            };
            if last == Some((obj_id, dispatch, threads)) {
                continue;
            }
            last = Some((obj_id, dispatch, threads));
            let ObjHandle::ComputePipeline(handle) = &entry.handle else {
                continue;
            };
            let variant = handle.dispatch_variant(dispatch, threads, &lengths, imageblock);
            let Some((key, is_made)) = variant else {
                made = false;
                no_variant += 1;
                continue;
            };
            made &= is_made;
            unmade |= !is_made;
            if is_made {
                // Made already: noted as handed, with no slot of the buffer's and no compile.
                self.shared.handed.is_new(key, true);
                continue;
            }
            let room = items.len() < MOST;
            if !self.shared.handed.is_new(key, room) {
                continue;
            }
            if !room {
                past_most += 1;
                continue;
            }
            let shape = Shape {
                dispatch,
                threads,
                lengths: lengths.as_slice().into(),
                imageblock,
            };
            items.push_back(Item {
                state: handle.clone_ref(),
                obj_id,
                shape,
            });
        }
        if !unmade {
            for state in first {
                state.dispatched.store(true, Ordering::Relaxed);
            }
        }
        reims_vgpu_vulkan::answer::count_measure_by(PAST_MOST, past_most);
        reims_vgpu_vulkan::answer::count_measure_by(NO_VARIANT, no_variant);
        if items.is_empty() {
            return Ahead {
                prepass: None,
                made,
                unmade,
            };
        }
        let handed = items.len();
        reims_vgpu_vulkan::answer::count_measure_by(HANDED, handed as u64);
        let prepass = Some(Prepass {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    items,
                    begun: 0,
                    running: Vec::new(),
                    closed: false,
                }),
                ended: Condvar::new(),
            }),
            decoder: Arc::clone(&self.shared),
            cb_obj_id: m.cb_obj_id,
            handed,
            closed: false,
        });
        Ahead {
            prepass,
            made,
            unmade,
        }
    }

    /// [`Self::prepass`] of the command buffer `message` before its begin, where its answer may
    /// have to wait for a dispatch's make: it uses an IOSurface and names a compute state that
    /// never ran with nothing to make (the module doc, "Before the buffer is answered"). `None`
    /// for any other, which is read after its begin or on its lane as before.
    pub(crate) fn read_before_answer(&self, message: &[u8]) -> Option<Ahead<P>> {
        let m = read::<RgfxCommandBuffer>(message)?;
        let ops = ops_of(message, &m)?;
        let mut states = states_named(ops).peekable();
        if !orders_surfaces(ops) || states.peek().is_none() {
            return None;
        }
        // No view of the table is taken for the look alone.
        let context = self.context_state(context_of(m.queue_obj_id))?;
        (context.try_all_dispatched(states) != Some(true)).then(|| self.prepass(message))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A make ahead's text names the platform's key as its `Debug` writes it, then the shape: the
    /// threadgroup size, each threadgroup memory length by its index, the imageblock size and the
    /// grid; `none` for a key the platform answers none of, and for no lengths
    #[test]
    fn a_make_ahead_s_text_names_its_key_and_its_shape() {
        let size = |width, height, depth| MtlSize {
            width,
            height,
            depth,
        };
        let shape = Shape {
            dispatch: Dispatch::Threadgroups(size(120, 68, 1)),
            threads: size(32, 8, 1),
            lengths: Box::new([(0, 4096), (2, 256)]),
            imageblock: IMAGEBLOCK_UNSET,
        };
        let key: (u64, [u32; 3]) = (7, [32, 8, 1]);
        assert_eq!(
            made_text(Some(key), &shape),
            "made: key (7, [32, 8, 1]); threadgroup 32x8x1, \
             threadgroup memory 0: 4096, 2: 256, imageblock 1x1, grid 120x68x1 threadgroups"
        );
        let shape = Shape {
            dispatch: Dispatch::Threads(size(1000, 1, 1)),
            threads: size(64, 1, 1),
            lengths: Box::new([]),
            imageblock: [4, 2],
        };
        assert_eq!(
            made_text(None::<u64>, &shape),
            "made: key none; threadgroup 64x1x1, threadgroup memory none, imageblock 4x2, \
             grid 1000x1x1 threads"
        );
    }
}
