//! The order of command buffers of different queues over the IOSurfaces they share
//! (`RGFX_FEATURE_SURFACE_ORDER`; docs/graphics-kext/design.md, "Surface order").
//!
//! A command buffer that holds [`RGFX_OP_SURFACE_ORDER`] names, as the bundle committed it, the
//! buffers of other queues it runs after: each surface's writers of other queues, and its readers
//! too where the buffer writes it, as the surface's shared block named them when the commit read
//! it. The host makes the buffer wait for each on the GPU, on the named queue's surface timeline:
//! a shared event each buffer of the queue that holds the op signals to its own seqno as it ends.
//! A queue's buffers signal in their ring's order, each after the work before it on the queue, so
//! the timeline at a seqno means the queue's buffers up to that one have finished. So a reader
//! waits out the writer's queue ahead of the write, as another process's read of a surface does on
//! the 5300M and the 630 (measured: docs/graphics-kext/dgpu-oracle.md, Q16 and Q48).
//!
//! - **No wait where none is needed.** A named buffer of the buffer's own queue is in its ring's
//!   order already. One the host has seen finish (its completed handler raised the queue's
//!   `done`) is a compare. Only the rest are GPU waits, which hold back none of the buffer's
//!   records, nor its queue: it gets its `CB_SUBMITTED` at its take and its `CB_SCHEDULED` at its
//!   commit, as a Mac's order of IOSurface accesses holds back none (`cmdbuf`'s `Line`); but one
//!   that names a buffer the host has not walked yet begins after that buffer is prepared, and one
//!   that comes after a decode whose planes are not yet said written begins after they are
//!   (below).
//!   Two buffers that share no surface never wait for each other, since neither names the other.
//! - **A buffer that holds no op pays nothing** but two atomic operations on its own queue's
//!   [`Marks`], with no lock: it notes itself taken, and signals only where a buffer of another
//!   queue waits past what its queue signalled ([`Marks::quiet`]).
//! - **A buffer named before the host walks it.** Each queue's ring is taken on a thread of its
//!   own, so a buffer may be taken before a buffer it names, committed earlier on another queue,
//!   is walked. Its begin then waits, on its queue's thread with no lock held, until that buffer
//!   is prepared ([`commit_order::Until::Prepared`]; [`SurfaceOrder::unwalked`],
//!   [`commit_order::wait_telling`]), before any of its uses counts among a device cache's users
//!   and before it takes its place among the commit order's tickets; then it waits on the GPU as
//!   any other. Waiting on the GPU alone, it could wait for itself: the named buffer's begin may
//!   fill a cache the buffer uses (a decode's output, for the CPU's newer generation), the fill
//!   waits on the GPU for the ends of the cache's users, the buffer among them where it was begun
//!   and finished first, and the buffer waits on the GPU for the named buffer's signal, which
//!   comes with its commit after its walk. Prepared, the named buffer's begin has returned: every
//!   use it counts is counted and every fill and GPU wait it adds is fixed, each for users
//!   counted before it, so the buffer's uses, counted after, are none of them. Its walk adds no
//!   fill but through a video op, whose waits on the CPU for a fill (`video`'s `wait_for_cache`)
//!   and landings its waiters are held for (below) need its commit: a buffer holding a video op,
//!   or begun behind one of its queue not yet committed, is prepared only by its commit
//!   ([`commit_order::CommitMark::prepare`]). Counted,
//!   with the longest; one that stands is said in the log ([`OpenWait`]). A queue the host does
//!   not hold, or a seqno its ring has not published, is not waited for so.
//! - **The begins' waits end.** Each of the order's waits is for a buffer posted before the one
//!   that waits, or begun before it: the bundle names a buffer only once a surface's slot names
//!   it, after its post, and so do `COMMIT_ORDER` and a queue's ring order; the tickets of the
//!   commit order and the users of a cache a fill follows were begun before. A buffer waiting at
//!   its begin is neither: it is not begun, and it is never answered on a doorbell's thread,
//!   which answers a buffer only where every buffer it names has finished
//!   ([`SurfaceOrder::ready`]), so it holds no ticket. It holds its queue's claim on its ring
//!   through its begin (`begin_taken`), so no later buffer of its queue is answered or taken
//!   meanwhile. So no wait of the buffer it names, posted before it, is for it, nor any wait
//!   behind that one. The same holds of a begin held for a decode's planes (below): the decode's
//!   buffer was posted before the held one, and its landing waits only for the hardware, for
//!   the session's earlier pictures and for the decode's own fill, made at its begin before the
//!   held buffer was begun, none of them for the held buffer.
//! - **Names written wrong.** A process that writes the surfaces' slots itself can name a buffer
//!   not yet posted (the bundle never does), and two buffers of two queues, of any processes, can
//!   then name each other, both published before either begins. Each begin then waits for the
//!   other to be prepared, which comes only after its begin: the two queues' service threads
//!   hold, and so do their doorbells' answers, until either queue ends (its destroy, or its
//!   context's close) or the device resets
//!   ([`commit_order::Cancel`]), which ends both waits; each buffer then goes on as one whose
//!   named queue ended does. Nothing else of the host is held: other queues' buffers, and ring 0,
//!   go on.
//! - **A buffer named before the host takes it**, on the GPU. A buffer whose named buffer was not
//!   published when its begin looked, or whose queue the host does not hold yet (from the
//!   queue's create's answer until its handle is made), may still wait for a value not yet
//!   signalled (Metal and the Vulkan platform wait for a value signalled later), and the named
//!   queue's buffer at that seqno signals it when the host takes it, whether or not it holds the
//!   op (`waited`). The waiter raises `waited` and then reads `taken`, and a buffer taken raises
//!   `taken` and then reads `waited`, each sequentially consistent, so at least one of the two
//!   sees the other.
//! - **Nothing waits for good.** A named buffer that does not run still signals: a stand-in
//!   signals at its seqno, and a buffer with none, or whose stand-in the platform refused before
//!   its commit, gets a command buffer of its own on its queue that only signals
//!   ([`SurfaceOrder::release`]). A signal decided for a buffer, or for its stand-in, whose
//!   command buffer the platform then refused before its commit is decided again
//!   ([`Marks::unsent`]): the stand-in's or the release's signal stands for it, where the order
//!   would otherwise read the queue signalled through that seqno. A queue's destroy and its
//!   context's close
//!   signal the highest value waited for of it ([`SurfaceOrder::ended`]). A queue the host does
//!   not hold, or a seqno past every one its ring has published, names no buffer and waits for
//!   nothing, so a slot a process left as it died, or one written wrong, holds nothing.
//! - **Nor across the device's reset.** The reset ends every queue's ring, so a buffer it named
//!   and the host had not taken is never taken, and nothing of its queue signals it. The
//!   control thread's reset signals each such value as it drops the queues' contexts
//!   ([`SurfaceOrder::ended`]), but the host's settle at the reset, which waits for the buffers
//!   committed before it, may come first and must not wait for that thread, which may wait for
//!   the host's lock around the reset (QEMU's BQL). So the settle first sets on the CPU each
//!   timeline of a queue the reset ended that a buffer waits for past what it signalled, to the
//!   highest value waited for ([`SurfaceOrder::release_at_reset`]). Only a queue the device's
//!   reset ended (its poster stale) is set: a queue the rebooted guest makes is a new entry with
//!   a timeline of its own, made after the control thread's reset dropped every old one
//!   ([`SurfaceOrder::reset`]), so no buffer of the rebooted guest waits on a timeline the settle
//!   set.
//! - **A signal never overtakes the queue's work.** Each value is signalled by a command buffer on
//!   the queue's own host queue, after the work committed there before it. A CPU set stands in only
//!   for a queue that makes no command buffer, or whose command buffer made only to signal the
//!   platform refused before its commit, and waits on the CPU first for the timeline to
//!   reach what the queue's committed buffers signal, so it releases no waiter before them either
//!   ([`Release::signal`]). The settle's set at the device's reset (above) waits for none of
//!   them: the work is the rebooted guest's no more, and the settle waits for all of it.
//!
//! - **Work the host starts off the command buffer waits too.** A video session's decode runs on
//!   a queue of its own as the host walks the buffer, so the buffer's GPU waits do not hold it:
//!   the host waits for the same buffers on the CPU first ([`OrderWait`]), so a decode's output
//!   lands after the reads of other queues committed before it, as any other write does.
//! - **A decode completed ahead of its end is still waited for.** A command buffer of a decode
//!   alone may post its `CB_COMPLETE` as its session's decode is done, before the picture's copy
//!   into the output's device caches has run ([`super::video::Landed`], "Completed at the
//!   decode" in its module docs). The guest's kext empties the output's slots of the buffer as it
//!   takes that record, so a buffer posted after it names nothing of the output. The host keeps
//!   each such decode by its output's blocks until its platform end ([`CompletedAhead`]), and a
//!   buffer of another queue that uses one of those blocks waits for it as for a named buffer:
//!   on the GPU at its begin, and on the CPU before work started off it; and a present of a
//!   surface in one waits for it as for a writer the guest named ([`CompletedAhead::present_writers`]),
//!   which the host's presents count done at the buffer's end, not at its record
//!   ([`super::AheadSinks`]). The decode's buffer signals its queue's timeline whether it holds
//!   the op or not. A copy of the output's device cache into its pages waits on the GPU for the
//!   caches' users' ends, the decode's buffer among them ([`super::surface_cache`]), and on the
//!   CPU as below.
//! - **A buffer named after a decode whose planes are not yet said written.** A session whose
//!   picture lands by the host's own work (VA-API's or NVDEC's, and on Windows its draw over
//!   Direct3D 11 textures) writes the output's planes off the platform's queues, and the
//!   platform's reads see that write only in the command buffers committed after the landing
//!   says it done (`SurfaceMemory`'s `external_writes_done`, the acquire, recorded ahead of every
//!   command buffer committed after it). So no command buffer that uses the output and comes
//!   after the decode is committed between the decode's start and that acquire. A GPU wait for
//!   the decode's buffer's end does not keep that: the buffer would be committed before the
//!   acquire, and read what the planes held before. The key is the decode's buffer, by its queue
//!   and seqno, as a buffer of another queue comes after it: named in its `SURFACE_ORDER`, which
//!   names surfaces, whatever shape of one the buffer binds (a plane shape or a plain one), or
//!   kept among the decodes completed ahead of their ends for a block it uses
//!   ([`CompletedAhead`]): the buffers the guest orders after the decode by its early
//!   `CB_COMPLETE` alone, which name nothing of the output. Each such decode is kept in its
//!   buffer's queue's [`Marks`] from the buffer's walk, before its commit raises the queue's
//!   mark ([`Marks::landing`]), until its session signals the decode's value, which the landing
//!   gives once the planes are said written, or once the picture ended without landing (skipped,
//!   failed, or not drawn and copied by the CPU). The buffer's begin, after the wait above, is
//!   held on its queue's thread with no lock held: until each such buffer its ring published is
//!   prepared, which a buffer holding a video op, or begun behind one of its queue not yet
//!   committed, is only by its commit ([`commit_order::CommitMark::prepare`]), so its walk has
//!   kept its decodes; then until each decode that buffer handed has its value
//!   ([`SurfaceOrder::after_decodes`]). Its `CB_SUBMITTED`, its uses among the device caches'
//!   users, its ticket and its commit all come after. Counted, those that waited for a decode's
//!   landing among them, with the longest; one that stands is said in the log
//!   ([`OpenWait`]). Nothing times it out: it ends with the session's signal, or as the queue
//!   waited for or the buffer's own ends, or the device resets. Not held here: a buffer of the
//!   decode's own queue, which its ring orders behind the decode's buffer; a buffer answered on a
//!   doorbell's thread, which has its ticket already (a doorbell answers no buffer that names a
//!   buffer not yet finished, nor one that uses a block of a decode completed ahead of its end, so
//!   such a buffer comes after no decode it is held for); and a named buffer its ring has not
//!   published and the host has not committed, which gets no order (below), counted.
//! - **A copy into the pages after a decode completed ahead.** The guest's CPU may lock the output
//!   as soon as it has the decode's early `CB_COMPLETE`, and the lock's download, the host's own
//!   command buffer, comes under the same rule: committed before the planes are said written, it
//!   would copy the picture they held before into the pages, wherever the platform keeps an
//!   exported surface's planes in images of their own beside the memory the host's video writes
//!   (`SurfaceMemory::in_place` false), and no later lock would copy the right one, the copy
//!   having taken the write. So the thread that carries a download, a release or a block named
//!   again out waits on the CPU for the decode kept for the block to have its value, before the
//!   copy is asked ([`super::GraphicsDecoder`]'s `settle_decode`), and no download that may copy
//!   is tried while one is kept. The copy's own GPU wait was for the same work, so what the wait
//!   adds is the copy's submission after it. Counted, with the longest.
//!
//! The order's state is the decoder's `surface_order` lock, a leaf: held while a buffer's waits
//! and signal are encoded, never across a platform call that may wait. A command buffer made only
//! to signal ([`Release`]) is made and committed after the lock is let go of.
//!
//! A shared event's value only rises (docs/graphics-kext/design.md, "Shared events"), so a second
//! signal of a value is harmless.
//!
//! [`RGFX_OP_SURFACE_ORDER`]: reims_vgpu_graphics::ops::RGFX_OP_SURFACE_ORDER

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_graphics::ops::RgfxSurfaceOrderWait;
use reims_vgpu_graphics::wire::{RGFX_CONTEXT_OBJ_ID_SHIFT, RgfxSurfaceWriter};
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer, CommandQueue, CompletedInfo};
use reims_vgpu_vulkan::core::platform::device::GpuDevice;
use reims_vgpu_vulkan::core::platform::event::{EventRef, SharedEvent};
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::platform::{Handle, Platform};
use reims_vgpu_vulkan::core::raise::{RaiseResult, refusals};
use reims_vgpu_vulkan::core::sync::Mutex;

use super::commit_order;

/// How long the logs of what the order did wait after the last: the first command buffer that
/// holds the op after it logs them. A summary at info comes at most once a minute, however many
/// command buffers a guest sends (docs/conventions.md).
const LOGGED_AFTER: std::time::Duration = std::time::Duration::from_secs(60);

/// What a queue's submission ring has published: the highest seqno of a message on it, taken or
/// not; `None` where the queue has ended at the device. Given by the host as the queue is made.
pub(crate) type Published = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

/// Whether the device's reset ended a queue: its poster is stale (`CompletionPoster::stale`).
/// Given by the host as the queue is made.
pub(crate) type Stale = Arc<dyn Fn() -> bool + Send + Sync>;

/// A decode a queue's buffer handed a session whose picture lands by the host's own work, from
/// another API (`super::super::video_host`): the session signals the decode's value once the
/// landing is over, after its picture's planes are said written (`SurfaceMemory`'s
/// `external_writes_done`), or once it ended without landing (the module doc, "A buffer named
/// after a decode whose planes are not yet said written").
pub(crate) trait Landing: Send + Sync {
    /// Whether the session signalled the decode's value.
    fn over(&self) -> bool;
    /// Waits on the CPU, at most `milliseconds`, for the value; whether it came.
    #[must_use]
    fn wait(&self, milliseconds: u64) -> bool;
    /// The value the session signals.
    fn value(&self) -> u64;
}

/// A [`Landing`]: the session's event and the decode's value.
pub(crate) struct DecodeLanding<P: Platform> {
    pub(crate) event: P::SharedEvent,
    pub(crate) value: u64,
}

impl<P: Platform> Landing for DecodeLanding<P> {
    fn over(&self) -> bool {
        self.event.signaled_value() >= self.value
    }

    fn wait(&self, milliseconds: u64) -> bool {
        self.event
            .wait_until_signaled_value(self.value, milliseconds)
    }

    fn value(&self) -> u64 {
        self.value
    }
}

/// One queue's marks, shared with its table entry (`tables::QueueCounts`), so a buffer that holds
/// no op reads and writes them with no lock ([`Self::quiet`]). Each only rises.
#[derive(Default)]
pub(crate) struct Marks {
    /// The highest seqno of a buffer the host took off the queue's ring.
    taken: AtomicU64,
    /// The highest seqno a buffer of another queue waits for.
    waited: AtomicU64,
    /// The highest seqno a command buffer on the queue signals; 0 for none. Raised under the
    /// order's lock, as the signal is encoded.
    signalled: AtomicU64,
    /// The highest seqno a command buffer committed on the queue signals: raised once it is
    /// committed, so a buffer that signals and is then not committed (its walk faulted) leaves it
    /// where it was.
    committed: AtomicU64,
    /// The highest seqno signalled whose command buffer has finished.
    done: AtomicU64,
    /// How far the queue's buffers have been committed, which a buffer of another queue that
    /// holds `COMMIT_ORDER` waits for ([`super::commit_order`]), and an entry removed from its
    /// context's table before they were committed ([`super::tables::Pending`]).
    pub(crate) commit: commit_order::CommitMark,
    /// How many waits of entries removed from its context's table are for its buffers' commits
    /// ([`super::tables::Pending`]): a buffer's end looks at its table only where any is.
    parked: AtomicUsize,
    /// The decodes its buffers handed sessions whose pictures land by the host's own work, by the
    /// seqno of the buffer that handed each, kept from the buffer's walk, before its commit
    /// raises `commit`, until the session signals the decode's value ([`Landing`]).
    landings: Mutex<Vec<(u64, Arc<dyn Landing>)>>,
}

impl Marks {
    /// The queue's buffer at `seqno` handed a session `landing`, walking it: kept until the
    /// session signals its value; those signalled already go.
    pub(crate) fn landing(&self, seqno: u64, landing: Arc<dyn Landing>) {
        let mut landings = self.landings.lock();
        landings.retain(|(_, l)| !l.over());
        landings.push((seqno, landing));
    }

    /// The decodes the queue's buffer at `seqno` handed sessions whose values are still to come.
    pub(crate) fn landings_at(&self, seqno: u64) -> Vec<Arc<dyn Landing>> {
        (self.landings.lock().iter())
            .filter(|(s, l)| *s == seqno && !l.over())
            .map(|(_, l)| Arc::clone(l))
            .collect()
    }

    /// An entry removed from the queue's context's table waits for one of its buffers' commits.
    pub(crate) fn park(&self) {
        self.parked.fetch_add(1, Ordering::SeqCst);
    }

    /// A wait [`Self::park`] counted is over.
    pub(crate) fn unpark(&self) {
        self.parked.fetch_sub(1, Ordering::SeqCst);
    }

    /// Whether an entry removed from the queue's context's table waits for one of its buffers'
    /// commits: read after the commit mark is raised, as the removal reads the mark after it
    /// counts its wait, so one of the two sees the other.
    pub(crate) fn has_parked(&self) -> bool {
        self.parked.load(Ordering::SeqCst) > 0
    }

    /// Notes the queue's buffer at `seqno` taken; whether it need signal nothing, for it holds no
    /// op: no buffer of another queue waits past what the queue signalled, and no signal at
    /// `seqno` was left uncommitted ([`Self::unsent`]). Where not, the buffer signals under the
    /// order's lock ([`SurfaceOrder::signal`]).
    pub(crate) fn quiet(&self, seqno: u64) -> bool {
        self.taken.fetch_max(seqno, Ordering::SeqCst);
        let waited = self.waited.load(Ordering::SeqCst);
        let signalled = self.signalled.load(Ordering::SeqCst);
        waited <= signalled && !self.unsent(seqno, signalled)
    }

    /// Whether the signal at `seqno`, which `signalled` (as read) counts, is one a command
    /// buffer encoded and the platform then refused before its commit: the buffer at `seqno`, or
    /// its stand-in, raised after its signal was decided, at a handler's add or at its commit.
    /// Its stand-in, or the release for it, signals again ([`SurfaceOrder::signal_due`]), as
    /// nothing else of the queue would: a later buffer that holds no op reads the queue signalled
    /// through `seqno`.
    fn unsent(&self, seqno: u64, signalled: u64) -> bool {
        signalled == seqno && self.committed.load(Ordering::Acquire) < seqno
    }

    /// How far the queue's buffers have got, for the log: the highest seqno the host took, the
    /// highest committed, stood in for or failed, and the highest signalled whose command buffer
    /// has finished.
    pub(crate) fn progress(&self) -> (u64, u64, u64) {
        (
            self.taken.load(Ordering::SeqCst),
            self.commit.through(),
            self.done.load(Ordering::Acquire),
        )
    }

    /// Advances all per-queue watermarks to `seqno` after snapshot restore (all pre-suspend work
    /// finished during quiesce).
    pub(crate) fn restore_watermark(&self, seqno: u64) {
        self.taken.fetch_max(seqno, Ordering::SeqCst);
        self.signalled.fetch_max(seqno, Ordering::SeqCst);
        self.committed.fetch_max(seqno, Ordering::SeqCst);
        self.done.fetch_max(seqno, Ordering::SeqCst);
        self.commit.begin(seqno);
        self.commit.raise(seqno);
    }
}

/// A signal a command buffer carries: its queue's `done` rises to `seqno` once it finishes.
pub(crate) struct Signalled {
    marks: Arc<Marks>,
    seqno: u64,
}

impl Signalled {
    /// The command buffer finished.
    pub(crate) fn finished(&self) {
        self.marks.done.fetch_max(self.seqno, Ordering::AcqRel);
    }

    /// What notes the command buffer committed, for after its commit ([`Committed::note`]).
    pub(crate) fn committed(&self) -> Committed {
        Committed {
            marks: Arc::clone(&self.marks),
            seqno: self.seqno,
        }
    }
}

/// A command buffer that signals its queue's timeline, to note once it is committed: a CPU set
/// that stands in for a later signal of the queue waits for its signal ([`Release::signal`]).
pub(crate) struct Committed {
    marks: Arc<Marks>,
    seqno: u64,
}

impl Committed {
    /// The command buffer is committed.
    pub(crate) fn note(&self) {
        self.marks.committed.fetch_max(self.seqno, Ordering::AcqRel);
    }
}

/// A signal of a queue's timeline that no buffer of the guest's carries, decided under the
/// order's lock and made after it ([`Self::signal`]).
#[must_use]
pub(crate) struct Release<P: Platform> {
    event: P::SharedEvent,
    marks: Arc<Marks>,
    value: u64,
    /// What the queue's command buffers committed when it was decided signal
    /// ([`Marks::committed`]).
    after: u64,
}

impl<P: Platform> Release<P> {
    /// Signals the timeline to its value with a command buffer of `host_queue` holding that alone,
    /// after the queue's work before it. Where there is no queue, it makes no command buffer (the
    /// platform out of memory), or the platform refuses that command buffer before its commit (a
    /// raise, or a death in its refusal scope, at its make, its signal's encode, its handler's add
    /// or its commit; logged), sets it on the CPU, once the timeline has reached what the queue's
    /// command buffers committed before the release was decided signal, as the command buffer's
    /// signal would have come after them: waiting on the CPU, with no lock held, until it has or a
    /// reset of the device comes (`cancel`), which ends every wait for another queue's buffers. A
    /// refused command buffer is never committed, so it signals nothing: without the set, a
    /// buffer of another queue waiting for the value would wait until the queue's next signal, its
    /// end or the reset.
    pub(crate) fn signal(
        self,
        host_queue: Option<&P::CommandQueue>,
        cancel: &commit_order::Cancel,
    ) -> RaiseResult<()> {
        let Release {
            event,
            marks,
            value,
            after,
        } = self;
        if let Some(queue) = host_queue {
            match super::refusing(|| signal_on::<P>(queue, &event, &marks, value)) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(raise) => log::warn!(
                    kind:% = raise;
                    "a command buffer made to signal a queue's surface timeline for a buffer that \
                     did not run was refused, and the timeline is set on the CPU: {raise}"
                ),
            }
        }
        let begun = cancel.now();
        while marks.done.load(Ordering::Acquire) < after && !cancel.cut_since(begun) {
            if event.wait_until_signaled_value(after, CPU_WAIT_SLICE_MS) {
                break;
            }
        }
        event.set_signaled_value(value);
        marks.done.fetch_max(value, Ordering::AcqRel);
        marks.committed.fetch_max(value, Ordering::AcqRel);
        Ok(())
    }
}

/// Has a command buffer of `queue` holding a signal of `event` to `value` alone signal it, after
/// the queue's work before it, raising `marks`' `done` as it ends ([`Release::signal`]); false
/// where the queue makes no command buffer.
fn signal_on<P: Platform>(
    queue: &P::CommandQueue,
    event: &P::SharedEvent,
    marks: &Arc<Marks>,
    value: u64,
) -> RaiseResult<bool> {
    let Some(cb) = queue.command_buffer() else {
        return Ok(false);
    };
    cb.encode_signal(Some(EventRef::Shared(event)), value);
    let done = Arc::clone(marks);
    // Raised as the platform sees the signal's buffer done, with no handler thread woken between.
    cb.add_completion_seen_handler(Box::new(move |_: CompletedInfo| {
        done.done.fetch_max(value, Ordering::AcqRel);
    }));
    cb.commit()?;
    marks.committed.fetch_max(value, Ordering::AcqRel);
    Ok(true)
}

/// Each of `waits` that names a buffer of another queue than `queue`: that queue and its seqno.
fn others(
    queue: u64,
    waits: impl Iterator<Item = RgfxSurfaceOrderWait>,
) -> impl Iterator<Item = (u64, u64)> {
    (waits.map(|w| (w.queue_obj_id, w.seqno))).filter(move |&(q, s)| q != queue && q != 0 && s != 0)
}

/// Raises queue `q`'s target among `targets`, one a queue, to `target`: whether it lay below.
fn raise_target(targets: &mut Vec<(u64, u64)>, q: u64, target: u64) -> bool {
    match targets.iter_mut().find(|(tq, _)| *tq == q) {
        Some((_, v)) => std::mem::replace(v, (*v).max(target)) < target,
        None => {
            targets.push((q, target));
            true
        }
    }
}

/// A wait of a command buffer for a buffer of another queue ([`SurfaceOrder::before`]), kept for
/// the work the host starts for the command buffer off it: a video session's decode
/// ([`super::GraphicsDecoder::wait_for_order_on_cpu`]).
pub(crate) struct OrderWait<P: Platform> {
    event: P::SharedEvent,
    value: u64,
    /// The marks of the queue waited for.
    marks: Arc<Marks>,
}

impl<P: Platform> OrderWait<P> {
    /// Whether the buffer waited for finished. Waits for nothing.
    pub(super) fn done(&self) -> bool {
        self.marks.done.load(Ordering::Acquire) >= self.value
            || self.event.signaled_value() >= self.value
    }

    /// Waits on the CPU, at most `milliseconds`, for the buffer waited for to finish; whether it
    /// did.
    pub(super) fn wait(&self, milliseconds: u64) -> bool {
        if self.marks.done.load(Ordering::Acquire) >= self.value {
            return true;
        }
        let began = reims_vgpu_vulkan::core::long_waits::begin();
        let done = (self.event).wait_until_signaled_value(self.value, milliseconds);
        began.end("surface-order-cpu");
        done
    }
}

/// What the order did, for the log ([`SurfaceOrder::counts`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct OrderCounts {
    /// Command buffers that held the op.
    pub(crate) buffers: u64,
    /// Waits named by them of other queues.
    pub(crate) named: u64,
    /// Of those, the GPU waits made.
    pub(crate) waits: u64,
    /// Of those, of a buffer the host had not yet taken.
    pub(crate) ahead: u64,
    /// Waits named of a queue the host does not hold, or past what its ring has published.
    pub(crate) stale: u64,
    /// Signals for buffers that did not run: a command buffer of their own, or a CPU set.
    pub(crate) released: u64,
    /// Of those, the CPU sets at the device's reset ([`SurfaceOrder::release_at_reset`]).
    pub(crate) reset_released: u64,
    /// Waits for a decode completed ahead of its end that a buffer's named waits did not cover
    /// ([`CompletedAhead`]): the buffers it held.
    pub(crate) held: u64,
    /// Begins that waited for a buffer they named that the host had not walked
    /// ([`SurfaceOrder::unwalked`]), and the longest such wait, in microseconds.
    pub(crate) begins_waited: u64,
    pub(crate) begin_wait_longest_us: u64,
    /// Begins held for a decode they come after until its picture's planes were said written
    /// ([`SurfaceOrder::after_decodes`]), of them how many waited for a decode's landing and not
    /// only for a named buffer's commit, and the longest hold, in microseconds.
    pub(crate) landing_holds: u64,
    pub(crate) landing_holds_for_planes: u64,
    pub(crate) landing_hold_longest_us: u64,
    /// Copies of a device cache into its pages held for a decode completed ahead of its end until
    /// its picture's planes were said written ([`SurfaceOrder::copy_held`]), and the longest hold, in
    /// microseconds.
    pub(crate) copy_holds: u64,
    pub(crate) copy_hold_longest_us: u64,
    /// Buffers such a begin came after that their rings had not published and the host had not
    /// committed, which held nothing ([`SurfaceOrder::after_decodes`]).
    pub(crate) unpublished: u64,
}

/// The decodes whose command buffers posted their `CB_COMPLETE` ahead of their platform end, by
/// the blocks of their outputs, until that end (the module doc, "A decode completed ahead of its
/// end is still waited for").
#[derive(Default)]
pub(crate) struct CompletedAhead {
    /// Each block's decode.
    blocks: Mutex<HashMap<u64, Ahead>>,
    /// How many blocks it holds, read with no lock, so a buffer that uses a surface finds none
    /// with an atomic load where no decode is out ahead ([`Self::waits_for`]).
    live: AtomicUsize,
    /// The longest a buffer of another queue that waited for one of them was begun before its
    /// end, in nanoseconds (diagnostics only).
    longest: AtomicU64,
    /// How many decodes' command buffers posted their completion at their decodes (diagnostics
    /// only).
    posted: AtomicU64,
    /// How many of the host's presents waited for one that the guest's writers named not
    /// (diagnostics only).
    presents: AtomicU64,
}

/// A decode in [`CompletedAhead`].
struct Ahead {
    /// Its command buffer's queue and seqno.
    queue: u64,
    seqno: u64,
    /// When the first buffer of another queue that waits for it was begun.
    since: Option<MonoTime>,
}

/// A decode's place in [`CompletedAhead`], from before its command buffer's commit until its
/// completion handler has run, which drops it.
pub(crate) struct AheadEntry<P: Platform> {
    table: Arc<CompletedAhead>,
    platform: Arc<P>,
    blocks: Vec<u64>,
    queue: u64,
    seqno: u64,
}

impl CompletedAhead {
    /// Keeps the decode of queue `queue`'s buffer at `seqno`, whose output lies in `blocks`, until
    /// the entry answered is dropped, which reads the time on `platform`'s clock. A later decode
    /// into a block takes its place there.
    pub(crate) fn enter<P: Platform>(
        self: &Arc<Self>,
        platform: &Arc<P>,
        blocks: Vec<u64>,
        queue: u64,
        seqno: u64,
    ) -> AheadEntry<P> {
        let mut map = self.blocks.lock();
        for &block in &blocks {
            let ahead = Ahead {
                queue,
                seqno,
                since: None,
            };
            if map.insert(block, ahead).is_none() {
                self.live.fetch_add(1, Ordering::AcqRel);
            }
        }
        AheadEntry {
            table: Arc::clone(self),
            platform: Arc::clone(platform),
            blocks,
            queue,
            seqno,
        }
    }

    /// Whether it keeps any decode, read with no lock.
    pub(crate) fn any(&self) -> bool {
        self.live.load(Ordering::Acquire) > 0
    }

    /// A decode's command buffer posted its completion at its decode.
    pub(crate) fn posted(&self) {
        self.posted.fetch_add(1, Ordering::Relaxed);
    }

    /// How many decodes' command buffers posted their completion at their decodes.
    pub(crate) fn posts(&self) -> u64 {
        self.posted.load(Ordering::Relaxed)
    }

    /// The writers a present of a surface in `block` waits for besides `named`, those the guest's
    /// writers record names: the decode kept there, where one is and `named` holds nothing of its
    /// queue at its seqno or past it, at `now`. Counted.
    pub(crate) fn present_writers(
        &self,
        block: u64,
        named: &[RgfxSurfaceWriter],
        now: MonoTime,
    ) -> Option<RgfxSurfaceWriter> {
        let wait = self.waits_for(0, std::iter::once(block), now).pop()?;
        let covered =
            (named.iter()).any(|w| w.queue_obj_id == wait.queue_obj_id && w.seqno >= wait.seqno);
        if covered {
            return None;
        }
        self.presents.fetch_add(1, Ordering::Relaxed);
        Some(RgfxSurfaceWriter {
            queue_obj_id: wait.queue_obj_id,
            seqno: wait.seqno,
        })
    }

    /// How many presents waited for a decode the guest's writers named not.
    pub(crate) fn presents_held(&self) -> u64 {
        self.presents.load(Ordering::Relaxed)
    }

    /// The decodes of other queues than `queue` whose outputs lie in `blocks`, as the waits a
    /// buffer of `queue` that uses those blocks makes for them, begun at `now`. No lock is taken,
    /// and nothing allocated, where no decode is kept.
    pub(crate) fn waits_for(
        &self,
        queue: u64,
        blocks: impl Iterator<Item = u64>,
        now: MonoTime,
    ) -> Vec<RgfxSurfaceOrderWait> {
        if self.live.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut map = self.blocks.lock();
        let mut waits = Vec::new();
        for block in blocks {
            if let Some(ahead) = map.get_mut(&block)
                && ahead.queue != queue
            {
                ahead.since.get_or_insert(now);
                waits.push(RgfxSurfaceOrderWait {
                    queue_obj_id: ahead.queue,
                    seqno: ahead.seqno,
                });
            }
        }
        waits
    }

    /// The decodes of other queues than `queue` whose outputs lie in `blocks`, as
    /// [`Self::waits_for`] answers them, with nothing noted: what a buffer's begin is held for
    /// until their planes are said written ([`SurfaceOrder::after_decodes`]).
    pub(crate) fn decodes_for(
        &self,
        queue: u64,
        blocks: impl Iterator<Item = u64>,
    ) -> Vec<RgfxSurfaceOrderWait> {
        if self.live.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let map = self.blocks.lock();
        (blocks.filter_map(|block| map.get(&block)))
            .filter(|ahead| ahead.queue != queue)
            .map(|ahead| RgfxSurfaceOrderWait {
                queue_obj_id: ahead.queue,
                seqno: ahead.seqno,
            })
            .collect()
    }

    /// Whether it keeps no decode whose output lies in `blocks`, its lock not waited for: `None`
    /// where the lock is held, for an answer on a doorbell's thread, which waits for nothing
    /// (`super::cmdbuf`'s `answer_at_doorbell`).
    pub(crate) fn try_none_of(&self, mut blocks: impl Iterator<Item = u64>) -> Option<bool> {
        if self.live.load(Ordering::Acquire) == 0 {
            return Some(true);
        }
        let map = self.blocks.try_lock()?;
        Some(!blocks.any(|block| map.contains_key(&block)))
    }

    /// Whether it keeps a decode (for the tests).
    #[cfg(test)]
    pub(crate) fn holds(&self, block: u64) -> bool {
        self.blocks.lock().contains_key(&block)
    }

    /// The longest a buffer of another queue that waited for a decode kept here was begun before
    /// the decode's end.
    pub(crate) fn longest(&self) -> Duration {
        Duration::from_nanos(self.longest.load(Ordering::Acquire))
    }
}

impl<P: Platform> Drop for AheadEntry<P> {
    fn drop(&mut self) {
        let now = self.platform.clock().now_mono();
        let table = &self.table;
        let mut map = table.blocks.lock();
        for block in &self.blocks {
            let ours = map
                .get(block)
                .is_some_and(|a| a.queue == self.queue && a.seqno == self.seqno);
            if ours && let Some(ahead) = map.remove(block) {
                table.live.fetch_sub(1, Ordering::AcqRel);
                if let Some(since) = ahead.since {
                    let held = now.saturating_duration_since(since).as_nanos();
                    let held = u64::try_from(held).unwrap_or(u64::MAX);
                    table.longest.fetch_max(held, Ordering::AcqRel);
                }
            }
        }
    }
}

/// One queue the host holds, from its create to its end.
struct Queue<P: Platform> {
    /// Its marks, shared with its table entry.
    marks: Arc<Marks>,
    /// What its ring has published, as the host gave it; `None` where it gave nothing (the
    /// decoder's own tests).
    published: Option<Published>,
    /// What its ring has published of command buffers alone, as the host gave it; `None` where
    /// it gave nothing (the decoder's own tests).
    buffers: Option<Published>,
    /// The decoder made it ([`SurfaceOrder::made`]), so its buffers raise its marks.
    held: bool,
    /// Its surface timeline, made with the queue ([`SurfaceOrder::made`]), or at the first buffer
    /// that signals or waits on it where it was not.
    event: Option<P::SharedEvent>,
    /// The queue is gone (destroyed, or its context closed): nothing signals past `signalled`.
    ended: bool,
    /// Whether the device's reset ended it, as the host gave it; `None` where it gave nothing
    /// (the decoder's own tests).
    reset_ended: Option<Stale>,
}

impl<P: Platform> Queue<P> {
    fn new() -> Self {
        Queue {
            marks: Arc::default(),
            published: None,
            buffers: None,
            held: false,
            event: None,
            ended: false,
            reset_ended: None,
        }
    }

    /// Its timeline, made where it has none; `None` where the platform makes no shared event.
    fn event(&mut self, device: &P::Device) -> Option<&P::SharedEvent> {
        if self.event.is_none() {
            self.event = device.new_shared_event();
        }
        self.event.as_ref()
    }
}

/// The queues' surface timelines, by queue id.
pub(crate) struct SurfaceOrder<P: Platform> {
    queues: HashMap<u64, Queue<P>>,
    counts: OrderCounts,
    /// When the counts were last logged ([`LOGGED_AFTER`]); `None` before the first buffer.
    logged_at: Option<MonoTime>,
}

impl<P: Platform> SurfaceOrder<P> {
    pub(crate) fn new() -> Self {
        SurfaceOrder {
            queues: HashMap::new(),
            counts: OrderCounts::default(),
            logged_at: None,
        }
    }

    /// What the order did so far.
    #[cfg(test)]
    pub(crate) fn counts(&self) -> OrderCounts {
        self.counts
    }

    /// The buffers of other queues that `waits`, the `SURFACE_ORDER` of a buffer of queue
    /// `queue`, names and the host has not walked yet, which the buffer's begin waits for until
    /// they are prepared (the module doc, "A buffer named before the host walks it"): each
    /// queue once, at its highest seqno named, with its id and its marks. Only a queue the host
    /// holds and has not ended, whose ring has published the seqno, and whose buffers the host
    /// has neither taken nor committed through it, names one; a queue whose ring's seqnos the
    /// host gave nothing to read of (the decoder's own tests) names none.
    pub(crate) fn unwalked(
        &self,
        queue: u64,
        waits: impl Iterator<Item = RgfxSurfaceOrderWait>,
    ) -> Vec<(u64, Arc<Marks>, u64)> {
        let mut after: Vec<(u64, Arc<Marks>, u64)> = Vec::new();
        for (q, s) in others(queue, waits) {
            let Some(named) = self.queues.get(&q).filter(|n| n.held && !n.ended) else {
                continue;
            };
            let published = named.published.as_ref().and_then(|p| p());
            if published.is_none_or(|p| s > p)
                || named.marks.taken.load(Ordering::SeqCst) >= s
                || (named.marks.commit).reached(s, commit_order::Until::Prepared)
            {
                continue;
            }
            match after.iter_mut().find(|(aq, ..)| *aq == q) {
                Some((_, _, v)) => *v = (*v).max(s),
                None => after.push((q, Arc::clone(&named.marks), s)),
            }
        }
        after
    }

    /// A buffer's begin waited `took` for buffers it named that the host had not walked
    /// ([`Self::unwalked`]): counted, the longest kept.
    pub(crate) fn begin_waited(&mut self, took: Duration) {
        let us = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.counts.begins_waited += 1;
        self.counts.begin_wait_longest_us = self.counts.begin_wait_longest_us.max(us);
    }

    /// The buffers of other queues a buffer of queue `queue` comes after, whose decodes it is
    /// held for until their pictures' planes are said written (the module doc, "A buffer named
    /// after a decode whose planes are not yet said written"): those `waits` holds, its
    /// `SURFACE_ORDER`'s and the decodes completed ahead of their ends whose outputs it uses, each
    /// once, with its queue's id and marks, and whether its ring has published it. Only a queue
    /// the host holds and has not ended names one.
    ///
    /// One its ring has not published, and that is not yet committed, holds nothing: counted
    /// (`unpublished`), as a buffer neither this hold nor [`Self::unwalked`]'s waits for.
    pub(crate) fn after_decodes(
        &mut self,
        queue: u64,
        waits: impl Iterator<Item = RgfxSurfaceOrderWait>,
    ) -> Vec<(u64, Arc<Marks>, u64, bool)> {
        let mut after: Vec<(u64, Arc<Marks>, u64, bool)> = Vec::new();
        for (q, s) in others(queue, waits) {
            if after.iter().any(|a| a.0 == q && a.2 == s) {
                continue;
            }
            let Some(named) = self.queues.get(&q).filter(|n| n.held && !n.ended) else {
                continue;
            };
            let published = (named.published.as_ref().and_then(|p| p())).is_some_and(|p| s <= p);
            if !published && !named.marks.commit.committed_through(s) {
                self.counts.unpublished += 1;
            }
            after.push((q, Arc::clone(&named.marks), s, published));
        }
        after
    }

    /// A buffer's begin was held `took` for decodes it comes after ([`Self::after_decodes`]),
    /// waiting for a decode's landing where `planes`: counted, the longest kept.
    pub(crate) fn landing_held(&mut self, took: Duration, planes: bool) {
        let us = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.counts.landing_holds += 1;
        self.counts.landing_holds_for_planes += u64::from(planes);
        self.counts.landing_hold_longest_us = self.counts.landing_hold_longest_us.max(us);
    }

    /// A copy of a device cache into its pages was held `took` for a decode completed ahead of its
    /// end (the module doc, "A copy into the pages after a decode completed ahead"): counted, the
    /// longest kept.
    pub(crate) fn copy_held(&mut self, took: Duration) {
        let us = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.counts.copy_holds += 1;
        self.counts.copy_hold_longest_us = self.counts.copy_hold_longest_us.max(us);
    }

    /// The marks of queue `queue`, which the host holds from now where it did not (the tests'
    /// look at a queue's marks; a create takes them from [`Self::made`]).
    #[cfg(test)]
    pub(crate) fn marks(&mut self, queue: u64) -> Arc<Marks> {
        let q = self.queues.entry(queue).or_insert_with(Queue::new);
        Arc::clone(&q.marks)
    }

    /// Queue `queue` was made, with `timeline`, its surface timeline, made with no lock held: the
    /// marks for its table entry, and the timeline back where the queue has one already, for the
    /// caller to let go of with no lock held. A buffer's signal or wait then makes no event under
    /// the order's lock, which every queue's buffers that hold the op take: the platform's other
    /// threads' work on the device's memory and semaphores can stretch a creation to milliseconds
    /// (measured on the RTX 5080 Laptop GPU host: 0.6 to 9.4 ms a timeline at a queue's first
    /// buffer in a guest's boot, against 0.1 ms where no other thread makes or frees the device's
    /// memory or semaphores).
    pub(crate) fn made(
        &mut self,
        queue: u64,
        timeline: Option<P::SharedEvent>,
    ) -> (Arc<Marks>, Option<P::SharedEvent>) {
        let q = self.queues.entry(queue).or_insert_with(Queue::new);
        q.held = true;
        let spare = match q.event {
            None => {
                q.event = timeline;
                None
            }
            Some(_) => timeline,
        };
        (Arc::clone(&q.marks), spare)
    }

    /// Queue `queue` was made, its ring's published seqnos read through `published`: a wait for
    /// one of its buffers past them names none.
    pub(crate) fn queue_made(&mut self, queue: u64, published: Published) {
        let q = self.queues.entry(queue).or_insert_with(Queue::new);
        q.published = Some(published);
    }

    /// Queue `queue` was made, the seqnos of the command buffers its ring published read through
    /// `buffers`: what a removal from its context's table waits for of it
    /// ([`Self::uncommitted`]).
    pub(crate) fn buffers_made(&mut self, queue: u64, buffers: Published) {
        let q = self.queues.entry(queue).or_insert_with(Queue::new);
        q.buffers = Some(buffers);
    }

    /// Restores a queue's commit/surface-order watermarks and timeline event value after snapshot load.
    pub(crate) fn restore_queue_watermark(&mut self, queue: u64, seqno: u64) {
        if seqno == 0 {
            return;
        }
        if let Some(q) = self.queues.get(&queue) {
            q.marks.restore_watermark(seqno);
            if let Some(ev) = &q.event {
                ev.set_signaled_value(seqno);
            }
        }
    }

    /// Queue `queue` was made, whether the device's reset ended it read through `stale`: what the
    /// settle at a reset sets of its timeline ([`Self::release_at_reset`]).
    pub(crate) fn reset_ends(&mut self, queue: u64, stale: Stale) {
        let q = self.queues.entry(queue).or_insert_with(Queue::new);
        q.reset_ended = Some(stale);
    }

    /// What a removal from context `context`'s table waits for before its entry is let go of
    /// ([`super::tables`], "After the buffers posted before it"): each queue of the context the
    /// decoder made and that has not ended, whose ring published a command buffer its commit mark
    /// has not reached, with that buffer's seqno, the highest so published. A queue whose ring's
    /// seqnos the host gave nothing to read of (the decoder's own tests) is waited for in nothing.
    pub(crate) fn uncommitted(&self, context: u32) -> Vec<(Arc<Marks>, u64)> {
        (self.queues.iter())
            .filter(|&(&id, q)| {
                id >> RGFX_CONTEXT_OBJ_ID_SHIFT == u64::from(context) && q.held && !q.ended
            })
            .filter_map(|(_, q)| {
                let seqno = (q.buffers.as_ref()?)()?;
                let reached = (q.marks.commit).reached(seqno, commit_order::Until::Committed);
                (!reached).then(|| (Arc::clone(&q.marks), seqno))
            })
            .collect()
    }

    /// The queues of context `context` the host holds, not yet ended.
    pub(crate) fn queues_of(&self, context: u32) -> Vec<u64> {
        (self.queues.iter())
            .filter(|&(&id, q)| id >> RGFX_CONTEXT_OBJ_ID_SHIFT == u64::from(context) && !q.ended)
            .map(|(&id, _)| id)
            .collect()
    }

    /// The queues a buffer of queue `queue` that holds `COMMIT_ORDER` naming `waits` is committed
    /// after, each with the seqno to wait for ([`super::commit_order`]): each queue once, at its
    /// highest seqno named, of those [`Self::commit_named`] keeps.
    pub(crate) fn commit_after(
        &self,
        queue: u64,
        waits: impl Iterator<Item = RgfxSurfaceOrderWait>,
    ) -> Vec<(Arc<Marks>, u64)> {
        let mut after: Vec<(Arc<Marks>, u64)> = Vec::new();
        for (marks, s) in self.commit_named(queue, waits, commit_order::Until::Committed) {
            match after.iter_mut().find(|(m, _)| Arc::ptr_eq(m, marks)) {
                Some((_, v)) => *v = (*v).max(s),
                None => after.push((Arc::clone(marks), s)),
            }
        }
        after
    }

    /// Whether the buffers a buffer of queue `queue` that holds `COMMIT_ORDER` naming `waits` is
    /// committed after are all begun, so it may take its place among the commit order's tickets
    /// on a doorbell's thread, waiting for nothing ([`super::commit_order`]). Allocates nothing.
    pub(crate) fn commit_begun(
        &self,
        queue: u64,
        waits: impl Iterator<Item = RgfxSurfaceOrderWait>,
    ) -> bool {
        // A buffer may begin while we read its ring. Look again for those left.
        (self.commit_named(queue, waits, commit_order::Until::Begun))
            .all(|(marks, s)| marks.commit.reached(s, commit_order::Until::Begun))
    }

    /// The queues and seqnos of `waits` a buffer of queue `queue` that holds `COMMIT_ORDER` is
    /// committed after: all but the buffer's own queue, a queue of another context, a queue the
    /// host does not hold or holds ended, a seqno past every one the queue's ring has published,
    /// and one whose mark has reached `until`.
    fn commit_named(
        &self,
        queue: u64,
        waits: impl Iterator<Item = RgfxSurfaceOrderWait>,
        until: commit_order::Until,
    ) -> impl Iterator<Item = (&Arc<Marks>, u64)> {
        let context = queue >> RGFX_CONTEXT_OBJ_ID_SHIFT;
        others(queue, waits).filter_map(move |(q, s)| {
            if q >> RGFX_CONTEXT_OBJ_ID_SHIFT != context {
                return None;
            }
            let named = self.queues.get(&q)?;
            if named.ended || named.marks.commit.reached(s, until) {
                return None;
            }
            if let Some(published) = named.published.as_ref()
                && published().is_none_or(|p| s > p)
            {
                return None;
            }
            Some((&named.marks, s))
        })
    }

    /// Whether a buffer of queue `queue` that names `waits` waits for none of them on the GPU, so
    /// it may be submitted as it is taken: each names its own queue, a queue the host does not
    /// hold, or a buffer the host has seen finish. Allocates nothing.
    pub(crate) fn ready(
        &self,
        queue: u64,
        waits: impl Iterator<Item = RgfxSurfaceOrderWait>,
    ) -> bool {
        others(queue, waits).all(|(q, s)| {
            (self.queues.get(&q)).is_none_or(|q| q.marks.done.load(Ordering::Acquire) >= s)
        })
    }

    /// Makes `cb`, a command buffer of queue `queue`, wait on the GPU for each buffer not yet
    /// finished of `waits`, those its op names where it holds one, and of `ahead`, the decodes
    /// completed ahead of their ends whose outputs it uses ([`CompletedAhead::waits_for`]; the
    /// module doc); the waits it made, one a queue. Logs the counts where it comes
    /// [`LOGGED_AFTER`] or more after their last log, at `now`, with the longest wait `kept`
    /// saw.
    pub(crate) fn before(
        &mut self,
        device: &P::Device,
        queue: u64,
        cb: &P::CommandBuffer,
        (waits, ahead): (Option<&[RgfxSurfaceOrderWait]>, &[RgfxSurfaceOrderWait]),
        kept: &CompletedAhead,
        now: MonoTime,
    ) -> RaiseResult<Vec<OrderWait<P>>> {
        if waits.is_some() {
            self.counts.buffers += 1;
        }
        let last = *self.logged_at.get_or_insert(now);
        if now.saturating_duration_since(last) >= LOGGED_AFTER {
            self.logged_at = Some(now);
            let c = self.counts;
            log::info!(
                "surface order: {} command buffers named {} buffers of other queues: {} GPU \
                 waits ({} for buffers not yet taken), {} naming no buffer; {} begins waited for \
                 a buffer named that the host had not walked to be prepared (the longest {} \
                 us); {} begins held for a decode they come after until its picture's planes \
                 were said written, {} of them for a landing (the longest {} us), {} buffers \
                 they came after not yet published, which held none; {} signals for buffers \
                 that did not run ({} at a reset of the device); {} decodes completed ahead of \
                 their ends, {} buffers and {} presents held behind them (the longest begun {} \
                 us before one's end), and {} copies into surfaces' pages (the longest {} us)",
                c.buffers,
                c.named,
                c.waits,
                c.ahead,
                c.stale,
                c.begins_waited,
                c.begin_wait_longest_us,
                c.landing_holds,
                c.landing_holds_for_planes,
                c.landing_hold_longest_us,
                c.unpublished,
                c.released,
                c.reset_released,
                kept.posts(),
                c.held,
                kept.presents_held(),
                kept.longest().as_micros(),
                c.copy_holds,
                c.copy_hold_longest_us
            );
        }
        // One wait a queue, for the highest value of it.
        let mut targets: Vec<(u64, u64)> = Vec::new();
        for (q, s) in others(queue, waits.unwrap_or_default().iter().copied()) {
            self.counts.named += 1;
            if let Some(target) = self.target(device, q, s) {
                raise_target(&mut targets, q, target);
            }
        }
        // A decode completed ahead of its end, past what the named waits wait for of its queue,
        // holds the buffer.
        for (q, s) in others(queue, ahead.iter().copied()) {
            if let Some(target) = self.target(device, q, s)
                && raise_target(&mut targets, q, target)
            {
                self.counts.held += 1;
            }
        }
        let mut made = Vec::with_capacity(targets.len());
        for &(q, value) in &targets {
            let Some(named) = self.queues.get(&q) else {
                continue;
            };
            if let Some(event) = named.event.as_ref() {
                cb.encode_wait(Some(EventRef::Shared(event)), value)?;
                self.counts.waits += 1;
                made.push(OrderWait {
                    event: event.clone_ref(),
                    value,
                    marks: Arc::clone(&named.marks),
                });
            }
        }
        Ok(made)
    }

    /// The value of queue `q`'s timeline a wait for its buffer at `s` waits for, where it waits:
    /// `None` where the host does not hold the queue (counted stale), the buffer has finished,
    /// the platform makes no shared event, or `s` lies past what the queue's ring has published
    /// (counted stale).
    fn target(&mut self, device: &P::Device, q: u64, s: u64) -> Option<u64> {
        let Some(named) = self.queues.get_mut(&q) else {
            self.counts.stale += 1;
            return None;
        };
        let marks = Arc::clone(&named.marks);
        let done = marks.done.load(Ordering::Acquire);
        if done >= s || named.event(device).is_none() {
            return None;
        }
        let signalled = marks.signalled.load(Ordering::Acquire);
        let target = if named.ended {
            s.min(signalled)
        } else if s <= signalled {
            s
        } else {
            if let Some(published) = named.published.as_ref().and_then(|p| p())
                && s > published
            {
                self.counts.stale += 1;
                return None;
            }
            // Not yet signalled. Raised before `taken` is read ([`Marks::quiet`]).
            marks.waited.fetch_max(s, Ordering::SeqCst);
            if marks.taken.load(Ordering::SeqCst) >= s {
                // Taken without a signal: it held no op, so it used no surface the bundle
                // named. What the queue signalled before it is what it can be ordered after.
                signalled
            } else {
                // Not yet taken: it signals once taken, if its ring holds it.
                self.counts.ahead += 1;
                s
            }
        };
        (target > done).then_some(target)
    }

    /// Notes queue `queue`'s buffer at `seqno` taken, and has `cb`, its command buffer or its
    /// stand-in, signal the queue's timeline to `seqno` as it ends where it `names` the op or a
    /// buffer of another queue waits past what the queue has signalled; then what its completed
    /// handler calls ([`Signalled::finished`]). Called after the buffer's walk, before its commit.
    pub(crate) fn signal(
        &mut self,
        device: &P::Device,
        queue: u64,
        seqno: u64,
        names: bool,
        cb: &P::CommandBuffer,
    ) -> RaiseResult<Option<Signalled>> {
        let Some((event, marks)) = self.signal_due(device, queue, seqno, names) else {
            return Ok(None);
        };
        cb.encode_signal(Some(EventRef::Shared(&event)), seqno);
        Ok(Some(Signalled { marks, seqno }))
    }

    /// Queue `queue`'s buffer at `seqno`, which `names` the op or not, was taken and will not
    /// run, and has no stand-in: where a buffer of another queue may wait for it, the signal of the
    /// queue's timeline to `seqno` that stands in for its, to make once the order's lock is let go
    /// of ([`Release::signal`]).
    pub(crate) fn release(
        &mut self,
        device: &P::Device,
        queue: u64,
        seqno: u64,
        names: bool,
    ) -> Option<Release<P>> {
        let (event, marks) = self.signal_due(device, queue, seqno, names)?;
        self.counts.released += 1;
        let after = marks.committed.load(Ordering::Acquire);
        Some(Release {
            event,
            marks,
            value: seqno,
            after,
        })
    }

    /// Notes queue `queue`'s buffer at `seqno` taken; where it is to signal (it `names` the op, a
    /// buffer of another queue waits past what the queue has signalled, or a signal decided at
    /// `seqno` was never committed, [`Marks::unsent`]; and nothing after it signalled), the
    /// queue's timeline and marks, its signal counted in them.
    fn signal_due(
        &mut self,
        device: &P::Device,
        queue: u64,
        seqno: u64,
        names: bool,
    ) -> Option<(P::SharedEvent, Arc<Marks>)> {
        let q = self.queues.get_mut(&queue)?;
        let marks = Arc::clone(&q.marks);
        marks.taken.fetch_max(seqno, Ordering::SeqCst);
        let signalled = marks.signalled.load(Ordering::Acquire);
        let due = names
            || marks.waited.load(Ordering::SeqCst) > signalled
            || marks.unsent(seqno, signalled);
        if !due || seqno < signalled {
            return None;
        }
        let event = q.event(device)?.clone_ref();
        marks.signalled.fetch_max(seqno, Ordering::AcqRel);
        Some((event, marks))
    }

    /// Queue `queue` is gone (its destroy, or its context's close): nothing of it signals past
    /// what it has, so where a buffer of another queue waits past that, the signal of the highest
    /// value waited for, to make once the order's lock is let go of ([`Release::signal`]).
    /// Queues gone whose signals have all finished are let go of.
    pub(crate) fn ended(&mut self, queue: u64) -> Option<Release<P>> {
        let mut release = None;
        if let Some(q) = self.queues.get_mut(&queue) {
            q.ended = true;
            q.published = None;
            q.buffers = None;
            let marks = Arc::clone(&q.marks);
            // Nothing waits for its commits any more ([`super::commit_order`]).
            marks.commit.end();
            let waited = marks.waited.load(Ordering::SeqCst);
            if waited > marks.signalled.load(Ordering::Acquire)
                && let Some(event) = q.event.as_ref()
            {
                marks.signalled.fetch_max(waited, Ordering::AcqRel);
                self.counts.released += 1;
                let after = marks.committed.load(Ordering::Acquire);
                release = Some(Release {
                    event: event.clone_ref(),
                    marks,
                    value: waited,
                    after,
                });
            }
        }
        let gone: Vec<u64> = (self.queues.iter())
            .filter(|(_, q)| {
                q.ended
                    && q.marks.done.load(Ordering::Acquire)
                        >= q.marks.signalled.load(Ordering::Acquire)
            })
            .map(|(&id, _)| id)
            .collect();
        for id in gone {
            if let Some(q) = self.queues.remove(&id)
                && let Err(refusal) = refusals::refusing(move || drop(q.event))
            {
                log::warn!(
                    kind:% = refusal;
                    "queue {id:#x}'s surface timeline was let go of, and its release was \
                     refused: {refusal}"
                );
            }
        }
        release
    }

    /// The host's settle at the device's reset, which may come before the control thread's
    /// (the module doc, "Nor across the device's reset"): each timeline of a queue the reset
    /// ended that a buffer of another queue waits for past what the queue has signalled, with
    /// the highest value waited for, to set on the CPU once the order's lock is let go of
    /// ([`Release::signal`], of no queue). Each is counted among the signals for buffers that did not run.
    /// A queue that the host gave no word of its reset's end, or that the reset did not end, is
    /// left as it is.
    pub(crate) fn release_at_reset(&mut self) -> Vec<Release<P>> {
        let mut released = Vec::new();
        for q in self.queues.values() {
            if !q.reset_ended.as_ref().is_some_and(|stale| stale()) {
                continue;
            }
            let Some(event) = q.event.as_ref() else {
                continue;
            };
            let waited = q.marks.waited.load(Ordering::SeqCst);
            if waited <= q.marks.signalled.load(Ordering::Acquire) {
                continue;
            }
            q.marks.signalled.fetch_max(waited, Ordering::AcqRel);
            // After nothing: it waits for none of the queue's work.
            released.push(Release {
                event: event.clone_ref(),
                marks: Arc::clone(&q.marks),
                value: waited,
                after: 0,
            });
        }
        let count = released.len() as u64;
        self.counts.released += count;
        self.counts.reset_released += count;
        released
    }

    /// The device's reset: every queue's timeline goes, each let go of in a refusal scope. The
    /// counts stay.
    pub(crate) fn reset(&mut self) {
        let queues = std::mem::take(&mut self.queues);
        if let Err(refusal) = refusals::refusing(move || drop(queues)) {
            log::warn!(
                kind:% = refusal;
                "the surface timelines were let go of at the device's reset, and a release was \
                 refused: {refusal}"
            );
        }
    }

    /// Queue `queue`'s timeline, where it has one: its event and (signalled, done, waited,
    /// taken), for the tests.
    #[cfg(test)]
    pub(crate) fn state(&self, queue: u64) -> Option<(P::SharedEvent, [u64; 4])> {
        let q = self.queues.get(&queue)?;
        let m = &q.marks;
        q.event.as_ref().map(|event| {
            (
                event.clone_ref(),
                [
                    m.signalled.load(Ordering::Acquire),
                    m.done.load(Ordering::Acquire),
                    m.waited.load(Ordering::Acquire),
                    m.taken.load(Ordering::Acquire),
                ],
            )
        })
    }
}

/// How long each slice of the host's CPU wait for a buffer of another queue lasts
/// ([`super::GraphicsDecoder::wait_for_order_on_cpu`]), between its looks at whether a reset of
/// the device is under way.
const CPU_WAIT_SLICE_MS: u64 = 100;

impl<P: Platform> super::GraphicsDecoder<P> {
    /// Before the host starts work for the command buffer being walked off it, on a queue its
    /// GPU waits do not hold (a video session's decode): waits on the CPU for the buffers of other
    /// queues it waits for ([`OrderWait`]), once a command buffer, as its GPU waits would hold the
    /// work on a Mac's GPU: until each has finished, or a reset of the device comes, which ends
    /// every wait for another queue's buffers ([`super::commit_order::Cancel`]). Each named buffer
    /// finishes, or is signalled for, as the module doc says, so none waits for good. One that
    /// stands is said in the log ([`OpenWait`]).
    pub(super) fn wait_for_order_on_cpu(&self) {
        let waits = std::mem::take(&mut *self.order_waits.borrow_mut());
        let cancel = &self.shared.commit_cancel;
        let begun = cancel.now();
        for w in &waits {
            let mut open = OpenWait::new("surface-order-cpu");
            while !w.wait(CPU_WAIT_SLICE_MS) {
                if cancel.cut_since(begun) {
                    log::debug!(
                        "surface order: a reset of the device ended the CPU wait of work started \
                         off a command buffer for a buffer of another queue at {}",
                        w.value
                    );
                    return;
                }
                if open.due() {
                    open.say(format!(
                        "work started off a command buffer waits on the CPU for a buffer of \
                         another queue at {}",
                        w.value
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use std::sync::atomic::Ordering;

    use reims_vgpu_graphics::ops::{
        RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_SUBMITTED, RGFX_OP_SURFACE_ORDER,
        RgfxCommandBuffer, RgfxOpHeader,
    };
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE,
        RGFX_CONTEXT_OBJ_ID_SHIFT, RGFX_EVT_CB_SUBMITTED, RgfxMsgHeader, RgfxObjectDestroy,
        RgfxQueueCreate,
    };
    use reims_vgpu_vulkan::core::sync::Mutex;
    use reims_vgpu_vulkan::core::testkit::calllog::{Arg, Call};
    use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
    use reims_vgpu_vulkan::core::testkit::{FakePlatform, Step};
    use zerocopy::IntoBytes;

    use super::super::{DecodeError, GraphicsDecoder, refusing};
    use super::*;

    const WAIT: &str = "encodeWaitForEvent:value:";
    const SIGNAL: &str = "encodeSignalEvent:value:";
    const SET: &str = "setSignaledValue:";

    /// Queue 1 of process 1, and of process 2.
    const A: u64 = 1 << RGFX_CONTEXT_OBJ_ID_SHIFT | 1;
    const B: u64 = 2 << RGFX_CONTEXT_OBJ_ID_SHIFT | 1;

    struct Rig {
        p: Arc<FakePlatform>,
        device: <FakePlatform as Platform>::Device,
        dec: GraphicsDecoder<FakePlatform>,
    }

    /// A decoder holding queue [`A`] of process 1 and queue [`B`] of process 2.
    fn rig() -> Rig {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        for queue in [A, B] {
            let create = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
                obj_id: queue,
                ..RgfxQueueCreate::default()
            };
            dec.set_context(Some(context(queue)));
            assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        }
        Rig { p, device, dec }
    }

    fn context(queue: u64) -> u32 {
        (queue >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32
    }

    /// The ops of a buffer that names `waits` in its `SURFACE_ORDER`, or holds none (`None`), and
    /// then `rest`.
    fn ops(waits: Option<&[(u64, u64)]>, rest: &[u8]) -> Vec<u8> {
        let mut ops = Vec::new();
        if let Some(waits) = waits {
            let header = RgfxOpHeader {
                tag: RGFX_OP_SURFACE_ORDER,
                flags: 0,
                len: (8 + 16 * waits.len()) as u32,
            };
            ops.extend_from_slice(header.as_bytes());
            for &(queue_obj_id, seqno) in waits {
                let w = RgfxSurfaceOrderWait {
                    queue_obj_id,
                    seqno,
                };
                ops.extend_from_slice(w.as_bytes());
            }
        }
        ops.extend_from_slice(rest);
        ops
    }

    /// The `COMMAND_BUFFER` at `seqno` on `queue`, of `ops`.
    fn message(queue: u64, seqno: u64, ops: &[u8]) -> Vec<u8> {
        let m = RgfxCommandBuffer {
            header: RgfxMsgHeader::of(
                RGFX_CMD_COMMAND_BUFFER,
                RGFX_COMMAND_BUFFER_OPS_OFFSET as usize + ops.len(),
                seqno,
            ),
            queue_obj_id: queue,
            cb_obj_id: cb(queue, seqno),
            op_bytes: ops.len() as u64,
        };
        let mut message = m.as_bytes().to_vec();
        message.extend_from_slice(ops);
        message
    }

    impl Rig {
        /// Carries out queue `queue`'s buffer at `seqno` of `ops`, as its process's ring hands it
        /// over, standing in for it where it is not carried out (as the host does); its outcome,
        /// and the calls made for it.
        fn commit(
            &mut self,
            queue: u64,
            seqno: u64,
            ops: &[u8],
        ) -> (Result<(), DecodeError>, Vec<Call>) {
            let message = message(queue, seqno, ops);
            let mark = self.p.call_log().mark();
            self.dec.set_context(Some(context(queue)));
            let outcome = refusing(|| self.dec.decode(&self.device, &message));
            let outcome = match outcome {
                Ok(Ok(())) => Ok(()),
                other => {
                    let _ = refusing(|| self.dec.stand_in_for_failed(&self.device, &message));
                    other.unwrap_or(Err(DecodeError::Refused))
                }
            };
            (outcome, self.p.call_log().since(mark))
        }

        /// The id of queue `queue`'s timeline's event.
        fn event(&self, queue: u64) -> u64 {
            let (event, _) = self.dec.shared.surface_order.lock().state(queue).unwrap();
            Arg::obj(&event).as_obj().unwrap().0
        }

        /// Queue `queue`'s timeline: (signalled, done, waited, taken).
        fn timeline(&self, queue: u64) -> [u64; 4] {
            self.dec.shared.surface_order.lock().state(queue).unwrap().1
        }
    }

    /// The (event, value) of each call to `sel` in `calls`.
    fn events(calls: &[Call], sel: &str) -> Vec<(u64, u64)> {
        (calls.iter())
            .filter(|c| c.sel == sel)
            .map(|c| {
                let event = c.args[0].as_obj().map_or(0, |o| o.0);
                (event, c.args[1].as_u64().unwrap_or(0))
            })
            .collect()
    }

    /// Work the host starts off a command buffer (a video session's decode) waits on the CPU for
    /// each buffer of another queue the command buffer runs after until it has finished, however
    /// long that takes, as the buffer's GPU wait would hold the work on a Mac's GPU: past the 2 s
    /// after which it once went on unordered. A reset of the device ends the wait.
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the wait runs on a thread of its own
    fn work_off_a_buffer_waits_on_the_cpu_until_the_buffers_it_runs_after_finish() {
        use std::time::Duration;
        for reset in [false, true] {
            let mut r = rig();
            // B's buffer names A's at seqno 4, which the host has not taken.
            let (outcome, _) = r.commit(B, 1, &ops(Some(&[(A, 4)]), &[]));
            assert_eq!(outcome, Ok(()));
            assert_eq!(r.dec.order_waits.borrow().len(), 1);
            let (event, _) = r.dec.shared.surface_order.lock().state(A).unwrap();
            let shared = Arc::clone(&r.dec.shared);
            let Rig { p, dec, .. } = r;
            let clock = p.virtual_clock();
            let mut waits = clock.timed_waits();
            let waiting = std::thread::spawn(move || {
                dec.wait_for_order_on_cpu();
                dec
            });
            // Five seconds of the platform's clock, a slice at a time, each passing the slice the
            // wait waits in once it waits in it.
            let real = Duration::from_secs(10);
            for _ in 0..50 {
                assert!(
                    clock.wait_for_timed_waits(waits + 1, real, || waiting.is_finished()),
                    "the wait did not wait its next slice"
                );
                waits = clock.timed_waits();
                clock.advance(Duration::from_millis(CPU_WAIT_SLICE_MS));
            }
            // It waits on: a slice more.
            assert!(clock.wait_for_timed_waits(waits + 1, real, || waiting.is_finished()));
            assert!(
                !waiting.is_finished(),
                "the wait went on before A's buffer finished"
            );
            if reset {
                shared.commit_cancel.begin();
            } else {
                event.set_signaled_value(4);
            }
            let finished = crate::graphics::tests::eventually(|| {
                p.virtual_clock()
                    .advance(Duration::from_millis(CPU_WAIT_SLICE_MS));
                waiting.is_finished()
            });
            assert!(finished, "the wait did not end (reset {reset})");
            let dec = waiting.join().unwrap();
            assert!(dec.order_waits.borrow().is_empty());
            if reset {
                shared.commit_cancel.end();
            }
        }
    }

    /// A buffer of process 2 that names process 1's buffer waits for it on the GPU, on queue
    /// A's timeline at its seqno, which that buffer signals as it ends; once it has finished, a
    /// buffer that names it waits for nothing, and so does one that names its own queue
    #[test]
    fn a_buffer_waits_on_the_gpu_for_a_named_buffer_of_another_process_until_it_finishes() {
        let mut r = rig();
        let (outcome, calls) = r.commit(A, 5, &ops(Some(&[]), &[]));
        assert_eq!(outcome, Ok(()));
        let a = r.event(A);
        assert_eq!(
            events(&calls, SIGNAL),
            [(a, 5)],
            "A's buffer signals its seqno"
        );
        assert!(events(&calls, WAIT).is_empty());

        let (outcome, calls) = r.commit(B, 3, &ops(Some(&[(A, 5)]), &[]));
        assert_eq!(outcome, Ok(()));
        let b = r.event(B);
        assert_eq!(events(&calls, WAIT), [(a, 5)], "B's waits for A's");
        assert_eq!(events(&calls, SIGNAL), [(b, 3)]);
        let c = r.dec.shared.surface_order.lock().counts();
        assert_eq!((c.named, c.waits, c.ahead), (1, 1, 0));

        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(r.timeline(A)[1], 5, "A's done");
        let (_, calls) = r.commit(B, 4, &ops(Some(&[(A, 5), (B, 3)]), &[]));
        assert!(
            events(&calls, WAIT).is_empty(),
            "a finished buffer, and one of its own queue"
        );
        assert_eq!(events(&calls, SIGNAL), [(b, 4)]);
        assert_eq!(r.dec.shared.surface_order.lock().counts().waits, 1);
    }

    /// Process 2's buffer, committed after process 1's but taken first (each ring has its own
    /// thread), still waits for it: for a value not yet signalled, which process 1's buffer
    /// signals once it is taken, even one that holds no op; one that names a buffer its queue has
    /// signalled waits for that value
    #[test]
    fn a_buffer_taken_before_one_it_names_waits_for_it() {
        let mut r = rig();
        let (_, calls) = r.commit(B, 1, &ops(Some(&[(A, 7)]), &[]));
        let a = r.event(A);
        assert_eq!(events(&calls, WAIT), [(a, 7)], "waits before the signal");
        assert_eq!(r.timeline(A), [0, 0, 7, 0]);
        assert_eq!(r.dec.shared.surface_order.lock().counts().ahead, 1);

        // A's buffer 6 holds no op, so signals nothing anyone waits for: 6 is below 7, but it
        // signals all the same, as a buffer of a queue waited past what it signalled.
        let (_, calls) = r.commit(A, 6, &ops(None, &[]));
        assert_eq!(events(&calls, SIGNAL), [(a, 6)]);
        let (_, calls) = r.commit(A, 7, &ops(None, &[]));
        assert_eq!(
            events(&calls, SIGNAL),
            [(a, 7)],
            "the buffer waited for signals"
        );
        assert_eq!(r.timeline(A), [7, 0, 7, 7]);
        let (_, calls) = r.commit(A, 8, &ops(None, &[]));
        assert!(events(&calls, SIGNAL).is_empty(), "nothing waits past 7");
    }

    /// A buffer that holds no op waits for nothing, signals nothing and makes nothing; one that
    /// names a queue the host does not hold, or a seqno past every one the named queue's ring has
    /// published, waits for nothing; one that names a buffer within it, walked, waits on the GPU
    #[test]
    fn buffers_that_share_no_named_buffer_wait_for_nothing() {
        let mut r = rig();
        let mark = r.p.call_log().mark();
        let (_, calls) = r.commit(A, 1, &ops(None, &[]));
        assert!(events(&calls, WAIT).is_empty() && events(&calls, SIGNAL).is_empty());
        assert!(
            !r.p.call_log().sels_since(mark).contains(&"newSharedEvent"),
            "nothing made"
        );

        let unknown = 3 << RGFX_CONTEXT_OBJ_ID_SHIFT | 1;
        r.dec.surface_order_queue_made(A, Arc::new(|| Some(10)));
        let (_, calls) = r.commit(B, 1, &ops(Some(&[(unknown, 4), (A, 11)]), &[]));
        assert!(events(&calls, WAIT).is_empty());
        assert_eq!(r.timeline(A)[2], 0, "nothing waits for A");
        // A's buffer at 10, walked, signals 10; a buffer named within what A published that the
        // host had not walked would hold the begin of the buffer that names it until committed.
        let (outcome, _) = r.commit(A, 10, &ops(Some(&[]), &[]));
        assert_eq!(outcome, Ok(()));
        let (_, calls) = r.commit(B, 2, &ops(Some(&[(A, 10)]), &[]));
        assert_eq!(
            events(&calls, WAIT),
            [(r.event(A), 10)],
            "within what A published"
        );
        let c = r.dec.shared.surface_order.lock().counts();
        assert_eq!((c.named, c.stale, c.waits), (3, 2, 1));
    }

    /// A queue's timeline is made with the queue, so neither its first buffer that holds the op,
    /// which signals it, nor a buffer of another queue that waits on it makes an event
    #[test]
    fn a_queues_timeline_is_made_with_it_and_no_buffer_makes_one() {
        let mut r = rig();
        let (a, b) = (r.event(A), r.event(B));
        let mark = r.p.call_log().mark();
        let (outcome, calls) = r.commit(A, 1, &ops(Some(&[]), &[]));
        assert_eq!(outcome, Ok(()));
        assert_eq!(
            events(&calls, SIGNAL),
            [(a, 1)],
            "A's first buffer signals its timeline"
        );
        let (outcome, calls) = r.commit(B, 1, &ops(Some(&[(A, 2)]), &[]));
        assert_eq!(outcome, Ok(()));
        assert_eq!(events(&calls, WAIT), [(a, 2)], "B's waits on A's timeline");
        assert_eq!(events(&calls, SIGNAL), [(b, 1)]);
        assert!(
            !r.p.call_log().sels_since(mark).contains(&"newSharedEvent"),
            "no event made at a buffer"
        );
    }

    /// A buffer that is not carried out still signals what may be waited for of it: its stand-in
    /// does; with none (its queue made no command buffer for it or its stand-in), a command
    /// buffer of its own on its queue does; and where its queue makes no command buffer, the
    /// timeline is set on the CPU, once the queue's earlier signals have come
    #[test]
    fn a_buffer_not_carried_out_still_signals() {
        let mut r = rig();
        let (_, calls) = r.commit(B, 1, &ops(Some(&[(A, 9)]), &[]));
        let a = r.event(A);
        assert_eq!(events(&calls, WAIT), [(a, 9)]);
        // An op the host does not know faults the buffer, and its stand-in signals.
        let unknown_op = RgfxOpHeader {
            tag: 0x0fff,
            flags: 0,
            len: 8,
        };
        let (outcome, calls) = r.commit(A, 9, &ops(Some(&[]), unknown_op.as_bytes()));
        assert!(outcome.is_err());
        assert_eq!(events(&calls, SIGNAL), [(a, 9)], "the stand-in signals");

        let (_, calls) = r.commit(B, 2, &ops(Some(&[(A, 10)]), &[]));
        assert_eq!(events(&calls, WAIT), [(a, 10)]);
        // Its queue makes no command buffer for the buffer, nor for its stand-in.
        r.p.script().push("commandBuffer", Step::Nil);
        r.p.script().push("commandBuffer", Step::Nil);
        let (outcome, calls) = r.commit(A, 10, &ops(Some(&[]), &[]));
        assert_eq!(outcome, Err(DecodeError::Refused));
        assert_eq!(
            events(&calls, SIGNAL),
            [(a, 10)],
            "a command buffer of its own signals"
        );
        assert!(calls.iter().any(|c| c.sel == "commit"));

        // The stand-in's and the signal's of its own have finished.
        r.p.world().complete_all(CompleteOn::Caller);
        for _ in 0..3 {
            r.p.script().push("commandBuffer", Step::Nil);
        }
        let (_, calls) = r.commit(A, 11, &ops(Some(&[]), &[]));
        assert!(events(&calls, SIGNAL).is_empty());
        let set: Vec<(u64, u64)> = (calls.iter())
            .filter(|c| c.sel == SET)
            .map(|c| (c.obj.0, c.args[0].as_u64().unwrap_or(0)))
            .collect();
        assert_eq!(set, [(a, 11)], "set on the CPU");
        assert_eq!(r.timeline(A)[0..2], [11, 11]);
        assert_eq!(r.dec.shared.surface_order.lock().counts().released, 2);
    }

    /// A CPU set that stands in for a buffer's signal, where its queue makes no command buffer,
    /// comes once the queue's command buffers committed before it have reached their signals, as
    /// a command buffer's signal would: it releases a buffer of another queue that waits for the
    /// buffer no earlier than the queue's work before it ends
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: a thread carries the buffer out
    fn a_cpu_set_for_a_buffer_not_carried_out_waits_for_its_queue_s_earlier_work() {
        let mut r = rig();
        // A's buffer 1 signals its timeline at 1, committed and not finished.
        let (outcome, calls) = r.commit(A, 1, &ops(Some(&[]), &[]));
        assert_eq!(outcome, Ok(()));
        let a = r.event(A);
        assert_eq!(events(&calls, SIGNAL), [(a, 1)]);
        // B's buffer waits for A's buffer 2.
        let (_, calls) = r.commit(B, 1, &ops(Some(&[(A, 2)]), &[]));
        assert_eq!(events(&calls, WAIT), [(a, 2)]);
        // A's queue makes no command buffer for its buffer 2, its stand-in, or a signal of its
        // own: the timeline is set on the CPU, on the thread that carries the buffer out.
        for _ in 0..3 {
            r.p.script().push("commandBuffer", Step::Nil);
        }
        let p = Arc::clone(&r.p);
        let begun = p.call_log().mark();
        let carrying = std::thread::spawn(move || {
            let committed = r.commit(A, 2, &ops(Some(&[]), &[]));
            (r, committed)
        });
        // The set, or a wait before it, comes: a set first came before A's buffer 1 finished.
        let mut seen = Vec::new();
        crate::graphics::tests::eventually(|| {
            seen = p.call_log().sels_since(begun);
            seen.contains(&SET) || seen.contains(&"waitUntilSignaledValue:timeoutMS:")
        });
        assert!(
            !seen.contains(&SET),
            "the timeline was set before A's buffer 1 finished: {seen:?}"
        );
        let finished = p.call_log().mark();
        p.world().complete_all(CompleteOn::Caller);
        let (r, (outcome, _)) = carrying.join().unwrap();
        assert_eq!(outcome, Err(DecodeError::Refused));
        let set: Vec<(u64, u64)> = (p.call_log().since(finished).iter())
            .filter(|c| c.sel == SET)
            .map(|c| (c.obj.0, c.args[0].as_u64().unwrap_or(0)))
            .collect();
        assert_eq!(set, [(a, 2)], "set on the CPU once A's buffer 1 finished");
        assert_eq!(r.timeline(A)[0..2], [2, 2]);
    }

    /// What a buffer of another queue waits for of a buffer that did not run is signalled though
    /// the platform refuses, before its commit, a command buffer that was to signal it: a
    /// stand-in refused at its make, or at its commit after its signal was encoded, has a command
    /// buffer of its own on its queue signal; the stand-in of a buffer that holds no op, whose
    /// commit was refused after its signal was encoded, signals; and where the command buffer
    /// made only to signal is refused too, the timeline is set on the CPU. Else the waiter waits
    /// on the GPU until a later signal of the queue, its end or the device's reset: here, every
    /// command buffer committed has run and the timeline stays below the value waited for.
    #[test]
    fn a_signal_the_platform_refused_before_its_commit_is_made_again() {
        let raise = || Step::raise("NSInternalInconsistencyException", "refused");
        let unknown_op = RgfxOpHeader {
            tag: 0x0fff,
            flags: 0,
            len: 8,
        };
        let faults = ops(Some(&[]), unknown_op.as_bytes());
        /// Calls the platform answers so, in order.
        type Answers<'s> = Vec<(&'s str, Step)>;
        // (case, A's buffer's ops, what the platform answers its walk, then its stand-in).
        let cases: [(&str, Vec<u8>, Answers<'_>, Answers<'_>); 5] = [
            (
                "a stand-in refused at its make",
                faults.clone(),
                vec![],
                vec![("commandBuffer", Step::crash())],
            ),
            (
                "a stand-in refused at its commit, its signal encoded",
                faults.clone(),
                vec![],
                vec![("commit", raise())],
            ),
            (
                "a buffer of no op refused at its commit, its signal encoded",
                ops(None, &[]),
                vec![("commit", raise())],
                vec![],
            ),
            (
                "no stand-in made, and the signal's command buffer refused at its make",
                faults.clone(),
                vec![],
                vec![
                    ("commandBuffer", Step::Nil),
                    ("commandBuffer", Step::crash()),
                ],
            ),
            (
                "a stand-in refused at its make, and the signal's command buffer too",
                faults,
                vec![],
                vec![
                    ("commandBuffer", Step::crash()),
                    ("commandBuffer", Step::crash()),
                ],
            ),
        ];
        let mut stalled = Vec::new();
        for (case, ops_a, walk, stand_in) in cases {
            let mut r = rig();
            // B's buffer waits on the GPU for A's at seqno 9, which the host has not taken.
            let (_, calls) = r.commit(B, 1, &ops(Some(&[(A, 9)]), &[]));
            let (a, event) = {
                let order = r.dec.shared.surface_order.lock();
                let (event, _) = order.state(A).unwrap();
                (Arg::obj(&event).as_obj().unwrap().0, event)
            };
            assert_eq!(events(&calls, WAIT), [(a, 9)], "{case}");

            let message = message(A, 9, &ops_a);
            r.dec.set_context(Some(context(A)));
            for (sel, step) in walk {
                r.p.script().push(sel, step);
            }
            let walked = refusing(|| r.dec.decode(&r.device, &message));
            assert!(!matches!(walked, Ok(Ok(()))), "{case}: A's buffer ran");
            for (sel, step) in stand_in {
                r.p.script().push(sel, step);
            }
            let _ = refusing(|| r.dec.stand_in_for_failed(&r.device, &message));
            // Each refusal scripted was met: the command buffers it was to refuse were asked for.
            let unmet = r.p.script().pending();

            r.p.world().complete_all(CompleteOn::Caller);
            let (value, timeline) = (event.signaled_value(), r.timeline(A));
            if value < 9 || timeline[1] < 9 || unmet != 0 {
                stalled.push(format!(
                    "{case}: value {value}, timeline {timeline:?}, refusals unmet {unmet}"
                ));
            }
        }
        assert!(
            stalled.is_empty(),
            "A's buffer at 9 left unsignalled, B's wait for it held: {stalled:#?}"
        );
    }

    /// A queue's destroy whose last signal's command buffer the platform refuses before its
    /// commit sets the queue's timeline on the CPU to the highest value a buffer of another queue
    /// waits for of it, which would otherwise wait on the GPU until the device's reset
    #[test]
    fn a_queue_gone_whose_last_signal_is_refused_sets_its_timeline_on_the_cpu() {
        let mut r = rig();
        let _ = r.commit(B, 1, &ops(Some(&[(A, 12)]), &[]));
        let (event, _) = r.dec.shared.surface_order.lock().state(A).unwrap();
        let a = Arg::obj(&event).as_obj().unwrap().0;
        let destroy = RgfxObjectDestroy {
            header: RgfxMsgHeader::of(RGFX_CMD_OBJECT_DESTROY, size_of::<RgfxObjectDestroy>(), 0),
            obj_id: A,
        };
        r.dec.set_context(Some(1));
        r.p.script().push("commandBuffer", Step::crash());
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        let set: Vec<(u64, u64)> = (r.p.call_log().since(mark).iter())
            .filter(|c| c.sel == SET)
            .map(|c| (c.obj.0, c.args[0].as_u64().unwrap_or(0)))
            .collect();
        assert_eq!(set, [(a, 12)], "set on the CPU");
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            event.signaled_value(),
            12,
            "B's wait for A's buffer 12 held"
        );
    }

    /// A queue's destroy, and its context's close, signal the highest value a buffer of another
    /// queue waits for of it, from a last command buffer on it; a queue nothing waits past
    /// signals nothing more
    #[test]
    fn a_queue_gone_signals_what_is_waited_for_of_it() {
        let mut r = rig();
        let _ = r.commit(B, 1, &ops(Some(&[(A, 12)]), &[]));
        let a = r.event(A);
        let destroy = RgfxObjectDestroy {
            header: RgfxMsgHeader::of(RGFX_CMD_OBJECT_DESTROY, size_of::<RgfxObjectDestroy>(), 0),
            obj_id: A,
        };
        r.dec.set_context(Some(1));
        let mark = r.p.call_log().mark();
        assert_eq!(r.dec.decode(&r.device, destroy.as_bytes()).unwrap(), Ok(()));
        let calls = r.p.call_log().since(mark);
        assert_eq!(events(&calls, SIGNAL), [(a, 12)]);
        assert!(calls.iter().any(|c| c.sel == "commit"));
        // Its timeline stays until that signal finishes: a buffer that names a later one of it
        // waits for no more than it signalled.
        let (_, calls) = r.commit(B, 2, &ops(Some(&[(A, 20)]), &[]));
        assert_eq!(events(&calls, WAIT), [(a, 12)]);
        r.p.world().complete_all(CompleteOn::Caller);
        let (_, calls) = r.commit(B, 3, &ops(Some(&[(A, 20)]), &[]));
        assert!(events(&calls, WAIT).is_empty(), "its last signal finished");

        // B's process closes with nothing waiting past what B signalled.
        let mark = r.p.call_log().mark();
        r.dec.drop_context(&r.device, 2);
        assert!(events(&r.p.call_log().since(mark), SIGNAL).is_empty());
    }

    /// The settle at the device's reset sets on the CPU, to the highest value waited for and at
    /// once, each timeline of a queue the reset ended that a buffer of another queue waits for
    /// past what it signalled, counted; a queue the reset did not end, as one the rebooted guest
    /// makes is not, keeps its timeline as it is, and a timeline set once is not set again
    #[test]
    fn the_reset_sets_only_the_timelines_of_the_queues_it_ended() {
        let mut r = rig();
        let ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stale = Arc::clone(&ended);
        (r.dec.shared.surface_order.lock())
            .reset_ends(A, Arc::new(move || stale.load(Ordering::SeqCst)));
        // B's buffer waits on the GPU for A's at seqno 4, which the host has not taken, and its
        // own at seqno 2, past what B signalled; B gave no word of its reset's end.
        let (_, calls) = r.commit(B, 1, &ops(Some(&[(A, 4)]), &[]));
        let a = r.event(A);
        assert_eq!(events(&calls, WAIT), [(a, 4)]);
        let _ = r.commit(A, 1, &ops(Some(&[(B, 2)]), &[]));
        assert!(
            (r.dec.shared.surface_order.lock().release_at_reset()).is_empty(),
            "a queue the reset did not end was set"
        );

        ended.store(true, Ordering::SeqCst);
        let mark = r.p.call_log().mark();
        let released = r.dec.shared.surface_order.lock().release_at_reset();
        for timeline in released {
            (timeline.signal(None, &r.dec.shared.commit_cancel)).unwrap();
        }
        let set: Vec<(u64, u64)> = (r.p.call_log().since(mark).iter())
            .filter(|c| c.sel == SET)
            .map(|c| (c.obj.0, c.args[0].as_u64().unwrap_or(0)))
            .collect();
        assert_eq!(set, [(a, 4)], "set on the CPU, waiting for nothing");
        assert_eq!(r.timeline(A)[0..2], [4, 4]);
        assert!(
            (r.dec.shared.surface_order.lock().release_at_reset()).is_empty(),
            "a timeline was set again"
        );
        let c = r.dec.shared.surface_order.lock().counts();
        assert_eq!((c.released, c.reset_released), (1, 1));
        r.p.world().complete_all(CompleteOn::Caller);
    }

    /// A doorbell can see that the buffer named has begun without reading its ring.
    /// The take still has to wait for its commit.
    #[test]
    fn a_doorbell_checks_a_begun_buffer_without_reading_its_ring() {
        let r = rig();
        let mut order = r.dec.shared.surface_order.lock();
        let marks = order.marks(A);
        let reads = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&reads);
        order.queue_made(
            A,
            Arc::new(move || {
                count.fetch_add(1, Ordering::Relaxed);
                Some(5)
            }),
        );
        let waits = || {
            std::iter::once(RgfxSurfaceOrderWait {
                queue_obj_id: A,
                seqno: 5,
            })
        };
        marks.commit.begin(5);
        assert!(order.commit_begun(A + 1, waits()));
        assert_eq!(reads.load(Ordering::Relaxed), 0);
        let after = order.commit_after(A + 1, waits());
        assert_eq!(after.len(), 1);
        assert!(Arc::ptr_eq(&after[0].0, &marks));
        assert_eq!(after[0].1, 5);
        assert_eq!(reads.load(Ordering::Relaxed), 1);

        marks.commit.raise(5);
        assert!(order.commit_begun(A + 1, waits()));
        assert!(order.commit_after(A + 1, waits()).is_empty());
        assert_eq!(reads.load(Ordering::Relaxed), 1);
    }

    /// The buffer may begin while the doorbell reads its ring. It may answer then,
    /// but a later buffer on the ring still holds the answer.
    #[test]
    fn a_doorbell_sees_a_begin_during_its_ring_read() {
        let r = rig();
        let mut order = r.dec.shared.surface_order.lock();
        let marks = order.marks(A);
        let reads = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&reads);
        order.queue_made(
            A,
            Arc::new(move || {
                count.fetch_add(1, Ordering::Relaxed);
                marks.commit.begin(5);
                Some(6)
            }),
        );
        let wait = |seqno| RgfxSurfaceOrderWait {
            queue_obj_id: A,
            seqno,
        };
        assert!(order.commit_begun(A + 1, [wait(5)].into_iter()));
        assert_eq!(reads.load(Ordering::Relaxed), 1);
        assert!(!order.commit_begun(A + 1, [wait(5), wait(6)].into_iter()));
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        assert!(
            order.commit_begun(A + 1, [wait(7)].into_iter()),
            "unpublished"
        );
        assert_eq!(reads.load(Ordering::Relaxed), 3);
    }

    /// A buffer a doorbell's thread would answer is submitted at its take only where it waits
    /// for no buffer of another queue: each it names is of its own queue, of no queue, or
    /// finished
    #[test]
    fn a_buffer_that_waits_is_not_submitted_as_it_is_taken() {
        let mut r = rig();
        let ready = |r: &Rig, waits: &[(u64, u64)]| {
            let waits: Vec<RgfxSurfaceOrderWait> = (waits.iter())
                .map(|&(queue_obj_id, seqno)| RgfxSurfaceOrderWait {
                    queue_obj_id,
                    seqno,
                })
                .collect();
            r.dec
                .shared
                .surface_order
                .lock()
                .ready(B, waits.iter().copied())
        };
        assert!(ready(
            &r,
            &[(B, 4), (3 << RGFX_CONTEXT_OBJ_ID_SHIFT | 1, 4)]
        ));
        assert!(!ready(&r, &[(A, 2)]), "A's buffer has not been taken");
        let _ = r.commit(A, 2, &ops(Some(&[]), &[]));
        assert!(!ready(&r, &[(A, 2)]), "nor finished");
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(ready(&r, &[(A, 2)]));
    }

    /// The records the rig's decoder posted, in order: each one's type and buffer.
    type Posted = Arc<Mutex<Vec<(u32, u64)>>>;

    /// Has the rig's decoder post its `CB_SUBMITTED`, `CB_SCHEDULED` and `CB_COMPLETE` records
    /// into one list, in the order posted.
    fn posting(r: &mut Rig) -> Posted {
        let posted: Posted = Arc::default();
        let sink = Arc::clone(&posted);
        r.dec.set_submitted_sink(Arc::new(move |m| {
            sink.lock().push((m.header.r#type, m.cb_obj_id))
        }));
        let sink = Arc::clone(&posted);
        r.dec.set_scheduled_sink(Arc::new(move |m| {
            sink.lock().push((m.header.r#type, m.cb_obj_id))
        }));
        let sink = Arc::clone(&posted);
        r.dec.set_completion_sink(Arc::new(move |m| {
            sink.lock().push((m.header.r#type, m.cb_obj_id))
        }));
        posted
    }

    /// A `SUBMITTED` op: the buffer asks for its `CB_SUBMITTED`.
    fn asks() -> Vec<u8> {
        let header = RgfxOpHeader {
            tag: RGFX_OP_SUBMITTED,
            flags: 0,
            len: 8,
        };
        header.as_bytes().to_vec()
    }

    /// The id the rig's [`message`] gives queue `queue`'s buffer at `seqno`.
    fn cb(queue: u64, seqno: u64) -> u64 {
        queue + 0x100 + seqno
    }

    /// Of `posted`, the records of the buffers `cbs`, in order.
    fn of(posted: &Posted, cbs: &[u64]) -> Vec<(u32, u64)> {
        (posted.lock().iter())
            .filter(|(_, c)| cbs.contains(c))
            .copied()
            .collect()
    }

    /// A buffer that waits on the GPU for a buffer of another queue holds back none of its
    /// records, nor its queue, as a Mac's order over IOSurfaces holds back none (Q16 of
    /// docs/graphics-kext/dgpu-oracle.md): with the platform holding every buffer (as the Vulkan
    /// platform holds a wait for a shared event's value), it gets its `CB_SUBMITTED` and its
    /// `CB_SCHEDULED` at its take where it asks, after those of the buffer committed before it on
    /// its queue, and so does the buffer after it; its GPU wait stays, and the completions keep their order. Once
    /// the platform takes them, nothing is posted twice. Where a buffer before it on its queue
    /// still owes its `CB_SCHEDULED`, its own goes at its commit, and so does the next buffer's,
    /// behind it on the platform
    #[test]
    fn an_order_on_the_gpu_holds_back_no_record() {
        use reims_vgpu_graphics::wire::{RGFX_EVT_CB_COMPLETE, RGFX_EVT_CB_SCHEDULED};
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        const DONE: u32 = RGFX_EVT_CB_COMPLETE;
        let mut r = rig();
        let posted = posting(&mut r);
        r.p.world().hold_submissions();
        let (p, x, o, c) = (cb(B, 1), cb(A, 5), cb(B, 2), cb(B, 3));

        let (outcome, _) = r.commit(B, 1, &ops(None, &asks()));
        assert_eq!(outcome, Ok(()));
        assert_eq!(of(&posted, &[p]), [(SUB, p), (SCHED, p)], "at its take");
        let (_, _) = r.commit(A, 5, &ops(Some(&[]), &[]));
        assert!(of(&posted, &[x]).is_empty(), "A's: once taken");

        let (outcome, calls) = r.commit(B, 2, &ops(Some(&[(A, 5)]), &asks()));
        assert_eq!(outcome, Ok(()));
        assert_eq!(
            events(&calls, WAIT),
            [(r.event(A), 5)],
            "the GPU wait stays"
        );
        assert_eq!(
            of(&posted, &[p, o]),
            [(SUB, p), (SCHED, p), (SUB, o), (SCHED, o)],
            "its records at its take, its queue's earlier one's first"
        );
        let (held, line) = r
            .dec
            .queue_counts(B)
            .map(|c| (Arc::clone(&c.held), Arc::clone(&c.line)))
            .unwrap();
        assert_eq!(held.load(Ordering::Acquire), 0, "it holds no queue");
        let (_, _) = r.commit(B, 3, &ops(None, &asks()));
        assert_eq!(
            of(&posted, &[c]),
            [(SUB, c), (SCHED, c)],
            "the next one, behind it on the platform"
        );

        assert_eq!(r.p.world().release_submissions(), 4);
        assert_eq!(of(&posted, &[x]), [(SCHED, x)], "A's at its scheduling");
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            of(&posted, &[p, o, c]),
            [
                (SUB, p),
                (SCHED, p),
                (SUB, o),
                (SCHED, o),
                (SUB, c),
                (SCHED, c),
                (DONE, p),
                (DONE, o),
                (DONE, c)
            ],
            "posted once each, the completions in their order"
        );
        assert_eq!(line.ordered(), 0);

        // A record owed before them on B (as by a buffer behind one that held B, not yet taken
        // by the platform): the ordered buffer's goes at its commit, and so does the next one's,
        // behind it on the platform, while a buffer that waits for nothing gets its own at its
        // scheduling once A's is done.
        r.p.world().hold_submissions();
        let (_, _) = r.commit(A, 6, &ops(Some(&[]), &[]));
        line.owed().fetch_add(1, Ordering::AcqRel);
        let (d, e) = (cb(B, 4), cb(B, 5));
        let (_, _) = r.commit(B, 4, &ops(Some(&[(A, 6)]), &asks()));
        let (_, _) = r.commit(B, 5, &ops(None, &asks()));
        assert_eq!(
            of(&posted, &[d, e]),
            [(SUB, d), (SCHED, d), (SUB, e), (SCHED, e)],
            "at their commits"
        );
        assert_eq!(line.ordered(), 1);
        line.owed().fetch_sub(1, Ordering::AcqRel);
        r.p.world().release_submissions();
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(line.ordered(), 0);
        let f = cb(B, 6);
        r.p.world().hold_submissions();
        line.owed().fetch_add(1, Ordering::AcqRel);
        let (_, _) = r.commit(B, 6, &ops(Some(&[(A, 6)]), &asks()));
        assert_eq!(
            of(&posted, &[f]),
            [(SUB, f)],
            "A's finished: scheduled once taken"
        );
        line.owed().fetch_sub(1, Ordering::AcqRel);
        r.p.world().release_submissions();
        assert_eq!(of(&posted, &[f]), [(SUB, f), (SCHED, f)]);
        r.p.world().complete_all(CompleteOn::Caller);
        assert!(!line.owes());
    }

    /// A buffer that waits for a guest's event still holds its queue as it did beside the surface
    /// order: it gets its `CB_SUBMITTED` and `CB_SCHEDULED` at its scheduling, and a buffer behind
    /// it that waits on the GPU for a buffer of another queue gets them after it, at its own
    /// scheduling, not at its commit
    #[test]
    fn an_event_wait_still_holds_its_queue_beside_an_order() {
        use reims_vgpu_graphics::ops::{RGFX_OP_WAIT_EVENT, RgfxOpEvent};
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_SHARED_EVENT_CREATE, RGFX_EVT_CB_SCHEDULED, RgfxSharedEventCreate,
        };
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        let mut r = rig();
        let posted = posting(&mut r);
        let event = 2 << RGFX_CONTEXT_OBJ_ID_SHIFT | 7;
        let create = RgfxSharedEventCreate {
            header: RgfxMsgHeader::of(
                RGFX_CMD_SHARED_EVENT_CREATE,
                size_of::<RgfxSharedEventCreate>(),
                0,
            ),
            obj_id: event,
            initial_value: 0,
        };
        r.dec.set_context(Some(2));
        assert_eq!(r.dec.decode(&r.device, create.as_bytes()).unwrap(), Ok(()));
        r.p.world().hold_submissions();
        let (_, _) = r.commit(A, 5, &ops(Some(&[]), &[]));

        let wait = RgfxOpEvent {
            event_obj_id: event,
            value: 1,
        };
        let header = RgfxOpHeader {
            tag: RGFX_OP_WAIT_EVENT,
            flags: 0,
            len: (8 + size_of::<RgfxOpEvent>()) as u32,
        };
        let mut waits = header.as_bytes().to_vec();
        waits.extend_from_slice(wait.as_bytes());
        waits.extend(asks());
        let (h, o) = (cb(B, 1), cb(B, 2));
        let (outcome, _) = r.commit(B, 1, &ops(None, &waits));
        assert_eq!(outcome, Ok(()));
        let (held, line) = r
            .dec
            .queue_counts(B)
            .map(|c| (Arc::clone(&c.held), Arc::clone(&c.line)))
            .unwrap();
        assert_eq!(held.load(Ordering::Acquire), 1, "it holds its queue");
        let (outcome, calls) = r.commit(B, 2, &ops(Some(&[(A, 5)]), &asks()));
        assert_eq!(outcome, Ok(()));
        assert_eq!(events(&calls, WAIT), [(r.event(A), 5)]);
        assert!(
            of(&posted, &[h, o]).is_empty(),
            "both wait for the event's buffer"
        );

        r.p.world().release_submissions();
        assert_eq!(
            of(&posted, &[h, o]),
            [(SUB, h), (SCHED, h), (SUB, o), (SCHED, o)],
            "each at its scheduling, in their order"
        );
        assert_eq!(held.load(Ordering::Acquire), 0);
        assert_eq!(line.ordered(), 0);
    }

    /// A buffer answered on a doorbell's thread behind one that waits on the GPU for a buffer of
    /// another queue, answered between that buffer's take and its commit (as the queue's lane
    /// walks it), gets each record once and in its queue's order: its `CB_SUBMITTED` and its
    /// `CB_SCHEDULED` are the answer's, after the ordered buffer's, posted at its take, and no
    /// take or commit posts them again; once the platform takes both, nothing is posted again.
    #[test]
    fn a_doorbell_answer_behind_an_order_posts_each_record_once_in_order() {
        use reims_vgpu_graphics::wire::{RGFX_EVT_CB_COMPLETE, RGFX_EVT_CB_SCHEDULED};
        const SUB: u32 = RGFX_EVT_CB_SUBMITTED;
        const SCHED: u32 = RGFX_EVT_CB_SCHEDULED;
        const DONE: u32 = RGFX_EVT_CB_COMPLETE;
        let mut r = rig();
        let posted = posting(&mut r);
        r.p.world().hold_submissions();
        let (_, _) = r.commit(A, 5, &ops(Some(&[]), &[]));
        let (o, d) = (cb(B, 2), cb(B, 3));

        // The ordered buffer is taken; its walk and commit are still to come.
        let ordered = message(B, 2, &ops(Some(&[(A, 5)]), &asks()));
        r.dec.set_context(Some(context(B)));
        let begun = r
            .dec
            .begin_taken(&r.device, &ordered, Some(B), false)
            .unwrap()
            .unwrap();
        assert_eq!(of(&posted, &[o]), [(SUB, o), (SCHED, o)], "at its take");

        // The next buffer, now at the head of the ring, ends in its ask: the doorbell answers it.
        let next = message(B, 3, &ops(None, &asks()));
        let sink = Arc::clone(&posted);
        let answered = r
            .dec
            .decoders()
            .answer_at_doorbell_unwanted(context(B), &next, move |bytes| {
                // A CB_SUBMITTED or a CB_SCHEDULED, which share a layout.
                let m = <reims_vgpu_graphics::wire::RgfxCbScheduled as zerocopy::FromBytes>::read_from_bytes(
                    bytes,
                )
                .unwrap();
                sink.lock().push((m.header.r#type, m.cb_obj_id));
                true
            });
        assert!(answered, "no buffer before it holds its queue");
        let answered = [(SUB, o), (SCHED, o), (SUB, d), (SCHED, d)];
        assert_eq!(of(&posted, &[o, d]), answered);

        let finished = r
            .dec
            .finish_command_buffer(&r.device, &ordered, begun)
            .unwrap();
        assert_eq!(finished, Ok(()));
        assert_eq!(of(&posted, &[o, d]), answered, "nothing at its commit");
        let begun = r
            .dec
            .begin_taken(&r.device, &next, Some(B), false)
            .unwrap()
            .unwrap();
        let finished = r
            .dec
            .finish_command_buffer(&r.device, &next, begun)
            .unwrap();
        assert_eq!(finished, Ok(()));
        assert_eq!(
            of(&posted, &[o, d]),
            answered,
            "the answer's not again at the answered one's take or commit"
        );

        assert_eq!(r.p.world().release_submissions(), 3);
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            of(&posted, &[o, d]),
            [
                (SUB, o),
                (SCHED, o),
                (SUB, d),
                (SCHED, d),
                (DONE, o),
                (DONE, d)
            ],
            "posted once each"
        );
    }

    /// The waits of a buffer whose first ops came before it, in a piece already recorded, go to the
    /// GPU ahead of them: in a command buffer of their own, committed right before the piece's, the
    /// two one buffer to the guest
    #[test]
    fn a_buffer_s_waits_go_ahead_of_its_pieces() {
        use super::super::early::EarlyBuffers;
        use reims_vgpu_graphics::ops::{
            RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END, RGFX_OP_PIECES_BEFORE,
            RgfxOpPiecesBefore, RgfxRenderPassDesc,
        };
        use reims_vgpu_graphics::wire::{RGFX_EVT_CB_COMPLETE, RgfxCommandBufferPiece};
        let op = |tag, body: &[u8]| {
            let len = (8 + body.len()) as u32;
            let header = RgfxOpHeader { tag, flags: 0, len };
            [header.as_bytes(), body].concat()
        };
        let mut r = rig();
        let posted = posting(&mut r);
        let (outcome, _) = r.commit(A, 5, &ops(Some(&[]), &[]));
        assert_eq!(outcome, Ok(()));

        let pass = op(
            RGFX_OP_ENCODER_BEGIN_RENDER,
            RgfxRenderPassDesc::default().as_bytes(),
        );
        let early = EarlyBuffers::default();
        let piece = RgfxCommandBufferPiece {
            cb_obj_id: cb(B, 2),
            op_bytes: pass.len() as u32,
            ..RgfxCommandBufferPiece::default()
        };
        let taken = early.take(&sender(&r, B), B, &piece, pass.clone(), false);
        taken.expect("recorded").0.record();

        let before = RgfxOpPiecesBefore {
            op_bytes: pass.len() as u64,
        };
        let rest = [
            op(RGFX_OP_PIECES_BEFORE, before.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
        ]
        .concat();
        let whole = message(B, 2, &ops(Some(&[(A, 5)]), &rest));
        let (whole, its) = early.commit(B, whole);
        r.dec.set_context(Some(context(B)));
        let mark = r.p.call_log().mark();
        let begun = r.dec.begin_taken(&r.device, &whole, Some(B), false);
        let mut begun = begun.unwrap().unwrap();
        begun.pieces(its.expect("its pieces"));
        let done = r.dec.finish_command_buffer(&r.device, &whole, begun);
        assert_eq!(done.unwrap(), Ok(()));
        r.dec.end_message();

        let calls = r.p.call_log().since(mark);
        let on = |sel: &str| {
            let mut of = calls.iter().filter(|c| c.sel == sel);
            let call = of.next().unwrap_or_else(|| panic!("no {sel}: {calls:?}"));
            assert!(of.next().is_none(), "two of {sel}: {calls:?}");
            (call.seq, call.obj)
        };
        let ((_, waits), (first, part), (last, piece)) = (on(WAIT), on("commitPart"), on("commit"));
        assert_eq!(waits, part, "the wait is in the part");
        assert_ne!(part, piece);
        assert!(first < last, "the part went after the piece's");
        r.p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            of(&posted, &[cb(B, 2)])
                .iter()
                .filter(|(ty, _)| *ty == RGFX_EVT_CB_COMPLETE)
                .count(),
            1
        );
    }

    /// A decoder for a message of `queue`'s, as the host makes one for each.
    fn sender(r: &Rig, queue: u64) -> GraphicsDecoder<FakePlatform> {
        (r.dec.decoders()).sender(Some(context(queue)), r.dec.sinks.clone())
    }

    /// Carries out queue `queue`'s buffer at `seqno` of `ops` on a thread of its own, as a queue's
    /// service thread does: begun, then walked and committed, and let go of. Its outcome, and
    /// whether queue `named`'s buffer at `through` was prepared as its begin ended
    /// ([`commit_order::Until::Prepared`]).
    fn carry_out(
        r: &Rig,
        queue: u64,
        seqno: u64,
        ops: &[u8],
        (named, through): (u64, u64),
    ) -> std::thread::JoinHandle<(bool, Result<(), DecodeError>)> {
        let mut dec = sender(r, queue);
        let marks = r.dec.shared.surface_order.lock().marks(named);
        let (p, message) = (Arc::clone(&r.p), message(queue, seqno, ops));
        (std::thread::Builder::new().name(format!("queue-{queue:#x}")))
            .spawn(move || {
                let device = p.device();
                let begun = dec.begin_taken(&device, &message, Some(queue), false);
                let after = (marks.commit).reached(through, commit_order::Until::Prepared);
                let done = match begun.unwrap() {
                    Ok(begun) => dec.finish_command_buffer(&device, &message, begun).unwrap(),
                    Err(e) => Err(e),
                };
                (after, done)
            })
            .unwrap()
    }

    /// Two buffers whose `SURFACE_ORDER`s name each other, as names written wrong do (the bundle
    /// names only buffers posted before the post that names them), both published on their rings
    /// and neither walked, hold each other's begin: both queues' threads wait, and the log says of
    /// one of them, as of one such wait a minute, the buffer it waits for. A guest's own
    /// teardown ends the hold: the close of one buffer's process ends its queue, and with it both
    /// waits, and the other process's buffer goes on as one whose named queue ended does
    #[test]
    fn buffers_naming_each_other_hold_their_queues_until_a_process_closes() {
        let r = rig();
        for queue in [A, B] {
            r.dec.surface_order_queue_made(queue, Arc::new(|| Some(1)));
        }
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let x = carry_out(&r, A, 1, &ops(Some(&[(B, 1)]), &[]), (B, 1));
        let y = carry_out(&r, B, 1, &ops(Some(&[(A, 1)]), &[]), (A, 1));
        let (a, b) = {
            let mut order = r.dec.shared.surface_order.lock();
            (order.marks(A), order.marks(B))
        };
        assert!(
            crate::graphics::tests::eventually(|| a.commit.has_waiters() && b.commit.has_waiters()),
            "each begin waits for the other's buffer"
        );
        let line = |queue: u64, named: u64| {
            format!(
                "queue {queue:#x}'s buffer 1 waits at its begin for queue {named:#x}'s buffer 1 \
                 (the host took that queue's buffers through 0 and committed them through 0)"
            )
        };
        let mut lines = Vec::new();
        let said = crate::graphics::tests::eventually(|| {
            lines.extend(logs.take().into_iter().map(|(_, _, line)| line));
            [line(A, B), line(B, A)]
                .iter()
                .any(|want| lines.iter().any(|l| l.contains(want.as_str())))
        });
        assert!(said, "a begin's wait is named: {lines:?}");
        assert!(!x.is_finished() && !y.is_finished(), "a begin went on");

        r.dec.drop_context(&r.device, context(A));
        assert!(
            crate::graphics::tests::eventually(|| x.is_finished() && y.is_finished()),
            "the close ended neither wait"
        );
        let _ = x.join().unwrap();
        let (_, done) = y.join().unwrap();
        assert_eq!(done, Ok(()), "process 2's buffer goes on");
        assert_eq!(r.dec.shared.surface_order.lock().counts().begins_waited, 2);
    }

    /// A buffer whose begin waits for a buffer it names that the host has not walked holds no
    /// ticket of the commit order meanwhile: a doorbell's thread does not answer it, as the
    /// buffer it names has not finished, so the named buffer, carried out meanwhile, is prepared
    /// and committed waiting for nothing of it, and the waiting buffer begins only once it is
    /// prepared, then gets its `CB_SUBMITTED` and commits. Answered on the doorbell's thread, it
    /// would take its ticket before the named buffer's begin, and the named buffer's commit would
    /// wait for that ticket
    #[test]
    fn a_buffer_waiting_for_one_it_names_is_answered_on_no_doorbell() {
        let mut r = rig();
        let posted = posting(&mut r);
        for queue in [A, B] {
            r.dec.surface_order_queue_made(queue, Arc::new(|| Some(1)));
        }
        let waiting = message(B, 1, &ops(Some(&[(A, 1)]), &asks()));
        let answered =
            (r.dec.decoders()).answer_at_doorbell_unwanted(context(B), &waiting, |_| true);
        assert!(!answered, "answered with the buffer it names not walked");
        let x = carry_out(&r, B, 1, &ops(Some(&[(A, 1)]), &asks()), (A, 1));
        let a = r.dec.shared.surface_order.lock().marks(A);
        assert!(
            crate::graphics::tests::eventually(|| a.commit.has_waiters()),
            "its begin does not wait"
        );
        assert!(of(&posted, &[cb(B, 1)]).is_empty(), "answered at its take");

        let named = message(A, 1, &ops(Some(&[]), &[]));
        let mut dec = sender(&r, A);
        let begun = (dec.begin_taken(&r.device, &named, Some(A), false).unwrap()).unwrap();
        let done = dec.finish_command_buffer(&r.device, &named, begun).unwrap();
        assert_eq!(done, Ok(()));
        drop(dec);
        assert!(
            crate::graphics::tests::eventually(|| x.is_finished()),
            "the waiting buffer never began"
        );
        let (after, done) = x.join().unwrap();
        assert!(after, "begun before the buffer it names was prepared");
        assert_eq!(done, Ok(()));
        assert!(
            of(&posted, &[cb(B, 1)]).contains(&(RGFX_EVT_CB_SUBMITTED, cb(B, 1))),
            "no CB_SUBMITTED"
        );
    }
}
