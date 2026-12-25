//! The order the host commits a process's command buffers in across its queues
//! (`RGFX_FEATURE_COMMIT_ORDER`; docs/graphics-kext/design.md, "Commit order").
//!
//! Metal orders a tracked resource across a process's queues by the order the command buffers
//! were committed in (docs/graphics-kext/dgpu-oracle.md, Q6), and the platform orders it by the
//! order the host commits to it. A plain commit returns once the buffer is on its queue's ring, and
//! each queue's ring is taken on a thread of its own, so the bundle names the order: a buffer that
//! holds [`RGFX_OP_COMMIT_ORDER`] names the latest buffer each other queue of its process put on
//! its ring before it, and is committed only once those queues have committed through them.
//!
//! - **The marks.** Each queue's [`CommitMark`] (in its [`Marks`]) holds the highest seqno of its
//!   ring whose buffer was begun (its place in the commit order's tickets taken), and the highest
//!   whose buffer was committed, stood in for or failed. A buffer's handle raises the second as
//!   the message ends ([`super::GraphicsDecoder::end_message`], or the handle's drop), which in a
//!   queue's lane is before its turn passes, so the queue's buffers raise it in its ring's order.
//! - **Two waits** ([`wait`]). Before a buffer that names other queues takes its place among the
//!   tickets (its mark, at its begin on its queue's service thread), it waits until the buffers
//!   it names are begun ([`Until::Begun`]); an answer on a doorbell's thread, which waits for
//!   nothing, is left to the take where one is not. Then, after its turn in its queue and the
//!   tickets, it waits until they are committed ([`Until::Committed`]). The first keeps the
//!   tickets from crossing the order: a buffer it names never waits for a ticket issued after its
//!   own begin, so never for the buffer that names it, or for one of that buffer's queue taken
//!   after it. Each wait of a commit is then for a buffer begun before it, and the waits end.
//! - **No lock held.** A wait sleeps on the named queue's mark, which wakes it as the mark rises,
//!   in slices of [`WAIT_SLICE`], and ends where the named queue ends, its own queue ends (its
//!   destroy, or its context's close), or a reset of the device is under way ([`Cancel`]). So a
//!   process that names a cycle (each buffer named was on its ring before the one that names it,
//!   so the bundle never does) holds up only its own queues' threads, until it closes.
//! - **What names nothing** ([`super::surface_order::SurfaceOrder::commit_after`]): the buffer's
//!   own queue, whose order is its ring's; a queue of another context, which the guest's process
//!   cannot name; a queue the host does not hold, or holds ended; a seqno past every one the
//!   queue's ring has published; and one its mark has reached.
//! - **Cost.** A buffer that holds no op pays two atomic raises of its queue's marks, and a load of
//!   their waiters each. One that holds the op takes the order's lock once at its begin, and waits
//!   only where the queues' threads took the buffers in another order than the guest posted them.
//!
//! [`RGFX_OP_COMMIT_ORDER`]: reims_vgpu_graphics::ops::RGFX_OP_COMMIT_ORDER

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};

use super::surface_order::Marks;

/// The longest a wait sleeps at once before it looks at its own queue and the device's reset
/// again; the named queue's mark wakes it at once as it rises.
pub(crate) const WAIT_SLICE: Duration = Duration::from_millis(10);

/// One queue's place in its process's commit order: how far its buffers have been begun and
/// committed.
#[derive(Default)]
pub(crate) struct CommitMark {
    /// The highest seqno of the queue's ring whose buffer took its place among the commit order's
    /// tickets.
    begun: AtomicU64,
    /// The highest seqno of the queue's ring whose buffer was committed, stood in for or failed.
    through: AtomicU64,
    /// The highest seqno of the queue's ring whose buffer is prepared ([`Until::Prepared`]): its
    /// begin on the queue's service thread returned, with no buffer of the queue up to it holding
    /// a video op uncommitted then.
    prepared: AtomicU64,
    /// The highest seqno of the queue's ring whose buffer, begun, holds a video op.
    video: AtomicU64,
    /// The queue ended (its destroy, or its context's close): no wait for it waits more.
    ended: AtomicBool,
    /// How many threads wait on the mark; one that raises it wakes them only where any do.
    waiters: AtomicUsize,
    /// Held around a waiter's look at the mark and around the wake after it moves, so no wake is
    /// missed; never held while a waiter sleeps.
    lock: Mutex<()>,
    moved: Condvar,
}

/// What a [`wait`] waits for of each queue it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Until {
    /// The buffer named took its place among the commit order's tickets.
    Begun,
    /// The buffer named was committed, stood in for or failed.
    Committed,
    /// The buffer named is prepared ([`CommitMark::prepare`]): its begin returned, so every use it
    /// counts among a device cache's users is counted and every fill and GPU wait its begin adds
    /// is fixed, and no buffer of its queue up to it holds a video op uncommitted; or it was
    /// committed. A buffer whose `SURFACE_ORDER` names it may begin then, its own uses counted
    /// after the named buffer's, so no fill of the named buffer's waits for it (the module doc of
    /// `surface_order`, "A buffer named before the host walks it").
    Prepared,
}

impl CommitMark {
    /// The queue's buffer at `seqno` took its place among the commit order's tickets, after every
    /// one before it on its ring.
    pub(crate) fn begin(&self, seqno: u64) {
        if self.begun.fetch_max(seqno, Ordering::SeqCst) < seqno {
            self.wake();
        }
    }

    /// The queue's buffer at `seqno` was committed, stood in for or failed, after every one before
    /// it on its ring.
    pub(crate) fn raise(&self, seqno: u64) {
        if self.through.fetch_max(seqno, Ordering::SeqCst) < seqno {
            self.wake();
        }
    }

    /// The queue's buffer at `seqno`'s begin on the queue's service thread returned, `video` where
    /// it holds a video op. A buffer holding one is never prepared before its commit: its walk's
    /// video ops wait on the CPU for fills and keep landings its waiters are held for. Nor is a
    /// buffer while one before it on the queue holding one is uncommitted. Begins run one at a
    /// time in ring order on the queue's service thread, so the mark only rises; a stale read of
    /// `through` only leaves it lower, and its waiters wait for the commit, as before.
    pub(crate) fn prepare(&self, seqno: u64, video: bool) {
        if video {
            self.video.fetch_max(seqno, Ordering::SeqCst);
            return;
        }
        if self.video.load(Ordering::SeqCst) > self.through.load(Ordering::SeqCst) {
            return;
        }
        if self.prepared.fetch_max(seqno, Ordering::SeqCst) < seqno {
            self.wake();
        }
    }

    /// Whether a thread waits on the mark: a commit of another of the process's queues that names
    /// the queue ([`wait`]).
    pub(crate) fn has_waiters(&self) -> bool {
        self.waiters.load(Ordering::SeqCst) > 0
    }

    /// Whether the queue ended ([`Self::end`]).
    pub(crate) fn has_ended(&self) -> bool {
        self.ended.load(Ordering::SeqCst)
    }

    /// The queue ended: its waiters go on.
    pub(crate) fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
        self.wake();
    }

    /// The highest seqno of the queue's ring whose buffer was committed, stood in for or failed.
    pub(crate) fn through(&self) -> u64 {
        self.through.load(Ordering::SeqCst)
    }

    /// Whether the queue's buffers through `seqno` were committed, stood in for or failed, the
    /// queue's end aside.
    pub(crate) fn committed_through(&self, seqno: u64) -> bool {
        self.through.load(Ordering::SeqCst) >= seqno
    }

    /// Whether a wait for the queue's buffer at `seqno` is over: it got as far as `until`, or the
    /// queue ended. A buffer committed was begun.
    pub(crate) fn reached(&self, seqno: u64, until: Until) -> bool {
        (until == Until::Begun && self.begun.load(Ordering::SeqCst) >= seqno)
            || (until == Until::Prepared && self.prepared.load(Ordering::SeqCst) >= seqno)
            || self.through.load(Ordering::SeqCst) >= seqno
            || self.ended.load(Ordering::SeqCst)
    }

    /// How far the queue's buffers have been begun and committed (for the tests).
    #[cfg(test)]
    pub(crate) fn state(&self) -> (u64, u64) {
        (
            self.begun.load(Ordering::SeqCst),
            self.through.load(Ordering::SeqCst),
        )
    }

    /// Wakes the mark's waiters, where any wait. A waiter counts itself before it looks at the
    /// mark under the lock, and the lock is taken here after the move: it either sees the move or
    /// sleeps before this wake.
    fn wake(&self) {
        if self.waiters.load(Ordering::SeqCst) == 0 {
            return;
        }
        drop(self.lock.lock());
        self.moved.notify_all();
    }
}

/// The device's resets, which end every wait so none holds a reset up, as the reset waits for the
/// work begun before it ([`super::Decoders::resetting`]): a count, even while none is under way,
/// odd while one or more are. They nest: the control thread's reset and the host's settle
/// (`GraphicsControl::settle_for_reset`) each begin and end one, in either order or at once, and
/// the count moves at the first begin and at the last end.
#[derive(Default)]
pub(crate) struct Cancel {
    /// The count.
    count: AtomicU64,
    /// The resets under way.
    under_way: Mutex<u32>,
}

impl Cancel {
    /// The count's value now.
    pub(crate) fn now(&self) -> u64 {
        self.count.load(Ordering::SeqCst)
    }

    /// Whether a reset is under way, or came, since the count read `begun` ([`Self::now`]): a wait
    /// begun then ends.
    pub(crate) fn cut_since(&self, begun: u64) -> bool {
        !begun.is_multiple_of(2) || self.now() != begun
    }

    /// A reset is under way: every wait ends, and none waits until it and every other under way
    /// are done.
    pub(crate) fn begin(&self) {
        let mut under_way = self.under_way.lock();
        if *under_way == 0 {
            self.count.fetch_add(1, Ordering::SeqCst);
        }
        *under_way += 1;
    }

    /// A reset begun ([`Self::begin`]) is done: once none is under way, waits wait again.
    pub(crate) fn end(&self) {
        let mut under_way = self.under_way.lock();
        debug_assert!(*under_way > 0, "a reset's end with none under way");
        if *under_way == 0 {
            return;
        }
        *under_way -= 1;
        if *under_way == 0 {
            self.count.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// What [`wait`] did (for the tests): whether it slept, and whether it ended without every named
/// queue's mark reached (its own queue ended, or a reset came).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Waited {
    pub(crate) slept: bool,
    pub(crate) cut_short: bool,
}

/// Waits, with no lock of the decoder's held, until each queue of `after` has got as far as
/// `until` through its seqno, where the buffer's own queue (`own`, its marks) has not ended and no
/// reset of `cancel`'s is or was under way since the wait began. One that stands is said in the
/// log ([`OpenWait`]).
pub(crate) fn wait(
    after: &[(Arc<Marks>, u64)],
    own: Option<&Marks>,
    cancel: &Cancel,
    until: Until,
) -> Waited {
    let what = match until {
        Until::Begun => "commit-order-begun",
        Until::Committed => "commit-order",
        Until::Prepared => "commit-order-prepared",
    };
    let mut open = OpenWait::new(what);
    let mut slept = |at: usize| {
        if open.due() {
            let seqno = after.get(at).map_or(0, |&(_, seqno)| seqno);
            open.say(format!(
                "a command buffer waits for buffer {seqno} of another queue ({until:?})"
            ));
        }
    };
    wait_telling(after, own, cancel, (until, what), &mut slept)
}

/// [`wait`], timed among the long waits as `what`, telling `slept` after each slice it slept,
/// with no lock held, the index in `after` of the queue it waits for then: so its caller names
/// one that stands in the log ([`OpenWait`]).
pub(crate) fn wait_telling(
    after: &[(Arc<Marks>, u64)],
    own: Option<&Marks>,
    cancel: &Cancel,
    (until, what): (Until, &'static str),
    slept: &mut dyn FnMut(usize),
) -> Waited {
    let mut waited = Waited::default();
    let began = reims_vgpu_vulkan::core::long_waits::begin();
    let begun = cancel.now();
    let over = || {
        own.is_some_and(|own| own.commit.ended.load(Ordering::SeqCst)) || cancel.cut_since(begun)
    };
    for (at, (marks, seqno)) in after.iter().enumerate() {
        let mark = &marks.commit;
        if mark.reached(*seqno, until) {
            continue;
        }
        mark.waiters.fetch_add(1, Ordering::SeqCst);
        let mut guard = mark.lock.lock();
        loop {
            if mark.reached(*seqno, until) {
                break;
            }
            if over() {
                waited.cut_short = true;
                break;
            }
            waited.slept = true;
            let _ = mark.moved.wait_for(&mut guard, WAIT_SLICE);
            MutexGuard::unlocked(&mut guard, || slept(at));
        }
        drop(guard);
        mark.waiters.fetch_sub(1, Ordering::SeqCst);
        if waited.cut_short {
            break;
        }
    }
    began.end(what);
    waited
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc;
    use std::thread::JoinHandle;

    use reims_vgpu_graphics::ops::{
        RGFX_COMMAND_BUFFER_OPS_OFFSET, RGFX_OP_COMMIT_ORDER, RGFX_OP_SUBMITTED, RgfxCommandBuffer,
        RgfxOpHeader, RgfxSurfaceOrderWait,
    };
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_COMMAND_BUFFER, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_QUEUE_CREATE,
        RGFX_CONTEXT_OBJ_ID_SHIFT, RgfxMsgHeader, RgfxObjectDestroy, RgfxQueueCreate,
    };
    use reims_vgpu_vulkan::core::sync::Mutex;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use zerocopy::IntoBytes;

    use super::super::{DecodeError, GraphicsDecoder};

    /// Queues 1 and 2 of process 1, and queue 1 of process 2.
    const A: u64 = 1 << RGFX_CONTEXT_OBJ_ID_SHIFT | 1;
    const A2: u64 = 1 << RGFX_CONTEXT_OBJ_ID_SHIFT | 2;
    const B: u64 = 2 << RGFX_CONTEXT_OBJ_ID_SHIFT | 1;

    struct Rig {
        p: Arc<FakePlatform>,
        dec: GraphicsDecoder<FakePlatform>,
        /// The buffers answered `CB_SUBMITTED`, in order.
        submitted: Arc<Mutex<Vec<u64>>>,
    }

    /// A decoder holding queues [`A`] and [`A2`] of process 1 and [`B`] of process 2.
    fn rig() -> Rig {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let mut dec = GraphicsDecoder::<FakePlatform>::new(
            Arc::clone(&p),
            Arc::new(reims_vgpu_graphics::region::Region::new(0x10000).unwrap()),
        );
        let submitted = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&submitted);
        dec.set_submitted_sink(Arc::new(move |m| sink.lock().push(m.cb_obj_id)));
        for queue in [A, A2, B] {
            let create = RgfxQueueCreate {
                header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
                obj_id: queue,
                ..RgfxQueueCreate::default()
            };
            dec.set_context(Some(context(queue)));
            assert_eq!(dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        }
        Rig { p, dec, submitted }
    }

    fn context(queue: u64) -> u32 {
        (queue >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32
    }

    fn cb(queue: u64, seqno: u64) -> u64 {
        queue + 0x100 + seqno
    }

    /// The ops of a buffer that names `names` in its `COMMIT_ORDER` (none where empty), and asks
    /// for its `CB_SUBMITTED` where `asks`, as the bundle sends them.
    fn ops(names: &[(u64, u64)], asks: bool) -> Vec<u8> {
        let mut ops = Vec::new();
        if !names.is_empty() {
            let header = RgfxOpHeader {
                tag: RGFX_OP_COMMIT_ORDER,
                flags: 0,
                len: (8 + 16 * names.len()) as u32,
            };
            ops.extend_from_slice(header.as_bytes());
            for &(queue_obj_id, seqno) in names {
                let w = RgfxSurfaceOrderWait {
                    queue_obj_id,
                    seqno,
                };
                ops.extend_from_slice(w.as_bytes());
            }
        }
        if asks {
            let header = RgfxOpHeader {
                tag: RGFX_OP_SUBMITTED,
                flags: 0,
                len: 8,
            };
            ops.extend_from_slice(header.as_bytes());
        }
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
        /// A decoder for a message of `queue`'s, as the host makes one for each.
        fn sender(&self, queue: u64) -> GraphicsDecoder<FakePlatform> {
            (self.dec.decoders()).sender(Some(context(queue)), self.dec.sinks.clone())
        }

        /// Carries out queue `queue`'s buffer at `seqno` of `ops` on a thread named `name`, as a
        /// queue's service thread and its lane do: begun, walked and committed, and let go of.
        fn carry_out(
            &self,
            name: &str,
            queue: u64,
            seqno: u64,
            ops: &[u8],
        ) -> JoinHandle<Result<(), DecodeError>> {
            let mut dec = self.sender(queue);
            let (p, message) = (Arc::clone(&self.p), message(queue, seqno, ops));
            (std::thread::Builder::new().name(name.into()))
                .spawn(move || {
                    let device = p.device();
                    let begun = dec
                        .begin_taken(&device, &message, Some(queue), false)
                        .unwrap()?;
                    dec.finish_command_buffer(&device, &message, begun).unwrap()
                })
                .unwrap()
        }

        /// The threads that committed buffers, in commit order.
        fn commits(&self) -> Vec<String> {
            (self.p.call_log().calls_to("commit").into_iter())
                .map(|c| c.thread.unwrap_or_default())
                .collect()
        }

        /// Whether a thread waits on queue `queue`'s mark.
        fn waited_on(&self, queue: u64) -> bool {
            (self.dec.shared.surface_order.lock().marks(queue))
                .commit
                .has_waiters()
        }

        /// How far queue `queue`'s buffers were begun and committed.
        fn state(&self, queue: u64) -> (u64, u64) {
            self.dec
                .shared
                .surface_order
                .lock()
                .marks(queue)
                .commit
                .state()
        }

        /// Destroys queue `queue`, as ring 0 does.
        fn destroy(&mut self, queue: u64) {
            let destroy = RgfxObjectDestroy {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_OBJECT_DESTROY,
                    size_of::<RgfxObjectDestroy>(),
                    0,
                ),
                obj_id: queue,
            };
            self.dec.set_context(Some(context(queue)));
            let device = self.p.device();
            assert_eq!(
                self.dec.decode(&device, destroy.as_bytes()).unwrap(),
                Ok(())
            );
        }
    }

    /// `thread`'s outcome, once it ends, polled for as the graphics tests poll
    /// ([`crate::graphics::tests::eventually`]: a loaded host starves the decoder's threads for
    /// seconds).
    fn joined<T>(thread: JoinHandle<T>, what: &str) -> T {
        until(&format!("{what}'s end"), || thread.is_finished());
        thread.join().unwrap()
    }

    /// Waits until `done`, polled for as the graphics tests poll
    /// ([`crate::graphics::tests::eventually`]).
    fn until(what: &str, done: impl Fn() -> bool) {
        assert!(
            crate::graphics::tests::eventually(done),
            "{what} never came"
        );
    }

    /// A buffer that names a buffer of another queue of its process takes its place among the
    /// tickets only once that buffer is begun, and is committed only once it is: the host took
    /// it first, and commits it after. Meanwhile it waits on the named queue's mark, which a walk
    /// of that queue in parts sees ([`CommitMark::has_waiters`]).
    #[test]
    fn a_buffer_is_begun_and_committed_after_the_buffer_of_another_queue_it_names() {
        let r = rig();
        let x = r.carry_out("x", A2, 3, &ops(&[(A, 5)], false));
        until("its wait for the begin of the buffer it names", || {
            r.waited_on(A)
        });
        assert_eq!(r.state(A2), (0, 0), "begun before the buffer it names");

        let device = r.p.device();
        let mut y = r.sender(A);
        let named = message(A, 5, &ops(&[], false));
        let begun = y
            .begin_taken(&device, &named, Some(A), false)
            .unwrap()
            .unwrap();
        assert_eq!(r.state(A), (5, 0));
        until("its begin", || r.state(A2).0 == 3);
        until("its wait on the named queue", || r.waited_on(A));
        assert!(
            r.commits().is_empty(),
            "committed before the buffer it names"
        );
        assert_eq!(
            y.finish_command_buffer(&device, &named, begun).unwrap(),
            Ok(())
        );
        drop(y);
        assert_eq!(r.state(A), (5, 5));
        assert_eq!(joined(x, "the buffer"), Ok(()));
        let commits = r.commits();
        assert_eq!(commits.len(), 2);
        assert_eq!(commits[1], "x", "{commits:?}");
        assert_eq!(r.state(A2), (3, 3));
    }

    /// A buffer named by a buffer of another queue does not wait for a ticket taken after its
    /// own begin: the queue that names it takes its later buffers, one asking for its
    /// `CB_SUBMITTED` among them, only once the buffer named is begun. Else the buffer named
    /// would wait for that ticket, the ticket's buffer for its turn behind the buffer that names
    /// it, and that one for the buffer named.
    #[test]
    fn a_buffer_named_never_waits_for_a_ticket_of_the_queue_that_names_it() {
        let r = rig();
        let (to_lane, lane) = mpsc::channel::<(GraphicsDecoder<FakePlatform>, Vec<u8>, _)>();
        let namer = r.sender(A2);
        let asker = r.sender(A2);
        let p = Arc::clone(&r.p);
        let service = (std::thread::Builder::new().name("x-service".into()))
            .spawn(move || {
                let device = p.device();
                for (mut dec, message) in [
                    (namer, message(A2, 3, &ops(&[(A, 5)], false))),
                    (asker, message(A2, 4, &ops(&[], true))),
                ] {
                    let begun = dec.begin_taken(&device, &message, Some(A2), false).unwrap();
                    to_lane.send((dec, message, begun)).unwrap();
                }
            })
            .unwrap();
        let p = Arc::clone(&r.p);
        let lane = (std::thread::Builder::new().name("x-lane".into()))
            .spawn(move || {
                let device = p.device();
                let mut outcomes = Vec::new();
                for (dec, message, begun) in lane {
                    let begun = begun.unwrap();
                    outcomes.push(dec.finish_command_buffer(&device, &message, begun).unwrap());
                }
                outcomes
            })
            .unwrap();
        // The service thread waits in the begin of the buffer that names, so it takes no later
        // buffer.
        until("the begin's wait for the buffer named", || r.waited_on(A));
        assert!(
            !r.submitted.lock().contains(&cb(A2, 4)),
            "its later buffer taken before the buffer named was begun"
        );

        let y = r.carry_out("y", A, 5, &ops(&[], false));
        assert_eq!(joined(y, "the buffer named"), Ok(()));
        joined(service, "the queue's service thread");
        assert_eq!(joined(lane, "the queue's lane"), [Ok(()), Ok(())]);
        assert_eq!(r.commits(), ["y", "x-lane", "x-lane"]);
        assert_eq!(*r.submitted.lock(), [cb(A2, 4)]);
    }

    /// A process that names a cycle (which the bundle never does) holds up only its own queues:
    /// another process's buffers are carried out meanwhile, and its context's close ends the
    /// waits, so its buffers' work goes on as any in flight at a close does.
    #[test]
    fn a_cycle_holds_only_its_own_queues_until_its_context_closes() {
        let mut r = rig();
        let (a, a2) = {
            let mut order = r.dec.shared.surface_order.lock();
            (order.marks(A), order.marks(A2))
        };
        let x = r.carry_out("x", A2, 3, &ops(&[(A, 5)], false));
        let y = r.carry_out("y", A, 5, &ops(&[(A2, 3)], false));
        until("each one's wait for the other's begin", || {
            r.waited_on(A) && r.waited_on(A2)
        });
        assert!(!x.is_finished() && !y.is_finished());

        let device = r.p.device();
        r.dec.set_context(Some(2));
        for seqno in 1..=3 {
            let other = message(B, seqno, &ops(&[], false));
            assert_eq!(r.dec.decode(&device, &other).unwrap(), Ok(()));
        }
        assert_eq!(r.commits().len(), 3, "another process's buffers held");
        let create = RgfxQueueCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>(), 0),
            obj_id: B + 1,
            ..RgfxQueueCreate::default()
        };
        assert_eq!(r.dec.decode(&device, create.as_bytes()).unwrap(), Ok(()));
        assert!(!x.is_finished() && !y.is_finished());

        r.dec.drop_context(&device, 1);
        let _ = joined(x, "a buffer of the cycle");
        let _ = joined(y, "a buffer of the cycle");
        // Each ended its message as any does: begun, and committed or failed.
        assert_eq!(a.commit.state(), (5, 5));
        assert_eq!(a2.commit.state(), (3, 3));
    }

    /// A buffer named whose begin fails (its op stream's length wrong, its fixed part cut short,
    /// or its command buffer refused) holds up the buffer that names it no more than one carried
    /// out: that one is begun once the failed one got as far as it will, and committed once its
    /// failure is posted.
    #[test]
    fn a_buffer_named_whose_begin_fails_lets_the_buffer_that_names_it_go_on() {
        use reims_vgpu_vulkan::core::testkit::Step;
        use zerocopy::FromBytes;

        for how in ["op_bytes", "short", "refused"] {
            let r = rig();
            let x = r.carry_out("x", A2, 3, &ops(&[(A, 5)], false));
            until("its wait for the begin of the buffer it names", || {
                r.waited_on(A)
            });
            assert_eq!(r.state(A2), (0, 0), "begun before the buffer it names");

            let device = r.p.device();
            let mut y = r.sender(A);
            let mut named = message(A, 5, &ops(&[], false));
            match how {
                "op_bytes" => {
                    let (mut m, _) = RgfxCommandBuffer::read_from_prefix(&named).unwrap();
                    m.op_bytes = 8;
                    named[..size_of::<RgfxCommandBuffer>()].copy_from_slice(m.as_bytes());
                }
                "short" => named.truncate(size_of::<RgfxMsgHeader>() + 4),
                _ => r.p.script().push("commandBuffer", Step::Nil),
            }
            let failed = y.begin_taken(&device, &named, Some(A), false).unwrap();
            let expected = if how == "refused" {
                DecodeError::Refused
            } else {
                DecodeError::Malformed
            };
            assert_eq!(failed.err(), Some(expected), "{how}");
            until("its begin", || r.state(A2).0 == 3);
            // Its begin's wait ended before its begin: a wait seen now is its commit's.
            until("its commit's wait for the failure", || r.waited_on(A));
            assert!(r.commits().is_empty(), "committed before the failure");
            drop(y);
            assert_eq!(joined(x, "the buffer"), Ok(()));
            assert_eq!(r.commits(), ["x"]);
        }
    }

    /// A wait for another queue's commit ends where that queue ends, or the buffer's own queue
    /// ends, and the buffer is committed then.
    #[test]
    fn a_wait_for_commits_ends_where_either_queue_ends() {
        for gone in [A, A2] {
            let mut r = rig();
            let device = r.p.device();
            let mut y = r.sender(A);
            let named = message(A, 5, &ops(&[], false));
            let begun = y
                .begin_taken(&device, &named, Some(A), false)
                .unwrap()
                .unwrap();
            let x = r.carry_out("x", A2, 3, &ops(&[(A, 5)], false));
            until("its wait for the buffer it names", || r.waited_on(A));
            assert!(
                r.commits().is_empty(),
                "committed before the buffer it names"
            );
            r.destroy(gone);
            assert_eq!(joined(x, "the wait"), Ok(()));
            assert_eq!(r.commits(), ["x"]);
            drop(begun);
            drop(y);
        }
    }

    /// A reset of the device under way ends every wait, and none waits until it is done; then
    /// they wait again.
    #[test]
    fn a_wait_for_commits_ends_while_the_device_resets() {
        let r = rig();
        let device = r.p.device();
        let mut y = r.sender(A);
        let named = message(A, 5, &ops(&[], false));
        let begun = y
            .begin_taken(&device, &named, Some(A), false)
            .unwrap()
            .unwrap();
        let x = r.carry_out("x", A2, 3, &ops(&[(A, 5)], false));
        until("its wait for the buffer it names", || r.waited_on(A));
        assert!(
            r.commits().is_empty(),
            "committed before the buffer it names"
        );
        r.dec.decoders().resetting();
        assert_eq!(joined(x, "the wait"), Ok(()));
        let during = r.carry_out("during", A2, 4, &ops(&[(A, 5)], false));
        assert_eq!(joined(during, "a wait begun during the reset"), Ok(()));
        r.dec.decoders().reset_done();

        let after = r.carry_out("after", A2, 6, &ops(&[(A, 5)], false));
        until("a wait after the reset", || r.waited_on(A));
        assert!(!after.is_finished(), "a wait after the reset did not wait");
        assert_eq!(
            y.finish_command_buffer(&device, &named, begun).unwrap(),
            Ok(())
        );
        drop(y);
        assert_eq!(joined(after, "the wait after the reset"), Ok(()));
        let commits = r.commits();
        assert_eq!(commits[..2], ["x", "during"]);
        assert_eq!(commits[3], "after");
    }

    /// What a buffer's `COMMIT_ORDER` names that it is committed after: each queue once, at the
    /// highest seqno named, and nothing of its own queue, queue or seqno 0, another process's
    /// queue, a queue the host does not hold or holds ended, a seqno past what the queue's ring
    /// published, or one committed.
    #[test]
    fn commit_order_names_only_its_process_s_other_live_queues() {
        let mut r = rig();
        let (a, a2) = {
            let mut order = r.dec.shared.surface_order.lock();
            (order.marks(A), order.marks(A2))
        };
        r.dec.surface_order_queue_made(A2, Arc::new(|| Some(4)));
        let named = |r: &Rig, queue: u64, names: &[(u64, u64)]| {
            let order = r.dec.shared.surface_order.lock();
            let waits = names
                .iter()
                .map(|&(queue_obj_id, seqno)| RgfxSurfaceOrderWait {
                    queue_obj_id,
                    seqno,
                });
            (order.commit_after(queue, waits).into_iter())
                .map(|(marks, seqno)| {
                    let queue = if Arc::ptr_eq(&marks, &a) {
                        A
                    } else if Arc::ptr_eq(&marks, &a2) {
                        A2
                    } else {
                        0
                    };
                    (queue, seqno)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(named(&r, A, &[(A, 5)]), [], "its own queue");
        assert_eq!(named(&r, A, &[(0, 5), (A2, 0)]), []);
        assert_eq!(named(&r, A, &[(B, 5)]), [], "another process's queue");
        assert_eq!(
            named(&r, A, &[(A | 9, 5)]),
            [],
            "a queue the host does not hold"
        );
        assert_eq!(named(&r, A, &[(A2, 5)]), [], "past what its ring published");
        assert_eq!(named(&r, A, &[(A2, 2), (A2, 4), (A2, 3)]), [(A2, 4)]);
        assert_eq!(named(&r, A2, &[(A, 7), (A, 9)]), [(A, 9)]);
        a2.commit.raise(4);
        assert_eq!(named(&r, A, &[(A2, 4)]), [], "committed");

        let begun = |r: &Rig, names: &[(u64, u64)]| {
            let order = r.dec.shared.surface_order.lock();
            let waits = names
                .iter()
                .map(|&(queue_obj_id, seqno)| RgfxSurfaceOrderWait {
                    queue_obj_id,
                    seqno,
                });
            order.commit_begun(A2, waits)
        };
        assert!(!begun(&r, &[(A, 9)]));
        a.commit.begin(9);
        assert!(begun(&r, &[(A, 9)]));
        assert!(!begun(&r, &[(A, 9), (A, 10)]));
        r.destroy(A);
        assert_eq!(named(&r, A2, &[(A, 10)]), [], "a queue ended");
        assert!(begun(&r, &[(A, 10)]));
    }

    /// An answer on a doorbell's thread takes a buffer's place among the tickets only where the
    /// buffers its `COMMIT_ORDER` names are begun, and notes it begun.
    #[test]
    fn an_answer_at_the_doorbell_waits_for_no_buffer_named() {
        let r = rig();
        let asking = message(A2, 3, &ops(&[(A, 5)], true));
        let answer = || (r.dec.decoders()).answer_at_doorbell_unwanted(1, &asking, |_| true);
        assert!(!answer(), "answered before the buffer it names was begun");
        assert_eq!(r.state(A2), (0, 0));
        r.dec.shared.surface_order.lock().marks(A).commit.begin(5);
        assert!(answer());
        assert_eq!(r.state(A2), (3, 0));
    }

    /// Two queues' buffers keep the order of their places, whichever is begun first: one that
    /// names a buffer of the other queue is answered only once that buffer has its place, given as
    /// its queue's thread took it, and is committed after it, though the named one's begin and walk
    /// come later. A buffer given its place that asks for nothing holds up no buffer of another
    /// queue that does not name it.
    #[test]
    fn places_given_at_the_take_keep_two_queues_order() {
        let r = rig();
        let place = |queue, seqno| {
            let message = message(queue, seqno, &ops(&[], false));
            (r.dec.decoders()).place_at_take(1, &message, |_| panic!("it asks for nothing"), |_| {})
        };
        let answer = |seqno, names: &[(u64, u64)]| {
            let asking = message(A2, seqno, &ops(names, true));
            (r.dec.decoders()).answer_at_doorbell_unwanted(1, &asking, |_| true)
        };
        assert!(!answer(3, &[(A, 5)]), "before the one it names has a place");
        assert!(place(A, 5));
        assert_eq!(r.state(A), (5, 0));
        assert_eq!(r.dec.shared.sequencer.out(), 0, "no ticket for no ask");
        assert!(answer(3, &[(A, 5)]));
        let namer = r.carry_out("namer", A2, 3, &ops(&[(A, 5)], true));
        until("its wait for the commit of the one it names", || {
            r.waited_on(A)
        });
        assert!(r.commits().is_empty(), "committed before it");
        let named = r.carry_out("named", A, 5, &ops(&[], false));
        assert_eq!(joined(named, "the buffer named"), Ok(()));
        assert_eq!(joined(namer, "the buffer that names it"), Ok(()));
        assert_eq!(r.commits(), ["named", "namer"]);

        assert!(place(A, 6));
        assert!(answer(4, &[]));
        let free = r.carry_out("free", A2, 4, &ops(&[], true));
        assert_eq!(joined(free, "one that names none"), Ok(()));
        let last = r.carry_out("last", A, 6, &ops(&[], false));
        assert_eq!(joined(last, "the one placed before it"), Ok(()));
        assert_eq!(r.commits(), ["named", "namer", "free", "last"]);
    }

    /// Two resets under way at once, the control thread's and the host's settle
    /// (`GraphicsControl::settle_for_reset`), in either order: a wait begun before either ends at
    /// the first's begin, one begun while either is under way ends at once, the second's begin
    /// and the first's end among them, and waits wait again only once both have ended
    #[test]
    fn overlapping_resets_cut_waits_short_until_the_last_ends() {
        let cancel = super::Cancel::default();
        let before = cancel.now();
        assert!(!cancel.cut_since(before));
        cancel.begin();
        assert!(cancel.cut_since(before));
        cancel.begin();
        assert!(
            cancel.cut_since(cancel.now()),
            "the second reset's begin let waits wait"
        );
        cancel.end();
        assert!(
            cancel.cut_since(cancel.now()),
            "a reset's end let waits wait with another under way"
        );
        cancel.end();
        assert!(!cancel.cut_since(cancel.now()), "waits stayed cut short");
        assert!(cancel.cut_since(before));
    }
    /// A buffer's prepared mark rises at its begin's return where its queue holds no video op
    /// uncommitted up to it, and waits for the commits otherwise: a video buffer, and a buffer
    /// begun behind one not yet committed, are reached at their commits; once the video buffer is
    /// committed, later begins rise again. A commit reaches every wait, as before.
    #[test]
    fn a_buffer_is_prepared_at_its_begin_unless_video_up_to_it_is_uncommitted() {
        use super::{CommitMark, Until};

        let m = CommitMark::default();
        m.prepare(1, false);
        assert!(m.reached(1, Until::Prepared));
        assert!(!m.reached(1, Until::Committed));
        m.prepare(2, true);
        assert!(
            !m.reached(2, Until::Prepared),
            "a video buffer waits for its commit"
        );
        m.prepare(3, false);
        assert!(!m.reached(3, Until::Prepared), "behind uncommitted video");
        m.raise(2);
        assert!(m.reached(2, Until::Prepared));
        assert!(
            !m.reached(3, Until::Prepared),
            "its begin came while the video was uncommitted"
        );
        m.prepare(4, false);
        assert!(m.reached(3, Until::Prepared) && m.reached(4, Until::Prepared));
        m.raise(5);
        assert!(m.reached(5, Until::Prepared));
    }
}
