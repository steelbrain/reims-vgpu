//! `SerialQueue`: a serial queue of core's own.
//!
//! A queue runs its blocks one at a time, in submission order, on a worker thread the platform
//! starts for it (`Threads::spawn`); a worker idle for [`IDLE_EXIT`] ends, and the next
//! block starts another. A block starts with no handler, so a raise in it with no handler of its
//! own dies at the raise, its site labelled as having none (6.2).
//!
//! A worker pops its last-resort real pool, releasing what its blocks autoreleased outside any
//! unit, once the queue ran dry (`pool::drain_idle`).
//!
//! A worker is woken only when it has something to do, and after the queue's lock is released:
//! a submit never waits for a worker that holds the lock but has no CPU yet.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use crate::core::platform::os::Threads;
use crate::core::rt::pool;
use crate::core::rt::thread::{DRIVER_STACK, TestSlot, become_ours};
use crate::core::sync::{Condvar, Mutex, MutexGuard};

/// How long a worker waits with nothing to do before it ends.
pub const IDLE_EXIT: Duration = Duration::from_secs(5);

/// A block, with the test it was submitted under.
struct Block {
    job: Box<dyn FnOnce() + Send + 'static>,
    slot: TestSlot,
}

struct State {
    /// The blocks yet to run, in submission order.
    blocks: VecDeque<Block>,
    /// A worker thread is alive for the queue.
    worker: bool,
    /// The last handle is gone: the worker ends once the queue is empty.
    released: bool,
}

struct Shared {
    label: &'static str,
    threads: Arc<dyn Threads>,
    state: Mutex<State>,
    /// Wakes the worker: a block queued, the last handle gone.
    work: Condvar,
}

/// One reference `Clone` counts; the last one's drop lets the worker end once the queue is
/// empty. The blocks already submitted still run.
struct Handle(Arc<Shared>);

impl Drop for Handle {
    fn drop(&mut self) {
        self.0.state.lock().released = true;
        self.0.work.notify_one();
    }
}

/// A serial queue. `Clone` is another reference; the blocks still queued when the last one is
/// gone still run.
#[derive(Clone)]
pub struct SerialQueue {
    handle: Arc<Handle>,
}

impl std::fmt::Debug for SerialQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SerialQueue")
            .field("label", &self.label())
            .finish()
    }
}

impl SerialQueue {
    /// A queue labelled `label`, with its worker started. The library's labels are
    /// `reims-vgpu.<role>` ("reims-vgpu.display" among them), and the platform names the worker's
    /// thread after its queue. Labels are diagnostics.
    pub fn new(threads: &dyn Threads, label: &'static str) -> SerialQueue {
        let shared = Arc::new(Shared {
            label,
            threads: threads.handle(),
            state: Mutex::new(State {
                blocks: VecDeque::new(),
                worker: true,
                released: false,
            }),
            work: Condvar::new(),
        });
        Shared::start_worker(&shared);
        SerialQueue {
            handle: Arc::new(Handle(shared)),
        }
    }

    /// The label the queue was created with.
    pub fn label(&self) -> &'static str {
        self.handle.0.label
    }

    /// Runs `f` after every block submitted before it, on the queue's worker, with no handler (a
    /// raise in it with no handler of its own dies at the raise).
    pub fn exec_async(&self, f: impl FnOnce() + Send + 'static) {
        let block = Block {
            job: Box::new(f),
            slot: TestSlot::current(),
        };
        Shared::submit(&self.handle.0, block);
    }
}

impl Shared {
    fn start_worker(this: &Arc<Shared>) {
        let me = Arc::clone(this);
        let work = Box::new(move || Shared::work(&me));
        this.threads.spawn(this.label, DRIVER_STACK, work);
    }

    /// Queues `block`, starting a worker if none is alive.
    ///
    /// The worker is woken after the lock is released, as every wake of it is: woken under the
    /// lock, it would queue on the lock, and the lock could be handed to it before it runs, so
    /// that a submitter waits for a thread that has no CPU yet.
    fn submit(this: &Arc<Shared>, block: Block) {
        let mut st = this.state.lock();
        st.blocks.push_back(block);
        let start = !st.worker;
        st.worker = true;
        drop(st);
        if start {
            Shared::start_worker(this);
        } else {
            this.work.notify_one();
        }
    }

    /// The worker: runs the queue's blocks in order, pops its last-resort pool once the queue ran
    /// dry, and ends once the last handle is gone or it has waited [`IDLE_EXIT`] with nothing to
    /// do. No block, and no pop, runs under the queue's lock: either may submit.
    fn work(this: &Arc<Shared>) {
        become_ours();
        // The first last-resort pool.
        pool::drain_idle();
        // The last block's, for what it autoreleased.
        let mut slot = TestSlot::default();
        let mut drained = true;
        let mut st = this.state.lock();
        loop {
            if let Some(block) = st.blocks.pop_front() {
                slot = block.slot;
                MutexGuard::unlocked(&mut st, || slot.clone().run(block.job));
                drained = false;
            } else if !drained {
                MutexGuard::unlocked(&mut st, || slot.clone().run(pool::drain_idle));
                drained = true;
            } else if st.released
                || this.work.wait_for(&mut st, IDLE_EXIT).timed_out() && st.blocks.is_empty()
            {
                break;
            }
        }
        st.worker = false;
        drop(st);
        pool::drain_thread_end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::raise::death::DeathSite;
    use crate::core::rt::thread::is_our_thread;
    use crate::core::rt::thread::test_threads::StdThreads;
    use crate::core::testkit::capture::{expect_death, raise};
    use std::sync::mpsc;

    const WAIT: Duration = Duration::from_secs(10);

    fn q(label: &'static str) -> SerialQueue {
        SerialQueue::new(&StdThreads, label)
    }

    /// What a block autoreleases outside any unit goes once its queue ran dry, the worker still
    /// there
    #[cfg(target_os = "macos")]
    #[test]
    fn what_a_block_autoreleases_goes_once_the_queue_ran_dry() {
        use objc2::rc::Retained;
        use objc2::runtime::NSObject;

        fn retain_count(o: &NSObject) -> usize {
            // SAFETY: `-retainCount` of a live object.
            unsafe { objc2::msg_send![o, retainCount] }
        }

        let object = NSObject::new();
        let alone = retain_count(&object);
        let lent = Retained::into_raw(object.clone()).expose_provenance();
        let queue = q("test.autorelease");
        let (tx, rx) = mpsc::channel();
        queue.exec_async(move || {
            let lent = std::ptr::with_exposed_provenance_mut::<NSObject>(lent);
            // SAFETY: the reference `into_raw` gave up, taken back once.
            let lent = unsafe { Retained::from_raw(lent) }.unwrap();
            let pooled = Retained::autorelease_ptr(lent);
            // SAFETY: the pool's reference holds the object until the block has returned.
            tx.send(retain_count(unsafe { &*pooled })).unwrap();
        });
        assert_eq!(rx.recv_timeout(WAIT).unwrap(), alone + 1);
        let popped = (0..10_000).any(|_| {
            std::thread::sleep(Duration::from_millis(1));
            retain_count(&object) == alone
        });
        assert!(popped);
    }

    /// Blocks run in submission order
    #[test]
    fn async_fifo_order() {
        let queue = q("reims-vgpu.test-queue");
        let (tx, rx) = mpsc::channel();
        for i in 0..100u32 {
            let tx = tx.clone();
            queue.exec_async(move || tx.send(i).unwrap());
        }
        drop(tx);
        assert_eq!(rx.iter().collect::<Vec<_>>(), (0..100).collect::<Vec<_>>());
        assert_eq!(queue.label(), "reims-vgpu.test-queue");
        assert!(format!("{queue:?}").contains("reims-vgpu.test-queue"));
    }

    /// A block runs on the queue's worker, not the caller, with the thread marked ours
    #[test]
    fn a_block_runs_on_the_worker() {
        let queue = q("reims-vgpu.test-queue");
        let (tx, rx) = mpsc::channel();
        queue.exec_async(move || {
            let _ = tx.send((std::thread::current().id(), is_our_thread()));
        });
        let (thread, ours) = rx.recv_timeout(WAIT).unwrap();
        assert_ne!(thread, std::thread::current().id());
        assert!(ours);
    }

    /// The worker ends once the last reference is gone and what was queued has run
    #[test]
    fn the_worker_ends_after_the_last_release() {
        struct OnExit(mpsc::Sender<()>);
        impl Drop for OnExit {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }
        let (tx, rx) = mpsc::channel();
        let (ran_tx, ran_rx) = mpsc::channel();
        {
            let queue = q("q");
            queue.exec_async(move || {
                // Released at the thread's end.
                thread_local!(static EXIT: std::cell::RefCell<Option<OnExit>> = const { std::cell::RefCell::new(None) });
                EXIT.with(|e| *e.borrow_mut() = Some(OnExit(tx)));
            });
            queue.exec_async(move || {
                let _ = ran_tx.send(());
            });
        }
        assert!(ran_rx.recv_timeout(WAIT).is_ok());
        assert!(rx.recv_timeout(WAIT).is_ok());
    }

    /// A throw in a block with no scope of its own dies at the throw
    #[test]
    fn throw_in_async_block_dies() {
        let queue = q("q");
        expect_death(
            DeathSite {
                kind: crate::core::raise::DeathKind::UnhandledRaise,
                file: "gpu_task",
                line: 0,
            },
            move || {
                queue.exec_async(|| {
                    raise("gpu_task", "x").fatal();
                });
                loop {
                    std::thread::park();
                }
            },
        );
    }

    /// Blocks still queued when the last reference drops still run
    #[test]
    fn pending_blocks_run_after_release() {
        let (tx, rx) = mpsc::channel();
        {
            let queue = q("q");
            queue.exec_async(|| std::thread::sleep(Duration::from_millis(20)));
            queue.exec_async(move || {
                let _ = tx.send(());
            });
        }
        assert!(rx.recv_timeout(WAIT).is_ok());
    }
}
