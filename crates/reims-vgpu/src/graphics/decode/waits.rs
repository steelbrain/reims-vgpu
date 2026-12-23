//! Diagnostics for a command buffer that waits on an event (`encodeWaitForEvent:value:`): one not
//! finished [`WAIT_LOGGED_AFTER`] after its commit is named in the log, with each event and value it
//! waits for, and named again once it finishes. Metal waits without end for a value nothing reaches
//! (measured on the M3 Max: the buffer stays `Committed`, never `Scheduled`, until a CPU set
//! reaches the value), and so does the host: this only says so in the log, and changes nothing the
//! guest or the host's platform sees.
//!
//! One thread per decoder, started at the first watch, takes the buffers in commit order, each at
//! its deadline on the platform's clock, and ends with the decoder ([`WaitWatch`]'s drop). The
//! deadlines are in the queue's order, so a watch wakes the thread only where the queue was empty:
//! otherwise the thread already sleeps until an earlier deadline, and takes the new buffer after.
//! It logs [`WAITS_LOGGED`] a minute; a buffer past those is held until the minute ends and logged
//! then where it still waits, so of the waits without end each is named in time.

use std::collections::VecDeque;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::open_wait::{SAID_AFTER, SAID_EVERY};
use reims_vgpu_graphics::trip::now_ns;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::os::clock::{Clock, Deadline, MonoTime};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};

/// How long a waiting command buffer goes unfinished before the log names it.
pub(crate) const WAIT_LOGGED_AFTER: Duration = SAID_AFTER;

/// The waits a decoder logs in each minute: a guest whose apps wait so as a matter of course
/// leaves room in the log for the wait the VM later stands on.
const WAITS_LOGGED: u32 = 4;

/// A watched buffer not yet logged or finished.
const RUNNING: u8 = 0;
/// A watched buffer the log has named as waiting.
const LOGGED: u8 = 1;
/// A watched buffer that finished.
const FINISHED: u8 = 2;

/// One command buffer's waits: what it waits for, and whether it has finished.
pub(crate) struct WaitingBuffer {
    cb_obj_id: u64,
    seqno: u64,
    context: Option<u32>,
    /// Each (event, value) the buffer waits for, in its op stream's order.
    waits: Vec<(u64, u64)>,
    /// When it was committed, on the host's clock.
    committed: u64,
    /// [`RUNNING`], [`LOGGED`] or [`FINISHED`].
    state: AtomicU8,
    /// The log named the buffer as waiting.
    logged: AtomicBool,
}

impl WaitingBuffer {
    /// The buffer finished (its completed handler ran): the log says so, with its whole
    /// time, where it named the wait.
    pub(crate) fn finished(&self) {
        if self.state.swap(FINISHED, Ordering::SeqCst) == LOGGED {
            let took = Duration::from_nanos(now_ns().saturating_sub(self.committed));
            log::info!(
                target: "reims_vgpu::graphics",
                "{} finished {:.1} s after its commit, having waited for {}",
                self.named(),
                took.as_secs_f64(),
                self.waits_named()
            );
        }
    }

    /// Whether the log named the buffer as waiting, finished since or not.
    #[cfg(test)]
    pub(crate) fn was_logged(&self) -> bool {
        self.logged.load(Ordering::SeqCst)
    }

    fn named(&self) -> String {
        match self.context {
            Some(context) => format!(
                "context {context}'s command buffer {:#x} (seqno {})",
                self.cb_obj_id, self.seqno
            ),
            None => format!(
                "command buffer {:#x} (seqno {})",
                self.cb_obj_id, self.seqno
            ),
        }
    }

    fn waits_named(&self) -> String {
        self.waits
            .iter()
            .map(|(event, value)| format!("event {event:#x} to reach {value}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// What the watcher thread and the decoder share.
struct Shared<P: Platform> {
    platform: Arc<P>,
    state: Mutex<State>,
    wake: Condvar,
    /// The watches that woke the thread.
    #[cfg(test)]
    woken: AtomicU32,
}

#[derive(Default)]
struct State {
    /// The watched buffers, in commit order, each with its deadline.
    queue: VecDeque<(MonoTime, Arc<WaitingBuffer>)>,
    /// The thread was started.
    started: bool,
    /// The decoder went: the thread ends.
    closed: bool,
    /// The buffers whose deadline came with the minute's lines spent, in their order: looked at
    /// again as the minute ends, before any other.
    held: VecDeque<(MonoTime, Arc<WaitingBuffer>)>,
    /// The waits logged in the minute under way, and when it began.
    logged: (u32, MonoTime),
}

/// The decoder's watch over its waiting command buffers ([`Self::watch`]).
pub(crate) struct WaitWatch<P: Platform> {
    shared: Arc<Shared<P>>,
}

impl<P: Platform> WaitWatch<P> {
    /// A watch on `platform`'s clock, its thread not yet started.
    pub(crate) fn new(platform: Arc<P>) -> Self {
        WaitWatch {
            shared: Arc::new(Shared {
                platform,
                state: Mutex::new(State::default()),
                wake: Condvar::new(),
                #[cfg(test)]
                woken: AtomicU32::new(0),
            }),
        }
    }

    /// Watches the committed command buffer `cb_obj_id` of `context`, which waits for each of
    /// `waits`; its completed handler calls [`WaitingBuffer::finished`] on what this returns.
    pub(crate) fn watch(
        &self,
        cb_obj_id: u64,
        seqno: u64,
        context: Option<u32>,
        waits: Vec<(u64, u64)>,
    ) -> Arc<WaitingBuffer> {
        let buffer = Arc::new(WaitingBuffer {
            cb_obj_id,
            seqno,
            context,
            waits,
            committed: now_ns(),
            state: AtomicU8::new(RUNNING),
            logged: AtomicBool::new(false),
        });
        let mut state = self.shared.state.lock();
        // Read under the lock, so the queue's deadlines are in its order.
        let deadline = self
            .shared
            .platform
            .clock()
            .now_mono()
            .saturating_add(WAIT_LOGGED_AFTER);
        let wakes = state.queue.is_empty();
        state.queue.push_back((deadline, Arc::clone(&buffer)));
        if !state.started {
            let shared = Arc::clone(&self.shared);
            #[expect(
                clippy::disallowed_types,
                reason = "no driver runs on it: it logs long waits"
            )]
            let spawned = std::thread::Builder::new()
                .name("reims-vgpu.graphics-event-waits".into())
                .spawn(move || {
                    reims_vgpu_vulkan::pacing::name_this_thread();
                    run(&shared)
                });
            // Without the thread nothing is logged; the buffers run as before.
            state.started = spawned.is_ok();
            if spawned.is_err() {
                state.queue.clear();
            }
        }
        drop(state);
        if wakes {
            #[cfg(test)]
            self.shared.woken.fetch_add(1, Ordering::SeqCst);
            self.shared.wake.notify_one();
        }
        buffer
    }
}

impl<P: Platform> Drop for WaitWatch<P> {
    fn drop(&mut self) {
        self.shared.state.lock().closed = true;
        self.shared.wake.notify_one();
    }
}

/// The watcher thread: each buffer at its deadline, logged where it has not finished.
fn run<P: Platform>(shared: &Shared<P>) {
    let clock = shared.platform.clock();
    let mut state = shared.state.lock();
    loop {
        if state.closed {
            return;
        }
        while (state.queue.front())
            .is_some_and(|(_, buffer)| buffer.state.load(Ordering::SeqCst) == FINISHED)
        {
            state.queue.pop_front();
        }
        let now = clock.now_mono();
        let minute = state.logged.1.saturating_add(SAID_EVERY);
        let front = state.queue.front().map(|&(deadline, _)| deadline);
        let again = (!state.held.is_empty()).then_some(minute);
        let Some(next) = front.into_iter().chain(again).min() else {
            clock.wait(&shared.wake, &mut state);
            continue;
        };
        if now < next {
            clock.wait_until(&shared.wake, &mut state, Deadline::Mono(next));
            continue;
        }
        if now >= minute {
            // Those held back came before every buffer still in the queue.
            state.logged = (0, now);
            let mut first = std::mem::take(&mut state.held);
            first.append(&mut state.queue);
            state.queue = first;
            continue;
        }
        let Some((deadline, buffer)) = state.queue.pop_front() else {
            continue;
        };
        if state.logged.0 >= WAITS_LOGGED {
            state.held.push_back((deadline, buffer));
            continue;
        }
        if buffer
            .state
            .compare_exchange(RUNNING, LOGGED, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            state.logged.0 += 1;
            buffer.logged.store(true, Ordering::SeqCst);
            let waited = now.saturating_duration_since(deadline) + WAIT_LOGGED_AFTER;
            log::info!(
                target: "reims_vgpu::graphics",
                "{} has waited {} s for {}: nothing has signalled or set those values yet, and \
                 its queue's later command buffers wait behind it",
                buffer.named(),
                waited.as_secs(),
                buffer.waits_named()
            );
            if state.logged.0 == WAITS_LOGGED {
                log::info!(
                    target: "reims_vgpu::graphics",
                    "{WAITS_LOGGED} command buffers' waits logged: one that still waits as the \
                     minute ends is logged then"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_vulkan::core::testkit::FakePlatform;

    use super::*;

    /// Polls `done` in real time as the graphics tests do
    /// ([`crate::graphics::tests::eventually`]): the watcher runs on a thread of its own.
    fn eventually(done: impl Fn() -> bool) -> bool {
        crate::graphics::tests::eventually(done)
    }

    /// A buffer still waiting at its deadline is logged; one that finished first is not, and
    /// neither is one whose deadline has not come.
    #[test]
    fn a_buffer_waiting_past_its_deadline_is_logged() {
        let p = Arc::new(FakePlatform::new());
        let watch = WaitWatch::new(Arc::clone(&p));
        let finished = watch.watch(1, 1, Some(2), vec![(6, 1)]);
        finished.finished();
        let waiting = watch.watch(2, 2, Some(2), vec![(6, 1), (7, 4)]);
        p.virtual_clock().advance(WAIT_LOGGED_AFTER);
        let later = watch.watch(3, 3, None, vec![(7, 5)]);
        assert!(eventually(|| waiting.was_logged()));
        // The queue is taken in order: the finished one went before.
        assert!(!finished.was_logged());
        std::thread::sleep(Duration::from_millis(20));
        assert!(!later.was_logged());
        waiting.finished();
        assert!(waiting.was_logged());
    }

    /// A watch wakes the thread only where its queue was empty: one behind others needs it no
    /// sooner than the deadline it sleeps until. Each is still logged at its own deadline.
    #[test]
    fn a_watch_wakes_the_thread_only_onto_an_empty_queue() {
        let p = Arc::new(FakePlatform::new());
        let watch = WaitWatch::new(Arc::clone(&p));
        let first = watch.watch(1, 1, None, vec![(6, 1)]);
        // One line of the minute's is left for the watch after them.
        let behind: Vec<_> = (2..u64::from(WAITS_LOGGED))
            .map(|n| watch.watch(n, n, None, vec![(6, n)]))
            .collect();
        assert_eq!(watch.shared.woken.load(Ordering::SeqCst), 1);
        p.virtual_clock().advance(WAIT_LOGGED_AFTER);
        assert!(eventually(
            || first.was_logged() && behind.iter().all(|b| b.was_logged())
        ));
        assert!(eventually(|| watch.shared.state.lock().queue.is_empty()));
        // The queue emptied: the next watch wakes the thread again.
        let after = watch.watch(10, 10, None, vec![(6, 10)]);
        assert_eq!(watch.shared.woken.load(Ordering::SeqCst), 2);
        p.virtual_clock().advance(WAIT_LOGGED_AFTER);
        assert!(eventually(|| after.was_logged()));
    }

    /// A buffer past the minute's lines is held back, not forgotten: one that still waits as the
    /// minute ends is logged then, and one that finished meanwhile is not.
    #[test]
    fn a_buffer_past_the_minute_s_lines_is_logged_in_the_next() {
        let p = Arc::new(FakePlatform::new());
        p.virtual_clock().advance(SAID_EVERY);
        let watch = WaitWatch::new(Arc::clone(&p));
        let waits: Vec<_> = (1..=u64::from(WAITS_LOGGED) + 2)
            .map(|n| watch.watch(n, n, None, vec![(6, n)]))
            .collect();
        let (first, past) = waits.split_at(WAITS_LOGGED as usize);
        p.virtual_clock().advance(WAIT_LOGGED_AFTER);
        assert!(eventually(|| first.iter().all(|b| b.was_logged())));
        assert!(eventually(|| watch.shared.state.lock().held.len() == 2));
        assert!(past.iter().all(|b| !b.was_logged()));
        past[0].finished();
        p.virtual_clock().advance(SAID_EVERY);
        assert!(eventually(|| past[1].was_logged()));
        assert!(!past[0].was_logged());
        assert!(eventually(|| watch.shared.state.lock().queue.is_empty()));
    }

    /// The decoder's watch ends its thread when it goes.
    #[test]
    fn the_watch_ends_with_its_decoder() {
        let p = Arc::new(FakePlatform::new());
        let watch = WaitWatch::new(Arc::clone(&p));
        let waiting = watch.watch(1, 1, None, vec![(6, 1)]);
        let shared = Arc::downgrade(&watch.shared);
        drop(watch);
        assert!(eventually(|| shared.strong_count() == 0));
        assert!(!waiting.was_logged());
    }
}
