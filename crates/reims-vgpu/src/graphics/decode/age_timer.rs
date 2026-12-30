//! The timer of a cache's age bound: a thread of its own runs the bound's pass, so a cache gives
//! back what the guest no longer uses though the guest makes nothing new. Two caches have one: the
//! device caches' unreferenced shapes (`super::surface_cache`) and the IOSurface views
//! (`super::surface_pages`).
//!
//! While nothing in the cache can age, the thread waits with no deadline. The first thing that
//! comes to wait for the bound tells the timer ([`AgeTimer::wanted`]), which sets a pass a period
//! on; each pass answers when the next is due. So the thread wakes for a pass and never else, and
//! what comes to wait while a pass is set costs its thread an atomic load. Times are the
//! platform's monotonic clock's, in nanoseconds.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, Deadline, MonoTime};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};

use super::surface_cache::Now;

/// A cache's age bound's timer (the module doc).
pub(crate) struct AgeTimer {
    state: Mutex<State>,
    /// `state`'s pass is due: what comes to wait leaves it ([`Self::wanted`]).
    armed: AtomicBool,
    moved: Condvar,
    /// The platform's clock, for the pass [`Self::wanted`] sets.
    now: Now,
    /// How long after [`Self::wanted`] its pass runs.
    period: u64,
    /// The passes run.
    passes: AtomicU64,
}

struct State {
    /// When the next pass runs, where the cache wants one.
    due: Option<u64>,
    /// The cache went ([`AgeStop`]): the thread ends.
    stopped: bool,
}

/// Stops the timer as its cache goes: its thread ends at its next look, which this wakes it for.
pub(crate) struct AgeStop(pub(crate) Arc<AgeTimer>);

impl Drop for AgeStop {
    fn drop(&mut self) {
        self.0.state.lock().stopped = true;
        self.0.moved.notify_all();
    }
}

impl AgeTimer {
    /// A timer with no pass due, whose first is set `period` on by `now`.
    pub(crate) fn new(now: Now, period: u64) -> AgeTimer {
        AgeTimer {
            state: Mutex::new(State {
                due: None,
                stopped: false,
            }),
            armed: AtomicBool::new(false),
            moved: Condvar::new(),
            now,
            period,
            passes: AtomicU64::new(0),
        }
    }

    /// Something in the cache came to wait for the bound: where no pass is due, one a period on,
    /// its thread told. Called with any lock held, the cache's among them: it takes the timer's
    /// alone.
    pub(crate) fn wanted(&self) {
        if self.armed.load(Ordering::Acquire) {
            return;
        }
        let at = (self.now)().as_nanos();
        let mut state = self.state.lock();
        if state.due.is_some() || state.stopped {
            return;
        }
        state.due = Some(at.saturating_add(self.period));
        self.armed.store(true, Ordering::Release);
        drop(state);
        self.moved.notify_all();
    }

    /// Starts the timer's thread, `name`: it waits for each pass on `platform`'s clock and runs
    /// `pass` then, given the clock's time, with none of the timer's locks held. `pass` answers
    /// when the next is due, `None` while nothing waits, or breaks once the cache went; the
    /// thread ends then, or once the cache went ([`AgeStop`]).
    pub(crate) fn start<P: Platform>(
        self: &Arc<Self>,
        name: &'static str,
        platform: Arc<P>,
        pass: impl FnMut(u64) -> ControlFlow<(), Option<u64>> + Send + 'static,
    ) -> std::io::Result<()> {
        let timer = Arc::clone(self);
        crate::singleton::spawn_unwaited(name, "a pass is due seconds later", move || {
            timer.run(platform.as_ref(), pass)
        })
        .map(drop)
    }

    fn run<P: Platform>(
        &self,
        platform: &P,
        mut pass: impl FnMut(u64) -> ControlFlow<(), Option<u64>>,
    ) {
        let clock = platform.clock();
        let mut state = self.state.lock();
        while !state.stopped {
            let Some(due) = state.due else {
                clock.wait(&self.moved, &mut state);
                continue;
            };
            let now = clock.now_mono().as_nanos();
            if now < due {
                let deadline = Deadline::Mono(MonoTime::from_nanos(due));
                let _ = clock.wait_until(&self.moved, &mut state, deadline);
                continue;
            }
            state.due = None;
            self.armed.store(false, Ordering::Release);
            let next = MutexGuard::unlocked(&mut state, || crate::entry::run(|| pass(now)));
            self.passes.fetch_add(1, Ordering::Relaxed);
            match next {
                ControlFlow::Break(()) => return,
                ControlFlow::Continue(None) => {}
                ControlFlow::Continue(Some(next)) => {
                    state.due = Some(state.due.map_or(next, |due| due.min(next)));
                    self.armed.store(true, Ordering::Release);
                }
            }
        }
    }

    /// When the next pass is due, and the passes run.
    #[cfg(test)]
    pub(crate) fn due_and_passes(&self) -> (Option<u64>, u64) {
        let due = self.state.lock().due;
        (due, self.passes.load(Ordering::Relaxed))
    }
}
