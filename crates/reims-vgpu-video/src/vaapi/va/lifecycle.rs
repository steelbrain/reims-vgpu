//! On Windows, a display's contexts' making and ending against what it holds ([`super::held`]):
//! a context is counted live before the driver is asked to make it, and what is made of a
//! teardown, a context let go or a decoder cache let go is carried out (`dispatch`, the display's
//! `made`) before another context is counted.
//!
//! Two locks, taken in this order: the lifecycle gate, reentrant, held across a change to the
//! count and its dispatch, and the accounting's mutex, held for the change alone and let go
//! before the dispatch. The dispatch destroys on the display's call thread, or inline where no
//! call that may wait holds the display's gate (`Display::release`, which never waits for that
//! gate), and the configs and pools it drops ask their own teardowns on the same thread, under the
//! same lifecycle gate. The call thread may take the lifecycle gate inside the display's gate,
//! where what an order it makes holds (a late answer's) is the last of a pool or a config. No
//! holder of the lifecycle gate waits for the display's gate while that thread runs, since a
//! release then queues behind it; and where no call thread could start, orders are made on their
//! callers' threads and none takes the lifecycle gate inside the display's. So the two orders
//! never meet. A context's creation takes the lifecycle gate only to count it, and calls the
//! driver with neither lock held.

use super::display::Teardown;
use super::held::{Asked, Held};
use crate::core::sync::{Mutex, ReentrantMutex};

/// A display's count of its contexts and what it holds (`R` a teardown's release, `S` a context
/// kept), behind the gate (module doc).
pub(super) struct Lifetimes<R, S> {
    /// The lifecycle gate: held across each change and its dispatch, and to count a context made.
    gate: ReentrantMutex<()>,
    /// The accounting, held for a change alone.
    held: Mutex<Held<R, S>>,
}

impl<R, S> Lifetimes<R, S> {
    /// Nothing counted or held.
    pub(super) fn new() -> Self {
        Self {
            gate: ReentrantMutex::new(()),
            held: Mutex::new(Held::new()),
        }
    }

    /// A context made by `make`, counted live before the driver is asked, behind any dispatch
    /// under way; where `make` fails the count is taken back, and what that leaves to make goes
    /// to `dispatch`.
    pub(super) fn create<T, E>(
        &self,
        make: impl FnOnce() -> Result<T, E>,
        dispatch: impl FnOnce(Asked<R, S>),
    ) -> Result<T, E> {
        {
            // Finish earlier teardown dispatch, then reserve before entering the driver.
            let _gate = self.gate.lock();
            self.held.lock().context_made();
        }
        match make() {
            Ok(made) => Ok(made),
            Err(error) => {
                self.change(Held::creation_failed, dispatch);
                Err(error)
            }
        }
    }

    /// The teardown `kind`'s `release` asked for ([`Held::ask`]), what it leaves to make going to
    /// `dispatch`.
    pub(super) fn ask(&self, kind: Teardown, release: R, dispatch: impl FnOnce(Asked<R, S>)) {
        self.change(|held| held.ask(kind, release), dispatch);
    }

    /// A decoder's context let go ([`Held::let_go`]), what it leaves to make going to `dispatch`.
    pub(super) fn let_go(&self, context: S, dispatch: impl FnOnce(Asked<R, S>)) {
        self.change(|held| held.let_go(context), dispatch);
    }

    /// A decoder cache held ([`Held::hold_idle`]).
    pub(super) fn hold_idle(&self, cost: fn(&S) -> u64) {
        let _gate = self.gate.lock();
        self.held.lock().hold_idle(cost);
    }

    /// A decoder cache let go ([`Held::release_idle`]), what it leaves to make going to
    /// `dispatch`.
    pub(super) fn release_idle(&self, dispatch: impl FnOnce(Asked<R, S>)) {
        self.change(Held::release_idle, dispatch);
    }

    /// The first context kept that `fits`, taken back and counted live ([`Held::take`]).
    #[cfg(windows)]
    pub(super) fn take(&self, fits: impl Fn(&S) -> bool) -> Option<S> {
        let _gate = self.gate.lock();
        self.held.lock().take(fits)
    }

    /// How many contexts were taken back ([`Held::taken_back`]).
    #[cfg(windows)]
    pub(super) fn taken_back(&self) -> u64 {
        self.held.lock().taken_back()
    }

    /// `change` made to the accounting under the gate, and its answer dispatched under the gate
    /// alone.
    fn change(
        &self,
        change: impl FnOnce(&mut Held<R, S>) -> Asked<R, S>,
        dispatch: impl FnOnce(Asked<R, S>),
    ) {
        let _gate = self.gate.lock();
        let asked = change(&mut self.held.lock());
        dispatch(asked);
    }
}

#[cfg(test)]
mod tests {
    use super::super::held::Kept;
    use super::*;
    use crate::core::runtime::StdRuntime;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    #[test]
    fn a_context_created_in_the_driver_is_counted_before_retirement_can_drain() {
        let lifetime = Arc::new(Lifetimes::<u32, u32>::new());
        lifetime.create(|| Ok::<_, ()>(()), |_| {}).unwrap();
        let (entered, ready) = mpsc::channel();
        let (resume, resumed) = mpsc::channel();
        let creator = {
            let lifetime = Arc::clone(&lifetime);
            StdRuntime::thread("context-create", move || {
                lifetime.create(
                    || {
                        entered.send(()).unwrap();
                        resumed.recv_timeout(Duration::from_secs(3)).unwrap();
                        Ok::<_, ()>(())
                    },
                    |_| {},
                )
            })
            .unwrap()
        };
        ready.recv_timeout(Duration::from_secs(3)).unwrap();
        let (retired, answer) = mpsc::channel();
        let retiring = {
            let lifetime = Arc::clone(&lifetime);
            StdRuntime::thread("context-retire", move || {
                lifetime.ask(Teardown::Context, 1, |asked| {
                    retired.send(asked).unwrap();
                })
            })
            .unwrap()
        };
        let early = answer.recv_timeout(Duration::from_millis(200));
        resume.send(()).unwrap();
        creator.join().unwrap().unwrap();
        let asked = early.unwrap_or_else(|_| answer.recv_timeout(Duration::from_secs(3)).unwrap());
        retiring.join().unwrap();
        assert_eq!(asked, Asked::Kept, "a driver context still exists");
    }

    #[test]
    fn a_failed_create_does_not_leave_a_live_context_count() {
        let lifetime = Lifetimes::<u32, u32>::new();
        assert_eq!(lifetime.create(|| Err::<(), _>(7), |_| {}), Err(7));
        lifetime.ask(Teardown::Config, 1, |asked| {
            assert_eq!(asked, Asked::Now(vec![Kept::Release(1)]));
        });
    }

    #[test]
    fn an_owner_removed_during_a_failed_create_is_drained_after_failure() {
        let lifetime = Lifetimes::<u32, u32>::new();
        lifetime.hold_idle(|_| 1);
        lifetime.create(|| Ok::<_, ()>(()), |_| {}).unwrap();
        lifetime.let_go(7, |asked| assert_eq!(asked, Asked::Kept));
        let drained = std::cell::Cell::new(false);
        let result = lifetime.create(
            || {
                lifetime.release_idle(|asked| assert_eq!(asked, Asked::Kept));
                Err::<(), _>(9)
            },
            |asked| {
                assert_eq!(asked, Asked::Now(vec![Kept::Context(7)]));
                drained.set(true);
            },
        );
        assert_eq!(result, Err(9));
        assert!(
            drained.get(),
            "failed creation left a retained display cycle"
        );
    }

    #[test]
    fn teardown_dispatch_finishes_before_a_new_driver_context_is_created() {
        let lifetime = Arc::new(Lifetimes::<u32, u32>::new());
        let (entered, ready) = mpsc::channel();
        let (resume, resumed) = mpsc::channel();
        let (created, answer) = mpsc::channel();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let retiring = {
            let lifetime = Arc::clone(&lifetime);
            let done = Arc::clone(&done);
            StdRuntime::thread("context-dispatch", move || {
                lifetime.ask(Teardown::Config, 1, |_| {
                    entered.send(()).unwrap();
                    resumed.recv_timeout(Duration::from_secs(3)).unwrap();
                    done.store(true, std::sync::atomic::Ordering::SeqCst);
                })
            })
            .unwrap()
        };
        ready.recv_timeout(Duration::from_secs(3)).unwrap();
        let creator = StdRuntime::thread("context-create", move || {
            lifetime.create(
                || {
                    created
                        .send(done.load(std::sync::atomic::Ordering::SeqCst))
                        .unwrap();
                    Ok::<_, ()>(())
                },
                |_| {},
            )
        })
        .unwrap();
        let early = answer.recv_timeout(Duration::from_millis(200));
        resume.send(()).unwrap();
        let ordered =
            early.unwrap_or_else(|_| answer.recv_timeout(Duration::from_secs(3)).unwrap());
        retiring.join().unwrap();
        creator.join().unwrap().unwrap();
        assert!(ordered, "creation raced a teardown being dispatched");
    }

    #[test]
    fn inline_recursive_releases_run_outside_the_accounting_lock() {
        let lifetime = Arc::new(Lifetimes::<u32, u32>::new());
        let (done, finished) = mpsc::channel();
        let worker = StdRuntime::thread("context-recursive", move || {
            lifetime.ask(Teardown::Config, 1, |asked| {
                assert_eq!(asked, Asked::Now(vec![Kept::Release(1)]));
                lifetime.ask(Teardown::Surfaces, 2, |asked| {
                    assert_eq!(asked, Asked::Now(vec![Kept::Release(2)]));
                });
            });
            done.send(()).unwrap();
        })
        .unwrap();
        finished.recv_timeout(Duration::from_secs(3)).unwrap();
        worker.join().unwrap();
    }
}
