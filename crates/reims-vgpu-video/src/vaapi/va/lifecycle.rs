//! Context creation and retirement, including inline recursive config/pool releases.

use super::display::Teardown;
use super::held::{Asked, Held};
use crate::core::sync::{Mutex, ReentrantMutex};

pub(super) struct Lifetimes<R, S> {
    gate: ReentrantMutex<()>,
    held: Mutex<Held<R, S>>,
}

impl<R, S> Lifetimes<R, S> {
    pub(super) fn new() -> Self {
        Self {
            gate: ReentrantMutex::new(()),
            held: Mutex::new(Held::new()),
        }
    }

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

    pub(super) fn ask(&self, kind: Teardown, release: R, dispatch: impl FnOnce(Asked<R, S>)) {
        self.change(|held| held.ask(kind, release), dispatch);
    }

    pub(super) fn let_go(&self, context: S, dispatch: impl FnOnce(Asked<R, S>)) {
        self.change(|held| held.let_go(context), dispatch);
    }

    pub(super) fn hold_idle(&self, cost: fn(&S) -> u64) {
        let _gate = self.gate.lock();
        self.held.lock().hold_idle(cost);
    }

    pub(super) fn release_idle(&self, dispatch: impl FnOnce(Asked<R, S>)) {
        self.change(Held::release_idle, dispatch);
    }

    #[cfg(windows)]
    pub(super) fn take(&self, fits: impl Fn(&S) -> bool) -> Option<S> {
        let _gate = self.gate.lock();
        self.held.lock().take(fits)
    }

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
