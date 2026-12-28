//! On Windows, the making and ending of the process's contexts against what is held
//! ([`super::held`]): a context is counted live before the driver is asked to make it, and what is
//! made of a teardown, a context let go or a decoder cache let go is carried out (`dispatch`,
//! [`Driver::made`]) before another context is counted.
//!
//! [`Driver`] is what the process's displays share, as they share the driver's one instance on
//! their adapter (`crate::driver_order`): one count of live contexts between them, so that no
//! teardown of one display is made while another decodes, and one turn at a time for each
//! context's making and each teardown, a display's `vaTerminate` among them. A context waits for
//! the teardowns of other displays asked for before it was counted, and not yet made: those asked
//! for later are held.
//!
//! Two locks, taken in this order: the lifecycle gate, reentrant, held across a change to the
//! count and its dispatch, and the accounting's mutex, held for the change alone and let go
//! before the dispatch. The dispatch destroys on the display's call thread, or inline where no
//! call that may wait holds the display's gate (`Calls::release_in_turn`, which never waits for that
//! gate, nor for a turn), and the configs and pools it drops ask their own teardowns on the same thread, under the
//! same lifecycle gate. The call thread may take the lifecycle gate inside the display's gate,
//! where what an order it makes holds (a late answer's) is the last of a pool or a config. No
//! holder of the lifecycle gate waits for the display's gate while that thread runs, since a
//! release then queues behind it; and where no call thread could start, orders are made on their
//! callers' threads and none takes the lifecycle gate inside the display's. So the two orders
//! never meet. A context's creation takes the lifecycle gate only to count it, and calls the
//! driver with neither lock held.
//!
//! A turn is waited for before a display's gate, or by a display's call thread inside its own,
//! which only that display's calls wait for, and those take its turn with it. It is never waited
//! for with the lifecycle gate held. Its wait is none of the time of the frame in hand
//! (`super::wait::leave_out`): not on the frame's own thread, nor on the call thread the frame's
//! calls wait behind (`Calls::due`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(windows, test))]
use std::time::Duration;

use super::calls::Calls;
use super::display::Teardown;
use super::ffi::VADisplay;
use super::held::{Asked, Charge, Held, Kept};
use super::wait;
use crate::core::runtime::{Bell, Runtime};
use crate::core::sync::{Mutex, ReentrantMutex};
use crate::driver_order::{Order, Owner, Turn};

/// What a turn is for, as the log names it.
const MAKING: &str = "a VA-API context's making";
const ENDING: &str = "a VA-API session's end";

/// How long an idle epoch lasts at most: the pause between a page's videos or a person's clicks on
/// the next one, and no longer, as its memory is the host's.
#[cfg(any(windows, test))]
pub(super) const IDLE_MOST: Duration = Duration::from_secs(10);

/// How often an idle epoch asks whether the host's memory runs short.
#[cfg(any(windows, test))]
const MEMORY_LOOKS: Duration = Duration::from_secs(1);

/// A display as the process's driver knows it: who it is among the turns, and its calls, which a
/// teardown held past the display's own end keeps.
#[derive(Clone)]
pub(super) struct Line {
    owner: Owner,
    calls: Arc<Calls>,
}

impl Line {
    /// A display of `owner`'s turns.
    pub(super) fn new(owner: Owner, calls: Arc<Calls>) -> Self {
        Self { owner, calls }
    }

    #[cfg(windows)]
    pub(super) fn owner(&self) -> Owner {
        self.owner
    }
}

/// A teardown's calls.
type Release = Box<dyn FnOnce(VADisplay) + Send>;

/// A context kept, which its display destroys once none lives.
pub(super) trait Destroy {
    fn destroy(self);
}

/// Whether a teardown was held, or a decoder's context kept, yet in this process, which the log
/// says once.
static HELD_LOGGED: AtomicBool = AtomicBool::new(false);

/// What the process's displays share (module doc), `S` a context kept.
pub(super) struct Driver<S> {
    order: &'static Order,
    lifetimes: Lifetimes<(Line, Release), S>,
    /// Rung as a context is let go or taken back, and as a decoder cache goes ([`Driver::watch`]).
    bell: Bell,
}

impl<S: Destroy> Driver<S> {
    /// Nothing counted or held, its turns `order`'s.
    pub(super) fn new(order: &'static Order) -> Self {
        Self {
            order,
            lifetimes: Lifetimes::new(),
            bell: Bell::new(),
        }
    }

    /// The display's turn at the driver for `what` ([`Order::turn`]).
    pub(super) fn turn(&self, line: &Line, what: &'static str) -> Result<Turn, &'static str> {
        let runtime = &**line.calls.runtime();
        wait::leave_out(runtime, || self.order.turn(runtime, line.owner, what))
    }

    /// A context of the display's made by `make`, counted live before it, in its turn.
    pub(super) fn create<T, E>(
        &self,
        line: &Line,
        make: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        let runtime = &**line.calls.runtime();
        self.lifetimes.create(
            || {
                // Not had, the driver is asked all the same: a session beside a trial that hangs
                // may still decode.
                let turn = || self.order.turn_to_make(runtime, line.owner, MAKING);
                let _turn = wait::leave_out(runtime, turn);
                make()
            },
            |asked| self.made(asked),
        )
    }

    /// Lets each idle epoch go once it lasted [`IDLE_MOST`], or sooner where `memory_is_short`,
    /// asked at its start and each [`MEMORY_LOOKS`] after: a decoder cache's thread, which returns
    /// once its cache is `gone`, whose drop rings ([`Driver::cache_went`]). A process of several
    /// caches has a thread for each, and the first to find an epoch's end lets it go.
    #[cfg(any(windows, test))]
    pub(super) fn watch(
        &self,
        runtime: &dyn Runtime,
        gone: &AtomicBool,
        memory_is_short: impl Fn() -> bool,
    ) {
        let left = || gone.load(Ordering::Acquire);
        loop {
            let epoch = self.bell.wait(runtime, || {
                let epoch = self.lifetimes.idle_epoch();
                (left() || epoch.is_some()).then_some(epoch)
            });
            let Some(Some(epoch)) = epoch.filter(|_| !left()) else {
                return;
            };
            let end = runtime.deadline_in(IDLE_MOST);
            let over = || (left() || self.lifetimes.idle_epoch() != Some(epoch)).then_some(());
            loop {
                let now = runtime.now();
                if now >= end || memory_is_short() {
                    let Some(_step) = runtime.exit_step() else {
                        crate::core::runtime::park_for_good()
                    };
                    self.lifetimes
                        .expire(epoch, |now| self.made(Asked::Now(now)));
                    break;
                }
                let look = now.saturating_add(MEMORY_LOOKS).min(end);
                if self.bell.wait_until(runtime, look, over).is_some() {
                    break;
                }
            }
        }
    }

    /// Wakes the caches' threads as one of them went.
    #[cfg(any(windows, test))]
    pub(super) fn cache_went(&self) {
        self.bell.ring();
    }

    /// The idle epoch there is ([`Held::idle_epoch`]).
    #[cfg(all(windows, test))]
    pub(super) fn idle_epoch(&self) -> Option<u64> {
        self.lifetimes.idle_epoch()
    }

    /// The teardown `kind` of the display's, made by `release` once it may be ([`Held::ask`]).
    pub(super) fn ask(&self, line: &Line, kind: Teardown, release: Release) {
        self.lifetimes
            .ask(kind, (line.clone(), release), |asked| self.made(asked));
    }

    /// A decoder's context let go ([`Held::let_go`]).
    #[cfg(any(windows, test))]
    pub(super) fn let_go(&self, context: S) {
        self.lifetimes.let_go(context, |asked| self.made(asked));
        self.bell.ring();
    }

    /// A decoder cache of the display's held ([`Held::hold_idle`]).
    #[cfg(any(windows, test))]
    pub(super) fn hold_idle(&self, line: &Line, cost: Charge<S>) {
        self.lifetimes.hold_idle(line.owner, cost);
    }

    /// A decoder cache of the display's let go ([`Held::release_idle`]).
    #[cfg(windows)]
    pub(super) fn release_idle(&self, line: &Line) {
        (self.lifetimes).release_idle(line.owner, |asked| self.made(asked));
    }

    /// The first context kept that `fits`, taken back and counted live ([`Held::take`]).
    #[cfg(any(windows, test))]
    pub(super) fn take(&self, fits: impl Fn(&S) -> bool) -> Option<S> {
        let taken = self.lifetimes.take(fits)?;
        self.bell.ring();
        Some(taken)
    }

    /// How many contexts were taken back ([`Held::taken_back`]).
    #[cfg(windows)]
    pub(super) fn taken_back(&self) -> u64 {
        self.lifetimes.taken_back()
    }

    /// `release`, a teardown of the display's that none keeps from being made: now, where its turn
    /// is had at once and no call holds the display, else on the display's call thread in its
    /// turn. Never waited for but by the making of another display's next context.
    pub(super) fn end(&self, line: &Line, release: impl FnOnce(VADisplay) + Send + 'static) {
        let (order, owner) = (self.order, line.owner);
        let ending = order.ending(owner);
        let runtime = Arc::clone(line.calls.runtime());
        let had = order.try_turn(owner, ENDING);
        let wait = move || order.turn(&*runtime, owner, ENDING).ok();
        line.calls.release_in_turn(had, wait, move |raw, _turn| {
            release(raw);
            drop(ending);
        });
    }

    /// What [`Held`] made of what was let go: nothing yet where it was kept, else each release
    /// made and each context kept destroyed, in order.
    fn made(&self, asked: Asked<(Line, Release), S>) {
        match asked {
            Asked::Kept => {
                if !HELD_LOGGED.swap(true, Ordering::Relaxed) {
                    log::info!(
                        "hardware video: VA-API: a session's context, its config and its \
                         surfaces are kept while another session lives, or while the device's \
                         decoder cache keeps them for a session of their shape, and destroyed \
                         once neither does"
                    );
                }
            }
            Asked::Now(now) => {
                for kept in now {
                    match kept {
                        Kept::Release((line, release)) => self.end(&line, release),
                        Kept::Context(context) => context.destroy(),
                    }
                }
            }
        }
    }
}

/// The process's count of its contexts and what it holds (`R` a teardown's release, `S` a context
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
    /// under way and what an idle epoch lets go for it ([`Held::make_room`]); where `make` fails
    /// the count is taken back, and what that leaves to make goes to `dispatch` too.
    pub(super) fn create<T, E>(
        &self,
        make: impl FnOnce() -> Result<T, E>,
        dispatch: impl Fn(Asked<R, S>),
    ) -> Result<T, E> {
        {
            // Finish earlier teardown dispatch, then reserve before entering the driver.
            let _gate = self.gate.lock();
            let goes = self.held.lock().make_room();
            if !goes.is_empty() {
                dispatch(Asked::Now(goes));
            }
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
    pub(super) fn hold_idle(&self, owner: Owner, cost: Charge<S>) {
        let _gate = self.gate.lock();
        self.held.lock().hold_idle(owner, cost);
    }

    /// The idle epoch there is ([`Held::idle_epoch`]).
    #[cfg(any(windows, test))]
    fn idle_epoch(&self) -> Option<u64> {
        self.held.lock().idle_epoch()
    }

    /// The end of the idle epoch `epoch` ([`Held::expire`]), what it lets go going to `dispatch`.
    #[cfg(any(windows, test))]
    fn expire(&self, epoch: u64, dispatch: impl FnOnce(Vec<Kept<R, S>>)) {
        let _gate = self.gate.lock();
        let goes = self.held.lock().expire(epoch);
        dispatch(goes);
    }

    /// A decoder cache let go ([`Held::release_idle`]), what it leaves to make going to
    /// `dispatch`.
    pub(super) fn release_idle(&self, owner: Owner, dispatch: impl FnOnce(Asked<R, S>)) {
        self.change(|held| held.release_idle(owner), dispatch);
    }

    /// The first context kept that `fits`, taken back and counted live ([`Held::take`]).
    #[cfg(any(windows, test))]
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
    use super::*;
    use crate::core::device_wait::DEVICE_WAIT;
    use crate::core::runtime::virtual_time::VirtualRuntime;
    use crate::core::runtime::{Counted, Runtime, StdRuntime};
    use crate::driver_order::WAIT_MOST;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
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
        lifetime.hold_idle(Owner::Display(1), |_| (Owner::Display(1), 1));
        lifetime.create(|| Ok::<_, ()>(()), |_| {}).unwrap();
        lifetime.let_go(7, |asked| assert_eq!(asked, Asked::Kept));
        let drained = std::cell::Cell::new(false);
        let result = lifetime.create(
            || {
                lifetime.release_idle(Owner::Display(1), |asked| assert_eq!(asked, Asked::Kept));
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

    /// A context that is destroyed with nothing to do.
    struct NoContext;

    impl Destroy for NoContext {
        fn destroy(self) {}
    }

    /// A model of the one instance of a GPU's video driver that a process's displays and trials
    /// share, which counts what it cannot take: two of its calls at once, and a teardown while a
    /// context lives.
    #[derive(Default)]
    struct Fake {
        inside: AtomicUsize,
        live: AtomicUsize,
        teardowns: AtomicUsize,
        overlaps: AtomicUsize,
        beside_a_context: AtomicUsize,
    }

    impl Fake {
        /// One call into the driver, long enough for another to come beside it.
        fn call(&self) {
            if self.inside.fetch_add(1, Ordering::SeqCst) != 0 {
                self.overlaps.fetch_add(1, Ordering::SeqCst);
            }
            std::thread::sleep(Duration::from_micros(300));
            self.inside.fetch_sub(1, Ordering::SeqCst);
        }

        fn teardown(&self) {
            if self.live.load(Ordering::SeqCst) != 0 {
                self.beside_a_context.fetch_add(1, Ordering::SeqCst);
            }
            self.call();
            self.teardowns.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// The rounds of each thread of [`checks_trials_and_displays_ends_never_overlap`].
    const ROUNDS: usize = 40;

    /// Devices opened and let go of one beside another in one process: on two threads, displays
    /// that each open, check the driver on a context of their own, decode on another, and end; on
    /// a third, the encoders of trials, on no display. No call of one runs beside another's, and no
    /// teardown while a context of any display lives.
    #[test]
    fn checks_trials_and_displays_ends_never_overlap() {
        let order: &'static Order = Box::leak(Box::new(Order::new()));
        let driver = Arc::new(Driver::<NoContext>::new(order));
        let fake = Arc::new(Fake::default());
        // Each through the display's calls, as every call of a display's is: behind the teardowns
        // its call thread still has, which may be its own last context's.
        let call = |line: &Line, call: &dyn Fn()| {
            let deadline = || StdRuntime.deadline_in(Duration::from_secs(60));
            line.calls.call(deadline, |_| call()).map_err(|_| "late")
        };
        let context = |line: &Line| {
            let made = driver.create(line, || {
                call(line, &|| {
                    fake.live.fetch_add(1, Ordering::SeqCst);
                    fake.call();
                })
            });
            made.unwrap();
        };
        let let_go = |line: &Line| {
            fake.live.fetch_sub(1, Ordering::SeqCst);
            for kind in [Teardown::Context, Teardown::Config, Teardown::Surfaces] {
                let fake = Arc::clone(&fake);
                driver.ask(line, kind, Box::new(move |_| fake.teardown()));
            }
        };
        let device = || {
            let calls = Calls::new(std::ptr::null_mut(), StdRuntime::shared());
            let line = Line::new(Owner::display(), Arc::new(calls));
            {
                let _turn = driver.turn(&line, "an open").unwrap();
                call(&line, &|| fake.call()).unwrap();
            }
            {
                let _turn = driver.turn(&line, "a check").unwrap();
                context(&line);
                call(&line, &|| fake.call()).unwrap();
                let_go(&line);
            }
            context(&line);
            std::thread::sleep(Duration::from_micros(500));
            let_go(&line);
            let ends = Arc::clone(&fake);
            driver.ask(&line, Teardown::Display, Box::new(move |_| ends.teardown()));
        };
        std::thread::scope(|threads| {
            for _ in 0..2 {
                threads.spawn(|| (0..ROUNDS).for_each(|_| device()));
            }
            threads.spawn(|| {
                for _ in 0..ROUNDS {
                    let trial = order.turn(&StdRuntime, Owner::thread(), "a trial").unwrap();
                    (0..3).for_each(|_| fake.call());
                    drop(trial);
                    std::thread::sleep(Duration::from_micros(300));
                }
            });
        });
        // The last teardowns may be made on their displays' threads still.
        let asked = 2 * ROUNDS * 7;
        let made = (0..10_000).any(|_| {
            std::thread::sleep(Duration::from_millis(1));
            fake.teardowns.load(Ordering::SeqCst) == asked
        });
        assert!(made, "a teardown not made");
        let [overlaps, beside] =
            [&fake.overlaps, &fake.beside_a_context].map(|count| count.load(Ordering::SeqCst));
        assert_eq!(
            (overlaps, beside),
            (0, 0),
            "calls beside others, and teardowns beside a context"
        );
    }

    /// Teardowns wait on their display's call thread for a turn another has, as an encoder being
    /// made has it for seconds on a busy host, each until it goes on without. The display's next
    /// decode waits behind them all, and that is none of the decode's own time, whose deadline runs
    /// already.
    #[test]
    fn teardowns_waits_for_their_turns_are_no_time_of_the_decode_behind_them() {
        let order: &'static Order = Box::leak(Box::new(Order::new()));
        let driver = Driver::<NoContext>::new(order);
        let clock = Arc::new(Counted::new(VirtualRuntime::default()));
        let calls = Calls::new(std::ptr::null_mut(), Arc::clone(&clock) as Arc<dyn Runtime>);
        let line = Line::new(Owner::display(), Arc::new(calls));
        let call_thread = (line.calls)
            .wait_call(
                clock.deadline_in(DEVICE_WAIT),
                |_| std::thread::current().id(),
                |_, _| (),
            )
            .unwrap();
        let encoder = order.turn(&*clock, Owner::thread(), "an encoder").unwrap();
        let ended = Arc::new(AtomicUsize::new(0));
        let soon = Duration::from_secs(5);
        std::thread::scope(|threads| {
            let decode = threads.spawn(|| {
                wait::by(&wait::Deadline::default(), || {
                    let _begun = wait::current_on(&*clock);
                    for _ in 0..4 {
                        let ended = Arc::clone(&ended);
                        driver.end(&line, move |_| {
                            ended.fetch_add(1, Ordering::SeqCst);
                        });
                    }
                    (line.calls).call(|| line.calls.due(), |_| ended.load(Ordering::SeqCst))
                })
            });
            let id = decode.thread().id();
            // Both threads found their waits' ends not come, the last teardown gone on before.
            let both_wait = || {
                [id, call_thread].into_iter().all(|thread| {
                    let looks = clock.looks(thread) + 3;
                    clock.wait_for_looks(thread, looks, soon, || decode.is_finished())
                }) && !decode.is_finished()
            };
            assert!(clock.wait_for_looks(id, 1, soon, || decode.is_finished()));
            for gone_on in 1..4 {
                assert!(both_wait(), "gave up behind teardown {gone_on}");
                (clock.counted()).advance(WAIT_MOST + Duration::from_millis(1));
                let went = || ended.load(Ordering::SeqCst) == gone_on;
                assert!(clock.wait_for_looks(id, u64::MAX, soon, went), "{gone_on}");
            }
            assert!(both_wait(), "gave up behind the last teardown");
            drop(encoder);
            assert_eq!(decode.join().unwrap(), Ok(4), "behind the teardowns");
        });
    }

    /// A context kept that counts its destroy.
    struct Kept4k(Arc<AtomicUsize>);

    impl Destroy for Kept4k {
        fn destroy(self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// What a decoder cache keeps for the next video goes back to the host once none came for
    /// [`IDLE_MOST`], and at the next look once the host's memory runs short; a decoder taken back
    /// meanwhile starts the time again. The cache's thread ends with its cache.
    #[test]
    fn what_no_session_takes_back_goes_after_a_while_or_as_memory_runs_short() {
        let order: &'static Order = Box::leak(Box::new(Order::new()));
        let driver = Driver::<Kept4k>::new(order);
        let clock = Counted::new(VirtualRuntime::default());
        let calls = Calls::new(std::ptr::null_mut(), StdRuntime::shared());
        let line = Line::new(Owner::Display(1), Arc::new(calls));
        let (gone, short) = (AtomicBool::new(false), AtomicBool::new(false));
        let destroyed = Arc::new(AtomicUsize::new(0));
        let count = || destroyed.load(Ordering::SeqCst);
        let soon = Duration::from_secs(5);
        driver.hold_idle(&line, |_| (Owner::Display(1), 1));
        std::thread::scope(|threads| {
            let watcher =
                threads.spawn(|| driver.watch(&clock, &gone, || short.load(Ordering::SeqCst)));
            let id = watcher.thread().id();
            // The thread waits on what it was last rung for, a second look of a wait begun since.
            let waits = || {
                let looks = clock.looks(id) + 2;
                assert!(clock.wait_for_looks(id, looks, soon, || false));
            };
            let went = |n: usize| clock.wait_for_looks(id, u64::MAX, soon, || count() == n);
            let session = || {
                (driver.create(&line, || Ok::<_, ()>(()))).expect("a context counted");
                driver.let_go(Kept4k(Arc::clone(&destroyed)));
                waits();
            };
            session();
            clock
                .counted()
                .advance(IDLE_MOST - Duration::from_millis(1));
            waits();
            assert_eq!(count(), 0, "kept for its time");
            let taken = driver.take(|_| true).expect("the decoder kept");
            driver.let_go(taken);
            waits();
            clock
                .counted()
                .advance(IDLE_MOST - Duration::from_millis(1));
            waits();
            assert_eq!(count(), 0, "its time began again");
            clock.counted().advance(Duration::from_millis(1));
            assert!(went(1), "kept past its time");
            session();
            short.store(true, Ordering::SeqCst);
            clock.counted().advance(MEMORY_LOOKS);
            assert!(went(2), "kept as memory runs short");
            gone.store(true, Ordering::Release);
            driver.cache_went();
        });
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
