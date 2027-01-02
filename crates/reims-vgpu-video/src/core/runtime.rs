//! The threads and the clock the video crates run on: [`Runtime`], which their host gives them.
//!
//! This crate is independent of the library's crates and of QEMU, so it does not link the library's
//! platform: it is handed a runtime of four calls instead, a thread's start, the monotonic
//! clock's time, one timed wait and one sleep, which each backend that starts a thread, waits or
//! times a call keeps from its making.
//! - **The library's** is its platform's (reims-vgpu's `video/runtime.rs`): a backend's thread
//!   is the platform's, named, with the scheduling hints the platform gives a queue's worker,
//!   and marked as the library's, so that a panic on it ends the process at once
//!   as on every thread of the library's (architecture 6.5); and every bound is kept, and every
//!   time measured, on the platform's monotonic clock, which a test makes virtual.
//! - **std's**, [`StdRuntime`], is the examples' and the fuzzers': std's threads, and a clock
//!   read from std's `Instant`.
//!
//! What the guest observes of a bound is its length on the monotonic clock, the same on either.
//! The waits a bound ends are [`Bell::wait_until`]'s, and [`answer`]'s on it: a [`Bell`] is the
//! one place a video crate waits on a condition variable with a deadline. A poll's pause between
//! two of its questions ([`crate::core::device_wait::poll_until`]), which nothing ends sooner, is
//! a sleep ([`Runtime::sleep_until`]). Locks are [`crate::core::sync`]'s.

use std::fmt;
use std::panic::Location;
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::core::sync::{Condvar, Mutex, MutexGuard};

/// A point on a runtime's monotonic clock, in nanoseconds from an origin of the runtime's own:
/// only a difference of two of one runtime means anything.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonoTime(u64);

impl MonoTime {
    /// The end of time: a deadline no clock reaches, for a wait with no bound.
    pub const END: MonoTime = MonoTime(u64::MAX);

    /// From nanoseconds on the clock.
    pub const fn from_nanos(nanos: u64) -> Self {
        MonoTime(nanos)
    }

    /// Nanoseconds on the clock.
    pub const fn as_nanos(self) -> u64 {
        self.0
    }

    /// `self + d`, saturating at [`MonoTime::END`].
    pub fn saturating_add(self, d: Duration) -> Self {
        MonoTime(
            self.0
                .saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)),
        )
    }

    /// `self - earlier`, or zero where `earlier` is later.
    pub fn saturating_duration_since(self, earlier: MonoTime) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }
}

/// Whether a timed wait ended at its deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedOut(pub bool);

impl TimedOut {
    /// Whether the wait ended at its deadline.
    pub const fn timed_out(self) -> bool {
        self.0
    }
}

/// What a [`Bell`]'s lock guards: how many times it has rung. [`Runtime::wait_until`] waits with
/// its guard held, and does nothing else with it.
#[derive(Debug, Default)]
pub struct Rings(u64);

/// The threads and the clock a video crate runs on (module doc).
pub trait Runtime: Send + Sync {
    /// Starts a detached thread named `name` that runs `body`. `Err` where no thread starts: the
    /// caller does without it, as it says. The library's platform starts every thread it is
    /// asked for, or ends the process.
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()>;

    /// [`Runtime::spawn`] for work nothing needs, whose start may fail with no harm: `Err` where no
    /// thread starts, on every runtime.
    fn spawn_optional(
        &self,
        name: &'static str,
        body: Box<dyn FnOnce() + Send>,
    ) -> std::io::Result<()> {
        self.spawn(name, body)
    }

    /// Now, on the monotonic clock, which counts the time the host sleeps.
    fn now(&self) -> MonoTime;

    /// One wait on `cv`, whose lock `rings` holds, until a notify, a spurious wakeup or
    /// `deadline` on [`Runtime::now`]'s clock, after which it answers whether the deadline has
    /// passed. A deadline already passed answers so at once, the lock held throughout.
    /// [`Bell::wait_until`] is its caller.
    fn wait_until(
        &self,
        cv: &Condvar,
        rings: &mut MutexGuard<'_, Rings>,
        deadline: MonoTime,
    ) -> TimedOut;

    /// Sleeps until `deadline` on [`Runtime::now`]'s clock has passed: at once where it has, and
    /// nothing ends it sooner. A poll's pause is its caller
    /// ([`crate::core::device_wait::poll_until`]): a sleep rather than a timed wait on a condition
    /// variable no one notifies, as `parking_lot`'s timed wait on Windows rounds its timeout up
    /// to whole milliseconds (its `WaitOnAddress` parker, read at parking_lot_core 0.9.12), so a
    /// pause of 100 µs there asked Windows for a millisecond.
    fn sleep_until(&self, deadline: MonoTime);

    /// How long since `start`, a time of this runtime's.
    fn elapsed_since(&self, start: MonoTime) -> Duration {
        self.now().saturating_duration_since(start)
    }

    /// The time `d` from now: a deadline.
    fn deadline_in(&self, d: Duration) -> MonoTime {
        self.now().saturating_add(d)
    }

    /// A step of the host's exit gate around one job of a thread of the crate's that calls the
    /// hardware's libraries (a call made on a display's or a context's thread, a sweep of work a
    /// device did not finish, a drop of imports whose surfaces went), begun at `site`: the job's
    /// own call, which the gate names where an exit waits for the step. `None` once the process's
    /// exit began, and the thread then parks for good before the job ([`park_for_good`]), so no
    /// call of the crate's runs beside the libraries' destructors as the process exits. The step
    /// ends as what it returns drops, on the thread. By default a step that guards nothing, for
    /// a runtime with no exit gate ([`StdRuntime`]). The crate takes its steps through
    /// `exit_step` (below), at its caller's site.
    fn exit_step_at(&self, site: &'static Location<'static>) -> Option<ExitStep> {
        let _ = site;
        Some(ExitStep::default())
    }

    /// Registers the host's exit gate's exit handler again ([`Runtime::exit_step_at`]), after the
    /// crate loaded a hardware library that may register exit-time destructors of its own (a VA
    /// display's driver, which `vaInitialize` loads): the C library runs exit handlers in the
    /// reverse order of their registration, so the gate then closes, and waits out the steps in
    /// progress, before those destructors run. By default nothing, for a runtime with no exit
    /// gate ([`StdRuntime`]).
    fn arm_exit(&self) {}
}

impl dyn Runtime + '_ {
    /// [`Runtime::exit_step_at`], begun at its caller's site: the call that takes the step, or,
    /// through a caller that is itself `#[track_caller]`, that caller's.
    #[track_caller]
    pub fn exit_step(&self) -> Option<ExitStep> {
        self.exit_step_at(Location::caller())
    }
}

/// A step of the host's exit gate ([`Runtime::exit_step_at`]), ended as it drops, on its thread.
#[derive(Default)]
pub struct ExitStep {
    guard: Option<Box<dyn std::any::Any>>,
    given_up: GiveUp,
}

/// Has the host's exit wait no more for a step whose thread stands in a driver's call that may
/// never return ([`ExitStep::give_up`]), from any thread. It does nothing once the step has ended.
#[derive(Clone, Default)]
pub struct GiveUp(Option<Arc<dyn Fn() + Send + Sync>>);

impl GiveUp {
    /// Gives the step up.
    pub fn now(&self) {
        if let Some(give_up) = &self.0 {
            give_up();
        }
    }
}

impl ExitStep {
    /// The step `guard` holds until it drops.
    pub fn of(guard: Box<dyn std::any::Any>) -> Self {
        Self {
            guard: Some(guard),
            given_up: GiveUp::default(),
        }
    }

    /// The step, which `gives_up` gives up.
    #[must_use]
    pub fn given_up_by(mut self, gives_up: impl Fn() + Send + Sync + 'static) -> Self {
        self.given_up = GiveUp(Some(Arc::new(gives_up)));
        self
    }

    /// What gives the step up, for another thread to have.
    pub fn give_up(&self) -> GiveUp {
        self.given_up.clone()
    }
}

impl std::fmt::Debug for ExitStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.guard.is_some() {
            "ExitStep"
        } else {
            "ExitStep(none)"
        })
    }
}

/// Parks this thread for good: its runtime refused a step, the process exiting
/// ([`Runtime::exit_step_at`]).
pub fn park_for_good() -> ! {
    loop {
        std::thread::park();
    }
}

/// What a timed wait waits on: rung by each thread that changes what its waiters wait for, after
/// the change. A waiter asks its own question of its own state ([`Bell::wait_until`]'s `ready`),
/// under its own locks, so a bell guards nothing but its count of rings, and a ring between a
/// waiter's question and its wait is never lost: the waiter sees the count has moved, and asks
/// again.
#[derive(Debug, Default)]
pub struct Bell {
    rings: Mutex<Rings>,
    rung: Condvar,
}

impl Bell {
    /// A bell no one has rung.
    pub const fn new() -> Self {
        Self {
            rings: Mutex::new(Rings(0)),
            rung: Condvar::new(),
        }
    }

    /// Wakes every wait on the bell, to ask its question again: after the change it answers, from
    /// any thread, with any lock held.
    pub fn ring(&self) {
        {
            let mut rings = self.rings.lock();
            rings.0 = rings.0.wrapping_add(1);
        }
        self.rung.notify_all();
    }

    /// `ready`'s answer, asked now and after each ring until it has one, or `None` once
    /// `deadline` has passed on `runtime`'s clock. `ready` is asked once more at the deadline, so
    /// an answer given before it is taken however late the waiter sees it. `ready` is called with
    /// no lock of the bell's held.
    pub fn wait_until<R>(
        &self,
        runtime: &dyn Runtime,
        deadline: MonoTime,
        mut ready: impl FnMut() -> Option<R>,
    ) -> Option<R> {
        loop {
            let seen = self.rings.lock().0;
            if let Some(answer) = ready() {
                return Some(answer);
            }
            let mut rings = self.rings.lock();
            while rings.0 == seen {
                if runtime
                    .wait_until(&self.rung, &mut rings, deadline)
                    .timed_out()
                {
                    drop(rings);
                    return ready();
                }
            }
        }
    }

    /// `ready`'s answer, waited for with no bound.
    pub fn wait<R>(&self, runtime: &dyn Runtime, ready: impl FnMut() -> Option<R>) -> Option<R> {
        self.wait_until(runtime, MonoTime::END, ready)
    }
}

/// One value one thread hands another, which the other waits for on a runtime's clock: the
/// [`Answerer`] that gives it, and the [`Answer`] that takes it.
pub fn answer<T>() -> (Answerer<T>, Answer<T>) {
    let shared = Arc::new(Slot {
        given: Mutex::new(Held::Waiting),
        bell: Bell::new(),
    });
    (Answerer(Arc::clone(&shared)), Answer(shared))
}

/// Where an answer is, as both halves see it.
enum Held<T> {
    Waiting,
    Given(T),
    /// Taken by the [`Answer`], or never to come: its [`Answerer`] went without giving it.
    Gone,
}

struct Slot<T> {
    given: Mutex<Held<T>>,
    bell: Bell,
}

/// The half of [`answer`] that gives the value. Dropped without giving it, it tells the
/// [`Answer`] that none is to come.
pub struct Answerer<T>(Arc<Slot<T>>);

impl<T> Answerer<T> {
    /// Gives the answer.
    pub fn give(self, value: T) {
        *self.0.given.lock() = Held::Given(value);
        self.0.bell.ring();
    }
}

impl<T> Drop for Answerer<T> {
    fn drop(&mut self) {
        let mut given = self.0.given.lock();
        if matches!(*given, Held::Waiting) {
            *given = Held::Gone;
            drop(given);
            self.0.bell.ring();
        }
    }
}

impl<T> fmt::Debug for Answerer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Answerer")
    }
}

/// The half of [`answer`] that takes the value.
pub struct Answer<T>(Arc<Slot<T>>);

/// Why [`Answer::wait_until`] has no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unanswered {
    /// The deadline passed first.
    TimedOut,
    /// None is to come: the [`Answerer`] went without giving it, or it was taken already.
    Gone,
}

impl<T> Answer<T> {
    /// The answer, once it is given, or why there is none: [`Unanswered::TimedOut`] once
    /// `deadline` has passed on `runtime`'s clock with none given, [`Unanswered::Gone`] where
    /// none is to come.
    pub fn wait_until(&self, runtime: &dyn Runtime, deadline: MonoTime) -> Result<T, Unanswered> {
        let slot = &*self.0;
        let taken = slot.bell.wait_until(runtime, deadline, || {
            let mut given = slot.given.lock();
            match std::mem::replace(&mut *given, Held::Gone) {
                Held::Waiting => {
                    *given = Held::Waiting;
                    None
                }
                Held::Given(value) => Some(Ok(value)),
                Held::Gone => Some(Err(Unanswered::Gone)),
            }
        });
        taken.unwrap_or(Err(Unanswered::TimedOut))
    }
}

impl<T> Answer<T> {
    /// Whether the answer was given, or none is to come: asked with no wait, the answer left to
    /// take.
    pub fn is_given(&self) -> bool {
        !matches!(*self.0.given.lock(), Held::Waiting)
    }
}

impl<T> fmt::Debug for Answer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Answer")
    }
}

/// std's threads and clock: the runtime of the examples and the fuzzers (module doc), and under
/// the hardware tests' (`vaapi::gated`, which adds an exit gate), never the library's. Its threads are std's, named as asked, with the
/// 8 MiB of stack the library's have; its clock is std's `Instant`, from the first time a `StdRuntime` reads it.
#[derive(Clone, Copy, Debug, Default)]
pub struct StdRuntime;

impl StdRuntime {
    /// The process's, as a runtime to hand a backend.
    pub fn shared() -> Arc<dyn Runtime> {
        static SHARED: OnceLock<Arc<StdRuntime>> = OnceLock::new();
        let shared: Arc<StdRuntime> = Arc::clone(SHARED.get_or_init(|| Arc::new(StdRuntime)));
        shared
    }

    /// A std thread named `name` that runs `body`, which the caller may join: the stand-ins'
    /// own threads, which play the host's and the guest's.
    #[expect(
        clippy::disallowed_types,
        reason = "std's threads, with the library's stack for a driver"
    )]
    pub fn thread<T: Send + 'static>(
        name: &str,
        body: impl FnOnce() -> T + Send + 'static,
    ) -> std::io::Result<JoinHandle<T>> {
        std::thread::Builder::new()
            .name(name.to_owned())
            .stack_size(8 << 20)
            .spawn(body)
    }

    /// The instant the clock counts from.
    #[expect(
        clippy::disallowed_methods,
        reason = "std's runtime reads std's clock, once: its origin, which every `now` is \
                  measured from"
    )]
    fn origin() -> Instant {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        *ORIGIN.get_or_init(Instant::now)
    }
}

impl Runtime for StdRuntime {
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        StdRuntime::thread(name, body).map(drop)
    }

    fn now(&self) -> MonoTime {
        let since = StdRuntime::origin().elapsed();
        MonoTime::from_nanos(u64::try_from(since.as_nanos()).unwrap_or(u64::MAX))
    }

    fn wait_until(
        &self,
        cv: &Condvar,
        rings: &mut MutexGuard<'_, Rings>,
        deadline: MonoTime,
    ) -> TimedOut {
        let left = deadline.saturating_duration_since(self.now());
        if left.is_zero() {
            return TimedOut(true);
        }
        let _ = cv.wait_for(rings, left);
        TimedOut(self.now() >= deadline)
    }

    /// std's sleep, again until the deadline has passed on its clock.
    fn sleep_until(&self, deadline: MonoTime) {
        loop {
            let left = deadline.saturating_duration_since(self.now());
            if left.is_zero() {
                return;
            }
            std::thread::sleep(left);
        }
    }
}

#[cfg(any(test, feature = "testkit"))]
pub use counted::Counted;

/// Waits in real time, up to `real_timeout`, until `ready` holds, asked every millisecond:
/// whether it came in time. A test's wait for the counts of [`Counted`] and of the tests'
/// virtual runtime, and for what threads on that runtime do with no time passing on it.
#[cfg(any(test, feature = "testkit"))]
pub(crate) fn within_real(real_timeout: Duration, ready: impl Fn() -> bool) -> bool {
    const SLICE: Duration = Duration::from_millis(1);
    let mut left = real_timeout;
    loop {
        if ready() {
            return true;
        }
        if left.is_zero() {
            return false;
        }
        std::thread::sleep(SLICE);
        left = left.saturating_sub(SLICE);
    }
}

#[cfg(any(test, feature = "testkit"))]
mod counted {
    //! A runtime that counts each thread's waits on another's, for the tests of the crate and of
    //! its host (the `testkit` feature's).

    use std::collections::HashMap;
    use std::thread::ThreadId;

    use super::*;

    /// `R`'s threads, clock and waits, each thread's waits counted ([`Counted::looks`]): a test
    /// that acts once another thread waits on the runtime reads the count, where a real sleep in
    /// its place only hopes the thread got there, and a check made behind it passes untested
    /// when that thread is late.
    #[derive(Debug, Default)]
    pub struct Counted<R> {
        runtime: R,
        looks: Mutex<HashMap<ThreadId, u64>>,
    }

    impl<R: Runtime> Counted<R> {
        /// `runtime`, its waits counted from none.
        pub fn new(runtime: R) -> Self {
            Self {
                runtime,
                looks: Mutex::new(HashMap::new()),
            }
        }

        /// The runtime counted, as a virtual one, whose clock a test moves.
        pub fn counted(&self) -> &R {
            &self.runtime
        }

        /// How many waits `thread` has made on the runtime so far: each [`Bell`] wait's
        /// ([`Runtime::wait_until`]) and each poll's pause ([`Runtime::sleep_until`]). A wait is
        /// counted while the thread holds the bell's lock, which its wait releases as it parks,
        /// so a ring made once the count is seen to grow reaches the waiting thread; a pause is
        /// counted before it sleeps, and its poll asks its question again after it: a test waits
        /// for the count to grow ([`Self::wait_for_looks`]) to know that thread waits, its
        /// question asked and unanswered.
        pub fn looks(&self, thread: ThreadId) -> u64 {
            self.looks.lock().get(&thread).copied().unwrap_or(0)
        }

        /// Blocks (in real time, up to `real_timeout`) until `thread` has made at least `n`
        /// waits on the runtime in all ([`Self::looks`]), or `or` holds (the thread went on
        /// without its wait): whether either came in time.
        pub fn wait_for_looks(
            &self,
            thread: ThreadId,
            n: u64,
            real_timeout: Duration,
            or: impl Fn() -> bool,
        ) -> bool {
            within_real(real_timeout, || self.looks(thread) >= n || or())
        }
    }

    impl<R: Runtime> Runtime for Counted<R> {
        fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
            self.runtime.spawn(name, body)
        }

        fn now(&self) -> MonoTime {
            self.runtime.now()
        }

        fn wait_until(
            &self,
            cv: &Condvar,
            rings: &mut MutexGuard<'_, Rings>,
            deadline: MonoTime,
        ) -> TimedOut {
            self.look();
            self.runtime.wait_until(cv, rings, deadline)
        }

        fn sleep_until(&self, deadline: MonoTime) {
            self.look();
            self.runtime.sleep_until(deadline);
        }

        fn exit_step_at(&self, site: &'static Location<'static>) -> Option<ExitStep> {
            self.runtime.exit_step_at(site)
        }

        fn arm_exit(&self) {
            self.runtime.arm_exit();
        }
    }

    impl<R> Counted<R> {
        /// Counts a wait of this thread's ([`Counted::looks`]).
        fn look(&self) {
            let mut looks = self.looks.lock();
            let n = looks.entry(std::thread::current().id()).or_default();
            *n = n.wrapping_add(1);
        }
    }
}

#[cfg(test)]
pub(crate) mod virtual_time {
    //! A runtime on virtual time, for the tests: std's threads, and a clock that moves only
    //! when a test advances it.

    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    /// How long a wait on virtual time blocks in real time before it looks at the clock again.
    const SLICE: Duration = Duration::from_millis(1);

    /// std's threads, and virtual time: a wait or a sleep ends at its deadline only once a test
    /// has advanced the clock past it.
    #[derive(Debug, Default)]
    pub(crate) struct VirtualRuntime {
        now: Mutex<u64>,
        /// Wakes the sleeps ([`Runtime::sleep_until`]) as the clock moves.
        tick: Condvar,
        /// The looks at the clock its waits and sleeps have made ([`VirtualRuntime::looks`]).
        looks: AtomicU64,
    }

    impl VirtualRuntime {
        /// Moves the clock `d` on.
        pub(crate) fn advance(&self, d: Duration) {
            {
                let mut now = self.now.lock();
                *now = now.saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
            }
            self.tick.notify_all();
        }

        /// How many times its waits and sleeps have looked at the clock so far: one each
        /// [`Runtime::wait_until`], which blocks a slice and then answers, and one each time a
        /// [`Runtime::sleep_until`] finds its deadline not passed and sleeps on, counted before
        /// the clock's lock is let go. A wait that looks twice has found its deadline not passed
        /// and waits on: a test waits for the count ([`Self::wait_for_looks`]) to know a thread
        /// waits on the runtime, where a real sleep only hopes it does.
        pub(crate) fn looks(&self) -> u64 {
            self.looks.load(Ordering::SeqCst)
        }

        /// Blocks (in real time, up to `real_timeout`) until its waits have looked at the clock
        /// at least `n` times in all ([`Self::looks`]), or `or` holds (the waiting thread
        /// ended): whether either came in time.
        pub(crate) fn wait_for_looks(
            &self,
            n: u64,
            real_timeout: Duration,
            or: impl Fn() -> bool,
        ) -> bool {
            within_real(real_timeout, || self.looks() >= n || or())
        }
    }

    impl Runtime for VirtualRuntime {
        fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
            StdRuntime.spawn(name, body)
        }

        fn now(&self) -> MonoTime {
            MonoTime::from_nanos(*self.now.lock())
        }

        /// One slice of real time, then the answer on virtual time: a spurious wakeup to the
        /// caller, who asks again.
        fn wait_until(
            &self,
            cv: &Condvar,
            rings: &mut MutexGuard<'_, Rings>,
            deadline: MonoTime,
        ) -> TimedOut {
            self.looks.fetch_add(1, Ordering::SeqCst);
            if self.now() >= deadline {
                return TimedOut(true);
            }
            let _ = cv.wait_for(rings, SLICE);
            TimedOut(self.now() >= deadline)
        }

        /// Parked until an advance takes the clock past `deadline`.
        fn sleep_until(&self, deadline: MonoTime) {
            let mut now = self.now.lock();
            while *now < deadline.as_nanos() {
                self.looks.fetch_add(1, Ordering::SeqCst);
                self.tick.wait(&mut now);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::virtual_time::VirtualRuntime;
    use super::*;

    const LONG: Duration = Duration::from_secs(10);

    /// Asking whether an answer was given leaves it to take.
    #[test]
    fn an_answer_asked_after_is_left_to_take() {
        let (answerer, given) = answer();
        assert!(!given.is_given());
        answerer.give(7);
        assert!(given.is_given() && given.is_given());
        assert_eq!(given.wait_until(&StdRuntime, MonoTime::END), Ok(7));
        let (answerer, none) = answer::<u8>();
        drop(answerer);
        assert!(none.is_given(), "none is to come");
    }

    /// Time arithmetic saturates, and a runtime's provided calls measure on its clock.
    #[test]
    fn time_arithmetic_saturates() {
        let t = MonoTime::from_nanos(10);
        assert_eq!(t.saturating_add(Duration::from_nanos(5)).as_nanos(), 15);
        assert_eq!(MonoTime::END.saturating_add(Duration::MAX), MonoTime::END);
        assert_eq!(
            t.saturating_duration_since(MonoTime::from_nanos(20)),
            Duration::ZERO
        );
        let clock = VirtualRuntime::default();
        let start = clock.now();
        clock.advance(Duration::from_millis(3));
        assert_eq!(clock.elapsed_since(start), Duration::from_millis(3));
        assert_eq!(
            clock.deadline_in(Duration::from_millis(1)),
            MonoTime::from_nanos(4_000_000)
        );
    }

    /// std's clock moves forward.
    #[test]
    fn std_time_moves_forward() {
        let rt = StdRuntime;
        let a = rt.now();
        std::thread::sleep(Duration::from_millis(2));
        assert!(rt.elapsed_since(a) >= Duration::from_millis(2));
    }

    /// A ring from another thread ends the wait with the waiter's answer.
    #[test]
    fn a_ring_wakes_a_wait() {
        let rt = Arc::new(Counted::new(StdRuntime));
        let bell = Arc::new(Bell::new());
        let flag = Arc::new(Mutex::new(false));
        let waiter = std::thread::current().id();
        let ringer = {
            let (rt, bell, flag) = (Arc::clone(&rt), Arc::clone(&bell), Arc::clone(&flag));
            StdRuntime::thread("ringer", move || {
                // Once the waiter waits, its question asked and unanswered.
                let waits = rt.wait_for_looks(waiter, 1, LONG, || false);
                *flag.lock() = true;
                bell.ring();
                waits
            })
        };
        let got = bell.wait_until(&*rt, rt.deadline_in(LONG), || flag.lock().then_some(7));
        assert_eq!(got, Some(7));
        assert!(
            ringer.is_ok_and(|t| t.join().is_ok_and(|waits| waits)),
            "rung before the wait"
        );
    }

    /// A wait with no answer ends at its deadline, on the runtime's clock: on virtual time only
    /// once the clock passes it.
    #[test]
    fn a_wait_ends_at_its_deadline_on_virtual_time() {
        let rt = Arc::new(VirtualRuntime::default());
        let bell = Arc::new(Bell::new());
        let (done, finished) = answer::<Option<()>>();
        let waiter = {
            let (rt, bell) = (Arc::clone(&rt), Arc::clone(&bell));
            StdRuntime::thread("waiter", move || {
                let got = bell.wait_until(&*rt, rt.deadline_in(LONG), || None::<()>);
                done.give(got);
            })
        }
        .unwrap();
        // It looked at the clock twice: it found its deadline not passed, and waits on.
        assert!(rt.wait_for_looks(2, LONG, || waiter.is_finished()));
        let real = StdRuntime;
        assert_eq!(
            finished.wait_until(&real, real.deadline_in(Duration::from_millis(1))),
            Err(Unanswered::TimedOut),
            "it ended before virtual time passed its deadline"
        );
        rt.advance(LONG);
        assert_eq!(finished.wait_until(&real, real.deadline_in(LONG)), Ok(None));
        assert!(waiter.join().is_ok());
    }

    /// A counted runtime counts each thread's waits apart, each a wait of its runtime's.
    #[test]
    fn a_counted_runtime_counts_each_thread_s_waits() {
        let rt = Arc::new(Counted::new(StdRuntime));
        let me = std::thread::current().id();
        assert_eq!(rt.looks(me), 0);
        // A deadline already passed: one wait, which answers at once.
        assert_eq!(Bell::new().wait_until(&*rt, rt.now(), || None::<()>), None);
        assert_eq!(rt.looks(me), 1);
        let other = {
            let rt = Arc::clone(&rt);
            StdRuntime::thread("other", move || {
                let soon = rt.deadline_in(Duration::from_millis(1));
                Bell::new().wait_until(&*rt, soon, || None::<()>);
                std::thread::current().id()
            })
        };
        let other = other.unwrap().join().unwrap();
        assert!(rt.looks(other) >= 1);
        assert_eq!(rt.looks(me), 1);
        assert!(!rt.wait_for_looks(me, 2, Duration::ZERO, || false));
        assert!(rt.wait_for_looks(me, 2, Duration::ZERO, || true));
    }

    /// An answer given before the deadline is taken, however late; one is taken once; and an
    /// answerer that goes without giving one says none is to come.
    #[test]
    fn answers_are_given_once_or_gone() {
        let rt = VirtualRuntime::default();
        let (give, take) = answer();
        give.give(5);
        rt.advance(LONG);
        assert_eq!(take.wait_until(&rt, MonoTime::default()), Ok(5));
        assert_eq!(take.wait_until(&rt, MonoTime::END), Err(Unanswered::Gone));
        let (give, take) = answer::<u8>();
        drop(give);
        assert_eq!(take.wait_until(&rt, MonoTime::END), Err(Unanswered::Gone));
        let (_give, take) = answer::<u8>();
        assert_eq!(
            take.wait_until(&rt, MonoTime::default()),
            Err(Unanswered::TimedOut)
        );
    }
}
