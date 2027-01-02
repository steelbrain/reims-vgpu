//! A platform as the video crates' runtime ([`Runtime`]): the threads the host sessions and the
//! backends start, and the clock their bounds and their timings are on.
//!
//! - **A thread** is one that stood ready ([`standby`]), else one of the platform's
//!   ([`Threads::spawn`]), as a serial queue's worker is: a session's thread runs the messages of
//!   its queue one at a time, as a queue's worker runs its blocks. It is named as the video crate asks, has a worker's stack, 8 MiB
//!   ([`DRIVER_STACK`]), as a driver's calls run on it, and takes the hints the platform gives a
//!   queue's worker (on Linux it drops those it inherited from the thread that started it). Its
//!   body runs marked as the library's ([`enter_ours`]), so that a panic on it ends the process
//!   before anything unwinds, as on every thread of the library's (architecture 6.5). The
//!   platform starts every thread it is asked for, or ends the process, so a video crate never
//!   meets the refusal it handles from std's threads.
//! - **The clock** is the platform's monotonic clock, a wait is the platform's
//!   [`Clock::wait_until`] on a deadline on it, and a poll's pause its [`Clock::sleep_until`]:
//!   a bound counts the time the host sleeps, as the platform's own bounds do, and a test's
//!   virtual clock is a session's too. A backend waits for its GPU on the same clock, so a test
//!   on a virtual clock opens none.
//! - **A step** around a thread's job ([`Runtime::exit_step_at`]) is a step of the library's exit
//!   gate ([`reims_vgpu_vulkan::exit_gate`]), begun at the site the video crate names, its job's
//!   own call: the process's exit waits for the calls into the hardware's libraries in progress,
//!   names where each began, and refuses the next. One the video crate gives up, its thread in a
//!   call a driver may never end, is waited for no more (`exit_gate::Waiver`). The gate's hook is registered again
//!   as a video crate loads a driver ([`Runtime::arm_exit`]: a VA display's, as it opens, and the
//!   NVIDIA arm's libraries, as each loads and as `cuInit` runs), so it runs before that driver's
//!   exit-time destructors.

use std::panic::Location;
use std::sync::Arc;

use reims_vgpu_video::core::runtime::{ExitStep, MonoTime, Rings, Runtime, TimedOut};
use reims_vgpu_video::core::sync::{Condvar, MutexGuard};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::os::{Clock as _, Deadline, MonoTime as CoreTime};
#[cfg(doc)]
use reims_vgpu_vulkan::core::platform::os::{Clock, Threads};
use reims_vgpu_vulkan::core::work::{DRIVER_STACK, enter_ours, standby};

/// `P` as a video crate's runtime (module doc).
pub(crate) struct PlatformRuntime<P: Platform>(Arc<P>);

impl<P: Platform> PlatformRuntime<P> {
    /// `platform`'s runtime, to hand a session or a backend.
    pub(crate) fn of(platform: &Arc<P>) -> Arc<dyn Runtime> {
        Arc::new(PlatformRuntime(Arc::clone(platform)))
    }
}

impl<P: Platform> Runtime for PlatformRuntime<P> {
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        // A guest may wait for what a session's thread, or a backend's, does first.
        if let Err((_, body)) = standby::hand(name.to_owned(), body) {
            self.0.threads().spawn(
                name,
                DRIVER_STACK,
                Box::new(move || {
                    let _ours = enter_ours();
                    body();
                }),
            );
        }
        Ok(())
    }

    /// Not one of the platform's, which ends the process where none starts.
    fn spawn_optional(
        &self,
        name: &'static str,
        body: Box<dyn FnOnce() + Send>,
    ) -> std::io::Result<()> {
        crate::singleton::spawn_unwaited(name, "nothing needs its work", body).map(drop)
    }

    fn now(&self) -> MonoTime {
        MonoTime::from_nanos(self.0.clock().now_mono().as_nanos())
    }

    fn exit_step_at(&self, site: &'static Location<'static>) -> Option<ExitStep> {
        let step = reims_vgpu_vulkan::exit_gate::step_at(site)?;
        let waiver = step.waiver();
        Some(ExitStep::of(Box::new(step)).given_up_by(move || {
            if let Some(waiver) = waiver {
                waiver.give_up();
            }
        }))
    }

    fn arm_exit(&self) {
        reims_vgpu_vulkan::exit_gate::arm();
    }

    fn wait_until(
        &self,
        cv: &Condvar,
        rings: &mut MutexGuard<'_, Rings>,
        deadline: MonoTime,
    ) -> TimedOut {
        let deadline = Deadline::Mono(CoreTime::from_nanos(deadline.as_nanos()));
        TimedOut(self.0.clock().wait_until(cv, rings, deadline).timed_out())
    }

    fn sleep_until(&self, deadline: MonoTime) {
        let deadline = Deadline::Mono(CoreTime::from_nanos(deadline.as_nanos()));
        self.0.clock().sleep_until(deadline);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use reims_vgpu_video::core::device_wait::{QUICK_POLL, poll_until};
    use reims_vgpu_video::core::runtime::{Bell, StdRuntime, Unanswered, answer};
    use reims_vgpu_vulkan::RtPlatform;
    use reims_vgpu_vulkan::core::testkit::FakePlatform;
    use reims_vgpu_vulkan::core::work::is_our_thread;

    use super::*;

    /// How long into a poll the tests' work is done.
    const WORK: Duration = Duration::from_micros(300);

    /// The least a pause of [`QUICK_POLL`] rounded up to whole milliseconds lasts.
    const MS: Duration = Duration::from_millis(1);

    /// How many times the host's own sleep of [`QUICK_POLL`] a poll's pause may last on the
    /// host's clock, each the quickest of its kind.
    const PAUSE_RATIO: u32 = 2;

    /// A host's own sleep of [`QUICK_POLL`] that ends under this woke well inside a millisecond;
    /// a failure counts them, so that a host that never woke soon reads apart from a slow pause.
    const HOST_QUICK: Duration = Duration::from_micros(500);

    /// The most pairs of a pause and the host's own sleep the host-clock test takes.
    const PAIRS: u32 = 500;

    /// How long, in real time, a test waits for a thread of its own.
    const REAL: Duration = Duration::from_secs(10);

    /// A poll's pause is a sleep on the platform's clock, not a timed wait
    /// (`Runtime::sleep_until`): on virtual time, work done 300 µs into a poll is taken at
    /// 300 µs, in its fourth question, the pauses 100 µs each, and the poll makes no timed wait
    /// on the clock.
    #[test]
    fn a_poll_takes_work_done_300_us_in_before_a_millisecond_on_virtual_time() {
        let platform = Arc::new(FakePlatform::new());
        let runtime = PlatformRuntime::of(&platform);
        let clock = platform.virtual_clock();
        let timed_waits = clock.timed_waits();
        let start = runtime.now();
        let polling = Arc::clone(&runtime);
        let poller = StdRuntime::thread("poller", move || {
            let deadline = polling.deadline_in(Duration::from_secs(5));
            let mut asked = 0_u32;
            let answer = poll_until(&*polling, deadline, || {
                asked += 1;
                (polling.elapsed_since(start) >= WORK).then_some(())
            });
            (answer, asked, polling.now())
        })
        .unwrap();
        let id = poller.thread().id();
        // Each pause, once the poll sleeps in it: the clock moves to its end.
        let mut parks = 0;
        loop {
            parks += 1;
            let parked = clock.wait_for_parked(id, parks, REAL, || poller.is_finished());
            assert!(parked, "the poll did not pause");
            if poller.is_finished() {
                break;
            }
            clock.advance(QUICK_POLL);
        }
        let (answer, asked, ended) = poller.join().unwrap();
        assert_eq!(answer, Some(()));
        assert_eq!((ended.saturating_duration_since(start), asked), (WORK, 4));
        assert_eq!(clock.timed_waits(), timed_waits, "a pause was a timed wait");
    }

    /// A poll's pause on the host's clock, the library's platform's (which makes no device here),
    /// lasts under [`MS`] and at most [`PAUSE_RATIO`] times the host's own sleep of
    /// [`QUICK_POLL`]. A pause rounded up to whole milliseconds, as `parking_lot`'s timed wait
    /// rounds its timeout on Windows (`Runtime::sleep_until`), lasts a millisecond at least every
    /// time, and a pause made steadily slower than the host's own sleep stays above twice it every
    /// time. The two are taken in turn, a pause and then the host's own sleep, up to [`PAIRS`]
    /// pairs, keeping the quickest of each, and the test passes at the first pair after which the
    /// quickest pause is under [`MS`] and at most [`PAUSE_RATIO`] times the quickest host sleep.
    /// The bound is a ratio of the host's own quickest sleep, with no fixed slack: a loaded host
    /// only takes more pairs to show its quickest wakes. A failure names both quickest times and
    /// how many of the host's sleeps ended under [`HOST_QUICK`], so that a host that never woke
    /// soon reads apart from a slow pause. Where not even the host's own sleeps ended under [`MS`],
    /// as on a machine whose processors are all taken, a pause no slower than the bound's ratio
    /// says nothing of a rounding, and the test says so, skipped. The test on virtual time above
    /// stays the structural pin on every host, that a pause is a sleep and never a timed wait.
    #[test]
    fn a_poll_s_pause_lasts_under_a_millisecond_and_twice_the_hosts_own_sleep() {
        let platform = Arc::new(RtPlatform::new());
        let runtime = PlatformRuntime::of(&platform);
        let (mut ours, mut hosts, mut quick) = (Duration::MAX, Duration::MAX, 0_u32);
        for _ in 0..PAIRS {
            let start = runtime.now();
            runtime.sleep_until(start.saturating_add(QUICK_POLL));
            ours = ours.min(runtime.elapsed_since(start));
            let start = runtime.now();
            std::thread::sleep(QUICK_POLL);
            let host = runtime.elapsed_since(start);
            hosts = hosts.min(host);
            quick += u32::from(host < HOST_QUICK);
            if ours < MS && ours <= hosts.saturating_mul(PAUSE_RATIO) {
                return;
            }
        }
        if hosts >= MS && ours <= hosts.saturating_mul(PAUSE_RATIO) {
            eprintln!(
                "skipped: the host's own sleep of {QUICK_POLL:?} took {hosts:?} at its quickest, so \
                 a pause of {ours:?} may have been rounded up or not"
            );
            return;
        }
        panic!(
            "in {PAIRS} pairs, the quickest pause of {QUICK_POLL:?} took {ours:?} and the quickest \
             of the host's own sleeps of it {hosts:?}, {quick} of those under {HOST_QUICK:?}: a \
             pause is to last under {MS:?} and at most {PAUSE_RATIO} times the host's own sleep, \
             and one rounded up to whole milliseconds lasts {MS:?} at least"
        );
    }

    /// A thread is the platform's queue worker, named for the video crate and marked as ours,
    /// and the clock is the platform's: on a fake platform, its virtual clock.
    #[test]
    fn a_runtime_is_its_platforms_threads_and_clock() {
        let platform = Arc::new(FakePlatform::new());
        let runtime = PlatformRuntime::of(&platform);
        let (ran, ours) = answer();
        let spawned = runtime.spawn(
            "reims-vgpu.video-test",
            Box::new(move || ran.give(is_our_thread())),
        );
        assert!(spawned.is_ok());
        let real = StdRuntime;
        let waited = ours.wait_until(&real, real.deadline_in(Duration::from_secs(10)));
        assert_eq!(waited, Ok(true));
        assert_eq!(
            platform.fake_threads().spawned(),
            [("reims-vgpu.video-test", DRIVER_STACK)]
        );
        let start = runtime.now();
        platform.virtual_clock().advance(Duration::from_secs(3));
        assert_eq!(runtime.elapsed_since(start), Duration::from_secs(3));
    }

    /// A wait's bound is on the platform's clock: on virtual time, it passes only once the
    /// clock does.
    #[test]
    fn a_bound_passes_on_the_platforms_clock() {
        let platform = Arc::new(FakePlatform::new());
        let runtime = PlatformRuntime::of(&platform);
        let deadline = runtime.deadline_in(Duration::from_secs(10));
        let (done, waited) = answer();
        let waiting = Arc::clone(&runtime);
        let started = StdRuntime::thread("waiter", move || {
            let bell = Bell::new();
            done.give(bell.wait_until(&*waiting, deadline, || None::<()>));
        });
        assert!(started.is_ok());
        let real = StdRuntime;
        assert!(
            platform
                .virtual_clock()
                .wait_for_waiters(1, Duration::from_secs(10))
        );
        assert_eq!(
            waited.wait_until(&real, real.deadline_in(Duration::from_millis(20))),
            Err(Unanswered::TimedOut)
        );
        platform.virtual_clock().advance(Duration::from_secs(10));
        assert_eq!(
            waited.wait_until(&real, real.deadline_in(Duration::from_secs(10))),
            Ok(None)
        );
    }
}
