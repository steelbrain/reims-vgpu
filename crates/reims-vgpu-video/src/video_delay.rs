//! Test-only delays at named points of the host's video: the hardware arms' decodes into their
//! own memory and writes into memory the guest reads, and a paravirtual decoder session's answers
//! and releases ([`Point`]). The host-only harness (reims-vgpu's `graphics::video_harness`)
//! schedules them to reach a bug's timing with our own streams and no guest.
//!
//! A `Schedule` names a delay for some calls of a point, by their order from 0 since it was put
//! in force: written by hand (`Schedule::with`) or drawn from a seed (`Schedule::seeded`), a
//! pure function of the seed, so that a seed replays the same delays at the same calls. A test that
//! means one frame's wait names it as it sends the frame instead (`Installed::delay_next`): which
//! call that is changes with each check a session makes of its driver first.
//! `install` puts one in force for the process, on a runtime's clock, until its guard goes, and
//! records each point reached (`Hit`). These are the test builds' and the `testkit` feature's
//! alone.
//!
//! Only test builds and the `testkit` feature have them. Every other build gets [`at`] as an
//! empty inline function whose [`Delay`] holds nothing: no lock, atomic or environment read. `cargo
//! xtask check` holds the feature to dev-dependencies, so no product build has them.

#[cfg(not(any(test, feature = "testkit")))]
pub use off::{Delay, at};
#[cfg(any(test, feature = "testkit"))]
pub use on::{Delay, Hit, Installed, Schedule, at, install};

/// A named point where a schedule may delay the work in hand. Each is a class: every site of its
/// kind, in each hardware arm (VA-API's, NVDEC's and VideoToolbox's) and each session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Point {
    /// The wait for the hardware's decode of a picture into the arm's own memory, before any
    /// write of it into memory the guest reads: NVDEC's wait on `cuvidGetDecodeStatus`, before
    /// the frame's map and copies, and VA-API's sync of a decode surface (`vaSyncSurface2`), the
    /// video-processing runs issued behind it waiting at [`Point::WriteWait`] as before. A Mac
    /// host's VideoToolbox decode has no wait of ours to delay. The decode is answered done only
    /// once the delay has passed since the wait began, by the arm's own wait and by the question
    /// `Lingering` asks of the work kept past its deadline alike.
    DecodeWait,
    /// The wait for the hardware's write into memory the guest reads: VA-API's video processing
    /// into an import of a guest buffer or a device cache, NVDEC's copies into registered guest
    /// pages or a device cache, the device's GPU copy of a Mac host's VideoToolbox picture into a
    /// lent surface's pages (reims-vgpu's `graphics::videotoolbox`, whose wait has no deadline,
    /// so a delay only holds it longer). The device's work is answered done only once the delay has
    /// passed since the arm began the write, by the arm's own wait and by the question
    /// `Lingering` asks of the work kept past its deadline alike, as a device that is that slow
    /// answers.
    WriteWait,
    /// The wait for the hardware's encode of a picture: NVENC's lock of its bitstream buffer, and
    /// VA-API's sync of its coded buffer. The encode is answered done only once the delay has
    /// passed since the wait began, by the arm's own wait and to the work kept past its deadline
    /// alike.
    EncodeWait,
    /// Before a decoder session emits a picture's answer (`Demt`, a tile's `TDem`): the session's
    /// thread waits the delay out, as a slow host thread would.
    Answer,
    /// Before a session lets go of lent surfaces (`rels`): the thread that lets go waits the
    /// delay out.
    Rels,
}

impl Point {
    /// Every point, in their order.
    pub const ALL: [Point; 5] = [
        Point::DecodeWait,
        Point::WriteWait,
        Point::EncodeWait,
        Point::Answer,
        Point::Rels,
    ];

    /// Its name in a schedule's text.
    pub fn name(self) -> &'static str {
        match self {
            Point::DecodeWait => "decode-wait",
            Point::WriteWait => "write-wait",
            Point::EncodeWait => "encode-wait",
            Point::Answer => "answer",
            Point::Rels => "rels",
        }
    }
}

/// The hooks of a build with no tests: nothing.
#[cfg(not(any(test, feature = "testkit")))]
mod off {
    use super::Point;

    /// No delay.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Delay;

    const _: () = assert!(size_of::<Delay>() == 0);

    impl Delay {
        /// No delay.
        #[inline(always)]
        pub const fn none() -> Delay {
            Delay
        }

        /// Never.
        #[inline(always)]
        pub fn holds(&self) -> bool {
            false
        }

        /// Returns at once.
        #[inline(always)]
        pub fn wait(&self) {}
    }

    /// No delay.
    #[inline(always)]
    pub fn at(_point: Point) -> Delay {
        Delay
    }
}

/// The hooks of tests and the `testkit` feature (module doc).
#[cfg(any(test, feature = "testkit"))]
mod on {
    use std::collections::BTreeMap;
    use std::fmt;
    use std::sync::Arc;
    use std::time::Duration;

    use super::Point;
    use crate::core::runtime::{Bell, MonoTime, Runtime};
    use crate::core::sync::{Mutex, MutexGuard};

    /// The delays a test puts in force: by point, and by call of it, counted from 0 since the
    /// schedule was installed. A call it names no delay for has none.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Schedule {
        delays: BTreeMap<(Point, u32), Duration>,
        seed: Option<u64>,
    }

    impl Schedule {
        /// No delay at all.
        pub fn new() -> Self {
            Self::default()
        }

        /// This one, with `delay` at call `call` of `point`.
        pub fn with(mut self, point: Point, call: u32, delay: Duration) -> Self {
            self.delays.insert((point, call), delay);
            self
        }

        /// The schedule of `seed`: for each of the first `calls` calls of `point`, one of `menu`,
        /// drawn by a SplitMix64 sequence of the seed's. A pure function of its arguments: a seed
        /// replays the same delays at the same calls.
        pub fn seeded(seed: u64, point: Point, calls: u32, menu: &[Duration]) -> Self {
            let mut state = seed;
            let mut schedule = Self {
                delays: BTreeMap::new(),
                seed: Some(seed),
            };
            let count = u64::try_from(menu.len()).unwrap_or(0);
            for call in 0..calls {
                let drawn = split_mix(&mut state);
                let delay = drawn
                    .checked_rem(count)
                    .and_then(|at| usize::try_from(at).ok())
                    .and_then(|at| menu.get(at))
                    .copied()
                    .unwrap_or_default();
                if !delay.is_zero() {
                    schedule.delays.insert((point, call), delay);
                }
            }
            schedule
        }

        /// The seed it was drawn from, where it was.
        pub fn seed(&self) -> Option<u64> {
            self.seed
        }

        /// The delay at call `call` of `point`.
        pub fn delay(&self, point: Point, call: u32) -> Duration {
            self.delays.get(&(point, call)).copied().unwrap_or_default()
        }
    }

    /// SplitMix64's next value of `state`.
    fn split_mix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    impl fmt::Display for Schedule {
        /// Its seed, where it has one, then each delay as `point#call delay`.
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            if let Some(seed) = self.seed {
                write!(f, "seed {seed}: ")?;
            }
            if self.delays.is_empty() {
                return write!(f, "no delay");
            }
            let mut first = true;
            for ((point, call), delay) in &self.delays {
                if !first {
                    write!(f, ", ")?;
                }
                first = false;
                write!(f, "{}#{call} {delay:?}", point.name())?;
            }
            Ok(())
        }
    }

    /// One point reached while a schedule was in force: its call, when on the schedule's clock,
    /// and the delay the schedule gave it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Hit {
        /// The point.
        pub point: Point,
        /// Its call, from 0.
        pub call: u32,
        /// When it was reached.
        pub at: MonoTime,
        /// The delay it was given.
        pub delay: Duration,
    }

    impl Hit {
        /// When its delay ends: for [`Point::WriteWait`], the earliest the device's work is done.
        pub fn until(&self) -> MonoTime {
            self.at.saturating_add(self.delay)
        }
    }

    /// The schedule in force, its clock, the calls of each point so far and the points reached.
    struct State {
        schedule: Option<Schedule>,
        runtime: Option<Arc<dyn Runtime>>,
        calls: BTreeMap<Point, u32>,
        hits: Vec<Hit>,
    }

    static STATE: Mutex<State> = Mutex::new(State {
        schedule: None,
        runtime: None,
        calls: BTreeMap::new(),
        hits: Vec::new(),
    });

    /// Held by the schedule in force, so that a second waits for the first's end.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    /// A schedule in force ([`install`]) until it drops.
    pub struct Installed {
        _one: MutexGuard<'static, ()>,
    }

    /// Puts `schedule` in force for the process on `runtime`'s clock, its calls counted from 0,
    /// until the guard drops; one installed meanwhile waits for it.
    pub fn install(schedule: Schedule, runtime: Arc<dyn Runtime>) -> Installed {
        let one = ONE_AT_A_TIME.lock();
        let mut state = STATE.lock();
        state.schedule = Some(schedule);
        state.runtime = Some(runtime);
        state.calls.clear();
        state.hits.clear();
        Installed { _one: one }
    }

    impl Installed {
        /// Gives the next call of `point` from now on `delay`, whatever its number. A test that
        /// sends its frames one after another calls it right before the one it means, so that no
        /// wait of a check at the session's start takes the frame's place.
        pub fn delay_next(&self, point: Point, delay: Duration) {
            let mut state = STATE.lock();
            let call = state.calls.get(&point).copied().unwrap_or(0);
            if let Some(schedule) = &mut state.schedule {
                schedule.delays.insert((point, call), delay);
            }
        }

        /// The points reached so far, in their order.
        pub fn hits(&self) -> Vec<Hit> {
            STATE.lock().hits.clone()
        }
    }

    impl Drop for Installed {
        fn drop(&mut self) {
            let mut state = STATE.lock();
            state.schedule = None;
            state.runtime = None;
            state.calls.clear();
            state.hits.clear();
        }
    }

    /// The installed schedule's clock, where one is in force.
    fn clock() -> Option<Arc<dyn Runtime>> {
        STATE.lock().runtime.clone()
    }

    /// A delay at a point ([`at`]): until a time on the installed schedule's clock, or none.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Delay {
        until: Option<MonoTime>,
    }

    impl Delay {
        /// No delay.
        pub const fn none() -> Delay {
            Delay { until: None }
        }

        /// Whether the delay has not passed yet on the installed schedule's clock: false with
        /// none, or with no schedule in force.
        pub fn holds(&self) -> bool {
            let Some(until) = self.until else {
                return false;
            };
            clock().is_some_and(|clock| clock.now() < until)
        }

        /// Waits until the delay has passed on the installed schedule's clock.
        pub fn wait(&self) {
            let (Some(until), Some(clock)) = (self.until, clock()) else {
                return;
            };
            Bell::new().wait_until(&*clock, until, || None::<()>);
        }
    }

    /// The delay the schedule in force gives this call of `point`, the call recorded; none
    /// where no schedule is in force.
    #[inline(never)]
    pub fn at(point: Point) -> Delay {
        let mut state = STATE.lock();
        let (Some(schedule), Some(clock)) = (&state.schedule, &state.runtime) else {
            return Delay::none();
        };
        let call = state.calls.get(&point).copied().unwrap_or(0);
        let delay = schedule.delay(point, call);
        let now = clock.now();
        state.calls.insert(point, call.saturating_add(1));
        state.hits.push(Hit {
            point,
            call,
            at: now,
            delay,
        });
        Delay {
            until: (!delay.is_zero()).then(|| now.saturating_add(delay)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;
    use crate::core::runtime::virtual_time::VirtualRuntime;
    use crate::core::runtime::{Runtime, StdRuntime};

    const MENU: [Duration; 3] = [
        Duration::ZERO,
        Duration::from_millis(3),
        Duration::from_secs(6),
    ];

    /// A seed's schedule is a pure function of it: drawn again, the same; another seed's
    /// differs; and it names only delays of its menu.
    #[test]
    fn a_seed_draws_the_same_schedule_each_time() {
        let a = Schedule::seeded(7, Point::WriteWait, 64, &MENU);
        assert_eq!(a, Schedule::seeded(7, Point::WriteWait, 64, &MENU));
        assert_ne!(a, Schedule::seeded(8, Point::WriteWait, 64, &MENU));
        assert_eq!(a.seed(), Some(7));
        for call in 0..64 {
            assert!(MENU.contains(&a.delay(Point::WriteWait, call)));
            assert_eq!(a.delay(Point::Answer, call), Duration::ZERO);
        }
        assert!(a.to_string().starts_with("seed 7: "), "{a}");
    }

    /// With no schedule in force a point has no delay; with one, each call gets its own, on the
    /// schedule's clock, counted per point, and recorded.
    #[test]
    fn a_point_takes_its_calls_delay_on_the_schedules_clock() {
        assert_eq!(at(Point::Rels), Delay::none());
        let clock = Arc::new(VirtualRuntime::default());
        let schedule = Schedule::new().with(Point::WriteWait, 1, Duration::from_secs(6));
        let installed = install(schedule, Arc::clone(&clock) as Arc<dyn Runtime>);
        assert!(!at(Point::WriteWait).holds(), "call 0 has none");
        let answer = at(Point::Answer);
        let held = at(Point::WriteWait);
        assert!(!answer.holds());
        assert!(held.holds());
        clock.advance(Duration::from_secs(5));
        assert!(held.holds());
        clock.advance(Duration::from_secs(1));
        assert!(!held.holds(), "passed at its end");
        let hits = installed.hits();
        let calls: Vec<_> = hits.iter().map(|h| (h.point, h.call)).collect();
        assert_eq!(
            calls,
            [
                (Point::WriteWait, 0),
                (Point::Answer, 0),
                (Point::WriteWait, 1)
            ]
        );
        assert_eq!(hits[2].until().as_nanos(), 6_000_000_000);
        drop(installed);
        assert!(!held.holds(), "no clock once the schedule goes");
        assert_eq!(at(Point::WriteWait), Delay::none());
    }

    /// A delay given to the next call is that call's however many came before it, and no other's.
    #[test]
    fn a_delay_of_the_next_call_counts_none_of_those_before_it() {
        for before in 0..3 {
            let clock = Arc::new(VirtualRuntime::default());
            let installed = install(Schedule::new(), clock);
            for _ in 0..before {
                assert!(!at(Point::EncodeWait).holds());
            }
            installed.delay_next(Point::EncodeWait, Duration::from_secs(6));
            assert!(!at(Point::Rels).holds(), "another point's");
            assert!(at(Point::EncodeWait).holds(), "after {before} calls");
            assert!(!at(Point::EncodeWait).holds(), "the one after it");
        }
    }

    /// A wait at a point ends once its delay has passed on the schedule's clock: on virtual
    /// time, only once the clock passes it.
    #[test]
    fn a_wait_ends_once_its_delay_has_passed() {
        let clock = Arc::new(VirtualRuntime::default());
        let schedule = Schedule::new().with(Point::Answer, 0, Duration::from_secs(6));
        let _installed = install(schedule, Arc::clone(&clock) as Arc<dyn Runtime>);
        let delay = at(Point::Answer);
        let waited = StdRuntime::thread("delay-waiter", move || delay.wait()).unwrap();
        // It looked at the clock twice: it found its delay not passed, and waits on.
        assert!(clock.wait_for_looks(2, Duration::from_secs(10), || waited.is_finished()));
        assert!(!waited.is_finished(), "ended before its delay");
        clock.advance(Duration::from_secs(6));
        waited.join().unwrap();
    }
}
