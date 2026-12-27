//! Each rule of a trial (the module's docs), with a stand-in for its process and a clock the tests
//! move.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use reims_vgpu_video::core::runtime::{Rings, StdRuntime, TimedOut};
use reims_vgpu_video::core::sync::{Condvar, MutexGuard};

use super::*;

/// std's threads, and a clock that moves as a test moves it. It knows of each thread it started
/// what it waits for, so that a test asks what came of a time that passed once every thread has
/// seen it ([`Moved::settled`]).
#[derive(Default)]
struct Moved {
    now: AtomicU64,
    /// The threads started and not ended, by their number: how many times each looked at the clock
    /// in a wait, and what it waited for the last time.
    threads: Arc<Mutex<BTreeMap<usize, (u64, MonoTime)>>>,
}

thread_local! {
    /// The number of this thread among its clock's.
    static NUMBER: Cell<Option<usize>> = const { Cell::new(None) };
}

impl Moved {
    fn pass(&self, time: Duration) {
        let nanos = u64::try_from(time.as_nanos()).unwrap();
        self.now.fetch_add(nanos, Ordering::SeqCst);
    }

    /// Waits until every thread has ended or waits for a time still to come, having asked what it
    /// waits for since this was called: its second look from now on comes after such an ask.
    fn settled(&self) {
        let before = self.threads.lock().clone();
        let start = StdRuntime.now();
        while !self.threads.lock().iter().all(|(number, &(looks, until))| {
            let seen = before.get(number).map_or(0, |&(looks, _)| looks);
            looks >= seen + 2 && until > self.now()
        }) {
            let waited = StdRuntime.elapsed_since(start);
            assert!(
                waited < Duration::from_secs(60),
                "a thread neither waits nor ends"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Takes a thread off its clock's as it ends, by a panic too.
struct Ended(Arc<Mutex<BTreeMap<usize, (u64, MonoTime)>>>, usize);

impl Drop for Ended {
    fn drop(&mut self) {
        self.0.lock().remove(&self.1);
    }
}

impl Runtime for Moved {
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        static NUMBERS: AtomicUsize = AtomicUsize::new(0);
        let number = NUMBERS.fetch_add(1, Ordering::SeqCst);
        let threads = Arc::clone(&self.threads);
        threads.lock().insert(number, (0, MonoTime::default()));
        StdRuntime.spawn(
            name,
            Box::new(move || {
                NUMBER.set(Some(number));
                let _ended = Ended(threads, number);
                body();
            }),
        )
    }

    fn now(&self) -> MonoTime {
        MonoTime::from_nanos(self.now.load(Ordering::SeqCst))
    }

    fn wait_until(
        &self,
        cv: &Condvar,
        rings: &mut MutexGuard<'_, Rings>,
        deadline: MonoTime,
    ) -> TimedOut {
        if let Some(number) = NUMBER.get()
            && let Some(thread) = self.threads.lock().get_mut(&number)
        {
            *thread = (thread.0 + 1, deadline);
        }
        if self.now() < deadline {
            let _ = cv.wait_for(rings, Duration::from_millis(1));
        }
        TimedOut(self.now() >= deadline)
    }

    fn sleep_until(&self, _deadline: MonoTime) {
        unreachable!("no trial sleeps")
    }
}

/// A directory of a test's own, removed with it.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rvg-trial-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }

    fn kept(&self) -> Kept {
        Kept::new(&self.0, "test", "1002:7550 32.0.1", "Mesa 26.3.2, trial 1")
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A trial whose process a test answers for.
struct Rig {
    clock: Arc<Moved>,
    work: Arc<AtomicU64>,
    losses: Arc<Losses>,
    rest: Arc<Rest>,
    /// How many processes were started, and who the last one answers.
    started: Arc<AtomicU32>,
    answer: Arc<Mutex<Option<Answered>>>,
    kept: Kept,
}

impl Rig {
    /// A run of the library on the PC of `dir`; its trial's process starts unless `refuses`.
    fn run(dir: &Dir, refuses: bool) -> Self {
        let clock = Arc::new(Moved::default());
        let work = Arc::new(AtomicU64::new(0));
        let losses = Arc::new(Losses::new(Some(&dir.0)));
        let started = Arc::new(AtomicU32::new(0));
        let answer = Arc::new(Mutex::new(None));
        let (kept, count, from) = (dir.kept(), Arc::clone(&work), dir.kept());
        let (starts, answers) = (Arc::clone(&started), Arc::clone(&answer));
        let start: Start = Box::new(move |answered| {
            // The marker is there before the process is.
            assert_eq!(from.state(), State::Unfinished);
            if refuses {
                return Err("no program".to_owned());
            }
            *answers.lock() = Some(answered);
            starts.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(()))
        });
        let runtime: Arc<dyn Runtime> = Arc::clone(&clock) as Arc<dyn Runtime>;
        let read = |said: &str| match said.strip_prefix("passed ") {
            Some(said) => Ok(said.to_owned()),
            None => Err(said.to_owned()),
        };
        let work_of = Box::new(move || count.load(Ordering::SeqCst));
        let rest = Rest::new(
            &runtime,
            "a trial",
            &dir.0,
            kept.clone(),
            &losses,
            work_of,
            read,
            start,
        )
        .unwrap();
        Self {
            clock,
            work,
            losses,
            rest,
            started,
            answer,
            kept,
        }
    }

    fn started(&self) -> u32 {
        self.started.load(Ordering::SeqCst)
    }

    /// `time` passes, and every thread has seen it.
    fn pass(&self, time: Duration) {
        self.clock.settled();
        self.clock.pass(time);
        self.clock.settled();
    }

    /// The displays sleep, and as long as it takes for a try passes.
    fn sleep_through(&self) {
        self.rest.asleep(true);
        self.pass(ASLEEP);
        self.pass(LOOK);
    }

    /// The process ends, having said `said`.
    fn say(&self, said: Result<&str, &str>) {
        let answered = self.answer.lock().take().expect("nothing was started");
        answered(said.map(str::to_owned).map_err(str::to_owned));
    }
}

/// It is tried once every display has slept long enough, once a run, and what it said is there for
/// the next.
#[test]
fn a_try_runs_once_its_guest_has_slept_and_counts_from_the_next_start() {
    let dir = Dir::new("sleeps");
    let run = Rig::run(&dir, false);
    assert_eq!(run.kept.state(), State::New);
    run.rest.asleep(true);
    run.pass(ASLEEP / 2);
    assert_eq!(run.started(), 0, "tried before its time");
    run.rest.asleep(false);
    run.pass(ASLEEP * 2);
    run.pass(LOOK);
    assert_eq!(run.started(), 0, "tried with a display awake");
    run.sleep_through();
    run.say(Ok("passed 4.0 ms\r\n"));
    assert_eq!(run.kept.state(), State::Passed("4.0 ms".into()));
    run.rest.asleep(false);
    run.sleep_through();
    assert_eq!(run.started(), 1, "tried again in one run");
}

/// A guest that works while its displays sleep is let work, and is tried once it is done.
#[test]
fn a_guest_at_work_with_its_displays_off_is_not_tried_on() {
    let dir = Dir::new("works");
    let run = Rig::run(&dir, false);
    run.rest.asleep(true);
    run.pass(ASLEEP);
    for _ in 0..3 {
        run.work.fetch_add(QUIET + 1, Ordering::SeqCst);
        run.pass(LOOK);
    }
    assert_eq!(run.started(), 0);
    run.work.fetch_add(QUIET, Ordering::SeqCst);
    run.pass(LOOK);
    assert_eq!(run.started(), 1);
}

/// No try runs beside another VM, and one runs once that VM has ended.
#[test]
fn a_try_waits_for_the_pcs_other_vms() {
    let dir = Dir::new("others");
    let other = Rig::run(&dir, false);
    let run = Rig::run(&dir, false);
    run.sleep_through();
    assert_eq!(run.started(), 0);
    drop(other);
    run.pass(LOOK);
    assert_eq!(run.started(), 1);
}

/// A process that crashed, ran out of time or said nothing, and one the VM or the PC went down
/// beside, leave a try that never finished: not repeated for that driver, whatever Mesa's version
/// and the trial.
#[test]
fn a_try_that_never_finished_is_never_repeated_for_its_driver() {
    let ends: [Option<Result<&str, &str>>; 4] = [
        Some(Err("crashed")),
        Some(Err("ran out of time")),
        Some(Ok(" ")),
        None,
    ];
    for end in ends {
        let dir = Dir::new("unfinished");
        let run = Rig::run(&dir, false);
        run.sleep_through();
        match end {
            Some(said) => run.say(said),
            None => assert_eq!(run.started(), 1),
        }
        assert_eq!(run.kept.state(), State::Unfinished, "{end:?}");
        let newer = Kept::new(&dir.0, "test", "1002:7550 32.0.1", "Mesa 27, trial 2");
        assert_eq!(newer.state(), State::Unfinished, "{end:?}");
        assert!(!newer.begin().unwrap(), "{end:?}");
        let driver = Kept::new(&dir.0, "test", "1002:7550 32.0.2", "Mesa 27, trial 2");
        assert_eq!(driver.state(), State::New, "{end:?}");
    }
}

/// A verdict is its driver's, Mesa's version's and its trial's: any other is tried anew, one that
/// failed too, and so is one let go.
#[test]
fn a_verdict_is_kept_by_driver_mesa_and_trial() {
    let dir = Dir::new("verdict");
    let of = |driver, trial| Kept::new(&dir.0, "test", driver, trial);
    let first = of("a 1", "Mesa 1, trial 1");
    for verdict in [Ok("4 ms".to_owned()), Err("wrong\npicture".to_owned())] {
        assert!(first.begin().unwrap());
        first.end(&verdict).unwrap();
        assert_eq!(
            of("a 1", "Mesa 1, trial 1").state(),
            match verdict {
                Ok(said) => State::Passed(said),
                Err(_) => State::Failed("wrong picture".into()),
            }
        );
        for (driver, trial) in [
            ("a 2", "Mesa 1, trial 1"),
            ("a 1", "Mesa 2, trial 1"),
            ("a 1", "Mesa 1, trial 2"),
        ] {
            assert_eq!(of(driver, trial).state(), State::New, "{driver}, {trial}");
        }
    }
    first.forget();
    assert_eq!(first.state(), State::New, "a verdict let go");
}

/// A run that follows one that lost its GPU device tries nothing, nor does one that lost its own;
/// the run after a good one tries again.
#[test]
fn nothing_is_tried_after_a_lost_device() {
    let dir = Dir::new("lost");
    let run = Rig::run(&dir, false);
    run.losses.lost();
    run.sleep_through();
    assert_eq!(run.started(), 0, "tried in the run that lost it");
    drop(run);
    let next = Rig::run(&dir, false);
    assert_eq!(
        next.rest.why_not(),
        Some("the last run lost its GPU device")
    );
    next.sleep_through();
    assert_eq!(next.started(), 0, "tried in the run after");
    drop(next);
    let good = Rig::run(&dir, false);
    good.sleep_through();
    assert_eq!(good.started(), 1);
}

/// A loss of the VM's device during the try, or soon after it, makes it one that never finished,
/// whatever it said; a later one is not laid to it.
#[test]
fn a_loss_beside_a_try_ends_its_driver() {
    let dir = Dir::new("loss-during");
    let run = Rig::run(&dir, false);
    run.sleep_through();
    assert_eq!(run.started(), 1);
    run.losses.lost();
    run.say(Ok("passed 4 ms"));
    assert_eq!(run.kept.state(), State::Unfinished);

    for (after, want) in [
        (AFTER / 2, State::Unfinished),
        (AFTER * 2, State::Passed("4 ms".into())),
    ] {
        let dir = Dir::new("loss-after");
        let run = Rig::run(&dir, false);
        run.sleep_through();
        run.say(Ok("passed 4 ms"));
        run.clock.pass(after);
        run.losses.lost();
        assert_eq!(run.kept.state(), want, "{after:?} after");
    }
}

/// Where no process starts nothing was asked of the driver, and the next run may.
#[test]
fn a_process_that_does_not_start_leaves_no_marker() {
    let dir = Dir::new("refused");
    let run = Rig::run(&dir, true);
    run.sleep_through();
    assert!(run.rest.state.lock().done);
    assert_eq!(run.kept.state(), State::New);
    assert_eq!(run.started(), 0);
}
