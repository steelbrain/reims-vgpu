//! The context's life with a made-up GPU: when it is opened and let go, and what a lease taken at
//! each point of it sees.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;

use super::*;
use crate::core::runtime::StdRuntime;

/// How long the tests' contexts linger, but where one says otherwise.
const SHORT: Duration = Duration::from_millis(20);

/// What a test's contexts did.
#[derive(Default)]
struct Host {
    /// Contexts open now, and every one ever opened.
    open: AtomicUsize,
    opened: AtomicUsize,
    /// Whether the next opens fail.
    refuse: AtomicBool,
    /// Opens tried.
    tried: AtomicUsize,
    /// How many of the open ones are stuck.
    stuck: AtomicUsize,
}

/// A made-up open GPU, which says as it is opened or dropped beside another.
struct Fake {
    host: Arc<Host>,
    stuck: AtomicBool,
}

impl Fake {
    fn open(host: &Arc<Host>) -> Result<Self, Error> {
        host.tried.fetch_add(1, Ordering::SeqCst);
        if host.refuse.load(Ordering::SeqCst) {
            return Err(Error::NoDevice("made up".to_owned()));
        }
        let before = host.open.fetch_add(1, Ordering::SeqCst);
        let stuck = host.stuck.load(Ordering::SeqCst);
        assert_eq!(
            before, stuck,
            "a context opened before the last one was let go"
        );
        host.opened.fetch_add(1, Ordering::SeqCst);
        Ok(Self {
            host: Arc::clone(host),
            stuck: AtomicBool::new(false),
        })
    }

    /// Its GPU's work runs past its deadline, or, where not `now`, has ended after all.
    fn gets_stuck(&self, now: bool) {
        assert_ne!(self.stuck.swap(now, Ordering::SeqCst), now);
        if now {
            self.host.stuck.fetch_add(1, Ordering::SeqCst);
        } else {
            self.host.stuck.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn is_stuck(&self) -> bool {
        self.stuck.load(Ordering::SeqCst)
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.host.open.fetch_sub(1, Ordering::SeqCst);
    }
}

/// An on-demand GPU of `host`'s, open, that lingers `linger`.
fn on_demand(
    host: &Arc<Host>,
    linger: Duration,
    before_let_go: impl Fn(&Arc<Fake>) + Send + Sync + 'static,
) -> OnDemand<Fake> {
    let first = Arc::new(Fake::open(host).expect("the first open"));
    let opens = Arc::clone(host);
    OnDemand::of(
        Some(first),
        &StdRuntime::shared(),
        linger,
        (Box::new(move || Fake::open(&opens)), Fake::is_stuck),
        Box::new(before_let_go),
        Arc::default(),
    )
}

fn eventually(done: impl Fn() -> bool) -> bool {
    for _ in 0..5000 {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    done()
}

/// The context the owner handed over goes once it has been idle for its time, is opened again for
/// a lease, stays while a lease is held past that time, and goes after the last one.
#[test]
fn a_context_is_open_while_leased_and_goes_after_the_last_lease() {
    let host = Arc::new(Host::default());
    let gpu = on_demand(&host, SHORT, |_| {});
    let open = || host.open.load(Ordering::SeqCst);
    assert!(eventually(|| open() == 0 && !gpu.is_open()), "idle, let go");
    let (first, second) = (gpu.lease(), gpu.lease());
    first.gpu().expect("opened again");
    drop(first);
    std::thread::sleep(SHORT * 3);
    assert_eq!(open(), 1, "a lease is held");
    drop(second);
    assert!(eventually(|| open() == 0), "let go after the last lease");
    assert_eq!(host.opened.load(Ordering::SeqCst), 2);
}

/// A stuck context is its holders' alone: the same lease's next use, and another's, have one opened
/// beside it, and what it held goes as its last holder does. Past [`MOST_STUCK`] of them an open
/// fails at once, which is told once, and one whose work ended after all makes room for another.
#[test]
fn another_context_takes_a_stuck_ones_place() {
    let host = Arc::new(Host::default());
    let gpu = on_demand(&host, SHORT, |_| {});
    let told = Arc::new(AtomicUsize::new(0));
    let telling = Arc::clone(&told);
    gpu.on_no_more(move || {
        telling.fetch_add(1, Ordering::SeqCst);
    });
    let told = || told.load(Ordering::SeqCst);
    let lease = gpu.lease();
    let first = lease.gpu().expect("open");
    assert_eq!(gpu.shared.stuck_now(), 0);
    first.gets_stuck(true);
    let second = lease.gpu().expect("another beside it");
    assert!(!Arc::ptr_eq(&first, &second));
    let other = gpu.lease();
    assert!(Arc::ptr_eq(&other.gpu().expect("open"), &second));
    assert_eq!((gpu.shared.stuck_now(), told()), (1, 0));
    second.gets_stuck(true);
    let tried = host.tried.load(Ordering::SeqCst);
    for lease in [&lease, &other, &gpu.lease()] {
        let refused = lease.gpu();
        assert!(matches!(refused.err(), Some(Error::Stalled(_))));
    }
    assert_eq!(host.tried.load(Ordering::SeqCst), tried, "opened a third");
    assert_eq!(told(), 1, "no one is told that none is opened");
    first.gets_stuck(false);
    drop(first);
    let third = other.gpu().expect("another, the first's work done");
    assert!(!third.is_stuck());
    assert_eq!(host.open.load(Ordering::SeqCst), 2, "the second and third");
    drop((third, lease, other));
    let stuck_alone = || host.open.load(Ordering::SeqCst) == 1 && !gpu.is_open();
    assert!(eventually(stuck_alone), "the idle one goes");
    drop(second);
    assert_eq!(host.open.load(Ordering::SeqCst), 0);
}

/// A context none was handed over for is opened for its first lease.
#[test]
fn a_context_that_was_never_open_is_opened_for_its_first_lease() {
    let host = Arc::new(Host::default());
    let opens = Arc::clone(&host);
    let gpu: OnDemand<Fake> = OnDemand::of(
        None,
        &StdRuntime::shared(),
        SHORT,
        (Box::new(move || Fake::open(&opens)), Fake::is_stuck),
        Box::new(|_| {}),
        Arc::default(),
    );
    assert!(!gpu.is_open());
    assert_eq!(host.tried.load(Ordering::SeqCst), 0);
    let lease = gpu.lease();
    lease.gpu().expect("opened");
    drop(lease);
    let gone = || host.open.load(Ordering::SeqCst) == 0;
    assert!(eventually(gone), "let go after the last lease");
}

/// A lease alone has the context opened, before anything asks for the GPU: the wait for the open
/// falls into the time a session takes to its first picture. The lease says that it is opening,
/// and what it gives to wait by returns as it is open; one whose open failed says no more that it
/// is opening, and one that nothing opens has it opened by that wait.
#[test]
fn a_lease_starts_the_open_and_says_until_when() {
    let host = Arc::new(Host::default());
    let gpu = on_demand(&host, SHORT, |_| {});
    assert!(eventually(|| !gpu.is_open()));
    let lease = gpu.lease();
    assert!(eventually(|| host.open.load(Ordering::SeqCst) == 1));
    lease.wait_until_open();
    assert!(!lease.is_opening());
    drop(lease);
    assert!(eventually(|| !gpu.is_open()));
    host.refuse.store(true, Ordering::SeqCst);
    let lease = gpu.lease();
    lease.wait_until_open();
    assert!(!lease.is_opening(), "it failed");
    assert!(lease.gpu().is_err());
    assert!(lease.is_opening(), "the next use opens it");
    host.refuse.store(false, Ordering::SeqCst);
    lease.wait_until_open();
    assert!(!lease.is_opening() && lease.gpu().is_ok());
}

/// An open that fails fails the call that waited for it, with its reason, and the next call has it
/// tried again: a session that starts after a failure is not told of it.
#[test]
fn a_failed_open_fails_one_call_and_the_next_tries_again() {
    let host = Arc::new(Host::default());
    let gpu = on_demand(&host, SHORT, |_| {});
    assert!(eventually(|| !gpu.is_open()));
    host.refuse.store(true, Ordering::SeqCst);
    let lease = gpu.lease();
    let refused = lease.gpu().err();
    assert_eq!(refused, Some(Error::NoDevice("made up".to_owned())));
    assert!(lease.gpu().is_err(), "tried again, and refused again");
    assert_eq!(host.tried.load(Ordering::SeqCst), 3);
    host.refuse.store(false, Ordering::SeqCst);
    assert!(lease.gpu().is_ok(), "the same session's next picture");
    drop(lease);
    assert!(eventually(|| !gpu.is_open()));
    host.refuse.store(true, Ordering::SeqCst);
    let failed = gpu.lease();
    assert!(eventually(|| host.tried.load(Ordering::SeqCst) == 5));
    drop(failed);
    host.refuse.store(false, Ordering::SeqCst);
    assert!(gpu.lease().gpu().is_ok(), "the next session's start");
}

/// A lease taken while the context is being let go waits until it is gone, and has a new one
/// opened: what the old one held is let go before.
#[test]
fn a_lease_taken_as_the_context_goes_has_it_opened_after() {
    let host = Arc::new(Host::default());
    let (letting_go, in_it) = mpsc::channel();
    let (go_on, may_go_on) = mpsc::channel();
    let may_go_on = Mutex::new(may_go_on);
    let gpu = on_demand(&host, SHORT, move |_| {
        let _ = letting_go.send(());
        let _ = may_go_on.lock().recv();
    });
    in_it.recv().expect("let go once idle");
    let lease = gpu.lease();
    let waits = Arc::clone(&lease);
    let (got, answer) = mpsc::channel();
    StdRuntime::thread("waits", move || {
        let _ = got.send(waits.gpu().is_ok());
    })
    .expect("a thread");
    assert!(answer.recv_timeout(SHORT * 3).is_err(), "it waits");
    assert_eq!(host.opened.load(Ordering::SeqCst), 1);
    go_on.send(()).expect("the thread lets go");
    assert_eq!(answer.recv_timeout(Duration::from_secs(5)), Ok(true));
    assert_eq!(host.opened.load(Ordering::SeqCst), 2);
    drop(go_on);
    drop(lease);
}

/// Sessions that start and end while the wait for an idle context runs out: each has an open GPU
/// for as long as it holds its lease, no context is opened before the last one is gone, and the
/// last one goes. Every fiftieth round the sessions let it go together, so it is opened again at
/// least that often however busy the host is.
#[test]
fn sessions_that_start_as_the_wait_runs_out_have_an_open_gpu() {
    let host = Arc::new(Host::default());
    let linger = Duration::from_micros(200);
    let gpu = Arc::new(on_demand(&host, linger, |gpu| {
        assert_eq!(Arc::strong_count(gpu), 1, "let go while a session holds it");
    }));
    let meet = Arc::new(std::sync::Barrier::new(4));
    let sessions: Vec<_> = (0..4_u64)
        .map(|n| {
            let gpu = Arc::clone(&gpu);
            let host = Arc::clone(&host);
            let meet = Arc::clone(&meet);
            StdRuntime::thread("sessions", move || {
                for round in 0..500_u64 {
                    if round % 50 == 0 {
                        meet.wait();
                        assert!(eventually(|| !gpu.is_open()), "none holds it");
                        meet.wait();
                    }
                    let lease = gpu.lease();
                    if round % 3 != 0 {
                        let open = lease.gpu().expect("an open GPU");
                        assert_eq!(host.open.load(Ordering::SeqCst), 1);
                        drop(open);
                        assert_eq!(host.open.load(Ordering::SeqCst), 1, "still leased");
                    }
                    drop(lease);
                    // Around the time the context lingers, a little on either side.
                    std::thread::sleep(Duration::from_micros(100 + 37 * ((round + n) % 8)));
                }
            })
            .expect("a thread")
        })
        .collect();
    for session in sessions {
        session.join().expect("a session");
    }
    assert!(eventually(|| !gpu.is_open()), "the last one goes");
    assert_eq!(host.open.load(Ordering::SeqCst), 0);
    let opened = host.opened.load(Ordering::SeqCst);
    assert!(opened >= 10, "the wait ran out between sessions: {opened}");
}

/// The owner's drop lets an idle context go at once, and one a session holds as its lease drops.
#[test]
fn a_context_goes_with_its_owner_or_with_the_last_lease_after_it() {
    let host = Arc::new(Host::default());
    let hour = Duration::from_secs(3600);
    drop(on_demand(&host, hour, |_| {}));
    assert_eq!(host.open.load(Ordering::SeqCst), 0, "idle");
    let gpu = on_demand(&host, hour, |_| {});
    let lease = gpu.lease();
    assert!(lease.has_owner());
    drop(gpu);
    assert!(!lease.has_owner());
    assert!(lease.gpu().is_ok(), "held by a session");
    drop(lease);
    assert_eq!(host.open.load(Ordering::SeqCst), 0, "its last lease");
}

/// A runtime whose exit began: it gives no step.
struct Exiting;

impl Runtime for Exiting {
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        StdRuntime.spawn(name, body)
    }

    fn now(&self) -> MonoTime {
        StdRuntime.now()
    }

    fn wait_until(
        &self,
        cv: &crate::core::sync::Condvar,
        rings: &mut crate::core::sync::MutexGuard<'_, crate::core::runtime::Rings>,
        deadline: MonoTime,
    ) -> crate::core::runtime::TimedOut {
        StdRuntime.wait_until(cv, rings, deadline)
    }

    fn sleep_until(&self, deadline: MonoTime) {
        StdRuntime.sleep_until(deadline);
    }

    fn exit_step_at(
        &self,
        _site: &'static std::panic::Location<'static>,
    ) -> Option<crate::core::runtime::ExitStep> {
        None
    }
}

/// How many times [`optional_work`] ran its work on `lease`, asked to run it four times, each run
/// answering `more`.
fn runs(lease: &Weak<Lease<Fake>>, more: bool) -> usize {
    let mut runs = 0;
    optional_work(&StdRuntime, lease, 4, |n, _| {
        assert_eq!(n, runs);
        runs += 1;
        more
    });
    runs
}

/// Work no session waits for runs as often as it is asked to, or until it answers that no more is
/// wanted, and not at all once the session went or the GPU's owner did.
#[test]
fn optional_work_ends_with_the_session_and_with_the_owner() {
    let host = Arc::new(Host::default());
    let gpu = on_demand(&host, Duration::from_secs(3600), |_| {});
    let lease = gpu.lease();
    assert_eq!(runs(&Arc::downgrade(&lease), true), 4);
    assert_eq!(runs(&Arc::downgrade(&lease), false), 1);
    let session = Arc::downgrade(&lease);
    drop(lease);
    assert_eq!(runs(&session, true), 0, "the session went");
    let lease = gpu.lease();
    drop(gpu);
    assert_eq!(runs(&Arc::downgrade(&lease), true), 0, "the owner went");
    drop(lease);
    assert_eq!(host.open.load(Ordering::SeqCst), 0);
}

/// Once the process's exit began, the thread of such work parks before it runs any.
#[test]
fn optional_work_makes_no_call_once_the_exit_began() {
    let host = Arc::new(Host::default());
    let gpu = on_demand(&host, Duration::from_secs(3600), |_| {});
    let lease = gpu.lease();
    let session = Arc::downgrade(&lease);
    let (ran, runs) = mpsc::channel();
    // Parked for good: the test's process ends beside it, as a host's does.
    let started = StdRuntime.spawn(
        "test-optional-work",
        Box::new(move || {
            optional_work(&Exiting, &session, 4, |_, _| ran.send(()).is_ok());
        }),
    );
    assert!(started.is_ok());
    assert_eq!(
        runs.recv_timeout(Duration::from_millis(200)),
        Err(mpsc::RecvTimeoutError::Timeout),
        "neither run nor returned"
    );
}

/// A session that ends while such work runs leaves the context open until that run is over and no
/// longer: no other run starts, and what the run left on the GPU goes with the context.
#[test]
fn a_context_goes_after_the_run_its_session_ended_in_with_what_it_left() {
    let host = Arc::new(Host::default());
    let pool: Arc<Mutex<Vec<Arc<Fake>>>> = Arc::default();
    let emptied = Arc::clone(&pool);
    let gpu = on_demand(&host, SHORT, move |_| emptied.lock().clear());
    let lease = gpu.lease();
    lease.gpu().expect("open");
    let session = Arc::downgrade(&lease);
    let mut session_lease = Some(lease);
    let mut runs = 0;
    optional_work(&StdRuntime, &session, 4, |_, made_on| {
        session_lease = None;
        std::thread::sleep(SHORT * 3);
        assert_eq!(host.open.load(Ordering::SeqCst), 1, "open for the run");
        pool.lock().push(Arc::clone(made_on));
        runs += 1;
        true
    });
    assert_eq!(runs, 1);
    assert!(
        eventually(|| host.open.load(Ordering::SeqCst) == 0),
        "let go"
    );
    assert!(pool.lock().is_empty());
}
