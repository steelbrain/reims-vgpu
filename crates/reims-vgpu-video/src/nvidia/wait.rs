//! The crate's waits on the GPU, each bounded (core's `device_wait`): a
//! picture's decode and its copy are asked after with the driver's
//! non-blocking question, and a call with no bounded form is made on a
//! thread of its own ([`Calls`]) and its answer waited for, until they are
//! done or [`DEVICE_WAIT`] has passed, and work past that is kept, with what
//! it may still write, until the GPU is done with it ([`keep`]).
//!
//! | wait | asked with | in place of |
//! |---|---|---|
//! | a picture's decode | `cuvidGetDecodeStatus` until it is no longer `cuvidDecodeStatus_InProgress` (`nvdec::decoder`) | `cuvidMapVideoFrame64`'s own wait |
//! | its map and copies | `cuStreamQuery` of the decoder's own stream, which the map's post-processing and the two `cuMemcpy2DAsync` run on | `cuMemcpy2D`, which returns once its copy is done |
//! | copies into pageable staging memory | the two `cuMemcpy2DAsync`, which return once copied into pageable memory, made on the decoder's call thread, then the stream | the same copies on the caller's thread |
//! | an encode | the waiting `nvEncLockBitstream`, made on the session's call thread, whose answer is waited for (`nvenc::locks`, which says why `doNotWait` does not serve) | the same lock on the caller's thread |
//!
//! On Windows a CUDA stream can also wake a picture after its copies.
//! A wake is only a reason to check cuStreamQuery. The query still
//! decides whether the frame can be unmapped and its memory handed back.
//!
//! A picture's waits share one deadline ([`Deadline`]), from the first of
//! them.
//!
//! What a decoder or an encoder does once a wait of its has
//! passed its deadline: that frame fails as a malfunction, and each later
//! call on it fails at once the same way ([`crate::nvidia::Error::Stalled`]), so
//! that the guest hears of each frame without a wait of its own; NVDEC's
//! and NVENC's handles are kept until the GPU is done with the work, and
//! destroyed then. A call on a call thread that has not returned is left
//! to return there: nothing it holds (the handle it runs on, the memory it
//! reads or writes) is used, unmapped, freed or destroyed until it has
//! ([`Unreturned`]), and the process's exit does not wait for it
//! ([`Calls::answer_by`]).
//!
//! The waits run on the clock of the runtime the backend was opened with,
//! the process's first ([`use_runtime`]), and the work kept is asked after
//! on a thread of its ([`Lingering::process`]).

use std::any::Any;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub(crate) use crate::core::device_wait::Unfinished;
use crate::core::device_wait::{self, DEVICE_WAIT, Lingering};
#[cfg(not(test))]
use crate::core::runtime::StdRuntime;
use crate::core::runtime::{
    Answer, Bell, GiveUp, MonoTime, Runtime, Unanswered, answer, park_for_good,
};
use crate::core::sync::Mutex;

/// The runtime the crate's waits run on: the first the backend was opened
/// with, else [`fallback`]'s.
static RUNTIME: OnceLock<Arc<dyn Runtime>> = OnceLock::new();

/// The runtime where no backend's opening made one: std's.
#[cfg(not(test))]
fn fallback() -> Arc<dyn Runtime> {
    StdRuntime::shared()
}

/// A test's runtime where it made none: the tests' gated one (`crate::vaapi::gated`), whose
/// gate closes as the process exits, before the exit-time destructors NVIDIA's libraries
/// registered as they loaded, as the host's does. Without it a call thread, or the sweep of work
/// kept past its deadline, called the driver beside them as a test's process exited, the class
/// of the exit abort the VA-API tests met on iHD (b52eea52f).
#[cfg(test)]
fn fallback() -> Arc<dyn Runtime> {
    Arc::new(crate::vaapi::gated::GatedRuntime)
}

/// Makes `runtime` the one the NVIDIA crate's threads and waits run on, decode's and encode's
/// alike, where none was made yet in the process: the backend's opening calls it, before the
/// first GPU it opens, so that an encoder made before any decoder runs on it too; an
/// [`super::AnnexBDecoder`] hands its own where nothing did before.
pub fn use_runtime(runtime: &Arc<dyn Runtime>) {
    RUNTIME.get_or_init(|| Arc::clone(runtime));
    // After the libraries loaded before it, as after each later ([`arm_exit`]).
    arm_exit();
}

/// Registers the runtime's exit gate's handler again ([`Runtime::arm_exit`]), after a driver's
/// library loaded or initialised (`super::dl::open`, `cuInit`), so that it runs before
/// what the library registered for the process's exit; nothing before the backend's opening
/// made the runtime, which arms it then ([`use_runtime`]). In a test the first library's load
/// makes it where the test handed none before: the gated [`fallback`].
pub(crate) fn arm_exit() {
    #[cfg(test)]
    runtime().arm_exit();
    #[cfg(not(test))]
    if let Some(runtime) = RUNTIME.get() {
        runtime.arm_exit();
    }
}

/// The runtime the crate's waits run on.
pub(crate) fn runtime() -> &'static Arc<dyn Runtime> {
    RUNTIME.get_or_init(fallback)
}

/// How long a frame's work is waited for: [`DEVICE_WAIT`], or what a test
/// of the hardware sets on its thread.
fn wait() -> Duration {
    #[cfg(test)]
    if let Some(wait) = tests::WAIT.get() {
        return wait;
    }
    DEVICE_WAIT
}

/// The deadline of work due now: [`wait`] from now.
pub(crate) fn deadline() -> MonoTime {
    runtime().deadline_in(wait())
}

/// One deadline that several waits share, [`wait`] from the first of them
/// to ask: a picture's, which its decode, map and copies wait until, so
/// that it lands within one deadline of the first wait for it. A clone
/// shares it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Deadline(Arc<OnceLock<MonoTime>>);

impl Deadline {
    /// The deadline: [`wait`] from the first time it was asked for.
    pub(crate) fn at(&self) -> MonoTime {
        *self.0.get_or_init(deadline)
    }
}

/// `check`'s answer, asked until it has one or `deadline` has passed (core's
/// `poll_until`): `None` past it.
pub(crate) fn poll<T>(deadline: MonoTime, check: impl FnMut() -> Option<T>) -> Option<T> {
    device_wait::poll_until(&**runtime(), deadline, check)
}

/// Keeps `work`, which `what` names, until the GPU is done with it.
pub(crate) fn keep(what: String, work: Box<dyn Unfinished>) {
    #[cfg(test)]
    tests::KEPT_EVER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Lingering::process(runtime()).keep(what, work);
}

/// A thread of a decoder's or an encoder's own that makes its driver calls
/// with no bounded form, one at a time, so that the caller waits for each
/// one's answer until its deadline ([`Calls::call`]): NVENC's locks
/// (`nvenc::locks`), and NVDEC's copies into pageable memory
/// (`nvdec::decoder`).
///
/// A call past its deadline goes on on the thread, which takes the next
/// order only once it has returned. Its caller keeps it, with what it
/// holds, until it has ([`Unreturned`]), and makes no call that would use
/// what it holds meanwhile. The thread ends once its [`Calls`] has dropped
/// and it has made the call it was given.
pub(crate) struct Calls {
    shared: Arc<CallsShared>,
}

struct CallsShared {
    next: Mutex<Next>,
    bell: Bell,
}

/// What the thread takes next.
#[derive(Default)]
struct Next {
    /// The next call: one at a time, since the caller waits for each
    /// answer, or keeps the call that passed its deadline, before it orders
    /// another. An order not yet taken is replaced by the next, and its
    /// answer is then that none is to come.
    call: Option<Box<dyn FnOnce() + Send>>,
    /// Whether the process's exit is not to wait for the call ordered last.
    unawaited: bool,
    /// What gives up the exit's wait for the call the thread is in.
    at: Option<GiveUp>,
    /// Set as the [`Calls`] drops.
    ending: bool,
}

impl Calls {
    /// Starts the thread, named `name`: `None` where no thread starts, and
    /// the caller then makes its calls on its own thread, with no bound, as
    /// the log says.
    pub(crate) fn start(name: &'static str) -> Option<Self> {
        let shared = Arc::new(CallsShared {
            next: Mutex::new(Next::default()),
            bell: Bell::new(),
        });
        let thread = Arc::clone(&shared);
        match runtime().spawn(name, Box::new(move || run_calls(&thread))) {
            Ok(()) => Some(Self { shared }),
            Err(error) => {
                log::warn!("no thread {name} starts, and its calls wait with no bound: {error}");
                None
            }
        }
    }

    /// Orders `call` made on the thread: its answer, which the caller waits
    /// for until the deadline ([`Self::answer_by`]).
    pub(crate) fn call<T: Send + 'static>(
        &self,
        call: impl FnOnce() -> T + Send + 'static,
    ) -> Answer<T> {
        self.order(call, false)
    }

    /// [`Self::call`] of what no one waits for, the process's exit neither: the end of work past
    /// its deadline, whose own calls may wait for the GPU as long.
    pub(crate) fn finish<T: Send + 'static>(
        &self,
        call: impl FnOnce() -> T + Send + 'static,
    ) -> Answer<T> {
        self.order(call, true)
    }

    fn order<T: Send + 'static>(
        &self,
        call: impl FnOnce() -> T + Send + 'static,
        unawaited: bool,
    ) -> Answer<T> {
        let (answerer, answer) = answer();
        {
            let mut next = self.shared.next.lock();
            next.call = Some(Box::new(move || answerer.give(call())));
            next.unawaited = unawaited;
        }
        self.shared.bell.ring();
        answer
    }

    /// The answer of the call ordered last, waited for until `deadline`: `Err` past it, and where
    /// none is to come. Past it the process's exit waits for the call no more: it may be one the
    /// driver never ends.
    pub(crate) fn answer_by<T>(
        &self,
        answer: &Answer<T>,
        deadline: MonoTime,
    ) -> Result<T, Unanswered> {
        let answered = answer_by(answer, deadline);
        if matches!(answered, Err(Unanswered::TimedOut)) {
            let given_up = {
                let mut next = self.shared.next.lock();
                next.unawaited = true;
                next.at.clone()
            };
            given_up.unwrap_or_default().now();
        }
        answered
    }
}

impl Drop for Calls {
    /// Ends the thread once it has made the call it was given.
    fn drop(&mut self) {
        self.shared.next.lock().ending = true;
        self.shared.bell.ring();
    }
}

fn run_calls(shared: &CallsShared) {
    loop {
        let call = shared.bell.wait(&**runtime(), || {
            let mut next = shared.next.lock();
            match next.call.take() {
                Some(call) => Some(Some(call)),
                None if next.ending => Some(None),
                None => None,
            }
        });
        match call {
            Some(Some(call)) => {
                let Some(step) = runtime().exit_step() else {
                    park_for_good()
                };
                let give_up = step.give_up();
                let unawaited = {
                    let mut next = shared.next.lock();
                    next.at = Some(give_up.clone());
                    next.unawaited
                };
                if unawaited {
                    give_up.now();
                }
                call();
                shared.next.lock().at = None;
            }
            Some(None) | None => return,
        }
    }
}

/// `answer`'s answer, waited for until `deadline`: `Err` past it, and where
/// none is to come.
fn answer_by<T>(answer: &Answer<T>, deadline: MonoTime) -> Result<T, Unanswered> {
    answer.wait_until(&**runtime(), deadline)
}

/// Whether the call `answer` answers has returned, or will never be made:
/// asked without waiting.
pub(crate) fn returned<T>(answer: &Answer<T>) -> bool {
    !matches!(
        answer_by(answer, MonoTime::from_nanos(0)),
        Err(Unanswered::TimedOut)
    )
}

/// A call made on a [`Calls`] thread that had not returned by its deadline,
/// and what it holds: kept ([`keep`]) until it has returned, then dropped,
/// which lets all of it go.
pub(crate) struct Unreturned<T> {
    answer: Answer<T>,
    /// What the call holds, dropped once it has returned.
    _holds: Vec<Box<dyn Any + Send>>,
}

impl<T> Unreturned<T> {
    /// The call `answer` answers, holding `holds` until it returns.
    pub(crate) fn new(answer: Answer<T>, holds: Vec<Box<dyn Any + Send>>) -> Self {
        Self {
            answer,
            _holds: holds,
        }
    }
}

impl<T: Send> Unfinished for Unreturned<T> {
    fn finished(&mut self) -> bool {
        returned(&self.answer)
    }
}

/// How many works are kept now, process-wide.
#[cfg(test)]
pub(crate) fn kept() -> usize {
    Lingering::process(runtime()).count()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    thread_local! {
        /// A wait a test of the hardware sets in place of
        /// [`super::DEVICE_WAIT`] for the waits on its thread, so that work
        /// in flight passes its deadline.
        pub(crate) static WAIT: Cell<Option<Duration>> = const { Cell::new(None) };
    }

    /// How many works were kept, process-wide, ever.
    pub(crate) static KEPT_EVER: AtomicUsize = AtomicUsize::new(0);

    /// Whether `ready` holds within 5 s, asked every millisecond.
    pub(crate) fn within_5_s(mut ready: impl FnMut() -> bool) -> bool {
        for _ in 0..5000 {
            if ready() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        ready()
    }

    /// A call that returns `value` once the test sends on the first channel
    /// this gives, as a driver's call returns once the GPU is done, and says
    /// on the second as it begins, so that a test knows the call thread is in
    /// it ([`in_the_call`]), where a real sleep only hopes it is.
    fn held<T: Send + 'static>(
        value: T,
    ) -> (
        mpsc::Sender<()>,
        mpsc::Receiver<()>,
        impl FnOnce() -> T + Send,
    ) {
        let (release, released) = mpsc::channel::<()>();
        let (begun, inside) = mpsc::channel::<()>();
        (release, inside, move || {
            let _ = begun.send(());
            let _ = released.recv();
            value
        })
    }

    /// Whether the call [`held`] made began within 5 s.
    fn in_the_call(inside: &mpsc::Receiver<()>) -> bool {
        inside.recv_timeout(Duration::from_secs(5)).is_ok()
    }

    fn soon() -> MonoTime {
        runtime().deadline_in(Duration::from_millis(20))
    }

    #[test]
    fn a_call_past_its_deadline_is_kept_with_what_it_holds_until_it_returns() {
        let calls = Calls::start("test-calls").expect("a thread");
        let (release, inside, call) = held(7);
        let answer = calls.call(call);
        assert!(in_the_call(&inside), "the call never began");
        assert_eq!(answer_by(&answer, soon()).err(), Some(Unanswered::TimedOut));
        let holds = Arc::new(());
        let mut kept = Unreturned::new(answer, vec![Box::new(Arc::clone(&holds))]);
        assert!(!kept.finished());
        assert_eq!(Arc::strong_count(&holds), 2);
        release.send(()).expect("the call waits");
        assert!(within_5_s(|| kept.finished()));
        drop(kept);
        assert_eq!(Arc::strong_count(&holds), 1);
    }

    #[test]
    fn the_thread_takes_the_next_call_only_once_the_last_has_returned() {
        let calls = Calls::start("test-calls").expect("a thread");
        let (release, inside, call) = held(1);
        let first = calls.call(call);
        assert!(in_the_call(&inside), "the call never began");
        assert_eq!(answer_by(&first, soon()).err(), Some(Unanswered::TimedOut));
        let made = Arc::new(AtomicBool::new(false));
        let making = Arc::clone(&made);
        let second = calls.call(move || making.store(true, Ordering::SeqCst));
        // Room for a second call made beside the first to show.
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !made.load(Ordering::SeqCst),
            "made while the first was in flight"
        );
        release.send(()).expect("the call waits");
        assert_eq!(answer_by(&first, MonoTime::END), Ok(1));
        assert_eq!(answer_by(&second, MonoTime::END), Ok(()));
        assert!(made.load(Ordering::SeqCst));
    }

    #[test]
    fn an_order_not_yet_taken_is_replaced_and_answers_that_none_is_to_come() {
        let calls = Calls::start("test-calls").expect("a thread");
        let (release, inside, call) = held(());
        let first = calls.call(call);
        assert!(in_the_call(&inside), "the call never began");
        assert_eq!(answer_by(&first, soon()).err(), Some(Unanswered::TimedOut));
        let replaced = calls.call(|| 1);
        let next = calls.call(|| 2);
        assert_eq!(answer_by(&replaced, soon()).err(), Some(Unanswered::Gone));
        release.send(()).expect("the call waits");
        assert_eq!(answer_by(&next, MonoTime::END), Ok(2));
    }

    #[test]
    fn the_thread_ends_once_its_calls_drop_and_its_call_returns() {
        let calls = Calls::start("test-calls").expect("a thread");
        let shared = Arc::downgrade(&calls.shared);
        let (release, inside, call) = held(());
        let answer = calls.call(call);
        assert!(in_the_call(&inside), "the call never began");
        assert_eq!(answer_by(&answer, soon()).err(), Some(Unanswered::TimedOut));
        drop(calls);
        // Room for the thread to end in its call to show.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(shared.strong_count(), 1, "the thread ended in its call");
        release.send(()).expect("the call waits");
        assert!(within_5_s(|| shared.strong_count() == 0));
        assert!(returned(&answer));
    }

    /// A call past its deadline has its step of the exit gate given up, so that the process's exit
    /// does not wait for a call the driver never ends; so has each call ordered behind it, as the
    /// thread reaches it, and the end of what it held. A call in time has not.
    #[test]
    fn the_exit_waits_for_no_call_past_its_deadline() {
        use crate::vaapi::gated::GIVEN_UP;
        let given_up = || GIVEN_UP.load(Ordering::SeqCst);
        let calls = Calls::start("test-calls").expect("a thread");
        // Other tests of a process that runs several may give steps up beside this one.
        let before = given_up();
        let in_time = calls.call(|| 1);
        assert_eq!(calls.answer_by(&in_time, MonoTime::END), Ok(1));
        let (release, inside, call) = held(());
        let stands = calls.call(call);
        assert!(in_the_call(&inside), "the call never began");
        let late = calls.answer_by(&stands, soon());
        assert_eq!(late.err(), Some(Unanswered::TimedOut));
        let first = given_up();
        assert!(first > before, "the exit still waits for the call");
        let end = calls.finish(|| 2);
        release.send(()).expect("the call waits");
        assert_eq!(answer_by(&end, MonoTime::END), Ok(2));
        assert!(given_up() > first, "the exit waits for the end");
    }

    /// The child's role in
    /// [`a_tests_waits_run_on_a_runtime_whose_gate_closes_before_the_drivers_exit`].
    #[cfg(unix)]
    const GATE_CHILD: &str = "RVG_TEST_NVIDIA_GATE_CHILD";

    /// An exit handler registered before the crate's, as a driver's library registers its
    /// exit-time destructors as it loads, so that it runs after the gate's: ends the process
    /// with 0 where a step of the crate's is refused by then, 3 where one is still given.
    #[cfg(unix)]
    extern "C" fn as_a_drivers_destructor() {
        let code = if runtime().exit_step().is_none() {
            0
        } else {
            3
        };
        // SAFETY: ends the process at once, which is the point.
        unsafe { libc::_exit(code) };
    }

    /// The NVIDIA arm's tests run on a runtime with an exit gate, as the host's does: once a
    /// driver's library loads (`arm_exit`, which `dl::open` and `cuInit` call), the gate's
    /// hook is registered after what the library registered, so as the process exits the gate
    /// closes first, and a call thread or the sweep of kept work parks rather than calling the
    /// driver beside its exit-time destructors (the VA-API tests' iHD abort, b52eea52f). On
    /// std's runtime, which tests ran on before, no gate closed. Run in a child process of its
    /// own, which exits.
    #[cfg(unix)]
    #[test]
    fn a_tests_waits_run_on_a_runtime_whose_gate_closes_before_the_drivers_exit() {
        if std::env::var_os(GATE_CHILD).is_some() {
            // SAFETY: a plain function that never unwinds.
            assert_eq!(unsafe { libc::atexit(as_a_drivers_destructor) }, 0);
            arm_exit();
            assert!(
                runtime().exit_step().is_some(),
                "a step refused before the exit"
            );
            std::process::exit(0);
        }
        let name = "nvidia::wait::tests::\
                    a_tests_waits_run_on_a_runtime_whose_gate_closes_before_the_drivers_exit";
        let status = std::process::Command::new(std::env::current_exe().expect("the test"))
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(GATE_CHILD, "1")
            .status()
            .expect("a child");
        assert!(
            status.success(),
            "a step was given past the process's exit (3): {status:?}"
        );
    }

    /// A shared deadline is the wait from the first time any of its clones
    /// is asked for it, and the same to each after.
    #[test]
    fn a_shared_deadline_is_set_by_the_first_to_ask() {
        let shared = Deadline::default();
        let clone = shared.clone();
        std::thread::sleep(Duration::from_millis(20));
        let before = runtime().now();
        let at = clone.at();
        let after = runtime().now();
        assert!(
            at >= before.saturating_add(DEVICE_WAIT) && at <= after.saturating_add(DEVICE_WAIT)
        );
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(shared.at(), at);
        assert_ne!(Deadline::default().at(), at);
    }
}
