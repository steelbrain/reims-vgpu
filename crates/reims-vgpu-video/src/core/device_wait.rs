//! How long a backend waits for its device, and what it keeps of work its
//! device has not finished by then.
//!
//! A decode, an encode or a copy runs on the device after the driver call
//! that submits it returns, and the backend waits for it before it reads
//! what the device wrote. No such wait has a bound of its own: a driver's
//! blocking wait (NVDEC's map, NVENC's lock, CUDA's synchronous copy,
//! VA-API's sync) returns when the device is done, and a device that never
//! finishes would hold the caller's thread for good. So each backend waits
//! by asking the driver's own non-blocking question until the work is done
//! or [`DEVICE_WAIT`] has passed ([`poll_until`]).
//!
//! **Past it**, the work fails as the backend's malfunction
//! ([`crate::core::backend::BackendError::Malfunction`]). A backend whose device
//! missed a deadline fails each later call on the same decoder or encoder
//! at once, the same way, so that no later frame waits its own deadline
//! behind it.
//!
//! **What is kept.** The device may still be writing, so nothing it may
//! write is handed back or used again until it is done:
//! the backend's own memory the work writes (a decode surface, staging
//! memory, an encoder's buffers, an import of a guest buffer the device
//! writes itself) and the handle it runs on, which the backend gives to
//! [`Lingering`] with its question.
//!
//! [`Lingering`]'s thread asks each kept work's question every
//! [`LINGER_POLL`], and drops it at the first of its rounds after the one
//! that found the device done: its memory is freed and its handle
//! destroyed. Work a device never finishes is kept
//! until the process ends: that is what is leaked,
//! on purpose, since freeing it would hand memory the device may still
//! write to the host's allocator or back to the guest.
//!
//! What stays bounded: the caller's thread is answered [`DEVICE_WAIT`]
//! after the work was due at most, and so is not left waiting on a stuck
//! call.
//!
//! **After the kept work.** A caller whose own memory the kept work writes
//! (a device cache another API's import of it reaches) may ask whether the
//! work it kept is let go yet: it takes a [`KeptMark`] on its thread before
//! the call that may keep work, and [`Lingering::holds_since`] answers
//! whether a work that thread kept after it is still kept, its device not
//! done with it, and may still write memory its keeper was lent
//! ([`Unfinished::writes_lent`]).
//!
//! **The guest is answered first.** Freeing memory and destroying handles
//! can hold up the driver's calls on other threads, and the caller that
//! gave the work up may still have calls of its own to make before it
//! answers the guest (the clear of a picture that did not land). It puts
//! the drops off while it makes them ([`Lingering::put_off`]); the round
//! between leaves it the time to say so.
//!
//! **Work that writes nothing lent** (a decode into the backend's own
//! surface whose copy out was never made) is kept as any, and is not held:
//! no caller waits for it. What it keeps is a leak until its device is done
//! with it, or until the process ends, so at most [`UNHELD_MOST`] such works
//! are kept at once unheld: one kept past them is held as any other, and a
//! caller that waits for its work waits for it as before.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::ThreadId;
use std::time::Duration;

use crate::core::runtime::{Bell, MonoTime, Runtime, park_for_good};
use crate::core::sync::Mutex;

/// How long a backend waits for its device to finish one frame's work: 5 s
/// on the runtime's clock, from the frame's first wait. Ours.
///
/// The slowest frame measured on any of the hosts' GPUs is the first decode
/// after an RX 7900 XTX has idled 5 s, 0.88 s, most of it the GPU waking
/// from runtime suspend (docs/video/bugs.md, B61). Five seconds is over
/// five times that.
pub const DEVICE_WAIT: Duration = Duration::from_secs(5);

/// The pause between two of a poll's questions while the work may be
/// about to finish: the first [`QUICK_POLLS_FOR`] of the wait.
pub const QUICK_POLL: Duration = Duration::from_micros(100);

/// How long a poll asks at [`QUICK_POLL`]'s pace: longer than any frame's
/// work measured on the hosts' GPUs but the first after an idle GPU wakes.
pub const QUICK_POLLS_FOR: Duration = Duration::from_millis(50);

/// The pause between two of a poll's questions after [`QUICK_POLLS_FOR`].
pub const SLOW_POLL: Duration = Duration::from_millis(1);

/// How long the drop of what a kept work kept takes to be logged: it frees device memory and
/// destroys handles, which can hold up the driver's calls on other threads.
const SLOW_LET_GO: Duration = Duration::from_millis(100);

/// How often [`Lingering`]'s thread asks whether kept work is done.
pub const LINGER_POLL: Duration = Duration::from_millis(100);

/// The most works kept at once that write nothing lent
/// ([`Unfinished::writes_lent`]) and are not held for it: 2. Each is a leak
/// of what it keeps until its device is done with it, or until the process
/// ends. NVDEC's decode past its deadline keeps its decoder whole
/// (`crate::nvidia::nvdec::decoder`'s `UnfinishedPicture`): its decode
/// surfaces, a 4K HEVC Main 10 stream's 9 of 214 MiB or a 1080p H.264
/// stream's 7 of 21 MiB, and the output's import, 24 MiB more at 4K Main
/// 10; so two keep about what the kept decoders may (`KEPT_BYTES`, 512
/// MiB). One kept past them is held as any other
/// (module docs), logged as such: a device that stalls again and again ends
/// the run at the caller's bound, rather than leaking without one. Ours.
pub const UNHELD_MOST: usize = 2;

/// `check`'s answer, asked now and then after each pause until it has one
/// or `deadline` has passed on `runtime`'s clock: `None` past it. `check`
/// is asked once more at the deadline, so work done by then is taken
/// however late the poll wakes. The pauses are [`QUICK_POLL`] for the
/// first [`QUICK_POLLS_FOR`], then [`SLOW_POLL`]: each a sleep on the
/// runtime's clock ([`Runtime::sleep_until`]), the host clock's own, not a
/// timed wait, whose timeout `parking_lot` rounds up to whole milliseconds
/// on Windows. How it was answered is added to the thread's [`Polled`].
pub fn poll_until<T>(
    runtime: &dyn Runtime,
    deadline: MonoTime,
    mut check: impl FnMut() -> Option<T>,
) -> Option<T> {
    let started = runtime.now();
    let mut asked = started;
    loop {
        let answer = check();
        let now = runtime.now();
        Polled::answered(now.saturating_duration_since(asked));
        if answer.is_some() {
            return answer;
        }
        if now >= deadline {
            return None;
        }
        let pause = pause_after(now.saturating_duration_since(started));
        runtime.sleep_until(now.saturating_add(pause).min(deadline));
        asked = runtime.now();
        Polled::paused(asked.saturating_duration_since(now));
    }
}

/// How the calling thread's polls ([`poll_until`]) went since [`Polled::take`] last asked: what
/// tells a device that ran long, asked often and answering at once, from a driver whose answer
/// itself took long and from a host that woke the thread late.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Polled {
    /// The questions asked.
    pub asked: u64,
    /// The longest a question took to be answered.
    pub longest_answer: Duration,
    /// The longest time between an answer and the next question.
    pub longest_pause: Duration,
}

thread_local! {
    static POLLED: Cell<Polled> = const {
        Cell::new(Polled { asked: 0, longest_answer: Duration::ZERO, longest_pause: Duration::ZERO })
    };
}

impl Polled {
    /// The calling thread's polls since the last call here, or since it started.
    pub fn take() -> Polled {
        POLLED.take()
    }

    fn answered(took: Duration) {
        let mut polled = POLLED.get();
        polled.asked += 1;
        polled.longest_answer = polled.longest_answer.max(took);
        POLLED.set(polled);
    }

    fn paused(took: Duration) {
        let mut polled = POLLED.get();
        polled.longest_pause = polled.longest_pause.max(took);
        POLLED.set(polled);
    }
}

/// The pause before a poll's next question, `polled` into its wait.
fn pause_after(polled: Duration) -> Duration {
    if polled < QUICK_POLLS_FOR {
        QUICK_POLL
    } else {
        SLOW_POLL
    }
}

/// A deadline [`DEVICE_WAIT`] from now on `runtime`'s clock.
pub fn deadline(runtime: &dyn Runtime) -> MonoTime {
    runtime.deadline_in(DEVICE_WAIT)
}

/// Work a device did not finish by its deadline, with everything it may
/// still write: kept by [`Lingering`] until [`Unfinished::finished`] says
/// the device is done, then dropped there, which lets all of it go.
pub trait Unfinished: Send {
    /// Whether the device is done with the work: the driver's non-blocking
    /// question, asked on [`Lingering`]'s thread. `false` while the answer
    /// says nothing of the device's writes, an error's included, so that
    /// nothing the device may still write is let go.
    #[must_use]
    fn finished(&mut self) -> bool;

    /// Whether the work may still write memory its keeper was lent, which
    /// the guest or the device uses again once the keeper is done with it:
    /// the guest's pages, an import of a device cache, a surface the guest
    /// lent. `true` unless the work's doc says what it can still write, and
    /// why none of that is lent: memory of the backend's own, which the work
    /// keeps and no one else uses while it is kept. Asked once, as the work
    /// is kept: one that answers `false` is not held
    /// ([`Lingering::holds_since`]), up to [`UNHELD_MOST`] kept at once.
    fn writes_lent(&self) -> bool {
        true
    }
}

/// The name of [`Lingering`]'s thread (ours).
const LINGERING_THREAD_NAME: &str = "reims-vgpu-video.lingering";

/// The process's list ([`Lingering::process`]).
static PROCESS: OnceLock<Lingering> = OnceLock::new();

/// The number of the last work kept in the process, on any list: each work
/// kept takes the next, from 1.
static LAST_KEPT: AtomicU64 = AtomicU64::new(0);

/// The works kept up to a moment, on the thread that took the mark
/// ([`KeptMark::here`]): [`Lingering::holds_since`] asks after what that
/// thread kept after it.
#[derive(Clone, Copy, Debug)]
pub struct KeptMark {
    last: u64,
    thread: ThreadId,
}

impl KeptMark {
    /// A mark of now on the calling thread, taken before a call that may
    /// keep work, so that what the call keeps is told apart from the rest.
    pub fn here() -> KeptMark {
        KeptMark {
            last: LAST_KEPT.load(Ordering::SeqCst),
            thread: std::thread::current().id(),
        }
    }
}

/// Work devices did not finish by their deadlines, kept until they do
/// (module docs): one list for the process, asked after on a thread of its
/// own while it holds any, which the runtime it was made with starts.
pub struct Lingering {
    runtime: Arc<dyn Runtime>,
    shared: Arc<Mutex<LingeringState>>,
}

#[derive(Default)]
struct LingeringState {
    work: Vec<Kept>,
    /// How many works a sweep has taken out of `work` to ask after, or to
    /// drop.
    asking: usize,
    /// How many callers put the drops off now ([`Lingering::put_off`]).
    put_off: usize,
    /// The number and the keeping thread of each work kept whose device is
    /// not done with it and which may write what its keeper was lent, those
    /// a sweep is asking after among them.
    held: Vec<(u64, ThreadId)>,
    /// How many works kept now write nothing lent and are not held
    /// ([`UNHELD_MOST`] at most).
    unheld: usize,
    /// Whether the thread runs.
    running: bool,
    /// Work kept since the list was made, for the log.
    ever_kept: u64,
}

struct Kept {
    what: String,
    since: MonoTime,
    /// Its number ([`LAST_KEPT`]).
    number: u64,
    /// Whether it is held ([`Lingering::holds_since`]): one of
    /// [`LingeringState::unheld`] where not.
    held: bool,
    /// Whether its device was found done with it: its drop is all that is
    /// left.
    done: bool,
    work: Box<dyn Unfinished>,
}

/// The drops of kept work put off ([`Lingering::put_off`]), until its own
/// drop.
#[must_use = "the drops are put off for as long as it lives"]
pub struct PutOff(Arc<Mutex<LingeringState>>);

impl Drop for PutOff {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.put_off = state.put_off.saturating_sub(1);
    }
}

impl Lingering {
    /// The process's list, made with `runtime` the first time it is asked
    /// for: work outlives the session, and the backend, that kept it.
    pub fn process(runtime: &Arc<dyn Runtime>) -> &'static Lingering {
        PROCESS.get_or_init(|| Lingering::new(runtime))
    }

    /// The process's list where it was made, `None` where nothing asked for
    /// it yet, so that it kept no work.
    pub fn made() -> Option<&'static Lingering> {
        PROCESS.get()
    }

    /// A list of its own, on `runtime`: for a test, whose work must not mix
    /// with the rest's.
    pub fn new(runtime: &Arc<dyn Runtime>) -> Self {
        Self {
            runtime: Arc::clone(runtime),
            shared: Arc::new(Mutex::new(LingeringState::default())),
        }
    }

    /// Keeps `work`, which `what` names for the log, until its device is
    /// done with it. It is held where it may write what its keeper was lent
    /// ([`Unfinished::writes_lent`]), or where [`UNHELD_MOST`] works that
    /// write nothing lent are kept unheld already, which the log says. Where
    /// no thread starts, the caller's thread asks after each kept work now,
    /// and what is not done stays kept, to be asked after again with the
    /// next work kept.
    pub fn keep(&self, what: impl Into<String>, work: Box<dyn Unfinished>) {
        let what = what.into();
        let lent = work.writes_lent();
        let start = {
            let mut state = self.shared.lock();
            let number = LAST_KEPT.fetch_add(1, Ordering::SeqCst) + 1;
            let held = lent || state.unheld >= UNHELD_MOST;
            if held {
                state.held.push((number, std::thread::current().id()));
            } else {
                state.unheld += 1;
            }
            state.ever_kept += 1;
            let holds = match (lent, held) {
                (true, _) => String::new(),
                (false, false) => format!(
                    "; it writes nothing it was lent, so nothing waits for it ({} such kept now, \
                     {UNHELD_MOST} at most)",
                    state.unheld
                ),
                (false, true) => format!(
                    "; it writes nothing it was lent, but {UNHELD_MOST} such works are kept \
                     already, the most kept so: it is held as work that may, and what waits for \
                     it waits as for any"
                ),
            };
            log::error!(
                kind:% = what;
                "{what}: the device did not finish it in {:.1} s; it is kept, with what the \
                 device may still write, until the device is done ({} kept now, {} ever){holds}",
                DEVICE_WAIT.as_secs_f64(),
                state.work.len() + state.asking + 1,
                state.ever_kept
            );
            state.work.push(Kept {
                what,
                since: self.runtime.now(),
                number,
                held,
                done: false,
                work,
            });
            !std::mem::replace(&mut state.running, true)
        };
        if !start {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let runtime = Arc::clone(&self.runtime);
        let started = self.runtime.spawn(
            LINGERING_THREAD_NAME,
            Box::new(move || run(&shared, &*runtime)),
        );
        if let Err(error) = started {
            log::warn!("no thread asks after work a device did not finish: {error}");
            // Twice: the second drops what the first found done.
            sweep(&self.shared, &*self.runtime);
            sweep(&self.shared, &*self.runtime);
            self.shared.lock().running = false;
        }
    }

    /// How many works are kept now, those a sweep is asking after among
    /// them.
    pub fn count(&self) -> usize {
        let state = self.shared.lock();
        state.work.len() + state.asking
    }

    /// Puts off the drop of every work found done, until what is answered is
    /// dropped (module docs): for a caller with driver calls to make before
    /// it answers the guest. A drop already begun goes on.
    pub fn put_off(&self) -> PutOff {
        self.shared.lock().put_off += 1;
        PutOff(Arc::clone(&self.shared))
    }

    /// Whether a work that `mark`'s thread kept after the mark is still
    /// kept and held: its device not yet found done with it, and the work
    /// one that may write what its keeper was lent, or kept past
    /// [`UNHELD_MOST`] ([`Lingering::keep`]). A work is let go here as its
    /// device is found done, before what it kept is dropped.
    pub fn holds_since(&self, mark: KeptMark) -> bool {
        let state = self.shared.lock();
        (state.held.iter()).any(|&(number, thread)| number > mark.last && thread == mark.thread)
    }
}

/// The thread: asks after the work every [`LINGER_POLL`] on the runtime's
/// clock, and ends once none is kept.
fn run(shared: &Mutex<LingeringState>, runtime: &dyn Runtime) {
    let pauses = Bell::new();
    loop {
        // Each sweep asks the devices: a step of the host's exit gate.
        let Some(step) = runtime.exit_step() else {
            park_for_good()
        };
        let none_kept = sweep(shared, runtime);
        drop(step);
        if none_kept {
            break;
        }
        // No one rings it: the wait ends at its deadline.
        pauses.wait_until(runtime, runtime.deadline_in(LINGER_POLL), || None::<()>);
    }
}

/// Asks each kept work whether its device is done, then drops those an
/// earlier sweep found done, unless a caller puts the drops off
/// ([`Lingering::put_off`]), with no lock held, which lets go of all they
/// kept. `true` where none is kept now, the thread marked as ended under
/// the same lock, so that the next work kept starts another.
fn sweep(shared: &Mutex<LingeringState>, runtime: &dyn Runtime) -> bool {
    let asked = {
        let mut state = shared.lock();
        state.asking = state.work.len();
        std::mem::take(&mut state.work)
    };
    let (gone, mut still): (Vec<Kept>, Vec<Kept>) = asked.into_iter().partition(|kept| kept.done);
    for kept in &mut still {
        if !kept.work.finished() {
            continue;
        }
        kept.done = true;
        log::warn!(
            "{}: the device is done with it after {:.1} s, and it is let go",
            kept.what,
            runtime.elapsed_since(kept.since).as_secs_f64()
        );
        // No longer held from here: what is let go is being let go.
        let mut state = shared.lock();
        if kept.held {
            state.held.retain(|&(number, _)| number != kept.number);
        } else {
            state.unheld = state.unheld.saturating_sub(1);
        }
    }
    for kept in gone {
        {
            let mut state = shared.lock();
            if state.put_off > 0 {
                still.push(kept);
                continue;
            }
            state.asking = state.asking.saturating_sub(1);
        }
        let (what, from) = (kept.what.clone(), runtime.now());
        drop(kept);
        let took = runtime.elapsed_since(from);
        if took >= SLOW_LET_GO {
            log::info!(
                "{what}: letting go of what it kept took {:.0} ms",
                took.as_secs_f64() * 1e3
            );
        }
    }
    let mut state = shared.lock();
    state.asking = 0;
    state.work.append(&mut still);
    let empty = state.work.is_empty();
    if empty {
        state.running = false;
    }
    empty
}

#[cfg(test)]
mod tests;
