//! Threads born before the work they are for, which a guest may wait for ([`start`]).
//!
//! **Why.** A thread's birth can wait for the disk. std gives each thread a thread-local variable
//! with a destructor, and glibc keeps such a destructor under the lock that a `dlopen` holds from
//! its first look at a name until the library is read and set up (**read**: std's
//! `ChildSpawnHooks::inherit_and_run`, glibc's `__cxa_thread_atexit_impl`); on Windows a new thread
//! runs every library's entry point under the loader's lock. A driver loads its compilers with the
//! first pipelines. **Measured** on an RTX 2080: in 17 of 62 boots 43 to 1,058 ms went by between
//! the ask of the guest's first take of memory and its new worker's first line, beside a pipeline's
//! thread that read the driver's compiler, 129 MiB, from the disk.
//!
//! **How.** While a device lives ([`keep_ready`]), [`READY`] threads of a driver's stack stand
//! parked, born and with their thread-local variables registered
//! ([`super::thread`]'s `register_thread_locals`). Work goes to one of them, which takes its name, runs
//! it and ends, as a thread of its own would; a keeper thread then starts the next in its place,
//! which nothing waits for. Where none stands ready, more work having come at once than that or the
//! loader's lock being held for longer than they last, the work gets a new thread, as it always did.
//! All of them sleep until there is work, and end with the last device.
//!
//! Their hints are not their asker's: a thread started by one that walks a guest's command buffer
//! would inherit its utilization floor, and these are started by the keeper.

use std::collections::VecDeque;
use std::io::Result;
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::core::sync::{Condvar, Mutex, MutexGuard};

use super::thread::{Named, become_ours, spawn_driver};

/// How many threads stand ready: enough for what starts while the loader's lock is held for a second,
/// as long as the longest wait seen. **Measured** over 17 boots with apps opened in them, sampled each
/// 0.1 s: the library's threads were born 503 to 741 times a boot, up to 33 in 0.2 s and, in the
/// 1.1 s from a birth on, more than 8 in 30 of 100 cases, more than 32 in 1 of 100, and 45 at most.
const READY: usize = 32;

/// The name of one that waits for work, short enough for Linux to keep it whole.
const STANDBY: &str = "reims-vgpu.idle";

/// The keeper's stack: it starts threads and logs a line.
const KEEPER_STACK: usize = 256 * 1024;

/// A piece of work with its thread's name.
type Work = (String, Box<dyn FnOnce() + Send>);

/// What the lock holds.
struct State {
    /// The devices that live ([`Ready`]).
    holds: usize,
    /// Whether the keeper runs.
    keeper: bool,
    /// Threads the keeper has started that do not stand ready yet.
    starting: usize,
    /// Threads that stand ready, no fewer than there is work.
    ready: usize,
    /// Work handed over that its thread has not taken yet.
    work: VecDeque<Work>,
}

static STATE: Mutex<State> = Mutex::new(State {
    holds: 0,
    keeper: false,
    starting: 0,
    ready: 0,
    work: VecDeque::new(),
});
/// Told of work, and of the last device's end, for the threads that stand ready.
static HANDED: Condvar = Condvar::new();
/// Told as a thread goes to its work, and of the last device's end, for the keeper.
static TAKEN: Condvar = Condvar::new();

/// Threads stand ready while one of these lives ([`keep_ready`]).
#[derive(Debug)]
#[must_use = "the threads end with the last of these"]
pub struct Ready(());

/// Has threads stand ready until what it returns drops: a device's make asks for it before the
/// device's driver is loaded.
pub fn keep_ready() -> Ready {
    let mut state = STATE.lock();
    state.holds += 1;
    if !state.keeper {
        #[expect(clippy::disallowed_types, reason = "no driver runs on the keeper")]
        let started = std::thread::Builder::new()
            .name("reims-vgpu.keep".to_owned())
            .stack_size(KEEPER_STACK)
            .spawn(keep);
        match started {
            Ok(_) => state.keeper = true,
            Err(error) => log::warn!("no thread stands ready for what the guest asks: {error}"),
        }
    }
    Ready(())
}

impl Drop for Ready {
    fn drop(&mut self) {
        let mut state = STATE.lock();
        state.holds -= 1;
        let last = state.holds == 0;
        drop(state);
        if last {
            HANDED.notify_all();
            TAKEN.notify_all();
        }
    }
}

/// The keeper: starts a thread for each that went to its work, until the last device ended.
fn keep() {
    become_ours();
    let mut state = STATE.lock();
    while state.holds > 0 {
        if state.ready - state.work.len() + state.starting >= READY {
            TAKEN.wait(&mut state);
            continue;
        }
        state.starting += 1;
        let started = MutexGuard::unlocked(&mut state, || spawn_driver(STANDBY, stand_by));
        if let Err(error) = started {
            state.starting -= 1;
            log::debug!("no thread stands ready in another's place: {error}");
            TAKEN.wait(&mut state);
        }
    }
    state.keeper = false;
}

/// A thread's life: it waits for a piece of work, runs it and ends, or ends with the last device.
fn stand_by() {
    let mut state = STATE.lock();
    state.starting -= 1;
    state.ready += 1;
    let work = loop {
        if let Some(work) = state.work.pop_front() {
            break Some(work);
        }
        if state.holds == 0 {
            break None;
        }
        HANDED.wait(&mut state);
    };
    state.ready -= 1;
    drop(state);
    TAKEN.notify_one();
    if let Some((name, body)) = work {
        let _named = Named::take(name);
        body();
    }
}

/// Hands `body` to a thread that stands ready, which takes `name`. Err gives both back, where none
/// does.
pub fn hand(name: String, body: Box<dyn FnOnce() + Send>) -> std::result::Result<(), Work> {
    let mut state = STATE.lock();
    if state.holds == 0 || state.ready <= state.work.len() {
        return Err((name, body));
    }
    state.work.push_back((name, body));
    drop(state);
    HANDED.notify_one();
    Ok(())
}

/// Runs `body`, which may call a driver, on a thread named `name`: one that stands ready
/// ([`hand`]), else one of its own ([`spawn_driver`]). For work a guest may wait for.
pub fn start(name: impl Into<String>, body: impl FnOnce() + Send + 'static) -> Result<Running> {
    let done = Arc::new(Done::default());
    let ends = Ends(Arc::clone(&done));
    let body = Box::new(move || {
        let _ends = ends;
        body();
    });
    match hand(name.into(), body) {
        Ok(()) => Ok(Running::Handed(done)),
        Err((name, body)) => spawn_driver(name, move || {
            crate::pacing::name_this_thread();
            body();
        })
        .map(Running::Started),
    }
}

/// Work under way ([`start`]), which goes on where this is dropped.
#[derive(Debug)]
pub enum Running {
    /// On a thread that stood ready.
    Handed(Arc<Done>),
    /// On one of its own.
    Started(JoinHandle<()>),
}

impl Running {
    /// Waits for the work's end, all it held let go of. Err where it panicked.
    pub fn join(self) -> std::result::Result<(), Panicked> {
        match self {
            Running::Handed(done) => {
                let mut ended = done.ended.lock();
                loop {
                    match *ended {
                        Some(true) => return Err(Panicked),
                        Some(false) => return Ok(()),
                        None => done.told.wait(&mut ended),
                    }
                }
            }
            Running::Started(thread) => thread.join().map_err(|_| Panicked),
        }
    }
}

/// The work panicked ([`Running::join`]).
#[derive(Debug, Clone, Copy)]
pub struct Panicked;

/// How a piece of work ended.
#[derive(Debug, Default)]
pub struct Done {
    /// Whether it panicked, once it ended.
    ended: Mutex<Option<bool>>,
    told: Condvar,
}

/// Tells of the work's end as it drops, after the work.
struct Ends(Arc<Done>);

impl Drop for Ends {
    fn drop(&mut self) {
        *self.0.ended.lock() = Some(std::thread::panicking());
        self.0.told.notify_all();
    }
}

/// Waits until every thread that is to stand ready does (for the tests).
#[cfg(any(test, feature = "testkit"))]
#[allow(clippy::panic)] // a test's harness
pub fn all_ready() {
    for _ in 0..2000 {
        if STATE.lock().ready >= READY {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("no {READY} threads stand ready");
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    const WAIT: Duration = Duration::from_secs(10);

    /// Work gets a thread that was born before it, under its own name, and another stands ready in
    /// its place; they end with the last device, and work gets a thread of its own then.
    #[test]
    fn work_goes_to_a_thread_that_stood_ready() {
        let (told, tells) = mpsc::channel();
        let ask = |name: &str| {
            let told = told.clone();
            let running = start(name, move || {
                let own = std::thread::current().name().map(str::to_owned);
                told.send((own, crate::core::work::thread_name())).unwrap();
            });
            running.unwrap().join().unwrap();
            tells.recv_timeout(WAIT).unwrap()
        };
        let name = "reims-vgpu.graphics-a-long-name";
        let of = |own: &str| (Some(own.to_owned()), Some(name.to_owned()));
        assert_eq!(ask(name), of(name), "none stands ready without a device");

        let (first, second) = (keep_ready(), keep_ready());
        for _ in 0..3 * READY {
            all_ready();
            assert_eq!(ask(name), of(STANDBY));
        }
        drop(first);
        all_ready();
        assert_eq!(ask(name), of(STANDBY));
        drop(second);
        let ended = || {
            let state = STATE.lock();
            state.ready == 0 && !state.keeper
        };
        let gone = (0..2000).any(|_| {
            std::thread::sleep(Duration::from_millis(5));
            ended()
        });
        assert!(gone, "the threads outlive the last device");
        assert_eq!(ask(name), of(name));
        let _third = keep_ready();
        all_ready();
        assert_eq!(ask(name), of(STANDBY));
    }

    /// As many pieces of work at once as threads stand ready take them all, and as many stand ready
    /// again while those run; and more at once than that run too, all at the same time.
    #[test]
    fn those_taken_are_replaced_while_their_work_runs() {
        let _ready = keep_ready();
        all_ready();
        let together = Arc::new(std::sync::Barrier::new(4 * READY));
        let (told, tells) = mpsc::channel();
        let ask = |pieces: usize| -> Vec<Running> {
            let piece = |_| {
                let (together, told) = (Arc::clone(&together), told.clone());
                let work = move || {
                    told.send(std::thread::current().name() == Some(STANDBY))
                        .unwrap();
                    together.wait();
                };
                start("reims-vgpu.test", work).unwrap()
            };
            (0..pieces).map(piece).collect()
        };
        let mut running = ask(READY);
        for _ in 0..READY {
            assert!(
                tells.recv_timeout(WAIT).unwrap(),
                "a piece got a new thread"
            );
        }
        all_ready();
        running.extend(ask(3 * READY));
        for running in running {
            running.join().unwrap();
        }
    }

    /// What a thread of ours does in mid-session takes nothing of the loader's, so none of it waits
    /// for a `dlopen` that reads the disk on another thread: work's start, a wait for a lock, for a
    /// condition and on a channel, and the thread-local state of a pipeline's make.
    #[test]
    #[cfg(target_os = "linux")]
    fn no_thread_waits_for_the_loader_in_mid_session() {
        use crate::core::platform::stage;

        let _ready = keep_ready();
        all_ready();
        let loader = crate::core::testkit::loader::hold();
        let (done, ends) = mpsc::channel();
        for name in ["reims-vgpu.a", "reims-vgpu.b"] {
            let done = done.clone();
            let work = start(name, move || {
                let (lock, told) = (Arc::new(Mutex::new(())), Arc::new(Condvar::new()));
                let held = lock.lock();
                let waits = {
                    let (lock, told) = (Arc::clone(&lock), Arc::clone(&told));
                    start("reims-vgpu.waits", move || {
                        drop(lock.lock());
                        told.notify_all();
                    })
                };
                std::thread::sleep(Duration::from_millis(50));
                let mut held = held;
                told.wait(&mut held);
                drop(held);
                waits.unwrap().join().unwrap();
                let (_sender, receiver) = mpsc::channel::<()>();
                let _ = receiver.recv_timeout(Duration::from_millis(50));
                let _holding = stage::Holding::install(std::rc::Rc::new(|wait| wait()));
                assert!(stage::making(|| ()).1.is_none());
                done.send(()).unwrap();
            });
            drop(work.unwrap());
        }
        let ended = [ends.recv_timeout(WAIT), ends.recv_timeout(WAIT)];
        drop(loader);
        assert_eq!(ended, [Ok(()); 2], "work waits for the loader");
    }
}
