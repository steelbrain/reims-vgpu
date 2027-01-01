//! Ring-0 work carried out off ring 0's threads, answered later, while the later messages that
//! name its object wait for it: a [`Worker`], a pool of threads that runs each key's jobs one at a
//! time in the order they are handed over, and the [`Unsettled`] keys (a block's offset, an
//! object's id) whose job is not yet done.
//!
//! The ring-0 thread that carries the message out (its block's or its context's lane) begins the
//! key's [`Settle`] in that lane's ring order and hands the job over; the job carries the work out,
//! posts the message's answer, then drops the settle, so a message that waited for the key is
//! answered after it. A message that names the key, on ring 0 or a queue's ring, waits for it first
//! ([`Unsettled::wait`]), holding no lock the job takes; a thread that waits for nothing (a
//! doorbell's) asks instead ([`Unsettled::try_any`]) and leaves the message to a thread that may. A
//! job takes `GraphicsControl`'s reset gate shared, recursively, as a queue that holds it may be
//! waiting for the key while the reset waits for the gate, and carries nothing out where the device
//! was reset since its begin (the caller's count of resets, kept in the settle).
//!
//! **Keys.** A worker runs the jobs handed over under one key one at a time, in the order they were
//! handed over, and those of different keys at once, on at most [`POOL_THREADS`] threads named
//! `<name>-<i>`. A thread is started when a key's job finds none waiting, and ends once it has
//! waited [`KEEP`] with nothing to do; a key's job wakes one waiting thread, never more, the one
//! that went idle last, so the threads a steady load runs at once take its jobs and stay through
//! its pauses, and those only a burst ran wait longest and go (`reims_vgpu_graphics::keep`). A key
//! whose job finds every thread busy waits for the next free one, behind the keys that were
//! waiting before it, and is counted (a cap hit, logged at debug); a thread runs a job of each
//! waiting key in turn. Where the OS refuses a thread, the key waits as where every thread is
//! busy, for the threads running, and its job runs where it is handed over only where none runs.
//! What a release of the platform's may hand over ([`Worker::drop_from_release`]) never does:
//! where no thread runs to take it, the process ends at the refused spawn, as core's threads do.
//! A worker made with a bound ([`Worker::bounded`]) holds at most that many jobs waiting, every
//! key's: a hand-over that finds that many waits, on its own thread, until one is taken, and is
//! counted (logged at debug).
//! - The surface worker's (`reims-vgpu.graphics-surfaces-<i>`) key is a block's offset: a
//!   `SURFACE_PAGES` and a `BUFFER_OVER_PAGES` handed over (a pages block's first, or one behind
//!   its block's or its context's still being made) are their block's. A pages block's view made
//!   after its `SURFACE_PAGES`' answer goes on to the views worker, and a job of the block's that
//!   finds one of its block's there runs behind it there ([`Worker::behind`]). A `Managed`
//!   buffer's CPU copy's buffer, which the platform's release of its import of the bytes, which
//!   drops no handle of the platform's, hands over (`managed`), is under a key of its own
//!   (`surface_pages::TEARDOWN`).
//! - The views' let-go worker's (`reims-vgpu.graphics-views-let-go-<i>`, `views_let_go`) key is
//!   a block's offset: a released block's views, and an over-view buffer's drop at its destroy,
//!   are their block's, or the buffer's id's where it has none, so a block's buffers go before its
//!   release's views. A view's mapping, let go of there wherever the view's last hold goes, is
//!   under a key of its own (`surface_pages::TEARDOWN`), and the cached views the views' cache's
//!   age lets go of under one more (`surface_pages::AGED`). Its jobs and the views they hold are
//!   bounded (`views_let_go`, "The bound"). They were the surface worker's: a burst of them held
//!   its four threads while `SURFACE_PAGES` waited behind them.
//! - The views worker's (`reims-vgpu.graphics-views-<i>`) key is a block's offset: a pages
//!   block's view made after its `SURFACE_PAGES`' answer (`IMPORT_ADDRESSES_LATER`), which holds
//!   the block's settle until it is made, and behind it the block's later jobs from the surface
//!   worker, a `BUFFER_OVER_PAGES` or the block's next `SURFACE_PAGES`, which then makes its view
//!   itself. A view's mapping and import took up to 351 ms on an RTX 3090's boot (12-02), and on
//!   the surface worker's threads other blocks' `SURFACE_PAGES` waited for a thread behind them,
//!   their answers up to 133 ms. Its bound is the decoder's `VIEWS_WAITING`: a surface worker's
//!   thread that finds that many waits for room.
//! - The let-go worker's (`reims-vgpu.graphics-let-go-<i>`) key is a block's offset: a block's
//!   device cache is let go of there, at its release or once the block is named again without
//!   one, in its block's order. Those drops are off the surface worker's threads: a session's
//!   video caches, released together, take a while each to go (a Direct3D 11 target pair's
//!   flushes, `drawn`), and a `SURFACE_PAGES` handed over behind them would wait for a thread
//!   until they were done. They answer nothing, and no job waits for them. A display that showed
//!   a cached surface's texture over a released block hands what it held over the block there
//!   too, once its own copy shows in its place, and that job then runs the release's answer
//!   (`super::LetGoAfter`); it waits for nothing either.
//! - The ICB worker's (`reims-vgpu.icb-create-<i>`) key is the buffer's context: a process's
//!   `ICB_CREATE`s are made in its ring order, other processes' beside them.
//! - The closes' worker's (`reims-vgpu.graphics-closes-<i>`) key is the closed context: a
//!   `CONTEXT_CLOSE` lets go of its objects there, and is answered after them, other processes'
//!   closes beside it.
//! - The into-pages worker's (`reims-vgpu.graphics-into-pages-<i>`) key is a block's offset: a
//!   staged copy out of its cache, its command buffer completed, moves into its pages there and
//!   lands, answering what waited for it (`surface_cache`, "Staged copies"), in the order its
//!   block's copies completed, other blocks' beside it. It waits for nothing.
//! - The staged copies' kept pieces' worker's (`reims-vgpu.graphics-staging-pieces-<i>`) jobs share
//!   one key: the pieces made ahead of the copies, one at a time (`surface_cache`, "Staged
//!   copies"), waiting for nothing and answering nothing.
//! - The video caches' spare surfaces' worker's (`reims-vgpu.graphics-drawn-spares-<i>`, on
//!   Windows) jobs share one key: the spare surfaces over Direct3D 11 textures an ask hands over,
//!   made ahead one at a time (`surface_cache`'s `exported` and `spares`), each under the reset
//!   gate held shared, waiting for no key's job and answering nothing.
//!
//! **No job waits for another key's.** A job waits only for jobs of its own key, which were handed
//! over before it and are done when it runs: a `BUFFER_OVER_PAGES` waits for its block's
//! `SURFACE_PAGES` ([`Unsettled::wait`]), and a `SURFACE_PAGES` waits for no job
//! ([`Worker::submit_waitless`]); a debug build checks it where a wait would block. Before it is
//! carried out, a `SURFACE_PAGES` waits only for the copies into its pages
//! (`GraphicsDecoder::wait_copies_into`), each wait 10 s at most, logged where the copy is still
//! in flight after: a make in place's copy of its block's pages out and back, and each copy of a
//! released block's device cache into them. So jobs waiting for a
//! thread never wait for each other, and the cap cannot deadlock: a thread those copy waits hold
//! goes on within their bounds. A surface worker's job that hands a job to the views worker may
//! wait there for room; the views worker's jobs wait for no job of the surface worker's and hand
//! none to the views worker (a `SURFACE_PAGES` run there makes its view itself), so that wait ends.
//!
//! **A pages block's context.** A pages block's `SURFACE_PAGES` is counted under its context's key
//! too ([`Unsettled::begin_grouped`]), until its view is made. The context's `CONTEXT_CLOSE` waits
//! for that key on its lane before it takes the context's views out, as the kext takes back the pages
//! of a block whose maker left its wait for the answer, with no release, once the close is
//! answered. The close has set the context's events past every value by then, so no command buffer
//! such a job waits for waits for the close. A reset takes the views out without that wait: it
//! holds the gate the jobs take.
//! The wait has no bound here. The kext bounds the process's end: a close not answered in 10 s
//! (`kCloseAnswerMs`) lets the process go, and what its context held stays the device's until the
//! answer comes. Other contexts' messages are on lanes of their own and go on.
//!
//! **From the control thread.** A small pages block's `SURFACE_PAGES` with nothing before it comes
//! from ring 0's control thread itself ([`Worker::try_submit_waitless`]), where a thread is idle and
//! each lock is free at a try: that thread waits for nothing, starts no thread and runs no job. One
//! refused goes to its block's lane as if it had not been offered.
//!
//! What the keys keep of a single thread's order:
//! - A doorbell's thread asks as before ([`Unsettled::try_any`]): the unsettled keys and their
//!   counts are those of a single thread.
//! - A pages block's jobs go in ring order: its `SURFACE_PAGES` and its `BUFFER_OVER_PAGES` share
//!   its key, so the buffer is made after the views, and a later `SURFACE_PAGES` of the block waits
//!   for its buffers before it is handed over. A job of the block's that finds one of its block's
//!   on the views worker runs behind it there, so the order holds across the two workers.
//! - A message of another context that names a shared block waits for the block on its own ring-0
//!   lane or queue ring, never on a worker's thread.
//! - Each job still takes the reset gate and checks its begin's count of resets, or its poster's
//!   epoch, itself, so where the device was reset since, it carries nothing out, on whichever
//!   thread runs it.
//!
//! Two `BUFFER_OVER_PAGES` of one context on different blocks may be made in either order: no
//! answer orders them, their objects and GPU addresses are the guest's and distinct, and every
//! later message of the context waits until both are made (the context's [`Unsettled`] count).

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use reims_vgpu_graphics::keep::{KEEP, Keep};
use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_vulkan::core::platform::os::MonoTime;
use reims_vgpu_vulkan::core::raise::death::{DeathId, DeathKind, fatal_with_detail};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};

/// The most threads a [`Worker`] runs.
pub(crate) const POOL_THREADS: usize = 4;

/// A job of a [`Worker`]'s.
pub(crate) type Job = Box<dyn FnOnce() + Send>;

/// The call a refused thread ends the process at, as core's threads name it.
#[cfg(not(windows))]
const SPAWN: &str = "pthread_create";
#[cfg(windows)]
const SPAWN: &str = "CreateThread";

thread_local! {
    /// The key of the worker job this thread runs, and whether the job may wait for it; `None`
    /// outside a job (the module doc, "No job waits for another key's").
    static TURN: Cell<Option<(u64, bool)>> = const { Cell::new(None) };
}

/// A job's turn on its thread ([`TURN`]); its drop gives the thread back the turn it ran before.
struct Turn(Option<(u64, bool)>);

impl Turn {
    fn enter(key: u64, may_wait: bool) -> Turn {
        Turn(TURN.replace(Some((key, may_wait))))
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        TURN.set(self.0);
    }
}

/// Runs `job` in a turn of `key` that waits for nothing (the module doc, "No job waits for
/// another key's"), as a debug build checks: a job of `key`'s, on whichever worker runs it.
pub(crate) fn waitless<R>(key: u64, job: impl FnOnce() -> R) -> R {
    let _turn = Turn::enter(key, false);
    job()
}

/// Whether this thread runs a worker's job ([`TURN`]): a hand-over to the views' let-go worker
/// that may wait for its room is never made there (`views_let_go`).
pub(crate) fn in_job() -> bool {
    TURN.get().is_some()
}

/// The library's threads named `<name>-<i>`, at most [`POOL_THREADS`] of them, that run the jobs
/// handed over under each key one at a time, in the order handed over, inside a library entry (the
/// module doc, "Keys"). Its drop ends the threads once the jobs handed over are done, without
/// waiting for them.
pub(crate) struct Worker {
    shared: Arc<Shared>,
}

/// What a worker's threads share.
struct Shared {
    name: &'static str,
    /// How long a thread waits for a job before it ends: [`KEEP`], but in the tests.
    keep: Keep,
    state: Mutex<State>,
    /// The keys whose job found every thread busy.
    cap_hits: AtomicU64,
    /// The most jobs that wait at once, where the worker has a bound ([`Worker::bounded`]): a
    /// hand-over that finds that many waits for room.
    most_waiting: Option<usize>,
    /// Signalled as a waiting job is taken, where the worker has a bound.
    room: Condvar,
    /// The hand-overs that waited for room.
    room_waits: AtomicU64,
    /// A thread could not be started (logged once).
    refused: AtomicBool,
    /// Signalled as a key's last job ends ([`Worker::flush`]).
    done: Condvar,
    /// Holds the threads before each job while shut (tests only).
    #[cfg(test)]
    gate: Gate,
    /// No thread is started while set, as where the OS refuses them (tests only).
    #[cfg(test)]
    refuse: AtomicBool,
}

/// A worker's keys and threads.
#[derive(Default)]
struct State {
    /// Each key with a job waiting or running.
    keys: HashMap<u64, Jobs>,
    /// How many jobs wait, every key's.
    waiting: usize,
    /// The keys with a job waiting and none running, in the order they take their turns.
    ready: VecDeque<u64>,
    /// Which of the threads' names are taken, a thread's for its life.
    named: [bool; POOL_THREADS],
    /// The threads waiting for a key's job, the one that went idle last at the end: a key's job
    /// wakes it first, taking it out.
    idle: Vec<Arc<Idler>>,
    /// The threads woken for a key's job that have not yet taken the lock again.
    woken: usize,
    /// The worker is gone: its threads end once no job waits.
    closed: bool,
    /// How many threads were made, and how many ended (tests only).
    #[cfg(test)]
    made: usize,
    #[cfg(test)]
    gone: usize,
}

/// A worker's thread waiting for a job ([`State::idle`]).
#[derive(Default)]
struct Idler {
    /// A key's job came for it, or the worker went.
    wake: Condvar,
}

/// A key's jobs: those not yet taken, in the order handed over, and whether one runs.
#[derive(Default)]
struct Jobs {
    waiting: VecDeque<Job>,
    running: bool,
}

impl State {
    /// Takes `key`'s next job, and counts it running.
    fn take(&mut self, key: u64) -> Option<Job> {
        let jobs = self.keys.get_mut(&key)?;
        let job = jobs.waiting.pop_front()?;
        jobs.running = true;
        self.waiting -= 1;
        Some(job)
    }

    /// A job of `key` ended: the key waits for its next turn where it has a job left, and is
    /// forgotten where it has none. Whether it has one.
    fn ended(&mut self, key: u64) -> bool {
        let Some(jobs) = self.keys.get_mut(&key) else {
            return false;
        };
        jobs.running = false;
        if jobs.waiting.is_empty() {
            self.keys.remove(&key);
            return false;
        }
        true
    }
}

impl Worker {
    /// A worker whose threads are named `name-<i>`.
    pub(crate) fn new(name: &'static str) -> Self {
        Worker::with_keep(name, Keep::new(KEEP))
    }

    /// [`Self::new`], at most `most` of whose jobs wait at once: a hand-over that finds that many
    /// waits, on the thread that hands it over, until one is taken (the module doc, "Keys").
    pub(crate) fn bounded(name: &'static str, most: usize) -> Self {
        Worker::made(name, Keep::new(KEEP), Some(most))
    }

    /// [`Self::new`], whose threads end once they have waited `keep` with nothing to do.
    fn with_keep(name: &'static str, keep: Keep) -> Self {
        Worker::made(name, keep, None)
    }

    /// A worker of `name`, its threads' `keep`, and its bound on the jobs waiting.
    fn made(name: &'static str, keep: Keep, most_waiting: Option<usize>) -> Self {
        Worker {
            shared: Arc::new(Shared {
                name,
                keep,
                state: Mutex::new(State::default()),
                cap_hits: AtomicU64::new(0),
                most_waiting,
                room: Condvar::new(),
                room_waits: AtomicU64::new(0),
                refused: AtomicBool::new(false),
                done: Condvar::new(),
                #[cfg(test)]
                gate: Gate::default(),
                #[cfg(test)]
                refuse: AtomicBool::new(false),
            }),
        }
    }

    /// Hands `job` over under `key`: it runs after the jobs handed over under `key` before it.
    pub(crate) fn submit(&self, key: u64, job: Job) {
        self.hand_over(key, job, true);
    }

    /// [`Self::submit`]; `here` is whether the job may run where it is handed over, where the OS
    /// refuses a thread and none runs. Where it may not, the process ends there.
    fn hand_over(&self, key: u64, job: Job, here: bool) {
        self.hand_over_in(self.shared.state.lock(), key, job, here);
    }

    /// Runs `job` behind the jobs of `key` this worker holds, waiting or running, handed over
    /// as [`Self::submit`] does; where it holds none, here, at once. Its argument says which:
    /// true where it runs on the worker. The check and the hand-over are one step, so a job of
    /// the key that ends meanwhile is still before it.
    pub(crate) fn behind(&self, key: u64, job: impl FnOnce(bool) + Send + 'static) {
        let state = self.shared.state.lock();
        if !state.keys.contains_key(&key) {
            drop(state);
            job(false);
            return;
        }
        self.hand_over_in(state, key, Box::new(move || job(true)), true);
    }

    /// [`Self::hand_over`], under the lock of the worker's state, `state`, which it lets go of.
    fn hand_over_in(&self, state: MutexGuard<'_, State>, key: u64, job: Job, here: bool) {
        let shared = &self.shared;
        let mut state = self.room(state, key);
        state.waiting += 1;
        let jobs = state.keys.entry(key).or_default();
        jobs.waiting.push_back(job);
        if jobs.running || jobs.waiting.len() > 1 {
            // The key's turn is to come.
            return;
        }
        state.ready.push_back(key);
        if let Some(idler) = state.idle.pop() {
            state.woken += 1;
            drop(state);
            idler.wake.notify_one();
            return;
        }
        let Some(index) = state.named.iter().position(|taken| !taken) else {
            drop(state);
            let hits = shared.cap_hits.fetch_add(1, Ordering::Relaxed) + 1;
            log::debug!(
                "{}: a job of key {key:#x} waits for one of the {POOL_THREADS} threads, all busy \
                 ({hits} such waits)",
                shared.name
            );
            return;
        };
        state.named[index] = true;
        #[cfg(test)]
        {
            state.made += 1;
        }
        drop(state);
        let Err(e) = shared.start(index) else {
            return;
        };
        if !shared.refused.swap(true, Ordering::Relaxed) {
            log::warn!(
                "{}-{index} could not be started ({e}): a job waits for the threads running, \
                 and runs where it is handed over where none runs",
                shared.name
            );
        }
        let mut state = shared.state.lock();
        state.named[index] = false;
        #[cfg(test)]
        {
            state.made -= 1;
        }
        // A thread that runs takes the key's turn once its job ends, as where every thread is
        // busy: every named thread looks at the waiting keys before it ends (`work`).
        if state.named.iter().any(|&taken| taken) {
            return;
        }
        // Unless a thread took it meanwhile.
        let Some(at) = state.ready.iter().position(|&k| k == key) else {
            return;
        };
        if !here {
            drop(state);
            fatal_with_detail(
                DeathId::Platform {
                    kind: DeathKind::Abort,
                    call: SPAWN,
                },
                &format!(
                    "{}-{index} could not be started ({e}), and no thread of the worker's runs to \
                     let go of what a release handed over",
                    shared.name
                ),
            );
        }
        state.ready.remove(at);
        let mut job = state.take(key);
        drop(state);
        shared.taken();
        while let Some(next) = job {
            {
                let _turn = Turn::enter(key, true);
                crate::entry::run(next);
            }
            let mut state = shared.state.lock();
            job = if state.ended(key) {
                state.take(key)
            } else {
                None
            };
            if job.is_none() {
                shared.done.notify_all();
            }
            drop(state);
            shared.taken();
        }
    }

    /// `state`, once a job may be handed over: at once, but on a worker with a bound
    /// ([`Self::bounded`]) that many jobs wait, once one is taken. A wait is counted, and logged
    /// at debug.
    fn room<'a>(&self, mut state: MutexGuard<'a, State>, key: u64) -> MutexGuard<'a, State> {
        let shared = &self.shared;
        let Some(most) = shared.most_waiting else {
            return state;
        };
        if state.waiting < most {
            return state;
        }
        let waits = shared.room_waits.fetch_add(1, Ordering::Relaxed) + 1;
        log::debug!(
            "{}: a job of key {key:#x} waits for room, {most} jobs waiting ({waits} such waits)",
            shared.name
        );
        while state.waiting >= most {
            shared.room.wait(&mut state);
        }
        state
    }

    /// [`Self::submit`], for a job that waits for nothing (the module doc, "No job waits for
    /// another key's"), as a debug build checks.
    pub(crate) fn submit_waitless(&self, key: u64, job: Job) {
        self.submit(key, Box::new(move || waitless(key, job)));
    }

    /// Offer to an existing idle thread only. No blocking lock, room wait, spawn,
    /// refusal fallback or execution on the calling thread. Prepare runs only after
    /// checking there is room, with the queue locked, and must only try its locks.
    pub(crate) fn try_submit_waitless(
        &self,
        key: u64,
        prepare: impl FnOnce() -> Option<Job>,
    ) -> bool {
        let shared = &self.shared;
        let Some(state) = shared.state.try_lock() else {
            return false;
        };
        if shared.most_waiting.is_some()
            || state.closed
            || state.idle.is_empty()
            || state.keys.contains_key(&key)
        {
            return false;
        }
        let Some(job) = prepare() else {
            return false;
        };
        // The same lock protects the idler until hand_over_in wakes it. The worker
        // is unbounded and this is the first job of the key.
        self.hand_over_in(state, key, Box::new(move || waitless(key, job)), true);
        true
    }

    /// Lets `value` go on a thread, under `key`, in a refusal scope, as object `id`'s release
    /// ([`super::drop_refused`]).
    pub(crate) fn drop_later<T: Send + 'static>(&self, key: u64, id: u64, value: T) {
        self.submit(key, Box::new(move || super::drop_refused(id, value)));
    }

    /// [`Self::drop_later`], for a value whose last hold may go inside a release of the
    /// platform's (a deallocator's), which must drop no handle of the platform's: it is never let
    /// go of where it is handed over. Where the OS refuses a thread and the worker runs none, the
    /// process ends here, at the refused spawn.
    pub(crate) fn drop_from_release<T: Send + 'static>(&self, key: u64, id: u64, value: T) {
        self.hand_over(key, Box::new(move || super::drop_refused(id, value)), false);
    }

    /// The jobs that found every thread busy and waited for one (tests only).
    #[cfg(test)]
    pub(crate) fn cap_hits(&self) -> u64 {
        self.shared.cap_hits.load(Ordering::Relaxed)
    }

    /// The hand-overs that waited for room (tests only).
    #[cfg(test)]
    pub(crate) fn room_waits(&self) -> u64 {
        self.shared.room_waits.load(Ordering::Relaxed)
    }

    /// How many threads wait for a job, and how many were made and ended (tests only).
    #[cfg(test)]
    fn counts(&self) -> (usize, usize, usize) {
        let state = self.shared.state.lock();
        (state.idle.len(), state.made, state.gone)
    }

    /// The threads running (tests only).
    #[cfg(test)]
    pub(crate) fn threads(&self) -> usize {
        self.shared
            .state
            .lock()
            .named
            .iter()
            .filter(|&&n| n)
            .count()
    }

    /// Shuts the gate: no thread starts a job until it opens (tests only).
    #[cfg(test)]
    pub(crate) fn hold(&self) {
        *self.shared.gate.shut.lock() = true;
    }

    /// Opens the gate (tests only).
    #[cfg(test)]
    pub(crate) fn release(&self) {
        *self.shared.gate.shut.lock() = false;
        self.shared.gate.opened.notify_all();
    }

    /// Has every later start of a thread refused, as where the OS refuses them, or no longer
    /// (tests only).
    #[cfg(test)]
    pub(crate) fn refuse_threads(&self, refuse: bool) {
        self.shared.refuse.store(refuse, Ordering::Relaxed);
    }

    /// Waits until no job of any key waits or runs: the device's reset, for the closes' worker's
    /// jobs before it ([`super::GraphicsDecoder::closes_let_go`]).
    pub(crate) fn flush(&self) {
        let mut state = self.shared.state.lock();
        while !state.keys.is_empty() {
            self.shared.done.wait(&mut state);
        }
    }

    /// [`Self::flush`], while `within`, asked again as it waits, answers some time left; whether
    /// no job of any key waits or runs.
    pub(crate) fn flush_within(&self, within: &dyn Fn() -> std::time::Duration) -> bool {
        let mut state = self.shared.state.lock();
        while !state.keys.is_empty() {
            let left = within().min(super::TAKEN_WITHIN_SLICE);
            if left.is_zero() {
                return false;
            }
            let _ = self.shared.done.wait_for(&mut state, left);
        }
        true
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let idle = {
            let mut state = self.shared.state.lock();
            state.closed = true;
            let idle = std::mem::take(&mut state.idle);
            state.woken += idle.len();
            idle
        };
        for idler in idle {
            idler.wake.notify_one();
        }
    }
}

impl Shared {
    /// A waiting job was taken: one hand-over waiting for room ([`Worker::room`]) may go on.
    fn taken(&self) {
        if self.most_waiting.is_some() {
            self.room.notify_one();
        }
    }

    /// Starts the worker's thread `index`, whose name the caller took ([`State::named`]). Err
    /// where the OS refuses it, or, in the tests, where they refuse it (`Worker::refuse_threads`).
    fn start(self: &Arc<Self>, index: usize) -> std::io::Result<()> {
        #[cfg(test)]
        if self.refuse.load(Ordering::Relaxed) {
            return Err(std::io::Error::other("refused by the test"));
        }
        let shared = Arc::clone(self);
        crate::singleton::start_waited(format!("{}-{index}", self.name), move || {
            work(&shared, index)
        })
        .map(drop)
    }
}

/// A worker's thread `index`: runs a job of each waiting key in turn, and ends once it has waited
/// the worker's keep with nothing to do, or the worker is gone and no job waits.
fn work(shared: &Shared, index: usize) {
    let me = Arc::new(Idler::default());
    let mut state = shared.state.lock();
    loop {
        if let Some(key) = state.ready.pop_front() {
            let Some(job) = state.take(key) else {
                continue;
            };
            drop(state);
            shared.taken();
            #[cfg(test)]
            shared.gate.pass();
            {
                let _turn = Turn::enter(key, true);
                crate::entry::run(job);
            }
            state = shared.state.lock();
            if state.ended(key) {
                state.ready.push_back(key);
            } else {
                shared.done.notify_all();
            }
            continue;
        }
        if state.closed {
            break;
        }
        // Its wait's start read under the lock it joins the idle under, so a test that sees it
        // there and moves the clock moves it past the start.
        state.idle.push(Arc::clone(&me));
        let since = shared.keep.now();
        let mut kept = false;
        while !kept && state.idle.iter().any(|idler| Arc::ptr_eq(idler, &me)) {
            kept = shared.keep.wait(&me.wake, &mut state, since);
        }
        // Still among the idle where no job or the worker's end woke it.
        if let Some(at) = state.idle.iter().rposition(|idler| Arc::ptr_eq(idler, &me)) {
            state.idle.remove(at);
        } else {
            state.woken = state.woken.saturating_sub(1);
        }
        // Gone, unless a key waits that no thread was woken for: one that was takes it.
        if kept && state.ready.len() <= state.woken {
            break;
        }
    }
    state.named[index] = false;
    #[cfg(test)]
    {
        state.gone += 1;
    }
}

/// A worker's gate (tests only): shut, no thread starts a job.
#[cfg(test)]
#[derive(Default)]
struct Gate {
    shut: Mutex<bool>,
    opened: Condvar,
}

#[cfg(test)]
impl Gate {
    fn pass(&self) {
        let mut shut = self.shut.lock();
        while *shut {
            self.opened.wait(&mut shut);
        }
    }
}

/// The keys whose job was handed to a worker and is not yet done, each with how many of them.
#[derive(Default)]
pub(crate) struct Unsettled {
    #[cfg(test)]
    pub(crate) saw_wait: AtomicBool,
    keys: Mutex<HashMap<u64, u32>>,
    /// Signalled as each settles.
    settled: Condvar,
    /// How many there are, read without the lock where there are none.
    count: AtomicUsize,
}

impl Unsettled {
    /// `key` is unsettled until the returned [`Settle`] drops; `resets` is the caller's count of
    /// the device's resets, and `begun` the time.
    pub(crate) fn begin(self: &Arc<Self>, key: u64, resets: u64, begun: MonoTime) -> Settle {
        self.begin_grouped(key, resets, begun, None)
    }

    /// The optional group counts jobs across keys. The block and its group
    /// become visible under the same lock and leave together at settlement.
    pub(crate) fn begin_grouped(
        self: &Arc<Self>,
        key: u64,
        resets: u64,
        begun: MonoTime,
        group: Option<u64>,
    ) -> Settle {
        self.begun(&mut self.keys.lock(), key, resets, begun, group)
    }

    /// Starts the first job of a key without waiting. A refused offer leaves
    /// neither a marker nor a settle for the control thread to drop.
    pub(crate) fn try_begin(
        self: &Arc<Self>,
        key: u64,
        resets: u64,
        begun: MonoTime,
        group: Option<u64>,
    ) -> Option<Settle> {
        let mut keys = self.keys.try_lock()?;
        if keys.contains_key(&key) {
            return None;
        }
        // Other blocks of the same group may be in flight.
        Some(self.begun(&mut keys, key, resets, begun, group))
    }

    fn begun(
        self: &Arc<Self>,
        keys: &mut HashMap<u64, u32>,
        key: u64,
        resets: u64,
        begun: MonoTime,
        group: Option<u64>,
    ) -> Settle {
        *keys.entry(key).or_insert(0) += 1;
        if let Some(group) = group {
            *keys.entry(group).or_insert(0) += 1;
        }
        self.count.fetch_add(1, Ordering::AcqRel);
        Settle {
            unsettled: Arc::clone(self),
            key,
            group,
            resets,
            begun,
            asked: None,
        }
    }

    /// Waits for every job of `key` begun before now to be done. Called with no lock held that a
    /// job takes; on a worker's thread, only by a job of `key` that may wait (checked in a debug
    /// build, the module doc's "No job waits for another key's").
    pub(crate) fn wait(&self, key: u64) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut keys = self.keys.lock();
        if keys.contains_key(&key)
            && let Some((own, may_wait)) = TURN.get()
        {
            debug_assert!(
                may_wait,
                "a job of key {own:#x} that waits for nothing waits for key {key:#x}"
            );
            debug_assert!(
                own == key,
                "a job of key {own:#x} waits for key {key:#x}, another key's"
            );
        }
        let began = reims_vgpu_vulkan::core::long_waits::begin();
        let mut open = OpenWait::new("surface-worker");
        while keys.contains_key(&key) {
            #[cfg(test)]
            self.saw_wait.store(true, Ordering::Release);
            open.wait(&self.settled, &mut keys, |keys| {
                let count = keys.len();
                format!("a job handed to a worker for {key:#x}, of {count} keys with one")
            });
        }
        drop(keys);
        began.end("surface-worker");
    }
    /// Whether any of `keys` is unsettled.
    pub(crate) fn any(&self, mut keys: impl Iterator<Item = u64>) -> bool {
        if self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let unsettled = self.keys.lock();
        keys.any(|k| unsettled.contains_key(&k))
    }

    /// [`Self::any`], for a thread that waits for nothing and allocates nothing (a doorbell's, the
    /// guest's vCPU): `None` where the keys are held elsewhere, their lock only tried.
    pub(crate) fn try_any(&self, mut keys: impl Iterator<Item = u64>) -> Option<bool> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Some(false);
        }
        let unsettled = self.keys.try_lock()?;
        Some(keys.any(|k| unsettled.contains_key(&k)))
    }
}

/// A job begun and not yet done ([`Unsettled::begin`]); its drop settles its key.
pub(crate) struct Settle {
    unsettled: Arc<Unsettled>,
    key: u64,
    group: Option<u64>,
    /// The caller's count of the device's resets at the begin.
    pub(crate) resets: u64,
    /// When it was begun.
    pub(crate) begun: MonoTime,
    /// When its message was taken up before the begin, where its caller stamped it: a
    /// `SURFACE_PAGES`' on ring 0, which its debug line times the wait before the begin from.
    pub(crate) asked: Option<MonoTime>,
}

impl Drop for Settle {
    fn drop(&mut self) {
        let mut keys = self.unsettled.keys.lock();
        for key in [Some(self.key), self.group].into_iter().flatten() {
            if let Some(n) = keys.get_mut(&key) {
                *n -= 1;
                if *n == 0 {
                    keys.remove(&key);
                }
            }
        }
        self.unsettled.count.fetch_sub(1, Ordering::AcqRel);
        drop(keys);
        self.unsettled.settled.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use reims_vgpu_graphics::keep::TestClock;

    use super::*;

    /// A worker runs a key's jobs in the order they are handed over, on its own thread, and holds
    /// them while its gate is shut
    #[test]
    fn a_worker_runs_its_jobs_in_order_on_its_thread() {
        let worker = Worker::new("reims-vgpu.test-worker");
        let seen = Arc::new(Mutex::new(Vec::new()));
        worker.hold();
        for i in 0..3 {
            let seen = Arc::clone(&seen);
            worker.submit(
                7,
                Box::new(move || {
                    let name = std::thread::current().name().map(str::to_owned);
                    seen.lock().push((i, name));
                }),
            );
        }
        std::thread::sleep(Duration::from_millis(20));
        assert!(seen.lock().is_empty(), "held");
        worker.release();
        worker.flush();
        let name = Some("reims-vgpu.test-worker-0".to_owned());
        assert_eq!(
            *seen.lock(),
            [(0, name.clone()), (1, name.clone()), (2, name)]
        );
    }

    /// A job that ends when `go` is sent to, or dropped, after it tells `started` it began.
    fn blocking(started: &mpsc::Sender<u64>, key: u64) -> (Job, mpsc::Sender<()>) {
        let (go, wait) = mpsc::channel::<()>();
        let started = started.clone();
        let job = Box::new(move || {
            let _ = started.send(key);
            let _ = wait.recv();
        });
        (job, go)
    }

    /// Several blocks and repeated registrations share a close group.
    /// Settling another group and settling one of a key's jobs are independent.
    #[test]
    fn private_pages_groups_release_only_at_the_last_job() {
        let jobs = Arc::new(Unsettled::default());
        let now = MonoTime::from_nanos(1);
        let (a, b) = (101, 102);
        let held = |key| jobs.any(std::iter::once(key));
        let first = jobs.begin_grouped(1, 0, now, Some(a));
        assert!(jobs.try_begin(1, 0, now, Some(b)).is_none());
        assert!(!held(b));
        let second = jobs.try_begin(2, 0, now, Some(a)).unwrap();
        let same = jobs.begin_grouped(1, 0, now, Some(a));
        let other = jobs.begin_grouped(3, 0, now, Some(b));
        assert!(held(a) && held(b) && held(1) && held(2) && held(3));
        drop(first);
        drop(other);
        assert!(held(a) && held(1) && held(2));
        assert!(!held(b) && !held(3));
        drop(same);
        assert!(held(a) && !held(1) && held(2));
        drop(second);
        assert!(!held(a) && !held(2));
        assert!(jobs.keys.lock().is_empty());
    }

    /// A key whose job never ends holds its own later jobs, not another key's
    #[test]
    fn a_key_whose_job_hangs_holds_no_other_keys_jobs() {
        let worker = Worker::new("reims-vgpu.test-worker");
        let (started, begun) = mpsc::channel();
        let (job, go) = blocking(&started, 1);
        worker.submit(1, job);
        assert_eq!(begun.recv_timeout(Duration::from_secs(5)), Ok(1));
        let ran = Arc::new(Mutex::new(Vec::new()));
        for i in 0..100 {
            let ran = Arc::clone(&ran);
            worker.submit(1, Box::new(move || ran.lock().push(i)));
        }
        let (b, b_ran) = mpsc::channel();
        worker.submit(
            2,
            Box::new(move || {
                let _ = b.send(());
            }),
        );
        assert_eq!(
            b_ran.recv_timeout(Duration::from_secs(5)),
            Ok(()),
            "key 2 runs"
        );
        assert!(ran.lock().is_empty(), "key 1's jobs wait for its first");
        drop(go);
        worker.flush();
        assert_eq!(*ran.lock(), (0..100).collect::<Vec<_>>());
    }

    /// With every thread busy on a key of its own, another key's job waits for the first thread
    /// free, counted as a cap hit, then runs
    #[test]
    fn a_key_waits_for_a_free_thread_once_every_thread_is_busy() {
        let worker = Worker::new("reims-vgpu.test-worker");
        let (started, begun) = mpsc::channel();
        let mut goes = Vec::new();
        for key in 0..POOL_THREADS as u64 {
            let (job, go) = blocking(&started, key);
            worker.submit(key, job);
            goes.push(go);
        }
        for _ in 0..POOL_THREADS {
            begun.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        assert_eq!(worker.threads(), POOL_THREADS);
        assert_eq!(worker.cap_hits(), 0);
        let (fifth, fifth_ran) = mpsc::channel();
        worker.submit(
            99,
            Box::new(move || {
                let _ = fifth.send(());
            }),
        );
        assert_eq!(worker.cap_hits(), 1);
        assert_eq!(
            fifth_ran.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "no thread is free"
        );
        assert_eq!(worker.threads(), POOL_THREADS, "no thread past the cap");
        drop(goes.remove(2));
        assert_eq!(fifth_ran.recv_timeout(Duration::from_secs(5)), Ok(()));
        drop(goes);
        worker.flush();
    }

    /// Where the OS refuses a thread, a key's job waits for the threads running, as where every
    /// thread is busy, and runs on one once its job ends, not where it is handed over
    #[test]
    fn a_job_whose_thread_is_refused_waits_for_a_running_thread() {
        let worker = Worker::new("reims-vgpu.test-worker");
        let (started, begun) = mpsc::channel();
        let (job, go) = blocking(&started, 1);
        worker.submit(1, job);
        assert_eq!(begun.recv_timeout(Duration::from_secs(5)), Ok(1));
        worker.refuse_threads(true);
        let (ran, wait) = mpsc::channel();
        worker.submit(
            2,
            Box::new(move || {
                let _ = ran.send(std::thread::current().name().map(str::to_owned));
            }),
        );
        assert_eq!(
            wait.try_recv(),
            Err(mpsc::TryRecvError::Empty),
            "not run where handed over"
        );
        assert_eq!(worker.threads(), 1, "no thread started");
        drop(go);
        assert_eq!(
            wait.recv_timeout(Duration::from_secs(5)),
            Ok(Some("reims-vgpu.test-worker-0".to_owned()))
        );
        worker.flush();
    }

    /// Where the OS refuses a thread and the worker runs none, a key's job runs where it is handed
    /// over
    #[test]
    fn a_job_whose_thread_is_refused_runs_where_handed_over_where_none_runs() {
        let worker = Worker::new("reims-vgpu.test-worker");
        worker.refuse_threads(true);
        let (ran, wait) = mpsc::channel();
        worker.submit(
            3,
            Box::new(move || {
                let _ = ran.send(std::thread::current().id());
            }),
        );
        assert_eq!(wait.try_recv(), Ok(std::thread::current().id()));
        assert_eq!(worker.threads(), 0);
        worker.flush();
    }

    /// Where the OS refuses a thread and the worker runs none, what a release hands over ends the
    /// process at the refused spawn, never let go of where it is handed over; with a thread
    /// running, it waits for that thread
    #[test]
    fn a_release_s_drop_whose_thread_is_refused_ends_the_process_where_none_runs() {
        use reims_vgpu_vulkan::core::raise::death::DeathSite;
        use reims_vgpu_vulkan::core::testkit::capture::catch_death;

        /// Says when it is dropped, and where.
        struct Sends(mpsc::Sender<Option<String>>);
        impl Drop for Sends {
            fn drop(&mut self) {
                let _ = self
                    .0
                    .send(std::thread::current().name().map(str::to_owned));
            }
        }
        let worker = Worker::new("reims-vgpu.test-worker");
        worker.refuse_threads(true);
        let (gone, went) = mpsc::channel();
        assert_eq!(
            catch_death(|| worker.drop_from_release(5, 0, Sends(gone.clone()))),
            Err(DeathSite {
                kind: DeathKind::Abort,
                file: SPAWN,
                line: 0
            })
        );
        assert_eq!(
            went.try_recv(),
            Err(mpsc::TryRecvError::Empty),
            "not let go of where handed over"
        );
        let worker = Worker::new("reims-vgpu.test-worker");
        let (started, begun) = mpsc::channel();
        let (job, go) = blocking(&started, 1);
        worker.submit(1, job);
        assert_eq!(begun.recv_timeout(Duration::from_secs(5)), Ok(1));
        worker.refuse_threads(true);
        worker.drop_from_release(5, 0, Sends(gone));
        assert_eq!(went.try_recv(), Err(mpsc::TryRecvError::Empty), "waits");
        drop(go);
        assert_eq!(
            went.recv_timeout(Duration::from_secs(5)),
            Ok(Some("reims-vgpu.test-worker-0".to_owned()))
        );
        worker.flush();
    }

    /// Each key's jobs run one at a time in the order handed over, while the keys' jobs run beside
    /// each other on several threads
    #[test]
    fn each_keys_jobs_run_one_at_a_time_in_handed_order() {
        const KEYS: u64 = 6;
        let worker = Worker::new("reims-vgpu.test-worker");
        let ran: Arc<Mutex<HashMap<u64, Vec<u32>>>> = Arc::default();
        let running: Arc<Vec<AtomicBool>> =
            Arc::new((0..KEYS).map(|_| AtomicBool::new(false)).collect());
        let overlapped = Arc::new(AtomicBool::new(false));
        let threads: Arc<Mutex<std::collections::HashSet<String>>> = Arc::default();
        worker.hold();
        for i in 0..40 {
            for key in 0..KEYS {
                let (ran, running, overlapped, threads) = (
                    Arc::clone(&ran),
                    Arc::clone(&running),
                    Arc::clone(&overlapped),
                    Arc::clone(&threads),
                );
                worker.submit(
                    key,
                    Box::new(move || {
                        let me = &running[key as usize];
                        if me.swap(true, Ordering::SeqCst) {
                            overlapped.store(true, Ordering::SeqCst);
                        }
                        std::thread::sleep(Duration::from_micros(200));
                        let name = std::thread::current().name().unwrap_or("").to_owned();
                        threads.lock().insert(name);
                        ran.lock().entry(key).or_default().push(i);
                        me.store(false, Ordering::SeqCst);
                    }),
                );
            }
        }
        worker.release();
        worker.flush();
        assert!(
            !overlapped.load(Ordering::SeqCst),
            "one job of a key at a time"
        );
        let ran = ran.lock();
        for key in 0..KEYS {
            assert_eq!(ran[&key], (0..40).collect::<Vec<_>>(), "key {key}");
        }
        let threads = threads.lock();
        assert!(
            threads.len() > 1 && threads.len() <= POOL_THREADS,
            "{threads:?}"
        );
        assert!(
            threads
                .iter()
                .all(|n| n.starts_with("reims-vgpu.test-worker-"))
        );
    }

    /// A worker with a bound holds that many jobs waiting at most: a hand-over that finds them
    /// waits, on its own thread, until one is taken, and is counted; the key's jobs keep their
    /// order
    #[test]
    fn a_bounded_worker_s_hand_over_waits_for_room() {
        let worker = Arc::new(Worker::bounded("reims-vgpu.test-worker", 2));
        let (started, begun) = mpsc::channel();
        let (first, go) = blocking(&started, 1);
        worker.submit(1, first);
        assert_eq!(begun.recv_timeout(Duration::from_secs(5)), Ok(1));
        let ran = Arc::new(Mutex::new(Vec::new()));
        let push = |i: u32| -> Job {
            let ran = Arc::clone(&ran);
            Box::new(move || ran.lock().push(i))
        };
        worker.submit(1, push(0));
        worker.submit(1, push(1));
        assert_eq!(worker.room_waits(), 0, "room for two");
        let (handed, over) = mpsc::channel();
        let third = {
            let (worker, job) = (Arc::clone(&worker), push(2));
            std::thread::Builder::new()
                .name("reims-vgpu.test-hand-over".into())
                .spawn(move || {
                    worker.submit(1, job);
                    let _ = handed.send(());
                })
                .unwrap()
        };
        assert_eq!(
            over.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "two jobs wait: no room"
        );
        until("the hand-over's wait was not counted", || {
            worker.room_waits() == 1
        });
        drop(go);
        assert_eq!(
            over.recv_timeout(Duration::from_secs(5)),
            Ok(()),
            "room once a job is taken"
        );
        third.join().unwrap();
        worker.flush();
        assert_eq!(*ran.lock(), [0, 1, 2]);
    }

    /// A job handed over behind a key's jobs runs on the worker after them where the worker holds
    /// one of the key's, waiting or running, and at once on the caller's thread where it holds
    /// none
    #[test]
    fn a_job_behind_a_key_runs_after_its_jobs_or_here_where_it_has_none() {
        let worker = Worker::new("reims-vgpu.test-worker");
        let (started, begun) = mpsc::channel();
        let (first, go) = blocking(&started, 1);
        worker.submit(1, first);
        assert_eq!(begun.recv_timeout(Duration::from_secs(5)), Ok(1));
        let (seen, ran) = mpsc::channel();
        let caller = std::thread::current().id();
        let tell = |n: u64| {
            let seen = seen.clone();
            move |on_worker: bool| {
                let here = std::thread::current().id() == caller;
                let _ = seen.send((n, on_worker, here));
            }
        };
        worker.behind(1, tell(1));
        worker.behind(2, tell(2));
        assert_eq!(
            ran.try_recv(),
            Ok((2, false, true)),
            "key 2 has none: here, at once"
        );
        assert_eq!(
            ran.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "key 1's waits behind its job"
        );
        drop(go);
        assert_eq!(
            ran.recv_timeout(Duration::from_secs(5)),
            Ok((1, true, false))
        );
        worker.flush();
    }

    /// Waits for `done` as the graphics tests wait ([`crate::graphics::tests::eventually`]),
    /// failing with `what` where it never came.
    fn until(what: &str, done: impl Fn() -> bool) {
        assert!(crate::graphics::tests::eventually(done), "{what}");
    }

    /// A worker whose threads wait [`KEEP`] of `clock`'s time for a job.
    fn worker_on(clock: &Arc<TestClock>) -> Worker {
        Worker::with_keep("reims-vgpu.test-worker", Keep::on(clock, KEEP))
    }

    /// A thread ends once it has waited [`KEEP`] with nothing to do, not before, and a later job
    /// starts one again
    #[test]
    fn an_idle_thread_ends_after_keep() {
        let clock = TestClock::new();
        let worker = worker_on(&clock);
        worker.submit(1, Box::new(|| {}));
        worker.flush();
        until("the thread did not wait", || worker.counts().0 == 1);
        clock.advance(KEEP - Duration::from_secs(1));
        // It looks at the clock every millisecond.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(worker.threads(), 1, "not yet idle long enough");
        clock.advance(Duration::from_secs(1));
        until("the idle thread did not end", || worker.threads() == 0);
        assert_eq!(worker.counts(), (0, 1, 1), "(waiting, made, ended)");
        let (ran, wait) = mpsc::channel();
        worker.submit(
            2,
            Box::new(move || {
                let _ = ran.send(std::thread::current().name().map(str::to_owned));
            }),
        );
        assert_eq!(
            wait.recv_timeout(Duration::from_secs(5)),
            Ok(Some("reims-vgpu.test-worker-0".to_owned()))
        );
    }

    /// After a burst on three threads, jobs one at a time, each after a pause of 2 s, go to the
    /// thread that went idle last, so the other two wait on and end once [`KEEP`] has passed since
    /// the burst, while the one that takes the jobs stays: woken the longest idle first, each
    /// thread took a job in turn and none ended.
    #[test]
    fn jobs_after_a_burst_go_to_the_thread_that_went_idle_last() {
        let clock = TestClock::new();
        let worker = worker_on(&clock);
        let (started, begun) = mpsc::channel();
        let mut goes = Vec::new();
        for key in 0..3 {
            let (job, go) = blocking(&started, key);
            worker.submit(key, job);
            goes.push(go);
        }
        for _ in 0..3 {
            begun.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        drop(goes);
        worker.flush();
        until("the burst's threads did not wait", || {
            worker.counts().0 == 3
        });
        let one = |key: u64, waiting: usize| {
            let (ran, wait) = mpsc::channel();
            worker.submit(
                key,
                Box::new(move || {
                    let _ = ran.send(std::thread::current().name().map(str::to_owned));
                }),
            );
            let name = wait.recv_timeout(Duration::from_secs(5)).unwrap();
            worker.flush();
            until("the job's thread did not wait again", || {
                worker.counts().0 == waiting
            });
            name
        };
        let pauses = KEEP.as_secs() / 2;
        let mut ran_on = std::collections::HashSet::new();
        for n in 1..pauses {
            clock.advance(Duration::from_secs(2));
            ran_on.insert(one(10 + n, 3));
            assert_eq!(worker.counts(), (3, 3, 0), "{} s after the burst", 2 * n);
        }
        assert_eq!(ran_on.len(), 1, "the jobs went to one thread: {ran_on:?}");
        clock.advance(Duration::from_secs(2));
        one(99, 1);
        assert_eq!(worker.counts(), (1, 3, 2), "(waiting, made, ended)");
    }

    /// No thread creation or synchronous fallback, even if the OS refuses threads.
    #[test]
    fn small_pages_offer_requires_an_idle_worker_and_free_locks() {
        let clock = TestClock::new();
        let worker = worker_on(&clock);
        let unsettled = Arc::new(Unsettled::default());
        let t = MonoTime::from_nanos(10);
        worker.refuse_threads(true);
        assert!(!worker.try_submit_waitless(3, || panic!("no idle worker")));
        assert_eq!(worker.counts(), (0, 0, 0));
        worker.refuse_threads(false);
        worker.submit(1, Box::new(|| {}));
        worker.flush();
        until("warm worker", || worker.counts().0 == 1);
        worker.refuse_threads(true);
        {
            let _held = worker.shared.state.lock();
            assert!(!worker.try_submit_waitless(3, || panic!("state locked")));
        }
        {
            let _held = unsettled.keys.lock();
            assert!(!worker.try_submit_waitless(3, || {
                let _key = unsettled.try_begin(3, 0, t, None)?;
                panic!("keys locked")
            }));
        }
        let previous = unsettled.begin(3, 0, t);
        assert!(!worker.try_submit_waitless(3, || {
            let _key = unsettled.try_begin(3, 0, t, None)?;
            panic!("unsettled")
        }));
        drop(previous);
        assert_eq!(unsettled.try_any([3].into_iter()), Some(false));
        assert_eq!(worker.counts(), (1, 1, 0));
    }

    /// A successful offer is visible to a wait for the block as soon as the offer
    /// returns. It stays ordered behind the answer and runs only on a worker.
    #[test]
    fn small_pages_offer_keeps_its_settle_through_the_job_and_ordered_drop() {
        let clock = TestClock::new();
        let worker = worker_on(&clock);
        worker.submit(1, Box::new(|| {}));
        worker.flush();
        until("warm worker", || worker.counts().0 == 1);
        worker.hold();
        let unsettled = Arc::new(Unsettled::default());
        let (sent, received) = mpsc::channel();
        let again = sent.clone();
        assert!(worker.try_submit_waitless(3, || {
            let held = unsettled.try_begin(3, 7, MonoTime::from_nanos(1), None)?;
            Some(Box::new(move || {
                sent.send((held.resets, TURN.get())).unwrap();
                drop(held);
            }))
        }));
        assert_eq!(unsettled.try_any([3].into_iter()), Some(true));
        assert!(received.try_recv().is_err());
        let seen = Arc::clone(&unsettled);
        worker.submit(
            3,
            Box::new(move || {
                assert_eq!(seen.try_any([3].into_iter()), Some(false));
                again.send((8, TURN.get())).unwrap();
            }),
        );
        worker.release();
        worker.flush();
        assert_eq!(
            received.try_iter().collect::<Vec<_>>(),
            [(7, Some((3, false))), (8, Some((3, true)))]
        );
        assert_eq!(worker.counts().1, 1);
    }

    /// A job runs in its key's turn, which a waitless job's says it may not wait in
    #[test]
    fn a_job_runs_in_its_keys_turn() {
        let worker = Worker::new("reims-vgpu.test-worker");
        let (seen, turns) = mpsc::channel();
        let also = seen.clone();
        worker.submit(3, Box::new(move || seen.send(TURN.get()).unwrap()));
        worker.submit_waitless(4, Box::new(move || also.send(TURN.get()).unwrap()));
        worker.flush();
        let mut turns: Vec<_> = turns.try_iter().collect();
        turns.sort();
        assert_eq!(turns, [Some((3, true)), Some((4, false))]);
        assert_eq!(TURN.get(), None, "the test's thread runs no job");
    }

    /// A job's wait for another key, one that would block, fails the debug check
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "another key's")]
    fn a_jobs_wait_for_another_key_fails_its_check() {
        let unsettled = Arc::new(Unsettled::default());
        let _held = unsettled.begin(2, 0, MonoTime::from_nanos(0));
        let _turn = Turn::enter(1, true);
        unsettled.wait(2);
    }

    /// A waitless job's wait, even for its own key, fails the debug check
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "waits for nothing")]
    fn a_waitless_jobs_wait_fails_its_check() {
        let unsettled = Arc::new(Unsettled::default());
        let _held = unsettled.begin(1, 0, MonoTime::from_nanos(0));
        let _turn = Turn::enter(1, false);
        unsettled.wait(1);
    }

    /// A job's wait for its own key, or for a settled one, passes the check
    #[test]
    fn a_jobs_wait_for_its_own_key_passes_its_check() {
        let unsettled = Arc::new(Unsettled::default());
        let t = MonoTime::from_nanos(0);
        let held = unsettled.begin(1, 0, t);
        let _other = unsettled.begin(2, 0, t);
        let worker = Worker::new("reims-vgpu.test-worker");
        let (done, waited) = mpsc::channel();
        let waiter = Arc::clone(&unsettled);
        worker.submit(
            1,
            Box::new(move || {
                waiter.wait(3);
                waiter.wait(1);
                let _ = done.send(());
            }),
        );
        std::thread::sleep(Duration::from_millis(20));
        drop(held);
        assert_eq!(waited.recv_timeout(Duration::from_secs(5)), Ok(()));
        worker.flush();
    }

    /// A key is unsettled from its begin to its settle's drop, each begin counted: a wait for it
    /// returns once the last settles, and one for another key at once
    #[test]
    fn a_wait_for_a_key_returns_once_its_last_settle_drops() {
        let unsettled = Arc::new(Unsettled::default());
        let t = MonoTime::from_nanos(0);
        assert!(!unsettled.any([1, 2].into_iter()));
        let first = unsettled.begin(1, 0, t);
        let second = unsettled.begin(1, 0, t);
        assert!(unsettled.any([2, 1].into_iter()));
        assert!(!unsettled.any([2].into_iter()));
        unsettled.wait(2);
        let waiter = {
            let unsettled = Arc::clone(&unsettled);
            std::thread::Builder::new()
                .name("reims-vgpu.test-waiter".into())
                .spawn(move || unsettled.wait(1))
                .unwrap()
        };
        drop(first);
        std::thread::sleep(Duration::from_millis(20));
        assert!(!waiter.is_finished(), "one begin of the key is left");
        drop(second);
        waiter.join().unwrap();
        assert!(!unsettled.any([1].into_iter()));
    }
}
