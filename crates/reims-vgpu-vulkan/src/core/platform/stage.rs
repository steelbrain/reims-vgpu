//! Pipeline stages whose compile runs outside the VM's process, and what waits for one
//! ([`StageFills`]).
//!
//! A platform whose compiler can hold more memory or time than the VM's process should give one
//! stage refuses, in that process, a stage whose compile is not in its store, naming the stage by a
//! key. The stage's compile then runs elsewhere (on the rt platform, a helper process of its own:
//! `rt_platform::stage`), and fills the store; the refused make, or dispatch, is then made again,
//! and finds the compile there. Each such run is a fill ([`Fill`]).
//!
//! - **One fill a key at a time.** Every refusal of one stage while its fill runs (a command
//!   buffer's make ahead, walks of any queue or context, a pipeline's make) joins that fill
//!   ([`StageFills::fill`]): a stage is never filled twice at once.
//! - **One end a key.** A fill's end ([`FillEnd`]) is kept for its key, and a later refusal of
//!   that key starts no fill: it is answered that end at once, so nothing loops between a refusal
//!   and a fill. A stage breached keeps its end for the process's run. The other two ends are kept
//!   for [`END_KEPT`] alone, and the first refusal after that starts one fill again. A failed
//!   fill's end tells of the host at that moment (no room for what runs it, no process) and not of
//!   the stage, which compiles once the host can. A filled stage is refused again only where the
//!   store let go of its compile since, as one of bounded size does of those used longest ago. One
//!   refused by a call that began after its fill, within that time, is one whose compile the store
//!   never answers (what fills it keys it otherwise, or the store holds no such entry): its end is
//!   kept for the process's run, as another fill would do no more. A cancelled fill keeps nothing:
//!   the next refusal starts its stage's fill again.
//! - **Nothing waits but a hold.** [`StageFills::fill`] returns at once. A walk's dispatch waits
//!   for its fill ([`Fill::wait`]); a make is made again at its fill's end ([`Fill::on_end`]); a
//!   make ahead waits for nothing.
//! - **A make's refusal hands its fill out.** A make refused for a stage not in the store notes
//!   the fill it asked for ([`refused_for`]) for the [`making`] it runs in, and answers its
//!   refusal as before: the make's caller, which [`making`] answers the fill, makes it again at
//!   that fill's end.
//! - **A refusal says its fill's end.** A dispatch [`held`] did not make answers its refusal with
//!   how its stage's fill ended ([`Refused`]), which its platform answers by: on the rt platform,
//!   a dispatch whose fill failed or breached is skipped, and its command buffer fails.
//! - **A held wait goes through its thread's holder.** The thread that runs a walk may install a
//!   holder ([`Holding`]), and a dispatch's wait for its fill ([`held`]) runs inside it: a lane's
//!   thread steps out of the lane's walks while it waits, so the lane's other buffers walk on.
//!   Where none is installed, the wait is the wait alone.
//! - **A guess's fill.** A create held for its stage's fill names a kernel, and the program that
//!   made it often makes the library's other kernels next, one after another as each create is
//!   answered. So the platform may hand out guesses with the refusal ([`Guess`]): each makes the
//!   state of another kernel of that library, for nothing but its refusal, and asks for its
//!   stage's fill at [`StageFills::guess`]. No call waits for that fill until one is refused for
//!   the stage and joins it ([`Ask`]), so what runs it lets every other fill go first. A guess
//!   changes no answer: the call it guessed at is refused and joins, or starts, the fill as it
//!   would have. A guess's fill that failed keeps no end, and one a call joined starts again for
//!   that call: only what a call asked for tells it no. Nor does one that filled the store keep
//!   its end, and it ends [`FillEnd::Guessed`]: the store may let go of a compile nothing used
//!   yet, at once where it is full, so a call made again after it and refused again is refused as
//!   for the first time, and asks for a fill of its own. Nothing waits for one once its library is
//!   gone, and it is then cancelled.
//! - **Cancels.** [`StageFills::suspend`] ends every fill running as cancelled, and cancels what
//!   runs it, at once; it ends every fill asked for as cancelled too, until its
//!   [`StageFills::resume`]: a device's reset so waits for no fill, neither one a walk that began
//!   before it waits for nor one a walk asks for while the reset waits for that walk.
//!   [`StageFills::close`] does it for good: a process's exit waits for no fill, and starts none.
//!   Dropping the fills closes them.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::mem::ManuallyDrop;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::os::clock::MonoTime;
use crate::core::sync::{Condvar, Mutex};

/// How long the end of a fill that failed, or filled its stage, is kept for its key
/// ([`StageFills::fill`]): a stage whose fill fails each time is filled once in this long at most,
/// however often it is refused.
pub const END_KEPT: Duration = Duration::from_secs(60);

/// How a stage's fill ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillEnd {
    /// The store has the stage's compile: a make of the stage finds it there. One refused
    /// [`END_KEPT`] later, the store having let go of it, has the stage filled again; one refused
    /// right after the fill never has.
    Filled,
    /// A guess's fill filled the store ([`Site::Guess`]), which may have let go of the compile
    /// since: a call made again after it that is refused for the stage asks for its fill, as one
    /// refused for the first time does. Nothing is kept for its key.
    Guessed,
    /// The compile passed its memory or time cap, failed, or ended what ran it by a fault before
    /// its answer, and the platform recorded the breach: a make of the stage refuses.
    Breached,
    /// The fill ended with nothing recorded (what runs it did not start, ended early with no
    /// fault, could not open its device, or passed a memory cap the host's room set): a make of
    /// the stage refuses as before the fill, and one refused [`END_KEPT`] later has the stage
    /// filled again.
    Failed,
    /// The fill was cancelled (a device's reset, the process's exit). Nothing is kept for its key.
    Cancelled,
}

/// What asked for a fill: the call refused for the fill's stage, which a fill started for it
/// names ([`Start`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Site {
    /// A pipeline state's make: it fails, and its caller makes it again at the fill's end
    /// ([`making`]).
    Make,
    /// A dispatch's make ahead, in its command buffer's pre-pass: it waits for nothing.
    MakeAhead,
    /// A dispatch, in its walk: it waits for the fill ([`held`]).
    Dispatch,
    /// A guess at a later create, of another kernel of a held create's library: nothing waits for
    /// it until a call is refused for its stage ([`StageFills::guess`]).
    Guess,
}

impl fmt::Display for Site {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Site::Make => "a state's make",
            Site::MakeAhead => "a dispatch's make ahead",
            Site::Dispatch => "a dispatch",
            Site::Guess => "a guess at a later create",
        })
    }
}

/// Whether anything waits for a fill, now ([`FillDone::ask`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asked {
    /// A call was refused for its stage: it goes as soon as it can.
    Now,
    /// It is a guess no call has joined: every fill asked for now goes first.
    Guessed,
    /// It is a guess no call has joined, and its library is gone: nothing will join it.
    Gone,
}

/// Whether a guess's library is gone, which whatever runs its fill asks every little while.
pub type Gone = Box<dyn Fn() -> bool + Send + Sync>;

/// A fill's [`Asked`], which whatever runs the fill reads as it goes.
#[derive(Clone)]
pub struct Ask(Arc<AskState>);

struct AskState {
    joined: AtomicBool,
    gone: Option<Gone>,
}

impl fmt::Debug for Ask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Ask").field(&self.now()).finish()
    }
}

impl Ask {
    /// A call's.
    pub fn of_a_call() -> Ask {
        Ask(Arc::new(AskState {
            joined: AtomicBool::new(true),
            gone: None,
        }))
    }

    /// A guess's, whose library `gone` answers for.
    pub fn of_a_guess(gone: Gone) -> Ask {
        Ask(Arc::new(AskState {
            joined: AtomicBool::new(false),
            gone: Some(gone),
        }))
    }

    /// What asks for the fill now.
    pub fn now(&self) -> Asked {
        if self.0.joined.load(Ordering::Acquire) {
            Asked::Now
        } else if self.0.gone.as_ref().is_some_and(|gone| gone()) {
            Asked::Gone
        } else {
            Asked::Guessed
        }
    }

    /// A call joined the fill.
    pub fn joined(&self) {
        self.0.joined.store(true, Ordering::Release);
    }
}

/// What a fill's end runs, on the thread that ends it.
type OnEnd = Box<dyn FnOnce(FillEnd) + Send>;

/// What cancels whatever runs a fill: it returns at once.
pub type Cancel = Box<dyn FnOnce() + Send>;

/// What starts a fill of a key, asked for at a [`Site`]: it starts whatever runs the fill, which
/// ends it through [`FillDone::end`] once, and returns at once with its [`Cancel`]. Where nothing
/// can start, it ends the fill [`FillEnd::Failed`] itself.
pub type Start<K> = Box<dyn Fn(&K, Site, FillDone) -> Cancel + Send + Sync>;

/// The clock the fills time their ends by ([`END_KEPT`]).
pub type Now = Box<dyn Fn() -> MonoTime + Send + Sync>;

/// A fill's state.
#[derive(Default)]
struct FillState {
    /// Its end, once it has ended.
    end: Option<FillEnd>,
    /// What its end runs, in the order given.
    on_end: Vec<OnEnd>,
    /// What cancels whatever runs it, until it ends.
    cancel: Option<Cancel>,
}

/// One stage's fill: what a refusal of the stage waits for, or is made again at the end of.
pub struct Fill {
    state: Mutex<FillState>,
    ended: Condvar,
    ask: Ask,
    /// Whether it started for a guess, and has not started again for a call since.
    guessed: AtomicBool,
}

impl fmt::Debug for Fill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fill")
            .field("end", &self.end())
            .finish_non_exhaustive()
    }
}

impl Fill {
    /// A fill still running, asked for by `ask`.
    fn running(ask: Ask) -> Arc<Fill> {
        let guessed = AtomicBool::new(ask.now() != Asked::Now);
        Arc::new(Fill {
            state: Mutex::new(FillState::default()),
            ended: Condvar::new(),
            ask,
            guessed,
        })
    }

    /// A fill that has ended with `end`.
    pub fn ended_with(end: FillEnd) -> Arc<Fill> {
        let fill = Fill::running(Ask::of_a_call());
        fill.state.lock().end = Some(end);
        fill
    }

    /// Its end, once it has ended.
    pub fn end(&self) -> Option<FillEnd> {
        self.state.lock().end
    }

    /// Waits for its end.
    pub fn wait(&self) -> FillEnd {
        let mut state = self.state.lock();
        loop {
            if let Some(end) = state.end {
                return end;
            }
            self.ended.wait(&mut state);
        }
    }

    /// Runs `then` with its end: at once, on this thread, where it has ended; else on the thread
    /// that ends it, as it ends.
    pub fn on_end(&self, then: impl FnOnce(FillEnd) + Send + 'static) {
        let mut state = self.state.lock();
        match state.end {
            Some(end) => {
                drop(state);
                then(end);
            }
            None => state.on_end.push(Box::new(then)),
        }
    }

    /// Keeps `cancel` until the fill ends; a fill already cancelled is cancelled now, and one that
    /// ended otherwise drops it.
    fn hold_cancel(&self, cancel: Cancel) {
        let mut state = self.state.lock();
        match state.end {
            None => state.cancel = Some(cancel),
            Some(FillEnd::Cancelled) => {
                drop(state);
                cancel();
            }
            Some(_) => {}
        }
    }

    /// Ends the fill with `end` where it has not ended: wakes its waiters, then runs what its end
    /// runs, here. Returns its cancel, which the caller runs or drops; `None` where it had ended.
    fn finish(&self, end: FillEnd) -> Option<Option<Cancel>> {
        let (on_end, cancel) = {
            let mut state = self.state.lock();
            if state.end.is_some() {
                return None;
            }
            state.end = Some(end);
            (std::mem::take(&mut state.on_end), state.cancel.take())
        };
        self.ended.notify_all();
        for then in on_end {
            then(end);
        }
        Some(cancel)
    }
}

/// How a key's last fill ended.
struct Kept {
    end: FillEnd,
    at: MonoTime,
    /// Kept for the process's run, where otherwise it is for [`END_KEPT`]: a breach, and a fill
    /// after which the store still refuses its stage.
    for_the_run: bool,
}

/// The fills' state.
struct FillsState<K> {
    /// The fills running, by key.
    running: HashMap<K, Arc<Fill>>,
    /// How each key's last fill ended; no cancelled one.
    ended: HashMap<K, Kept>,
    /// Closed: every fill asked for ends cancelled at once.
    closed: bool,
    /// The suspends not yet resumed: while there is one, every fill asked for ends cancelled at
    /// once.
    suspended: usize,
}

/// What [`StageFills`] and the ends of its fills share.
struct Shared<K> {
    state: Mutex<FillsState<K>>,
    start: Start<K>,
    /// What a test starts the fills with in `start`'s place ([`StageFills::start_with`]).
    #[cfg(any(test, feature = "testkit"))]
    instead: std::sync::OnceLock<Start<K>>,
    now: Now,
}

/// What ends one fill ([`Start`]), once. One dropped before it has ended the fill ends it
/// [`FillEnd::Failed`]: nothing that loses it leaves a fill that no end would come to.
pub struct FillDone {
    end: Option<Box<dyn FnOnce(FillEnd) + Send>>,
    ask: Ask,
}

impl fmt::Debug for FillDone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FillDone")
            .field("ended", &self.end.is_none())
            .finish_non_exhaustive()
    }
}

impl FillDone {
    /// What asks for the fill, for whatever runs it to read as it goes.
    pub fn ask(&self) -> Ask {
        self.ask.clone()
    }

    /// Ends the fill with `end`, and keeps `end` for its key where the fill still runs (not
    /// cancelled meanwhile) and `end` is not [`FillEnd::Cancelled`].
    pub fn end(mut self, end: FillEnd) {
        if let Some(then) = self.end.take() {
            then(end);
        }
    }
}

impl Drop for FillDone {
    fn drop(&mut self) {
        if let Some(then) = self.end.take() {
            then(FillEnd::Failed);
        }
    }
}

impl<K: Eq + Hash + Clone + Send + 'static> Shared<K> {
    /// Starts what runs `fill`, the fill of `key`, for `site`, with no lock held: a start that
    /// cannot start ends the fill here.
    fn start(self: &Arc<Self>, key: &K, fill: &Arc<Fill>, site: Site) {
        let shared = Arc::downgrade(self);
        let (theirs, of) = (Arc::clone(fill), key.clone());
        let done = FillDone {
            end: Some(Box::new(move |end| match shared.upgrade() {
                Some(shared) => shared.end(&of, &theirs, end),
                // The fills are gone, and closed theirs as they went.
                None => {
                    let _ = theirs.finish(end);
                }
            })),
            ask: fill.ask.clone(),
        };
        let start = &self.start;
        #[cfg(any(test, feature = "testkit"))]
        let start = self.instead.get().unwrap_or(start);
        let cancel = start(key, site, done);
        fill.hold_cancel(cancel);
    }

    /// Ends `fill`, the fill of `key`, with `end`: [`FillDone::end`]. A guess's that ended with
    /// no compile and no breach starts again where a call joined it meanwhile, once, and else
    /// ends with nothing kept; one that filled the store ends [`FillEnd::Guessed`].
    fn end(self: &Arc<Self>, key: &K, fill: &Arc<Fill>, end: FillEnd) {
        let at = (self.now)();
        let guessed = fill.guessed.swap(false, Ordering::AcqRel);
        let end = match end {
            FillEnd::Filled if guessed => FillEnd::Guessed,
            end => end,
        };
        let again = {
            let mut state = self.state.lock();
            let current =
                (state.running.get(key)).is_some_and(|running| Arc::ptr_eq(running, fill));
            let of_none = matches!(end, FillEnd::Failed | FillEnd::Cancelled);
            let again = current && of_none && guessed && fill.ask.now() == Asked::Now;
            let keeps = match end {
                FillEnd::Cancelled | FillEnd::Guessed => false,
                FillEnd::Failed => !guessed,
                FillEnd::Filled | FillEnd::Breached => true,
            };
            let removed = if current && !again {
                state.running.remove_entry(key)
            } else {
                None
            };
            if let Some((key, _)) = removed
                && keeps
            {
                let for_the_run = end == FillEnd::Breached;
                let kept = Kept {
                    end,
                    at,
                    for_the_run,
                };
                state.ended.insert(key, kept);
            }
            again
        };
        if again {
            self.start(key, fill, Site::Make);
            return;
        }
        // Its cancel is dropped: what ran the fill has ended, or has nothing more to give it.
        let _ = fill.finish(end);
    }
}

/// The stages a device's refusals hand over to be filled, by key: one fill a key at a time, and
/// one end a key (the module doc).
pub struct StageFills<K> {
    shared: Arc<Shared<K>>,
}

impl<K> fmt::Debug for StageFills<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageFills").finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone + Send + 'static> StageFills<K> {
    /// Fills that `start` runs, their ends timed by `now`.
    pub fn new(start: Start<K>, now: Now) -> StageFills<K> {
        StageFills {
            shared: Arc::new(Shared {
                state: Mutex::new(FillsState {
                    running: HashMap::new(),
                    ended: HashMap::new(),
                    closed: false,
                    suspended: 0,
                }),
                start,
                #[cfg(any(test, feature = "testkit"))]
                instead: std::sync::OnceLock::new(),
                now,
            }),
        }
    }

    /// Has `start` run the fills asked for from now on, for a test that sees a device's fills and
    /// runs no helper. The first of two stands.
    #[cfg(any(test, feature = "testkit"))]
    pub fn start_with(&self, start: Start<K>) {
        let _ = self.shared.instead.set(start);
    }

    /// The fill of `key`, asked for by a refusal at `site`: the one running, else one that has
    /// ended with the end kept for its key (a breach's for good, another for [`END_KEPT`]), else a
    /// fill started now, for `site`. Returns at once.
    pub fn fill(&self, key: K, site: Site) -> Arc<Fill> {
        self.fill_since(key, site, None)
    }

    /// The fill of `key` for a guess at a later call ([`Site::Guess`]), as [`Self::fill`]'s, but
    /// that nothing waits for one it starts until a call joins it: `gone` answers whether the
    /// guess's library is gone, after which none will. True where it started one.
    pub fn guess(&self, key: K, gone: Gone) -> bool {
        let (_, started) = self.ask(key, Site::Guess, None, Ask::of_a_guess(gone));
        started
    }

    /// Whether a fill asked for now may start: not while they are suspended, nor once closed.
    pub fn open(&self) -> bool {
        let state = self.shared.state.lock();
        !state.closed && state.suspended == 0
    }

    /// The time now by the fills' clock, which a call reads before it is made, for
    /// [`Self::fill_since`].
    pub fn now(&self) -> MonoTime {
        (self.shared.now)()
    }

    /// [`Self::fill`] for a refusal of a call that began at `began`, where the caller says it. One
    /// that began after the key's kept fill had filled the stage tells that the store does not
    /// answer the compile it was given: the end is then kept for the process's run (the module
    /// doc, "One end a key").
    pub fn fill_since(&self, key: K, site: Site, began: Option<MonoTime>) -> Arc<Fill> {
        self.ask(key, site, began, Ask::of_a_call()).0
    }

    /// The fill of `key` for `ask` at `site`, a call's that began at `began` where it says so, and
    /// whether it was started for it.
    fn ask(&self, key: K, site: Site, began: Option<MonoTime>, ask: Ask) -> (Arc<Fill>, bool) {
        let now = self.now();
        let fill = {
            let mut state = self.shared.state.lock();
            if state.closed || state.suspended > 0 {
                return (Fill::ended_with(FillEnd::Cancelled), false);
            }
            if let Some(fill) = state.running.get(&key) {
                if ask.now() == Asked::Now {
                    fill.ask.joined();
                }
                return (Arc::clone(fill), false);
            }
            if let Some(kept) = state.ended.get_mut(&key)
                && (kept.for_the_run || now.saturating_duration_since(kept.at) < END_KEPT)
            {
                if kept.end == FillEnd::Filled && began.is_some_and(|began| began >= kept.at) {
                    kept.for_the_run = true;
                }
                return (Fill::ended_with(kept.end), false);
            }
            let fill = Fill::running(ask);
            state.running.insert(key.clone(), Arc::clone(&fill));
            fill
        };
        self.shared.start(&key, &fill, site);
        (fill, true)
    }

    /// Ends every fill running as cancelled, and cancels what runs each; returns at once. Every
    /// fill asked for ends cancelled at once too, starting none, until [`Self::resume`]: a device's
    /// reset, which waits for its walks, waits for no fill. Suspends nest: the fills start again
    /// once each has been resumed.
    pub fn suspend(&self) {
        self.shared.cancel(|state| {
            state.suspended = state.suspended.saturating_add(1);
        });
    }

    /// Ends a [`Self::suspend`]: once none is left, a fill asked for starts again, the keys whose
    /// fills the suspends cancelled among them.
    pub fn resume(&self) {
        let mut state = self.shared.state.lock();
        state.suspended = state.suspended.saturating_sub(1);
    }

    /// [`Self::suspend`], for good: every fill asked for from now on ends cancelled at once.
    pub fn close(&self) {
        self.shared.cancel(|state| state.closed = true);
    }
}

impl<K> Shared<K> {
    /// Ends every fill running as cancelled, and cancels what runs each; `mark` changes the fills'
    /// state first, under the same lock, so that no fill starts between the two.
    fn cancel(&self, mark: impl FnOnce(&mut FillsState<K>)) {
        let running = {
            let mut state = self.state.lock();
            mark(&mut state);
            std::mem::take(&mut state.running)
        };
        for fill in running.into_values() {
            if let Some(Some(cancel)) = fill.finish(FillEnd::Cancelled) {
                cancel();
            }
        }
    }
}

impl<K> Drop for StageFills<K> {
    /// Closes the fills: what runs each is cancelled, and their waiters go on.
    fn drop(&mut self) {
        self.shared.cancel(|state| state.closed = true);
    }
}

/// What [`held`] answers for a call it did not make: the refusal that stands, and how the fill it
/// waited for last ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused<E> {
    /// The refusal that stands: the last.
    pub error: E,
    /// How the last fill waited for ended; `None` where the first refusal named no stage.
    pub fill: Option<FillEnd>,
}

/// A platform call that a stage's fill holds, a dispatch: `attempt`; where it refuses for a stage
/// whose compile is not in the store (`stage_of` names the stage), the wait for that stage's fill
/// ([`StageFills::fill`]), then, where the fill filled the store, `attempt` again, which may refuse
/// for another stage and wait for that one, as an execution of several kernels does. Each stage is
/// waited for once: where `attempt` refuses for one again, the store never answers its compile,
/// that refusal stands, and the stage is not filled again ([`StageFills::fill_since`]). A refusal
/// stands too after a breach, a failed or a cancelled fill, and at once for a stage whose fill's
/// end is kept. A refusal says how the last fill waited for ended ([`Refused`]).
pub fn held<K, T, E>(
    fills: &StageFills<K>,
    attempt: impl FnMut() -> Result<T, E>,
    stage_of: impl Fn(&E) -> Option<K>,
) -> Result<T, Refused<E>>
where
    K: Eq + Hash + Clone + Send + 'static,
{
    held_until(fills, attempt, stage_of, |end| end == FillEnd::Filled)
}

/// [`held`] of a call of many pieces of work, a commit, of which the platform refuses one whose
/// stage breached alone and goes on: it is made again after a breach too.
pub fn held_past_breaches<K, T, E>(
    fills: &StageFills<K>,
    attempt: impl FnMut() -> Result<T, E>,
    stage_of: impl Fn(&E) -> Option<K>,
) -> Result<T, Refused<E>>
where
    K: Eq + Hash + Clone + Send + 'static,
{
    let again = |end| matches!(end, FillEnd::Filled | FillEnd::Breached);
    held_until(fills, attempt, stage_of, again)
}

/// [`held`], made again after each fill whose end `goes_on` answers.
fn held_until<K, T, E>(
    fills: &StageFills<K>,
    mut attempt: impl FnMut() -> Result<T, E>,
    stage_of: impl Fn(&E) -> Option<K>,
    goes_on: impl Fn(FillEnd) -> bool,
) -> Result<T, Refused<E>>
where
    K: Eq + Hash + Clone + Send + 'static,
{
    // The stages waited for, few, and how the last one's fill ended.
    let (mut waited, mut last) = (Vec::new(), None);
    // When the call made again began: none before the first wait, so a call made at once reads no
    // clock.
    let mut began = None;
    loop {
        let error = match attempt() {
            Ok(answer) => return Ok(answer),
            Err(error) => error,
        };
        let Some(stage) = stage_of(&error) else {
            return Err(Refused { error, fill: last });
        };
        if waited.contains(&stage) {
            fills.fill_since(stage, Site::Dispatch, began);
            return Err(Refused { error, fill: last });
        }
        let fill = fills.fill(stage.clone(), Site::Dispatch);
        if fill.end().is_none() {
            hold(&mut || {
                fill.wait();
            });
        }
        // Ended already, unless the holder did not run the wait.
        let end = fill.wait();
        if end != FillEnd::Guessed {
            last = Some(end);
            if !goes_on(end) {
                return Err(Refused { error, fill: last });
            }
            waited.push(stage);
        }
        // A refusal after a guess's fill asks for the stage's fill as the first did, a call's own
        // then.
        began = Some(fills.now());
    }
}

/// What runs a thread's waits for a fill ([`hold`]): it calls the wait it is given, once, and may
/// do what it needs around it.
pub type Holder = Rc<dyn Fn(&mut dyn FnMut())>;

thread_local! {
    /// The thread's holder, while a [`Holding`] has it installed.
    static HOLDER: ManuallyDrop<RefCell<Option<Holder>>> =
        const { ManuallyDrop::new(RefCell::new(None)) };
}

/// Runs `wait`, a wait for a fill, inside the thread's holder where one is installed
/// ([`Holding`]), else as it is.
pub fn hold(wait: &mut dyn FnMut()) {
    // Cloned out of the cell first: the holder may run what holds again on this thread.
    match HOLDER.with(|holder| holder.borrow().clone()) {
        Some(holder) => holder(wait),
        None => wait(),
    }
}

/// A holder installed on the thread that made it, until it drops, which installs the one it
/// replaced again.
#[must_use = "the holder is installed only until its holding drops"]
pub struct Holding {
    replaced: Option<Holder>,
}

impl Holding {
    /// Installs `holder` on this thread, for this thread's waits for a fill ([`hold`]).
    pub fn install(holder: Holder) -> Holding {
        let replaced = HOLDER.with(|installed| installed.replace(Some(holder)));
        Holding { replaced }
    }
}

impl fmt::Debug for Holding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Holding").finish_non_exhaustive()
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        let replaced = self.replaced.take();
        HOLDER.with(|installed| *installed.borrow_mut() = replaced);
    }
}

/// A guess at a create that may follow a held one: it makes the state of another kernel of the held
/// create's library, whose refusal for its stage asks for that stage's fill
/// ([`StageFills::guess`]), and keeps nothing else. It may take as long as a create's make, and
/// runs on any thread, once, or never.
pub type Guess = Box<dyn FnOnce() + Send>;

/// What a make's refusal for a stage not in the store notes ([`refused_for`]).
pub struct Held {
    /// The fill it asked for.
    pub fill: Arc<Fill>,
    /// The guesses at the creates that may follow, the likeliest to be long first.
    pub guesses: Vec<Guess>,
}

impl fmt::Debug for Held {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Held")
            .field("fill", &self.fill)
            .field("guesses", &self.guesses.len())
            .finish()
    }
}

thread_local! {
    /// While a [`making`] runs on the thread: what its make's first refusal for a stage noted
    /// ([`refused_for`]), if one has.
    static MAKING: ManuallyDrop<RefCell<Option<Option<Held>>>> =
        const { ManuallyDrop::new(RefCell::new(None)) };
}

/// Runs `make`, a make of a pipeline state, and answers its answer with the fill that the make's
/// first refusal for a stage not in the store asked for, and its guesses ([`refused_for`]), if one
/// did. A making inside `make` answers its own make's, which the outer one does not see.
pub fn making<T>(make: impl FnOnce() -> T) -> (T, Option<Held>) {
    /// The outer making's slot, put back where the make returns or unwinds.
    struct Outer(Option<Option<Held>>);
    impl Drop for Outer {
        fn drop(&mut self) {
            let outer = self.0.take();
            MAKING.with(|slot| *slot.borrow_mut() = outer);
        }
    }
    let outer = Outer(MAKING.with(|slot| slot.replace(Some(None))));
    let answer = make();
    let held = MAKING.with(|slot| slot.borrow_mut().take()).flatten();
    drop(outer);
    (answer, held)
}

/// Notes `fill`, the fill a make's refusal asked for, for the [`making`] the make runs in, where
/// none was noted before in it, with `guesses` where the fill still runs: the create is held for
/// it. Outside a making it notes nothing.
pub fn refused_for(fill: &Arc<Fill>, guesses: impl FnOnce() -> Vec<Guess>) {
    let first = MAKING.with(|slot| matches!(&*slot.borrow(), Some(None)));
    if !first {
        return;
    }
    let guesses = match fill.end() {
        None => guesses(),
        Some(_) => Vec::new(),
    };
    let held = Held {
        fill: Arc::clone(fill),
        guesses,
    };
    MAKING.with(|slot| *slot.borrow_mut() = Some(Some(held)));
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use super::*;

    /// A fake start: keeps each fill's end for the test, counts starts and cancels, and notes the
    /// site each fill was started for. Its fills' clock stands still but where the test moves it
    /// ([`Fake::pass`]).
    #[derive(Clone, Default)]
    struct Fake {
        dones: Arc<Mutex<Vec<FillDone>>>,
        starts: Arc<AtomicUsize>,
        cancels: Arc<AtomicUsize>,
        sites: Arc<Mutex<Vec<(u32, Site)>>>,
        nanos: Arc<AtomicU64>,
    }

    impl Fake {
        fn fills(&self) -> StageFills<u32> {
            let (fake, nanos) = (self.clone(), Arc::clone(&self.nanos));
            let start = move |&key: &u32, site: Site, done: FillDone| -> Cancel {
                fake.sites.lock().push((key, site));
                fake.dones.lock().push(done);
                // Last: a test that saw the start on another thread ends its fill.
                fake.starts.fetch_add(1, Ordering::SeqCst);
                let cancels = Arc::clone(&fake.cancels);
                Box::new(move || {
                    cancels.fetch_add(1, Ordering::SeqCst);
                })
            };
            let now = move || MonoTime::from_nanos(nanos.load(Ordering::SeqCst));
            StageFills::new(Box::new(start), Box::new(now))
        }

        /// `time` passes on the fills' clock.
        fn pass(&self, time: Duration) {
            let nanos = time.as_nanos().try_into().unwrap();
            self.nanos.fetch_add(nanos, Ordering::SeqCst);
        }

        /// Ends the oldest fill not yet ended with `end`.
        fn end(&self, end: FillEnd) {
            let done = self.dones.lock().remove(0);
            done.end(end);
        }

        /// Whether a call waits for the oldest fill not yet ended.
        fn waited_for(&self) -> bool {
            let dones = self.dones.lock();
            (dones.first()).is_some_and(|done| done.ask().now() == Asked::Now)
        }

        fn starts(&self) -> usize {
            self.starts.load(Ordering::SeqCst)
        }

        fn cancels(&self) -> usize {
            self.cancels.load(Ordering::SeqCst)
        }
    }

    /// Refusals of one stage while its fill runs join that fill: one start.
    #[test]
    fn refusals_of_one_stage_join_its_fill() {
        let fake = Fake::default();
        let fills = fake.fills();
        let first = fills.fill(1, Site::Dispatch);
        let second = fills.fill(1, Site::Dispatch);
        assert!(Arc::ptr_eq(&first, &second));
        let other = fills.fill(2, Site::Dispatch);
        assert!(!Arc::ptr_eq(&first, &other));
        assert_eq!(fake.starts(), 2);
        assert_eq!(first.end(), None);
    }

    /// A fill is started for the site whose refusal asked for it first; a later refusal of its
    /// stage, at any site, joins it
    #[test]
    fn a_fill_starts_for_the_site_that_asked_for_it_first() {
        let fake = Fake::default();
        let fills = fake.fills();
        let _ = fills.fill(1, Site::MakeAhead);
        let _ = fills.fill(1, Site::Dispatch);
        let _ = fills.fill(2, Site::Make);
        let _ = fills.fill(2, Site::MakeAhead);
        let started = fake.sites.lock().clone();
        assert_eq!(started, [(1, Site::MakeAhead), (2, Site::Make)]);
    }

    /// A fill's end wakes its waiters and runs what was given to run at its end, once.
    #[test]
    fn a_fill_ends_its_waits_and_runs_its_callbacks() {
        let fake = Fake::default();
        let fills = fake.fills();
        let fill = fills.fill(1, Site::Dispatch);
        let waiter = {
            let fill = Arc::clone(&fill);
            std::thread::Builder::new()
                .spawn(move || fill.wait())
                .unwrap()
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let theirs = Arc::clone(&seen);
        fill.on_end(move |end| theirs.lock().push(end));
        fake.end(FillEnd::Filled);
        assert_eq!(waiter.join().unwrap(), FillEnd::Filled);
        assert_eq!(*seen.lock(), [FillEnd::Filled]);
        // Given after the end, run at once.
        let theirs = Arc::clone(&seen);
        fill.on_end(move |end| theirs.lock().push(end));
        assert_eq!(*seen.lock(), [FillEnd::Filled, FillEnd::Filled]);
        assert_eq!(fake.cancels(), 0);
    }

    /// A key whose fill ended is answered that end at once, and starts no other fill, whatever the
    /// end.
    #[test]
    fn a_key_whose_fill_ended_starts_no_other() {
        let fake = Fake::default();
        let fills = fake.fills();
        for (key, end) in [
            (1, FillEnd::Filled),
            (2, FillEnd::Breached),
            (3, FillEnd::Failed),
        ] {
            let _ = fills.fill(key, Site::Make);
            fake.end(end);
            let again = fills.fill(key, Site::Dispatch);
            assert_eq!(again.end(), Some(end), "{key}");
        }
        assert_eq!(fake.starts(), 3);
    }

    /// A stage whose fill failed, as on a host with no room for it then, is refused with no other
    /// fill for [`END_KEPT`] of the failure, however often it is asked for; asked for after
    /// that, it is filled again, once. A breach is never asked again
    #[test]
    fn a_failed_stage_is_filled_again_a_while_later_and_a_breached_one_never() {
        let fake = Fake::default();
        let fills = fake.fills();
        for (key, end) in [(1, FillEnd::Failed), (2, FillEnd::Breached)] {
            let _ = fills.fill(key, Site::Make);
            fake.end(end);
        }
        fake.pass(END_KEPT - Duration::from_nanos(1));
        assert_eq!(
            fills.fill(1, Site::Dispatch).end(),
            Some(FillEnd::Failed),
            "within the time"
        );
        assert_eq!(fake.starts(), 2);

        fake.pass(Duration::from_nanos(1));
        let again = fills.fill(1, Site::Dispatch);
        assert_eq!(again.end(), None, "asked past the time: it runs");
        assert!(Arc::ptr_eq(&again, &fills.fill(1, Site::Make)), "one fill");
        assert_eq!(fills.fill(2, Site::Dispatch).end(), Some(FillEnd::Breached));
        assert_eq!(fake.starts(), 3);

        // Failed again: kept as long from this end.
        fake.pass(END_KEPT);
        fake.end(FillEnd::Failed);
        assert_eq!(again.end(), Some(FillEnd::Failed));
        assert_eq!(fills.fill(1, Site::Dispatch).end(), Some(FillEnd::Failed));
        assert_eq!(fake.starts(), 3);

        fake.pass(END_KEPT);
        let third = fills.fill(1, Site::Dispatch);
        fake.end(FillEnd::Filled);
        assert_eq!(third.end(), Some(FillEnd::Filled));
        fake.pass(10 * END_KEPT);
        assert_eq!(fills.fill(2, Site::Dispatch).end(), Some(FillEnd::Breached));
        assert_eq!(fake.starts(), 4);
    }

    /// A stage filled, whose compile the store let go of since, is refused again: asked for
    /// [`END_KEPT`] after its fill's end or later, it is filled again, once, and a dispatch of it
    /// is made after that fill. Asked for before, as by a refusal from before the fill's end, it
    /// starts none.
    #[test]
    fn a_filled_stage_the_store_let_go_of_is_filled_again() {
        let fake = Fake::default();
        let fills = fake.fills();
        let _ = fills.fill(1, Site::Dispatch);
        fake.end(FillEnd::Filled);
        fake.pass(END_KEPT - Duration::from_nanos(1));
        let within = fills.fill(1, Site::Dispatch);
        assert_eq!(within.end(), Some(FillEnd::Filled), "within the time");
        assert_eq!(fake.starts(), 1);

        fake.pass(Duration::from_nanos(1));
        let again = fills.fill(1, Site::Dispatch);
        assert_eq!(again.end(), None, "asked past the time: it runs");
        assert!(Arc::ptr_eq(&again, &fills.fill(1, Site::Make)), "one fill");
        fake.end(FillEnd::Filled);
        assert_eq!(again.end(), Some(FillEnd::Filled));
        assert_eq!(fills.fill(1, Site::Dispatch).end(), Some(FillEnd::Filled));
        assert_eq!(fake.starts(), 2);
    }

    /// A stage the store refuses right after its fill, as where the helper keys it otherwise than
    /// this process, is not filled again in the run, however late it is asked for: neither one a
    /// held call's second attempt was refused for, nor one a make that began after the fill was. A
    /// make that began before its end tells nothing of the store.
    #[test]
    fn a_stage_refused_right_after_its_fill_is_not_filled_again() {
        let fake = Fake::default();
        let fills = fake.fills();
        fake.pass(END_KEPT);
        let before = fills.now();
        fake.pass(Duration::from_secs(1));
        let ending = {
            let fake = fake.clone();
            Holding::install(Rc::new(move |wait: &mut dyn FnMut()| {
                fake.end(FillEnd::Filled);
                wait();
            }))
        };
        let refused = Refused {
            error: 1,
            fill: Some(FillEnd::Filled),
        };
        let call = || held(&fills, || Err::<(), _>(1), |&stage| Some(stage));
        assert_eq!(call(), Err(refused.clone()));
        for key in [2, 3] {
            let _ = fills.fill(key, Site::Make);
            fake.end(FillEnd::Filled);
        }
        let after = fills.now();
        for (key, began) in [(2, after), (3, before)] {
            let kept = fills.fill_since(key, Site::Make, Some(began));
            assert_eq!(kept.end(), Some(FillEnd::Filled), "{key}");
        }
        assert_eq!(fake.starts(), 3);

        for _ in 0..10 {
            fake.pass(END_KEPT);
            assert_eq!(call(), Err(refused.clone()));
            let kept = fills.fill(2, Site::Make);
            assert_eq!(kept.end(), Some(FillEnd::Filled));
        }
        assert_eq!(fake.starts(), 3, "filled once each");
        assert_eq!(fills.fill(3, Site::Make).end(), None, "filled again");
        drop(ending);
    }

    /// A cancel ends every running fill as cancelled at once, cancels what runs each, and keeps
    /// nothing for their keys: the next refusal starts the fill again, and a late end of the
    /// cancelled one changes nothing.
    #[test]
    fn a_cancelled_fill_ends_at_once_and_keeps_nothing() {
        let fake = Fake::default();
        let fills = fake.fills();
        let fill = fills.fill(1, Site::Dispatch);
        let waiter = {
            let fill = Arc::clone(&fill);
            std::thread::Builder::new()
                .spawn(move || fill.wait())
                .unwrap()
        };
        fills.suspend();
        fills.resume();
        assert_eq!(waiter.join().unwrap(), FillEnd::Cancelled);
        assert_eq!(fake.cancels(), 1);
        // What ran it ends late, breached: nothing is kept.
        fake.end(FillEnd::Breached);
        assert_eq!(fill.end(), Some(FillEnd::Cancelled));
        let again = fills.fill(1, Site::Dispatch);
        assert_eq!(again.end(), None);
        assert_eq!(fake.starts(), 2);
    }

    /// Once closed, every fill asked for ends cancelled at once, and none starts.
    #[test]
    fn closed_fills_start_none() {
        let fake = Fake::default();
        let fills = fake.fills();
        let running = fills.fill(1, Site::Dispatch);
        fills.close();
        assert_eq!(running.end(), Some(FillEnd::Cancelled));
        assert_eq!(fills.fill(2, Site::Make).end(), Some(FillEnd::Cancelled));
        assert_eq!(fills.fill(1, Site::Make).end(), Some(FillEnd::Cancelled));
        assert_eq!((fake.starts(), fake.cancels()), (1, 1));
    }

    /// A suspend ends every fill running as cancelled, cancels what runs each, and ends every fill
    /// asked for while it lasts as cancelled at once, starting none; suspends nest, and once each
    /// is resumed, a key whose fill was cancelled starts its fill again.
    #[test]
    fn suspended_fills_start_none_until_resumed() {
        let fake = Fake::default();
        let fills = fake.fills();
        let running = fills.fill(1, Site::Dispatch);
        fills.suspend();
        assert_eq!(running.end(), Some(FillEnd::Cancelled));
        assert_eq!(fills.fill(1, Site::Make).end(), Some(FillEnd::Cancelled));
        assert_eq!(fills.fill(2, Site::Make).end(), Some(FillEnd::Cancelled));
        fills.suspend();
        fills.resume();
        assert_eq!(fills.fill(2, Site::Make).end(), Some(FillEnd::Cancelled));
        assert_eq!((fake.starts(), fake.cancels()), (1, 1));
        fills.resume();
        assert_eq!(fills.fill(1, Site::Dispatch).end(), None);
        assert_eq!(fills.fill(2, Site::Dispatch).end(), None);
        assert_eq!((fake.starts(), fake.cancels()), (3, 1));
    }

    /// Dropping the fills cancels what runs each, and their waiters go on.
    #[test]
    fn dropped_fills_cancel_their_fills() {
        let fake = Fake::default();
        let fills = fake.fills();
        let fill = fills.fill(1, Site::Dispatch);
        drop(fills);
        assert_eq!(fill.wait(), FillEnd::Cancelled);
        assert_eq!(fake.cancels(), 1);
        // The late end of what ran it finds no fills.
        fake.end(FillEnd::Filled);
        assert_eq!(fill.end(), Some(FillEnd::Cancelled));
    }

    /// A start that ends its fill before it returns (nothing could start) leaves the fill ended,
    /// its end kept, and its cancel dropped unrun.
    #[test]
    fn a_fill_that_cannot_start_ends_at_once() {
        let cancels = Arc::new(AtomicUsize::new(0));
        let theirs = Arc::clone(&cancels);
        let start = move |_: &u32, _: Site, done: FillDone| -> Cancel {
            done.end(FillEnd::Failed);
            let cancels = Arc::clone(&theirs);
            Box::new(move || {
                cancels.fetch_add(1, Ordering::SeqCst);
            })
        };
        let fills = StageFills::new(Box::new(start), Box::new(MonoTime::default));
        assert_eq!(fills.fill(1, Site::Dispatch).end(), Some(FillEnd::Failed));
        assert_eq!(fills.fill(1, Site::Dispatch).end(), Some(FillEnd::Failed));
        fills.close();
        assert_eq!(cancels.load(Ordering::SeqCst), 0);
    }

    /// A fill whose end is dropped unended ends failed, and that end is kept.
    #[test]
    fn a_lost_end_fails_its_fill() {
        let fake = Fake::default();
        let fills = fake.fills();
        let fill = fills.fill(1, Site::Dispatch);
        drop(fake.dones.lock().remove(0));
        assert_eq!(fill.end(), Some(FillEnd::Failed));
        assert_eq!(fills.fill(1, Site::Dispatch).end(), Some(FillEnd::Failed));
        assert_eq!((fake.starts(), fake.cancels()), (1, 0));
    }

    /// A fill cancelled while its start was still starting it is cancelled as the start returns.
    #[test]
    fn a_fill_cancelled_during_its_start_cancels_what_it_started() {
        let fill = Fill::running(Ask::of_a_call());
        let _ = fill.finish(FillEnd::Cancelled);
        let cancels = Arc::new(AtomicUsize::new(0));
        let theirs = Arc::clone(&cancels);
        fill.hold_cancel(Box::new(move || {
            theirs.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(cancels.load(Ordering::SeqCst), 1);
        // One that ended otherwise drops it.
        let filled = Fill::running(Ask::of_a_call());
        let _ = filled.finish(FillEnd::Filled);
        let theirs = Arc::clone(&cancels);
        filled.hold_cancel(Box::new(move || {
            theirs.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(cancels.load(Ordering::SeqCst), 1);
    }

    /// A call refused for a stage waits for the stage's fill, and is made once more after the
    /// fill filled the store, whose answer stands: a second refusal is not waited for again, and
    /// says the fill filled.
    #[test]
    fn a_held_call_is_made_again_once_after_its_fill() {
        let fake = Fake::default();
        let fills = Arc::new(fake.fills());
        let answers = Arc::new(Mutex::new(vec![Err::<(), _>(Some(7_u32)), Err(Some(7))]));
        let (theirs, asked) = (Arc::clone(&fills), Arc::clone(&answers));
        let call = std::thread::Builder::new()
            .spawn(move || held(&theirs, || asked.lock().remove(0), |&stage| stage))
            .unwrap();
        while fake.starts() == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!call.is_finished());
        fake.end(FillEnd::Filled);
        let refused = Refused {
            error: Some(7),
            fill: Some(FillEnd::Filled),
        };
        assert_eq!(call.join().unwrap(), Err(refused));
        assert!(answers.lock().is_empty());
        assert_eq!(fake.starts(), 1);
    }

    /// A call refused for one stage after another, as a batch of several kernels is, waits for each
    /// one's fill once, and is made after the last. A refusal for a stage waited for before stands,
    /// also where another was waited for since. After a breach a commit is made again
    /// ([`held_past_breaches`]), and a dispatch is not.
    #[test]
    fn a_held_call_waits_once_for_each_stage_it_lacks() {
        // The stages the call is refused for, in turn, before it is made; how each fill ends; and
        // how often a dispatch and a commit are made, each with whether it was in the end.
        type Case = (&'static [u32], &'static [FillEnd], [(usize, bool); 2]);
        const FILLED: FillEnd = FillEnd::Filled;
        const CASES: [Case; 5] = [
            (&[1, 2, 3], &[FILLED; 3], [(4, true); 2]),
            (&[1, 2, 1], &[FILLED; 2], [(3, false); 2]),
            (
                &[1, 2],
                &[FillEnd::Breached, FILLED],
                [(1, false), (3, true)],
            ),
            (&[1, 1], &[FillEnd::Breached], [(1, false), (2, false)]),
            (&[1, 2], &[FILLED, FillEnd::Failed], [(2, false); 2]),
        ];
        for (stages, ends, want) in CASES {
            for (past_breaches, want) in [false, true].into_iter().zip(want) {
                let fills = StageFills::new(
                    Box::new(move |&stage: &u32, _, done: FillDone| -> Cancel {
                        done.end(ends[stage as usize - 1]);
                        Box::new(|| {})
                    }),
                    Box::new(MonoTime::default),
                );
                let mut made = 0;
                let attempt = || {
                    made += 1;
                    (stages.get(made - 1)).map_or(Ok(()), |&stage| Err(stage))
                };
                let answer = if past_breaches {
                    held_past_breaches(&fills, attempt, |&stage| Some(stage))
                } else {
                    held(&fills, attempt, |&stage| Some(stage))
                };
                assert_eq!((made, answer.is_ok()), want, "{stages:?} {ends:?}");
            }
        }
    }

    /// A call refused for a stage whose fill ended otherwise than filled answers its refusal,
    /// made once, with the fill's end; a refusal that names no stage starts no fill, and names
    /// no end.
    #[test]
    fn a_held_call_answers_its_refusal_after_a_breach() {
        let fake = Fake::default();
        let fills = fake.fills();
        let _ = fills.fill(3, Site::Dispatch);
        fake.end(FillEnd::Breached);
        let mut made = 0;
        let answer: Result<(), Refused<Option<u32>>> = held(
            &fills,
            || {
                made += 1;
                Err(Some(3))
            },
            |&stage| stage,
        );
        let breached = Refused {
            error: Some(3),
            fill: Some(FillEnd::Breached),
        };
        assert_eq!((answer, made), (Err(breached), 1));
        let answer: Result<(), Refused<Option<u32>>> = held(&fills, || Err(None), |&stage| stage);
        let unnamed = Refused {
            error: None,
            fill: None,
        };
        assert_eq!(answer, Err(unnamed));
        assert_eq!(
            held(&fills, || Ok::<_, Option<u32>>(5), |&stage| stage),
            Ok(5)
        );
        assert_eq!(fake.starts(), 1);
    }

    /// A held call's wait for a running fill runs inside its thread's holder while one is
    /// installed, the one it replaced again once its holding drops; a fill ended already is waited
    /// for by none.
    #[test]
    fn a_held_wait_runs_inside_its_thread_s_holder() {
        let fake = Fake::default();
        let fills = fake.fills();
        let seen = Rc::new(RefCell::new(Vec::new()));
        let holder = |name: &'static str| -> Holder {
            let (seen, fake) = (Rc::clone(&seen), fake.clone());
            Rc::new(move |wait: &mut dyn FnMut()| {
                seen.borrow_mut().push(name);
                // The fill ends inside the hold, before its wait.
                fake.end(FillEnd::Filled);
                wait();
            })
        };
        let refusing = |stage: u32| {
            let mut attempts = 0;
            move || {
                attempts += 1;
                if attempts == 1 {
                    Err(stage)
                } else {
                    Ok(attempts)
                }
            }
        };
        let outer = Holding::install(holder("outer"));
        let inner = Holding::install(holder("inner"));
        assert_eq!(held(&fills, refusing(1), |&stage| Some(stage)), Ok(2));
        drop(inner);
        assert_eq!(held(&fills, refusing(2), |&stage| Some(stage)), Ok(2));
        assert_eq!(held(&fills, refusing(1), |&stage| Some(stage)), Ok(2));
        drop(outer);
        assert_eq!(*seen.borrow(), ["inner", "outer"]);
        assert_eq!(fake.starts(), 2);
    }

    /// A wait on a fill that does not end goes on waiting: nothing ends a fill but its end or a
    /// cancel.
    #[test]
    fn a_fill_waits_until_it_ends() {
        let fake = Fake::default();
        let fills = fake.fills();
        let fill = fills.fill(1, Site::Dispatch);
        let (sent, got) = std::sync::mpsc::channel();
        let theirs = Arc::clone(&fill);
        let waiter = std::thread::Builder::new()
            .spawn(move || sent.send(theirs.wait()))
            .unwrap();
        assert!(got.recv_timeout(Duration::from_millis(100)).is_err());
        fake.end(FillEnd::Breached);
        assert_eq!(got.recv().unwrap(), FillEnd::Breached);
        waiter.join().unwrap().unwrap();
    }

    /// A making answers the fill its make's first refusal noted, and only that one.
    #[test]
    fn a_making_answers_the_first_fill_its_make_noted() {
        let first = Fill::ended_with(FillEnd::Filled);
        let second = Fill::ended_with(FillEnd::Breached);
        let (answer, noted) = making(|| {
            refused_for(&first, Vec::new);
            refused_for(&second, Vec::new);
            7
        });
        assert_eq!(answer, 7);
        assert!(Arc::ptr_eq(&noted.unwrap().fill, &first));
        let ((), none) = making(|| ());
        assert!(none.is_none());
    }

    /// A fill noted outside a making is noted nowhere, and a making inside a make keeps its fill
    /// from the outer one.
    #[test]
    fn a_fill_is_noted_for_its_own_making_alone() {
        let stray = Fill::ended_with(FillEnd::Failed);
        refused_for(&stray, Vec::new);
        let inner = Fill::ended_with(FillEnd::Filled);
        let outer = Fill::ended_with(FillEnd::Breached);
        let (inner_noted, outer_noted) = making(|| {
            let ((), noted) = making(|| refused_for(&inner, Vec::new));
            refused_for(&outer, Vec::new);
            noted
        });
        assert!(Arc::ptr_eq(&inner_noted.unwrap().fill, &inner));
        assert!(Arc::ptr_eq(&outer_noted.unwrap().fill, &outer));
        let ((), none) = making(|| ());
        assert!(none.is_none());
    }

    /// A guess's fill is asked for by nothing until a call is refused for its stage, which joins
    /// it and starts no other.
    #[test]
    fn a_call_joins_a_guesss_fill() {
        let fake = Fake::default();
        let fills = fake.fills();
        assert!(fills.guess(1, Box::new(|| false)));
        assert!(!fills.guess(1, Box::new(|| false)));
        let ask = fake.dones.lock()[0].ask();
        assert_eq!(ask.now(), Asked::Guessed);
        let fill = fills.fill(1, Site::Make);
        assert_eq!(ask.now(), Asked::Now);
        assert_eq!(*fake.sites.lock(), [(1, Site::Guess)]);
        fake.end(FillEnd::Filled);
        assert_eq!(fill.wait(), FillEnd::Guessed);
        assert_eq!(fake.starts(), 1);
    }

    /// A guess's fill that filled the store keeps no end, joined or not: a call refused for its
    /// stage right after, as the store let go of the compile, has it filled, and no guess starts
    /// one after that.
    #[test]
    fn a_guess_that_filled_the_store_answers_no_later_refusal() {
        let fake = Fake::default();
        let fills = fake.fills();
        for (stage, joined) in [(1, false), (2, true)] {
            fills.guess(stage, Box::new(|| false));
            let before = fills.now();
            let first = joined.then(|| fills.fill(stage, Site::Make));
            fake.end(FillEnd::Filled);
            assert_eq!(
                first.and_then(|fill| fill.end()),
                joined.then_some(FillEnd::Guessed)
            );
            let own = fills.fill_since(stage, Site::Make, Some(before));
            assert_eq!(own.end(), None);
            assert_eq!(fake.sites.lock().last(), Some(&(stage, Site::Make)));
            fake.end(FillEnd::Filled);
            assert_eq!(own.end(), Some(FillEnd::Filled));
            assert!(!fills.guess(stage, Box::new(|| false)));
        }
        assert_eq!(fake.starts(), 4);
    }

    /// A dispatch that joined a guess's fill and is refused again after it, the store having let go
    /// of the compile, waits for a fill of its own, and is made after that.
    #[test]
    fn a_held_call_after_a_guess_waits_for_its_own_fill() {
        let fake = Fake::default();
        let fills = fake.fills();
        fills.guess(1, Box::new(|| false));
        let mut calls = 0;
        let mut answers = [Err(1_u32), Err(1), Ok(7)].into_iter();
        let ends = fake.clone();
        let made = std::thread::scope(|scope| {
            scope.spawn(move || {
                for starts in [1, 2] {
                    while ends.starts() < starts || !ends.waited_for() {
                        std::thread::yield_now();
                    }
                    ends.end(FillEnd::Filled);
                }
            });
            held(
                &fills,
                || {
                    calls += 1;
                    answers.next().unwrap()
                },
                |&stage| Some(stage),
            )
        });
        assert_eq!((made, calls), (Ok(7), 3));
        assert_eq!(*fake.sites.lock(), [(1, Site::Guess), (1, Site::Dispatch)]);
    }

    /// A guess's fill that failed with no call joined keeps no end, so the call it guessed at
    /// starts its own; a breach is the stage's, and is kept.
    #[test]
    fn a_failed_guess_tells_no_call_no() {
        let fake = Fake::default();
        let fills = fake.fills();
        fills.guess(1, Box::new(|| false));
        fake.end(FillEnd::Failed);
        let fill = fills.fill(1, Site::Make);
        assert_eq!(fill.end(), None);
        assert_eq!(*fake.sites.lock(), [(1, Site::Guess), (1, Site::Make)]);
        fake.end(FillEnd::Failed);
        assert_eq!(fill.end(), Some(FillEnd::Failed));
        fills.guess(2, Box::new(|| false));
        fake.end(FillEnd::Breached);
        assert_eq!(fills.fill(2, Site::Make).end(), Some(FillEnd::Breached));
    }

    /// A guess's fill that failed after a call joined it is started again for that call, once: its
    /// second end is the call's.
    #[test]
    fn a_joined_guess_that_failed_is_filled_again_for_its_call() {
        let fake = Fake::default();
        let fills = fake.fills();
        for (stage, second) in [(1, FillEnd::Filled), (2, FillEnd::Failed)] {
            fills.guess(stage, Box::new(|| false));
            let fill = fills.fill(stage, Site::Make);
            fake.end(FillEnd::Failed);
            assert_eq!(fill.end(), None);
            assert_eq!(fake.sites.lock().last(), Some(&(stage, Site::Make)));
            fake.end(second);
            assert_eq!(fill.end(), Some(second));
            assert_eq!(fills.fill(stage, Site::Make).end(), Some(second));
        }
        assert_eq!(fake.starts(), 4);
    }

    /// A joined guess's fill a suspend cancelled ends for its call, and starts none again.
    #[test]
    fn a_suspend_ends_a_joined_guess() {
        let fake = Fake::default();
        let fills = fake.fills();
        assert!(fills.open());
        fills.guess(1, Box::new(|| false));
        let fill = fills.fill(1, Site::Make);
        fills.suspend();
        assert!(!fills.open());
        assert_eq!(fill.wait(), FillEnd::Cancelled);
        fake.end(FillEnd::Cancelled);
        assert!(!fills.guess(2, Box::new(|| false)));
        assert_eq!((fake.starts(), fake.cancels()), (1, 1));
        fills.resume();
        assert!(fills.open());
    }

    /// Nothing asks for a guess's fill whose library is gone, unless a call joined it before.
    #[test]
    fn a_guess_goes_with_its_library() {
        let ask = Ask::of_a_guess(Box::new(|| true));
        assert_eq!(ask.now(), Asked::Gone);
        ask.joined();
        assert_eq!(ask.now(), Asked::Now);
    }

    /// The guesses of a making's first refusal are handed over with its fill while that runs, and
    /// are not asked for once it has ended.
    #[test]
    fn a_making_hands_over_the_guesses_of_a_running_fill_alone() {
        let ended = Fill::ended_with(FillEnd::Filled);
        let guess = || vec![Box::new(|| {}) as Guess];
        let ((), held) = making(|| refused_for(&ended, || panic!("asked for the guesses")));
        assert!(held.unwrap().guesses.is_empty());
        let fake = Fake::default();
        let fills = fake.fills();
        let fill = fills.fill(1, Site::Make);
        let ((), held) = making(|| {
            refused_for(&fill, guess);
            refused_for(&fill, || panic!("the second refusal's"));
        });
        assert_eq!(held.unwrap().guesses.len(), 1);
    }
}
