//! Fake: a platform's stage fills ([`FakeStages`]), what the fake's refusals of a stage
//! ([`Step::Stage`](super::script::Step::Stage), [`FakeStages::refuse_next_prepare`]) hand their
//! stage to, and the test's hands on each fill.
//!
//! The fills are a [`StageFills`] of `u64` stages whose start runs nothing: each fill runs until
//! the test ends it ([`FakeStages::end`]) or a cancel ends it. The fake answers a stage's refusal
//! as the rt platform does: a dispatch waits for its stage's fill, and is made once more after the
//! fill filled the store, else answered as refused ([`FakeStages::refused`]); a make ahead hands
//! its stage over and waits for nothing.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::core::platform::os::clock::MonoTime;
use crate::core::platform::stage::{Asked, Cancel, FillDone, FillEnd, Guess, Site, StageFills};
use crate::core::sync::Mutex;

/// The fake's stage fills, and what the test sees of them.
pub struct FakeStages {
    fills: Arc<StageFills<u64>>,
    seen: Arc<Seen>,
}

impl std::fmt::Debug for FakeStages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeStages")
            .field("started", &self.started())
            .field("cancels", &self.cancels())
            .finish_non_exhaustive()
    }
}

/// What the test sees of the fills.
#[derive(Default)]
struct Seen {
    /// Each fill started, by stage, with the site it was started for, in order, with its end until
    /// the test ends it.
    started: Mutex<Vec<(u64, Site, Option<FillDone>)>>,
    /// How many fills a cancel ended.
    cancels: AtomicUsize,
    /// The calls answered as refused after their stage's fill: their selector and stage.
    refused: Mutex<Vec<(&'static str, u64)>>,
    /// The stages the next makes ahead refuse, one each, in order.
    prepares: Mutex<VecDeque<u64>>,
    /// The stages the next held create guesses at.
    guesses: Mutex<Vec<u64>>,
    /// The library of the guesses is gone.
    gone: AtomicBool,
    /// What each guess runs first, where the test gave it.
    first: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl Default for FakeStages {
    fn default() -> FakeStages {
        FakeStages::new()
    }
}

impl FakeStages {
    /// Fills that run until the test ends them.
    pub fn new() -> FakeStages {
        let seen = Arc::new(Seen::default());
        let theirs = Arc::clone(&seen);
        let start = move |&stage: &u64, site: Site, done: FillDone| -> Cancel {
            theirs.started.lock().push((stage, site, Some(done)));
            let seen = Arc::clone(&theirs);
            Box::new(move || {
                seen.cancels.fetch_add(1, Ordering::SeqCst);
            })
        };
        // Their clock stands still: a failed end is kept for the test.
        let fills = StageFills::new(Box::new(start), Box::new(MonoTime::default));
        FakeStages {
            fills: Arc::new(fills),
            seen,
        }
    }

    /// The fills, which the fake's refusals hand their stage to.
    pub fn fills(&self) -> &StageFills<u64> {
        &self.fills
    }

    /// The stage of each fill started, in order.
    pub fn started(&self) -> Vec<u64> {
        let started = self.seen.started.lock();
        started.iter().map(|&(stage, _, _)| stage).collect()
    }

    /// The stage of each fill started and the site it was started for, in order.
    pub fn started_at(&self) -> Vec<(u64, Site)> {
        let started = self.seen.started.lock();
        started
            .iter()
            .map(|&(stage, site, _)| (stage, site))
            .collect()
    }

    /// Ends the first fill of `stage` the test has not ended with `end`, on this thread; false
    /// where there is none.
    pub fn end(&self, stage: u64, end: FillEnd) -> bool {
        let done = {
            let mut started = self.seen.started.lock();
            started
                .iter_mut()
                .find(|(of, _, done)| *of == stage && done.is_some())
                .and_then(|(_, _, done)| done.take())
        };
        match done {
            Some(done) => {
                done.end(end);
                true
            }
            None => false,
        }
    }

    /// Has the next create refused for its stage guess at the creates of `stages`, each to be
    /// refused for its stage too.
    pub fn guess_next(&self, stages: &[u64]) {
        *self.seen.guesses.lock() = stages.to_vec();
    }

    /// Has each guess from now on run `first` before it asks for its fill.
    pub fn have_guesses_run(&self, first: impl Fn() + Send + Sync + 'static) {
        *self.seen.first.lock() = Some(Arc::new(first));
    }

    /// The library of the guesses made so far goes.
    pub fn let_go_of_the_library(&self) {
        self.seen.gone.store(true, Ordering::SeqCst);
    }

    /// What asks now for the first fill of `stage` the test has not ended; `None` where there is
    /// none.
    pub fn asked(&self, stage: u64) -> Option<Asked> {
        let started = self.seen.started.lock();
        let of = |(of, _, done): &(u64, Site, Option<FillDone>)| {
            done.as_ref().filter(|_| *of == stage).map(FillDone::ask)
        };
        started.iter().find_map(of).map(|ask| ask.now())
    }

    /// The guesses a held create hands over, where the test asked ([`Self::guess_next`]).
    pub(crate) fn take_guesses(&self) -> Vec<Guess> {
        (std::mem::take(&mut *self.seen.guesses.lock()).into_iter())
            .map(|stage| -> Guess {
                let (fills, seen) = (Arc::clone(&self.fills), Arc::clone(&self.seen));
                Box::new(move || {
                    let first = seen.first.lock().clone();
                    if let Some(first) = first {
                        first();
                    }
                    let gone = move || seen.gone.load(Ordering::SeqCst);
                    fills.guess(stage, Box::new(gone));
                })
            })
            .collect()
    }

    /// How many fills a cancel ended.
    pub fn cancels(&self) -> usize {
        self.seen.cancels.load(Ordering::SeqCst)
    }

    /// The calls answered as refused after their stage's fill, each its selector and stage, in
    /// order.
    pub fn refused(&self) -> Vec<(&'static str, u64)> {
        self.seen.refused.lock().clone()
    }

    /// Notes the call `sel` answered as refused after the fill of `stage`.
    pub(crate) fn note_refused(&self, sel: &'static str, stage: u64) {
        self.seen.refused.lock().push((sel, stage));
    }

    /// Has the next make ahead not yet refused refuse for `stage`, which it hands to the fills.
    pub fn refuse_next_prepare(&self, stage: u64) {
        self.seen.prepares.lock().push_back(stage);
    }

    /// The stage a make ahead refuses for, where the test asked ([`Self::refuse_next_prepare`]).
    pub(crate) fn prepare_refusal(&self) -> Option<u64> {
        self.seen.prepares.lock().pop_front()
    }
}
