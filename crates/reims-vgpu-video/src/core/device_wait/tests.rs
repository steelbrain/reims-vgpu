use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::*;
use crate::core::runtime::StdRuntime;
use crate::core::runtime::virtual_time::VirtualRuntime;

/// Work whose device is done once `done` is set, which counts its drops, and which may write
/// what its keeper lent where `lent`.
struct Work {
    done: Arc<AtomicBool>,
    dropped: Arc<AtomicUsize>,
    lent: bool,
}

impl Unfinished for Work {
    fn finished(&mut self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    fn writes_lent(&self) -> bool {
        self.lent
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

fn work() -> (Box<Work>, Arc<AtomicBool>, Arc<AtomicUsize>) {
    work_writing(true)
}

/// [`work`], which may write what its keeper lent where `lent`.
fn work_writing(lent: bool) -> (Box<Work>, Arc<AtomicBool>, Arc<AtomicUsize>) {
    let done = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicUsize::new(0));
    (
        Box::new(Work {
            done: Arc::clone(&done),
            dropped: Arc::clone(&dropped),
            lent,
        }),
        done,
        dropped,
    )
}

/// Waits up to 5 s of real time for `ready`.
fn eventually(mut ready: impl FnMut() -> bool) -> bool {
    let real = StdRuntime;
    poll_until(&real, real.deadline_in(Duration::from_secs(5)), || {
        ready().then_some(())
    })
    .is_some()
}

/// Work done at once is answered without a pause.
#[test]
fn work_already_done_is_answered_at_once() {
    let clock = VirtualRuntime::default();
    let mut asked = 0;
    let answer = poll_until(&clock, clock.deadline_in(DEVICE_WAIT), || {
        asked += 1;
        Some(7)
    });
    assert_eq!((answer, asked), (Some(7), 1));
}

/// Work that never finishes is given up at the deadline, on the runtime's
/// clock, here virtual, with its question asked once more there.
#[test]
fn work_that_never_finishes_is_given_up_at_its_deadline() {
    let clock = Arc::new(VirtualRuntime::default());
    let runtime: Arc<dyn Runtime> = clock.clone();
    let asked = Arc::new(AtomicUsize::new(0));
    let polled = {
        let runtime = Arc::clone(&runtime);
        let asked = Arc::clone(&asked);
        StdRuntime::thread("test-poll", move || {
            poll_until(&*runtime, deadline(&*runtime), || {
                asked.fetch_add(1, Ordering::SeqCst);
                None::<()>
            })
        })
        .expect("a thread")
    };
    // It sleeps on the clock, its question asked and unanswered: an advance made before then
    // would have it sleep from the advanced time straight to the deadline.
    let waits = clock.wait_for_looks(1, Duration::from_secs(5), || polled.is_finished());
    assert!(waits, "no sleep on the clock");
    // Counted before the advance, which the woken poll's next question may follow at once.
    let before = asked.load(Ordering::SeqCst);
    clock.advance(DEVICE_WAIT - Duration::from_millis(1));
    assert!(eventually(|| asked.load(Ordering::SeqCst) > before));
    assert!(!polled.is_finished(), "given up before its deadline");
    clock.advance(Duration::from_millis(1));
    let answered = polled.join().unwrap_or(Some(()));
    assert_eq!(answered, None);
}

/// Work done just before the deadline is taken, however late the poll
/// wakes.
#[test]
fn work_done_by_its_deadline_is_taken() {
    let clock = Arc::new(VirtualRuntime::default());
    let runtime: Arc<dyn Runtime> = clock.clone();
    let done = Arc::new(AtomicBool::new(false));
    let polled = {
        let runtime = Arc::clone(&runtime);
        let done = Arc::clone(&done);
        StdRuntime::thread("test-poll", move || {
            poll_until(&*runtime, deadline(&*runtime), || {
                done.load(Ordering::SeqCst).then_some("done")
            })
        })
        .expect("a thread")
    };
    done.store(true, Ordering::SeqCst);
    clock.advance(DEVICE_WAIT * 2);
    assert_eq!(polled.join().unwrap_or(None), Some("done"));
}

/// A thread's polls are told as they went: each question, the longest its answer took and the
/// longest pause before the next, once, since the thread last asked.
#[test]
fn a_thread_s_polls_are_told_as_they_went() {
    let runtime = StdRuntime;
    let slow = Duration::from_millis(20);
    Polled::take();
    let mut asked = 0;
    let answered = poll_until(&runtime, deadline(&runtime), || {
        asked += 1;
        if asked == 2 {
            std::thread::sleep(slow);
        }
        (asked == 3).then_some(())
    });
    assert_eq!(answered, Some(()));
    let polled = Polled::take();
    assert_eq!(polled.asked, 3);
    assert!(polled.longest_answer >= slow, "{polled:?}");
    assert!(polled.longest_pause >= QUICK_POLL, "{polled:?}");
    assert_eq!(Polled::take(), Polled::default());
}

/// The pauses are short while a frame's work may be about to finish, and
/// longer after: a device that never finishes is asked 50 times a second
/// after its first 50 ms, not 10,000.
#[test]
fn a_poll_slows_down_after_its_quick_start() {
    assert_eq!(pause_after(Duration::ZERO), QUICK_POLL);
    assert_eq!(
        pause_after(QUICK_POLLS_FOR - Duration::from_nanos(1)),
        QUICK_POLL
    );
    assert_eq!(pause_after(QUICK_POLLS_FOR), SLOW_POLL);
    assert_eq!(pause_after(DEVICE_WAIT), SLOW_POLL);
    let questions = QUICK_POLLS_FOR.as_micros() / QUICK_POLL.as_micros()
        + (DEVICE_WAIT - QUICK_POLLS_FOR).as_micros() / SLOW_POLL.as_micros();
    assert!(questions < 6_000, "{questions} questions in a whole wait");
}

/// Kept work is let go once its device is done, on the list's thread, and
/// work still running stays kept.
#[test]
fn kept_work_is_let_go_once_its_device_is_done() {
    let clock = Arc::new(VirtualRuntime::default());
    let runtime: Arc<dyn Runtime> = clock.clone();
    let lingering = Lingering::new(&runtime);
    let (first, first_done, first_dropped) = work();
    let (second, _second_done, second_dropped) = work();
    lingering.keep("frame 1", first);
    lingering.keep("frame 2", second);
    assert_eq!(lingering.count(), 2);
    clock.advance(LINGER_POLL);
    assert_eq!(first_dropped.load(Ordering::SeqCst), 0);
    first_done.store(true, Ordering::SeqCst);
    let mut ticks = 0;
    assert!(eventually(|| {
        if ticks < 1000 {
            clock.advance(LINGER_POLL);
            ticks += 1;
        }
        first_dropped.load(Ordering::SeqCst) == 1
    }));
    assert_eq!(lingering.count(), 1);
    assert_eq!(second_dropped.load(Ordering::SeqCst), 0, "kept work let go");
}

/// Work found done is no longer held at once, so that its keeper goes on, and is dropped only once
/// no caller puts the drops off ([`Lingering::put_off`]): what the keeper still asks of the driver
/// before it answers the guest never stands behind them. Without one, it is dropped a round after.
#[test]
fn a_kept_work_s_drop_waits_for_the_callers_that_put_it_off() {
    let runtime = StdRuntime::shared();
    let lingering = Lingering::new(&runtime);
    let mark = KeptMark::here();
    let (kept, done, dropped) = work();
    lingering.keep("a stalled copy", kept);
    let (first, second) = (lingering.put_off(), lingering.put_off());
    done.store(true, Ordering::SeqCst);
    assert!(eventually(|| !lingering.holds_since(mark)));
    drop(first);
    std::thread::sleep(3 * LINGER_POLL);
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "dropped while put off");
    assert_eq!(lingering.count(), 1, "still kept");
    drop(second);
    assert!(eventually(|| dropped.load(Ordering::SeqCst) == 1));
    assert_eq!(lingering.count(), 0);
}

/// The thread ends once nothing is kept, and the next work kept starts
/// another.
#[test]
fn the_list_asks_again_after_it_has_emptied() {
    let runtime = StdRuntime::shared();
    let lingering = Lingering::new(&runtime);
    for _ in 0..2 {
        let (kept, done, dropped) = work();
        lingering.keep("a frame", kept);
        done.store(true, Ordering::SeqCst);
        assert!(eventually(|| dropped.load(Ordering::SeqCst) == 1));
        assert!(eventually(|| !lingering.shared.lock().running));
        assert_eq!(lingering.count(), 0);
    }
}

/// A mark asks after the work its thread kept after it alone: not work kept
/// before it, nor work another thread kept; and that work is let go once
/// its device is done, before what it kept is dropped.
#[test]
fn a_mark_asks_after_what_its_thread_kept_after_it() {
    let runtime = StdRuntime::shared();
    let lingering = Lingering::new(&runtime);
    let (before, before_done, _) = work();
    lingering.keep("kept before the mark", before);
    let mark = KeptMark::here();
    assert!(!lingering.holds_since(mark), "work kept before the mark");
    let (elsewhere, elsewhere_done, _) = work();
    std::thread::scope(|s| {
        s.spawn(|| lingering.keep("kept on another thread", elsewhere));
    });
    assert!(!lingering.holds_since(mark), "work another thread kept");
    let (after, after_done, after_dropped) = work();
    lingering.keep("kept after the mark", after);
    assert!(lingering.holds_since(mark));
    assert_eq!(lingering.count(), 3);
    after_done.store(true, Ordering::SeqCst);
    assert!(eventually(|| !lingering.holds_since(mark)));
    assert!(eventually(|| after_dropped.load(Ordering::SeqCst) == 1));
    assert_eq!(lingering.count(), 2, "the rest still kept");
    before_done.store(true, Ordering::SeqCst);
    elsewhere_done.store(true, Ordering::SeqCst);
    assert!(eventually(|| lingering.count() == 0));
}

/// Work that writes nothing its keeper lent ([`Unfinished::writes_lent`]) is kept as any, and a
/// mark does not hold it, up to [`UNHELD_MOST`] kept at once: one kept past them is held as any
/// other, so that the caller's hold, and its bound, apply to it as before. Once one of them is
/// let go, the next is kept unheld again. Work that may write what was lent is held whatever
/// else is kept.
#[test]
fn work_that_writes_nothing_lent_is_kept_unheld_up_to_its_cap() {
    let runtime = StdRuntime::shared();
    let lingering = Lingering::new(&runtime);
    let mark = KeptMark::here();
    let mut unheld = Vec::new();
    for _ in 0..UNHELD_MOST {
        let (kept, done, dropped) = work_writing(false);
        lingering.keep("a decode into the backend's own surface", kept);
        assert!(!lingering.holds_since(mark), "it writes nothing lent");
        unheld.push((done, dropped));
    }
    assert_eq!(lingering.count(), UNHELD_MOST, "kept all the same");
    let (past, past_done, past_dropped) = work_writing(false);
    lingering.keep("a decode past the cap", past);
    assert!(lingering.holds_since(mark), "held past the cap");
    past_done.store(true, Ordering::SeqCst);
    assert!(eventually(|| past_dropped.load(Ordering::SeqCst) == 1));
    assert!(!lingering.holds_since(mark));
    let (first_done, first_dropped) = &unheld[0];
    first_done.store(true, Ordering::SeqCst);
    assert!(eventually(|| first_dropped.load(Ordering::SeqCst) == 1));
    let mark = KeptMark::here();
    let (again, again_done, _) = work_writing(false);
    lingering.keep("a decode within the cap again", again);
    assert!(
        !lingering.holds_since(mark),
        "a place let go is taken again"
    );
    let (lent, lent_done, _) = work();
    lingering.keep("a write into lent memory", lent);
    assert!(
        lingering.holds_since(mark),
        "work that may write what was lent"
    );
    for done in [&unheld[1].0, &again_done, &lent_done] {
        done.store(true, Ordering::SeqCst);
    }
    assert!(eventually(|| lingering.count() == 0));
    assert_eq!(lingering.shared.lock().unheld, 0, "every place let go");
}
