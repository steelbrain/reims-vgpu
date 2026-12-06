//! What a decode's stalled sync keeps for the landing that waits on it, off the GPU
//! (`super::keep_stalled_target`, `super::Kept`): the pool's own work holds nothing, and a
//! target's decode is kept on the sync's thread, held, whether its own wait or an earlier
//! frame's stalled the pool, holding the target until it is let go.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::{Kept, keep_stalled_target};
use crate::core::device_wait::{KeptMark, Lingering, Unfinished, poll_until};
use crate::core::runtime::{Runtime as _, StdRuntime};
use crate::vaapi::va::display::Error;
use crate::video_delay::Delay;

/// A test's stand-in for a target (`super::Target`): each clone a hold of its surface, which is
/// destroyed as the last goes.
type Target = Arc<()>;

/// Work a test keeps in place of a target's decode (`super::keep_stalled_target`): done once its
/// flag is set, holding what it was handed with it (`_holding`) until it is dropped, and, as the
/// decode's kept work (`wait::keep_delayed`), work that may write what its keeper was lent.
struct Decode {
    done: Arc<AtomicBool>,
    _holding: Option<Target>,
}

impl Unfinished for Decode {
    fn finished(&mut self) -> bool {
        self.done.load(Ordering::SeqCst)
    }
}

/// Waits up to 5 s of real time for `ready`.
fn eventually(mut ready: impl FnMut() -> bool) -> bool {
    let real = StdRuntime;
    let deadline = real.deadline_in(Duration::from_secs(5));
    poll_until(&real, deadline, || ready().then_some(())).is_some()
}

/// What a sync keeps on `lingering` under a mark taken before it, as a landing's: the pool's own
/// work where the sync stalls the pool (`stalls_pool`), as `PoolInner::stall_delayed` keeps it,
/// then the surface's decode, holding what it was handed, where the surface is a target
/// (`target`) and the sync answered `synced`. Answers the mark, how many times the decode was
/// kept, and the flag that finishes it.
fn synced(
    lingering: &Lingering,
    stalls_pool: bool,
    target: Option<&Target>,
    synced: Result<(), Error>,
) -> (KeptMark, usize, Arc<AtomicBool>) {
    let mark = KeptMark::here();
    if stalls_pool {
        let pool = Kept {
            _context: None,
            pools: Vec::new(),
            delay: Delay::none(),
        };
        lingering.keep(
            "a stalled decoder's NV12 1920x1088 surfaces",
            Box::new(pool),
        );
    }
    let done = Arc::new(AtomicBool::new(false));
    let mut kept = 0;
    keep_stalled_target(target, &synced, |holding| {
        kept += 1;
        let done = Arc::clone(&done);
        let decode = Box::new(Decode {
            done,
            _holding: holding,
        });
        lingering.keep("a stalled decode into a target", decode);
    });
    (mark, kept, done)
}

/// A stalled pool's own work writes only its surfaces (`Kept::writes_lent`), so a pool surface's
/// stalled sync holds nothing; a target's, whose decode writes the caller's memory, keeps that
/// decode on the sync's thread, held until it is let go, whether its own wait stalled or an
/// earlier frame had stalled the pool, so that the sync answered at once and the pool was kept
/// before the landing's mark. A target's sync that answered, done or failed, keeps nothing.
#[test]
fn a_targets_stalled_decode_is_kept_held_and_a_pools_own_work_holds_nothing() {
    let pool = Kept {
        _context: None,
        pools: Vec::new(),
        delay: Delay::none(),
    };
    assert!(!pool.writes_lent(), "a stalled pool writes only its own");
    let runtime = StdRuntime::shared();
    let lingering = Lingering::new(&runtime);
    let stalled = || Err(Error::Stalled("a decode in time".into()));

    let target = Target::default();
    let (mark, kept, _) = synced(&lingering, true, None, stalled());
    assert_eq!(kept, 0, "a pool surface's decode is the pool's work");
    assert!(
        !lingering.holds_since(mark),
        "the pool's work holds nothing"
    );
    assert!(eventually(|| lingering.count() == 0));

    let (mark, kept, done) = synced(&lingering, true, Some(&target), stalled());
    assert_eq!(kept, 1, "a target's stalled decode: kept once");
    assert!(
        lingering.holds_since(mark),
        "a target's stalled decode: held"
    );
    done.store(true, Ordering::SeqCst);
    assert!(eventually(|| !lingering.holds_since(mark)));
    assert!(eventually(|| lingering.count() == 0));

    let earlier = Err(Error::Stalled(
        "a decode in time, of an earlier frame of the pool".into(),
    ));
    let (mark, kept, done) = synced(&lingering, false, Some(&target), earlier);
    assert_eq!(kept, 1, "a target of a pool stalled already: kept");
    assert!(
        lingering.holds_since(mark),
        "a target of a pool stalled already: held"
    );
    done.store(true, Ordering::SeqCst);
    assert!(eventually(|| !lingering.holds_since(mark)));

    let failed = Err(Error::Unsupported("a decode that failed".into()));
    for (case, answer) in [("done", Ok(())), ("failed", failed)] {
        let (mark, kept, _) = synced(&lingering, false, Some(&target), answer);
        assert_eq!(kept, 0, "a target's decode {case}: nothing kept");
        assert!(!lingering.holds_since(mark), "a target's decode {case}");
    }
    assert!(eventually(|| lingering.count() == 0));
}

/// A target's stalled decode is kept holding the target (`super::keep_stalled_target`), so that
/// the target's surface, destroyed only as its last holder goes (`Imported`'s drop in
/// `super::super::target`), outlives each of the kept decode's asks, which name it
/// (`wait::Work`). The surface's drop keeps the target too (`Surface`'s drop), and that keep may
/// be let go first: its ask found the driver done where the decode's found the display busy, or
/// it was kept during a sweep and so is asked first. Held by that keep alone, the target went
/// with it, and the decode's next ask named a destroyed surface, an error that kept the decode,
/// held, until the process ended.
#[test]
fn a_targets_kept_decode_holds_the_target_past_its_surfaces_keep() {
    let runtime = StdRuntime::shared();
    let lingering = Lingering::new(&runtime);
    let target = Target::default();
    let stalled = Err(Error::Stalled("a decode in time".into()));
    let (mark, kept, decoded) = synced(&lingering, false, Some(&target), stalled);
    assert_eq!(kept, 1, "a target's stalled decode: kept once");
    assert_eq!(
        Arc::strong_count(&target),
        2,
        "the kept decode holds the target"
    );

    // The surface's drop keeps the target as its own work; the driver answers it done first.
    let dropped = Arc::new(AtomicBool::new(false));
    let surface = Box::new(Decode {
        done: Arc::clone(&dropped),
        _holding: Some(Arc::clone(&target)),
    });
    lingering.keep("a stalled decoder's target", surface);
    dropped.store(true, Ordering::SeqCst);
    // A work is no longer counted just before it is dropped: its hold goes a moment later.
    let let_go = |kept: usize, holds: usize| {
        lingering.count() == kept && Arc::strong_count(&target) == holds
    };
    assert!(
        eventually(|| let_go(1, 2)),
        "the surface's keep let go first: the decode's still holds the target"
    );
    assert!(lingering.holds_since(mark), "the decode: still held");

    decoded.store(true, Ordering::SeqCst);
    assert!(
        eventually(|| let_go(0, 1)),
        "the decode let go: the target with it"
    );
    assert!(!lingering.holds_since(mark));
}
