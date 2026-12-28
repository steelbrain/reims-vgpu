//! How long each command of ring 0's took to be answered, from its take off the ring to its
//! answer's post, whichever thread gave the answer and however: carried out as it was taken, on a
//! lane, or by the host later. An answer that took [`LATE_ANSWER_NS`] or longer is told to the
//! host ([`crate::Host::answer_late`]). The guest's callers of a command stop until its answer, a
//! swap of the display's among them, so such an answer is one the guest stood still for.
//!
//! What a command waited on the ring before its take is not in it: its header has no time.
//!
//! One clock read and three stores at a take, and one clock read, a load and a swap at an
//! answer's post.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// How long after its command's take an answer is late: 100 ms, six frames at 60 Hz.
pub const LATE_ANSWER_NS: u64 = 100_000_000;

/// How many commands are timed at once, by their `seqno`: one still unanswered once this many
/// more were taken is timed no longer.
const TIMED: usize = 1024;

/// A command taken and not answered yet.
#[derive(Default)]
struct Taken {
    /// Its `seqno`, 0 for none.
    seqno: AtomicU64,
    /// When it was taken.
    at_ns: AtomicU64,
    /// Its type (`RGFX_CMD_*`).
    kind: AtomicU32,
}

/// The commands taken and not answered yet, by their `seqno`'s low bits.
pub(crate) struct AnswerTimes {
    taken: Box<[Taken]>,
    /// [`LATE_ANSWER_NS`], which a test shortens.
    pub(crate) late_ns: AtomicU64,
}

impl AnswerTimes {
    /// None taken.
    pub(crate) fn new() -> AnswerTimes {
        AnswerTimes {
            taken: (0..TIMED).map(|_| Taken::default()).collect(),
            late_ns: AtomicU64::new(LATE_ANSWER_NS),
        }
    }

    /// The place of the command `seqno`.
    fn at(&self, seqno: u64) -> &Taken {
        &self.taken[seqno as usize % TIMED]
    }

    /// The command `seqno` of type `kind` was taken at `now_ns`.
    pub(crate) fn taken(&self, seqno: u64, kind: u32, now_ns: u64) {
        let taken = self.at(seqno);
        taken.at_ns.store(now_ns, Ordering::Relaxed);
        taken.kind.store(kind, Ordering::Relaxed);
        taken.seqno.store(seqno, Ordering::Release);
    }

    /// The answer to the command `seqno` was posted at `now_ns`: the command's type and how long
    /// it took, where that is late. An event's `seqno` is 0, and a command's second message is no
    /// answer.
    pub(crate) fn posted(&self, seqno: u64, now_ns: u64) -> Option<(u32, u64)> {
        let taken = self.at(seqno);
        if seqno == 0 || taken.seqno.load(Ordering::Acquire) != seqno {
            return None;
        }
        let took_ns = now_ns.saturating_sub(taken.at_ns.load(Ordering::Relaxed));
        let kind = taken.kind.load(Ordering::Relaxed);
        if taken.seqno.swap(0, Ordering::Relaxed) != seqno {
            return None;
        }
        (took_ns >= self.late_ns.load(Ordering::Relaxed)).then_some((kind, took_ns))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A late answer is told once, by its command's type and time, with others between; one in
    /// time, an event, and a command whose place a later one took are not
    #[test]
    fn a_late_answer_is_told_once() {
        let times = AnswerTimes::new();
        times.taken(7, 0x103, 1_000);
        times.taken(8, 0x2fc, 2_000);
        assert_eq!(times.posted(8, 2_000 + LATE_ANSWER_NS - 1), None, "in time");
        assert_eq!(times.posted(0, u64::MAX), None, "an event");
        let late = 1_000 + LATE_ANSWER_NS;
        assert_eq!(times.posted(7, late), Some((0x103, LATE_ANSWER_NS)));
        assert_eq!(times.posted(7, late), None, "its second message");
        assert_eq!(times.posted(9, u64::MAX), None, "never taken");

        times.taken(10, 1, 0);
        times.taken(10 + TIMED as u64, 2, 5);
        assert_eq!(times.posted(10, u64::MAX), None, "its place taken");
        assert_eq!(
            times.posted(10 + TIMED as u64, 5 + 2 * LATE_ANSWER_NS),
            Some((2, 2 * LATE_ANSWER_NS))
        );
    }
}
