//! The clock of the host's CPUs that run the guest's, as the guest hands its frames over
//! ([`HandOvers`]): for a minute's line, which has it at the frames that came late beside those in
//! time (`super`, "What every log has").
//!
//! A frame is late here where it comes further from the one before it than a frame of the window's
//! may be shown after the one before it, by the guest's pace ([`HandOvers::pace`]). One after a
//! pause is neither late nor in time.
//!
//! **Its cost** is on the thread that takes the guest's present, once the present is handed on. A
//! frame in time stores one time and compares two, and once a second it reads the clocks. A late
//! frame reads them too. A read is two `pread`s for each vCPU, 0.14 ms in all with 8 of them
//! (`os::each_vcpu_clock`): under 1 % of the thread's time where each frame of 60 a second is late.

use std::sync::atomic::{AtomicU64, Ordering};

use reims_vgpu_vulkan::core::sync::Mutex;

use super::PAUSE;

/// How long after a read at a frame in time the next is: a second.
const IN_TIME_EACH: u64 = 1_000_000_000;

/// The fewest reads of each kind that a line's figures are of.
const READS_LEAST: u32 = 5;

/// The clocks read, by percent.
#[derive(Clone, Copy)]
struct Shares {
    reads: u32,
    by_percent: [u32; 101],
}

impl Default for Shares {
    fn default() -> Self {
        Shares {
            reads: 0,
            by_percent: [0; 101],
        }
    }
}

impl Shares {
    /// Adds what `read` hands it, one clock of each vCPU's; a read of none is none.
    fn add(&mut self, read: impl FnOnce(&mut dyn FnMut(u32))) {
        let mut any = false;
        read(&mut |percent| {
            let at = usize::try_from(percent.min(100)).unwrap_or(100);
            if let Some(count) = self.by_percent.get_mut(at) {
                *count = count.saturating_add(1);
                any = true;
            }
        });
        self.reads += u32::from(any);
    }

    /// The percent in the middle of them; `None` of fewer than [`READS_LEAST`] reads.
    fn middle(&self) -> Option<u32> {
        if self.reads < READS_LEAST {
            return None;
        }
        let half = self.by_percent.iter().sum::<u32>().div_ceil(2);
        let mut passed = 0;
        (0..).zip(&self.by_percent).find_map(|(percent, count)| {
            passed += count;
            (passed >= half).then_some(percent)
        })
    }
}

/// The reads since the look before.
#[derive(Default)]
struct Reads {
    /// When the last at a frame in time was.
    in_time_at: u64,
    late: Shares,
    in_time: Shares,
}

/// The guest's hand-overs of a display's frames.
#[derive(Default)]
pub(super) struct HandOvers {
    /// When the last was, on rt's host clock; 0 before the first.
    last: AtomicU64,
    /// How long after the one before it a frame may come and not be late; 0 while the guest's pace
    /// isn't known.
    in_time_for: AtomicU64,
    reads: Mutex<Reads>,
}

impl HandOvers {
    /// A frame that comes more than `in_time_for` after the one before it is late from now on; none
    /// is for 0.
    pub(super) fn pace(&self, in_time_for: u64) {
        self.in_time_for.store(in_time_for, Ordering::Relaxed);
    }

    /// The guest handed a frame over at `now`; `read` hands on each vCPU's clock, and is called
    /// where the frame has a read (the module doc).
    pub(super) fn came(&self, now: u64, read: impl FnOnce(&mut dyn FnMut(u32))) {
        let last = self.last.swap(now, Ordering::Relaxed);
        let in_time_for = self.in_time_for.load(Ordering::Relaxed);
        let gap = now.saturating_sub(last);
        if last == 0 || in_time_for == 0 || gap >= PAUSE {
            return;
        }
        let mut reads = self.reads.lock();
        if gap > in_time_for {
            reads.late.add(read);
        } else if now.saturating_sub(reads.in_time_at) >= IN_TIME_EACH {
            reads.in_time_at = now;
            reads.in_time.add(read);
        }
    }

    /// The middle clock at the late frames since the call before and at those in time, in percent
    /// of the highest; `None` where one of the two has too few reads ([`READS_LEAST`]).
    pub(super) fn middles(&self) -> Option<(u32, u32)> {
        let mut reads = self.reads.lock();
        let in_time_at = reads.in_time_at;
        let was = std::mem::replace(
            &mut *reads,
            Reads {
                in_time_at,
                ..Reads::default()
            },
        );
        drop(reads);
        was.late.middle().zip(was.in_time.middle())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// The clocks are read at each late frame and once a second at one in time, and a minute has
    /// the middle of both or none; a frame after a pause, or before the guest's pace is known, has
    /// no read
    #[test]
    fn the_clock_is_read_at_late_frames_and_once_a_second_in_time() {
        let hand_overs = HandOvers::default();
        let reads = std::cell::Cell::new(0);
        let mut now = 5_000 * MS;
        let mut came = |after: u64, clocks: &[u32]| {
            now += after * MS;
            let before = reads.get();
            hand_overs.came(now, |take| {
                reads.set(reads.get() + 1);
                clocks.iter().for_each(|&percent| take(percent));
            });
            reads.get() - before
        };
        assert_eq!(came(0, &[50]) + came(40, &[50]), 0, "no pace yet");
        hand_overs.pace(25 * MS);
        // Ten seconds at 100 frames a second.
        let in_time: u32 = (0..1_000).map(|_| came(10, &[60, 62, 90])).sum();
        assert_eq!(in_time, 10);
        assert_eq!(came(300, &[1]), 0, "a pause");
        for _ in 0..4 {
            assert_eq!(came(26, &[40, 45, 100]), 1);
        }
        assert_eq!(hand_overs.middles(), None, "four late ones are too few");
        for _ in 0..5 {
            came(26, &[40, 45, 120]);
        }
        assert_eq!(hand_overs.middles(), None, "none in time since");
        for _ in 0..500 {
            came(10, &[60, 62, 90]);
        }
        for _ in 0..5 {
            came(26, &[40, 45, 120]);
        }
        assert_eq!(hand_overs.middles(), Some((45, 62)));
        for _ in 0..500 {
            came(10, &[]);
            came(26, &[]);
        }
        assert_eq!(hand_overs.middles(), None, "a host that says nothing");
    }
}
