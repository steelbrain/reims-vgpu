//! When a frame was heard, on the service's own clock. The radio notes its own time, and the frame
//! reaches the service later by a time that varies; the shortest such delay of the last seconds
//! ties the two clocks together.

/// How long a tie of the clocks counts, in microseconds. Two clocks that differ by 50 parts in a
/// million, more than cards' do, are 0.4 ms apart after it.
const COUNTS: u64 = 4_000_000;
/// A difference from the tie past which the radio's time started anew, as a card's does when its
/// driver starts it again.
const JUMPED: i64 = 1_000_000;

/// The tie of the radio's clock and the service's.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stamp {
    /// The least difference of the time now counted in, and of the one before.
    least: Option<i64>,
    before: Option<i64>,
    since: u64,
}

impl Stamp {
    /// How long before `now`, on the service's clock, a frame was heard that the radio stamped with
    /// `time`, in microseconds.
    pub fn ago(&mut self, time: u64, now: u64) -> u32 {
        let differs = now.wrapping_sub(time).cast_signed();
        let tie = match (self.least, self.before) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if tie.is_some_and(|tie| differs.abs_diff(tie) > JUMPED.unsigned_abs()) {
            *self = Stamp::default();
        }
        if now.saturating_sub(self.since) >= COUNTS {
            self.before = self.least.take();
            self.since = now;
        }
        let least = self.least.map_or(differs, |l| l.min(differs));
        self.least = Some(least);
        let tie = self.before.map_or(least, |b| b.min(least));
        u32::try_from(differs.saturating_sub(tie)).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_delay_past_the_shortest_is_told() {
        let mut s = Stamp::default();
        assert_eq!(s.ago(1_000, 500_000), 0);
        assert_eq!(s.ago(2_000, 501_700), 700);
        assert_eq!(s.ago(3_000, 501_900), 0, "a shorter one than any before");
        assert_eq!(s.ago(4_000, 503_000), 100);
    }

    #[test]
    fn clocks_that_drift_apart_stay_tied() {
        let mut s = Stamp::default();
        // The radio's is 40 parts in a million slow, and each second frame is 300 late.
        for n in 0_u64..600 {
            let now = n * 100_000;
            let late = if n % 2 == 0 { 0 } else { 300 };
            let radio = now - now * 40 / 1_000_000;
            let ago = s.ago(radio, now + late);
            assert!(
                (late as u32..late as u32 + 400).contains(&ago),
                "{n}: {ago}"
            );
        }
    }

    #[test]
    fn a_radio_that_starts_anew_is_tied_anew() {
        let mut s = Stamp::default();
        s.ago(90_000_000, 100_000_000);
        assert_eq!(s.ago(5, 100_200_000), 0);
        assert_eq!(s.ago(1_005, 100_201_050), 50);
        // Times near either end of the count, which a broken radio could give.
        for time in [u64::MAX, 0, 1 << 63] {
            s.ago(time, 100_300_000);
        }
    }
}
