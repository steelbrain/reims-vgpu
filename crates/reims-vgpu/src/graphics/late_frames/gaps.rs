//! The gaps between the frames a display showed ([`Gaps`]), and the one in the middle of them: for
//! a minute's line (`super`, "What every log has").
//!
//! **Its cost**: a gap adds one to a number of a table of a fixed size, and allocates nothing. Once a
//! minute the middle is looked for and the table cleared.

use reims_vgpu_vulkan::core::num::{ToU64 as _, ToUsize as _};

use super::PAUSE;

/// How finely the gaps are told apart: a tenth of a millisecond, as the lines have them.
const STEP: u64 = 100_000;

/// The gaps told apart: each step up to a pause's length, and all longer ones as that.
#[expect(
    clippy::as_conversions,
    reason = "a count of 2,500, in a constant, where no trait's method runs"
)]
const KINDS: usize = (PAUSE / STEP) as usize + 1;

/// How many gaps there were of each length since the last were taken.
pub(super) struct Gaps {
    /// By length, in steps, to the nearest.
    by_step: [u32; KINDS],
    count: u64,
}

impl Default for Gaps {
    fn default() -> Self {
        Gaps {
            by_step: [0; KINDS],
            count: 0,
        }
    }
}

impl Gaps {
    /// Adds a gap of `ns`.
    pub(super) fn add(&mut self, ns: u64) {
        let step = (ns.saturating_add(STEP / 2) / STEP)
            .to_usize()
            .min(KINDS - 1);
        if let Some(count) = self.by_step.get_mut(step) {
            *count = count.saturating_add(1);
            self.count += 1;
        }
    }

    /// How many there were, and the length half of them have at most, in nanoseconds: `None` of
    /// none. Begins anew.
    pub(super) fn take(&mut self) -> (u64, Option<u64>) {
        let count = std::mem::take(&mut self.count);
        if count == 0 {
            return (0, None);
        }
        let mut passed = 0;
        let middle = self.by_step.iter().position(|&of| {
            passed += u64::from(of);
            passed >= count.div_ceil(2)
        });
        self.by_step.fill(0);
        (count, middle.map(|step| step.to_u64() * STEP))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The middle gap is the one half of them have at most, to a tenth of a millisecond, those past
    /// a pause's length counted as that long; and what was taken is not in the next
    #[test]
    fn the_middle_gap_is_found_and_then_forgotten() {
        let mut gaps = Gaps::default();
        assert_eq!(gaps.take(), (0, None));
        for ns in [16_666_667, 3_125_000, 31_250_000, 900_000_000, 16_649_999] {
            gaps.add(ns);
        }
        assert_eq!(gaps.take(), (5, Some(16_700_000)));
        for ns in [u64::MAX / 2, PAUSE, 0] {
            gaps.add(ns);
        }
        assert_eq!(gaps.take(), (3, Some(PAUSE)));
        assert_eq!(gaps.take(), (0, None));
    }
}
