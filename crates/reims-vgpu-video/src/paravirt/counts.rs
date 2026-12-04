//! What a session's end line is made of ([`super::decoder`]'s and [`super::encoder`]'s module
//! docs, "Its counts"): counts of statuses, and the time its backend took. A line carries totals,
//! statuses and causes alone, nothing of the guest's content.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::paravirt::status::OsStatus;

/// How many times each status came, by status.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Statuses(BTreeMap<OsStatus, u64>);

impl Statuses {
    /// Counts one more of `status`.
    pub(crate) fn note(&mut self, status: OsStatus) {
        *self.0.entry(status).or_default() += 1;
    }

    /// How many came, of every status.
    pub(crate) fn total(&self) -> u64 {
        self.0.values().sum()
    }

    /// Each status with its count where it came more than once, in ascending order:
    /// `-12911 x2, -12909`.
    pub(crate) fn says(&self) -> String {
        (self.0.iter())
            .map(|(status, n)| match n {
                1 => status.to_string(),
                n => format!("{status} x{n}"),
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// `n what (statuses)`, or `n what` with none.
    pub(crate) fn clause(&self, what: &str) -> String {
        match self.total() {
            0 => format!("0 {what}"),
            n => format!("{n} {what} ({})", self.says()),
        }
    }
}

/// The calls a backend took, all told and the longest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Timing {
    calls: u64,
    total: Duration,
    most: Duration,
}

impl Timing {
    /// Counts a call that took `took`.
    pub(crate) fn note(&mut self, took: Duration) {
        self.calls += 1;
        self.total = self.total.saturating_add(took);
        self.most = self.most.max(took);
    }

    /// `; 1.250 ms each in the WHERE, 4.000 ms at most`, or nothing where no call was timed.
    pub(crate) fn says(&self, place: &str) -> String {
        if self.calls == 0 {
            return String::new();
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let mean = self.total.as_secs_f64() * 1e3 / self.calls as f64;
        format!(
            "; {mean:.3} ms each in the {place}, {:.3} ms at most",
            ms(self.most)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_are_said_in_order_with_their_counts() {
        let mut statuses = Statuses::default();
        assert_eq!(statuses.clause("failed"), "0 failed");
        statuses.note(-12909);
        statuses.note(-12911);
        statuses.note(-12911);
        assert_eq!(statuses.total(), 3);
        assert_eq!(statuses.clause("failed"), "3 failed (-12911 x2, -12909)");
    }

    #[test]
    fn a_timing_says_its_mean_and_its_longest() {
        let mut timing = Timing::default();
        assert_eq!(timing.says("decoder"), "");
        timing.note(Duration::from_millis(1));
        timing.note(Duration::from_millis(3));
        assert_eq!(
            timing.says("decoder"),
            "; 2.000 ms each in the decoder, 3.000 ms at most"
        );
    }
}
