//! Whether a file goes over the link. What finds a device and agrees with it is a few data frames,
//! and a file is many without a pause.

/// How many data frames within [`WHILE`] are a file's.
const MANY: u32 = 16;
/// The time they are counted in, and how long after them it still counts as going, in microseconds.
const WHILE: u64 = 1_000_000;

/// The data frames of late.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flow {
    /// How many, and since when.
    count: u32,
    since: u64,
    /// When they were last as many as a file's.
    many: Option<u64>,
}

impl Flow {
    /// A data frame for one node went, or came.
    pub fn data(&mut self, now: u64) {
        if now.saturating_sub(self.since) >= WHILE {
            (self.count, self.since) = (0, now);
        }
        self.count = self.count.saturating_add(1);
        if self.count >= MANY {
            self.many = Some(now);
        }
    }

    /// Whether a file goes at `now`.
    pub fn goes(&self, now: u64) -> bool {
        self.many.is_some_and(|at| now.saturating_sub(at) < WHILE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_goes_from_its_many_frames_until_a_second_after_them() {
        let mut flow = Flow::default();
        // What two nodes say to each other without one.
        for now in (0..10 * WHILE).step_by(100_000) {
            flow.data(now);
            assert!(!flow.goes(now), "{now}");
        }
        let (start, end) = (20 * WHILE, 25 * WHILE);
        for now in (start..end).step_by(5_000) {
            flow.data(now);
            let few = now < start + u64::from(MANY - 1) * 5_000;
            assert_eq!(flow.goes(now), !few, "{now}");
        }
        assert!(flow.goes(end) && !flow.goes(end + WHILE));
    }
}
