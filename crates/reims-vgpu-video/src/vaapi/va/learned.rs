//! What a check of ours found a display's driver to do ([`Learned`]): decided by what the driver
//! does with a picture of ours, not by its name.

use crate::core::sync::Mutex;

/// One check's answer, kept for its display, which a VM keeps to its end.
pub(crate) struct Learned<T>(Mutex<Option<T>>);

impl<T: Copy> Learned<T> {
    pub(crate) fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// The answer kept, else `check`'s, run now while every other ask waits for it. A check that
    /// did not run to its end answers none, which is not kept: the next ask checks again.
    pub(crate) fn or_check(&self, check: impl FnOnce() -> Option<T>) -> Option<T> {
        let mut known = self.0.lock();
        if known.is_none() {
            *known = check();
        }
        *known
    }
}

#[cfg(test)]
mod tests {
    use super::Learned;

    /// An answer is kept and its check run once; a check that did not run to its end is run
    /// again.
    #[test]
    fn a_check_runs_until_it_answers_and_no_more() {
        let learned = Learned::new();
        assert_eq!(learned.or_check(|| None), None);
        assert_eq!(learned.or_check(|| Some(7)), Some(7));
        assert_eq!(
            learned.or_check(|| unreachable!("the answer is kept")),
            Some(7)
        );
    }
}
