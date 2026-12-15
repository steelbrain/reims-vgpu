//! What the arbiter dropped, refused or could not route, counted by kind; the first of each kind
//! is logged, the rest only counted. The kinds are the arbiter's own fixed names, so the map
//! holds at most one entry for each name in the code.

use std::collections::BTreeMap;

/// The counts, by kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    by_kind: BTreeMap<&'static str, u64>,
}

impl Counts {
    /// Counts one of `kind`, logging the first.
    pub fn note(&mut self, kind: &'static str) {
        self.noted(kind);
    }

    /// Counts one of `kind`, logging the first: true where this one was the first, and logged.
    pub fn noted(&mut self, kind: &'static str) -> bool {
        let n = self.by_kind.entry(kind).or_insert(0);
        let first = *n == 0;
        if first {
            log::warn!(
                target: "reims_vgpu_bt_arbiter",
                "bt arbiter: {kind} (first; later ones counted)"
            );
        }
        *n = n.saturating_add(1);
        first
    }

    /// How many of `kind` so far.
    pub fn get(&self, kind: &str) -> u64 {
        self.by_kind.get(kind).copied().unwrap_or(0)
    }

    /// Every kind counted so far, with its count, by kind.
    pub fn all(&self) -> Vec<(&'static str, u64)> {
        self.by_kind.iter().map(|(k, n)| (*k, *n)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::Counts;

    /// A kind's first is logged, the rest only counted: one line per kind for the arbiter's
    /// life.
    #[test]
    fn only_the_first_of_a_kind_is_logged() {
        let mut c = Counts::default();
        assert!(c.noted("a"));
        assert!(!c.noted("a"));
        assert!(!c.noted("a"));
        assert!(c.noted("b"));
        assert_eq!(c.get("a"), 3);
        assert_eq!(c.all(), vec![("a", 3), ("b", 1)]);
    }
}
