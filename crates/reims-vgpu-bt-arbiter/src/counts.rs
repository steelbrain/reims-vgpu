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
        let n = self.by_kind.entry(kind).or_insert(0);
        if *n == 0 {
            log::warn!(
                target: "reims_vgpu_bt_arbiter",
                "bt arbiter: {kind} (first; later ones counted)"
            );
        }
        *n = n.saturating_add(1);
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
