//! Runs of host addresses in the guest's RAM, in the mapping the host gave the device's memory map:
//! where a surface's pages lie, and whether two surfaces' share any.

use std::ops::Range;

/// Host addresses of pages of `page` bytes each as runs, [`sorted`].
pub(crate) fn page_runs(pages: &[u64], page: u64) -> Vec<Range<u64>> {
    sorted(
        pages
            .iter()
            .map(|&at| at..at.saturating_add(page))
            .collect(),
    )
}

/// `runs` in address order, those that overlap or touch joined, empty ones dropped.
pub(crate) fn sorted(mut runs: Vec<Range<u64>>) -> Vec<Range<u64>> {
    runs.retain(|r| r.start < r.end);
    runs.sort_unstable_by_key(|r| r.start);
    let mut out: Vec<Range<u64>> = Vec::with_capacity(runs.len());
    for r in runs {
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

/// Whether any of `a` overlaps any of `b`, both [`sorted`].
pub(crate) fn overlap(a: &[Range<u64>], b: &[Range<u64>]) -> bool {
    let (mut i, mut j) = (0, 0);
    while let (Some(x), Some(y)) = (a.get(i), b.get(j)) {
        if x.start < y.end && y.start < x.end {
            return true;
        }
        if x.end <= y.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pages make runs in address order, adjacent ones joined
    #[test]
    fn pages_make_runs() {
        assert_eq!(
            page_runs(&[0x5000, 0x1000, 0x2000, 0x6000, 0x3000, 0x2000], 0x1000),
            [0x1000..0x4000, 0x5000..0x7000]
        );
        assert!(page_runs(&[], 0x1000).is_empty());
        assert_eq!(sorted(vec![4..4, 2..3, 0..1]), [0..1, 2..3]);
    }

    /// Runs overlap where they share a byte, not where they only touch
    #[test]
    fn runs_overlap_where_they_share_a_byte() {
        let a = [0x1000..0x3000, 0x8000..0x9000];
        assert!(overlap(&a, std::slice::from_ref(&(0x2fff..0x3000))));
        assert!(overlap(&a, &[0..0x1000, 0x3000..0x8000, 0x8fff..0xa000]));
        assert!(!overlap(&a, &[0x3000..0x8000, 0x9000..0xa000]));
        assert!(overlap(std::slice::from_ref(&(0..u64::MAX)), &a));
        assert!(!overlap(&[], &a));
    }
}
