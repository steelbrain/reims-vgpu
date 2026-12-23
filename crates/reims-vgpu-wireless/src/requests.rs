//! The counts of what the guest asked of the Bluetooth controller, by NAME and COUNT only, with the
//! bytes it carried where it carried any. No payload is kept: a name is what was asked for
//! (`command 0x0c03`), never what was sent with it.
//!
//! The first request of each name is logged at info (a new kind), and the counts on the host's
//! ask ([`Requests::summary`]), so no line fires per request. Names are bounded: past
//! [`MAX_NAMES`] a new name is counted under [`OTHERS`].

use std::collections::BTreeMap;

/// How many names the log tells apart.
const MAX_NAMES: usize = 1024;

/// The name the requests past [`MAX_NAMES`] are counted under.
const OTHERS: &str = "(other names)";

/// The longest name kept; a longer one is cut.
const MAX_NAME_LEN: usize = 64;

/// One name's count, and the bytes its requests carried.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    /// How many requests.
    pub count: u64,
    /// The bytes they carried, summed.
    pub bytes: u64,
}

/// The counts by name.
#[derive(Debug, Default)]
pub struct Requests {
    counts: BTreeMap<String, Count>,
    /// Whether a request came since the last summary.
    changed: bool,
}

impl Requests {
    /// Counts one request of `name` that carried `bytes`; logs the first of its name.
    pub fn note(&mut self, name: &str, bytes: usize) {
        let mut name = name.to_owned();
        name.truncate(MAX_NAME_LEN);
        if !self.counts.contains_key(&name) && self.counts.len() >= MAX_NAMES {
            name = OTHERS.to_owned();
        }
        let entry = self.counts.entry(name.clone()).or_default();
        if entry.count == 0 {
            log::info!(target: "reims_vgpu_wireless", "wireless: first request: {name}");
        }
        entry.count = entry.count.saturating_add(1);
        entry.bytes = entry
            .bytes
            .saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
        self.changed = true;
    }

    /// Every name and its count, sorted by name.
    pub fn all(&self) -> impl Iterator<Item = (&str, Count)> {
        self.counts.iter().map(|(n, c)| (n.as_str(), *c))
    }

    /// One line of every name's count since the device began, `wireless: <label>: name xN` with
    /// `(B bytes)` where its requests carried any, or None where nothing came since the last
    /// summary.
    pub fn summary(&mut self, label: &str) -> Option<String> {
        if !self.changed {
            return None;
        }
        self.changed = false;
        let parts: Vec<String> = self
            .counts
            .iter()
            .map(|(n, c)| match c.bytes {
                0 => format!("{n} x{}", c.count),
                b => format!("{n} x{} ({b} bytes)", c.count),
            })
            .collect();
        Some(format!("wireless: {label}: {}", parts.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The count of `name`, none where it has none.
    fn count(r: &Requests, name: &str) -> Count {
        r.all()
            .find(|(n, _)| *n == name)
            .map(|(_, c)| c)
            .unwrap_or_default()
    }

    /// Counts and bytes add up by name; the summary lists each once, then is quiet until a new
    /// request comes
    #[test]
    fn counts_by_name_and_summarises_on_change() {
        let mut r = Requests::default();
        r.note("answer dropped", 1400);
        r.note("answer dropped", 600);
        r.note("command 0x0c03", 0);
        assert_eq!(
            count(&r, "answer dropped"),
            Count {
                count: 2,
                bytes: 2000
            }
        );
        assert_eq!(
            r.summary("requests").as_deref(),
            Some("wireless: requests: answer dropped x2 (2000 bytes), command 0x0c03 x1")
        );
        assert_eq!(r.summary("requests"), None);
        r.note("command 0x0c03", 0);
        assert!(r.summary("requests").is_some());
    }

    /// Past the bound, a new name counts under OTHERS; a known one still counts under its own
    #[test]
    fn names_past_the_bound_count_as_others() {
        let mut r = Requests::default();
        for i in 0..MAX_NAMES {
            r.note(&format!("n{i}"), 0);
        }
        r.note("one more", 0);
        r.note("n0", 0);
        assert_eq!(count(&r, OTHERS).count, 1);
        assert_eq!(count(&r, "n0").count, 2);
        assert_eq!(count(&r, "one more").count, 0);
    }
}
