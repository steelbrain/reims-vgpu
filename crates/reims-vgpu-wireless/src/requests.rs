//! The request log: every request the driver makes of the device, by NAME and COUNT only, with the
//! bytes it carried where it carried any. No payload is kept: a name is what the driver asked for
//! (`iovar set event_msgs`, `ioctl 98`, `message 0x0b`, `tx frame type 0x888e`), never what it
//! sent with it.
//!
//! The first request of each name is logged at info (a new kind), and the counts on the host's
//! ask ([`Requests::summary`]), so no line fires per request. Names are bounded: past
//! [`MAX_NAMES`] a new name is counted under [`OTHERS`].

use std::collections::BTreeMap;

/// How many names the log tells apart.
pub const MAX_NAMES: usize = 1024;

/// The name the requests past [`MAX_NAMES`] are counted under.
pub const OTHERS: &str = "(other names)";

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
#[derive(Debug)]
pub struct Requests {
    counts: BTreeMap<String, Count>,
    /// Whether a request came since the last summary.
    changed: bool,
    /// The level of the line that logs a name's first request.
    first: log::Level,
}

impl Default for Requests {
    fn default() -> Requests {
        Requests {
            counts: BTreeMap::new(),
            changed: false,
            first: log::Level::Info,
        }
    }
}

impl Requests {
    /// A log whose names' first requests are logged at debug: the register accesses, which a
    /// bring-up makes by the hundred.
    pub fn quiet() -> Requests {
        Requests {
            first: log::Level::Debug,
            ..Requests::default()
        }
    }

    /// Counts one request of `name` that carried `bytes`; logs the first of its name.
    pub fn note(&mut self, name: &str, bytes: usize) {
        let mut name = name.to_owned();
        name.truncate(MAX_NAME_LEN);
        if !self.counts.contains_key(&name) && self.counts.len() >= MAX_NAMES {
            name = OTHERS.to_owned();
        }
        let entry = self.counts.entry(name.clone()).or_default();
        if entry.count == 0 {
            log::log!(target: "reims_vgpu_wireless", self.first, "wireless: first request: {name}");
        }
        entry.count = entry.count.saturating_add(1);
        entry.bytes = entry
            .bytes
            .saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
        self.changed = true;
    }

    /// Whether a request of `name` counts under its own name: it has one, or the log has room
    /// for one more.
    pub fn tells_apart(&self, name: &str) -> bool {
        let name = name.get(..MAX_NAME_LEN).unwrap_or(name);
        self.counts.contains_key(name) || self.counts.len() < MAX_NAMES
    }

    /// The count of `name`.
    pub fn count(&self, name: &str) -> Count {
        self.counts.get(name).copied().unwrap_or_default()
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

/// A name from the guest's bytes: printable ASCII up to the first NUL, every other byte `?`.
pub fn printable(raw: &[u8]) -> String {
    raw.iter()
        .take_while(|&&b| b != 0)
        .take(MAX_NAME_LEN)
        .map(|&b| {
            if b.is_ascii_graphic() {
                char::from(b)
            } else {
                '?'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts and bytes add up by name; the summary lists each once, then is quiet until a new
    /// request comes
    #[test]
    fn counts_by_name_and_summarises_on_change() {
        let mut r = Requests::default();
        r.note("iovar set clmload", 1400);
        r.note("iovar set clmload", 600);
        r.note("ioctl 98", 0);
        assert_eq!(
            r.count("iovar set clmload"),
            Count {
                count: 2,
                bytes: 2000
            }
        );
        assert_eq!(
            r.summary("requests").as_deref(),
            Some("wireless: requests: ioctl 98 x1, iovar set clmload x2 (2000 bytes)")
        );
        assert_eq!(r.summary("requests"), None);
        r.note("ioctl 98", 0);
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
        assert_eq!(r.count(OTHERS).count, 1);
        assert_eq!(r.count("n0").count, 2);
        assert_eq!(r.count("one more").count, 0);
    }

    /// A name stops at its NUL, and bytes that are not printable read as '?'
    #[test]
    fn names_from_guest_bytes_are_printable() {
        assert_eq!(printable(b"ver\0junk"), "ver");
        assert_eq!(printable(b"a\x01b c"), "a?b?c");
    }
}
