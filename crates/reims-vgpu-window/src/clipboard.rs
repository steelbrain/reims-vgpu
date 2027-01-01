//! The system clipboard and keyboard focus. All displays of a VM share a listener.
//! No data is read until the guest client is connected and the host requests it.

/// Aggregate size of all representations, excluding framing.
pub const LIMIT: usize = 64 * 1024 * 1024;

/// In priority order. No Debug implementation for clipboard bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Format {
    /// UTF-8 text.
    Text = 1,
    /// UTF-8 URI.
    Url,
    /// UTF-8 HTML.
    Html,
    /// Rich text.
    Rtf,
    /// PNG image.
    Png,
}

/// Formats in wire order.
pub const FORMATS: [Format; 5] = [
    Format::Text,
    Format::Url,
    Format::Html,
    Format::Rtf,
    Format::Png,
];

/// A complete item. An empty collection means an explicit clear. Unsupported or
/// private contents are represented by the absence of an item.
#[derive(Default)]
pub struct Item {
    parts: Vec<(Format, Vec<u8>)>,
    size: usize,
}

impl Item {
    /// Adds a representation in priority order.
    pub fn add(&mut self, format: Format, bytes: Vec<u8>) -> bool {
        if bytes.len() > LIMIT - self.size {
            log::debug!("clipboard representation exceeds the aggregate limit");
            return false;
        }
        if self.parts.iter().any(|(f, _)| *f == format)
            || matches!(format, Format::Text | Format::Url | Format::Html)
                && std::str::from_utf8(&bytes).is_err()
        {
            return false;
        }
        self.size += bytes.len();
        self.parts.push((format, bytes));
        true
    }

    /// All representations belonging to this one copy.
    pub fn parts(&self) -> &[(Format, Vec<u8>)] {
        &self.parts
    }
}

/// Notifications carry generations only. A listener must never wait for guest I/O.
pub trait Listener: Send + Sync {
    /// Keyboard focus after all displays have processed their events.
    fn focus(&self, focused: bool, generation: u64);
    /// Another application changed the system clipboard.
    fn changed(&self, generation: u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_or_invalid_parts_leave_prior_formats_intact() {
        let mut item = Item::default();
        assert!(item.add(Format::Text, b"text".to_vec()));
        assert!(!item.add(Format::Text, b"duplicate".to_vec()));
        assert!(!item.add(Format::Html, vec![0xff]));
        assert!(!item.add(Format::Png, vec![0; LIMIT]));
        assert_eq!(item.parts().len(), 1);
        assert_eq!(item.parts()[0].1, b"text");
    }
}
