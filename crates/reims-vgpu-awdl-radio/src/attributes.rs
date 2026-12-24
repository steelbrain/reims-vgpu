//! Netlink's attributes, the kind and value pairs its messages are made of
//! (include/uapi/linux/netlink.h, `struct nlattr`): written in order, and read with every length
//! checked.

/// Set in the kind of an attribute whose value is attributes.
const NESTED: u16 = 1 << 15;
/// The bits of a kind that say something else about the value.
const FLAGS: u16 = 3 << 14;

/// Attributes being written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Attributes(Vec<u8>);

impl Attributes {
    /// With one more, of `kind`.
    #[must_use]
    pub fn with(mut self, kind: u16, value: &[u8]) -> Attributes {
        let len = value.len().saturating_add(4);
        self.0
            .extend(u16::try_from(len).unwrap_or(u16::MAX).to_le_bytes());
        self.0.extend(kind.to_le_bytes());
        self.0.extend(value);
        self.0.resize(self.0.len().next_multiple_of(4), 0);
        self
    }

    /// With one more whose value is a number.
    #[must_use]
    pub fn number(self, kind: u16, value: u32) -> Attributes {
        self.with(kind, &value.to_le_bytes())
    }

    /// With one more whose value is `inner`.
    #[must_use]
    pub fn nest(self, kind: u16, inner: &Attributes) -> Attributes {
        self.with(kind | NESTED, &inner.0)
    }

    /// Their bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// The attributes in `bytes`, each its kind and its value, up to the first that doesn't add up.
pub fn read(mut bytes: &[u8]) -> impl Iterator<Item = (u16, &[u8])> {
    std::iter::from_fn(move || {
        let len = usize::from(u16::from_le_bytes(*bytes.first_chunk()?));
        let kind = u16::from_le_bytes(*bytes.get(2..)?.first_chunk()?);
        let value = bytes.get(4..len)?;
        bytes = bytes.get(len.next_multiple_of(4)..).unwrap_or_default();
        Some((kind & !FLAGS, value))
    })
}

/// A number's value.
pub fn number(value: &[u8]) -> Option<u32> {
    value.first_chunk().copied().map(u32::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_reads_back() {
        let inner = Attributes::default().number(1, 2437).with(2, &[]);
        let all = Attributes::default().with(4, b"abc").nest(22, &inner);
        let got: Vec<_> = read(all.bytes()).collect();
        assert_eq!(got[0], (4, &b"abc"[..]));
        assert_eq!(got[1].0, 22);
        let inner: Vec<_> = read(got[1].1).collect();
        assert_eq!(inner, [(1, &2437_u32.to_le_bytes()[..]), (2, &[][..])]);
        assert_eq!(number(inner[0].1), Some(2437));
        assert_eq!(number(&[1, 2]), None);
    }

    #[test]
    fn lengths_that_do_not_add_up_end_the_reading() {
        for bytes in [&[][..], &[8], &[8, 0, 1, 0, 1], &[3, 0, 1, 0], &[0; 4]] {
            assert_eq!(read(bytes).count(), 0, "{bytes:?}");
        }
        // The last may lack its fill.
        assert_eq!(read(&[5, 0, 1, 0, 7]).count(), 1);
    }
}
