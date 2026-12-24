//! Bytes read in order, each read refused past the end, and a node's address.

use std::fmt;

/// A node's address on the link, a 48-bit MAC address.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Address(pub [u8; 6]);

impl Address {
    /// Every node's address.
    pub const ALL: Address = Address([0xff; 6]);

    /// Whether it names a group of nodes rather than one.
    pub fn is_group(self) -> bool {
        let [first, ..] = self.0;
        first & 1 != 0
    }

    /// Whether one node can have it: no group's, and not all zeros.
    pub fn is_one_node(self) -> bool {
        !self.is_group() && self.0 != [0; 6]
    }
}

impl fmt::Debug for Address {
    /// Its last byte alone: a log names no computer or phone nearby.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [.., last] = self.0;
        write!(f, "Address(..{last:02x})")
    }
}

/// Bytes read from the front. Each read is `None` where too few are left.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader(bytes)
    }

    pub(crate) fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (taken, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*taken)
    }

    pub(crate) fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|[b]| b)
    }

    pub(crate) fn le16(&mut self) -> Option<u16> {
        self.array().map(u16::from_le_bytes)
    }

    pub(crate) fn be16(&mut self) -> Option<u16> {
        self.array().map(u16::from_be_bytes)
    }

    pub(crate) fn le32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    pub(crate) fn address(&mut self) -> Option<Address> {
        self.array().map(Address)
    }

    /// What is left.
    pub(crate) fn rest(&self) -> &'a [u8] {
        self.0
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Writes `value` over `bytes` at `at`. False, with nothing written, where it doesn't fit.
pub(crate) fn put(bytes: &mut [u8], at: usize, value: &[u8]) -> bool {
    let end = at.checked_add(value.len());
    match end.and_then(|end| bytes.get_mut(at..end)) {
        Some(place) => {
            place.copy_from_slice(value);
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_past_the_end_takes_nothing() {
        let mut r = Reader::new(&[1, 2, 3]);
        assert_eq!(r.le16(), Some(0x0201));
        assert_eq!(r.be16(), None);
        assert_eq!(r.rest(), [3]);
        assert_eq!(r.u8(), Some(3));
        assert!(r.is_empty());
    }

    #[test]
    fn a_write_past_the_end_changes_nothing() {
        let mut b = [0; 4];
        assert!(put(&mut b, 2, &[1, 2]));
        assert!(!put(&mut b, 3, &[9, 9]));
        assert!(!put(&mut b, usize::MAX, &[9]));
        assert_eq!(b, [0, 0, 1, 2]);
    }

    #[test]
    fn a_printed_address_tells_its_last_byte_alone() {
        let a = Address([2, 0x11, 0x22, 0x33, 0x44, 0x55]);
        assert_eq!(format!("{a:?}"), "Address(..55)");
    }
}
