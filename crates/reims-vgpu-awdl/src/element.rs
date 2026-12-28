//! An action frame's elements: each a kind (1 byte), a length (2 bytes, little-endian) and a
//! value.

use crate::bytes::Reader;

/// The timers: when the next slot starts, and which window it is.
pub const TIMERS: u8 = 4;
/// The election's first form, which a node sends beside the second for older ones.
pub const ELECTION_1: u8 = 5;
/// Which services a node offers, in short.
pub const SERVICES: u8 = 6;
/// What the node's receiver takes, as in an 802.11 HT Capabilities element.
pub const HT: u8 = 7;
/// How the node's data goes: its country, its other connection, its address.
pub const DATA_PATH: u8 = 12;
/// The node's name.
pub const NAME: u8 = 16;
/// The node's 802.11ac capabilities.
pub const VHT: u8 = 17;
/// The channel sequence.
pub const SEQUENCE: u8 = 18;
/// The nodes on the way to the master, by address.
pub const TREE: u8 = 20;
/// The link's version, and the kind of device.
pub const VERSION: u8 = 21;
/// The election.
pub const ELECTION_2: u8 = 24;

/// The bytes before an element's value.
pub(crate) const HEAD: usize = 3;

/// One element, and where its value starts in the bytes walked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Element<'a> {
    /// What it is about ([`TIMERS`] and the others above, or one not known here).
    pub kind: u8,
    /// Where its value starts.
    pub at: usize,
    /// Its value.
    pub value: &'a [u8],
}

/// The elements' lengths don't add up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Broken;

/// The elements in `bytes`, in their order, whole: an element whose length runs past the end
/// breaks all of them. Fewer than three zero bytes after the last one are padding, which some
/// nodes add.
pub fn walk(bytes: &[u8]) -> Result<Vec<Element<'_>>, Broken> {
    let mut found = Vec::new();
    let mut left = Reader::new(bytes);
    while !left.is_empty() {
        if left.rest().len() < HEAD && left.rest().iter().all(|b| *b == 0) {
            break;
        }
        let (kind, len) = (left.u8().ok_or(Broken)?, left.le16().ok_or(Broken)?);
        let at = bytes.len().checked_sub(left.rest().len()).ok_or(Broken)?;
        let value = left.take(usize::from(len)).ok_or(Broken)?;
        found.push(Element { kind, at, value });
    }
    Ok(found)
}

/// The first element of `kind` in `elements`.
pub fn first<'a>(elements: &[Element<'a>], kind: u8) -> Option<Element<'a>> {
    elements.iter().copied().find(|e| e.kind == kind)
}

/// Adds an element at the end of `bytes`. A value longer than a length can say adds nothing.
pub fn add(bytes: &mut Vec<u8>, kind: u8, value: &[u8]) {
    if let Ok(len) = u16::try_from(value.len()) {
        bytes.push(kind);
        bytes.extend(len.to_le_bytes());
        bytes.extend(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_are_walked_in_order_and_an_unknown_kind_is_kept() {
        let mut b = Vec::new();
        add(&mut b, VERSION, &[0x34, 1]);
        add(&mut b, 99, &[]);
        add(&mut b, SERVICES, &[0; 9]);
        let e = walk(&b).unwrap();
        let kinds: Vec<_> = e.iter().map(|e| (e.kind, e.at, e.value.len())).collect();
        assert_eq!(kinds, [(VERSION, 3, 2), (99, 8, 0), (SERVICES, 11, 9)]);
        assert_eq!(first(&e, VERSION).unwrap().value, [0x34, 1]);
        assert_eq!(first(&e, SEQUENCE), None);
    }

    #[test]
    fn up_to_two_zeros_at_the_end_are_padding_and_nothing_else_is() {
        let mut b = Vec::new();
        add(&mut b, VERSION, &[0x34, 1]);
        for (tail, whole) in [
            (&[][..], true),
            (&[0], true),
            (&[0, 0], true),
            (&[0, 0, 0], true),
            (&[1], false),
            (&[0, 1], false),
            (&[4, 9, 0, 1], false),
        ] {
            let mut b = b.clone();
            b.extend(tail);
            assert_eq!(walk(&b).is_ok(), whole, "{tail:?}");
        }
    }

    #[test]
    fn no_bytes_make_the_walk_panic() {
        // Each length byte tried at each place of a short frame.
        for at in 0..8 {
            for value in 0..=255 {
                let mut b = [7, 1, 0, 5, 9, 2, 0, 0];
                b[at] = value;
                let _ = walk(&b);
            }
        }
    }
}
