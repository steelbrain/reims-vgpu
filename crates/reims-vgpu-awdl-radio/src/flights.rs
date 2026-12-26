//! The frames the card has, the copies of a group's among them, and which of them the kernel gives
//! back with its outcome. It gives back the frame itself, so a frame is known again by its bytes.

use std::collections::VecDeque;

use reims_vgpu_awdl::Address;

/// The most frames with the card at once: twice what a guest's end gives it.
pub const MOST: usize = 32;
/// How long a frame may be with the card, in microseconds, before it counts as lost. The guest's
/// end has counted it so itself by then.
const LOST: u64 = 2_000_000;

/// One of them.
#[derive(Debug, PartialEq, Eq)]
pub struct Flight {
    /// What the guest calls it, None for a copy, of which it knows nothing.
    pub number: Option<u64>,
    /// The frame.
    pub frame: Vec<u8>,
    /// How long it was taken for keeping the air, in microseconds.
    pub lasts: u64,
    /// When the card got it.
    pub since: u64,
    /// The number that its node had with the card then, 0 for none: one that the card forgot and
    /// knows again has another.
    pub node: u64,
}

impl Flight {
    /// The node it is for.
    pub fn to(&self) -> Address {
        let to = self.frame.get(4..10).and_then(|to| to.try_into().ok());
        Address(to.unwrap_or_default())
    }
}

/// The frames the card has.
#[derive(Default)]
pub struct Flights(VecDeque<Flight>);

/// What of two frames has to be the same: all but the fields the kernel writes, the time they keep
/// the air and their number, and the mark of one sent again.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && a.first() == b.first()
        && a.get(4..22) == b.get(4..22)
        && a.get(24..) == b.get(24..)
}

impl Flights {
    /// Whether the card may have one more.
    pub fn room(&self) -> bool {
        self.0.len() < MOST
    }

    /// How many of them are for the node at `to`.
    pub fn of(&self, to: Address) -> usize {
        self.0.iter().filter(|f| f.to() == to).count()
    }

    /// The oldest one that counts as lost at `now`.
    pub fn lost(&mut self, now: u64) -> Option<Flight> {
        let first = self.0.front()?;
        let lost = now.saturating_sub(first.since) >= LOST;
        lost.then(|| self.0.pop_front()).flatten()
    }

    /// All of them, as the card has none any more.
    pub fn all(&mut self) -> Vec<Flight> {
        self.0.drain(..).collect()
    }

    /// The card has `frame`, which the guest calls `number`, for the node numbered `node`. It was taken
    /// for keeping the air for `lasts`.
    pub fn add(&mut self, number: Option<u64>, frame: Vec<u8>, lasts: u64, now: u64, node: u64) {
        self.0.push_back(Flight {
            number,
            frame,
            lasts,
            since: now,
            node,
        });
    }

    /// The frame that came back, the oldest where several are the same.
    pub fn back(&mut self, frame: &[u8]) -> Option<Flight> {
        let at = self.0.iter().position(|f| same(&f.frame, frame))?;
        self.0.remove(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(n: u8) -> Vec<u8> {
        let mut f = vec![0; 40];
        f[30] = n;
        f
    }

    #[test]
    fn a_frame_is_known_again_whatever_the_kernel_wrote_into_it() {
        let mut flights = Flights::default();
        for n in 1..=3 {
            flights.add(Some(n.into()), frame(n), 0, 0, 1);
        }
        let mut number = |frame: &[u8]| flights.back(frame).and_then(|f| f.number);
        let mut back = frame(2);
        (back[1], back[2], back[22], back[23]) = (8, 44, 0x30, 0x12);
        assert_eq!(number(&back), Some(2));
        assert_eq!(number(&back), None);
        assert_eq!(number(&frame(9)), None);
        assert_eq!(number(&[]), None);
        assert_eq!(number(&frame(1)), Some(1));
    }

    #[test]
    fn the_card_has_so_many_at_most_and_lost_ones_make_room() {
        let mut flights = Flights::default();
        for n in 0..MOST as u64 {
            assert!(flights.room());
            flights.add(Some(n), frame(0), 0, n, 1);
        }
        assert_eq!(flights.lost(LOST - 1), None);
        assert!(!flights.room());
        assert_eq!(flights.lost(LOST).unwrap().number, Some(0));
        assert_eq!(flights.lost(LOST), None);
        assert!(flights.room());
        let next = flights.back(&frame(0)).unwrap();
        assert_eq!(next.number, Some(1), "the oldest that is left");
    }
}
