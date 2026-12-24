//! The frames the card has, and which of them the kernel gives back with its outcome. It gives
//! back the frame itself, so a frame is known again by its bytes.

use std::collections::VecDeque;

/// The most frames with the card at once: twice what a guest's end gives it.
pub const MOST: usize = 32;
/// How long a frame may be with the card, in microseconds, before it counts as lost. The guest's
/// end has counted it so itself by then.
const LOST: u64 = 2_000_000;

struct Flight {
    number: u64,
    frame: Vec<u8>,
    since: u64,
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
    pub fn room(&mut self, now: u64) -> bool {
        self.0.retain(|f| now.saturating_sub(f.since) < LOST);
        self.0.len() < MOST
    }

    /// The card has `frame`, which the guest calls `number`.
    pub fn add(&mut self, number: u64, frame: Vec<u8>, now: u64) {
        self.0.push_back(Flight {
            number,
            frame,
            since: now,
        });
    }

    /// The number of the frame that came back, the oldest where several are the same.
    pub fn back(&mut self, frame: &[u8]) -> Option<u64> {
        let at = self.0.iter().position(|f| same(&f.frame, frame))?;
        self.0.remove(at).map(|f| f.number)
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
            flights.add(n.into(), frame(n), 0);
        }
        let mut back = frame(2);
        (back[1], back[2], back[22], back[23]) = (8, 44, 0x30, 0x12);
        assert_eq!(flights.back(&back), Some(2));
        assert_eq!(flights.back(&back), None);
        assert_eq!(flights.back(&frame(9)), None);
        assert_eq!(flights.back(&[]), None);
        assert_eq!(flights.back(&frame(1)), Some(1));
    }

    #[test]
    fn the_card_has_so_many_at_most_and_lost_ones_make_room() {
        let mut flights = Flights::default();
        for n in 0..MOST as u64 {
            assert!(flights.room(n));
            flights.add(n, frame(0), n);
        }
        assert!(!flights.room(LOST - 1));
        assert!(flights.room(LOST));
        assert_eq!(flights.back(&frame(0)), Some(1), "the oldest that is left");
    }
}
