//! When a guest's frames go to the card. A guest has a share of the air ([`Share`]), and its data
//! past that waits here for its turn: were it left out instead, macOS would lose every other packet
//! of a transfer. The guest's end has a few frames with the radio at once, so few wait. Data also
//! waits while the card has as many frames for its node as it may (the module `radio`).

use std::collections::VecDeque;

use reims_vgpu_awdl::Address;

use crate::gate::{Share, airtime, airtime_for_all};

/// The most frames that wait, twice what a guest's end gives.
const MOST: usize = 32;
/// The longest one waits, in microseconds. The guest's end has it for lost after a second.
const LATE: u64 = 500_000;
/// How long to wait for the card where it has enough frames for each node that others wait for, in
/// microseconds: an outcome mostly comes before.
const CARD: u64 = 50_000;
/// An action frame's type.
const ACTION: u8 = 0xd0;

/// A frame of the guest's.
#[derive(Debug, PartialEq, Eq)]
pub struct Frame {
    /// What the guest calls it.
    pub number: u64,
    /// Whether it is for one node.
    pub one: bool,
    /// The frame.
    pub bytes: Vec<u8>,
}

impl Frame {
    /// Whom it is for.
    pub fn to(&self) -> Address {
        let to = self.bytes.get(4..10).and_then(|to| to.try_into().ok());
        Address(to.unwrap_or_default())
    }

    /// Whether a frame's `bytes` are an action frame's, by which nodes find each other and agree.
    pub fn acts(bytes: &[u8]) -> bool {
        bytes.first() == Some(&ACTION)
    }
}

/// What becomes of a frame.
#[derive(Debug, PartialEq, Eq)]
pub enum Turn {
    /// It goes now.
    Now(Frame),
    /// It waits.
    Later,
    /// It is not sent.
    Never,
}

/// The guest's frames that wait, and its share.
#[derive(Default)]
pub struct Pace {
    /// The guest's share of the air.
    pub share: Share,
    held: VecDeque<(Frame, u64)>,
}

impl Pace {
    /// The guest gave `frame` at `now`, for which the card has room where it `takes` it. An action
    /// frame waits for nothing, as it carries the time it was written at.
    pub fn given(&mut self, frame: Frame, takes: bool, now: u64) -> Turn {
        let lasts = airtime(frame.bytes.len());
        if Frame::acts(&frame.bytes) {
            let lasts = if frame.one {
                lasts
            } else {
                airtime_for_all(frame.bytes.len())
            };
            return if takes && self.share.take_ahead(lasts, now) {
                Turn::Now(frame)
            } else {
                Turn::Never
            };
        }
        if takes && self.held.is_empty() && self.share.take(lasts, now) {
            return Turn::Now(frame);
        }
        if self.held.len() >= MOST {
            return Turn::Never;
        }
        self.held.push_back((frame, now));
        Turn::Later
    }

    /// The next frame that waited, where its turn is now, and whether it may still go. It is the
    /// oldest that the card `takes`.
    pub fn next(&mut self, takes: impl Fn(&Frame) -> bool, now: u64) -> Option<(Frame, bool)> {
        let (_, since) = self.held.front()?;
        if now.saturating_sub(*since) >= LATE {
            return self.held.pop_front().map(|(frame, _)| (frame, false));
        }
        let at = self.held.iter().position(|(frame, _)| takes(frame))?;
        let (frame, _) = self.held.get(at)?;
        if !self.share.take(airtime(frame.bytes.len()), now) {
            return None;
        }
        self.held.remove(at).map(|(frame, _)| (frame, true))
    }

    /// How long until the next one's turn, in microseconds.
    pub fn wait(&self, takes: impl Fn(&Frame) -> bool, now: u64) -> Option<u64> {
        self.held.front()?;
        let next = self.held.iter().find(|(frame, _)| takes(frame));
        let turn = next.map(|(frame, _)| self.share.wait(airtime(frame.bytes.len()), now));
        Some(turn.unwrap_or(CARD))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(number: u64, kind: u8) -> Frame {
        let mut bytes = vec![0; 1428];
        bytes[0] = kind;
        Frame {
            number,
            one: true,
            bytes,
        }
    }

    #[test]
    fn a_transfer_loses_nothing_and_has_half_of_the_air() {
        let (mut pace, mut now, mut given, mut with_card) = (Pace::default(), 0, 0, 0);
        let mut out = Vec::new();
        while out.len() < 2_000 {
            // The guest's end gives the next as one of its 16 is out: this card is done at once.
            while given < 2_000 && with_card < 16 {
                match pace.given(frame(given, 0x08), true, now) {
                    Turn::Now(f) => out.push(f.number),
                    Turn::Later => with_card += 1,
                    Turn::Never => panic!("frame {given} is left out"),
                }
                given += 1;
            }
            let Some(wait) = pace.wait(|_| true, now) else {
                continue;
            };
            now += wait;
            while let Some((f, goes)) = pace.next(|_| true, now) {
                assert!(goes);
                out.push(f.number);
                with_card -= 1;
            }
        }
        assert!(out.iter().copied().eq(0..2_000), "in order");
        let all = 2_000 * airtime(1428);
        assert!((all * 2 - 45_000..=all * 2).contains(&now), "{now}");
    }

    #[test]
    fn action_frames_pass_the_data_that_waits_and_have_an_end_too() {
        let mut pace = Pace::default();
        while !matches!(pace.given(frame(0, 0x08), true, 0), Turn::Later) {}
        assert!(matches!(pace.given(frame(1, 0xd0), true, 0), Turn::Now(_)));
        let more = (0..10_000).take_while(|n| pace.given(frame(*n, 0xd0), true, 0) != Turn::Never);
        assert!(more.count() < 200);
    }

    #[test]
    fn data_waits_for_the_card_s_room_for_its_node_and_holds_up_no_other_s() {
        let to = |number: u64, node: u8| {
            let mut f = frame(number, 0x08);
            f.bytes[4..10].copy_from_slice(&[2, 0, 0, 0, 0, node]);
            f
        };
        let mut pace = Pace::default();
        assert_eq!(pace.given(to(0, 1), false, 0), Turn::Later);
        assert_eq!(pace.given(to(1, 1), true, 0), Turn::Later, "in order");
        assert_eq!(pace.given(to(2, 2), true, 0), Turn::Later);
        let not_one = |f: &Frame| f.to().0[5] != 1;
        assert_eq!(pace.wait(not_one, 0), Some(0));
        assert_eq!(pace.next(not_one, 0).unwrap().0.number, 2);
        assert_eq!(pace.next(not_one, 0), None);
        assert_eq!(pace.wait(not_one, 0), Some(CARD));
        assert_eq!(pace.next(|_| true, 0).unwrap().0.number, 0);
        assert!(!pace.next(not_one, LATE).unwrap().1);
        assert_eq!(pace.wait(not_one, LATE), None);
        assert_eq!(pace.given(frame(3, 0xd0), false, 0), Turn::Never);
    }

    #[test]
    fn few_wait_and_none_for_long() {
        let mut pace = Pace::default();
        while !matches!(pace.given(frame(0, 0x08), true, 0), Turn::Later) {}
        for n in 1..MOST as u64 {
            assert_eq!(pace.given(frame(n, 0x08), true, 0), Turn::Later);
        }
        assert_eq!(pace.given(frame(99, 0x08), true, 0), Turn::Never);
        let (first, goes) = pace.next(|_| true, LATE).unwrap();
        assert_eq!((first.number, goes), (0, false));
    }

    /// Those are sent at 6 Mbit/s, for the slowest near.
    #[test]
    fn an_action_frame_for_all_costs_about_twice_one_for_a_node() {
        let fit = |one: bool| {
            let mut pace = Pace::default();
            let frame = |n: u64| Frame {
                one,
                ..frame(n, 0xd0)
            };
            (0..10_000)
                .take_while(|n| pace.given(frame(*n), true, 0) != Turn::Never)
                .count()
        };
        let (one, all) = (fit(true), fit(false));
        assert!(all * 5 / 3 < one && one < all * 2, "{one} and {all}");
    }
}
