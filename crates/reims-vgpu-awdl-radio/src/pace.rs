//! When a guest's frames go to the card. A guest has a share of the air ([`Share`]), and its data
//! past that waits here for its turn: were it left out instead, macOS would lose every other packet
//! of a transfer. The guest's end has a few frames with the radio at once, so few wait. Data also
//! waits while the card has as many frames for its node as it may (the module `radio`).

use std::collections::VecDeque;

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::airtime::once;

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
    /// How long it was taken for keeping the air as it had its turn, in microseconds.
    pub lasts: u64,
    /// How long it waited for that.
    pub waited: Waited,
}

/// How long a frame waited, in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Waited {
    /// Until the card had room for one more for its node, as far as the service saw.
    pub card: u64,
    /// From then on, for the guest's share of the air and the frames before it.
    pub share: u64,
}

/// A frame that waits.
struct Held {
    frame: Frame,
    since: u64,
    /// When the card was first seen to have room for it.
    room: Option<u64>,
}

impl Held {
    /// The frame, which waits no more from `now` on.
    fn over(mut self, now: u64) -> Frame {
        let room = self.room.unwrap_or(now);
        self.frame.waited = Waited {
            card: room.saturating_sub(self.since),
            share: now.saturating_sub(room),
        };
        self.frame
    }
}

impl Frame {
    /// Time to send an action frame, including all the radio's elements.
    pub(crate) fn action_time(one: bool, len: usize) -> u64 {
        if one {
            airtime(len)
        } else {
            airtime_for_all(len)
        }
    }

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
    held: VecDeque<Held>,
}

impl Pace {
    /// The guest gave `frame` at `now`, for which the card has room where it `takes` it, and whose node
    /// gets its data at `kbits` a second. An action frame waits for nothing, as it carries the time it
    /// was written at, and goes at a rate of its own.
    pub fn given(&mut self, mut frame: Frame, takes: bool, kbits: u32, now: u64) -> Turn {
        let len = frame.bytes.len();
        if Frame::acts(&frame.bytes) {
            frame.lasts = Frame::action_time(frame.one, len);
            return if takes && self.share.take_ahead(frame.lasts, now) {
                Turn::Now(frame)
            } else {
                Turn::Never
            };
        }
        frame.lasts = once(len, kbits);
        if takes && self.held.is_empty() && self.share.take(frame.lasts, now) {
            return Turn::Now(frame);
        }
        if self.held.len() >= MOST {
            return Turn::Never;
        }
        self.held.push_back(Held {
            frame,
            since: now,
            room: takes.then_some(now),
        });
        Turn::Later
    }

    /// The next frame that waited, where its turn is now, and whether it may still go. It is the
    /// oldest that the card `takes`. `kbits` says how fast a node gets its data.
    pub fn next(
        &mut self,
        takes: impl Fn(&Frame) -> bool,
        kbits: impl Fn(Address) -> u32,
        now: u64,
    ) -> Option<(Frame, bool)> {
        let first = self.held.front()?;
        if now.saturating_sub(first.since) >= LATE {
            return self.held.pop_front().map(|held| (held.over(now), false));
        }
        for held in self.held.iter_mut().filter(|held| held.room.is_none()) {
            held.room = takes(&held.frame).then_some(now);
        }
        let at = self.held.iter().position(|held| takes(&held.frame))?;
        let frame = &mut self.held.get_mut(at)?.frame;
        frame.lasts = once(frame.bytes.len(), kbits(frame.to()));
        if !self.share.take(frame.lasts, now) {
            return None;
        }
        self.held.remove(at).map(|held| (held.over(now), true))
    }

    /// Those that wait, by the guest's numbers, as none of them goes any more.
    pub fn all(&mut self) -> Vec<u64> {
        self.held.drain(..).map(|held| held.frame.number).collect()
    }

    /// How long until the next one's turn, in microseconds.
    pub fn wait(
        &self,
        takes: impl Fn(&Frame) -> bool,
        kbits: impl Fn(Address) -> u32,
        now: u64,
    ) -> Option<u64> {
        self.held.front()?;
        let next = self.held.iter().find(|held| takes(&held.frame));
        let lasts = |frame: &Frame| once(frame.bytes.len(), kbits(frame.to()));
        let turn = next.map(|held| self.share.wait(lasts(&held.frame), now));
        Some(turn.unwrap_or(CARD))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reims_vgpu_awdl::airtime::UNKNOWN;

    fn frame(number: u64, kind: u8) -> Frame {
        let mut bytes = vec![0; 1428];
        bytes[0] = kind;
        Frame {
            number,
            one: true,
            bytes,
            lasts: 0,
            waited: Waited::default(),
        }
    }

    #[test]
    fn a_frame_s_wait_is_told_apart_by_what_it_was_for() {
        let mut pace = Pace::default();
        let waits = |pace: &mut Pace, room: bool, now| {
            let next = pace.next(|_| room, |_| UNKNOWN, now);
            next.map(|(f, goes)| (f.number, goes, f.waited))
        };
        let of = |card, share| Waited { card, share };
        // For the card alone.
        assert_eq!(pace.given(frame(0, 0x08), false, UNKNOWN, 0), Turn::Later);
        assert_eq!(waits(&mut pace, false, 1_000), None);
        assert_eq!(waits(&mut pace, true, 3_000), Some((0, true, of(3_000, 0))));
        // For the share alone, once that is used up.
        let used_up = |pace: &mut Pace, now| {
            while let Turn::Now(f) = pace.given(frame(1, 0x08), true, UNKNOWN, now) {
                assert_eq!(f.waited, Waited::default());
            }
        };
        used_up(&mut pace, 10_000);
        let wait = pace.wait(|_| true, |_| UNKNOWN, 10_000).unwrap();
        let (now, waited) = (10_000 + wait, of(0, wait));
        assert!(wait > 0);
        assert_eq!(waits(&mut pace, true, now), Some((1, true, waited)));
        // For the card first, and then for the share.
        used_up(&mut pace, now);
        assert_eq!(pace.all(), [1]);
        assert_eq!(pace.given(frame(2, 0x08), false, UNKNOWN, now), Turn::Later);
        assert_eq!(waits(&mut pace, true, now + 10), None);
        let wait = pace.wait(|_| true, |_| UNKNOWN, now + 10).unwrap();
        let goes = waits(&mut pace, true, now + 10 + wait);
        assert_eq!(goes, Some((2, true, of(10, wait))));
        // One that waited for too long says so too.
        let now = now + 10 + wait;
        assert_eq!(pace.given(frame(3, 0x08), false, UNKNOWN, now), Turn::Later);
        let late = Some((3, false, of(LATE, 0)));
        assert_eq!(waits(&mut pace, false, now + LATE), late);
    }

    #[test]
    fn a_transfer_loses_nothing_and_has_half_of_the_air() {
        let (mut pace, mut now, mut given, mut with_card) = (Pace::default(), 0, 0, 0);
        let mut out = Vec::new();
        while out.len() < 2_000 {
            // The guest's end gives the next as one of its 16 is out: this card is done at once.
            while given < 2_000 && with_card < 16 {
                match pace.given(frame(given, 0x08), true, UNKNOWN, now) {
                    Turn::Now(f) => out.push(f.number),
                    Turn::Later => with_card += 1,
                    Turn::Never => panic!("frame {given} is left out"),
                }
                given += 1;
            }
            let Some(wait) = pace.wait(|_| true, |_| UNKNOWN, now) else {
                continue;
            };
            now += wait;
            while let Some((f, goes)) = pace.next(|_| true, |_| UNKNOWN, now) {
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
        while !matches!(pace.given(frame(0, 0x08), true, UNKNOWN, 0), Turn::Later) {}
        assert!(matches!(
            pace.given(frame(1, 0xd0), true, UNKNOWN, 0),
            Turn::Now(_)
        ));
        let more = (0..10_000)
            .take_while(|n| pace.given(frame(*n, 0xd0), true, UNKNOWN, 0) != Turn::Never);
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
        assert_eq!(pace.given(to(0, 1), false, UNKNOWN, 0), Turn::Later);
        assert_eq!(
            pace.given(to(1, 1), true, UNKNOWN, 0),
            Turn::Later,
            "in order"
        );
        assert_eq!(pace.given(to(2, 2), true, UNKNOWN, 0), Turn::Later);
        let not_one = |f: &Frame| f.to().0[5] != 1;
        assert_eq!(pace.wait(not_one, |_| UNKNOWN, 0), Some(0));
        assert_eq!(pace.next(not_one, |_| UNKNOWN, 0).unwrap().0.number, 2);
        assert_eq!(pace.next(not_one, |_| UNKNOWN, 0), None);
        assert_eq!(pace.wait(not_one, |_| UNKNOWN, 0), Some(CARD));
        assert_eq!(pace.next(|_| true, |_| UNKNOWN, 0).unwrap().0.number, 0);
        assert!(!pace.next(not_one, |_| UNKNOWN, LATE).unwrap().1);
        assert_eq!(pace.wait(not_one, |_| UNKNOWN, LATE), None);
        assert_eq!(pace.given(frame(3, 0xd0), false, UNKNOWN, 0), Turn::Never);
    }

    #[test]
    fn few_wait_and_none_for_long() {
        let mut pace = Pace::default();
        while !matches!(pace.given(frame(0, 0x08), true, UNKNOWN, 0), Turn::Later) {}
        for n in 1..MOST as u64 {
            assert_eq!(pace.given(frame(n, 0x08), true, UNKNOWN, 0), Turn::Later);
        }
        assert_eq!(pace.given(frame(99, 0x08), true, UNKNOWN, 0), Turn::Never);
        let (first, goes) = pace.next(|_| true, |_| UNKNOWN, LATE).unwrap();
        assert_eq!((first.number, goes), (0, false));
        assert!(pace.all().into_iter().eq(1..MOST as u64));
        assert_eq!(pace.wait(|_| true, |_| UNKNOWN, 0), None);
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
                .take_while(|n| pace.given(frame(*n), true, UNKNOWN, 0) != Turn::Never)
                .count()
        };
        let (one, all) = (fit(true), fit(false));
        assert!(all * 5 / 3 < one && one < all * 2, "{one} and {all}");
    }
}
