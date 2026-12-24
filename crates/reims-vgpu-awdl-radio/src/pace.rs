//! When a guest's frames go to the card. A guest has a share of the air ([`Share`]), and its data
//! past that waits here for its turn: were it left out instead, macOS would lose every other packet
//! of a transfer. The guest's end has a few frames with the radio at once, so few wait.

use std::collections::VecDeque;

use crate::gate::{Share, airtime};

/// The most frames that wait, twice what a guest's end gives.
const MOST: usize = 32;
/// The longest one waits, in microseconds. The guest's end has it for lost after a second.
const LATE: u64 = 500_000;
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
    /// The guest gave `frame` at `now`. An action frame waits for nothing, as it carries the time
    /// it was written at.
    pub fn given(&mut self, frame: Frame, now: u64) -> Turn {
        let lasts = airtime(frame.bytes.len());
        if frame.bytes.first() == Some(&ACTION) {
            return if self.share.take_ahead(lasts, now) {
                Turn::Now(frame)
            } else {
                Turn::Never
            };
        }
        if self.held.is_empty() && self.share.take(lasts, now) {
            return Turn::Now(frame);
        }
        if self.held.len() >= MOST {
            return Turn::Never;
        }
        self.held.push_back((frame, now));
        Turn::Later
    }

    /// The next frame that waited, where its turn is now, and whether it may still go.
    pub fn next(&mut self, now: u64) -> Option<(Frame, bool)> {
        let (frame, since) = self.held.front()?;
        let late = now.saturating_sub(*since) >= LATE;
        if !late && !self.share.take(airtime(frame.bytes.len()), now) {
            return None;
        }
        let (frame, _) = self.held.pop_front()?;
        Some((frame, !late))
    }

    /// How long until the next one's turn, in microseconds.
    pub fn wait(&self, now: u64) -> Option<u64> {
        let (frame, _) = self.held.front()?;
        Some(self.share.wait(airtime(frame.bytes.len()), now))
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
                match pace.given(frame(given, 0x08), now) {
                    Turn::Now(f) => out.push(f.number),
                    Turn::Later => with_card += 1,
                    Turn::Never => panic!("frame {given} is left out"),
                }
                given += 1;
            }
            let Some(wait) = pace.wait(now) else { continue };
            now += wait;
            while let Some((f, goes)) = pace.next(now) {
                assert!(goes);
                out.push(f.number);
                with_card -= 1;
            }
        }
        assert!(out.iter().copied().eq(0..2_000), "in order");
        let all = 2_000 * airtime(1428);
        assert!((all * 2 - 300_000..=all * 2).contains(&now), "{now}");
    }

    #[test]
    fn action_frames_pass_the_data_that_waits_and_have_an_end_too() {
        let mut pace = Pace::default();
        while !matches!(pace.given(frame(0, 0x08), 0), Turn::Later) {}
        assert!(matches!(pace.given(frame(1, 0xd0), 0), Turn::Now(_)));
        let more = (0..10_000).take_while(|n| pace.given(frame(*n, 0xd0), 0) != Turn::Never);
        assert!(more.count() < 200);
    }

    #[test]
    fn few_wait_and_none_for_long() {
        let mut pace = Pace::default();
        while !matches!(pace.given(frame(0, 0x08), 0), Turn::Later) {}
        for n in 1..MOST as u64 {
            assert_eq!(pace.given(frame(n, 0x08), 0), Turn::Later);
        }
        assert_eq!(pace.given(frame(99, 0x08), 0), Turn::Never);
        let (first, goes) = pace.next(LATE).unwrap();
        assert_eq!((first.number, goes), (0, false));
    }
}
