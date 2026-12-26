//! The link's time. It runs in windows of 16 TU, numbered in 16 bits, all nodes of a group
//! starting each at the same moment. Four windows are a slot, in which a node stays on one
//! channel, and sixteen slots a round, the channel sequence's length.
//!
//! A node takes its time from the node it follows, whose every action frame says how long it is to
//! the next slot and which window it is in (the paper, section 6.2). That the count runs to the
//! next slot, and that the number is the present window's, is measured on the captures owly
//! publishes: over 1,462 frames of iPhones, in three captures, the slot's start so read moves by
//! 3.7 ms at most between one frame and the next.

use crate::bytes::{Address, Reader, put};
use crate::sequence::{SLOTS, Sequence, Slots};

/// 802.11's time unit, in microseconds.
pub const TU: u64 = 1024;
/// A window, in microseconds.
pub const WINDOW: u64 = 16 * TU;
/// The windows of a slot.
pub const WINDOWS: u16 = 4;
/// A slot, in microseconds.
pub const SLOT: u64 = 4 * WINDOW;
/// A round of sixteen slots, in microseconds: about a second.
pub const ROUND: u64 = 16 * SLOT;
/// The time after which window numbers come round.
const CYCLE: u64 = 65536 * WINDOW;
/// How far a followed node's time may be from ours and still be the same: Apple's own bound, 3 ms
/// (the paper, section 6.2).
pub const CLOSE: u64 = 3 * TU;
/// The longest a frame waits between its writing and its sending and still tells the time: a slot.
const LONGEST_WAIT: u32 = 65536;

/// The timers in an action frame, in the element [`crate::element::TIMERS`]. Its other fields are
/// the guest's to write, and nothing here reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timers {
    /// TU to the next slot's start.
    pub to_next: u16,
    /// The present window's number.
    pub window: u16,
    /// The group's master, as the sender has it.
    pub master: Address,
}

/// Where the timers' fields are in their element's value.
mod place {
    /// The channel of the next slot (1 byte).
    pub const CHANNEL: usize = 0;
    pub const TO_NEXT: usize = 1;
    /// The channel of the sender's own (1 byte).
    pub const OWN: usize = 3;
    /// TU left of the present window, where it is a slot's first, and zero in the others.
    pub const LEFT: usize = 15;
    pub const MASTER: usize = 21;
    pub const WINDOW: usize = 29;
    /// The element's own copy of the channel sequence.
    pub const SEQUENCE: usize = 33;
}

pub(crate) use place::SEQUENCE as TIMERS_SEQUENCE;

impl Timers {
    /// The timers in an element's value.
    pub fn read(value: &[u8]) -> Option<Timers> {
        let mut r = Reader::new(value);
        r.u8()?;
        let to_next = r.le16()?;
        r.take(18)?;
        let master = r.address()?;
        r.take(2)?;
        Some(Timers {
            to_next,
            window: r.le16()?,
            master,
        })
    }
}

/// A moment of the link's time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moment {
    /// The window's number.
    pub window: u16,
    /// How long ago it started, in microseconds.
    pub into: u64,
}

impl Moment {
    /// The slot of the round.
    pub fn slot(self) -> usize {
        usize::from(self.window / WINDOWS) % SLOTS
    }

    /// How long ago the slot started, in microseconds.
    pub fn into_slot(self) -> u64 {
        u64::from(self.window % WINDOWS)
            .wrapping_mul(WINDOW)
            .wrapping_add(self.into)
    }

    /// How long it is to the next slot, in microseconds.
    pub fn to_next(self) -> u64 {
        SLOT.saturating_sub(self.into_slot())
    }

    /// How long it is until a slot is `into` microseconds old, this one where it still gets there
    /// and else the next.
    pub fn until(self, into: u64) -> u64 {
        match into.checked_sub(self.into_slot()) {
            Some(left) if left > 0 => left,
            _ => self.to_next().saturating_add(into),
        }
    }

    /// The stay on one channel it is in, for a node that is there in `slots`: a node changes
    /// nothing between two slots in a row. None where it is in none of them.
    pub fn stay(self, slots: Slots) -> Option<Stay> {
        let slot = self.slot();
        if !slots.has(slot) {
            return None;
        }
        let round = || 1..SLOTS;
        let of = |n: usize| slots.has(slot.wrapping_add(n) % SLOTS);
        let before = round().take_while(|n| of(SLOTS.wrapping_sub(*n))).count();
        let after = round().take_while(|n| of(*n)).count();
        let lasts = |n: usize| u64::try_from(n).unwrap_or(0).saturating_mul(SLOT);
        Some(Stay {
            since: self.into_slot().saturating_add(lasts(before)),
            left: self.to_next().saturating_add(lasts(after)),
        })
    }
}

/// How long a node has been on a channel and how long it stays, in microseconds, each a round at
/// most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stay {
    /// Since it came.
    pub since: u64,
    /// Until it goes.
    pub left: u64,
}

impl Stay {
    /// The time that two nodes are there together.
    #[must_use]
    pub fn with(self, other: Stay) -> Stay {
        Stay {
            since: self.since.min(other.since),
            left: self.left.min(other.left),
        }
    }
}

/// What a followed node's timers did to the clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Followed {
    /// They agree with it, but for this many microseconds, of which it took part.
    Close(u64),
    /// They were far from it, and it took them whole.
    Taken,
    /// They are far from it. It takes them where the next ones say the same.
    Far,
    /// They can't be right, and it left them.
    Wrong,
}

/// The link's clock: windows by number against the caller's microseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    /// When window 0 started, in a cycle of the window numbers.
    zero: u64,
    /// Whether a followed node's time was ever taken.
    set: bool,
    /// Where the last timers that were far from it would put window 0.
    far: Option<u64>,
}

/// `a - b` in a cycle.
fn since(a: u64, b: u64) -> u64 {
    let cut = |t: u64| t.checked_rem(CYCLE).unwrap_or(0);
    cut(cut(a).wrapping_add(CYCLE).wrapping_sub(cut(b)))
}

/// How far two points of a cycle are apart, and whether the first is the later one.
fn apart(a: u64, b: u64) -> (u64, bool) {
    let (after, before) = (since(a, b), since(b, a));
    (after.min(before), after <= before)
}

impl Clock {
    /// A clock whose window 0 starts at `now`.
    pub fn new(now: u64) -> Clock {
        Clock {
            zero: since(now, 0),
            set: false,
            far: None,
        }
    }

    /// The link's moment at `now`.
    pub fn at(&self, now: u64) -> Moment {
        let run = since(now, self.zero);
        Moment {
            // A cycle holds 65,536 windows, so the number always fits.
            window: u16::try_from(run / WINDOW).unwrap_or(0),
            into: run % WINDOW,
        }
    }

    /// Follows a node's `timers`, in a frame heard at `heard`, which its sender wrote `waited`
    /// microseconds before it sent it.
    pub fn follow(&mut self, timers: Timers, waited: u32, heard: u64) -> Followed {
        let to_next = u64::from(timers.to_next).wrapping_mul(TU);
        let in_slot = u64::from(timers.window % WINDOWS).wrapping_mul(WINDOW);
        // The count has to end the slot the window is in, give or take what is close.
        let sum = in_slot.wrapping_add(to_next);
        let wrong = waited > LONGEST_WAIT
            || sum > SLOT.wrapping_add(CLOSE)
            || sum.wrapping_add(WINDOW).wrapping_add(CLOSE) < SLOT;
        if wrong {
            return Followed::Wrong;
        }
        let slot = u64::from(timers.window / WINDOWS).wrapping_mul(SLOT);
        // The slot's end, in the caller's time, less its end in the link's.
        let zero = since(
            heard
                .wrapping_add(CYCLE)
                .wrapping_add(to_next)
                .wrapping_sub(u64::from(waited)),
            slot.wrapping_add(SLOT),
        );
        let (off, later) = apart(zero, self.zero);
        if self.set && off <= CLOSE {
            // A quarter of the way: the count is in whole TU, and a frame waits for the air.
            let step = off / 4;
            self.zero = if later {
                since(self.zero.wrapping_add(step), 0)
            } else {
                since(self.zero, step)
            };
            self.far = None;
            return Followed::Close(off);
        }
        // One odd frame doesn't move a clock that is set: two that agree do.
        let agreed = self.far.is_some_and(|far| apart(zero, far).0 <= CLOSE);
        if self.set && !agreed {
            self.far = Some(zero);
            return Followed::Far;
        }
        *self = Clock {
            zero,
            set: true,
            far: None,
        };
        Followed::Taken
    }

    /// Takes the next followed node's first frame whole, as after a change of whom to follow.
    pub fn follow_another(&mut self) {
        self.set = false;
        self.far = None;
    }

    /// The value of a timers element for a guest that wrote none, but for the time
    /// ([`Clock::write`]) and the master ([`Clock::write_master`]): `channel` as its own, and in
    /// the rest what recent iPhones send (owly's captures).
    pub fn timers(channel: u8, sequence: &Sequence) -> Vec<u8> {
        let mut v = vec![channel, 0, 0, channel, 0];
        // The window's length, the time between two periodic frames, flags no source explains, and
        // a window's length again, extended and common, in TU.
        for n in [16_u16, 110, 0x1800, 16, 16, 0] {
            v.extend(n.to_le_bytes());
        }
        // The windows a slot goes on for after its first, at least, and at most for frames to
        // groups, to one node, and action frames.
        v.extend([3; 4]);
        v.extend([0; 6]);
        // Four windows to a slot, a zero, the window's number, and the time to an access point's
        // beacon.
        v.extend([4, 0, 0, 0, 0, 0]);
        v.extend(sequence.bytes());
        v.extend([0, 0]);
        v
    }

    /// Writes `channel` as the sender's own in `value`, a timers element's value that is the
    /// radio's ([`Clock::timers`]). False where it is too short.
    pub fn write_channel(channel: u8, value: &mut [u8]) -> bool {
        put(value, place::OWN, &[channel])
    }

    /// Writes `master` over the group's in `value`, a timers element's value. False where it is
    /// too short.
    pub fn write_master(master: Address, value: &mut [u8]) -> bool {
        put(value, place::MASTER, &master.0)
    }

    /// Writes this clock's time at `now` over the timers in `value`, their element's value, with
    /// `next` the channel of the next slot. False, and part of them unwritten, where it is too
    /// short.
    pub fn write(&self, now: u64, next: u8, value: &mut [u8]) -> bool {
        let m = self.at(now);
        let whole = |us: u64| u16::try_from(us.div_ceil(TU)).unwrap_or(0);
        let left = if m.window.is_multiple_of(WINDOWS) {
            whole(WINDOW.saturating_sub(m.into))
        } else {
            0
        };
        put(value, place::CHANNEL, &[next])
            && put(value, place::TO_NEXT, &whole(m.to_next()).to_le_bytes())
            && put(value, place::LEFT, &left.to_le_bytes())
            && put(value, place::WINDOW, &m.window.to_le_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timers(to_next: u16, window: u16) -> Timers {
        Timers {
            to_next,
            window,
            master: Address([2, 0, 0, 0, 0, 1]),
        }
    }

    #[test]
    fn a_stay_is_the_slots_in_a_row_across_the_round_s_end() {
        let clock = Clock::new(0);
        let at = |slot: u64, slots| clock.at(slot * SLOT + 1000).stay(Slots(slots));
        let stay = |before: u64, after: u64| {
            Some(Stay {
                since: before * SLOT + 1000,
                left: (after + 1) * SLOT - 1000,
            })
        };
        assert_eq!(at(3, 0b1000), stay(0, 0));
        assert_eq!(at(3, 0b1_1100), stay(1, 1));
        assert_eq!(at(3, 0b1_0100), None);
        assert_eq!(at(15, 0xc003), stay(1, 2));
        assert_eq!(at(0, 0xc003), stay(2, 1));
        assert_eq!(at(5, 0xffff), stay(15, 15));
    }

    #[test]
    fn windows_slots_and_rounds_follow_each_other() {
        let c = Clock::new(1_000);
        let at = |us| {
            let m = c.at(1_000 + us);
            (m.window, m.into, m.slot(), m.to_next())
        };
        assert_eq!(at(0), (0, 0, 0, SLOT));
        assert_eq!(at(WINDOW - 1), (0, WINDOW - 1, 0, SLOT - WINDOW + 1));
        assert_eq!(at(SLOT + 5), (4, 5, 1, SLOT - 5));
        assert_eq!(at(ROUND), (64, 0, 0, SLOT));
        assert_eq!(
            at(65536 * WINDOW + 7),
            (0, 7, 0, SLOT - 7),
            "they come round"
        );
    }

    #[test]
    fn a_follower_reaches_the_same_windows() {
        // The master's clock started at 40,000 of the follower's time.
        let master = Clock::new(40_000);
        for sent in [50_000, 40_000 + 3 * SLOT + 100, 40_000 + 65535 * WINDOW] {
            let mut value = [0; 73];
            assert!(master.write(sent, 44, &mut value));
            let mut c = Clock::new(0);
            assert_eq!(
                c.follow(Timers::read(&value).unwrap(), 0, sent),
                Followed::Taken
            );
            for later in [0, SLOT, 7 * ROUND + 12_345] {
                let (a, b) = (c.at(sent + later), master.at(sent + later));
                let ahead = |m: Moment| u64::from(m.window) * WINDOW + m.into;
                assert!(apart(ahead(a), ahead(b)).0 <= TU, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn the_wait_before_the_sending_is_taken_off() {
        let mut c = Clock::new(0);
        c.follow(timers(32, 2), 2_000, 1_000_000);
        assert_eq!(c.at(1_000_000 - 2_000 + 32 * TU).window, 4);
        assert_eq!(c.at(1_000_000 - 2_000 + 32 * TU - 1).window, 3);
    }

    #[test]
    fn a_small_difference_moves_the_clock_a_little_and_one_odd_frame_not_at_all() {
        let mut c = Clock::new(0);
        assert_eq!(c.follow(timers(64, 0), 0, 0), Followed::Taken);
        let before = c;
        assert_eq!(
            c.follow(timers(64, 4), 0, SLOT + 1_000),
            Followed::Close(1_000)
        );
        assert_eq!(c.at(250).window, 0);
        assert_eq!(c.at(249).window, 65535);
        let mut c = before;
        assert_eq!(c.follow(timers(64, 8), 0, 5 * SLOT), Followed::Far);
        assert_eq!(c.at(77), before.at(77));
        assert_eq!(c.follow(timers(64, 12), 0, 6 * SLOT), Followed::Taken);
        assert_eq!(c.at(6 * SLOT).window, 12);
    }

    #[test]
    fn timers_that_cannot_be_right_are_left() {
        let mut c = Clock::new(0);
        // Longer than a slot, a count that doesn't fit its window, and too long a wait.
        for (t, waited) in [
            (timers(68, 0), 0),
            (timers(64, 3), 0),
            (timers(10, 0), 0),
            (timers(64, 0), 70_000),
            (timers(u16::MAX, u16::MAX), u32::MAX),
        ] {
            assert_eq!(c.follow(t, waited, 5), Followed::Wrong, "{t:?}");
        }
        assert_eq!(c, Clock::new(0));
    }

    #[test]
    fn timers_of_our_own_are_as_long_as_an_iphone_s_and_read_back() {
        let master = Address([2, 0, 0, 0, 0, 9]);
        let mut v = Clock::timers(6, &Sequence::one(6, crate::sequence::Slots::ALL));
        assert!(Clock::write_master(master, &mut v));
        assert_eq!(v.len(), 73);
        assert_eq!(Timers::read(&v).unwrap().master, master);
        let sequence = Sequence::read(&v[TIMERS_SEQUENCE..]).unwrap();
        assert_eq!(sequence.on(6), crate::sequence::Slots::ALL);
    }

    #[test]
    fn no_time_makes_the_clock_panic() {
        for heard in [0, 1, CYCLE, u64::MAX - 1, u64::MAX] {
            let mut c = Clock::new(heard);
            c.follow(timers(0, 3), LONGEST_WAIT, heard);
            c.follow(timers(64, 65532), 0, heard);
            c.at(heard);
        }
    }
}
