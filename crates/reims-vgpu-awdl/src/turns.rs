//! Which of the guest's connections has the radio next. In the order they came, a thin stream, a
//! call's sound, stands behind all that a fat one has waiting, pictures or a file. So the packets
//! wait in [`LINES`] lines, a connection's always in one and in their order, and the lines take
//! turns by the time their packets keep the air.
//!
//! A line that had nothing waiting comes next, and the one that had the least air before the others.
//! One that waited gathers no claim: it never has more than its part from then on.

use std::hash::{DefaultHasher, Hash, Hasher};

/// How many lines there are. With more connections than that, several share one.
pub const LINES: usize = 32;
/// How long a line keeps its turn, in microseconds of air: about four of the longest packets, which
/// go to the radio together so.
const TURN: u64 = 4_000;

/// IPv6's numbers for what a packet carries.
const TCP: u8 = 6;
const UDP: u8 = 17;

/// A connection, as far as it takes to tell it from others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Connection(u64);

impl Connection {
    /// The one that `packet` is of: by its addresses, its protocol and its ports. All packets that
    /// don't start with IPv6's plain header and TCP's or UDP's are of one, a fragment among them, as
    /// only the first of a packet's has the ports.
    pub fn of(packet: &[u8]) -> Connection {
        let Some((head, rest)) = packet.split_first_chunk::<40>() else {
            return Connection(0);
        };
        let [
            first,
            _,
            _,
            _,
            _,
            _,
            carries @ (TCP | UDP),
            _,
            addresses @ ..,
        ] = head
        else {
            return Connection(0);
        };
        let Some(ports) = rest.first_chunk::<4>().filter(|_| first >> 4 == 6) else {
            return Connection(0);
        };
        let mut hash = DefaultHasher::new();
        (carries, addresses, ports).hash(&mut hash);
        Connection(hash.finish())
    }
}

/// Where a packet waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    connection: Connection,
    /// The line's number, below [`LINES`].
    line: usize,
}

impl Place {
    /// The place of a packet of `connection`, with those that `held` gives by their place and the
    /// time they keep the air: behind the connection's own, and where it has none, in the line with
    /// the least.
    pub fn behind(connection: Connection, held: impl Iterator<Item = (Place, u64)>) -> Place {
        let mut all = [0_u64; LINES];
        for (place, lasts) in held {
            if place.connection == connection {
                return place;
            }
            if let Some(air) = all.get_mut(place.line) {
                *air = air.saturating_add(lasts);
            }
        }
        let least = all.iter().enumerate().min_by_key(|(_, air)| **air);
        let line = least.map_or(0, |(line, _)| line);
        Place { connection, line }
    }
}

/// The first packet of each line that can go now: which it is among those that wait, and how long it
/// keeps the air.
#[derive(Debug, Default)]
pub struct Firsts([Option<(usize, u64)>; LINES]);

impl Firsts {
    /// Whether the line of `place` has its first.
    pub fn has(&self, place: Place) -> bool {
        self.0.get(place.line).is_some_and(Option::is_some)
    }

    /// Whether no line has one.
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(Option::is_none)
    }

    /// The one at `at`, which keeps the air for `lasts`, is its line's first.
    pub fn add(&mut self, place: Place, at: usize, lasts: u64) {
        if let Some(first) = self.0.get_mut(place.line) {
            *first = Some((at, lasts));
        }
    }
}

/// Whose turn it is.
#[derive(Clone, Debug, Default)]
pub struct Turns {
    /// The air each line had, but no less than the least of those that waited when a turn began.
    had: [u64; LINES],
    /// The line that has its turn, and what is left of that.
    line: usize,
    left: u64,
}

impl Turns {
    /// Which of `firsts` goes, None where there is none.
    pub fn next(&mut self, firsts: &Firsts) -> Option<usize> {
        let still = firsts.0.get(self.line).copied().flatten();
        let (at, lasts) = match still.filter(|_| self.left > 0) {
            Some(first) => first,
            None => self.turn(firsts)?,
        };
        self.left = self.left.saturating_sub(lasts);
        if let Some(had) = self.had.get_mut(self.line) {
            *had = had.saturating_add(lasts);
        }
        Some(at)
    }

    /// The next line's turn begins, with its first packet.
    fn turn(&mut self, firsts: &Firsts) -> Option<(usize, u64)> {
        let lines = self.had.iter().zip(&firsts.0).enumerate();
        let waits = lines.filter_map(|(line, (had, first))| Some((*had, line, (*first)?)));
        let (least, line, first) = waits.min_by_key(|(had, ..)| *had)?;
        for (had, _) in self.had.iter_mut().zip(&firsts.0).filter(|l| l.1.is_none()) {
            *had = least.max(*had);
        }
        (self.line, self.left) = (line, TURN);
        Some(first)
    }
}
