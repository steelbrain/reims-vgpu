//! Which of the guest's connections has the radio next. In the order they came, a thin stream, a
//! call's sound, stands behind all that a fat one has waiting, pictures or a file. So the
//! connections take turns by the time their packets keep the air.
//!
//! Each packet has a time from which it may go, on a clock that goes by turns alone ([`Turns`]): the
//! time it is, where its connection has nothing waiting, and else when the connection's turns
//! before it end. The one with the earliest time goes. So a connection's packets keep their order,
//! and one that has nothing waiting is let in next: no packet that comes later goes before its, and
//! it waits no longer than in the order all came, but for a turn that has begun. All of this is kept
//! with the packets that wait, and in one table of a fixed size, however many connections there are.

use std::hash::{DefaultHasher, Hash, Hasher};

/// How long a turn lasts, in microseconds of air: about four of the longest packets, which go to the
/// radio together so.
const TURN: u64 = 4_000;
/// The connections with nothing waiting whose last turn is remembered. With more, the one whose turn
/// ended first is forgotten, which may let it in again early.
const REMEMBERED: usize = 32;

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
        Connection::by(packet, false)
    }

    /// The one that `packet` answers: the packets that come are of it where it is of those that go.
    pub fn back(packet: &[u8]) -> Connection {
        Connection::by(packet, true)
    }

    fn by(packet: &[u8], back: bool) -> Connection {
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
        let (from, to) = addresses.split_at(16);
        let (sends, takes) = ports.split_at(2);
        let mut hash = DefaultHasher::new();
        if back {
            (carries, to, from, takes, sends).hash(&mut hash);
        } else {
            (carries, from, to, sends, takes).hash(&mut hash);
        }
        Connection(hash.finish())
    }

    /// Whether it is one of TCP's or UDP's, and not of all the others together.
    pub fn is_one(self) -> bool {
        self != Connection(0)
    }
}

/// Where a packet stands among those that wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    connection: Connection,
    /// When its turn starts, which it shares with those of its connection that fit in with it.
    start: u64,
    /// When that turn ends, by the packets up to this one.
    end: u64,
}

impl Place {
    /// Whose packet it is.
    pub fn connection(&self) -> Connection {
        self.connection
    }
}

/// Whose turn it is.
#[derive(Clone, Debug)]
pub struct Turns {
    /// The time: the start of the latest turn that began.
    now: u64,
    /// Whose that is.
    last: Connection,
    /// When the turns of those with nothing waiting ended.
    ended: [(Connection, u64); REMEMBERED],
}

impl Default for Turns {
    fn default() -> Turns {
        Turns {
            now: 0,
            last: Connection(0),
            ended: [(Connection(0), 0); REMEMBERED],
        }
    }
}

impl Turns {
    /// The place of a packet of `connection` that keeps the air for `lasts`, behind the last that the
    /// connection has waiting or with the radio.
    pub fn place(&self, connection: Connection, last: Option<Place>, lasts: u64) -> Place {
        // A turn that others' turns came after is over.
        if let Some(last) = last.filter(|l| l.start >= self.now) {
            let end = last.end.saturating_add(lasts);
            if end.saturating_sub(last.start) <= TURN {
                let start = last.start;
                return Place {
                    connection,
                    start,
                    end,
                };
            }
        }
        let ended = self.ended.iter().filter(|e| e.0 == connection).map(|e| e.1);
        let ended = ended.chain(last.map(|l| l.end)).max().unwrap_or(0);
        let start = self.now.max(ended);
        Place {
            connection,
            start,
            end: start.saturating_add(lasts),
        }
    }

    /// What says which of several places goes: the least, and of equal ones the one that came first.
    /// A turn that began goes on.
    pub fn when(&self, place: Place) -> (u64, bool) {
        let began = place.connection == self.last && place.start <= self.now;
        (place.start, !began)
    }

    /// The packet at `place` goes.
    pub fn goes(&mut self, place: Place) {
        self.now = self.now.max(place.start);
        self.last = place.connection;
        let same = self.ended.iter().position(|e| e.0 == place.connection);
        let first = || {
            let ended = self.ended.iter().enumerate();
            ended.min_by_key(|(_, e)| e.1).map(|(at, _)| at)
        };
        if let Some(at) = same.or_else(first)
            && let Some(ended) = self.ended.get_mut(at)
        {
            // One that comes back from the radio is of an earlier turn.
            let end = if same.is_some() { ended.1 } else { 0 };
            *ended = (place.connection, place.end.max(end));
        }
    }
}
