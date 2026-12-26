//! The searches for networks of a host that is on none, while a file goes over the link. Such a host
//! looks for one again and again, and some cards then leave the link's channel for most of the time: a
//! file that an Intel card received at 21 Mbit/s came at 5 to 7 beside them, each time (measured). So
//! the card gives up a search that begins while a file goes, and the next one is as good.
//!
//! None is stopped of a host that has a connection, or lost it since: it searches to go to a better
//! access point or a network it prefers, and that comes before a file.
//!
//! One is let through where the last that ended by itself is two minutes ago, so the host knows the
//! networks near from no longer ago than that. Nor is one stopped that looks for a network by its
//! name, as most programs that join do first, or while the host joins a network. A host whose program
//! joins from a search for any network still gets one every two minutes, and is left alone from its
//! first step of the join on.
//!
//! The kernel takes no search's number with the word to give one up: it cancels what the card has when
//! that word comes. Where the search that was meant is over by then, and one by a network's name took its
//! place since the last look at the events, that one is cut. The program that wanted it has to search
//! again.

use crate::attributes::{number, read};

/// How old what the host knows of the networks near may get, in microseconds.
const OLD: u64 = 120_000_000;
/// How long after a step of the host's to join or leave a network none is stopped.
const JOINS: u64 = 30_000_000;

/// The events of the host's Wi-Fi (`enum nl80211_commands` in include/uapi/linux/nl80211.h): a search
/// begins, ends with what it found, or is given up; and those of a join or of its end.
const BEGINS: u8 = 33;
const ENDS: u8 = 34;
const GIVEN_UP: u8 = 35;
const JOIN: [u8; 7] = [37, 38, 39, 40, 46, 47, 48];
/// Their attributes (`enum nl80211_attrs`).
const CARD: u16 = 1;
const INTERFACE: u16 = 3;
const FREQUENCIES: u16 = 44;
const NAMES: u16 = 45;
const DEVICE: u16 = 153;

/// A search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Search {
    /// The number of the device that searches (NL80211_ATTR_WDEV).
    pub device: u64,
    /// Whether it looks for a network by its name.
    named: bool,
    /// The one channel it is on, by its frequency, where it is one.
    only: Option<u32>,
}

/// What an event says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// A search begins.
    Begins(Search),
    /// It ended by itself.
    Ends,
    /// It was given up.
    GivenUp,
    /// The host joins a network or leaves one.
    Joins,
}

/// Whether the event in `body` is of a search alone: that one begins, ends or is given up.
pub fn is_one(body: &[u8]) -> bool {
    let kind = body.first();
    kind.is_some_and(|kind| [BEGINS, ENDS, GIVEN_UP].contains(kind))
}

/// What the event in `body` says of the card numbered `card`. Nothing of the interfaces numbered
/// `ours`, on which the nodes near come and go.
pub fn word(body: &[u8], card: u32, ours: [u32; 2]) -> Option<Word> {
    let (head, attributes) = body.split_at_checked(4)?;
    let of = |wanted: u16| {
        let mut all = read(attributes).filter(move |(kind, _)| *kind == wanted);
        all.next().map(|(_, value)| value)
    };
    let interface = of(INTERFACE).and_then(number);
    if of(CARD).and_then(number) != Some(card) || interface.is_some_and(|i| ours.contains(&i)) {
        return None;
    }
    Some(match *head.first()? {
        BEGINS => {
            let mut channels = read(of(FREQUENCIES).unwrap_or_default());
            let first = channels.next().and_then(|(_, value)| number(value));
            Word::Begins(Search {
                device: u64::from_ne_bytes(*of(DEVICE)?.first_chunk()?),
                named: read(of(NAMES).unwrap_or_default()).any(|(_, name)| !name.is_empty()),
                only: first.filter(|_| channels.next().is_none()),
            })
        }
        ENDS => Word::Ends,
        GIVEN_UP => Word::GivenUp,
        command if JOIN.contains(&command) => Word::Joins,
        _ => return None,
    })
}

/// The searches of one card's host.
#[derive(Clone, Copy, Debug, Default)]
pub struct Searches {
    /// The one under way, until it is stopped.
    runs: Option<Search>,
    /// When one last ended by itself, and when the host last joined or left a network.
    ended: Option<u64>,
    joined: Option<u64>,
}

impl Searches {
    /// Takes in an event.
    pub fn heard(&mut self, word: Word, now: u64) {
        match word {
            Word::Begins(search) => self.runs = Some(search),
            Word::Ends => (self.runs, self.ended) = (None, Some(now)),
            Word::GivenUp => self.runs = None,
            Word::Joins => self.joined = Some(now),
        }
    }

    /// The search to stop at `now`, once, where the link is on the channel at `mhz`, and a file `goes`
    /// over it beside no connection of the host's.
    pub fn stops(&mut self, goes: bool, mhz: u32, now: u64) -> Option<Search> {
        let since = |at: Option<u64>| at.map_or(u64::MAX, |at| now.saturating_sub(at));
        let search = self.runs?;
        let may = goes && since(self.ended) < OLD && since(self.joined) >= JOINS;
        if !may || search.named || search.only == Some(mhz) {
            return None;
        }
        self.runs.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attributes::Attributes;

    const S: u64 = 1_000_000;

    /// The event `command` of card 2 and its interface 4.
    fn event(command: u8, more: impl FnOnce(Attributes) -> Attributes) -> Vec<u8> {
        let of = Attributes::default().number(CARD, 2).number(INTERFACE, 4);
        let of = more(of.with(DEVICE, &0x2_0000_0001_u64.to_ne_bytes()));
        [&[command, 1, 0, 0][..], of.bytes()].concat()
    }

    /// One that begins, for these names on these channels.
    fn begins(names: &[&[u8]], channels: &[u32]) -> Word {
        let mut all = [Attributes::default(), Attributes::default()];
        for (n, name) in (0..).zip(names) {
            all[0] = std::mem::take(&mut all[0]).with(n, name);
        }
        for (n, mhz) in (0..).zip(channels) {
            all[1] = std::mem::take(&mut all[1]).number(n, *mhz);
        }
        let [names, channels] = all;
        let event = event(BEGINS, |of| {
            of.nest(NAMES, &names).nest(FREQUENCIES, &channels)
        });
        word(&event, 2, [8, 9]).unwrap()
    }

    #[test]
    fn an_event_says_which_card_s_search_it_is_and_what_it_looks_for() {
        let Word::Begins(any) = begins(&[b""], &[2412, 5180]) else {
            panic!("no search");
        };
        assert_eq!(
            (any.device, any.named, any.only),
            (0x2_0000_0001, false, None)
        );
        let Word::Begins(one) = begins(&[b"", b"home"], &[5180]) else {
            panic!("no search");
        };
        assert_eq!((one.named, one.only), (true, Some(5180)));
        assert_eq!(word(&event(ENDS, |of| of), 2, [8, 9]), Some(Word::Ends));
        assert_eq!(
            word(&event(GIVEN_UP, |of| of), 2, [8, 9]),
            Some(Word::GivenUp)
        );
        assert_eq!(word(&event(46, |of| of), 2, [8, 9]), Some(Word::Joins));
        // Another card's, one of our own interfaces', another event, and one cut short.
        assert_eq!(word(&event(ENDS, |of| of), 1, [8, 9]), None);
        assert_eq!(word(&event(46, |of| of), 2, [4, 9]), None);
        assert_eq!(word(&event(19, |of| of), 2, [8, 9]), None);
        for len in 0..8 {
            assert_eq!(word(&event(BEGINS, |of| of)[..len], 2, [8, 9]), None);
        }
    }

    #[test]
    fn a_search_is_stopped_while_a_file_goes_but_for_one_in_two_minutes() {
        let any = begins(&[b""], &[2412, 5180]);
        let mut searches = Searches::default();
        // None is known to have ended: the first goes through.
        searches.heard(any, S);
        assert_eq!(searches.stops(true, 5745, S), None);
        searches.heard(Word::Ends, 5 * S);
        searches.heard(any, 6 * S);
        assert_eq!(searches.stops(false, 5745, 6 * S), None, "no file");
        // A file that begins meanwhile stops it too, once.
        assert!(searches.stops(true, 5745, 7 * S).is_some());
        assert_eq!(searches.stops(true, 5745, 7 * S), None);
        searches.heard(Word::GivenUp, 7 * S);
        searches.heard(any, 124 * S);
        assert!(searches.stops(true, 5745, 124 * S).is_some());
        searches.heard(any, 125 * S);
        assert_eq!(searches.stops(true, 5745, 125 * S), None);
    }

    #[test]
    fn a_host_that_joins_a_network_searches() {
        let any = begins(&[], &[2412, 5180]);
        let mut searches = Searches::default();
        searches.heard(Word::Ends, S);
        for spared in [begins(&[b"home"], &[2412, 5180]), begins(&[], &[5745])] {
            searches.heard(spared, 2 * S);
            assert_eq!(searches.stops(true, 5745, 2 * S), None);
        }
        searches.heard(any, 2 * S);
        searches.heard(Word::Joins, 3 * S);
        assert_eq!(searches.stops(true, 5745, 32 * S), None);
        assert!(searches.stops(true, 5745, 33 * S).is_some());
    }
}
