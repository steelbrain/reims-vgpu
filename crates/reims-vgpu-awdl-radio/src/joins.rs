//! Whether the host joins a network on a card, or is about to, as far as the kernel tells. The link
//! was shown beside connections that were there before it ([`crate::shown`]), and beside none that was
//! being made, so it leaves every card for that long. Once the connection stands it is back where the
//! card's driver was shown to keep both, and elsewhere once the computer is off the network.
//!
//! What tells of a join, the earliest first:
//! - a connection's end: a computer that lost one, or that went to sleep, joins again soon;
//! - a search for a network by its name, with which most programs that join begin. A connected
//!   computer has those too, to go to a better access point, and one with a hidden network in its
//!   settings has them again and again with no join after them. So one counts only while there is no
//!   connection, and after one that nothing came of none counts until something is joined or lost;
//! - a step of the join itself, of which the first the kernel tells is the access point's entry. The
//!   link is beside the beginning of the join then, until its group owner stopped: less than 1 ms with
//!   simulated cards and no node on the link, and some 25 ms with three (measured with
//!   tools/hwsim-guest.sh, case 18). Its interfaces are gone 25 to 45 ms after that.

use crate::attributes::{number, read};
use crate::ends;

/// The events (`enum nl80211_commands` in include/uapi/linux/nl80211.h): an access point's entry, a
/// search that begins, ends and is given up, and the steps of a join.
const ENTRY: u8 = 19;
const BEGINS: u8 = 33;
const OVER: [u8; 2] = [34, 35];
const STEPS: [u8; 3] = [37, 38, 46];
/// Their attributes (`enum nl80211_attrs`).
const CARD: u16 = 1;
const INTERFACE: u16 = 3;
const NAMES: u16 = 45;
const DEVICE: u16 = 153;

/// How long a sign holds, in microseconds, where nothing follows it: a connection's end, a step, a
/// search under way, which has its own end however long that takes, and one that is over.
const ENDED: u64 = 15_000_000;
const STEP: u64 = 8_000_000;
const SEARCH: u64 = 30_000_000;
const SEARCHED: u64 = 2_000_000;
/// How long after a sign a connection is not yet taken for one that came of it, in microseconds.
const SETTLES: u64 = 300_000;

/// What an event says of a join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// The host's connection ended.
    Ended,
    /// A search for a network by its name begins.
    Searches,
    /// A search is over.
    Searched,
    /// Something enters an interface: the access point of a join, whose first step that is, or a node of
    /// a hotspot of the host's.
    Enters,
    /// The host takes a step of a join.
    Steps,
}

impl Sign {
    /// Whether the kernel tells it of nothing but an interface that joins networks.
    pub fn is_a_join_s(self) -> bool {
        matches!(self, Sign::Ended | Sign::Steps)
    }
}

/// What the event in `body` says, and the numbers of the card and of the interface it is of. Whether
/// that is the host's own is another question: on the link's the nodes near come and go.
pub fn sign(body: &[u8]) -> Option<(u32, u32, Sign)> {
    let (head, attributes) = body.split_at_checked(4)?;
    let of = |wanted: u16| {
        let mut all = read(attributes).filter(move |(kind, _)| *kind == wanted);
        all.next().map(|(_, value)| value)
    };
    let named = || read(of(NAMES).unwrap_or_default()).any(|(_, name)| !name.is_empty());
    let sign = match *head.first()? {
        _ if ends::end(body).is_some() => Sign::Ended,
        BEGINS if named() => Sign::Searches,
        command if OVER.contains(&command) => Sign::Searched,
        ENTRY => Sign::Enters,
        command if STEPS.contains(&command) => Sign::Steps,
        _ => return None,
    };
    // An entry names the card by its device's number alone, whose upper half is the card's
    // (net/wireless/nl80211.c, `nl80211_send_station` and `wdev_id`).
    let device = || Some(u64::from_ne_bytes(*of(DEVICE)?.first_chunk()?));
    let card = || u32::try_from(device()? >> 32).ok();
    // A device with no interface looks for others of its kind, and joins no network.
    Some((
        of(CARD).and_then(number).or_else(card)?,
        of(INTERFACE).and_then(number)?,
        sign,
    ))
}

/// When a sign came, and until when it holds.
type Holds = Option<(u64, u64)>;

/// The joins of one card's host.
#[derive(Clone, Copy, Debug, Default)]
pub struct Joins {
    /// The last of each sign that counted: a connection's end, a search and a step.
    ended: Holds,
    searches: Holds,
    steps: Holds,
    /// Whether nothing came of a search by name since the host last joined or lost a network.
    idle: bool,
}

impl Joins {
    /// Takes in a sign that came at `now`, where the host's connection `stands` or not.
    pub fn heard(&mut self, sign: Sign, stands: bool, now: u64) {
        let holds = |lasts: u64| Some((now, now.saturating_add(lasts)));
        match sign {
            Sign::Ended => (self.ended, self.idle) = (holds(ENDED), false),
            Sign::Enters | Sign::Steps => {
                *self = Joins {
                    steps: holds(STEP),
                    ..Joins::default()
                }
            }
            Sign::Searches if !stands && !self.idle => self.searches = holds(SEARCH),
            Sign::Searched if self.searches.is_some() => self.searches = holds(SEARCHED),
            Sign::Searches | Sign::Searched => {}
        }
    }

    /// Whether the host joins a network at `now`, or is about to, where its connection `stands` or not.
    pub fn go_on(&mut self, stands: bool, now: u64) -> bool {
        let all = [self.ended, self.searches, self.steps];
        let Some(last) = all.iter().flatten().map(|(since, _)| *since).max() else {
            return false;
        };
        if stands && now.saturating_sub(last) >= SETTLES {
            *self = Joins::default();
            return false;
        }
        let over = |of: Holds| of.is_some_and(|(_, until)| now >= until);
        self.idle |= over(self.searches);
        for of in [&mut self.ended, &mut self.searches, &mut self.steps] {
            *of = of.filter(|_| !over(*of));
        }
        [self.ended, self.searches, self.steps] != [None; 3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attributes::Attributes;

    const S: u64 = 1_000_000;

    fn event(command: u8, interface: u32, names: &[&[u8]]) -> Vec<u8> {
        let mut all = Attributes::default();
        for (n, name) in (0..).zip(names) {
            all = all.with(n, name);
        }
        let of = Attributes::default();
        let of = match command {
            // Shaped as `nl80211_send_station` does: with no number of the card's own.
            ENTRY => {
                let device = 2_u64 << 32 | 1;
                let of = of.number(INTERFACE, interface);
                of.with(DEVICE, &device.to_ne_bytes()).with(6, &[2; 6])
            }
            _ => of.number(CARD, 2).number(INTERFACE, interface),
        };
        let of = of.nest(NAMES, &all);
        [&[command, 1, 0, 0][..], of.bytes()].concat()
    }

    #[test]
    fn an_event_says_which_card_s_join_it_is_a_sign_of() {
        let of = |command, names: &[&[u8]]| sign(&event(command, 4, names));
        for (command, names, says) in [
            (48, &[][..], Some(Sign::Ended)),
            (33, &[&b""[..], b"home"], Some(Sign::Searches)),
            (33, &[b""], None),
            (33, &[], None),
            (34, &[], Some(Sign::Searched)),
            (35, &[], Some(Sign::Searched)),
            (19, &[], Some(Sign::Enters)),
            (37, &[], Some(Sign::Steps)),
            (38, &[], Some(Sign::Steps)),
            (46, &[], Some(Sign::Steps)),
            (20, &[], None),
            (39, &[], None),
        ] {
            assert_eq!(
                of(command, names),
                says.map(|says| (2, 4, says)),
                "{command}"
            );
        }
        for len in 0..20 {
            assert_eq!(sign(&event(19, 4, &[])[..len]), None, "cut short at {len}");
        }
    }

    #[test]
    fn a_join_goes_on_from_its_first_sign_until_the_connection_stands() {
        for (sign, lasts) in [(Sign::Ended, 15), (Sign::Steps, 8), (Sign::Searches, 30)] {
            let mut joins = Joins::default();
            assert!(!joins.go_on(false, 0));
            joins.heard(sign, false, S);
            assert!(joins.go_on(false, S) && joins.go_on(false, (lasts + 1) * S - 1));
            // Another step, and it is up: with one of before the end it isn't mixed up.
            joins.heard(Sign::Steps, false, 5 * S);
            assert!(
                joins.go_on(true, 5 * S) && joins.go_on(false, 12 * S),
                "{sign:?}"
            );
            assert!(!joins.go_on(true, 12 * S) && !joins.go_on(false, 12 * S));
            // Or nothing comes of it.
            joins.heard(sign, false, 50 * S);
            assert!(!joins.go_on(false, (50 + lasts) * S), "{sign:?}");
        }
    }

    #[test]
    fn a_long_search_after_a_lost_connection_is_waited_for() {
        let mut joins = Joins::default();
        joins.heard(Sign::Ended, false, S);
        joins.heard(Sign::Searches, false, 2 * S);
        assert!(joins.go_on(false, 25 * S));
        joins.heard(Sign::Searched, false, 26 * S);
        assert!(joins.go_on(false, 28 * S - 1) && !joins.go_on(false, 28 * S));
        // A short one that found nothing leaves the time that the end gave.
        joins.heard(Sign::Ended, false, 100 * S);
        joins.heard(Sign::Searches, false, 101 * S);
        joins.heard(Sign::Searched, false, 102 * S);
        assert!(joins.go_on(false, 115 * S - 1) && !joins.go_on(false, 115 * S));
    }

    #[test]
    fn a_connected_computer_s_searches_are_no_joins() {
        let mut joins = Joins::default();
        for at in 1..100 {
            joins.heard(Sign::Searches, true, at * S);
            assert!(!joins.go_on(true, at * S));
        }
    }

    #[test]
    fn a_search_that_nothing_came_of_is_the_last_that_counts_until_a_join_or_a_loss() {
        let mut joins = Joins::default();
        for (n, sign) in (0..).zip([Sign::Steps, Sign::Ended]) {
            let at = |s: u64| (n * 1000 + s) * S;
            joins.heard(Sign::Searches, false, at(1));
            joins.heard(Sign::Searched, false, at(3));
            assert!(joins.go_on(false, at(5) - 1) && !joins.go_on(false, at(5)));
            for s in (20..900).step_by(20) {
                joins.heard(Sign::Searches, false, at(s));
                assert!(!joins.go_on(false, at(s)));
            }
            joins.heard(sign, false, at(900));
            assert!(joins.go_on(false, at(901)) && !joins.go_on(true, at(902)));
        }
        joins.heard(Sign::Searches, false, 3000 * S);
        assert!(joins.go_on(false, 3000 * S));
    }
}
