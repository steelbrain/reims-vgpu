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
//! - the end of a search for the network the computer is on, by that name: with one a connected
//!   computer looks for a better access point, to which it goes some 10 ms after the search is over
//!   (wpa_supplicant's `bgscan` and iwd's `station_roam_scan`; NetworkManager's own searches have the
//!   supplicant stay). This one counts though the connection stands, for a moment. The search itself,
//!   which takes seconds, is no reason to leave. The kernel says with an end what was searched for, so
//!   nothing depends on its beginning, which may have come before the service, or together with the
//!   end. On simulated cards the link's group owner had stopped at most 39 ms after the search, and 16 to
//!   162 ms before the join's first step, 12 times of 12 (measured on Linux 7.3.1 and 7.3.8 with
//!   tools/hwsim-guest.sh, case 24, by the kernel's trace of the stop's return). A computer that is told
//!   to go to another access point, or finds one by a search for any network, goes with no such word
//!   before it: the group owner had stopped at most 16 ms after the first step there;
//! - the access point's word that it goes to another channel, which counts until it is there. The kernel
//!   passes it on only once the card's driver has prepared the change and a channel is kept for it
//!   (`ieee80211_sta_process_chanswitch` in net/mac80211/mlme.c), and nothing tells of it before. So both
//!   are done with the link there still, and where they fail the kernel ends the connection, which the
//!   computer then makes anew;
//! - a step of the join itself, of which the first the kernel tells is the access point's entry. The
//!   link is beside the beginning of the join then, until its group owner stopped: less than 1 ms with
//!   simulated cards and no node on the link, and some 25 ms with three (measured with
//!   tools/hwsim-guest.sh, case 18). Its interfaces are gone 18 to 76 ms after that, so the kernel may
//!   still delete them as the join begins.

use crate::attributes::{number, read};
use crate::card::{Interface, STATION};
use crate::ends;

/// The events (`enum nl80211_commands` in include/uapi/linux/nl80211.h): an access point's entry, a
/// search that begins, ends and is given up, the steps of a join, and an access point that goes to
/// another channel, before and after.
const ENTRY: u8 = 19;
const BEGINS: u8 = 33;
const OVER: [u8; 2] = [34, 35];
const STEPS: [u8; 3] = [37, 38, 46];
const WILL_MOVE: u8 = 110;
const MOVED: u8 = 88;
/// Their attributes (`enum nl80211_attrs`).
const CARD: u16 = 1;
const INTERFACE: u16 = 3;
const FREQUENCY: u16 = 38;
const NAMES: u16 = 45;
const DEVICE: u16 = 153;
const BEACONS: u16 = 183;

/// How long a sign holds, in microseconds, where nothing follows it: a connection's end, a step, a
/// search under way, which has its own end however long that takes, and one that is over.
const ENDED: u64 = 15_000_000;
const STEP: u64 = 8_000_000;
const SEARCH: u64 = 30_000_000;
const SEARCHED: u64 = 2_000_000;
/// And one for the network the computer is on, from its end: a program that goes to an access point it
/// found does that some milliseconds later.
const ROAMS: u64 = 250_000;
/// How long an access point's move to another channel may take past the beacons it says, and how much
/// longer it is waited for that the computer is there, in microseconds.
const MOVES: u64 = 2_000_000;
const LATE_MOVES: u64 = 60_000_000;
/// The unit of the time between two beacons, in microseconds, and how many most access points take.
const UNIT: u64 = 1024;
const COMMON: u16 = 100;
/// How long an access point that didn't let the computer in yet is not asked for again, in microseconds,
/// the first time and at the most.
const LETS_IN: u64 = 1_000_000;
const MOST_LETS_IN: u64 = 8_000_000;
/// How long after a sign a connection is not yet taken for one that came of it, in microseconds. It is no
/// proof that the access point let the computer in: that is what `crate::host::carries` goes by.
const SETTLES: u64 = 300_000;

/// What a search that is over was for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum For {
    /// The network the computer is on, or it may have been: the kernel didn't say.
    Own,
    /// Another, by its name.
    Name,
    /// Whatever there is.
    Any,
}

/// What an event says of a join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// The host's connection ended.
    Ended,
    /// A search for a network by its name begins.
    Searches,
    /// A search is over.
    Searched(For),
    /// The access point it is on says that it goes to another channel, after so many beacons, to the
    /// frequency given, in MHz.
    WillMove(u32, Option<u32>),
    /// The connection stands on the other channel.
    Moved,
    /// Something enters an interface: the access point of a join, whose first step that is, or a node of
    /// a hotspot of the host's.
    Enters,
    /// The host takes a step of a join.
    Steps,
}

impl Sign {
    /// Whether the kernel tells it of nothing but an interface that joins networks.
    pub fn is_a_join_s(self) -> bool {
        matches!(
            self,
            Sign::Ended | Sign::Steps | Sign::WillMove(..) | Sign::Moved
        )
    }

    /// Whether it says that something is over, and nothing begins with it.
    pub fn is_an_end(self) -> bool {
        matches!(self, Sign::Searched(For::Any) | Sign::Moved)
    }

    /// Whether what came before it says nothing any more.
    pub fn says_it_all(self) -> bool {
        matches!(self, Sign::Ended | Sign::Enters | Sign::Steps)
    }
}

/// What the event in `body` says, and the numbers of the card and of the interface it is of. Whether
/// that is the host's own is another question: on the link's the nodes near come and go. `there` are the
/// interfaces as they were last listed.
pub fn sign(body: &[u8], there: &[Interface]) -> Option<(u32, u32, Sign)> {
    let (head, attributes) = body.split_at_checked(4)?;
    let of = |wanted: u16| {
        let mut all = read(attributes).filter(move |(kind, _)| *kind == wanted);
        all.next().map(|(_, value)| value)
    };
    let interface = of(INTERFACE).and_then(number)?;
    let mut stations = there.iter().filter(|i| i.kind == STATION);
    let station = stations.find(|i| i.index == Some(interface));
    let names = || read(of(NAMES).unwrap_or_default()).map(|(_, name)| name);
    let named = || names().any(|name| !name.is_empty());
    // The kernel didn't keep the name of a network whose access point says no country, until about
    // Linux 7.3.8 (net/wireless/sme.c, `__cfg80211_connect_result`): any may be its own then.
    let its_own = || {
        let network = station.filter(|i| !i.on.is_empty()).map(|i| &i.network.0);
        network.is_some_and(|its| {
            names().any(|name| !name.is_empty() && (its.is_empty() || name == its))
        })
    };
    let sign = match *head.first()? {
        _ if ends::end(body).is_some() => Sign::Ended,
        // These name no card, and an access point of the host's own has them too.
        command @ (WILL_MOVE | MOVED) => {
            let beacons = of(BEACONS).and_then(number).unwrap_or(0);
            let sign = if command == MOVED {
                Sign::Moved
            } else {
                Sign::WillMove(beacons, of(FREQUENCY).and_then(number))
            };
            return Some((station?.card, interface, sign));
        }
        // What it finds matters, and it says so once it is over.
        BEGINS if its_own() => return None,
        BEGINS if named() => Sign::Searches,
        command if OVER.contains(&command) => {
            // One for any network says that too. With none said at all it may have been any.
            let connected = || station.is_some_and(|i| !i.on.is_empty());
            Sign::Searched(match of(NAMES) {
                None if connected() => For::Own,
                _ if its_own() => For::Own,
                _ if named() => For::Name,
                _ => For::Any,
            })
        }
        ENTRY => Sign::Enters,
        command if STEPS.contains(&command) => Sign::Steps,
        _ => return None,
    };
    // An entry names the card by its device's number alone, whose upper half is the card's
    // (net/wireless/nl80211.c, `nl80211_send_station` and `wdev_id`).
    let device = || Some(u64::from_ne_bytes(*of(DEVICE)?.first_chunk()?));
    let card = || u32::try_from(device()? >> 32).ok();
    // A device with no interface looks for others of its kind, and joins no network.
    Some((of(CARD).and_then(number).or_else(card)?, interface, sign))
}

/// When a sign came, and until when it holds.
type Holds = Option<(u64, u64)>;

/// The way of one interface's access point to another channel.
#[derive(Clone, Copy, Debug)]
struct Move {
    interface: u32,
    /// The frequency it goes to, in MHz.
    to: Option<u32>,
    /// When it is over by what the access point said. The kernel says nothing of one that is given up, so
    /// from then on it takes a list to tell where the computer is.
    until: u64,
}

/// The joins of one card's host.
#[derive(Clone, Debug, Default)]
pub struct Joins {
    /// The last of each sign that counted: a connection's end, a search and a step.
    ended: Holds,
    searches: Holds,
    steps: Holds,
    /// The last sign that counts though the connection stands: that it goes to another access point, or
    /// its access point to another channel.
    roams: Holds,
    /// The access points that move, of an interface each.
    moves: Vec<Move>,
    /// Until when the access point is not asked again whether it let the computer in, and how long the
    /// next such wait is.
    shut: Option<(u64, u64)>,
    /// Whether nothing came of a search by name since the host last joined or lost a network.
    idle: bool,
}

impl Joins {
    /// Takes in a sign of the host's interface numbered `interface`, whose access point's beacons are
    /// so far apart (`every`, `crate::kernel::Joined::every`), as [`Joins::heard`] does.
    pub fn takes(
        &mut self,
        sign: Sign,
        (interface, every): (u32, Option<u16>),
        stands: bool,
        now: u64,
    ) {
        if let Sign::WillMove(beacons, to) = sign {
            let every = u64::from(every.unwrap_or(COMMON)).saturating_mul(UNIT);
            let lasts = u64::from(beacons).saturating_mul(every);
            let until = now.saturating_add(lasts).saturating_add(MOVES);
            self.moves.retain(|its| its.interface != interface);
            self.moves.push(Move {
                interface,
                to,
                until,
            });
            return;
        }
        // One that goes elsewhere waits for that access point no more. What else enters an interface,
        // as another computer that this one talks to past it, says nothing of that.
        if matches!(sign, Sign::Moved | Sign::Ended | Sign::Steps) {
            self.moves.retain(|its| its.interface != interface);
        }
        self.heard(sign, stands, now);
    }

    /// The host's interfaces are `there`, as the kernel lists them at `now`: a move whose time is over is
    /// so where the computer is on the channel it was for, or on none any more.
    pub fn sees(&mut self, there: &[Interface], now: u64) {
        self.moves.retain(|its| {
            let of = |i: &&Interface| i.index == Some(its.interface);
            let on = there.iter().find(of).map_or(&[][..], |i| &i.on);
            let is_there = on.is_empty() || its.to.is_none_or(|to| on.contains(&to));
            now < its.until || !is_there
        });
    }

    /// The access point didn't let the computer in yet at `now`, or nobody can say.
    pub fn is_shut_out(&mut self, now: u64) {
        let (_, wait) = self.shut.unwrap_or((0, LETS_IN));
        let next = wait.saturating_mul(2).min(MOST_LETS_IN);
        self.shut = Some((now.saturating_add(wait), next));
    }

    /// It did.
    pub fn is_let_in(&mut self) {
        self.shut = None;
    }

    /// Takes in a sign that came at `now`, where the host's connection `stands` or not.
    pub fn heard(&mut self, sign: Sign, stands: bool, now: u64) {
        let holds = |lasts: u64| Some((now, now.saturating_add(lasts)));
        match sign {
            Sign::Ended => {
                *self = Joins {
                    ended: holds(ENDED),
                    searches: self.searches,
                    steps: self.steps,
                    moves: std::mem::take(&mut self.moves),
                    ..Joins::default()
                }
            }
            Sign::Enters | Sign::Steps => {
                *self = Joins {
                    steps: holds(STEP),
                    moves: std::mem::take(&mut self.moves),
                    ..Joins::default()
                }
            }
            Sign::Searches if !stands && !self.idle => self.searches = holds(SEARCH),
            Sign::Searches => {}
            Sign::Searched(For::Own) if stands => self.roams = holds(ROAMS),
            // It counts as its beginning would have.
            Sign::Searched(what) => {
                let by_name = what != For::Any && !stands && !self.idle;
                if by_name || self.searches.is_some() {
                    self.searches = holds(SEARCHED);
                }
            }
            // Each is of one interface alone ([`Joins::takes`]).
            Sign::WillMove(..) | Sign::Moved => {}
        }
    }

    /// What the host is about to do, in words.
    pub fn what(&self) -> &'static str {
        let joins = [self.ended, self.searches, self.steps] != [None; 3];
        if !joins && self.roams.is_some() {
            "the host looks for a better access point of its network"
        } else if !joins && !self.moves.is_empty() {
            "the host's network goes to another channel"
        } else {
            "the host joins a network, or is about to"
        }
    }

    /// Whether the host joins a network at `now`, or is about to, where its connection `stands` or not:
    /// for another access point or on another channel too.
    pub fn go_on(&mut self, stands: bool, now: u64) -> bool {
        self.roams = self.roams.filter(|(_, until)| now < *until);
        (self.moves).retain(|its| now < its.until.saturating_add(LATE_MOVES));
        let shut = self.shut.is_some_and(|(until, _)| now < until);
        if self.roams.is_some() || !self.moves.is_empty() || shut {
            return true;
        }
        let all = [self.ended, self.searches, self.steps];
        let Some(last) = all.iter().flatten().map(|(since, _)| *since).max() else {
            return false;
        };
        if stands && now.saturating_sub(last) >= SETTLES {
            *self = Joins {
                shut: self.shut,
                ..Joins::default()
            };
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
    use crate::card::Name;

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
        let of = |command, names: &[&[u8]]| sign(&event(command, 4, names), &[]);
        for (command, names, says) in [
            (48, &[][..], Some(Sign::Ended)),
            (33, &[&b""[..], b"home"], Some(Sign::Searches)),
            (33, &[b""], None),
            (33, &[], None),
            (34, &[], Some(Sign::Searched(For::Any))),
            (35, &[b""], Some(Sign::Searched(For::Any))),
            (34, &[b"", b"home"], Some(Sign::Searched(For::Name))),
            (35, &[b"home"], Some(Sign::Searched(For::Name))),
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
            assert_eq!(
                sign(&event(19, 4, &[])[..len], &[]),
                None,
                "cut short at {len}"
            );
        }
    }

    #[test]
    fn a_connection_s_own_network_s_name_and_its_channel_s_change_are_signs_of_their_own() {
        let station = |kind, name: &[u8]| Interface {
            index: Some(4),
            name: "made-up4".into(),
            kind,
            card: 2,
            device: 0,
            on: vec![5180],
            parts: Vec::new(),
            width: crate::shown::Width::Other,
            network: Name(name.into()),
        };
        let on = |name: &[u8]| [station(STATION, name)];
        let says = |of: Option<(u32, u32, Sign)>| of.map(|(.., says)| says);
        let search = |names: &[&[u8]], there: &[Interface]| says(sign(&event(33, 4, names), there));
        let over = |names: &[&[u8]], there: &[Interface]| {
            let of = [34, 35].map(|command| says(sign(&event(command, 4, names), there)));
            assert_eq!(of[0], of[1]);
            match of[0] {
                Some(Sign::Searched(what)) => what,
                other => panic!("{other:?}"),
            }
        };
        // An older kernel doesn't say the name of the network that a connection is on.
        for (names, its) in [
            (&[&b"home"[..]][..], &b"home"[..]),
            (&[b"", b"home"], b"home"),
            (&[b"home"], b""),
        ] {
            assert_eq!(over(names, &on(its)), For::Own);
            assert_eq!(search(names, &on(its)), None, "its end says so");
        }
        assert_eq!(search(&[b"other"], &on(b"home")), Some(Sign::Searches));
        assert_eq!(over(&[b"other"], &on(b"home")), For::Name);
        // One with no connection is on none.
        let [mut off] = on(b"");
        off.on.clear();
        for there in [&[off][..], &[]] {
            assert_eq!(search(&[b"home"], there), Some(Sign::Searches));
            assert_eq!(over(&[b"home"], there), For::Name);
        }
        assert_eq!(search(&[b""], &on(b"")), None, "any network");
        assert_eq!(over(&[b""], &on(b"")), For::Any);
        // The kernel leaves out what was searched for where its message has no room for that.
        let of = Attributes::default().number(CARD, 2).number(INTERFACE, 4);
        let bare = [&[34, 1, 0, 0][..], of.bytes()].concat();
        let own = says(sign(&bare, &on(b"home")));
        assert_eq!(own, Some(Sign::Searched(For::Own)));
        assert_eq!(says(sign(&bare, &[])), Some(Sign::Searched(For::Any)));
        // The kernel names no card with these two, and tells them of an access point too.
        let moves = |command: u8, there: &[Interface]| {
            let of = Attributes::default().number(INTERFACE, 4);
            let of = of.number(BEACONS, 5);
            sign(&[&[command, 1, 0, 0][..], of.bytes()].concat(), there)
        };
        let home = on(b"home");
        assert_eq!(moves(110, &home), Some((2, 4, Sign::WillMove(5, None))));
        assert_eq!(moves(88, &home), Some((2, 4, Sign::Moved)));
        for there in [&[][..], &[station(3, b"home")]] {
            assert_eq!((moves(110, there), moves(88, there)), (None, None));
        }
    }

    #[test]
    fn a_connected_computer_that_looks_for_a_better_access_point_may_go_there() {
        let mut joins = Joins::default();
        // Each time, whatever came of the last ones, and for a moment from the search's end.
        for at in (1..100).step_by(10).map(|s| s * S) {
            joins.heard(Sign::Searched(For::Own), true, at + 9 * S);
            assert!(joins.go_on(true, at + 9 * S));
            assert!(joins.what().contains("better access point"));
            assert!(joins.go_on(true, at + 9 * S + ROAMS - 1));
            assert!(!joins.go_on(true, at + 9 * S + ROAMS));
            // Another search's end says nothing.
            for what in [For::Any, For::Name] {
                joins.heard(Sign::Searched(what), true, at + 9 * S + ROAMS);
            }
            assert!(!joins.go_on(true, at + 9 * S + ROAMS));
        }
        // And where it goes, until it is there.
        joins.heard(Sign::Searched(For::Own), true, 202 * S);
        joins.heard(Sign::Ended, true, 202 * S + 1);
        joins.heard(Sign::Enters, true, 202 * S + 2);
        assert!(joins.what().contains("joins a network"));
        assert!(joins.go_on(true, 202 * S + 3) && joins.go_on(false, 204 * S));
        assert!(!joins.go_on(true, 204 * S));
        // With no connection it is a search like any other.
        joins.heard(Sign::Searched(For::Own), false, 301 * S);
        assert!(joins.go_on(false, 303 * S - 1) && !joins.go_on(false, 303 * S));
    }

    #[test]
    fn an_access_point_s_move_to_another_channel_is_waited_for() {
        let mut joins = Joins::default();
        let its = (4, Some(100));
        joins.takes(Sign::WillMove(10, None), its, true, S);
        assert!(joins.go_on(true, S) && joins.go_on(true, 3 * S));
        assert!(joins.what().contains("another channel"));
        joins.takes(Sign::Moved, (5, None), true, 3 * S);
        assert!(joins.go_on(true, 3 * S), "that was another's");
        joins.takes(Sign::Moved, its, true, 3 * S);
        assert!(!joins.go_on(true, 3 * S));
        // The kernel doesn't tell of one that is given up.
        for every in [Some(100), None] {
            joins.takes(Sign::WillMove(10, None), (4, every), true, 10 * S);
            let over = 13 * S + S / 40;
            joins.sees(&[], over - S);
            assert!(joins.go_on(true, over - S / 40));
            joins.sees(&[], over);
            assert!(!joins.go_on(true, over));
        }
        // One that ends in a lost connection is that, and so is one where the computer goes elsewhere.
        for sign in [Sign::Ended, Sign::Steps] {
            joins.takes(Sign::WillMove(200, None), its, true, 90 * S);
            joins.takes(sign, its, true, 91 * S);
            assert!(!joins.go_on(true, 92 * S));
        }
    }

    /// The computer comes to the other channel with the first beacon there, and the kernel waits for one
    /// less than it was told, as many times as they are far apart.
    #[test]
    fn a_move_lasts_as_long_as_the_access_point_s_own_beacons_take() {
        let mut joins = Joins::default();
        joins.takes(Sign::WillMove(30, None), (4, Some(200)), true, 0);
        joins.sees(&[], 29 * 200 * UNIT + S);
        assert!(
            joins.go_on(true, 29 * 200 * UNIT + S),
            "Linux waits so long"
        );
        joins.sees(&[], 30 * 200 * UNIT + MOVES);
        assert!(!joins.go_on(true, 30 * 200 * UNIT + MOVES));
        // Another computer that this one talks to past its access point.
        joins.takes(Sign::WillMove(30, None), (4, Some(200)), true, 10 * S);
        joins.takes(Sign::Enters, (4, Some(200)), true, 11 * S);
        assert!(joins.go_on(true, 15 * S));
    }

    /// The kernel says nothing of one that is given up, nor always in time of one that is done.
    #[test]
    fn a_move_whose_time_is_over_holds_until_the_computer_is_seen_there() {
        let on = |index, mhz: &[u32]| Interface {
            index: Some(index),
            name: String::new(),
            kind: STATION,
            card: 2,
            device: 0,
            on: mhz.to_vec(),
            parts: Vec::new(),
            width: crate::shown::Width::Other,
            network: Name::default(),
        };
        let to = |mhz| Sign::WillMove(10, Some(mhz));
        // Two of them, and the word that one is over.
        let mut joins = Joins::default();
        joins.takes(to(5745), (4, None), true, 0);
        joins.takes(to(5180), (5, None), true, 0);
        joins.takes(Sign::Moved, (5, None), true, S);
        assert!(joins.go_on(true, S), "the other goes on");
        for (there, over) in [
            (vec![on(4, &[5220]), on(5, &[5745])], false),
            (vec![on(4, &[5745]), on(5, &[5180])], true),
            (vec![on(4, &[]), on(5, &[5180])], true),
            (vec![on(5, &[5180])], true),
        ] {
            let mut joins = joins.clone();
            joins.sees(&there, 2 * S);
            assert!(joins.go_on(true, 2 * S), "its time is not over: {there:?}");
            joins.sees(&there, 4 * S);
            assert_eq!(joins.go_on(true, 4 * S), !over, "{there:?}");
            assert!(!joins.go_on(true, 4 * S + LATE_MOVES), "{there:?}");
        }
    }

    #[test]
    fn an_access_point_is_asked_less_and_less_often_whether_it_let_the_computer_in() {
        let mut joins = Joins::default();
        for round in 0..2 {
            let mut now = round * 1000 * S;
            for wait in [1, 2, 4, 8, 8] {
                assert!(!joins.go_on(true, now));
                joins.is_shut_out(now);
                assert!(joins.go_on(true, now + wait * S - 1), "{wait}");
                now += wait * S;
            }
            // Until it did, or the computer goes to another.
            if round == 0 {
                joins.is_let_in();
            } else {
                joins.heard(Sign::Steps, true, now);
                assert!(!joins.go_on(true, now + S));
                joins.is_shut_out(now + S);
                assert!(!joins.go_on(true, now + 2 * S));
            }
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
        joins.heard(Sign::Searched(For::Name), false, 26 * S);
        assert!(joins.go_on(false, 28 * S - 1) && !joins.go_on(false, 28 * S));
        // A short one that found nothing leaves the time that the end gave.
        joins.heard(Sign::Ended, false, 100 * S);
        joins.heard(Sign::Searches, false, 101 * S);
        joins.heard(Sign::Searched(For::Name), false, 102 * S);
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
            joins.heard(Sign::Searched(For::Name), false, at(3));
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

    /// The service may have come after its beginning.
    #[test]
    fn the_end_of_a_search_by_name_counts_alone() {
        for (what, counts) in [(For::Own, true), (For::Name, true), (For::Any, false)] {
            let mut joins = Joins::default();
            joins.heard(Sign::Searched(what), false, S);
            assert_eq!(joins.go_on(false, 3 * S - 1), counts, "{what:?}");
            assert!(!joins.go_on(false, 3 * S), "{what:?}");
            joins.heard(Sign::Searched(what), false, 9 * S);
            assert!(!joins.go_on(false, 9 * S), "nothing came of the last");
        }
    }
}
