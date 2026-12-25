//! Which channel a radio that is on one at a time is best on: the one where the nodes its guest
//! exchanges data with are most.
//!
//! Every node visits channel 6, but one that has a second meeting channel, or an access point on
//! another channel, may be there in few slots: a Mac in 5 of 16, and in 149 in 7, or in 1 and 2
//! (measured on one). A radio that stays on 6 has as few for a file. So it starts where it meets
//! everyone, moves while there is much to carry, and goes back. In a long transfer it comes by
//! channel 6 now and then ([`AWAY`]): a node that is there alone finds it within that time.
//!
//! Best of all is the channel of the host's own connection ([`Follow::own`]), where a node names
//! it, as it does where both use one access point: the card has no other channel to serve then, so
//! a slot there is worth two elsewhere, and a phone that sends or takes a file goes to its access
//! point's channel for 15 of 16 slots where the other one is there.

use std::collections::BTreeMap;

use crate::bytes::Address;
use crate::peers::MOST;
use crate::sequence::Sequence;

/// How many data frames within [`WHILE`] to or from a node are a transfer. What finds a device and
/// agrees with it is less.
const MANY: u32 = 16;
/// The time they are counted in, in microseconds.
const WHILE: u64 = 1_000_000;
/// How long a node counts as exchanging data after that, in microseconds: a pause between two
/// files is shorter, and a radio that is back is found again.
const BUSY: u64 = 5_000_000;
/// The longest that the radio is away from its first channel in one go, and how long it is there
/// then, in microseconds.
pub const AWAY: u64 = 60_000_000;
const THERE: u64 = 3_000_000;
/// How much better another channel must be, as a move costs some of a round: a third at least, and
/// this many halves of a slot.
const MORE: u32 = 2;
/// And for how long in a row, in microseconds: a node says its channels some nine times a second,
/// and is in between two of its plans for a moment.
const HOLDS: u64 = 500_000;
/// The shortest time between two moves, in microseconds. Each move more doubles it, up to four
/// times as long, so that a node that changes all the time moves the radio seldom.
const RESTS: u64 = 5_000_000;
const DOUBLES: u32 = 2;
/// One node.
#[derive(Clone, Debug)]
struct Node {
    sequence: Sequence,
    heard: u64,
    /// The data frames since a moment.
    data: (u32, u64),
    /// Until when it counts as exchanging data.
    busy: u64,
}

/// The nodes near, and the channel the radio is on.
#[derive(Clone, Debug)]
pub struct Follow {
    home: u8,
    /// The host's connection's channel.
    own: Option<u8>,
    channel: u8,
    nodes: BTreeMap<Address, Node>,
    /// The channel that is better, and since when.
    better: Option<(u8, u64)>,
    /// When it may move again, and how often it moved from home.
    rests: u64,
    moves: u32,
    /// Since when it is on its channel.
    since: u64,
}

impl Follow {
    /// For a radio that starts on `home`, where it meets every node.
    pub fn new(home: u8) -> Follow {
        Follow {
            home,
            own: None,
            channel: home,
            nodes: BTreeMap::new(),
            better: None,
            rests: 0,
            moves: 0,
            since: 0,
        }
    }

    /// The channel it starts on, and goes back to.
    pub fn home(&self) -> u8 {
        self.home
    }

    /// The channel it is on.
    pub fn channel(&self) -> u8 {
        self.channel
    }

    /// The host's own connection is on `channel`, or there is none.
    pub fn own(&mut self, channel: Option<u8>) {
        self.own = channel;
    }

    /// The node at `from` said at `now` that it is on the channels of `sequence`.
    pub fn heard(&mut self, from: Address, sequence: Sequence, now: u64) {
        if let Some(node) = self.nodes.get_mut(&from) {
            (node.sequence, node.heard) = (sequence, now);
            return;
        }
        if self.nodes.len() >= MOST {
            let oldest = self.nodes.iter().min_by_key(|(_, n)| (n.busy, n.heard));
            let Some(oldest) = oldest.map(|(a, _)| *a) else {
                return;
            };
            self.nodes.remove(&oldest);
        }
        let node = Node {
            sequence,
            heard: now,
            data: (0, now),
            busy: 0,
        };
        self.nodes.insert(from, node);
    }

    /// A data frame went to, or came from, the node at `with`.
    pub fn data(&mut self, with: Address, now: u64) {
        let Some(node) = self.nodes.get_mut(&with) else {
            return;
        };
        let (count, since) = &mut node.data;
        if now.saturating_sub(*since) >= WHILE {
            (*count, *since) = (0, now);
        }
        *count = count.saturating_add(1);
        if *count >= MANY {
            node.busy = now.saturating_add(BUSY);
        }
    }

    /// In how many slots of a round the node that exchanges data and is on `channel` least is
    /// there. None where no node does.
    pub fn slots(&self, channel: u8, now: u64) -> Option<u32> {
        let busy = self.nodes.values().filter(|n| n.busy > now);
        busy.map(|n| n.sequence.on(channel).count()).min()
    }

    /// What `channel` is worth, in halves of a slot: a card whose connection is elsewhere has half
    /// of its time for it.
    fn worth(&self, channel: u8, now: u64) -> Option<u32> {
        let whole = self.own.is_none_or(|own| own == channel);
        let of = |slots: u32| slots.saturating_mul(if whole { 2 } else { 1 });
        self.slots(channel, now).map(of)
    }

    /// The channel to move to at `now`, of those in `may`, which are the ones the radio may send
    /// on. None where it stays.
    pub fn next(&mut self, may: &[u8], now: u64) -> Option<u8> {
        let Some(here) = self.worth(self.channel, now) else {
            self.better = None;
            if self.channel == self.home {
                self.moves = 0;
                return None;
            }
            return may.contains(&self.home).then_some(self.home);
        };
        if self.stays_away(now) && may.contains(&self.home) {
            return Some(self.home);
        }
        let worth = |channel: u8| self.worth(channel, now).unwrap_or(0);
        // Of two that are as good, the first named.
        let best = may.iter().copied().rev().max_by_key(|c| worth(*c));
        let better = |worth: u32| {
            worth >= here.saturating_add(MORE) && worth.saturating_mul(3) >= here.saturating_mul(4)
        };
        let best = best.filter(|c| *c != self.channel && better(worth(*c)));
        let Some(best) = best else {
            self.better = None;
            return None;
        };
        let since = match self.better {
            Some((channel, since)) if channel == best => since,
            _ => now,
        };
        self.better = Some((best, since));
        (now >= self.rests && now.saturating_sub(since) >= HOLDS).then_some(best)
    }

    /// Whether it has been away from its first channel for as long as it may.
    fn stays_away(&self, now: u64) -> bool {
        self.channel != self.home && now.saturating_sub(self.since) >= AWAY
    }

    /// The radio is on `channel` since `now`.
    pub fn moved(&mut self, channel: u8, now: u64) {
        let comes_by = channel == self.home && self.stays_away(now);
        (self.channel, self.better, self.since) = (channel, None, now);
        if comes_by {
            self.rests = now.saturating_add(THERE);
            return;
        }
        // It came back as nothing was to carry, so the next file finds it ready to move.
        if channel == self.home && self.slots(channel, now).is_none() {
            (self.rests, self.moves) = (now, 0);
            return;
        }
        let times = 1_u64.checked_shl(self.moves.min(DOUBLES)).unwrap_or(1);
        self.rests = now.saturating_add(RESTS.saturating_mul(times));
        self.moves = self.moves.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequence::Slots;

    const ALL: [u8; 3] = [6, 44, 149];

    fn node(n: u8) -> Address {
        Address([2, 0, 0, 0, 0, n])
    }

    /// A sequence with each channel in so many slots, one channel after the other.
    fn sequence(of: &[(u8, usize)]) -> Sequence {
        let mut bytes = Sequence::one(0, Slots::default()).bytes();
        let channels = of.iter().flat_map(|(c, n)| std::iter::repeat_n(*c, *n));
        for (slot, channel) in channels.enumerate() {
            bytes[6 + 2 * slot] = channel;
        }
        Sequence::read(&bytes).unwrap()
    }

    /// What the Mac said that was measured.
    fn mac() -> Sequence {
        sequence(&[(6, 5), (149, 7), (157, 4)])
    }

    /// Goes on for `lasts` with `node` saying `says` and, where it `talks`, 50 data frames a
    /// second, and gives each move and when it was.
    fn goes(
        f: &mut Follow,
        n: u8,
        says: Sequence,
        talks: bool,
        now: &mut u64,
        lasts: u64,
    ) -> Vec<(u64, u8)> {
        let (start, mut moves) = (*now, Vec::new());
        while *now < start + lasts {
            f.heard(node(n), says, *now);
            if talks {
                f.data(node(n), *now);
            }
            if let Some(channel) = f.next(&ALL, *now) {
                moves.push((*now - start, channel));
                f.moved(channel, *now);
            }
            *now += 20_000;
        }
        moves
    }

    #[test]
    fn it_goes_where_a_mac_is_most_while_a_file_goes_and_comes_back() {
        let (mut f, mut now) = (Follow::new(6), 0);
        assert!(goes(&mut f, 1, mac(), false, &mut now, 30_000_000).is_empty());
        let moves = goes(&mut f, 1, mac(), true, &mut now, 15_000_000);
        let [(at, 149)] = moves[..] else {
            panic!("{moves:?}");
        };
        assert!((500_000..1_000_000).contains(&at), "{at}");
        let moves = goes(&mut f, 1, mac(), false, &mut now, 30_000_000);
        let [(at, 6)] = moves[..] else {
            panic!("{moves:?}");
        };
        assert!((4_000_000..6_000_000).contains(&at), "{at}");
        // The next file right after that waits no longer than the first.
        let (mut f, mut now) = (Follow::new(6), 0);
        goes(&mut f, 1, mac(), true, &mut now, 5_000_000);
        while f.channel() != 6 {
            goes(&mut f, 1, mac(), false, &mut now, 20_000);
        }
        let moves = goes(&mut f, 1, mac(), true, &mut now, 5_000_000);
        assert!(
            matches!(moves[..], [(at, 149)] if at < 1_000_000),
            "{moves:?}"
        );
    }

    #[test]
    fn the_host_s_own_channel_is_worth_twice_as_much() {
        // The access point both use: 4 slots with a card's whole time, against 7 with half of it.
        let all = [157, 6, 44, 149];
        let first = |own: Option<u8>, says: Sequence, may: &[u8]| {
            let mut f = Follow::new(6);
            f.own(own);
            (0..500).find_map(|n| {
                let now = n * 20_000;
                f.heard(node(1), says, now);
                f.data(node(1), now);
                f.next(may, now)
            })
        };
        assert_eq!(first(None, mac(), &all), Some(149));
        assert_eq!(first(Some(157), mac(), &all), Some(157));
        // Not where the card may not begin to send there.
        assert_eq!(first(Some(157), mac(), &all[1..]), Some(149));
        // Where the two use different access points, it goes where the node is most.
        assert_eq!(first(Some(36), mac(), &[36, 6, 44, 149]), Some(149));
        let phone = sequence(&[(36, 15), (6, 1)]);
        assert_eq!(first(Some(36), phone, &[36, 6]), Some(36));
        assert_eq!(first(Some(6), mac(), &all[1..]), None);
    }

    #[test]
    fn it_leaves_the_host_s_own_channel_where_the_node_is_not_there() {
        let mut f = Follow::new(6);
        f.own(Some(36));
        f.moved(36, 0);
        let mut now = RESTS;
        f.heard(node(1), mac(), now);
        (0..MANY).for_each(|_| f.data(node(1), now));
        let moves = goes(&mut f, 1, mac(), true, &mut now, 10_000_000);
        assert!(matches!(moves[..], [(_, 149)]), "{moves:?}");
    }

    #[test]
    fn in_a_long_transfer_it_is_on_channel_6_every_minute() {
        let (mut f, mut now) = (Follow::new(6), 0);
        let moves = goes(&mut f, 1, mac(), true, &mut now, 300_000_000);
        let (mut left, mut away) = (None, 0);
        for (at, channel) in &moves {
            match (channel, left) {
                (149, None) => left = Some(*at),
                (6, Some(since)) => {
                    assert!(at - since <= AWAY + 20_000, "{since} to {at}");
                    (left, away) = (None, away + at - since);
                }
                other => panic!("{other:?}"),
            }
        }
        // Most of the time it is where the file goes fastest.
        assert!(moves.len() > 7 && away > 230_000_000, "{away}, {moves:?}");
    }

    #[test]
    fn it_stays_where_another_channel_is_hardly_better_or_not_allowed() {
        let (mut f, mut now) = (Follow::new(6), 0);
        let one_more = sequence(&[(6, 5), (149, 6)]);
        assert!(goes(&mut f, 1, one_more, true, &mut now, 30_000_000).is_empty());
        for _ in 0..100 {
            f.heard(node(1), mac(), now);
            f.data(node(1), now);
            assert_eq!(f.next(&[6, 44], now), None);
            now += 20_000;
        }
    }

    #[test]
    fn a_peer_that_stays_on_6_keeps_the_radio_on_6() {
        let (mut f, mut now) = (Follow::new(6), 0);
        for on in [16, 5, 1] {
            let says = sequence(&[(6, on)]);
            assert!(goes(&mut f, 1, says, true, &mut now, 60_000_000).is_empty());
        }
        // Beside a Mac that would rather have it on 149 too.
        for _ in 0..1_000 {
            for (n, says) in [(1, mac()), (2, sequence(&[(6, 16)]))] {
                f.heard(node(n), says, now);
                f.data(node(n), now);
            }
            assert_eq!(f.next(&ALL, now), None);
            now += 20_000;
        }
    }

    #[test]
    fn a_node_that_changes_all_the_time_moves_it_seldom() {
        let (mut f, mut now, mut moves) = (Follow::new(6), 0, 0);
        for n in 0..600 {
            let on = if n % 2 == 0 { 149 } else { 6 };
            let says = sequence(&[(on, 16)]);
            moves += goes(&mut f, 1, says, true, &mut now, 1_000_000).len();
        }
        assert!((3..=60).contains(&moves), "{moves} in 10 minutes");
    }

    #[test]
    fn strangers_fill_no_memory_and_push_no_busy_node_out() {
        let mut f = Follow::new(6);
        f.heard(node(1), mac(), 0);
        for _ in 0..MANY {
            f.data(node(1), 0);
        }
        for n in 0..10_000_u32 {
            let [_, _, a, b] = n.to_be_bytes();
            f.heard(Address([6, 0, 0, 0, a, b]), mac(), 1);
        }
        assert_eq!(f.nodes.len(), MOST);
        assert_eq!(f.slots(149, 2), Some(7));
    }
}
