//! Which channel a radio that is on one at a time is best on: the one where the nodes its guest
//! exchanges data with are most.
//!
//! Every node visits channel 6, but one that has a second meeting channel, or an access point on
//! another channel, may be there in few slots: a Mac in 5 of 16, and in 149 in 7, or in 1 and 2
//! (measured on one). A radio that stays on 6 has as few for a file. So it starts where it meets
//! everyone, moves while there is much to carry or an offer waits for its answer, and goes back once
//! neither is so. It doesn't come by channel 6 in between: each visit stops the transfer for as long
//! as it lasts, so a node that is on channel 6 alone finds it after the transfer, and after an offer
//! that nobody answers a minute later.
//!
//! All this is for a radio that has other channels to go to. Beside a connection of the host's on 6 or
//! 149 ([`MET`]) the link starts on that one and stays, so the card serves one channel and a file takes
//! as long as the node's slots there have it take.
//!
//! In some countries nodes meet on 44 and never on 149 (published: 44 in slots 0, 1, 9 and 10, and 6 in
//! 8). Which they are nobody has written down, and a link that stays on 149 can't hear it there. So one
//! that has heard no node there after a moment looks on 6, once: a node that names 149 brings it back,
//! and so does nobody at all. Beside one that doesn't, it goes on as beside a connection elsewhere.
//!
//! Best of all is the channel of the host's own connection ([`Follow::own`]), where a node names
//! it, as it does where both use one access point: the card has no other channel to serve then, so
//! a slot there is worth two elsewhere, and a phone that sends or takes a file goes to its access
//! point's channel for 15 of 16 slots where the other one is there.
//!
//! A session, as macOS has for AirPlay, is planned by both sides from the same moment on, for the
//! channels of their two networks and for 149, before the first packet of it (measured: 24 ms apart).
//! It alone has no slot on channel 6, where every other plan of macOS's has at least one, so a radio
//! that stays there hears nothing more of the other. The guest's own plan says it
//! ([`Follow::plans`]): the radio goes at once where that is most, and comes back as it ends.
//! Where the guest's process says no plan, it goes where a node that its guest just exchanged a
//! frame with is in every slot, as in a session with no network on either side.
//!
//! A Mac follows in part: with 6 as the channel both are on, 4 of its slots are there that go to
//! 149 or its access point's channel once this radio says that one (by all four plans that one said
//! in 1,574 frames, and by its code). So each move shows how many slots of a node come along, and
//! the host's own channel is worth those too. No other is: a radio leaves a channel only for one that
//! a node is on more by what it says itself. A Mac that said for a moment that it is on 149 in 2
//! slots and on 6 in 1 did come along to 6, but to 5 slots, and was on 149 in 7 to 11 before and
//! after (measured).
//!
//! A node may be in no slot of the radio's channel any more while there is something to carry, and
//! then neither hears the other's packets. The radio goes after it even where it still rests from
//! its last move ([`AFTER`]). It learns of it only from a node that comes by this channel, as a Mac
//! does, which is on several. Two cards that are on one channel each don't hear each other while they
//! are apart. For them it counts that they aren't parted: after it went home the radio goes by nothing
//! that a node said before.

use std::collections::BTreeMap;

use crate::bytes::Address;
use crate::peers::MOST;
use crate::sequence::{SLOTS, Sequence, Slots};

/// The channel every node visits, but in a session.
const MEETS: u8 = 6;
/// The channels where a link beside the host's own connection meets the others without leaving it:
/// every plan that a Mac was heard to say has slots on both (measured). None had one on 44, where
/// nodes may meet too: a link that stayed there met only those with an access point there.
pub const MET: [u8; 2] = [MEETS, SECOND];
/// The second meeting channel, but in the countries where that is 44.
const SECOND: u8 = 149;
/// How long a link beside a connection on [`SECOND`] waits there for a first node, in microseconds: one
/// that is there says so some nine times a second.
const HEARS: u64 = 3_000_000;
/// And how long it looks for one on [`MEETS`] then: a node that is on another channel for the rest comes
/// by once a second, and may have been told of the guest a moment later than the guest of it.
const LOOKS: u64 = 20_000_000;
/// How many data frames within [`WHILE`] to or from a node are a transfer. What finds a device and
/// agrees with it is less.
const MANY: u32 = 16;
/// The time they are counted in, in microseconds.
const WHILE: u64 = 1_000_000;
/// How long a node counts as exchanging data after that, in microseconds: a pause between two
/// files is shorter, and a radio that is back is found again.
const BUSY: u64 = 5_000_000;
/// An offer is some 80 data frames in a second, and then the person thinks. All that goes meanwhile
/// is a frame each way every second or two, by which the two keep their connections (measured between
/// two macOS 26 guests). The radio waits for the answer where it is, so the file starts at once, for
/// as long as they do that and at most this long, in microseconds: whoever answers has done it by
/// then, and other nodes may look for it on [`MEETS`].
const ANSWERS: u64 = 60_000_000;
/// More data frames than this are no offer but a file, with which nothing is left to wait for.
const OFFER: u32 = 400;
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
/// A node with data that is in no slot of the radio's channel any more gets and gives nothing for as
/// long as the radio rests, so the radio goes after it before. It does so once in this long, in
/// microseconds, so that a node that changes all the time still moves it seldom.
const AFTER: u64 = 20_000_000;
/// Two radios that go by this rule and are apart would both go, and swap places. So the one with the
/// higher address lets the other go first and stays this long, in microseconds: a round.
const LETS: u64 = 1_048_576;
/// How many slots of a node come along with this radio at most, and how long after a move they are
/// counted, in microseconds.
const ALONG: u32 = 4;
const SETTLES: u64 = 2_000_000;

/// One node.
#[derive(Clone, Debug)]
struct Node {
    sequence: Sequence,
    /// How many of its slots came along at the last move.
    along: u32,
    /// The last move: to which channel, in how many slots it was there before, and when.
    moved: Option<(u8, u32, u64)>,
    heard: u64,
    /// The data frames since a moment.
    data: (u32, u64),
    /// Until when it counts as exchanging data, how many frames that were so far, and when they were
    /// last as many as a transfer's.
    busy: u64,
    frames: u32,
    many: u64,
    /// The same by any frame between the two, where it is on one channel alone.
    met: u64,
    /// Its channels are what it said before this radio went home, as nothing was to carry. It may
    /// have gone home too since.
    old: bool,
}

impl Node {
    /// In how many slots it is on `channel`.
    fn on(&self, channel: u8) -> u32 {
        self.sequence.on(channel).count()
    }

    /// Whether the radio goes by it at `now`: a transfer is under way, or it began a session on one
    /// channel.
    fn counts(&self, now: u64) -> bool {
        self.busy > now || self.met > now && !self.old && self.sequence.whole()
    }
}

/// Whether nodes meet on [`SECOND`], for a link that starts there beside the host's connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Second {
    /// Not known yet, since this moment, where the radio has begun.
    Waits(Option<u64>),
    /// It looks on [`MEETS`] since then.
    Looks(u64),
    /// They do, or nobody is near.
    Meets,
    /// They don't.
    Not,
}

/// The nodes near, and the channel the radio is on.
#[derive(Clone, Debug)]
pub struct Follow {
    /// This radio's address, the highest where it isn't told.
    me: Address,
    home: u8,
    /// The host's connection's channel.
    own: Option<u8>,
    channel: u8,
    nodes: BTreeMap<Address, Node>,
    /// The guest's own plan while that is a session's.
    session: Option<Sequence>,
    /// The channel that is better, and since when.
    better: Option<(u8, u64)>,
    /// When it may move again, and how often it moved from home.
    rests: u64,
    moves: u32,
    /// When it may go after a node before it has rested.
    after: u64,
    second: Second,
}

impl Follow {
    /// For a radio that starts on `home`, where it meets every node.
    pub fn new(home: u8) -> Follow {
        Follow {
            me: Address([u8::MAX; 6]),
            home,
            own: None,
            channel: home,
            nodes: BTreeMap::new(),
            session: None,
            better: None,
            rests: 0,
            moves: 0,
            after: 0,
            second: Second::Waits(None),
        }
    }

    /// This radio's address is `me`.
    pub fn is(&mut self, me: Address) {
        self.me = me;
    }

    /// For the same guest's radio that starts again on `home`.
    #[must_use]
    pub fn again(&self, home: u8) -> Follow {
        Follow {
            me: self.me,
            session: self.session,
            ..Follow::new(home)
        }
    }

    /// For the same guest's radio that is back on `home` after a moment on no channel, as the host joined
    /// a network. It knows the nodes still, and goes on at once to the channel it was on where that is
    /// best.
    #[must_use]
    pub fn back(&self, home: u8) -> Follow {
        Follow {
            home,
            channel: home,
            better: (self.channel != home).then_some((self.channel, 0)),
            rests: 0,
            moves: 0,
            ..self.clone()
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

    /// The channel of the host's own connection.
    #[cfg(test)]
    pub fn is_own(&self) -> Option<u8> {
        self.own
    }

    /// The guest itself plans to be on the channels of `sequence` from now on.
    pub fn plans(&mut self, sequence: Sequence) {
        self.session = (sequence.on(MEETS).none() && !sequence.empty()).then_some(sequence);
    }

    /// The channels of the session that the guest plans now.
    pub fn session(&self) -> Option<[u8; SLOTS]> {
        self.session.map(|s| s.channels())
    }

    /// The node at `from` said at `now` that it is on the channels of `sequence`.
    pub fn heard(&mut self, from: Address, sequence: Sequence, now: u64) {
        if let Some(node) = self.nodes.get_mut(&from) {
            (node.sequence, node.heard, node.old) = (sequence, now, false);
            if let Some((channel, before, at)) = node.moved
                && now.saturating_sub(at) >= SETTLES
            {
                let after = sequence.on(channel).count();
                node.along = after.saturating_sub(before).min(ALONG);
                node.moved = None;
            }
            return;
        }
        if self.nodes.len() >= MOST {
            let age = |n: &Node| (n.busy.max(n.met), n.heard);
            let oldest = self.nodes.iter().min_by_key(|(_, n)| age(n));
            let Some(oldest) = oldest.map(|(a, _)| *a) else {
                return;
            };
            self.nodes.remove(&oldest);
        }
        let node = Node {
            sequence,
            along: 0,
            moved: None,
            heard: now,
            data: (0, now),
            busy: 0,
            frames: 0,
            many: 0,
            met: 0,
            old: false,
        };
        self.nodes.insert(from, node);
    }

    /// A frame for one went to, or came from, the node at `with`.
    pub fn met(&mut self, with: Address, now: u64) {
        if let Some(node) = self.nodes.get_mut(&with) {
            node.met = now.saturating_add(BUSY);
        }
    }

    /// That frame was data.
    pub fn data(&mut self, with: Address, now: u64) {
        let Some(node) = self.nodes.get_mut(&with) else {
            return;
        };
        let (count, since) = &mut node.data;
        if now.saturating_sub(*since) >= WHILE {
            (*count, *since) = (0, now);
        }
        *count = count.saturating_add(1);
        if node.busy <= now {
            node.frames = 0;
        }
        node.frames = node.frames.saturating_add(1);
        if *count >= MANY {
            (node.busy, node.many) = (now.saturating_add(BUSY), now);
        } else if node.busy > now && node.frames <= OFFER && now.saturating_sub(node.many) < ANSWERS
        {
            node.busy = now.saturating_add(BUSY);
        }
    }

    /// The channels, by slot, of the node that exchanges data and is on `channel` least.
    pub fn plan(&self, channel: u8, now: u64) -> Option<[u8; SLOTS]> {
        let busy = self.nodes.values().filter(|n| n.counts(now));
        let least = busy.min_by_key(|n| n.on(channel))?;
        Some(least.sequence.channels())
    }

    /// In how many slots of a round the node that exchanges data and is on `channel` least is
    /// there. None where no node does. In a session those are the guest's own, as both sides plan it
    /// alike.
    pub fn slots(&self, channel: u8, now: u64) -> Option<u32> {
        if let Some(session) = &self.session {
            return Some(session.on(channel).count());
        }
        let busy = self.nodes.values().filter(|n| n.counts(now));
        busy.map(|n| n.on(channel)).min()
    }

    /// The same once the radio is on `channel`. To the host's own come the slots along that came at
    /// the last move, but where the node isn't there by itself.
    fn slots_then(&self, channel: u8, now: u64) -> Option<u32> {
        if self.session.is_some() {
            return self.slots(channel, now);
        }
        let busy = self.nodes.values().filter(|n| n.counts(now));
        let then = |n: &Node| {
            let there = n.on(channel);
            if channel == self.channel || Some(channel) != self.own || there == 0 {
                return there;
            }
            there.saturating_add(n.along.min(n.on(self.channel)))
        };
        busy.map(then).min()
    }

    /// What `channel` is worth, in halves of a slot: a card whose connection is elsewhere has half
    /// of its time for it.
    fn worth(&self, channel: u8, now: u64) -> Option<u32> {
        let whole = self.own.is_none_or(|own| own == channel);
        let of = |slots: u32| slots.saturating_mul(if whole { 2 } else { 1 });
        self.slots_then(channel, now).map(of)
    }

    /// What an earlier link found beside the same connection of the host's: whether nodes meet on 149.
    pub fn knows(&mut self, meets: bool) {
        self.second = if meets { Second::Meets } else { Second::Not };
    }

    /// The same, for a link after this one. One look is all that a connection pays for it, so one that
    /// was cut short counts as one that heard nobody.
    pub fn found(&self) -> Option<bool> {
        match self.second {
            Second::Waits(_) => None,
            Second::Looks(_) | Second::Meets => Some(true),
            Second::Not => Some(false),
        }
    }

    /// The channel for a link that started on [`SECOND`] beside the host's connection there. None where
    /// it goes by the nodes' data as any other.
    fn second(&mut self, may: &[u8], now: u64) -> Option<u8> {
        if self.own != Some(SECOND) || self.home != SECOND && self.second != Second::Not {
            return None;
        }
        let names = |n: &Node| !n.sequence.on(SECOND).none();
        if self.nodes.values().any(names) {
            (self.home, self.second) = (SECOND, Second::Meets);
        }
        match self.second {
            Second::Waits(None) => self.second = Second::Waits(Some(now)),
            Second::Waits(Some(since)) => {
                if now.saturating_sub(since) >= HEARS && may.contains(&MEETS) {
                    return Some(MEETS);
                }
            }
            Second::Looks(_) if !self.nodes.is_empty() => self.second = Second::Not,
            Second::Looks(since) if now.saturating_sub(since) < LOOKS => return Some(MEETS),
            Second::Looks(_) => self.second = Second::Meets,
            Second::Meets | Second::Not => {}
        }
        if self.second == Second::Not {
            if self.home == SECOND {
                (self.home, self.rests, self.moves) = (MEETS, now, 0);
            }
            return None;
        }
        Some(SECOND)
    }

    /// The channel to move to at `now`, of those in `may`, which are the ones the radio may send
    /// on. None where it stays.
    pub fn next(&mut self, may: &[u8], now: u64) -> Option<u8> {
        if let Some(channel) = self.second(may, now) {
            return (channel != self.channel && may.contains(&channel)).then_some(channel);
        }
        let Some(here) = self.worth(self.channel, now) else {
            self.better = None;
            if self.channel == self.home {
                self.moves = 0;
                return None;
            }
            return may.contains(&self.home).then_some(self.home);
        };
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
        // One that is there alone is in no slot here, and isn't between two plans.
        let whole = self.slots(best, now) == Some(Slots::ALL.count());
        // Nor is a session that is in no slot here, and nothing of it comes until the radio goes.
        let silent = self.session.is_some_and(|s| s.on(self.channel).none());
        let holds = if whole || silent { 0 } else { HOLDS };
        let better_for = now.saturating_sub(since);
        if now >= self.rests || silent {
            return (better_for >= holds).then_some(best);
        }
        let lets = if self.goes_first(now) { 0 } else { LETS };
        let after = here == 0 && now >= self.after && better_for >= holds.max(lets);
        after.then_some(best)
    }

    /// Whether this radio is the one to go where it and a node with data are apart: its address is
    /// lower than that of each such node.
    fn goes_first(&self, now: u64) -> bool {
        let busy = self.nodes.iter().filter(|(_, n)| n.counts(now));
        let mut gone = busy.filter(|(_, n)| n.on(self.channel) == 0);
        gone.all(|(address, _)| self.me.0 < address.0)
    }

    /// The radio is on `channel` since `now`.
    pub fn moved(&mut self, channel: u8, now: u64) {
        if now < self.rests && self.slots(self.channel, now) == Some(0) {
            self.after = now.saturating_add(AFTER);
        }
        for node in self.nodes.values_mut().filter(|n| n.counts(now)) {
            node.moved = Some((channel, node.on(channel), now));
        }
        (self.channel, self.better) = (channel, None);
        if let Second::Waits(_) = self.second
            && self.home == SECOND
            && channel == MEETS
        {
            self.second = Second::Looks(now);
        }
        // It came back as nothing was to carry, so the next file finds it ready to move.
        if channel == self.home && self.slots(channel, now).is_none() {
            (self.rests, self.moves) = (now, 0);
            self.nodes.values_mut().for_each(|n| n.old = true);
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
    const S: u64 = 1_000_000;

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
    fn it_waits_for_the_answer_to_an_offer_where_it_is_and_comes_back_where_none_comes() {
        // `frames` in a second, then one each way every two seconds for `keeps`: how long the radio is
        // on 149.
        let stays = |frames: u32, keeps: u64| {
            let (mut f, mut gone, mut back) = (Follow::new(6), None, None);
            for now in (S..150 * S).step_by(10_000) {
                f.heard(node(1), mac(), now);
                let since = now - S;
                if since < S && since / 10_000 < 80 {
                    (0..frames / 80).for_each(|_| f.data(node(1), now));
                } else if since < keeps && since % (2 * S) < 20_000 {
                    f.data(node(1), now);
                }
                if let Some(channel) = f.next(&ALL, now) {
                    f.moved(channel, now);
                    if channel == 149 {
                        assert_eq!(gone.replace(now), None, "it goes once");
                    } else {
                        assert_eq!((channel, back.replace(now)), (6, None));
                    }
                }
            }
            (back.unwrap() - gone.unwrap()) / S
        };
        assert!(
            (29..=34).contains(&stays(80, 30 * S)),
            "answered, or taken back"
        );
        assert!((59..=66).contains(&stays(80, 149 * S)), "nobody answers");
        assert!(stays(80, 0) <= 6, "nobody is there any more");
        assert!(stays(800, 149 * S) <= 6, "a file, and it is over");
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

    /// A Mac whose access point is on 157 while a file goes, by where the other side is.
    fn follows(on: u8) -> Sequence {
        match on {
            149 => sequence(&[(6, 1), (149, 11), (157, 4)]),
            157 => sequence(&[(6, 1), (149, 7), (157, 8)]),
            _ => mac(),
        }
    }

    /// Where nodes meet on 44, a host connected there has a card with one channel to serve within a
    /// second of a file's or an offer's begin, for as long as that lasts.
    #[test]
    fn beside_a_connection_on_44_it_is_there_within_a_second_where_nodes_meet_there() {
        for plan in [sequence(&[(44, 11), (6, 5)]), sequence(&[(44, 9), (6, 7)])] {
            let (mut f, may) = (Follow::new(6), [44, 6, 149]);
            f.own(Some(44));
            let mut moves = Vec::new();
            for now in (0..60_000_000).step_by(20_000) {
                f.heard(node(1), plan, now);
                f.data(node(1), now);
                if let Some(channel) = f.next(&may, now) {
                    moves.push((channel, now));
                    f.moved(channel, now);
                }
            }
            assert!(matches!(moves[..], [(44, at)] if at < S), "{moves:?}");
        }
    }

    /// A link that started on 149 beside a connection there, for two minutes, with what each node says
    /// of itself that it hears: a node's plan, and from when on it is there. Its moves, and where it
    /// ends.
    fn beside_149(
        mut f: Follow,
        nodes: &[(Sequence, u64)],
        data: bool,
    ) -> (Vec<(u8, u64)>, Follow) {
        f.own(Some(149));
        let mut moves = Vec::new();
        for now in (0..120 * S).step_by(100_000) {
            for (n, (plan, from)) in (1..).zip(nodes) {
                if now >= *from && !plan.on(f.channel()).none() {
                    f.heard(node(n), *plan, now);
                    (0..if data { MANY } else { 0 }).for_each(|_| f.data(node(n), now));
                }
            }
            if let Some(channel) = f.next(&[149, 6, 44], now) {
                moves.push((channel, now / S));
                f.moved(channel, now);
            }
        }
        (moves, f)
    }

    #[test]
    fn beside_a_connection_on_149_it_stays_where_a_node_is_heard_there() {
        for data in [false, true] {
            let (moves, f) = beside_149(Follow::new(149), &[(mac(), S)], data);
            assert_eq!((moves, f.found()), (vec![], Some(true)));
            // One that is on 6 more, too: the card has one channel to serve here.
            let most_on_6 = sequence(&[(6, 14), (149, 2)]);
            let (moves, _) = beside_149(Follow::new(149), &[(most_on_6, 0)], data);
            assert_eq!(moves, []);
        }
    }

    #[test]
    fn beside_a_connection_on_149_it_looks_on_6_once_where_nobody_is_heard() {
        let (moves, f) = beside_149(Follow::new(149), &[], false);
        assert_eq!((moves, f.found()), (vec![(6, 3), (149, 23)], Some(true)));
        // Nor does the next link beside the same connection, though the one before was cut short.
        let mut next = Follow::new(149);
        next.knows(f.found().unwrap());
        assert_eq!(beside_149(next, &[], false).0, []);
        // A guest that takes no move has nowhere to look.
        let mut f = Follow::new(149);
        f.own(Some(149));
        assert!((0..60).all(|n| f.next(&[], n * S).is_none()));
    }

    #[test]
    fn beside_a_connection_on_149_a_node_that_names_it_brings_the_link_back_there() {
        // It comes as the link looks on 6, and is on 149 too.
        let (moves, f) = beside_149(Follow::new(149), &[(mac(), 10 * S)], false);
        assert_eq!((moves, f.found()), (vec![(6, 3), (149, 10)], Some(true)));
    }

    /// The plan that macOS has where the second meeting channel is 44 (published).
    #[test]
    fn beside_a_connection_on_149_nodes_that_meet_on_44_are_found() {
        let there = sequence(&[(44, 4), (6, 1)]);
        let (moves, f) = beside_149(Follow::new(149), &[(there, 0)], false);
        assert_eq!((moves, f.found()), (vec![(6, 3)], Some(false)));
        // With a file it goes where they are, and the next link beside the same connection knows it.
        let mut next = Follow::new(149);
        next.knows(false);
        let (moves, _) = beside_149(next, &[(there, 0)], true);
        assert_eq!(moves.iter().map(|m| m.0).collect::<Vec<_>>(), [6, 44]);
        assert!(moves[1].1 <= 2, "{moves:?}");
        // One of the others' country among them is on 149: the card has one channel to serve then.
        let both = [(there, 0), (mac(), 30 * S)];
        let (moves, f) = beside_149(Follow::new(149), &both, false);
        assert_eq!((moves, f.found()), (vec![(6, 3), (149, 30)], Some(true)));
    }

    #[test]
    fn it_goes_on_to_the_host_s_own_channel_where_a_mac_s_slots_come_along() {
        let run = |own: Option<u8>, says: fn(u8) -> Sequence| {
            let (mut f, mut moves) = (Follow::new(6), Vec::new());
            f.own(own);
            for n in 0..2_500 {
                let now = n * 20_000;
                // As the file begins it is on its access point's channel in no slot yet.
                let first = sequence(&[(6, 2), (149, 4)]);
                let says = if n < 60 { first } else { says(f.channel()) };
                f.heard(node(1), says, now);
                f.data(node(1), now);
                let may: &[u8] = if own.is_some() {
                    &[157, 6, 44, 149]
                } else {
                    &ALL
                };
                if let Some(channel) = f.next(may, now) {
                    moves.push(channel);
                    f.moved(channel, now);
                }
            }
            moves
        };
        assert_eq!(run(Some(157), follows), [149, 157]);
        assert_eq!(run(None, follows), [149]);
        // One that doesn't: it is on 149 more, and stays in 4 on the other.
        let stays = |_| sequence(&[(6, 1), (149, 11), (157, 4)]);
        assert_eq!(run(Some(157), stays), [149, 157, 149], "it tries once");
    }

    #[test]
    fn it_goes_at_once_where_a_session_on_one_channel_begins_and_comes_back() {
        let (mut f, mut now) = (Follow::new(6), S);
        let few = sequence(&[(6, 2), (149, 2)]);
        let whole = sequence(&[(149, 16)]);
        // A stranger's session is not this radio's.
        f.heard(node(2), whole, now);
        f.heard(node(1), few, now);
        f.met(node(1), now);
        assert_eq!(f.next(&ALL, now), None);
        // One frame of the two, and no data yet.
        now += 100_000;
        f.heard(node(1), whole, now);
        assert_eq!(f.next(&[6, 44], now), None, "the link may not be there");
        assert_eq!(f.next(&ALL, now), Some(149));
        f.moved(149, now);
        for _ in 0..30 {
            now += S;
            f.heard(node(1), whole, now);
            assert_eq!(f.next(&ALL, now), None);
            f.met(node(1), now);
        }
        // The session is over: back at once by a plan that has no slot there, and by silence.
        let mut over = f.clone();
        over.heard(node(1), sequence(&[(6, 16)]), now);
        over.met(node(1), now);
        assert_eq!(over.next(&ALL, now), Some(6));
        f.heard(node(1), few, now);
        assert_eq!(f.next(&ALL, now), Some(6));
        // Beside a file with a node that is on 6 alone it stays.
        let mut f = Follow::new(6);
        f.heard(node(1), whole, now);
        f.heard(node(2), sequence(&[(6, 16)]), now);
        f.met(node(1), now);
        (0..MANY).for_each(|_| f.data(node(2), now));
        assert_eq!(f.next(&ALL, now), None);
    }

    #[test]
    fn it_goes_at_once_where_its_own_guest_plans_a_session_and_comes_back() {
        let twice = |half: [u8; 8]| Sequence::over(std::array::from_fn(|slot| half[slot % 8]));
        let idle = twice([6, 0, 149, 0, 0, 0, 0, 0]);
        let first = |own: Option<u8>, plan: Sequence| {
            let (mut f, may) = (Follow::new(6), [own.unwrap_or(6), 6, 44, 149]);
            f.own(own);
            f.plans(idle);
            assert_eq!(f.next(&may, S), None);
            f.plans(plan);
            let to = f.next(&may, S);
            if let Some(to) = to {
                f.moved(to, S);
                assert_eq!(f.next(&may, 60 * S), None, "nothing said of the other yet");
            }
            to
        };
        // Both on 157, on two networks, on none, and in the 2.4 GHz band.
        let on_157 = twice([157, 157, 149, 149, 157, 157, 157, 157]);
        assert_eq!(first(Some(157), on_157), Some(157));
        let two = twice([149, 149, 149, 149, 36, 36, 157, 157]);
        assert_eq!(
            [157, 36].map(|c| first(Some(c), two)),
            [Some(157), Some(36)]
        );
        assert_eq!(first(None, twice([149; 8])), Some(149));
        assert_eq!(
            first(Some(6), twice([149, 149, 149, 149, 6, 6, 6, 6])),
            None
        );

        // Right after another move, and beside a file with a node that is on 6 alone: nothing of the
        // session comes until it goes.
        let may = [157, 6, 44, 149];
        let mut f = Follow::new(6);
        f.own(Some(157));
        f.heard(node(2), sequence(&[(6, 16)]), S);
        (0..MANY).for_each(|_| f.data(node(2), S));
        f.moved(6, S);
        assert!(f.rests > S);
        assert_eq!(f.next(&may, S), None);
        f.plans(on_157);
        assert_eq!(f.next(&may, S), Some(157));
        f.moved(157, S);
        // The card tried again on another channel is the same guest's.
        assert_eq!(f.again(6).next(&may, S), Some(157));
        f.plans(idle);
        f.plans(on_157);
        assert_eq!(f.next(&may, 2 * S), None);
        // It ends, and a guest that is on no channel for a moment has none.
        for over in [idle, twice([0; 8])] {
            let mut f = f.clone();
            f.plans(over);
            assert_eq!(f.next(&may, 10 * S), Some(6));
        }
    }

    #[test]
    fn it_stays_where_a_mac_has_more_of_its_few_slots() {
        // Slots came along to 149. Then the Mac is hardly there for a while, and less so on 6.
        let (mut f, mut now) = (Follow::new(6), 0);
        let first = sequence(&[(6, 2), (149, 4)]);
        let moves = goes(&mut f, 1, first, true, &mut now, 1_000_000);
        assert!(matches!(moves[..], [(_, 149)]), "{moves:?}");
        assert!(goes(&mut f, 1, follows(149), true, &mut now, 20_000_000).is_empty());
        assert_eq!(f.nodes[&node(1)].along, ALONG);
        let few = sequence(&[(6, 1), (149, 2)]);
        assert!(goes(&mut f, 1, few, true, &mut now, 60_000_000).is_empty());
        // Where it says itself that it is on another more, the radio goes there.
        let other = sequence(&[(6, 5), (149, 2)]);
        let moves = goes(&mut f, 1, other, true, &mut now, 5_000_000);
        assert!(matches!(moves[..], [(_, 6)]), "{moves:?}");
    }

    #[test]
    fn a_plan_is_that_of_the_node_that_is_here_least_while_a_file_goes() {
        let mut follow = Follow::new(149);
        for (n, plan) in [(1, mac()), (2, sequence(&[(149, 3), (6, 1)]))] {
            follow.heard(node(n), plan, 0);
        }
        assert_eq!(follow.plan(149, 0), None);
        for n in 1..=2 {
            (0..MANY).for_each(|_| follow.data(node(n), 0));
        }
        let mut plan = [0; SLOTS];
        plan[..4].copy_from_slice(&[149, 149, 149, 6]);
        assert_eq!(follow.plan(149, 1), Some(plan));
        assert_eq!(follow.plan(149, BUSY), None);
    }

    #[test]
    fn it_is_back_at_once_where_a_file_went_as_the_host_joined_a_network() {
        let mut follow = Follow::new(6);
        follow.heard(node(1), mac(), 0);
        (0..MANY).for_each(|_| follow.data(node(1), 0));
        follow.moved(149, 0);
        let back = follow.back(6);
        assert_eq!((back.home(), back.channel()), (6, 6));
        assert_eq!(back.clone().next(&ALL, S), Some(149));
        assert_eq!(follow.back(149).next(&ALL, S), None, "it is there");
        // Not where the file is over, nor where the radio may not be there now.
        assert_eq!(back.clone().next(&ALL, BUSY), None);
        assert_eq!(back.clone().next(&[6, 44], S), None);
        // A new one doesn't know the node yet.
        assert_eq!(follow.again(6).next(&ALL, S), None);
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
    fn a_long_transfer_is_not_stopped_by_a_visit_to_channel_6() {
        let (mut f, mut now) = (Follow::new(6), 0);
        let moves = goes(&mut f, 1, mac(), true, &mut now, 300_000_000);
        assert!(matches!(moves[..], [(_, 149)]), "{moves:?}");
        let moves = goes(&mut f, 1, mac(), false, &mut now, 10_000_000);
        assert!(matches!(moves[..], [(_, 6)]), "back after it, {moves:?}");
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

    /// Two radios that go by this rule, on the channels `on`, after so many moves each while both had
    /// data. Each hears where the other is and has a frame for it every second. Gives, by the tenth of
    /// a second, whether they were on one channel.
    fn two(on: [u8; 2], moves: u32) -> Vec<bool> {
        let mut both = [1, 2].map(|n| {
            let mut f = Follow::new(6);
            f.is(node(n));
            f
        });
        let whole = |c: u8| Sequence::one(c, Slots::ALL);
        for (n, f) in both.iter_mut().enumerate() {
            let other = node(2 - u8::try_from(n).unwrap());
            f.heard(other, whole(on[n]), S);
            (0..MANY).for_each(|_| f.data(other, S));
            (0..moves).for_each(|_| f.moved(on[n], S));
            assert_eq!(f.channel(), on[n]);
        }
        let mut together = Vec::new();
        for tenth in 0..400 {
            let now = S + tenth * S / 10;
            let on = both.each_ref().map(Follow::channel);
            together.push(on[0] == on[1]);
            for (n, f) in both.iter_mut().enumerate() {
                let other = node(2 - u8::try_from(n).unwrap());
                f.heard(other, whole(on[1 - n]), now);
                if tenth % 10 == 0 {
                    f.data(other, now);
                }
                if let Some(channel) = f.next(&ALL, now) {
                    f.moved(channel, now);
                }
            }
        }
        together
    }

    #[test]
    fn it_goes_after_a_node_with_data_that_left_its_channel_and_two_don_t_swap_places() {
        // One radio, that moved often, and a node that is on 6 alone all at once.
        let (mut f, mut now) = (Follow::new(6), S);
        f.heard(node(1), Sequence::one(149, Slots::ALL), now);
        (0..MANY).for_each(|_| f.data(node(1), now));
        (0..3).for_each(|_| f.moved(149, now));
        assert!(f.rests > now + 15 * S);
        // It is seldom here, and the radio rests.
        let few = sequence(&[(6, 14), (149, 2)]);
        assert!(goes(&mut f, 1, few, true, &mut now, 3 * S).is_empty());
        let moves = goes(&mut f, 1, sequence(&[(6, 16)]), true, &mut now, 5 * S);
        assert!(
            matches!(moves[..], [(at, 6)] if at <= LETS + S / 10),
            "{moves:?}"
        );
        // Two of them, whichever is where.
        for on in [[6, 149], [149, 6]] {
            for moves in 1..5 {
                let together = two(on, moves);
                let met = together.iter().position(|t| *t).unwrap();
                assert!(met <= 25, "{on:?} after {moves} moves: {met} tenths");
                assert!(together[met..].iter().all(|t| *t), "{on:?}, {moves}");
            }
        }
    }

    #[test]
    fn a_question_right_after_it_went_home_doesn_t_take_it_back_where_the_other_was() {
        let mut f = Follow::new(6);
        let now = 6 * S;
        f.heard(node(1), Sequence::one(149, Slots::ALL), now);
        f.moved(149, 0);
        assert_eq!(f.next(&ALL, now), Some(6), "nothing is to carry");
        f.moved(6, now);
        f.met(node(1), now);
        f.data(node(1), now);
        assert_eq!(f.next(&ALL, now + 10_000), None);
        // The other says that it is there still.
        f.heard(node(1), Sequence::one(149, Slots::ALL), now + S);
        assert_eq!(f.next(&ALL, now + S), Some(149));
    }

    #[test]
    fn two_on_one_channel_each_that_go_home_as_a_question_comes_are_not_parted() {
        // They hear each other on one channel alone, and were on 149 for what is over now: the last
        // frame of it was the second's, 10 ms after the first's.
        let whole = |c: u8| Sequence::one(c, Slots::ALL);
        let mut both = [Follow::new(6), Follow::new(6)];
        for (f, (me, last)) in both.iter_mut().zip([(1, 0), (2, 10_000)]) {
            let other = node(3 - me);
            f.is(node(me));
            f.heard(other, whole(149), 0);
            (0..MANY).for_each(|_| f.data(other, last));
            f.moved(149, last);
        }
        // The first asks as it is home, and again after 0.8 s and twice as long each time.
        let (mut asked, mut answered) = (Vec::new(), None);
        for now in (BUSY - S..BUSY + 40 * S).step_by(5_000) {
            for n in 0..2 {
                let other = node(2 - u8::try_from(n).unwrap());
                let on = both[1 - n].channel();
                if both[n].channel() == on {
                    both[n].heard(other, whole(on), now);
                }
                if let Some(channel) = both[n].next(&ALL, now) {
                    both[n].moved(channel, now);
                }
            }
            let since = now.saturating_sub(BUSY + 5_000);
            let next = 800_000 * ((1 << asked.len()) - 1);
            if now > BUSY && answered.is_none() && since >= next {
                asked.push(since);
                both[0].met(node(2), now);
                both[0].data(node(2), now);
                let together = both[0].channel() == both[1].channel();
                answered = together.then_some(since);
            }
        }
        assert!(
            answered.is_some_and(|at| at <= S),
            "{answered:?}, asked at {asked:?}"
        );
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
