//! The nodes heard, and when each is on this radio's channel: what is for a node waits until it
//! is there.
//!
//! Who a guest talks to is its macOS's to decide. This table only times what the guest sends, and
//! keeps out data from nodes that never sent the link's own frames.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::bytes::Address;
use crate::clock::{Clock, Stay, Timers};
use crate::element::{self, Element};
use crate::frame::MOST_JOINED;
use crate::sequence::{Sequence, Slots};

/// The most nodes kept, more than a room of Apple devices awake at once. A new one past them is
/// let in only where an old one has been silent for [`SILENT`].
pub const MOST: usize = 64;
/// How long a node is kept with nothing heard from it, in microseconds (owly's specification,
/// AWDL-17).
pub const SILENT: u64 = 5_000_000;

/// One node.
#[derive(Clone, Debug)]
struct Peer {
    /// Its time, by its own frames: a node of another group has windows of its own.
    clock: Clock,
    /// The channels it says it is on.
    sequence: Option<Sequence>,
    /// The slots it is on this radio's channel in.
    here: Slots,
    /// When it was last heard.
    heard: u64,
    /// The last action frame and the last data frame heard from it, which are numbered apart.
    said: Last,
    gave: Last,
}

impl Peer {
    /// How much longer the node is known without another frame from it.
    fn until_silent(&self, now: u64) -> u64 {
        SILENT.saturating_sub(now.saturating_sub(self.heard))
    }
}

/// The number of the last frame of a kind heard from a node, and what came under it. A node may join
/// several packets in one frame. A card then hands each on as a frame of its own, all under the one
/// number, and all as sent again where the whole was: which part each is, no listener is told
/// (Linux's `iwl_mvm_rx_mpdu_mq` and `mt76_rx_complete`). So a part is told from a copy by what is
/// in it.
#[derive(Clone, Debug, Default)]
struct Last {
    number: Option<u16>,
    /// A hash of each part, [`MOST_JOINED`] at most: anyone near can send such frames.
    parts: Vec<u64>,
}

/// What a frame, or a packet in one, is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The first under its number.
    First,
    /// One more under it: the how manieth.
    Another(usize),
    /// It came before.
    Copy,
}

impl Last {
    /// Takes what came under `number`, in a frame that says it was sent `again`.
    fn take(&mut self, number: u16, again: bool, part: &[u8]) -> Part {
        if self.number != Some(number) {
            self.number = Some(number);
            self.parts.clear();
        }
        let mut hash = DefaultHasher::new();
        part.hash(&mut hash);
        let part = hash.finish();
        if again && self.parts.contains(&part) {
            return Part::Copy;
        }
        if self.parts.len() < MOST_JOINED {
            self.parts.push(part);
        }
        match self.parts.len() {
            0 | 1 => Part::First,
            many => Part::Another(many),
        }
    }
}

/// The nodes heard.
#[derive(Clone, Debug)]
pub struct Peers {
    channel: u8,
    peers: BTreeMap<Address, Peer>,
}

impl Peers {
    /// No nodes yet, for a radio on `channel`.
    pub fn new(channel: u8) -> Peers {
        Peers {
            channel,
            peers: BTreeMap::new(),
        }
    }

    /// The radio is on `channel` from now on.
    pub fn serve(&mut self, channel: u8) {
        self.channel = channel;
        for peer in self.peers.values_mut() {
            peer.here = (peer.sequence).map_or(Slots::default(), |s| s.on(channel));
        }
    }

    /// Takes a node's action frame. False where there is no room for a new node.
    pub fn action(
        &mut self,
        from: Address,
        elements: &[Element<'_>],
        waited: u32,
        now: u64,
    ) -> bool {
        if !self.peers.contains_key(&from) {
            self.peers.retain(|_, p| p.until_silent(now) > 0);
            if self.peers.len() >= MOST {
                return false;
            }
        }
        let peer = self.peers.entry(from).or_insert(Peer {
            clock: Clock::new(now),
            sequence: None,
            here: Slots::default(),
            heard: now,
            said: Last::default(),
            gave: Last::default(),
        });
        peer.heard = now;
        let value = |kind| element::first(elements, kind).map(|e| e.value);
        if let Some(timers) = value(element::TIMERS).and_then(Timers::read) {
            peer.clock.follow(timers, waited, now);
        }
        if let Some(sequence) = value(element::SEQUENCE).and_then(Sequence::read) {
            peer.here = sequence.on(self.channel);
            peer.sequence = Some(sequence);
        }
        true
    }

    /// Takes a node's data frame. False where the node isn't known.
    pub fn data(&mut self, from: Address, now: u64) -> bool {
        match self.peers.get_mut(&from) {
            Some(peer) if peer.until_silent(now) > 0 => {
                peer.heard = now;
                true
            }
            _ => false,
        }
    }

    /// Whether a known node's action frame `number` came before, given that it says it was sent
    /// `again`. A copy of the frame before the last is not told, here or of data.
    pub fn twice(&mut self, from: Address, number: u16, again: bool, body: &[u8]) -> bool {
        let peer = self.peers.get_mut(&from);
        peer.is_some_and(|p| p.said.take(number, again, body) == Part::Copy)
    }

    /// What `packet` is among those of a known node's data frame `number`, given that it says it was
    /// sent `again`.
    pub fn part(&mut self, from: Address, number: u16, again: bool, packet: &[u8]) -> Part {
        let peer = self.peers.get_mut(&from);
        peer.map_or(Part::First, |p| p.gave.take(number, again, packet))
    }

    /// How long `to` has been on this radio's channel and stays there, by its own time. None
    /// where it isn't there now.
    pub fn here(&self, to: Address, now: u64) -> Option<Stay> {
        let peer = self.peers.get(&to)?;
        (peer.until_silent(now) > 0)
            .then(|| peer.clock.at(now).stay(peer.here))
            .flatten()
    }

    /// How long it is until a slot of `to`'s own time is `into` microseconds old, where that is
    /// known. For a group, wake at the first such slot or when a node falls silent, whichever
    /// comes first. Once the last node falls silent, the group no longer waits.
    pub fn until(&self, to: Address, into: u64, now: u64) -> Option<u64> {
        let known = |p: &&Peer| p.until_silent(now) > 0;
        let of = |p: &Peer| p.clock.at(now).until(into);
        if to.is_group() {
            let nodes = self.peers.values().filter(known);
            return nodes.map(|p| of(p).min(p.until_silent(now))).min();
        }
        self.peers.get(&to).filter(known).map(of)
    }

    /// As [`Peers::here`], of the node that is here longest from now on.
    pub fn any_here(&self, now: u64) -> Option<Stay> {
        self.longest_stay(now, 0, None)
    }

    /// The longest stay left among nodes past the opening guard. With no known node, use
    /// `alone`. A node away on another channel stays known until [`SILENT`] elapses.
    pub(crate) fn longest_stay(&self, now: u64, guard: u64, alone: Option<Stay>) -> Option<Stay> {
        let nodes = self.peers.values().filter(|p| p.until_silent(now) > 0);
        let mut known = nodes.peekable();
        if known.peek().is_none() {
            return alone;
        }
        known
            .filter_map(|p| p.clock.at(now).stay(p.here))
            .filter(|stay| stay.since >= guard)
            .max_by_key(|stay| stay.left)
    }

    /// How many entries the table holds, including silent nodes until the next insertion.
    pub fn len(&self) -> usize {
        self.peers.len()
    }

    /// Whether the table holds no entries.
    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{ROUND, SLOT};

    fn node(n: u8) -> Address {
        Address([2, 0, 0, 0, 0, n])
    }

    /// The elements of a node on channel 6 in `slots`, whose window 0 started at 0.
    fn elements(slots: Slots, now: u64) -> Vec<u8> {
        let sequence = Sequence::one(6, slots);
        let mut timers = Clock::timers(6, &sequence);
        Clock::new(0).write(now, 6, &mut timers);
        let mut b = Vec::new();
        element::add(&mut b, element::TIMERS, &timers);
        element::add(&mut b, element::SEQUENCE, &sequence.bytes());
        b
    }

    fn heard(peers: &mut Peers, from: Address, slots: Slots, now: u64) -> bool {
        peers.action(from, &element::walk(&elements(slots, now)).unwrap(), 0, now)
    }

    #[test]
    fn a_node_is_here_in_its_own_slots_alone() {
        let mut p = Peers::new(6);
        assert!(heard(&mut p, node(1), Slots(1 << 8), 100));
        for slot in 0..16 {
            let now = ROUND + slot * SLOT + SLOT / 2;
            assert_eq!(p.here(node(1), now).is_some(), slot == 8, "{slot}");
            assert_eq!(p.any_here(now).is_some(), slot == 8, "{slot}");
        }
        assert_eq!(p.here(node(2), 8 * SLOT), None);
        let mut other = Peers::new(44);
        heard(&mut other, node(1), Slots::ALL, 100);
        assert_eq!(other.here(node(1), 200), None, "it is on another channel");
    }

    #[test]
    fn a_node_is_here_by_its_last_word_once_the_radio_moved() {
        let mut p = Peers::new(6);
        assert!(heard(&mut p, node(1), Slots(1 << 8), 100));
        let at = |slot: u64| ROUND + slot * SLOT + SLOT / 2;
        p.serve(149);
        assert_eq!(p.here(node(1), at(8)), None);
        p.serve(6);
        assert!(p.here(node(1), at(8)).is_some() && p.here(node(1), at(7)).is_none());
    }

    #[test]
    fn a_silent_node_is_gone_and_data_keeps_one() {
        let mut p = Peers::new(6);
        heard(&mut p, node(1), Slots::ALL, 0);
        assert!(p.data(node(1), SILENT - 1));
        assert!(p.here(node(1), SILENT + 5).is_some());
        assert_eq!(p.here(node(1), 2 * SILENT), None);
        assert!(!p.data(node(1), 2 * SILENT));
        assert!(!p.data(node(2), 0), "data makes no node known");
    }

    #[test]
    fn a_full_table_lets_a_new_node_in_only_for_a_silent_one() {
        let mut p = Peers::new(6);
        for n in 0..64 {
            assert!(heard(&mut p, node(n), Slots::ALL, u64::from(n)));
        }
        assert!(!heard(&mut p, node(64), Slots::ALL, 100));
        assert_eq!(p.len(), MOST);
        assert!(heard(&mut p, node(64), Slots::ALL, SILENT + 10));
        assert!(p.here(node(63), SILENT + 10).is_some());
        assert_eq!(p.here(node(0), SILENT + 10), None);
    }

    #[test]
    fn a_frame_sent_again_counts_once() {
        let mut p = Peers::new(6);
        heard(&mut p, node(1), Slots::ALL, 0);
        assert!(!p.twice(node(1), 16, false, b"one"));
        assert_eq!(p.part(node(1), 0, false, b"data between"), Part::First);
        assert!(p.twice(node(1), 16, true, b"one"));
        assert!(
            !p.twice(node(1), 32, true, b"one"),
            "the first of them was missed"
        );
        assert!(p.twice(node(1), 32, true, b"one"));
    }

    #[test]
    fn what_is_kept_of_one_number_has_an_end() {
        let mut p = Peers::new(6);
        heard(&mut p, node(1), Slots::ALL, 0);
        let mut part = |n: usize| p.part(node(1), 16, true, &n.to_le_bytes());
        assert_eq!(part(0), Part::First);
        for n in 1..2 * MOST_JOINED {
            assert_eq!(part(n), Part::Another(MOST_JOINED.min(n + 1)));
        }
        assert_eq!(part(1), Part::Copy);
        assert_eq!(p.peers[&node(1)].gave.parts.len(), MOST_JOINED);
        assert_eq!(p.part(node(1), 32, false, b"one"), Part::First);
        assert_eq!(p.peers[&node(1)].gave.parts.len(), 1);
    }
}
