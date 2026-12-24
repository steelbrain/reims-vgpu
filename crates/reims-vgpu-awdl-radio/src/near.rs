//! The nodes heard of late, each of which gets a group's data as a copy of its own: some cards
//! send no data for a group, and a copy for one node is acknowledged, and sent again where it
//! isn't.

use reims_vgpu_awdl::Address;

/// The most nodes that get copies of one frame.
pub const MOST: usize = 8;
/// The most of those that are chosen because the guest wrote to them, as others are to find it too.
const WRITTEN: usize = 4;
/// How long after that, in microseconds, the guest has something to do with a node.
const TALKS: u64 = 60_000_000;
/// The most nodes kept.
const KEPT: usize = 64;
/// How long after it was last heard a node counts as near, in microseconds. Each says something
/// several times a second.
const LATELY: u64 = 5_000_000;

struct Node {
    address: Address,
    signal: i8,
    heard: u64,
    /// When the guest last wrote to it alone.
    written: Option<u64>,
    /// When it last got a copy.
    copied: Option<u64>,
}

/// The nodes.
#[derive(Default)]
pub struct Near(Vec<Node>);

impl Near {
    /// A frame of the link's came from `address` at `now`, with a signal in dBm where the card
    /// says one.
    pub fn heard(&mut self, address: Address, signal: Option<i8>, now: u64) {
        if !address.is_one_node() {
            return;
        }
        let signal = signal.unwrap_or(i8::MIN);
        if let Some(n) = self.0.iter_mut().find(|n| n.address == address) {
            (n.signal, n.heard) = (signal, now);
            return;
        }
        if self.0.len() >= KEPT {
            let nodes = self.0.iter().enumerate();
            if let Some((oldest, _)) = nodes.min_by_key(|(_, n)| n.heard) {
                self.0.swap_remove(oldest);
            }
        }
        self.0.push(Node {
            address,
            signal,
            heard: now,
            written: None,
            copied: None,
        });
    }

    fn at(&mut self, address: Address) -> Option<&mut Node> {
        self.0.iter_mut().find(|n| n.address == address)
    }

    /// The guest writes to the node at `address` alone.
    pub fn written(&mut self, address: Address, now: u64) {
        if let Some(node) = self.at(address) {
            node.written = Some(now);
        }
    }

    /// The node at `address` gets a copy.
    pub fn copied(&mut self, address: Address, now: u64) {
        if let Some(node) = self.at(address) {
            node.copied = Some(now);
        }
    }

    /// Those near at `now`, in the order in which [`MOST`] of them get copies: a few that the
    /// guest writes to, and then the ones that have waited for the longest, the louder first.
    /// Where more are near than get one, each has its turn.
    pub fn now(&mut self, now: u64) -> Vec<Address> {
        self.0.retain(|n| now.saturating_sub(n.heard) < LATELY);
        self.0
            .sort_by_key(|n| (n.copied, std::cmp::Reverse(n.signal)));
        let talks = |n: &&Node| n.written.is_some_and(|w| now.saturating_sub(w) < TALKS);
        let first: Vec<_> = (self.0.iter().filter(talks))
            .take(WRITTEN)
            .map(|n| n.address)
            .collect();
        let others = self.0.iter().map(|n| n.address);
        let others: Vec<_> = others.filter(|a| !first.contains(a)).collect();
        [first, others].concat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(n: u8) -> Address {
        Address([2, 0, 0, 0, 0, n])
    }

    #[test]
    fn those_heard_lately_get_copies_and_the_louder_first() {
        let mut near = Near::default();
        assert_eq!(near.now(0), []);
        near.heard(node(1), Some(-70), 0);
        near.heard(node(2), Some(-40), 1);
        near.heard(node(3), None, 2);
        near.heard(Address::ALL, Some(-10), 2);
        assert_eq!(near.now(3), [node(2), node(1), node(3)]);
        near.heard(node(1), Some(-30), 4);
        assert_eq!(near.now(4), [node(1), node(2), node(3)]);
        assert_eq!(near.now(LATELY + 1), [node(1), node(3)]);
        for n in 10..200 {
            near.heard(node(n), Some(-50), LATELY + u64::from(n));
        }
        assert_eq!(near.0.len(), KEPT);
    }

    #[test]
    fn in_a_crowd_each_node_has_its_turn_and_those_the_guest_writes_to_have_each() {
        let mut near = Near::default();
        for n in 0..40 {
            near.heard(node(n), Some(-30 - n.cast_signed()), 0);
        }
        near.written(node(39), 0);
        // When each had its last copy, and the longest any was without.
        let (mut last, mut longest) = ([0; 40], 0);
        for now in 1..=100 {
            let copies: Vec<_> = near.now(now).into_iter().take(MOST).collect();
            assert_eq!(copies.len(), MOST);
            for address in copies {
                near.copied(address, now);
                last[usize::from(address.0[5])] = now;
            }
            assert_eq!(last[39], now);
            longest = longest.max(now - last.iter().min().unwrap());
        }
        // Seven others with each frame, of 39.
        assert_eq!(longest, 6 - 1);
        // One that the guest writes to all of still leaves the others some.
        for n in 0..40 {
            near.written(node(n), 101);
        }
        let quiet = near.now(101).into_iter().take(MOST);
        assert_eq!(quiet.collect::<std::collections::BTreeSet<_>>().len(), MOST);
    }
}
