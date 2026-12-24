//! A node with no macOS behind it: it elects, and writes its own frames, as a guest's macOS would.
//! The tests' other side, and a guest's peer where no Apple device is near.

use crate::bytes::Address;
use crate::clock::ROUND;
use crate::election::{Election, Word};
use crate::element;
use crate::end::{End, Event};
use crate::frame::{self, FULL, PERIODIC};
use crate::sequence::{Sequence, Slots};
use crate::template::Served;

/// How often a node sends its periodic frame, in TU, as recent iPhones do (owly's captures).
const PERIOD: u32 = 110;
/// How far into a slot its longer frame goes out, in microseconds: the slot's middle, where nodes
/// with some error in their time hear it too (the paper, section 7.4).
const MIDDLE: u32 = 32_768;
/// How long a node listens before it means to be the master (the paper, section 6.1).
const LISTENS: u64 = 2_000_000;

/// The node.
#[derive(Clone, Debug)]
pub struct Station {
    /// Its radio's end of the link.
    pub end: End,
    name: String,
    election: Election,
    /// Its metric once it has listened, and since when it is on the link.
    metric: u32,
    since: u64,
    /// The word its frames carry.
    said: Option<Word>,
}

impl Station {
    /// A node at `address` called `name`, which means to be the master with `metric`.
    pub fn new(address: Address, name: &str, metric: u32, served: Served, now: u64) -> Station {
        Station {
            end: End::new(address, served, now),
            name: name.chars().filter(char::is_ascii).take(63).collect(),
            election: Election::new(address),
            metric,
            since: now,
            said: None,
        }
    }

    /// Its word in the election now.
    pub fn word(&self, now: u64) -> Word {
        self.election.word(now)
    }

    /// Takes its end's events, answers the link's own, and gives the packets that came for it.
    pub fn turn(&mut self, now: u64) -> Vec<(Address, Vec<u8>)> {
        let mut packets = Vec::new();
        while let Some(event) = self.end.next_event(now) {
            match event {
                Event::Action { from, body, .. } => {
                    if let Ok(a) = frame::action(self.end.address(), from, &body)
                        && let Some(word) = Word::read(&a.elements)
                    {
                        self.election.heard(from, word, now);
                    }
                }
                Event::Packet { from, packet, .. } => packets.push((from, packet)),
                Event::Clock(_) | Event::Sent(..) => {}
            }
        }
        if now.saturating_sub(self.since) >= LISTENS {
            self.election.metric = self.metric;
        }
        let word = self.election.word(now);
        if self.said.as_ref() != Some(&word) {
            self.say(&word, now);
            self.said = Some(word);
        }
        packets
    }

    /// Follows the election's word and writes it into the node's frames.
    fn say(&mut self, word: &Word, now: u64) {
        let me = self.end.address();
        self.end.follow(word.way.first().copied().unwrap_or(me));
        let served = self.end.time(now).served;
        let mut elements = Vec::new();
        word.add(&mut elements, self.election.metric, self.election.counter);
        let mut sequence = Sequence::one(served.channel, served.slots).bytes();
        sequence.extend([0; 3]);
        element::add(&mut elements, element::SEQUENCE, &sequence);
        element::add(&mut elements, element::SERVICES, &[0; 9]);
        // Its own address, and nothing about another connection.
        let mut path = vec![0x04, 0x00];
        path.extend(me.0);
        element::add(&mut elements, element::DATA_PATH, &path);
        // Version 3.4 of the link, on a Mac.
        element::add(&mut elements, element::VERSION, &[0x34, 1]);
        // The frames are well formed and fit, so neither is refused.
        let _ = self.end.periodic(PERIODIC, &elements, PERIOD, now);
        let mut name = vec![3, u8::try_from(self.name.len()).unwrap_or(0)];
        name.extend(self.name.as_bytes());
        name.extend([0xc0, 0x0c]); // `local`, as the link shortens it
        element::add(&mut elements, element::NAME, &name);
        let _ = self.end.repeated(FULL, &elements, MIDDLE, Slots::ALL);
    }

    /// How long two nodes near each other need to agree on a master, at most.
    pub const AGREED: u64 = LISTENS + 3 * ROUND;
}

#[cfg(test)]
mod tests;
