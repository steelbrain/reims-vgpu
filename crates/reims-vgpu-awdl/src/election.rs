//! Who a group's master is, for a node with no macOS behind it.
//!
//! The node with the highest metric is the master, and each other node follows the neighbour that
//! offers the best way to it. Every node says the way it takes, so none follows a node that
//! follows it, and a master that left is given up at once by all who had it from each other (the
//! paper, section 6.1). Between equal metrics the higher counter wins, then the higher address,
//! which is ours: no source says what Apple's nodes do then.

use std::collections::BTreeMap;

use crate::bytes::{Address, Reader};
use crate::element::{self, Element};
use crate::peers::MOST;

/// The metric a node starts with, below any that a master has (the paper, section 6.1).
pub const FIRST_METRIC: u32 = 60;
/// How long a node's word counts once it is silent: 96 windows (the paper, section 6.1).
pub const SILENT: u64 = 96 * crate::clock::WINDOW;
/// The longest way to a master that a node takes.
const LONGEST_WAY: usize = 10;

/// What a node's frames say of the election in its older form, [`element::ELECTION_1`], whose
/// numbers a guest's macOS leaves to its card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Standing {
    /// The node whose time this one follows: itself where it is a master.
    pub master: Address,
    /// The master at the end of the way.
    pub top: Address,
    /// That one's metric.
    pub top_metric: u32,
    /// The node's own.
    pub metric: u32,
    /// The election's number.
    pub number: u16,
    /// How many nodes there are on the way to the top one, with it.
    pub far: u8,
    /// The element's flags.
    pub flags: u8,
}

/// The bytes of [`element::ELECTION_1`]'s value.
pub const STANDING: usize = 21;

impl Standing {
    /// A node that is its own master, and has just come.
    pub fn alone(me: Address) -> Standing {
        Standing {
            master: me,
            top: me,
            top_metric: FIRST_METRIC,
            metric: FIRST_METRIC,
            number: 0,
            far: 0,
            flags: 0,
        }
    }

    /// The value of the element.
    pub fn bytes(&self) -> [u8; STANDING] {
        let [n0, n1] = self.number.to_le_bytes();
        let [a0, a1, a2, a3, a4, a5] = self.top.0;
        let [t0, t1, t2, t3] = self.top_metric.to_le_bytes();
        let [m0, m1, m2, m3] = self.metric.to_le_bytes();
        [
            self.flags, n0, n1, self.far, 0, a0, a1, a2, a3, a4, a5, t0, t1, t2, t3, m0, m1, m2,
            m3, 0, 0,
        ]
    }
}

/// What a node says of the election: its master, and the way there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    /// The master, as it has it.
    pub master: Address,
    /// The master's metric.
    pub metric: u32,
    /// The master's counter.
    pub counter: u32,
    /// The nodes on the way from the sender to its master, the master last. None for a master.
    pub way: Vec<Address>,
}

impl Word {
    /// The word in a frame's elements.
    pub fn read(elements: &[Element<'_>]) -> Option<Word> {
        let mut r = Reader::new(element::first(elements, element::ELECTION_2)?.value);
        let master = r.address()?;
        r.address()?; // the node it follows
        let counter = r.le32()?;
        r.le32()?; // how far the master is
        let metric = r.le32()?;
        let tree = element::first(elements, element::TREE).map_or(&[][..], |e| e.value);
        let (way, _) = tree.as_chunks();
        let way = way.iter().copied().map(Address);
        let way = way.take(LONGEST_WAY.saturating_add(1)).collect();
        Some(Word {
            master,
            metric,
            counter,
            way,
        })
    }

    /// The older form of this word of `me`, whose own metric is this.
    pub fn standing(&self, me: Address, own_metric: u32) -> Standing {
        Standing {
            master: self.way.first().copied().unwrap_or(me),
            top: self.master,
            top_metric: self.metric,
            metric: own_metric,
            number: 0,
            far: u8::try_from(self.way.len()).unwrap_or(u8::MAX),
            flags: 0,
        }
    }

    /// Adds this word of a node, whose own metric and counter are these, to a frame's elements: in
    /// the election's newer form, and with the way. The older form is the end's to write.
    pub fn add(&self, elements: &mut Vec<u8>, own_metric: u32, own_counter: u32) {
        let far = u8::try_from(self.way.len()).unwrap_or(u8::MAX);
        let mut second = Vec::with_capacity(40);
        second.extend(self.master.0);
        second.extend(self.way.first().unwrap_or(&self.master).0);
        for n in [
            self.counter,
            u32::from(far),
            self.metric,
            own_metric,
            0,
            0,
            own_counter,
        ] {
            second.extend(n.to_le_bytes());
        }
        element::add(elements, element::ELECTION_2, &second);
        let way: Vec<u8> = self.way.iter().flat_map(|a| a.0).collect();
        element::add(elements, element::TREE, &way);
    }
}

/// The election as one node sees it.
#[derive(Clone, Debug)]
pub struct Election {
    me: Address,
    /// This node's own metric.
    pub metric: u32,
    /// This node's own counter.
    pub counter: u32,
    words: BTreeMap<Address, (Word, u64)>,
}

impl Election {
    /// A node that has heard no other.
    pub fn new(me: Address) -> Election {
        Election {
            me,
            metric: FIRST_METRIC,
            counter: 0,
            words: BTreeMap::new(),
        }
    }

    /// Takes another node's word.
    pub fn heard(&mut self, from: Address, word: Word, now: u64) {
        self.words
            .retain(|_, (_, at)| now.saturating_sub(*at) < SILENT);
        if self.words.contains_key(&from) || self.words.len() < MOST {
            self.words.insert(from, (word, now));
        }
    }

    /// This node's own word now: itself as the master, or another and the way there, whose first
    /// node is the one it follows.
    pub fn word(&self, now: u64) -> Word {
        let mine = (self.metric, self.counter, self.me);
        let best = self
            .words
            .iter()
            .filter(|(_, (w, at))| {
                now.saturating_sub(*at) < SILENT
                    && w.way.len() < LONGEST_WAY
                    && !w.way.contains(&self.me)
                    && (w.metric, w.counter, w.master) > mine
            })
            .max_by_key(|(from, (w, _))| {
                let near = std::cmp::Reverse(w.way.len());
                (w.metric, w.counter, w.master, near, **from)
            });
        match best {
            Some((from, (w, _))) => {
                let mut way = vec![*from];
                way.extend(&w.way);
                Word { way, ..w.clone() }
            }
            None => Word {
                master: self.me,
                metric: self.metric,
                counter: self.counter,
                way: Vec::new(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(n: u8) -> Address {
        Address([2, 0, 0, 0, 0, n])
    }

    /// Nodes 1 to `metrics.len()` with these metrics, each hearing those `links` pair it with, for
    /// `rounds` rounds from `now` on. Those in `off` say nothing.
    fn run(
        e: &mut [Election],
        links: &[(usize, usize)],
        off: &[usize],
        now: &mut u64,
        rounds: u32,
    ) {
        for _ in 0..rounds {
            *now += 110 * 1024;
            let words: Vec<_> = e.iter().map(|e| e.word(*now)).collect();
            for &(a, b) in links {
                for (from, to) in [(a, b), (b, a)] {
                    if !off.contains(&from) && !off.contains(&to) {
                        let me = e[from].me;
                        e[to].heard(me, words[from].clone(), *now);
                    }
                }
            }
        }
    }

    fn nodes(metrics: &[u32]) -> Vec<Election> {
        let numbered = (1..).zip(metrics);
        numbered
            .map(|(n, metric)| Election {
                metric: *metric,
                ..Election::new(node(n))
            })
            .collect()
    }

    #[test]
    fn a_word_reads_back_from_its_elements() {
        let word = Word {
            master: node(9),
            metric: 520,
            counter: 7,
            way: vec![node(3), node(9)],
        };
        let mut b = Vec::new();
        word.add(&mut b, 60, 1);
        let e = element::walk(&b).unwrap();
        let lens: Vec<_> = e.iter().map(|e| e.value.len()).collect();
        assert_eq!(lens, [40, 12], "as long as an iPhone's");
        assert_eq!(Word::read(&e).as_ref(), Some(&word));
        let old = word.standing(node(1), 60);
        assert_eq!((old.master, old.top, old.far), (node(3), node(9), 2));
    }

    #[test]
    fn the_highest_metric_wins_and_all_find_a_way_to_it() {
        // 1 - 2 - 3 - 4, the best at one end.
        let mut e = nodes(&[60, 505, 510, 536]);
        let mut now = 0;
        run(&mut e, &[(0, 1), (1, 2), (2, 3)], &[], &mut now, 5);
        for (n, far) in [(0, 3), (1, 2), (2, 1), (3, 0)] {
            let w = e[n].word(now);
            assert_eq!((w.master, w.way.len()), (node(4), far));
        }
        assert_eq!(e[0].word(now).way[0], node(2), "it follows its neighbour");
    }

    #[test]
    fn a_master_that_left_is_forgotten_by_all_and_the_next_best_takes_over() {
        let mut e = nodes(&[60, 505, 510, 536]);
        let links = [(0, 1), (1, 2), (0, 2), (2, 3)];
        let mut now = 0;
        run(&mut e, &links, &[], &mut now, 5);
        assert_eq!(e[0].word(now).master, node(4));
        run(&mut e, &links, &[3], &mut now, 40);
        for left in &e[..3] {
            assert_eq!(left.word(now).master, node(3), "{:?}", left.me);
        }
    }

    #[test]
    fn a_node_alone_is_its_own_master() {
        let w = Election::new(node(1)).word(5);
        assert_eq!((w.master, w.way), (node(1), vec![]));
    }

    #[test]
    fn the_words_kept_are_bounded() {
        let mut e = Election::new(node(1));
        for n in 0..=255 {
            e.heard(node(n), Election::new(node(n)).word(0), 0);
        }
        assert_eq!(e.words.len(), MOST);
    }
}
