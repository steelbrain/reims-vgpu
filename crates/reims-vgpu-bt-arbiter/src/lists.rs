//! The filter accept list and the resolving list: R has one of each, and the arbiter keeps
//! which stacks hold each entry (volume 4, part E, 7.8.14 to 7.8.17 and 7.8.38 to 7.8.41).
//!
//! An entry both stacks add is one entry on R, held by both, and goes from R when the last
//! holder removes it; a stack's Clear removes from R only the entries it alone holds. Each stack
//! is told R's real sizes, so a merged list that is full refuses the next entry with Memory
//! Capacity Exceeded, as R does. A resolving entry the second stack adds with other keys than
//! the first's keeps the first's: R takes one entry for a peer (7.8.38), so that peer's
//! addresses resolve with the keys the first stack gave (a divergence the arbiter counts).
//!
//! Each list holds at most R's own size for it, R's answer at the arbiter's init (one octet,
//! so at most 255).

use crate::arbiter::Stack;
use crate::bounded::Table;
use crate::hci::{self, u8_at};

/// Memory Capacity Exceeded.
pub const FULL: u8 = 0x07;

/// The most entries a list of R's has: R answers its size in one octet (7.8.14, 7.8.41).
pub const MAX_LIST: usize = 255;

/// An entry's key: its address type and address.
pub type Key = (u8, [u8; 6]);

/// The stacks that hold an entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Holders {
    /// Whether the host holds it.
    pub host: bool,
    /// Whether the guest holds it.
    pub guest: bool,
}

impl Holders {
    /// Whether `stack` holds it.
    pub fn has(self, stack: Stack) -> bool {
        match stack {
            Stack::Host => self.host,
            Stack::Guest => self.guest,
        }
    }

    /// `stack` holds it, or no longer does.
    fn set(&mut self, stack: Stack, on: bool) {
        match stack {
            Stack::Host => self.host = on,
            Stack::Guest => self.guest = on,
        }
    }

    /// Whether no stack holds it.
    fn none(self) -> bool {
        !self.host && !self.guest
    }
}

/// An entry: who holds it, and for a resolving entry its peer's and local IRKs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The stacks that hold it.
    pub holders: Holders,
    /// The peer IRK and the local IRK, as the first holder gave them; zero for the accept
    /// list's.
    pub irks: [u8; 32],
}

/// What becomes of a stack's write to a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Write {
    /// The stack is answered with this status; R is untouched.
    Answer(u8),
    /// The stack's command goes to R, whose answer is the stack's.
    Send,
    /// R removes these entries, the stack's alone, one by one; then the stack is answered: its
    /// Clear where the other stack holds entries too.
    Clear(Vec<Key>),
}

/// One of R's lists, by entry.
#[derive(Clone, Debug)]
pub struct List {
    resolving: bool,
    entries: Table<Key, Entry>,
}

/// A list command's key: the address type and address its parameters start with.
pub fn key(params: &[u8]) -> Key {
    let mut a = [0u8; 6];
    for (i, b) in a.iter_mut().enumerate() {
        *b = u8_at(params, i.saturating_add(1));
    }
    (u8_at(params, 0), a)
}

/// LE Add Device To Resolving List's IRKs: the peer's and the local one, after the key.
pub fn irks(params: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8_at(params, i.saturating_add(7));
    }
    out
}

impl List {
    /// The filter accept list (`resolving` false) or the resolving list, of R's `size`.
    pub fn new(resolving: bool, size: u8) -> List {
        List {
            resolving,
            entries: Table::new(usize::from(size)),
        }
    }

    /// `stack` adds the entry `key` (with `irks`, for the resolving list). The bool says the
    /// entry was the other stack's already with other keys, which it keeps.
    pub fn add(&mut self, stack: Stack, key: Key, irks: [u8; 32]) -> (Write, bool) {
        if let Some(e) = self.entries.get_mut(&key) {
            if e.holders.has(stack) {
                // A second add of one entry: the accept list takes it again with success
                // (7.8.16); the resolving list refuses it (7.8.38).
                let status = if self.resolving {
                    hci::INVALID_PARAMETERS
                } else {
                    hci::SUCCESS
                };
                return (Write::Answer(status), false);
            }
            e.holders.set(stack, true);
            let differs = self.resolving && e.irks != irks;
            return (Write::Answer(hci::SUCCESS), differs);
        }
        let mut holders = Holders::default();
        holders.set(stack, true);
        let entry = Entry { holders, irks };
        if self.entries.insert(key, entry).is_err() {
            return (Write::Answer(FULL), false);
        }
        (Write::Send, false)
    }

    /// R refused `stack`'s add of `key`: the stack no longer holds it.
    pub fn refused(&mut self, stack: Stack, key: Key) {
        self.drop_holder(stack, key);
    }

    /// `stack` removes the entry `key`.
    pub fn remove(&mut self, stack: Stack, key: Key) -> Write {
        let Some(e) = self.entries.get(&key) else {
            return Write::Answer(self.absent());
        };
        if !e.holders.has(stack) {
            return Write::Answer(self.absent());
        }
        let shared = e.holders.has(other(stack));
        self.drop_holder(stack, key);
        if shared {
            Write::Answer(hci::SUCCESS)
        } else {
            Write::Send
        }
    }

    /// `stack` clears its list: R clears its own where it holds nothing else, else removes the
    /// stack's entries one by one.
    pub fn clear(&mut self, stack: Stack) -> Write {
        let mine: Vec<Key> = self
            .entries
            .iter()
            .filter(|(_, e)| e.holders.has(stack))
            .map(|(k, _)| *k)
            .collect();
        if mine.is_empty() {
            return Write::Answer(hci::SUCCESS);
        }
        let mut alone = Vec::new();
        for k in mine {
            let shared = self
                .entries
                .get(&k)
                .is_some_and(|e| e.holders.has(other(stack)));
            self.drop_holder(stack, k);
            if !shared {
                alone.push(k);
            }
        }
        if self.entries.is_empty() {
            Write::Send
        } else if alone.is_empty() {
            Write::Answer(hci::SUCCESS)
        } else {
            Write::Clear(alone)
        }
    }

    /// The answer to removing an entry the stack does not hold: success from the accept list,
    /// Unknown Connection Identifier from the resolving list (7.8.39).
    fn absent(&self) -> u8 {
        if self.resolving {
            hci::UNKNOWN_CONNECTION
        } else {
            hci::SUCCESS
        }
    }

    /// `stack` no longer holds `key`; an entry no stack holds goes.
    fn drop_holder(&mut self, stack: Stack, key: Key) {
        let gone = match self.entries.get_mut(&key) {
            Some(e) => {
                e.holders.set(stack, false);
                e.holders.none()
            }
            None => false,
        };
        if gone {
            self.entries.remove(&key);
        }
    }

    /// Whether `stack` holds the entry for an advertiser of address type `kind` (an identity's
    /// type, 0x02 or 0x03, as its public or random one) and `address`.
    pub fn holds(&self, stack: Stack, kind: u8, address: [u8; 6]) -> bool {
        let kind = if kind == 0xff { kind } else { kind & 0x01 };
        self.entries
            .get(&(kind, address))
            .is_some_and(|e| e.holders.has(stack))
    }

    /// Whether `stack` holds any entry.
    pub fn any(&self, stack: Stack) -> bool {
        self.entries.iter().any(|(_, e)| e.holders.has(stack))
    }

    /// How many entries `stack` holds.
    pub fn held_by(&self, stack: Stack) -> usize {
        self.entries
            .iter()
            .filter(|(_, e)| e.holders.has(stack))
            .count()
    }

    /// The entry `key`.
    pub fn get(&self, key: &Key) -> Option<&Entry> {
        self.entries.get(key)
    }

    /// How many entries R has.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether R has none.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The most entries: R's size.
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }
}

/// The other stack.
pub fn other(stack: Stack) -> Stack {
    match stack {
        Stack::Host => Stack::Guest,
        Stack::Guest => Stack::Host,
    }
}

#[cfg(test)]
mod tests;
