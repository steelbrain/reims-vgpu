//! The arbiter's containers, each bounded: a queue ([`Fifo`]), the packets waiting for an end
//! ([`Packets`]) and a map ([`Table`]). Each is made with its capacity, which its owner states
//! with the capacity's source where it makes one; a push or a new key past the capacity is
//! refused ([`Full`]) and leaves the container as it was, so no end's input grows one further.

use std::collections::{BTreeMap, VecDeque};

/// A container was full: what was pushed into it was not kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Full;

/// A first-in, first-out queue of at most a fixed number of items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fifo<T> {
    items: VecDeque<T>,
    capacity: usize,
}

impl<T> Fifo<T> {
    /// An empty queue of at most `capacity` items.
    pub fn new(capacity: usize) -> Fifo<T> {
        Fifo {
            items: VecDeque::new(),
            capacity,
        }
    }

    /// Adds `item` at the back, or refuses it when the queue holds its capacity.
    pub fn push(&mut self, item: T) -> Result<(), Full> {
        if self.items.len() >= self.capacity {
            return Err(Full);
        }
        self.items.push_back(item);
        Ok(())
    }

    /// Takes the item at the front.
    pub fn pop(&mut self) -> Option<T> {
        self.items.pop_front()
    }

    /// The item at the front.
    pub fn front(&self) -> Option<&T> {
        self.items.front()
    }

    /// How many items it holds.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The most items it holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Drops every item.
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Keeps only the items `keep` says yes to, in their order.
    pub fn retain(&mut self, keep: impl FnMut(&T) -> bool) {
        self.items.retain(keep);
    }

    /// The items, front first.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.items.iter()
    }
}

/// The packets waiting for one end, oldest first, at most a fixed number of bytes in all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packets {
    packets: VecDeque<Vec<u8>>,
    bytes: usize,
    capacity: usize,
}

impl Packets {
    /// No packets, and room for `capacity` bytes of them.
    pub fn new(capacity: usize) -> Packets {
        Packets {
            packets: VecDeque::new(),
            bytes: 0,
            capacity,
        }
    }

    /// Adds `packet` at the back, or refuses it whole when its bytes do not fit.
    pub fn push(&mut self, packet: Vec<u8>) -> Result<(), Full> {
        let bytes = self.bytes.saturating_add(packet.len());
        if bytes > self.capacity {
            return Err(Full);
        }
        self.bytes = bytes;
        self.packets.push_back(packet);
        Ok(())
    }

    /// Takes the oldest packet.
    pub fn pop(&mut self) -> Option<Vec<u8>> {
        let packet = self.packets.pop_front()?;
        self.bytes = self.bytes.saturating_sub(packet.len());
        Some(packet)
    }

    /// How many bytes wait.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// How many packets wait.
    pub fn len(&self) -> usize {
        self.packets.len()
    }

    /// Whether none waits.
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    /// The most bytes it holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Drops every packet.
    pub fn clear(&mut self) {
        self.packets.clear();
        self.bytes = 0;
    }
}

/// A map of at most a fixed number of entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table<K: Ord, V> {
    map: BTreeMap<K, V>,
    capacity: usize,
}

impl<K: Ord, V> Table<K, V> {
    /// An empty map of at most `capacity` entries.
    pub fn new(capacity: usize) -> Table<K, V> {
        Table {
            map: BTreeMap::new(),
            capacity,
        }
    }

    /// Sets `key`'s value, giving back the value it had. A key it already holds always takes
    /// its new value; a new key is refused when the map holds its capacity.
    pub fn insert(&mut self, key: K, value: V) -> Result<Option<V>, Full> {
        if !self.map.contains_key(&key) && self.map.len() >= self.capacity {
            return Err(Full);
        }
        Ok(self.map.insert(key, value))
    }

    /// `key`'s value.
    pub fn get(&self, key: &K) -> Option<&V> {
        self.map.get(key)
    }

    /// `key`'s value, to change.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.map.get_mut(key)
    }

    /// Takes `key` out, with its value.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.map.remove(key)
    }

    /// Whether it holds `key`.
    pub fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    /// How many entries it holds.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// The most entries it holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Its entries, by key.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.map.iter()
    }

    /// Its entries, by key, each value to change.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&K, &mut V)> {
        self.map.iter_mut()
    }

    /// Keeps only the entries `keep` says yes to.
    pub fn retain(&mut self, keep: impl FnMut(&K, &mut V) -> bool) {
        self.map.retain(keep);
    }

    /// Drops every entry.
    pub fn clear(&mut self) {
        self.map.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::{Fifo, Full, Packets, Table};

    /// A queue filled to its capacity refuses the next item and keeps what it held.
    #[test]
    fn fifo_past_capacity_refuses() {
        let mut q = Fifo::new(2);
        assert_eq!(q.push(1), Ok(()));
        assert_eq!(q.push(2), Ok(()));
        assert_eq!(q.push(3), Err(Full));
        assert_eq!(q.len(), 2);
        assert_eq!(q.pop(), Some(1));
        assert_eq!(q.push(4), Ok(()));
        assert_eq!(q.pop(), Some(2));
        assert_eq!(q.pop(), Some(4));
        assert_eq!(q.pop(), None);
    }

    /// Packets past the byte capacity are refused whole; a packet that fits exactly is kept.
    #[test]
    fn packets_past_capacity_are_refused_whole() {
        let mut p = Packets::new(10);
        assert_eq!(p.push(vec![0; 6]), Ok(()));
        assert_eq!(p.push(vec![0; 5]), Err(Full));
        assert_eq!(p.push(vec![0; 4]), Ok(()));
        assert_eq!(p.bytes(), 10);
        assert_eq!(p.push(vec![0]), Err(Full));
        assert_eq!(p.pop().map(|v| v.len()), Some(6));
        assert_eq!(p.bytes(), 4);
        assert_eq!(p.len(), 1);
    }

    /// A map filled to its capacity refuses a new key but still takes a new value for a key it
    /// holds.
    #[test]
    fn table_past_capacity_refuses_new_keys() {
        let mut t = Table::new(2);
        assert_eq!(t.insert(1, 'a'), Ok(None));
        assert_eq!(t.insert(2, 'b'), Ok(None));
        assert_eq!(t.insert(3, 'c'), Err(Full));
        assert_eq!(t.insert(2, 'd'), Ok(Some('b')));
        assert_eq!(t.len(), 2);
        assert_eq!(t.remove(&1), Some('a'));
        assert_eq!(t.insert(3, 'c'), Ok(None));
    }
}
