//! An archive's segments, decoded ahead of the thread that reads them.
//!
//! A segment is decrypted, checked and decompressed whole, about 2.2 ms for 1 MiB, and a restore
//! reads a system image of thousands of them mostly forward: the seal's reading spent 56 s of its
//! 68 s decoding on its one thread (measured 2026-12-23, macOS 27.3's IPSW, 25,041 segments, 13,620
//! of them distinct). So while a reader moves forward, a few threads decode the segments after its
//! own ([`Ahead::want`]), and it waits only for one still being decoded.
//!
//! The segments decoded ahead are among those kept ([`KEPT`]), so reading ahead holds no more
//! memory than the kept segments, and one more for each thread. A segment that cannot be decoded
//! ahead is forgotten: the read that needs it decodes it again and fails with its error, so an
//! error comes where it came with one thread, and a segment nothing reads fails nothing.

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

/// How many decoded segments are kept, the ones used last.
const KEPT: usize = 64;

/// How many segments after the one read are decoded ahead.
pub const AHEAD: usize = 16;

/// The most threads that decode ahead. The reader decodes too where none of them has begun the
/// segment it needs, and what is read is hashed on threads of its own.
const THREADS: usize = 4;

/// A segment, by its cluster and index in it.
pub type Key = (u32, u32);

/// A segment's bytes.
type Bytes = Arc<Vec<u8>>;

/// Decodes an archive's segments, on one thread at a time.
pub trait Decode: Send {
    /// The bytes of segment `key`, decoded and checked.
    fn decode(&mut self, key: Key) -> io::Result<Vec<u8>>;
}

/// Makes a decoder for a thread that decodes ahead; none ends the thread.
type Make = dyn Fn() -> Option<Box<dyn Decode>> + Send + Sync;

/// An archive's kept segments, and the threads that decode ahead, which end with it.
pub struct Ahead {
    shared: Arc<Shared>,
    make: Arc<Make>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    most: usize,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    /// The segments kept, the one used last at the end; no bytes for one being decoded.
    kept: VecDeque<(Key, Option<Bytes>)>,
    /// The segments to decode ahead that no thread has begun.
    wanted: VecDeque<Key>,
    closed: bool,
}

impl Ahead {
    /// Segments decoded ahead by decoders `make` makes, on as many threads as the host runs at
    /// once besides the reader's, at most [`THREADS`]. No thread starts before [`Ahead::want`].
    pub fn new(make: Arc<Make>) -> Ahead {
        let host = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        Ahead {
            shared: Arc::default(),
            make,
            threads: Mutex::default(),
            most: THREADS.min(host - 1),
        }
    }

    /// Segment `key`: kept, or being decoded and waited for, or decoded here by `own`.
    pub fn get(&self, key: Key, own: &mut dyn Decode) -> io::Result<Bytes> {
        let mut st = self.shared.lock();
        while let Some(at) = st.kept.iter().position(|(k, _)| *k == key) {
            if let Some((_, Some(d))) = st.kept.get(at) {
                let d = d.clone();
                let used = st.kept.remove(at);
                st.kept.extend(used);
                return Ok(d);
            }
            st = self.shared.wait(st);
        }
        st.wanted.retain(|k| *k != key);
        self.shared.fill(st, key, own)
    }

    /// Asks for `keys` to be decoded ahead, in their order, in place of those asked for before that
    /// no thread has begun.
    pub fn want(&self, keys: impl Iterator<Item = Key>) {
        if self.most == 0 {
            return;
        }
        let mut st = self.shared.lock();
        let keys: VecDeque<Key> = keys
            .filter(|key| !st.kept.iter().any(|(k, _)| k == key))
            .collect();
        st.wanted = keys;
        drop(st);
        self.shared.changed.notify_all();
        let mut threads = self.threads.lock().unwrap_or_else(PoisonError::into_inner);
        while threads.len() < self.most {
            let (shared, make) = (Arc::clone(&self.shared), Arc::clone(&self.make));
            threads.push(std::thread::spawn(move || {
                if let Some(mut decoder) = make() {
                    shared.work(&mut *decoder);
                }
            }));
        }
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.changed.notify_all();
        let threads = self.threads.get_mut();
        for t in threads.unwrap_or_else(PoisonError::into_inner).drain(..) {
            let _ = t.join();
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, st: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed
            .wait(st)
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Decodes segment `key`, which `st` neither keeps nor has under way, and keeps it.
    fn fill(
        &self,
        mut st: MutexGuard<'_, State>,
        key: Key,
        by: &mut dyn Decode,
    ) -> io::Result<Bytes> {
        st.kept.push_back((key, None));
        drop(st);
        // Forgets the segment where it could not be decoded, a panic included, so none waits.
        let _under_way = UnderWay { shared: self, key };
        let d = Arc::new(by.decode(key)?);
        let mut st = self.lock();
        st.kept.retain(|(k, _)| *k != key);
        st.kept.push_back((key, Some(d.clone())));
        while st.kept.len() > KEPT {
            let Some(oldest) = st.kept.iter().position(|(_, d)| d.is_some()) else {
                break;
            };
            st.kept.remove(oldest);
        }
        Ok(d)
    }

    /// A thread that decodes ahead, until the archive is closed.
    fn work(&self, decoder: &mut dyn Decode) {
        let mut st = self.lock();
        while !st.closed {
            if let Some(key) = st.wanted.pop_front() {
                let _ = self.fill(st, key, decoder);
                st = self.lock();
            } else {
                st = self.wait(st);
            }
        }
    }
}

/// A segment being decoded: once this drops, it is kept or forgotten, and those who wait look.
struct UnderWay<'a> {
    shared: &'a Shared,
    key: Key,
}

impl Drop for UnderWay<'_> {
    fn drop(&mut self) {
        let mut st = self.shared.lock();
        (st.kept).retain(|(k, d)| *k != self.key || d.is_some());
        drop(st);
        self.shared.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Decodes a segment as its index, says which it did, and fails on segment 2.
    struct Fake(Arc<Mutex<Vec<u32>>>);

    impl Decode for Fake {
        fn decode(&mut self, key: Key) -> io::Result<Vec<u8>> {
            self.0.lock().unwrap().push(key.1);
            if key.1 == 2 {
                return Err(io::Error::other("segment 2 is damaged"));
            }
            Ok(key.1.to_le_bytes().to_vec())
        }
    }

    /// The reader's own decoder where it is to need none.
    struct Never;

    impl Decode for Never {
        fn decode(&mut self, key: Key) -> io::Result<Vec<u8>> {
            panic!("the reader decoded {key:?} itself")
        }
    }

    /// Decoded ahead on two threads by [`Fake`]s, and what they decoded.
    fn ahead() -> (Ahead, Arc<Mutex<Vec<u32>>>) {
        let done = Arc::new(Mutex::new(Vec::new()));
        let theirs = Arc::clone(&done);
        let mut a = Ahead::new(Arc::new(move || Some(Box::new(Fake(Arc::clone(&theirs))))));
        a.most = 2;
        (a, done)
    }

    /// Waits until segments `keys` were decoded ahead, and none is wanted or under way.
    fn decoded(a: &Ahead, done: &Mutex<Vec<u32>>, keys: &[u32]) {
        let until = Instant::now() + crate::test_server::HUNG;
        loop {
            let st = a.shared.lock();
            let idle = st.wanted.is_empty() && st.kept.iter().all(|(_, d)| d.is_some());
            drop(st);
            let mut got = done.lock().unwrap().clone();
            got.sort_unstable();
            if idle && got == keys {
                return;
            }
            assert!(
                Instant::now() < until,
                "decoded ahead: {got:?}, not {keys:?}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The segments asked for are decoded with no read of them, and a read then finds them; one
    /// that is damaged fails its own read alone, with its error.
    #[test]
    fn segments_are_decoded_ahead_and_a_damaged_one_fails_its_own_read() {
        let (a, done) = ahead();
        a.want((1..=3).map(|i| (0, i)));
        decoded(&a, &done, &[1, 2, 3]);
        assert_eq!(*a.get((0, 1), &mut Never).unwrap(), 1u32.to_le_bytes());
        assert_eq!(*a.get((0, 3), &mut Never).unwrap(), 3u32.to_le_bytes());
        let mut own = Fake(Arc::default());
        let e = a.get((0, 2), &mut own).unwrap_err();
        assert_eq!(e.to_string(), "segment 2 is damaged");
    }

    /// At most [`KEPT`] segments are kept, the ones used last: one read again outlives one read
    /// after its first read.
    #[test]
    fn the_segments_used_last_are_kept() {
        let (a, _) = ahead();
        let mut own = Fake(Arc::default());
        for i in 100..100 + KEPT as u32 {
            a.get((0, i), &mut own).unwrap();
        }
        a.get((0, 100), &mut Never).unwrap();
        a.get((0, 200), &mut own).unwrap();
        a.get((0, 100), &mut Never).unwrap();
        let st = a.shared.lock();
        assert_eq!(st.kept.len(), KEPT);
        assert!(st.kept.iter().all(|(k, _)| k.1 != 101));
    }
}
