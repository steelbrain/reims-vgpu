//! The queue walks under way ([`Walks`]): each `COMMAND_BUFFER` of a queue's own ring, from before
//! its begin asks whether its poster is stale to the end of its walk and commit, on its queue's
//! lane or service thread (`GraphicsControl::begin_command_buffer`).
//!
//! The host's settle at the device's reset (`GraphicsControl::settle_for_reset`) waits for the
//! walks begun before the reset, as each may still commit work to the GPU that writes the guest's
//! memory, which the settle's wait for the command buffers in flight would otherwise miss. It
//! cannot take the reset's gate for that: ring 0's queue creates and destroys hold the gate too,
//! and they wait for the host's lock around the reset (QEMU's BQL). A walk begun once the reset has
//! begun finds its poster stale and ends at once, so a wait for those begun before it ends too.

use std::collections::BTreeMap;
use std::sync::Arc;

use reims_vgpu_vulkan::core::platform::os::clock::{Clock, Deadline};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};

/// The queue walks under way (the module doc).
#[derive(Default)]
pub(crate) struct Walks {
    state: Mutex<State>,
    /// Woken as each walk ends.
    ended: Condvar,
}

/// The walks' numbers and those under way.
#[derive(Default)]
struct State {
    /// The next walk's number: the walks begun so far.
    next: u64,
    /// The walks under way, by number: each one's queue and its buffer's seqno.
    under_way: BTreeMap<u64, (u64, u64)>,
}

/// A walk under way ([`Walks::begin`]), until it drops.
pub(crate) struct Walk {
    walks: Arc<Walks>,
    number: u64,
}

impl Walks {
    /// The walk of the buffer `seqno` of queue `queue` begins: under way until what it answers
    /// drops.
    pub(crate) fn begin(self: &Arc<Self>, queue: u64, seqno: u64) -> Walk {
        let mut state = self.state.lock();
        let number = state.next;
        state.next += 1;
        state.under_way.insert(number, (queue, seqno));
        Walk {
            walks: Arc::clone(self),
            number,
        }
    }

    /// How many walks are under way.
    pub(crate) fn under_way(&self) -> usize {
        self.state.lock().under_way.len()
    }

    /// Waits, until `until` on `clock`, for every walk begun before the call to end: how many it
    /// waited for. Past `until`, `Err` saying how many had not ended, and the oldest.
    pub(crate) fn wait_begun_before(
        &self,
        clock: &impl Clock,
        until: Deadline,
    ) -> Result<usize, String> {
        let mut state = self.state.lock();
        let before = state.next;
        let waited = state.under_way.range(..before).count();
        loop {
            if state.under_way.range(..before).next().is_none() {
                return Ok(waited);
            }
            if clock.wait_until(&self.ended, &mut state, until).0 {
                let mut left = state.under_way.range(..before);
                let count = left.clone().count();
                return match left.next() {
                    None => Ok(waited),
                    Some((_, &(queue, seqno))) => Err(format!(
                        "{count} queue walks begun before the reset had not ended: the oldest, \
                         queue {queue:#x}'s buffer {seqno}"
                    )),
                };
            }
        }
    }
}

impl Drop for Walk {
    fn drop(&mut self) {
        self.walks.state.lock().under_way.remove(&self.number);
        self.walks.ended.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, Deadline};
    use reims_vgpu_vulkan::core::testkit::VirtualClock;

    use super::Walks;

    /// The real time a test gives the wait's thread to reach its wait.
    const REAL: Duration = Duration::from_secs(10);

    /// The settle's wait for the walks begun before it waits for each until it ends, and for none
    /// begun after it; with none under way it answers 0 at once
    #[test]
    fn the_wait_is_for_the_walks_begun_before_it() {
        let clock = VirtualClock::default();
        let walks = Arc::new(Walks::default());
        let until = Deadline::Mono(clock.now_mono().saturating_add(Duration::from_secs(30)));
        assert_eq!(walks.wait_begun_before(&clock, until), Ok(0));
        let first = walks.begin(1, 10);
        let second = walks.begin(2, 20);
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| walks.wait_begun_before(&clock, until));
            // It waits, the walks before it counted: a walk begun from here is after it.
            assert!(
                clock.wait_for_timed_waits(1, REAL, || waiting.is_finished()),
                "the wait did not begin"
            );
            let after = walks.begin(3, 30);
            drop(first);
            // The first's end wakes it, and it waits again, for the second.
            assert!(clock.wait_for_timed_waits(2, REAL, || waiting.is_finished()));
            assert!(
                !waiting.is_finished(),
                "the wait ended with a walk under way"
            );
            drop(second);
            assert_eq!(waiting.join().unwrap(), Ok(2));
            drop(after);
        });
    }

    /// A walk begun before the wait that is still under way at its deadline answers how many had
    /// not ended and the oldest
    #[test]
    fn a_walk_past_the_deadline_is_named() {
        let clock = VirtualClock::default();
        let walks = Arc::new(Walks::default());
        let until = Deadline::Mono(clock.now_mono().saturating_add(Duration::from_secs(30)));
        let _first = walks.begin(0x100_0001, 7);
        let _second = walks.begin(0x100_0002, 9);
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| walks.wait_begun_before(&clock, until));
            assert!(
                clock.wait_for_timed_waits(1, REAL, || waiting.is_finished()),
                "the wait did not begin"
            );
            clock.advance(Duration::from_secs(29));
            assert_eq!(
                clock.timeouts(),
                0,
                "the wait's deadline came before its own"
            );
            assert!(!waiting.is_finished(), "the wait ended before its deadline");
            clock.advance(Duration::from_secs(1));
            assert_eq!(
                waiting.join().unwrap(),
                Err(
                    "2 queue walks begun before the reset had not ended: the oldest, queue \
                     0x1000001's buffer 7"
                        .to_owned()
                )
            );
        });
    }
}
