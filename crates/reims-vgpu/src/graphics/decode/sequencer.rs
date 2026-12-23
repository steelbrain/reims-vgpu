//! The order of commits that `CB_SUBMITTED` promises (docs/graphics-kext/design.md, "Submitted"):
//! a command buffer answered as it is taken, before its walk, is committed before anything its
//! process sends after the answer is carried out where that could see the commit's place.
//!
//! - **Command buffers.** A buffer answered at its take holds a ticket ([`Ticket`]), issued before
//!   its answer is posted and given back once it is committed (or its stand-in is, or neither can
//!   be), with its context. Every command buffer marks the tickets issued as it is begun
//!   ([`Sequencer::mark`]), and is committed only once each of them of its own context is given
//!   back ([`Sequencer::wait_for`]). A buffer the guest sends after an answer is begun after it,
//!   so it is committed after that buffer, on any queue of the answered buffer's context, as the
//!   platform orders a tracked resource by commit; a buffer begun before the answer is not held
//!   up, as under one lock it could have been carried out first.
//! - **Other contexts.** A buffer of another context waits for no ticket of this one: it cannot
//!   name the context's objects, which are its process's alone, and Metal orders a tracked
//!   resource by commit only within a process (docs/graphics-kext/dgpu-oracle.md, Q6). What two
//!   processes share is an IOSurface, whose accesses the order of IOSurface accesses
//!   (`SURFACE_ORDER`, [`super::surface_order`]) orders on the GPU, and a surface's device cache,
//!   whose fills and copies wait for its users ([`super::surface_cache`]); neither reads the
//!   commit order, as a Mac's order of IOSurface accesses does not (Q16). So one process's
//!   answered buffer whose walk is long (a cold make in a draw) holds up only its own process's
//!   later commits, as on a Mac, where each process's queues run apart. A ticket or a buffer of
//!   no context is waited for by, and waits for, every one.
//! - **Range messages.** `BUFFER_DID_MODIFY_RANGE` and `TEXTURE_REPLACE_REGION` of a `Managed`
//!   object reach the platform's next submission, so one is carried out only once every ticket of
//!   its context issued before it is given back ([`Sequencer::after_context`]): its object is its
//!   process's alone, so no other context's buffer can see it. Ring 0 does not wait for it: it is
//!   carried out where the last of those tickets is given back, after its buffer's commit, the
//!   context's range messages one at a time in the order they came, and every command buffer of
//!   the context begun after it is committed after it ([`Sequencer::ranges_asked`],
//!   [`Sequencer::wait_for_ranges`]), as one begun after ring 0 carried it out was.
//! - **Cost.** A mark is one atomic load, and so is a commit's check where no ticket is out, and
//!   a begin's check of range messages where none waits: a device where nothing asks for
//!   `CB_SUBMITTED` pays nothing more.
//!
//! A ticket is issued after its buffer's mark, so a buffer never waits for its own or a later
//! one, and a buffer holding one waits only for older ones; a range message waits only for the
//! tickets issued before it, and a buffer only for the range messages that came before its begin:
//! the waits end.
//!
//! A reset of the device under way, or come since a wait began, ends the wait
//! ([`super::commit_order::Cancel`], [`Sequencer::wake`]), as it ends every wait of a buffer for
//! other queues' buffers: a buffer answered on its doorbell's thread whose queue the reset ended
//! before the queue's thread took it is never begun, and its ticket is given back only as the
//! reset drops its queue, which comes after the walks begun before the reset, a waiting commit's
//! among them (`GraphicsControl::settle_for_reset`).
//!
//! A doorbell's thread issues a ticket allocating nothing ([`Sequencer::issue`]): the order keeps
//! room for [`TICKETS_ROOM`] tickets out from its make, and refuses one there past that.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex, MutexGuard};

use super::commit_order::Cancel;

/// A range message's work, carried out once its context's tickets before it are given back.
pub(crate) type RangeOp = Box<dyn FnOnce() + Send>;

/// How many tickets out the order has room for from its make, so a doorbell's thread issues one
/// allocating nothing.
const TICKETS_ROOM: usize = 256;

/// The tickets out, and each context's range messages.
struct Open {
    /// From the oldest ticket out to the last issued, in the order issued (so by number, one
    /// apart): each one's number, its context, and whether it is given back, as one given back
    /// before an older one stays until that one is.
    tickets: VecDeque<(u64, Option<u32>, bool)>,
    ranges: HashMap<u32, Ranges>,
    /// The threads waiting for tickets or range messages ([`Sequencer::wait_for`],
    /// [`Sequencer::wait_for_ranges`]), by the context of the command buffer each is to commit.
    waiting: HashMap<Option<u32>, usize>,
}

impl Default for Open {
    fn default() -> Self {
        Open {
            tickets: VecDeque::with_capacity(TICKETS_ROOM),
            ranges: HashMap::new(),
            waiting: HashMap::new(),
        }
    }
}

impl Open {
    /// The tickets out up to `mark`, each with its context.
    fn out_through(&self, mark: u64) -> impl Iterator<Item = Option<u32>> + '_ {
        (self.tickets.iter())
            .take_while(move |&&(number, _, _)| number <= mark)
            .filter(|&&(_, _, given_back)| !given_back)
            .map(|&(_, context, _)| context)
    }

    /// A thread waiting to commit a command buffer of `context` stops waiting.
    fn stop_waiting(&mut self, context: Option<u32>) {
        if let Some(n) = self.waiting.get_mut(&context) {
            *n -= 1;
            if *n == 0 {
                self.waiting.remove(&context);
            }
        }
    }
}

/// Whether a command buffer of `context` is committed after a ticket of `holder`'s (the module
/// doc): one of its own context, or either of no context.
fn orders(context: Option<u32>, holder: Option<u32>) -> bool {
    context.is_none() || holder.is_none() || holder == context
}

/// One context's range messages ([`Sequencer::after_context`]).
#[derive(Default)]
struct Ranges {
    /// Each not yet carried out, with the last ticket issued when it came, in the order they came.
    waiting: VecDeque<(u64, RangeOp)>,
    /// A thread is carrying them out.
    running: bool,
    /// How many came, and how many were carried out.
    asked: u64,
    done: u64,
}

/// The device's commit order for `CB_SUBMITTED` (the module doc).
#[derive(Default)]
pub(crate) struct Sequencer {
    /// The last ticket issued; changed under `open`'s lock.
    issued: AtomicU64,
    /// Every ticket up to this one is given back.
    done_through: AtomicU64,
    /// Range messages that came and are not yet carried out, on every context.
    ranges_waiting: AtomicUsize,
    open: Mutex<Open>,
    given_back: Condvar,
}

/// A command buffer's place in the commit order, given back as it drops.
pub(crate) struct Ticket {
    sequencer: Arc<Sequencer>,
    number: u64,
}

impl std::fmt::Debug for Ticket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Ticket").field(&self.number).finish()
    }
}

impl Sequencer {
    /// The tickets issued so far: a command buffer begun now is committed after each.
    pub(crate) fn mark(&self) -> u64 {
        self.issued.load(Ordering::Acquire)
    }

    /// A ticket for a command buffer of `context` answered at its take; `None` where `try_only`
    /// and the order is busy, or has no room left for a ticket allocating nothing (the caller
    /// answers it from a thread that may wait).
    pub(crate) fn issue(self: &Arc<Self>, context: Option<u32>, try_only: bool) -> Option<Ticket> {
        let mut open = if try_only {
            let open = self.open.try_lock()?;
            if open.tickets.len() == open.tickets.capacity() {
                return None;
            }
            open
        } else {
            self.open.lock()
        };
        let number = self.issued.load(Ordering::Acquire) + 1;
        self.issued.store(number, Ordering::Release);
        open.tickets.push_back((number, context, false));
        Some(Ticket {
            sequencer: Arc::clone(self),
            number,
        })
    }

    /// [`Self::issue`] for a command buffer answered on a doorbell's thread, waiting for nothing
    /// and allocating nothing, with the buffer's mark: every ticket issued before its own
    /// ([`Self::mark`]). `None` where the order is busy or has no room left.
    pub(crate) fn issue_marked(self: &Arc<Self>, context: u32) -> Option<(u64, Ticket)> {
        let ticket = self.issue(Some(context), true)?;
        Some((ticket.number - 1, ticket))
    }

    /// How many tickets are out, not yet given back (for the tests).
    #[cfg(test)]
    pub(crate) fn out(&self) -> usize {
        let open = self.open.lock();
        open.tickets.iter().filter(|t| !t.2).count()
    }

    /// Waits, with no lock of the caller's held, until every ticket up to `mark` that a command
    /// buffer of `context` is committed after is given back: its own context's, and those of no
    /// context (the module doc). A buffer of no context waits for every one. A reset of
    /// `cancel`'s under way, or come since the wait began, ends it (the module doc).
    pub(crate) fn wait_for(&self, context: Option<u32>, mark: u64, cancel: &Cancel) {
        if self.done_through.load(Ordering::Acquire) >= mark {
            return;
        }
        let begun = cancel.now();
        let began = reims_vgpu_vulkan::core::long_waits::begin();
        let mut stands = OpenWait::new("sequencer-tickets");
        let mut open = self.open.lock();
        let mut waits = false;
        while self.done_through.load(Ordering::Acquire) < mark
            && open.out_through(mark).any(|holder| orders(context, holder))
            && !cancel.cut_since(begun)
        {
            if !std::mem::replace(&mut waits, true) {
                *open.waiting.entry(context).or_default() += 1;
            }
            stands.wait(&self.given_back, &mut open, |open| {
                let before = open
                    .out_through(mark)
                    .filter(|&holder| orders(context, holder));
                format!(
                    "a command buffer of {} waits to commit after {} begun before it",
                    context.map_or("no context".to_owned(), |c| format!("context {c}")),
                    before.count()
                )
            });
        }
        if waits {
            open.stop_waiting(context);
        }
        drop(open);
        began.end("sequencer-tickets");
    }

    /// Whether a thread waits to commit a command buffer that `context`'s tickets or range
    /// messages hold up ([`Self::wait_for`], [`Self::wait_for_ranges`]): one of `context`, or of
    /// none. `false` where the order is busy. Waits for nothing.
    pub(crate) fn holds_up(&self, context: u32) -> bool {
        self.open
            .try_lock()
            .is_some_and(|open| (open.waiting.keys()).any(|&waiter| orders(waiter, Some(context))))
    }

    /// Whether a command buffer of `context` marked at `mark` would be committed now, waiting for
    /// no ticket ([`Self::wait_for`]); `None` where the order is busy. Waits for nothing.
    pub(crate) fn reached(&self, context: Option<u32>, mark: u64) -> Option<bool> {
        if self.done_through.load(Ordering::Acquire) >= mark {
            return Some(true);
        }
        let open = self.open.try_lock()?;
        Some(!open.out_through(mark).any(|holder| orders(context, holder)))
    }

    /// Whether `asked` range messages of `context` are carried out, so a command buffer begun
    /// after them waits for none ([`Self::wait_for_ranges`]); `None` where the order is busy.
    /// Waits for nothing.
    pub(crate) fn ranges_done(&self, context: u32, asked: u64) -> Option<bool> {
        let open = self.open.try_lock()?;
        Some(open.ranges.get(&context).is_none_or(|r| r.done >= asked))
    }

    /// Carries out `op`, a range message of `context`'s, once every ticket of `context` issued
    /// before now is given back, after the context's range messages before it: here where none
    /// is out, else where the last of them is given back, on that thread, waiting for nothing
    /// here.
    pub(crate) fn after_context(&self, context: u32, op: RangeOp) {
        let mut open = self.open.lock();
        let mark = self.issued.load(Ordering::Acquire);
        let ranges = open.ranges.entry(context).or_default();
        ranges.asked += 1;
        ranges.waiting.push_back((mark, op));
        self.ranges_waiting.fetch_add(1, Ordering::AcqRel);
        self.carry_out(open, context);
    }

    /// How many range messages of `context` came before now, where any is still to be carried
    /// out on the device: a command buffer begun now is committed after each
    /// ([`Self::wait_for_ranges`]); `Some(None)` where none waits. `None` where `try_only` and
    /// the order is busy.
    pub(crate) fn ranges_asked(&self, context: u32, try_only: bool) -> Option<Option<u64>> {
        if self.ranges_waiting.load(Ordering::Acquire) == 0 {
            return Some(None);
        }
        let open = if try_only {
            self.open.try_lock()?
        } else {
            self.open.lock()
        };
        Some(open.ranges.get(&context).map(|r| r.asked))
    }

    /// Waits, with no lock of the caller's held, until `asked` range messages of `context` are
    /// carried out, or a reset of `cancel`'s is under way or came since the wait began (the
    /// module doc).
    pub(crate) fn wait_for_ranges(&self, context: u32, asked: u64, cancel: &Cancel) {
        let begun = cancel.now();
        let began = reims_vgpu_vulkan::core::long_waits::begin();
        let mut stands = OpenWait::new("sequencer-ranges");
        let mut open = self.open.lock();
        let mut waits = false;
        while open.ranges.get(&context).is_some_and(|r| r.done < asked) && !cancel.cut_since(begun)
        {
            if !std::mem::replace(&mut waits, true) {
                *open.waiting.entry(Some(context)).or_default() += 1;
            }
            stands.wait(&self.given_back, &mut open, |_| {
                format!(
                    "a command buffer of context {context} waits for the context's heap and \
                     block messages before it to be carried out"
                )
            });
        }
        if waits {
            open.stop_waiting(Some(context));
        }
        drop(open);
        began.end("sequencer-ranges");
    }

    /// A reset of the device has begun ([`Cancel::begin`], `Decoders::resetting`): every thread
    /// waiting for tickets or range messages ([`Self::wait_for`], [`Self::wait_for_ranges`])
    /// looks again, and its wait ends. Woken with the order held, so a thread that looked before
    /// the reset began is waiting by then.
    pub(crate) fn wake(&self) {
        let _open = self.open.lock();
        self.given_back.notify_all();
    }

    /// Carries out, on this thread and one at a time, each range message of `context` whose
    /// tickets are all given back, oldest first, unless another thread is carrying them out.
    fn carry_out<'s>(&'s self, mut open: MutexGuard<'s, Open>, context: u32) {
        loop {
            let Some(r) = open.ranges.get(&context) else {
                return;
            };
            if r.running {
                return;
            }
            let ready = (r.waiting.front()).is_some_and(|&(mark, _)| {
                !open.out_through(mark).any(|holder| holder == Some(context))
            });
            if !ready {
                return;
            }
            let Some(r) = open.ranges.get_mut(&context) else {
                return;
            };
            let Some((_, op)) = r.waiting.pop_front() else {
                return;
            };
            r.running = true;
            drop(open);
            op();
            open = self.open.lock();
            if let Some(r) = open.ranges.get_mut(&context) {
                r.running = false;
                r.done += 1;
            }
            self.ranges_waiting.fetch_sub(1, Ordering::AcqRel);
            self.given_back.notify_all();
        }
    }

    /// Ticket `number` is given back.
    fn give_back(&self, number: u64) {
        let mut open = self.open.lock();
        let at = (open.tickets.front())
            .and_then(|&(first, _, _)| usize::try_from(number.checked_sub(first)?).ok());
        let holder = match at.and_then(|at| open.tickets.get_mut(at)) {
            Some(ticket) => {
                ticket.2 = true;
                ticket.1
            }
            None => None,
        };
        while open
            .tickets
            .front()
            .is_some_and(|&(_, _, given_back)| given_back)
        {
            open.tickets.pop_front();
        }
        let through = open.tickets.front().map_or_else(
            || self.issued.load(Ordering::Acquire),
            |&(first, _, _)| first - 1,
        );
        self.done_through.store(through, Ordering::Release);
        self.given_back.notify_all();
        match holder {
            Some(context)
                if open
                    .ranges
                    .get(&context)
                    .is_some_and(|r| !r.waiting.is_empty()) =>
            {
                self.carry_out(open, context);
            }
            _ => drop(open),
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.sequencer.give_back(self.number);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicBool;

    use super::*;

    /// The resets of a device that is never reset, for the waits that see none.
    static NO_RESET: LazyLock<Cancel> = LazyLock::new(Cancel::default);

    /// Whether a thread waits to commit a buffer of `context` on `s` ([`Sequencer::holds_up`]),
    /// polled until it does as the graphics tests wait
    /// ([`crate::graphics::tests::eventually`]).
    fn waits(s: &Sequencer, context: Option<u32>) -> bool {
        // A thread of no context holds up every context, context 0 among them.
        crate::graphics::tests::eventually(|| s.holds_up(context.unwrap_or(0)))
    }

    /// A commit marked after a ticket waits for it, and one marked before does not.
    #[test]
    fn a_commit_waits_only_for_the_tickets_issued_before_its_begin() {
        let s = Arc::new(Sequencer::default());
        let before = s.mark();
        let ticket = s.issue(Some(1), false).unwrap();
        let after = s.mark();
        // Marked before the ticket: not held up.
        s.wait_for(Some(1), before, &NO_RESET);
        let went = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                s.wait_for(Some(1), after, &NO_RESET);
                went.store(true, Ordering::Release);
            });
            assert!(waits(&s, Some(1)), "held up by the open ticket");
            assert!(!went.load(Ordering::Acquire), "held up by the open ticket");
            drop(ticket);
        });
        assert!(went.load(Ordering::Acquire));
    }

    /// A thread waiting to commit a buffer of a context, for a ticket or for a range message,
    /// holds up that context while it waits, and a thread of no context holds up every one
    /// ([`Sequencer::holds_up`]): a walk of the context in parts then goes on unpaced.
    #[test]
    fn a_commit_waiting_for_tickets_or_ranges_holds_up_its_context() {
        type Wait = dyn Fn(&Sequencer, u64, u64) + Sync;
        let case = |what: &str, wait: &Wait, holds: [bool; 2]| {
            let s = Arc::new(Sequencer::default());
            let ticket = s.issue(Some(1), false).unwrap();
            let mark = s.mark();
            s.after_context(1, Box::new(|| {}));
            let asked = s.ranges_asked(1, false).unwrap().unwrap();
            assert!(!s.holds_up(1) && !s.holds_up(2), "{what}: none waits");
            std::thread::scope(|scope| {
                let waiter = scope.spawn(|| wait(&s, mark, asked));
                assert!(
                    crate::graphics::tests::eventually(|| [s.holds_up(1), s.holds_up(2)] == holds),
                    "{what}"
                );
                assert!(!waiter.is_finished(), "{what}: waits for the ticket");
                drop(ticket);
            });
            assert!(!s.holds_up(1) && !s.holds_up(2), "{what}: the wait ended");
        };
        case(
            "a ticket, context 1",
            &|s, mark, _| s.wait_for(Some(1), mark, &NO_RESET),
            [true, false],
        );
        case(
            "a ticket, no context",
            &|s, mark, _| s.wait_for(None, mark, &NO_RESET),
            [true, true],
        );
        case(
            "a range message, context 1",
            &|s, _, asked| s.wait_for_ranges(1, asked, &NO_RESET),
            [true, false],
        );
    }

    /// Tickets given back out of order: the order holds through the oldest still out.
    #[test]
    fn tickets_given_back_out_of_order_hold_through_the_oldest() {
        let s = Arc::new(Sequencer::default());
        let first = s.issue(None, false).unwrap();
        let second = s.issue(None, false).unwrap();
        let mark = s.mark();
        drop(second);
        assert!(s.done_through.load(Ordering::Acquire) < mark);
        drop(first);
        assert_eq!(s.done_through.load(Ordering::Acquire), mark);
        s.wait_for(None, mark, &NO_RESET);
    }

    /// A commit waits for its own context's tickets alone: one of context 1 marked after context
    /// 2's ticket goes at once, and one of context 2 waits for it; a ticket of no context holds
    /// up every context's, and a buffer of no context waits for every context's ticket.
    #[test]
    fn a_commit_waits_for_its_own_context_s_tickets_alone() {
        let s = Arc::new(Sequencer::default());
        let other = s.issue(Some(2), false).unwrap();
        let mark = s.mark();
        // Another context's ticket: not held up.
        s.wait_for(Some(1), mark, &NO_RESET);
        let held_up = |context: Option<u32>, mark: u64, ticket: Ticket| {
            let went = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    s.wait_for(context, mark, &NO_RESET);
                    went.store(true, Ordering::Release);
                });
                let held = waits(&s, context);
                let early = !held || went.load(Ordering::Acquire);
                drop(ticket);
                assert!(
                    !early,
                    "{context:?} went past an open ticket it is ordered after"
                );
            });
            assert!(went.load(Ordering::Acquire));
        };
        // Its own context's ticket holds it up.
        held_up(Some(2), mark, other);
        // A ticket of no context holds up every context's commit.
        let none = s.issue(None, false).unwrap();
        held_up(Some(1), s.mark(), none);
        // A buffer of no context waits for every context's ticket.
        let own = s.issue(Some(3), false).unwrap();
        held_up(None, s.mark(), own);
    }

    /// A range message waits for its own context's tickets alone, holding up no thread: it is
    /// carried out where the last of them is given back, after the range messages before it, and
    /// a buffer begun after it is committed after it.
    #[test]
    fn a_range_message_is_carried_out_once_its_context_s_tickets_are_given_back() {
        let s = Arc::new(Sequencer::default());
        let done = Arc::new(Mutex::new(Vec::new()));
        let range = |n: u32| {
            let done = Arc::clone(&done);
            Box::new(move || done.lock().push(n)) as RangeOp
        };
        let other = s.issue(Some(2), false).unwrap();
        assert_eq!(s.ranges_asked(1, false), Some(None), "none waits");
        s.after_context(1, range(1));
        assert_eq!(
            *done.lock(),
            [1],
            "another context's ticket holds nothing up"
        );
        let own = s.issue(Some(1), false).unwrap();
        s.after_context(1, range(2));
        s.after_context(1, range(3));
        assert_eq!(
            *done.lock(),
            [1],
            "carried out with its context's ticket out"
        );
        let asked = s.ranges_asked(1, false).flatten().unwrap();
        let went = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                s.wait_for_ranges(1, asked, &NO_RESET);
                went.store(true, Ordering::Release);
            });
            assert!(waits(&s, Some(1)), "committed before the range messages");
            assert!(
                !went.load(Ordering::Acquire),
                "committed before the range messages"
            );
            drop(own);
        });
        assert!(went.load(Ordering::Acquire));
        assert_eq!(*done.lock(), [1, 2, 3], "in the order they came");
        assert_eq!(s.ranges_asked(1, false), Some(None));
        drop(other);
    }

    /// A reset of the device ends a commit's wait for its context's tickets, and for its range
    /// messages (the module doc): a wait under way as the reset begins wakes and ends, one begun
    /// while the reset is under way does not wait, and once the reset has ended, a wait waits
    /// again. A buffer answered on its doorbell's thread whose queue the reset ended holds its
    /// ticket until the reset drops the queue, after the walks begun before the reset, which
    /// would otherwise wait for it there
    #[test]
    fn a_reset_ends_a_commit_s_wait_for_tickets_and_range_messages() {
        type Wait = dyn Fn(&Sequencer, u64, u64, &Cancel) + Sync;
        // A ticket of context 1 out, and a range message of the context behind it: what a commit
        // marked now waits for, its mark and its range messages.
        let held = |s: &Arc<Sequencer>| {
            let ticket = s.issue(Some(1), false).unwrap();
            let mark = s.mark();
            s.after_context(1, Box::new(|| {}));
            (ticket, mark, s.ranges_asked(1, false).unwrap().unwrap())
        };
        let case = |what: &str, wait: &Wait| {
            let s = Arc::new(Sequencer::default());
            let cancel = Cancel::default();
            let (ticket, mark, asked) = held(&s);
            let ended = std::thread::scope(|scope| {
                let waiter = scope.spawn(|| wait(&s, mark, asked, &cancel));
                assert!(waits(&s, Some(1)), "{what}: did not wait");
                cancel.begin();
                s.wake();
                let ended = crate::graphics::tests::eventually(|| waiter.is_finished());
                // A wait the reset did not end goes on once its ticket is given back.
                drop(ticket);
                ended
            });
            assert!(ended, "{what}: a wait under way as the reset began went on");
            let (ticket, mark, asked) = held(&s);
            let ended = std::thread::scope(|scope| {
                let waiter = scope.spawn(|| wait(&s, mark, asked, &cancel));
                let ended = crate::graphics::tests::eventually(|| waiter.is_finished());
                drop(ticket);
                ended
            });
            assert!(
                ended,
                "{what}: a wait begun with the reset under way waited"
            );
            cancel.end();
            let (ticket, mark, asked) = held(&s);
            std::thread::scope(|scope| {
                let waiter = scope.spawn(|| wait(&s, mark, asked, &cancel));
                assert!(waits(&s, Some(1)), "{what}: did not wait after the reset");
                assert!(
                    !waiter.is_finished(),
                    "{what}: did not wait after the reset"
                );
                drop(ticket);
            });
        };
        case("a ticket", &|s, mark, _, cancel| {
            s.wait_for(Some(1), mark, cancel);
        });
        case("a range message", &|s, _, asked, cancel| {
            s.wait_for_ranges(1, asked, cancel);
        });
    }
}
