//! The merges back into the guest's pages that a device's committed command buffers owe
//! ([`OwedMerges`]).
//!
//! A command buffer whose use of a copy of host pages can write it merges the GPU's writes back
//! into the pages as it completes (`super::copied`), first of its completed handlers. A command
//! buffer of another queue that waited on the GPU for it, by an event, has run once the GPU reached
//! its end, and the guest may take its completion as word that the first one's writes are in the
//! pages. rt begins the two's handlers in that order but does not wait for the first: one that has
//! run for a while (10 ms) lets the next queue's begin, and so does one that holds back the first's
//! behind it in its queue. So what the first owes is known from its commit, not from its handler:
//! it is listed here before rt has it, with an event of the platform's own that it signals behind
//! its last command. A command buffer that completes finds each merge listed whose event the GPU
//! has reached and which has not run ([`OwedMerges::due`]), and its handlers run behind them
//! (`super::command`'s docs, "Handed on"), whoever's handler came first. One the GPU has not
//! reached is no matter of a command buffer that completed: none waits for another queue's work.
//!
//! The event is signalled beside the signals the guest encoded behind its last encoder. rt keeps a
//! command buffer's signals with the commands before them, in one part of a submission, and begins
//! a new part only at a command or a wait behind a signal: so what waited for such a signal of the
//! guest's completes with this event reached too. (No test holds that: one would have to end a
//! command buffer between two submissions, which nothing here can force.) A signal in the middle,
//! with an encoder or a wait behind it, is another matter: what waited for it may complete while
//! the command buffer still runs, and its completion says nothing of the copies, which are merged
//! once at its end.
//!
//! Where the device's Shared memory is not host-coherent, reading the event's value makes rt
//! invalidate what the command buffers behind it may have written, before their own handlers: what
//! they bind, and the escaped copies declared to rt at their commits (`super::copied`, "Declared to
//! rt"). So a merge reads the GPU's bytes on whichever handler it runs.
//!
//! A merge runs once, on whichever handler comes to it first, and one that comes to it as it runs
//! waits for it. It leaves the list with its own command buffer's handlers, or as rt refuses that
//! one's commit, unrun.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use metal2vulkan_runtime as rt;

use crate::core::sync::Mutex;

/// What writes a command buffer's copies back into their pages.
type Merge = Box<dyn FnOnce() + Send>;

/// A device's merges owed (the module's docs).
#[derive(Default)]
pub(super) struct OwedMerges {
    /// How many are listed, which a completion with none reads alone.
    listed: AtomicUsize,
    /// Those listed, in the order of their commits, and the events that wait for a next one.
    state: Mutex<Listed>,
    /// For the tests: what the next command buffer that owes a merge runs as its completed handler
    /// begins, before it is handed on.
    #[cfg(test)]
    pub(super) stop: Mutex<Option<Merge>>,
}

/// What [`OwedMerges`] keeps.
#[derive(Default)]
struct Listed {
    /// The merges of the command buffers committed whose handlers have not run.
    owed: Vec<Arc<OwedMerge>>,
    /// Each event no listed merge holds, with the value its next signals.
    spare: Vec<(rt::Event, u64)>,
}

/// A merge a command buffer owes.
pub(super) struct OwedMerge {
    /// The event it signals behind its last command, and the value; `None` where rt made none, when
    /// no other command buffer finds it due.
    end: Option<(rt::Event, u64)>,
    /// The merge, until it runs, held while it does.
    merge: Mutex<Option<Merge>>,
    /// Whether it ran.
    ran: AtomicBool,
}

/// A merge on its device's list, off it as this goes.
pub(super) struct Owing {
    /// The list.
    merges: Arc<OwedMerges>,
    /// The merge.
    merge: Arc<OwedMerge>,
}

impl OwedMerges {
    /// Lists `merge`, owed by a command buffer of `device`'s about to be committed.
    pub(super) fn owe(self: &Arc<Self>, device: &rt::Device, merge: Merge) -> Owing {
        let spare = self.state.lock().spare.pop();
        let end = spare.or_else(|| Some((device.new_event().ok()?, 1)));
        let merge = Arc::new(OwedMerge {
            end,
            merge: Mutex::new(Some(merge)),
            ran: AtomicBool::new(false),
        });
        self.state.lock().owed.push(Arc::clone(&merge));
        self.listed.fetch_add(1, Ordering::SeqCst);
        Owing {
            merges: Arc::clone(self),
            merge,
        }
    }

    /// The merges listed that have not run and whose command buffers the GPU has finished, in the
    /// order of their commits.
    pub(super) fn due(&self) -> Vec<Arc<OwedMerge>> {
        if self.listed.load(Ordering::SeqCst) == 0 {
            return Vec::new();
        }
        let owed = self.state.lock().owed.clone();
        owed.into_iter().filter(|merge| merge.is_due()).collect()
    }
}

impl OwedMerge {
    /// Encodes its end's signal, behind `commands`' last encoder (the module's docs).
    pub(super) fn signal(&self, commands: &rt::CommandBuffer) -> Result<(), rt::Error> {
        match &self.end {
            Some((event, value)) => commands.encode_signal_event(event, *value),
            None => Ok(()),
        }
    }

    /// Whether the GPU has finished its command buffer and it has not run.
    fn is_due(&self) -> bool {
        !self.ran.load(Ordering::SeqCst)
            && (self.end.as_ref()).is_some_and(|(event, value)| event.signaled_value() >= *value)
    }

    /// Runs it, unless it ran: it has run as this returns.
    pub(super) fn run(&self) {
        let mut merge = self.merge.lock();
        if let Some(merge) = merge.take() {
            merge();
            self.ran.store(true, Ordering::SeqCst);
        }
    }
}

impl Owing {
    /// The merge.
    pub(super) fn merge(&self) -> &Arc<OwedMerge> {
        &self.merge
    }
}

impl Drop for Owing {
    fn drop(&mut self) {
        let mut state = self.merges.state.lock();
        let listed = (state.owed.iter()).position(|merge| Arc::ptr_eq(merge, &self.merge));
        if let Some(at) = listed {
            state.owed.remove(at);
            self.merges.listed.fetch_sub(1, Ordering::SeqCst);
        }
        if let Some((event, value)) = &self.merge.end {
            state.spare.push((event.clone(), value + 1));
        }
    }
}
