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
//! it is listed here before rt has it, with rt's command buffer. A command buffer that completes
//! finds each merge listed that has not run and whose command buffer the GPU is past the end of, by
//! rt's `reached_end` ([`OwedMerges::due`]), and its handlers run behind them (`super::command`'s
//! docs, "Handed on"), whoever's handler came first. One the GPU has not finished is no matter of a
//! command buffer that completed: none waits for another queue's work.
//!
//! What waited for the last signal the guest encoded in a command buffer completes with its end
//! passed too: rt begins a new part of a submission only at a command or a wait behind a signal, and
//! what the platform adds at the commit is neither (an escaped copy's declaration records nothing),
//! so the signal is made with the command buffer's end. (No test holds that: one would have to end a
//! command buffer between two submissions, which nothing here can force.) A signal in the middle,
//! with an encoder or a wait behind it, is another matter: what waited for it may complete while
//! the command buffer still runs, and its completion says nothing of the copies, which are merged
//! once at its end.
//!
//! Where the device's Shared memory is not host-coherent, `reached_end` has rt invalidate what the
//! command buffer may have written before it answers true: what its commands bind, and the escaped
//! copies declared to rt at its commit (`super::copied`, "Declared to rt"). So a merge reads the
//! GPU's bytes on whichever handler it runs.
//!
//! What core has a command buffer owe those behind it (`CommandBuffer::owes`), the begin of a
//! staged copy's landing, is listed as a merge is, and runs as one does, but where its own command
//! buffer was failed or ended in error, when it does nothing.
//!
//! A merge runs once, on whichever handler comes to it first, and one that comes to it as it runs
//! waits for it. It leaves the list with its own command buffer's handlers, or, unrun, as rt refuses
//! that one's commit ([`OwedMerges::withdraw`]): the list keeps the command buffer, which keeps its
//! handlers until they ran.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use metal2vulkan_runtime as rt;

use crate::core::sync::Mutex;

/// What writes a command buffer's copies back into their pages, or what else it owes, given it.
type Merge = Box<dyn FnOnce(&rt::CommandBuffer) + Send>;

/// A merge listed, and the command buffer that owes it.
type Listed = (rt::CommandBuffer, Arc<OwedMerge>);

/// A device's merges owed (the module's docs).
#[derive(Default)]
pub(super) struct OwedMerges {
    /// How many are listed, which a completion with none reads alone.
    listed: AtomicUsize,
    /// The merges of the command buffers committed whose handlers have not run, in the order of
    /// their commits, each with its command buffer.
    owed: Mutex<Vec<Listed>>,
    /// For the tests: what the next command buffer that owes a merge runs as its completed handler
    /// begins, before it is handed on.
    #[cfg(test)]
    pub(super) stop: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

/// A merge a command buffer owes.
pub(super) struct OwedMerge {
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
    /// Lists `merge`, owed by `commands`, a command buffer of the device's about to be committed.
    pub(super) fn owe(self: &Arc<Self>, commands: &rt::CommandBuffer, merge: Merge) -> Owing {
        let merge = Arc::new(OwedMerge {
            merge: Mutex::new(Some(merge)),
            ran: AtomicBool::new(false),
        });
        let listed = (commands.clone(), Arc::clone(&merge));
        self.owed.lock().push(listed);
        self.listed.fetch_add(1, Ordering::SeqCst);
        Owing {
            merges: Arc::clone(self),
            merge,
        }
    }

    /// The merges listed that have not run and whose command buffers the GPU has finished, in the
    /// order of their commits, each with its command buffer.
    pub(super) fn due(&self) -> Vec<Listed> {
        if self.listed.load(Ordering::SeqCst) == 0 {
            return Vec::new();
        }
        let owed = self.owed.lock().clone();
        (owed.into_iter())
            .filter(|(commands, merge)| !merge.ran.load(Ordering::SeqCst) && commands.reached_end())
            .collect()
    }

    /// Takes `merge` off the list, where it is on it.
    pub(super) fn withdraw(&self, merge: &Arc<OwedMerge>) {
        let mut owed = self.owed.lock();
        let listed = (owed.iter()).position(|(_, listed)| Arc::ptr_eq(listed, merge));
        let withdrawn = listed.map(|at| owed.remove(at));
        drop(owed);
        if withdrawn.is_some() {
            self.listed.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl OwedMerge {
    /// Runs it, unless it ran, for `commands`, the command buffer that owes it: it has run as this
    /// returns.
    pub(super) fn run(&self, commands: &rt::CommandBuffer) {
        let mut merge = self.merge.lock();
        if let Some(merge) = merge.take() {
            merge(commands);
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
        self.merges.withdraw(&self.merge);
    }
}
