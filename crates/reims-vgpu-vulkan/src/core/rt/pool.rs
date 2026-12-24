//! The platform's real autorelease pool around a unit of work: [`Pool`].
//!
//! A `Pool` pushes the real pool when it is made and pops it when it drops, so what is
//! autoreleased inside it is freed there: on macOS by KosmicKrisp and Foundation. Core's own
//! values never go to it. On the other hosts, where no Objective-C runs, a `Pool` does nothing
//! ([`crate::os::pool_push`]).
//!
//! The threads core starts (a queue's worker, a named thread) also keep a last-resort pool, for
//! what is autoreleased on them outside any unit: [`drain_idle`] pops it and pushes the next once
//! the worker has left its queue, and [`drain_thread_end`] pops it at the thread's end.

use std::cell::Cell;
use std::ffi::c_void;

use crate::os::{pool_pop, pool_push};

/// One real pool, pushed while it lives. Thread-bound (`!Send`: the pool is the thread's).
#[derive(Debug)]
pub struct Pool {
    /// The pushed pool's token.
    token: *mut c_void,
}

impl Pool {
    /// Pushes the platform's real pool.
    pub fn here() -> Pool {
        Pool { token: pool_push() }
    }
}

impl Drop for Pool {
    /// Pops the pool. A death unwinding (a test's captured one) leaves it
    /// pushed, as a death that ends the process does.
    fn drop(&mut self) {
        if !std::thread::panicking() {
            pool_pop(self.token);
        }
    }
}

thread_local! {
    /// A core thread's last-resort real pool ([`drain_idle`]); no destructor.
    static LAST_RESORT: Cell<Option<*mut c_void>> = const { Cell::new(None) };
}

/// A thread core started (a queue's worker, a named thread), outside any unit: pops its
/// last-resort real pool, releasing what was autoreleased on it outside any unit, and pushes
/// the next. A worker calls it once it has left its queue (as libdispatch's pool
/// around a worker's drain), a named thread at its start.
pub(crate) fn drain_idle() {
    drain_thread_end();
    LAST_RESORT.with(|l| l.set(Some(pool_push())));
}

/// A core thread's end, outside any unit: pops its last-resort real pool.
pub(crate) fn drain_thread_end() {
    if let Some(token) = LAST_RESORT.with(Cell::take) {
        pool_pop(token);
    }
}
