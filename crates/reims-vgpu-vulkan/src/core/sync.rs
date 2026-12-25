//! Locks: re-exports of `parking_lot`'s.
//!
//! Every timed wait on a `Condvar` goes through the platform's `Clock` (`Clock::wait_until`) so
//! tests run on virtual time (7.1).

pub use parking_lot::{
    Condvar, Mutex, MutexGuard, ReentrantMutex, ReentrantMutexGuard, RwLock, RwLockReadGuard,
    WaitTimeoutResult,
};

/// Locks `mutex`; or, where the system ended the process's other threads
/// (`crate::os::threads_ended`), whose locks nobody lets go of, only if none of them held it, and
/// `None` if one did: for what the process's exit writes.
///
/// One wait without a bound is left there: a lock that was free may still have an ended thread
/// parked on it, and letting go of it then takes parking_lot's own lock of its waiters, which an
/// ended thread may hold too. The locks taken here are held for a few instructions and seldom
/// waited for; the log's queue, which its writer waits for at each line, never lets go of its own
/// (`logging::writer`).
pub fn lock_unless_orphaned<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    if crate::os::threads_ended() {
        mutex.try_lock()
    } else {
        Some(mutex.lock())
    }
}
