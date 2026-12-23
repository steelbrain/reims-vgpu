//! Locks: re-exports of `parking_lot`'s.
//!
//! Every timed wait on a `Condvar` goes through the platform's `Clock` (`Clock::wait_until`) so
//! tests run on virtual time (7.1).

pub use parking_lot::{
    Condvar, Mutex, MutexGuard, ReentrantMutex, ReentrantMutexGuard, RwLock, RwLockReadGuard,
    WaitTimeoutResult,
};
