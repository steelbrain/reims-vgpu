//! What each thread the device starts runs first ([`on_start`]): the host's, set once. reims-vgpu
//! sets it to keep the thread's whole name for its pacing line where the OS cuts the name it
//! gives the thread (Linux, at 15 bytes: every `reims-vgpu.graphics-…` name reads
//! `reims-vgpu.grap` there), and, on Linux, to ask the scheduler for the shortest CPU slice it
//! grants, as the threads on the guest's wake path do.

use std::sync::OnceLock;

/// The host's function.
static ON_START: OnceLock<fn()> = OnceLock::new();

/// Each thread the device starts from now on calls `f` first: the control and refresh threads,
/// ring 0's lanes and each queue's service thread, a restored queue's among them. The first given
/// wins.
pub fn on_start(f: fn()) {
    let _ = ON_START.set(f);
}

/// The stack of each thread the device starts: 8 MiB, as every thread of reims-vgpu's that may
/// call a driver has (its `DRIVER_STACK`), since the host's side of a message runs on them.
pub const DRIVER_STACK: usize = 8 << 20;

/// The calling thread, one the device started, calls the host's function, where it set one.
pub(crate) fn started() {
    if let Some(f) = ON_START.get() {
        f();
    }
}
