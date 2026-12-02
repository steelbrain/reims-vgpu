//! What each thread the device starts runs first ([`on_start`]): the host's, set once. reims-vgpu
//! sets it to keep the thread's whole name for its pacing line where the OS cuts the name it
//! gives the thread (Linux, at 15 bytes: every `reims-vgpu.graphics-…` name reads
//! `reims-vgpu.grap` there). A diagnostic: what it does is free under the contract.

use std::sync::OnceLock;

/// The host's function.
static ON_START: OnceLock<fn()> = OnceLock::new();

/// Each thread the device starts from now on calls `f` first: the control and refresh threads,
/// ring 0's lanes and each queue's service thread. The first given wins.
pub fn on_start(f: fn()) {
    let _ = ON_START.set(f);
}

/// The calling thread, one the device started, calls the host's function, where it set one.
pub(crate) fn started() {
    if let Some(f) = ON_START.get() {
        f();
    }
}
