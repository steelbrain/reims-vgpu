//! What each thread the device starts runs first ([`on_start`]): the host's, set once. reims-vgpu
//! sets it to keep the thread's whole name for its pacing line where the OS cuts the name it gives
//! the thread (Linux, at 15 bytes: every `reims-vgpu.graphics-…` name reads `reims-vgpu.grap`
//! there), and to ask the scheduler, as the threads on the guest's wake path do, for the shortest
//! CPU slice it grants on Linux and for the walk threads' QoS class on macOS.

use std::sync::OnceLock;

/// The host's function.
static ON_START: OnceLock<fn()> = OnceLock::new();

/// Each thread the device starts from now on calls `f` first: the control and refresh threads,
/// ring 0's lanes and each queue's service thread, a restored queue's among them. The first given
/// wins.
pub fn on_start(f: fn()) {
    let _ = ON_START.set(f);
}

/// Starts a thread of the device's, named `name`, that calls the host's function, where it set
/// one, then `body`. It has 8 MiB of stack, as every thread of reims-vgpu's that may call a
/// driver has (its `DRIVER_STACK`), since the host's side of a message runs on it.
#[expect(
    clippy::disallowed_types,
    reason = "every thread of the device's starts here"
)]
pub(crate) fn spawn(
    name: impl Into<String>,
    body: impl FnOnce() + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name(name.into())
        .stack_size(8 << 20)
        .spawn(move || {
            if let Some(f) = ON_START.get() {
                f();
            }
            body();
        })
}
