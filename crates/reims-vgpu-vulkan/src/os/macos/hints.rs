//! The scheduling hint a thread that walks the guest's command buffers ([`hint_walk_thread`]), and
//! one on the guest's wake path ([`ask_wake_slice`], "The wake path" below), gives macOS: the
//! user-initiated QoS class.
//!
//! A walk thread of the graphics device's lanes walks a command buffer's ops one after another, so
//! wherever the GPU keeps up its speed is the frame rate; it gives itself this hint as it starts
//! (`Threads::give_walk_hints`). A thread asks macOS for a QoS class of its own
//! (`pthread_set_qos_class_self_np`, `<pthread/qos.h>`), which the scheduler weighs where threads
//! contend for the CPU: the user-initiated class runs above the default class, the one a build or
//! any other process the user starts on the host runs at, and below the user-interactive class of
//! the host's own interface (`<sys/qos.h>`, read from the SDK). It is the class QEMU's HVF vCPU
//! threads ask for (`accel/hvf/hvf-accel-ops.c`), whose guest's commands the walks carry out: a
//! guest beside a host build keeps the CPU its frames take, and a busy guest, or several, cannot
//! take the CPU from the host's desktop.
//!
//! - **What is not given.** The relative priority within the class stays 0, the class's own; no
//!   policy or priority is set through `pthread_setschedparam`, which would take the thread out of
//!   the QoS classes for good; no CPU is chosen.
//! - **The threads the library starts** (a queue's worker, a named thread) run at the default
//!   class whatever their creator's: `pthread_create` gives a thread whose attributes name no
//!   class `QOS_CLASS_DEFAULT` (`<sys/qos.h>`; the tests read it back), so a walk thread passes
//!   its class to none of them and nothing drops it, where Linux's floor is inherited and dropped
//!   (`os/linux/hints.rs`). A lane's thread gives itself the hint as it starts. The runtime's
//!   threads that run handlers ask for it below; its others and the driver's are theirs.
//!
//! # The wake path
//!
//! A thread on the guest's wake path, where a late wake is a late frame or a late answer, asks for
//! the same class once, where it asks Linux for a short CPU slice (`os/linux/hints.rs`, "The wake
//! slice"). At the default class it waits its turn among a host build's threads, while the vCPUs
//! and the walks beside it go before them. These ask:
//! - the device's control thread, which answers the guest's messages, its ring 0 threads, which
//!   take its commands off the ring, its queues' threads, which serve them and post what they
//!   completed, and its refresh threads, whose vblanks pace the guest's frames
//!   (`reims_vgpu_graphics::threads::on_start`, which `reims-vgpu` sets);
//! - rt's submit thread, from the first scheduled handler it runs: it hands each command buffer to
//!   the driver, and its handlers post onto the guest's queues;
//! - rt's completion and host threads and the platform's `reims-vgpu.rt-handed-on`, from the first
//!   completed handler or notification each runs, which post the guest's completions and raise its
//!   interrupt.
//!
//! The compile, into-pages, decode, pool, video and diagnostics threads carry work no wake waits
//! for, and stay at the default class.
//!
//! The first hint's outcome is logged once for the walk threads and once for the wake path's.

use std::cell::Cell;

use crate::first_time;

/// The class a walk thread and a thread on the guest's wake path ask for: user-initiated, QEMU's
/// HVF vCPU threads' own.
const GUEST_CLASS: libc::qos_class_t = libc::qos_class_t::QOS_CLASS_USER_INITIATED;

thread_local! {
    /// Whether the calling thread asked for the wake path's class.
    static ASKED: Cell<bool> = const { Cell::new(false) };
}

/// Gives the calling thread, a walk thread, its scheduling hint (the module docs), at the class's
/// own relative priority. The first call logs what macOS took.
pub(crate) fn hint_walk_thread() {
    let line = ask_guest_class("walk");
    if first_time!() {
        log::info!("{line}");
    }
}

/// The calling thread, one on the guest's wake path, asks for the class the walk threads have (the
/// module docs, "The wake path"); a second call on the thread does nothing. The first call logs
/// what macOS took.
pub fn ask_wake_slice() {
    if ASKED.replace(true) {
        return;
    }
    let line = ask_guest_class("wake path");
    if first_time!() {
        log::info!("{line}");
    }
}

/// Asks [`GUEST_CLASS`] for the calling thread, one of the `which` threads: the line that says what
/// macOS took.
fn ask_guest_class(which: &str) -> String {
    // SAFETY: sets the calling thread's own class; it takes no pointer.
    match unsafe { libc::pthread_set_qos_class_self_np(GUEST_CLASS, 0) } {
        0 => format!("{which} threads run at the user-initiated QoS class"),
        e => format!(
            "{which} threads give the scheduler no hint: pthread_set_qos_class_self_np refused it \
             ({})",
            std::io::Error::from_raw_os_error(e)
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::core::platform::os::Threads;

    use super::super::threads::MacThreads;

    const WAIT: Duration = Duration::from_secs(10);

    /// `QOS_CLASS_USER_INITIATED`, `QOS_CLASS_DEFAULT` (`<sys/qos.h>`).
    const USER_INITIATED: u32 = 0x19;
    const DEFAULT: u32 = 0x15;

    /// The calling thread's QoS class and relative priority, as `pthread_get_qos_class_np` reads
    /// them.
    fn read_back() -> (u32, libc::c_int) {
        let mut class = 0u32;
        let mut priority: libc::c_int = 1;
        // SAFETY: the calling thread, and two live outputs: a `qos_class_t` is a `u32`.
        let rc = unsafe {
            libc::pthread_get_qos_class_np(
                libc::pthread_self(),
                (&raw mut class).cast::<libc::qos_class_t>(),
                &raw mut priority,
            )
        };
        assert_eq!(rc, 0, "{}", std::io::Error::from_raw_os_error(rc));
        (class, priority)
    }

    /// A thread the library starts runs at the default class until it gives itself the walk
    /// hint, then at the user-initiated class, at its relative priority 0
    #[test]
    fn a_walk_thread_runs_at_the_user_initiated_class() {
        let (tx, rx) = mpsc::channel();
        MacThreads::new().spawn(
            "reims-vgpu.walk",
            512 * 1024,
            Box::new(move || {
                let before = read_back();
                MacThreads::new().give_walk_hints();
                tx.send((before, read_back())).unwrap();
            }),
        );
        let (before, after) = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(before, (DEFAULT, 0));
        assert_eq!(after, (USER_INITIATED, 0));
    }

    /// A thread started from a walk thread runs at the default class, while the walk thread keeps
    /// its own
    #[test]
    fn a_thread_started_from_a_walk_thread_runs_at_the_default_class() {
        let (tx, rx) = mpsc::channel();
        MacThreads::new().spawn(
            "reims-vgpu.walk",
            512 * 1024,
            Box::new(move || {
                MacThreads::new().give_walk_hints();
                let plain_tx = tx.clone();
                MacThreads::new().spawn(
                    "reims-vgpu.ui",
                    512 * 1024,
                    Box::new(move || plain_tx.send(("plain", read_back())).unwrap()),
                );
                tx.send(("walk", read_back())).unwrap();
            }),
        );
        let mut seen: Vec<(&str, (u32, libc::c_int))> =
            (0..2).map(|_| rx.recv_timeout(WAIT).unwrap()).collect();
        seen.sort_by_key(|(who, _)| *who);
        assert_eq!(
            seen,
            [("plain", (DEFAULT, 0)), ("walk", (USER_INITIATED, 0))]
        );
    }

    /// A thread on the guest's wake path runs at the user-initiated class from its first ask, at
    /// its relative priority 0, and one it starts at the default class
    #[test]
    fn a_wake_path_thread_runs_at_the_user_initiated_class() {
        let (tx, rx) = mpsc::channel();
        MacThreads::new().spawn(
            "reims-vgpu.wake",
            512 * 1024,
            Box::new(move || {
                let before = read_back();
                super::ask_wake_slice();
                let asked = read_back();
                MacThreads::new().spawn(
                    "reims-vgpu.plain",
                    512 * 1024,
                    Box::new(move || tx.send((before, asked, read_back())).unwrap()),
                );
            }),
        );
        let seen = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(seen, ((DEFAULT, 0), (USER_INITIATED, 0), (DEFAULT, 0)));
    }
}
