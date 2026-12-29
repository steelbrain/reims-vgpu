//! In test builds, a process that would exit with a device of rt's live fails its test instead. rt
//! supports no `exit` with one live (metal2vulkan-runtime's README, "Quiesce and exit"): its own
//! threads and the driver's still run then, beside the driver's exit handlers, whatever this
//! library's threads do. A test that left one printed ok and its process then died of `SIGSEGV`, or
//! did not, by chance: on an RTX 2080 a test that had skipped itself took 5.51 s, as long as its
//! platform's drop then waited, and died so after it (**measured**, 1 of 5808 tests; that the drop
//! had given its device up is inferred, as nothing said so).
//!
//! Two places look:
//! - a platform's drop, which lets go of its device within [`BOUND`] (`super::RtPlatform`'s drop)
//!   and says what still held it;
//! - an exit handler ([`at_exit`]), which each device made registers after its driver was loaded,
//!   so that it runs before the driver's: any device this library made that is not torn down, a
//!   platform's that was never dropped among them. On Linux and macOS alone: Windows ends a
//!   process's other threads before the driver's DLL runs its own, and a test of reims-vgpu's
//!   exits there with the device of the process's platform (its `rt_test_end`). In a process run
//!   with `--exact` alone, as nextest runs each test, as reims-vgpu's `rt_test_end` is.
//!
//! Each writes one line on standard error, past libtest's capture, and ends the process with
//! `_exit` and a failed test's status, so no exit handler of the driver's runs.
//!
//! The library as a host links it has none of this: its host asks the quiesce ahead of the exit
//! whether it may exit (`RtPlatform`'s `quiesce`), and ends with `_exit` where it may not.

use std::io::Write as _;
use std::time::Duration;

/// How long a platform's drop waits for its device's let-go: as reims-vgpu's `rt_test_end`, under
/// nextest's limit for a test, 5 min, and past what a driver under a full run's load takes.
pub(super) const BOUND: Duration = Duration::from_secs(30);

/// The status of a failed test, libtest's.
pub(super) const FAILED: i32 = 101;

/// Ends the process as a failed test, its line `why`.
pub(super) fn fail(why: &str) -> ! {
    unsafe extern "C" {
        /// The C library's `_exit`, which ends the process with no exit handler run.
        safe fn _exit(status: i32) -> !;
    }
    let _ = writeln!(
        std::io::stderr(),
        "reims-vgpu: a test left an rt device live at its process's end: {why}"
    );
    _exit(FAILED)
}

#[cfg(unix)]
pub(super) use at_exit::made;

/// The look of the exit handler (the module docs).
#[cfg(unix)]
mod at_exit {
    use metal2vulkan_runtime::{Counters, Gauges};

    use crate::core::sync::Mutex;

    /// The devices made and not seen torn down since, each with its name.
    static MADE: Mutex<Vec<(String, Counters)>> = Mutex::new(Vec::new());

    /// Whether the device of `counters` is torn down: every gauge of rt's reads zero only then.
    fn torn_down(counters: &Counters) -> bool {
        counters.gauges() == Gauges::default()
    }

    /// A device `name` was made, whose counters are `counters`.
    pub(in super::super) fn made(name: &str, counters: Counters) {
        if !std::env::args_os().any(|arg| arg == "--exact") {
            return;
        }
        let mut made = MADE.lock();
        made.retain(|(_, counters)| !torn_down(counters));
        made.push((name.to_owned(), counters));
        // SAFETY: a function that takes nothing and never unwinds. Refused, the look is not taken.
        let _ = unsafe { libc::atexit(at_exit) };
    }

    extern "C" fn at_exit() {
        // A thread that makes a device now has the lock, and the device is live.
        let Some(made) = MADE.try_lock() else {
            super::fail("one was being made")
        };
        let live: Vec<String> = (made.iter())
            .filter(|(_, counters)| !torn_down(counters))
            .map(|(name, counters)| format!("{name} (rt's gauges of it {:?})", counters.gauges()))
            .collect();
        if !live.is_empty() {
            super::fail(&live.join(", "));
        }
    }
}
