//! The process's end: whether Windows ended its other threads, and stderr then.
//!
//! `ExitProcess` ends every thread but the one that calls it, wherever each is, and then runs the
//! DLLs' detaches, in which a DLL's exit handlers run: where the library is linked into a DLL, those
//! it registered run there. A program's own handlers run in the C library's `exit`, before
//! `ExitProcess`, while the other threads go on. A lock an ended thread held is never let go of, and
//! `WaitOnAddress`, which the locks here wait with, waits for it for good.

use std::fs::File;
use std::io::Write as _;
use std::mem::ManuallyDrop;
use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _};

#[link(name = "ntdll.dll", kind = "raw-dylib", modifiers = "+verbatim")]
unsafe extern "system" {
    /// Whether the process's exit ended its other threads and runs the DLLs' detaches.
    fn RtlDllShutdownInProgress() -> u8;
}

/// Whether the process's exit ended every thread but this one (the module docs).
pub(crate) fn threads_ended() -> bool {
    // SAFETY: it reads a flag of the loader's.
    unsafe { RtlDllShutdownInProgress() != 0 }
}

/// Writes `bytes` on stderr, in one write where the file takes them so, and past std's lock of it
/// once the other threads are ended, one of which may have held that. What the file does not take
/// is lost: there is nowhere else to say it.
pub(crate) fn write_stderr(bytes: &[u8]) {
    let mut stderr = std::io::stderr();
    if !threads_ended() {
        let _ = stderr.write_all(bytes);
        return;
    }
    // SAFETY: the process's own handle of stderr, null where it has none, which a write refuses;
    // it stays open, as the file never drops.
    let file = ManuallyDrop::new(unsafe { File::from_raw_handle(stderr.as_raw_handle()) });
    let _ = (&*file).write_all(bytes);
}
