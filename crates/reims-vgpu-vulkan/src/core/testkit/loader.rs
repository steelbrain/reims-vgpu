//! The dynamic loader's lock, held as a `dlopen` that waits for the disk holds it ([`hold`]): what
//! needs it meanwhile, a thread's birth or its first use of a thread-local variable with a
//! destructor, waits until it is let go of.

// Architecture 17.3, the testkit: the calls of libc's that hold the loader.
#![allow(unsafe_code)]
// A test harness reports failure by panicking (17.4: test-only code, as `testkit::capture`).
#![allow(clippy::panic, clippy::unwrap_used)]

use std::ffi::CString;
use std::fs::File;
use std::os::unix::ffi::OsStrExt as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::core::sync::Mutex;

/// The longest the loader is held. A test that waits for it, which it is to show it doesn't, then
/// goes on and fails as it lets go ([`LoaderHeld`]'s drop), where it would hang.
const LONGEST: Duration = Duration::from_secs(20);

/// The loader's lock, held until this drops, and [`LONGEST`] at most.
#[must_use = "the loader is let go of as this drops"]
pub struct LoaderHeld {
    /// The pipe's end the loader reads for: closed, it ends the `dlopen`.
    disk: Arc<Mutex<Option<File>>>,
    /// Tells the thread that lets go after [`LONGEST`] to end.
    let_go: Arc<AtomicBool>,
    loading: Option<std::thread::JoinHandle<()>>,
    pipe: PathBuf,
}

/// Holds the loader's lock: a thread of its own has the loader open a pipe in place of a library's
/// file, whose first bytes it waits for as it waits for a slow disk's. The caller's thread does not
/// wait for the lock afterwards, in a wait of the test's own say: it is as one that has called into
/// the library before.
pub fn hold() -> LoaderHeld {
    drop(crate::core::work::enter_ours());
    let pipe = std::env::temp_dir().join(format!("rvg-loader-{}", std::process::id()));
    let name = CString::new(pipe.as_os_str().as_bytes()).unwrap();
    // SAFETY: a path that ends in a NUL.
    let made = unsafe { libc::mkfifo(name.as_ptr(), 0o600) };
    assert_eq!(made, 0, "{}", std::io::Error::last_os_error());
    let (disk, let_go) = (Arc::new(Mutex::new(None)), Arc::new(AtomicBool::new(false)));
    let born = Arc::new(AtomicBool::new(false));
    let (at_most, end, told) = (Arc::clone(&disk), Arc::clone(&let_go), Arc::clone(&born));
    #[allow(clippy::disallowed_methods)] // a test's own thread
    std::thread::spawn(move || {
        told.store(true, Ordering::Release);
        let step = Duration::from_millis(50);
        for _ in 0..LONGEST.as_millis() / step.as_millis() {
            std::thread::sleep(step);
            if end.load(Ordering::Acquire) {
                return;
            }
        }
        drop(at_most.lock().take());
    });
    while !born.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(1));
    }
    #[allow(clippy::disallowed_methods)] // a test's own thread
    let loading = std::thread::spawn(move || {
        // SAFETY: a path that ends in a NUL; what lies there is no library, and none is loaded.
        let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
        assert!(library.is_null());
    });
    // The pipe opens for a writer that does not wait once a reader has it, the loader.
    let opened = loop {
        let mut options = File::options();
        options.write(true).custom_flags(libc::O_NONBLOCK);
        match options.open(&pipe) {
            Ok(disk) => break disk,
            Err(error) if error.raw_os_error() == Some(libc::ENXIO) => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(error) => panic!("the loader's pipe: {error}"),
        }
    };
    *disk.lock() = Some(opened);
    LoaderHeld {
        disk,
        let_go,
        loading: Some(loading),
        pipe,
    }
}

impl Drop for LoaderHeld {
    fn drop(&mut self) {
        self.let_go.store(true, Ordering::Release);
        let held = self.disk.lock().take().is_some();
        if let Some(loading) = self.loading.take() {
            let _ = loading.join();
        }
        let _ = std::fs::remove_file(&self.pipe);
        if !held && !std::thread::panicking() {
            panic!("the test waited for the loader, for {LONGEST:?}");
        }
    }
}
