//! The lines the crate logs, kept for the tests that check them: a logger that keeps each line on
//! the thread that logged it, so tests on other threads do not mix theirs in.

use std::cell::RefCell;
use std::sync::OnceLock;

thread_local! {
    /// The lines this thread logged since its last [`start`].
    static LINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// The logger: every line, at every level.
struct Keep;

impl log::Log for Keep {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        LINES.with(|l| l.borrow_mut().push(record.args().to_string()));
    }

    fn flush(&self) {}
}

static KEEP: Keep = Keep;

/// Keeps this thread's lines from now on, from none; the logger is the process's from the first
/// call.
pub fn start() {
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    let installed = *INSTALLED.get_or_init(|| {
        let set = log::set_logger(&KEEP).is_ok();
        log::set_max_level(log::LevelFilter::Trace);
        set
    });
    assert!(installed, "another logger was the process's first");
    LINES.with(|l| l.borrow_mut().clear());
}

/// The lines this thread logged since [`start`].
pub fn lines() -> Vec<String> {
    LINES.with(|l| l.borrow().clone())
}
