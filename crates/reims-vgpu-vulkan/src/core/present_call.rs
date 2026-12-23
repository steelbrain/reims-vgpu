//! The window system's call that takes a window's frame, `vkQueuePresentKHR`, said in the log
//! while it stands. The call runs under the runtime's one queue lock, which every submission of
//! the guest's work takes, and has no bound of its own: while a driver holds it the guest's
//! picture stands still, though its sound and the pointer go on. A line at info says so once the
//! call has run for [`SAID_AFTER`], with the present mode, and one with its whole time once it
//! returns, or the log ends on the first where it never does.
//!
//! The thread in the call can say nothing, so a display's refresh thread looks ([`say_standing`]),
//! which wakes while a present of the guest is owed its answer. A look costs two loads where no
//! call is under way. The calls are one at a time, as the lock they run under is. After a line the
//! next is of a call begun [`SAID_EVERY`] later at the earliest, so a driver that holds every
//! frame does not fill the log.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crate::core::trace;

/// How long the call runs before it is said.
const SAID_AFTER: Duration = Duration::from_secs(2);

/// How long after the start of a call that was said the next said may start.
const SAID_EVERY: Duration = Duration::from_secs(60);

/// When the last call began, on the trace's clock; 0 before the first.
static BEGAN: AtomicU64 = AtomicU64::new(0);
/// [`BEGAN`] of the last call that returned.
static RETURNED: AtomicU64 = AtomicU64::new(0);
/// Whether the last call's swapchain presents with MAILBOX (else FIFO).
static MAILBOX: AtomicBool = AtomicBool::new(false);
/// [`BEGAN`] of the last call said.
static SAID: AtomicU64 = AtomicU64::new(0);

fn ns(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

fn seconds(ns: u64) -> f64 {
    Duration::from_nanos(ns).as_secs_f64()
}

/// A call under way.
#[must_use = "the call is under way until it is ended"]
#[derive(Debug)]
pub struct Call(u64);

/// A call begins now, on a swapchain that presents with MAILBOX (`mailbox`), else FIFO.
pub fn begin(mailbox: bool) -> Call {
    let now = trace::now();
    MAILBOX.store(mailbox, Ordering::Relaxed);
    BEGAN.store(now, Ordering::Release);
    Call(now)
}

impl Call {
    /// The call returned: how long it took, where a line said that it stood, for
    /// [`say_returned`].
    pub fn end(self) -> Option<Duration> {
        RETURNED.store(self.0, Ordering::Release);
        (SAID.load(Ordering::Acquire) == self.0 && self.0 != 0)
            .then(|| Duration::from_nanos(trace::now().saturating_sub(self.0)))
    }
}

/// Says that a call returned, where one said to stand did ([`Call::end`]): with no lock held.
pub fn say_returned(took: Option<Duration>) {
    if let Some(took) = took {
        log::info!(
            target: "reims_vgpu::graphics",
            "the window system took the window's frame after {:.1} s: the guest's GPU work goes on",
            took.as_secs_f64()
        );
    }
}

/// Says the call under way in the log, once it has run for [`SAID_AFTER`]. Waits for nothing.
pub fn say_standing() {
    let began = BEGAN.load(Ordering::Acquire);
    if RETURNED.load(Ordering::Acquire) == began {
        return;
    }
    let open = trace::now().saturating_sub(began);
    let said = SAID.load(Ordering::Acquire);
    if open < ns(SAID_AFTER)
        || (said != 0 && began.saturating_sub(said) < ns(SAID_EVERY))
        || (SAID.compare_exchange(said, began, Ordering::AcqRel, Ordering::Acquire)).is_err()
    {
        return;
    }
    let mode = if MAILBOX.load(Ordering::Relaxed) {
        "MAILBOX"
    } else {
        "FIFO"
    };
    log::info!(
        target: "reims_vgpu::graphics",
        "the window system holds a window's frame for {:.1} s so far, in vkQueuePresentKHR with \
         {mode}: none of the guest's GPU work starts until it returns",
        seconds(open)
    );
}

/// Whether a call was made, and the last one returned.
#[cfg(test)]
pub(crate) fn made_and_returned() -> bool {
    let began = BEGAN.load(Ordering::Acquire);
    began != 0 && RETURNED.load(Ordering::Acquire) == began
}
