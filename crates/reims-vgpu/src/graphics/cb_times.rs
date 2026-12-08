//! Each command buffer's take and its completion's answer in the host's log, a line each at debug,
//! so a reader can sum where a guest's time goes: the host's time with a buffer, from its take to
//! its answer, and the guest's gap, from an answer to its queue's next take. A diagnostic: which
//! lines the host writes is free under the contract, and the stamps change nothing the guest or
//! the host observes.
//!
//! - **The take**: `command buffer taken: context C queue Q seqno S at T us`, as the host takes a
//!   queue's `COMMAND_BUFFER` off its ring ([`super::GraphicsControl`]'s `handle_stage3`), before
//!   it waits for anything (a no-copy buffer of its context being made on the surface worker, a
//!   pipeline still compiling).
//! - **The answer**: `command buffer answered: context C queue Q seqno S at T us`, once its
//!   `CB_COMPLETE` is written onto its queue's completion ring, on the thread that writes it: a
//!   completion's post, one posted at its decode, or a failure's. Where the completion gives the
//!   GPU's run (`gpu_start_ns` not 0, `gpu_end_ns` no earlier), the line goes on `, GPU from G us
//!   for R us`: its start as the completion gives it, on the clock the rt platform times the GPU
//!   on, which need not be T's (on Linux rt's `CLOCK_MONOTONIC`, where T is the platform's
//!   `CLOCK_BOOTTIME`), and its length (for a buffer committed in parts, its parts' GPU time
//!   summed).
//! - Q is the queue's object id, C the context its high bits name, S the buffer's seqno on its
//!   queue's ring, and T the platform's monotonic clock in microseconds, the same clock for both
//!   lines.
//! - **Asked for by name**: [`start`] turns the stamps on only where `REIMS_VGPU_LOG` names the
//!   target itself at debug as the first decoder is made
//!   (`reims_vgpu_vulkan::core::logging::names`), as `decode::work` does. Off, a stamp costs one
//!   relaxed load.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::wire::RGFX_CONTEXT_OBJ_ID_SHIFT;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;

/// The log target of the lines, at debug, which the filter names to start them ([`start`]).
pub(crate) const TARGET: &str = "reims_vgpu::cb_times";

/// Whether the stamps are on ([`start`]).
static ON: AtomicBool = AtomicBool::new(false);

/// The platform's monotonic clock in nanoseconds, kept by [`start`] where the stamps are on.
static CLOCK: OnceLock<Box<dyn Fn() -> u64 + Send + Sync>> = OnceLock::new();

/// Turns the stamps on (the module docs), once, where the filter names the target at debug and its
/// lines are written, timed on `platform`'s monotonic clock.
pub(crate) fn start<P: Platform>(platform: &Arc<P>) {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if !(reims_vgpu_vulkan::core::logging::names(TARGET, log::Level::Debug)
            && log::log_enabled!(target: TARGET, log::Level::Debug))
        {
            return;
        }
        let platform = Arc::clone(platform);
        let clock: Box<dyn Fn() -> u64 + Send + Sync> =
            Box::new(move || platform.clock().now_mono().as_nanos());
        if CLOCK.set(clock).is_ok() {
            ON.store(true, Ordering::Relaxed);
        }
    });
}

/// Whether the stamps are on: one relaxed load.
pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The line of the host's take of the `COMMAND_BUFFER` of seqno `seqno` off the ring of queue
/// `queue`, where the stamps are on.
pub(crate) fn taken(queue: Option<u64>, seqno: u64) {
    stamp("taken", queue, seqno);
}

/// The line of the answer of the command buffer of seqno `seqno` on queue `queue`, its
/// `CB_COMPLETE` written with the GPU's run `gpu` (its `gpu_start_ns` and `gpu_end_ns`; 0 and 0
/// for none), where the stamps are on.
pub(crate) fn answered(queue: Option<u64>, seqno: u64, gpu: (u64, u64)) {
    if !on() {
        return;
    }
    let (Some(queue), Some(clock)) = (queue, CLOCK.get()) else {
        return;
    };
    let mut text = line("answered", queue, seqno, clock());
    text.push_str(&ran(gpu));
    log::debug!(target: TARGET, "{text}");
}

/// The GPU's run `gpu` (start and end, in nanoseconds of the clock the completion's times are
/// on), as an answer's line ends with it (the module docs); empty where the completion gives none.
fn ran((start, end): (u64, u64)) -> String {
    if start == 0 || end < start {
        return String::new();
    }
    format!(
        ", GPU from {} us for {:.1} us",
        start / 1_000,
        (end - start) as f64 / 1e3
    )
}

/// The line `command buffer <what>: ...` of the buffer of seqno `seqno` on queue `queue`, stamped
/// now, where the stamps are on and the buffer is a queue's.
fn stamp(what: &str, queue: Option<u64>, seqno: u64) {
    if !on() {
        return;
    }
    let (Some(queue), Some(clock)) = (queue, CLOCK.get()) else {
        return;
    };
    log::debug!(target: TARGET, "{}", line(what, queue, seqno, clock()));
}

/// The line of the buffer of seqno `seqno` on queue `queue` that `what` names, at `ns`
/// nanoseconds of the monotonic clock (the module docs).
fn line(what: &str, queue: u64, seqno: u64, ns: u64) -> String {
    format!(
        "command buffer {what}: context {} queue {queue:#x} seqno {seqno} at {} us",
        queue >> RGFX_CONTEXT_OBJ_ID_SHIFT,
        ns / 1_000
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_vulkan::core::testkit::FakePlatform;

    /// A line names the buffer's context, by its queue's object id's high bits, its queue, its
    /// seqno and the clock in microseconds
    #[test]
    fn a_line_names_the_context_queue_seqno_and_microseconds() {
        assert_eq!(
            super::line("taken", (3 << 40) | 5, 9, 12_345_678),
            "command buffer taken: context 3 queue 0x30000000005 seqno 9 at 12345 us"
        );
    }

    /// An answer's line ends with the GPU's run where the completion gives one, and with nothing
    /// where its start is 0 or its end before it
    #[test]
    fn an_answer_s_line_ends_with_the_gpu_s_run_where_the_completion_gives_it() {
        assert_eq!(
            super::ran((5_000_000, 5_012_345)),
            ", GPU from 5000 us for 12.3 us"
        );
        assert_eq!(super::ran((0, 0)), "");
        assert_eq!(super::ran((7_000, 6_000)), "");
    }

    /// Where the log does not name the target, the stamps stay off and write no line
    #[test]
    fn the_stamps_are_off_unless_the_log_names_their_target() {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        super::start(&Arc::new(FakePlatform::new()));
        assert!(!super::on(), "the test's log names no target");
        super::taken(Some(1 << 40), 7);
        super::answered(Some(1 << 40), 7, (1_000, 2_000));
        let ours = (logs.take().into_iter()).filter(|(_, target, _)| target == super::TARGET);
        assert_eq!(ours.count(), 0, "no line");
    }
}
