//! The GPU standing still, said in the log while it does ([`Standstill`]): one line at info once
//! no command buffer of the guest's completed for [`SAID_AFTER`] while one the GPU may run was
//! committed, with the oldest such buffer, its context and its age; and one more once one
//! completes again, with how long none did.
//!
//! A driver tells the host of a hung GPU only once something asks it, which has come 5 s after
//! the hang and 11 s after it; a VM that is ended before then leaves in its log what it stood
//! on. Work that runs as long, a compute kernel's, stands so too: the line says both.
//!
//! **What counts.** Each buffer of the guest's from its commit until its completion handler ran. A
//! buffer committed in parts (`decode::split`) counts from its last part's commit, and each of its
//! parts' completions is one of the GPU's too. A buffer that waits for an event as it is
//! committed, or stands on its queue behind one that does, may wait without end, as on Metal: it
//! is no work the GPU may run, and none of the oldest.
//!
//! **What it costs.** For each buffer two takes of a lock and two reads of the clock; for a part
//! one. The process's counts' thread looks at it (`open_wait::Look`), [`SAID_AFTER`] after the
//! first commit since it last had none to look at, and again as the oldest comes due: at most
//! once in that time.
//!
//! **The rate.** At most one such line every [`SAID_EVERY`], and one a standstill. It is no warn
//! line, which the logger writes once a boot: a compute kernel's long run would then hide a hang
//! after it.

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};
use std::time::Duration;

use reims_vgpu_graphics::open_wait::{self, Look, SAID_AFTER, SAID_EVERY};
use reims_vgpu_graphics::wire::RGFX_CONTEXT_OBJ_ID_SHIFT;
use reims_vgpu_vulkan::core::sync::Mutex;

/// A look this long past its time says that the host stood still, not the GPU: it slept, or the
/// VM was stopped.
const LATE: Duration = Duration::from_secs(1);

/// A command buffer of the guest's as it is committed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Committed {
    /// Its object id, whose bits from 40 are its context.
    pub(crate) buffer: u64,
    /// Its queue's object id.
    pub(crate) queue: u64,
    /// It waits for an event, or for one before it on its queue that does.
    pub(crate) waits: bool,
}

#[derive(Debug, Default)]
struct State {
    /// The number of the last buffer committed.
    last: u64,
    /// The buffers committed and not completed, each with when it was committed, by number.
    open: BTreeMap<u64, (Committed, u64)>,
    /// When the last of the GPU's completions came, and 0 before any.
    completed: u64,
    /// When it is looked at next, where it is to be.
    look: Option<u64>,
    /// The standstill said stands, since then.
    said: Option<u64>,
    /// When the last line went.
    last_said: Option<u64>,
}

impl State {
    /// The oldest buffer the GPU may run, and since when none completed while it could have.
    fn stands(&self) -> Option<(Committed, u64, u64)> {
        let (buffer, at) = self.open.values().find(|(buffer, _)| !buffer.waits)?;
        Some((*buffer, *at, self.completed.max(*at)))
    }
}

/// What says that the GPU stands still (the module doc).
#[derive(Debug, Default)]
pub(crate) struct Standstill(Mutex<State>);

/// Now, on the clock the looks go by.
fn now_ns() -> u64 {
    open_wait::after(Duration::ZERO)
}

fn ns(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

fn seconds(ns: u64) -> f64 {
    Duration::from_nanos(ns).as_secs_f64()
}

impl Standstill {
    /// One that the process's counts' thread looks at while it is there.
    pub(crate) fn watched() -> Arc<Standstill> {
        let stands: Arc<Standstill> = Arc::default();
        let look: Weak<Standstill> = Arc::downgrade(&stands);
        open_wait::look_at(look);
        stands
    }

    /// `buffer` is about to be committed: its number, for its completion.
    pub(crate) fn committed(&self, buffer: Committed) -> u64 {
        let (number, look) = self.committed_at(buffer, now_ns());
        if let Some(at) = look {
            open_wait::look_by(at);
        }
        number
    }

    /// [`Self::committed`] at `now`, and when it asks to be looked at, where it was not to be.
    fn committed_at(&self, buffer: Committed, now: u64) -> (u64, Option<u64>) {
        let mut state = self.0.lock();
        state.last += 1;
        let number = state.last;
        state.open.insert(number, (buffer, now));
        let look =
            (state.look.is_none() && !buffer.waits).then(|| now.saturating_add(ns(SAID_AFTER)));
        if look.is_some() {
            state.look = look;
        }
        (number, look)
    }

    /// The GPU completed the buffer of `number`, or a part of one with none yet.
    pub(crate) fn completed(&self, number: Option<u64>) {
        let (ended, look) = self.completed_at(number, now_ns());
        if let Some(line) = ended {
            log::info!(target: "reims_vgpu::graphics", "{line}");
        }
        if let Some(at) = look {
            open_wait::look_by(at);
        }
    }

    /// [`Self::completed`] at `now`: the line that a standstill said ended, and when it asks to be
    /// looked at, where it was not to be and buffers are left.
    fn completed_at(&self, number: Option<u64>, now: u64) -> (Option<String>, Option<u64>) {
        let mut state = self.0.lock();
        if let Some(number) = number {
            state.open.remove(&number);
        }
        state.completed = now;
        let ended = state.said.take().map(|since| {
            format!(
                "the GPU completes command buffers again, after {:.1} s with none completed",
                seconds(now.saturating_sub(since))
            )
        });
        let look = (state.look.is_none() && state.stands().is_some())
            .then(|| now.saturating_add(ns(SAID_AFTER)));
        if look.is_some() {
            state.look = look;
        }
        (ended, look)
    }

    /// A look at `now`: the line to write, where the GPU stands still and it was not said, and
    /// when to look next, `None` where nothing is to be said until another commit or completion.
    fn looked(&self, now: u64) -> (Option<String>, Option<u64>) {
        let mut state = self.0.lock();
        let Some(due) = state.look else {
            return (None, None);
        };
        // Another's look came first.
        if now < due {
            return (None, Some(due));
        }
        if now.saturating_sub(due) > ns(LATE) {
            state.look = Some(now.saturating_add(ns(SAID_AFTER)));
            state.completed = now;
            return (None, state.look);
        }
        state.look = None;
        let Some((oldest, at, since)) = state.stands() else {
            return (None, None);
        };
        if state.said.is_some() {
            return (None, None);
        }
        let from = since.saturating_add(ns(SAID_AFTER));
        let from =
            (state.last_said).map_or(from, |last| from.max(last.saturating_add(ns(SAID_EVERY))));
        if now < from {
            state.look = Some(from);
            return (None, state.look);
        }
        state.said = Some(since);
        state.last_said = Some(now);
        let line = format!(
            "the GPU completed no command buffer for {:.1} s with {} of the guest's committed: the \
             oldest it may run is {:#x} of context {} on queue {:#x}, committed {:.1} s ago. Its \
             work runs long, or the GPU has stopped",
            seconds(now.saturating_sub(since)),
            state.open.len(),
            oldest.buffer,
            oldest.buffer >> RGFX_CONTEXT_OBJ_ID_SHIFT,
            oldest.queue,
            seconds(now.saturating_sub(at))
        );
        (Some(line), None)
    }
}

impl Look for Standstill {
    fn look(&self, now: u64) -> Option<u64> {
        let (line, next) = self.looked(now);
        if let Some(line) = line {
            log::info!(target: "reims_vgpu::graphics", "{line}");
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;

    fn buffer(n: u64, waits: bool) -> Committed {
        Committed {
            buffer: 0x300_0000_0000 + n,
            queue: 0x300_0000_0001,
            waits,
        }
    }

    /// Two seconds with none completed are said once, by the oldest buffer; its end is said too,
    /// and the next standstill's line waits out the rate
    #[test]
    fn a_standstill_is_said_once_with_its_oldest_buffer() {
        let stands = Standstill::default();
        let (first, look) = stands.committed_at(buffer(0x10, false), 10 * S);
        assert_eq!(look, Some(12 * S));
        let (second, look) = stands.committed_at(buffer(0x11, false), 11 * S);
        assert_eq!(look, None, "one look is asked for already");
        assert_eq!(
            stands.looked(12 * S),
            (
                Some(
                    "the GPU completed no command buffer for 2.0 s with 2 of the guest's \
                     committed: the oldest it may run is 0x30000000010 of context 3 on queue \
                     0x30000000001, committed 2.0 s ago. Its work runs long, or the GPU has stopped"
                        .to_owned()
                ),
                None
            )
        );
        assert_eq!(stands.looked(14 * S), (None, None), "said once");
        let (ended, look) = stands.completed_at(Some(first), 21 * S);
        assert_eq!(
            ended.as_deref(),
            Some("the GPU completes command buffers again, after 11.0 s with none completed")
        );
        assert_eq!(look, Some(23 * S));
        assert_eq!(
            stands.looked(23 * S),
            (None, Some(72 * S)),
            "one line a minute"
        );
        assert_eq!(stands.completed_at(Some(second), 24 * S), (None, None));
        assert_eq!(stands.looked(72 * S), (None, None), "none is left");
    }

    /// Completions, a part's among them, put the look off, and a buffer that waits for an event is
    /// no standstill of the GPU's
    #[test]
    fn work_that_completes_or_waits_for_an_event_is_no_standstill() {
        let stands = Standstill::default();
        assert_eq!(stands.committed_at(buffer(1, true), S).1, None);
        assert_eq!(stands.committed_at(buffer(2, false), 2 * S).1, Some(4 * S));
        assert_eq!(stands.completed_at(None, 3 * S), (None, None));
        assert_eq!(stands.looked(4 * S), (None, Some(5 * S)));
        assert_eq!(stands.completed_at(Some(2), 4 * S + 1), (None, None));
        assert_eq!(
            stands.looked(5 * S),
            (None, None),
            "the one left waits for an event"
        );
    }

    /// A look far past its time is the host's own standstill, and is counted anew
    #[test]
    fn a_host_that_slept_is_not_the_gpu() {
        let stands = Standstill::default();
        stands.committed_at(buffer(1, false), S);
        assert_eq!(stands.looked(100 * S), (None, Some(102 * S)));
        assert!(stands.looked(102 * S).0.is_some());
    }
}
