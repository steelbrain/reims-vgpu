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
//! **One context's.** The GPU's completions are every process's, so an app whose work never ends is
//! hidden behind a desktop that goes on drawing. So each context is looked at alone too: once no
//! command buffer of its own completed for [`SAID_AFTER`] while the GPU may run one, a line names
//! it with its oldest such buffer, and one more says when it completes again. A context's first
//! is said, and every one is counted ([`CONTEXT_CODE`]). While the whole GPU stands still that
//! line is the GPU's alone.
//!
//! **What it costs.** For each buffer two takes of a lock and two reads of the clock; for a part
//! one, and a look-up of its context under it. The process's counts' thread looks at it
//! (`open_wait::Look`), [`SAID_AFTER`] after the first commit since it last had none to look at,
//! and again as the oldest comes due: at most once in that time.
//!
//! **The rate.** At most one such line every [`SAID_EVERY`], and one a standstill. It is no warn
//! line, which the logger writes once a boot: a compute kernel's long run would then hide a hang
//! after it.

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};
use std::time::Duration;

use reims_vgpu_graphics::open_wait::{self, Look, SAID_AFTER, SAID_EVERY};
use reims_vgpu_graphics::wire::RGFX_CONTEXT_OBJ_ID_SHIFT;
use reims_vgpu_vulkan::answer::count_measure_by;
use reims_vgpu_vulkan::core::sync::Mutex;

/// The code of the times a context completed none of its command buffers for [`SAID_AFTER`] while
/// others' completed. No degradation.
pub(crate) const CONTEXT_CODE: &str = "context-standstills";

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

impl Committed {
    /// Its context.
    fn context(&self) -> u32 {
        // The bits above the shift are the context's 24.
        (self.buffer >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32
    }
}

/// A context's own command buffers ([`Standstill`], "One context's").
#[derive(Debug, Default)]
struct Own {
    /// When the last of its completions came, and 0 before any.
    completed: u64,
    /// It stands still since then, and whether a line said so.
    stands: Option<(u64, bool)>,
    /// A line said so once, so none does again.
    named: bool,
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
    /// Each context's own, from its first commit to its close.
    contexts: BTreeMap<u32, Own>,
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

    /// The contexts that newly stand still by themselves at `now`: the line of each one's first,
    /// how many they are, and when the next one would.
    fn contexts_stand(&mut self, now: u64) -> (Vec<String>, u64, Option<u64>) {
        let mut oldest: BTreeMap<u32, (Committed, u64)> = BTreeMap::new();
        for (buffer, at) in self.open.values().filter(|(buffer, _)| !buffer.waits) {
            oldest.entry(buffer.context()).or_insert((*buffer, *at));
        }
        let (mut lines, mut stand, mut next) = (Vec::new(), 0, None);
        for (context, (buffer, at)) in oldest {
            // A closed one's close says what it waits for.
            let Some(own) = self.contexts.get_mut(&context) else {
                continue;
            };
            if own.stands.is_some() {
                continue;
            }
            let since = own.completed.max(at);
            let from = since.saturating_add(ns(SAID_AFTER));
            if now < from {
                next = Some(next.map_or(from, |next: u64| next.min(from)));
                continue;
            }
            let first = !std::mem::replace(&mut own.named, true);
            own.stands = Some((since, first));
            stand += 1;
            if first {
                lines.push(format!(
                    "context {context} completed no command buffer for {:.1} s while others' \
                     completed: the oldest of its own the GPU may run is {:#x} on queue {:#x}, \
                     committed {:.1} s ago. Its work runs long, or never ends",
                    seconds(now.saturating_sub(since)),
                    buffer.buffer,
                    buffer.queue,
                    seconds(now.saturating_sub(at))
                ));
            }
        }
        (lines, stand, next)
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
        state.contexts.entry(buffer.context()).or_default();
        let look =
            (state.look.is_none() && !buffer.waits).then(|| now.saturating_add(ns(SAID_AFTER)));
        if look.is_some() {
            state.look = look;
        }
        (number, look)
    }

    /// `context` closed: its close says what it still waits for.
    pub(crate) fn closed(&self, context: u32) {
        self.0.lock().contexts.remove(&context);
    }

    /// The GPU completed the buffer of `number`, or, with none, a part of one of the context
    /// `part_of`, where it is one's.
    pub(crate) fn completed(&self, number: Option<u64>, part_of: Option<u32>) {
        let (ended, look) = self.completed_at(number, part_of, now_ns());
        for line in ended {
            log::info!(target: "reims_vgpu::graphics", "{line}");
        }
        if let Some(at) = look {
            open_wait::look_by(at);
        }
    }

    /// [`Self::completed`] at `now`: the lines that a standstill said ended, and when it asks to be
    /// looked at, where it was not to be by then and buffers are left.
    fn completed_at(
        &self,
        number: Option<u64>,
        part_of: Option<u32>,
        now: u64,
    ) -> (Vec<String>, Option<u64>) {
        let mut state = self.0.lock();
        let whole = number.and_then(|number| state.open.remove(&number));
        let context = whole.map(|(buffer, _)| buffer.context()).or(part_of);
        state.completed = now;
        let gpu = state.said.take().map(|since| {
            format!(
                "the GPU completes command buffers again, after {:.1} s with none completed",
                seconds(now.saturating_sub(since))
            )
        });
        let own = context.and_then(|context| {
            let own = state.contexts.get_mut(&context)?;
            own.completed = now;
            let (since, _) = own.stands.take().filter(|&(_, said)| said)?;
            Some(format!(
                "context {context} completes command buffers again, after {:.1} s with none \
                 completed",
                seconds(now.saturating_sub(since))
            ))
        });
        let ended = gpu.into_iter().chain(own).collect();
        // Sooner than the minute the GPU's own next line may wait for: a context's does not.
        let by = now.saturating_add(ns(SAID_AFTER));
        let look = (state.look.is_none_or(|at| at > by) && state.stands().is_some()).then_some(by);
        if look.is_some() {
            state.look = look;
        }
        (ended, look)
    }

    /// A look at `now`: the lines to write, where the GPU stands still and it was not said, or
    /// contexts do by themselves, and when to look next, `None` where nothing is to be said until
    /// another commit or completion.
    fn looked(&self, now: u64) -> (Vec<String>, Option<u64>) {
        let none = Vec::new;
        let mut state = self.0.lock();
        let Some(due) = state.look else {
            return (none(), None);
        };
        // Another's look came first.
        if now < due {
            return (none(), Some(due));
        }
        if now.saturating_sub(due) > ns(LATE) {
            state.look = Some(now.saturating_add(ns(SAID_AFTER)));
            state.completed = now;
            for own in state.contexts.values_mut() {
                own.completed = now;
            }
            return (none(), state.look);
        }
        state.look = None;
        let Some((oldest, at, since)) = state.stands() else {
            return (none(), None);
        };
        if state.said.is_some() {
            return (none(), None);
        }
        let from = since.saturating_add(ns(SAID_AFTER));
        if now < from {
            // The GPU goes on: those of one context may stand all the same.
            let (lines, stand, next) = state.contexts_stand(now);
            state.look = Some(next.map_or(from, |next| next.min(from)));
            count_measure_by(CONTEXT_CODE, stand);
            return (lines, state.look);
        }
        let from =
            (state.last_said).map_or(from, |last| from.max(last.saturating_add(ns(SAID_EVERY))));
        if now < from {
            state.look = Some(from);
            return (none(), state.look);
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
            oldest.context(),
            oldest.queue,
            seconds(now.saturating_sub(at))
        );
        (vec![line], None)
    }
}

impl Look for Standstill {
    fn look(&self, now: u64) -> Option<u64> {
        let (lines, next) = self.looked(now);
        for line in lines {
            log::info!(target: "reims_vgpu::graphics", "{line}");
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::counted;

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
                vec![
                    "the GPU completed no command buffer for 2.0 s with 2 of the guest's \
                     committed: the oldest it may run is 0x30000000010 of context 3 on queue \
                     0x30000000001, committed 2.0 s ago. Its work runs long, or the GPU has stopped"
                        .to_owned()
                ],
                None
            )
        );
        assert_eq!(stands.looked(14 * S), (vec![], None), "said once");
        let (ended, look) = stands.completed_at(Some(first), None, 21 * S);
        assert_eq!(
            ended,
            ["the GPU completes command buffers again, after 11.0 s with none completed"]
        );
        assert_eq!(look, Some(23 * S));
        assert_eq!(
            stands.looked(23 * S),
            (vec![], Some(72 * S)),
            "one line a minute"
        );
        assert_eq!(
            stands.completed_at(Some(second), None, 24 * S),
            (vec![], None)
        );
        assert_eq!(stands.looked(72 * S), (vec![], None), "none is left");
    }

    /// Completions, a part's among them, put the look off, and a buffer that waits for an event is
    /// no standstill of the GPU's
    #[test]
    fn work_that_completes_or_waits_for_an_event_is_no_standstill() {
        let stands = Standstill::default();
        assert_eq!(stands.committed_at(buffer(1, true), S).1, None);
        assert_eq!(stands.committed_at(buffer(2, false), 2 * S).1, Some(4 * S));
        assert_eq!(stands.completed_at(None, Some(3), 3 * S), (vec![], None));
        assert_eq!(stands.looked(4 * S), (vec![], Some(5 * S)));
        assert_eq!(
            stands.completed_at(Some(2), None, 4 * S + 1),
            (vec![], None)
        );
        assert_eq!(
            stands.looked(5 * S),
            (vec![], None),
            "the one left waits for an event"
        );
    }

    /// A look far past its time is the host's own standstill, and is counted anew
    #[test]
    fn a_host_that_slept_is_not_the_gpu() {
        let stands = Standstill::default();
        stands.committed_at(buffer(1, false), S);
        assert_eq!(stands.looked(100 * S), (vec![], Some(102 * S)));
        assert_eq!(stands.looked(102 * S).0.len(), 1);
    }

    /// A buffer of context `context`'s.
    fn of(context: u64, n: u64) -> Committed {
        Committed {
            buffer: (context << RGFX_CONTEXT_OBJ_ID_SHIFT) + n,
            queue: (context << RGFX_CONTEXT_OBJ_ID_SHIFT) + 1,
            waits: false,
        }
    }

    /// Context 1, a desktop, completes a buffer each half second from `from` to `to` halves, the
    /// looks as the counts' thread makes them: the lines of all.
    fn drawing(stands: &Standstill, from: u64, to: u64) -> Vec<String> {
        (from..to)
            .flat_map(|half| {
                let now = half * S / 2;
                let (number, _) = stands.committed_at(of(1, half), now);
                let (mut lines, _) = stands.looked(now);
                lines.extend(stands.completed_at(Some(number), None, now + S / 10).0);
                lines
            })
            .collect()
    }

    /// An app whose work never ends is said while the desktop goes on, once and with its oldest
    /// buffer, and so is its end; its next standstill is counted alone
    #[test]
    fn a_context_that_stands_while_others_go_on_is_said_once() {
        let stands = Standstill::default();
        let before = counted(CONTEXT_CODE);
        assert_eq!(drawing(&stands, 2, 20), [""; 0]);
        let (stuck, _) = stands.committed_at(of(20, 0x11), 10 * S);
        stands.committed_at(of(20, 0x12), 11 * S);
        let lines = drawing(&stands, 23, 120);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].starts_with("context 20 completed no command buffer for ")
                && lines[0].contains(
                    " while others' completed: the oldest of its own the GPU may run is \
                     0x140000000011 on queue 0x140000000001, committed "
                ),
            "{lines:?}"
        );
        assert_eq!(counted(CONTEXT_CODE), before + 1);
        assert_eq!(
            stands.completed_at(Some(stuck), None, 60 * S).0,
            ["context 20 completes command buffers again, after 50.0 s with none completed"]
        );
        let lines = drawing(&stands, 121, 140);
        assert_eq!(lines, [""; 0], "its second is counted alone");
        assert_eq!(counted(CONTEXT_CODE), before + 2);
        assert_eq!(stands.completed_at(None, Some(20), 71 * S).0, [""; 0]);
    }

    /// While the whole GPU stands still the line is the GPU's alone, and a context's comes where
    /// the others go on without it, though the GPU's own next waits out its minute
    #[test]
    fn a_gpu_that_stands_names_no_context_beside() {
        let stands = Standstill::default();
        let (desktop, _) = stands.committed_at(of(1, 5), 10 * S);
        stands.committed_at(of(20, 0x11), 10 * S);
        let (lines, _) = stands.looked(12 * S);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with("the GPU completed no command buffer for 2.0 s with 2 "));
        let (lines, look) = stands.completed_at(Some(desktop), None, 13 * S);
        assert_eq!((lines.len(), look), (1, Some(15 * S)));
        let lines = drawing(&stands, 27, 40);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("context 20 completed no command buffer for "));
    }

    /// A closed context is not said: its close says what it waits for
    #[test]
    fn a_closed_context_is_not_said() {
        let stands = Standstill::default();
        stands.committed_at(of(20, 0x11), 10 * S);
        stands.closed(20);
        assert_eq!(drawing(&stands, 21, 60), [""; 0]);
    }
}
