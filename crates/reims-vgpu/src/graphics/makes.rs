//! The guest's pipeline states' creates and ends, the last of them, kept in memory for a lost
//! device's report ([`Makes`]): a diagnostic, of which the guest sees nothing.
//!
//! At a loss rt names the pipeline states of the command buffers not complete, each by the guest's
//! id, which is its tag, and how the driver made them. This keeps what rt does not know: for each
//! create of a render, mesh or compute pipeline state, its id, whose bits from 40 are its context;
//! its description (`decode::describe`: its formats, its layout and its functions, each by a key
//! that is equal in every run, never by a name of the guest's); and whether a state of the same
//! content lived, so the driver had nothing to compile (`super::compile`, "An equal create"); and
//! the guest's destroys of such states and the closes of its contexts; each with its time, on the
//! wall clock.
//!
//! **What it costs.** One take of a lock for each create, destroy and close, and a create's
//! description's copy; nothing for a command buffer, an encoder or a draw. It keeps the last
//! [`KEPT`] of them all, and writes no line before a loss.

use std::collections::VecDeque;
use std::time::Duration;

use reims_vgpu_graphics::wire::RGFX_CONTEXT_OBJ_ID_SHIFT;
use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;
use reims_vgpu_vulkan::core::sync::Mutex;

/// The creates, destroys and closes kept: the last ones. A driver has told of a loss 11 s after the
/// GPU stopped, and a guest that starts its desktop made 102 states in one second: as many made
/// and destroyed all that time leave the entries before the stop kept.
const KEPT: usize = 4096;

/// How long before the last completion the creates, destroys and closes a loss lists begin.
const BEFORE: Duration = Duration::from_secs(3);

/// How long after it they end: what the GPU was given last it ran by then, or had stopped.
const AFTER: Duration = Duration::from_secs(1);

/// What the guest did.
#[derive(Debug, PartialEq, Eq)]
enum Did {
    /// Created the pipeline state `id`, described as `what`, a state of its content living or not.
    Created { id: u64, what: String, again: bool },
    /// Destroyed the pipeline state of this id.
    Destroyed(u64),
    /// Closed this context, with every object of its.
    Closed(u32),
}

impl Did {
    /// The entry as a line says it, done at `at`, as the line gives the time.
    fn text(&self, at: &str) -> String {
        let of = |id: u64| {
            let context = id >> RGFX_CONTEXT_OBJ_ID_SHIFT;
            format!("pipeline state {id:#x} of context {context}")
        };
        match self {
            Did::Created { id, what, again } => {
                let again = if *again {
                    ", as one that lived"
                } else {
                    ", new"
                };
                format!("{} created at {at}{again}: {what}", of(*id))
            }
            Did::Destroyed(id) => format!("{} destroyed at {at}", of(*id)),
            Did::Closed(context) => format!("context {context} closed at {at}"),
        }
    }
}

/// The last creates and ends of a decoder's pipeline states (the module doc), each with its time
/// in nanoseconds since 1970, the oldest first.
#[derive(Debug, Default)]
pub(crate) struct Makes(Mutex<VecDeque<(u64, Did)>>);

/// Now, on the wall clock.
pub(super) fn now() -> u64 {
    reims_vgpu_vulkan::os::OsClock::new().now_wall().as_nanos()
}

impl Makes {
    /// The pipeline state `id`, described as `what`, is created, a state of the same content
    /// living as it is where `again`.
    pub(crate) fn created(&self, id: u64, what: &str, again: bool) {
        let what = what.to_owned();
        self.keep(Did::Created { id, what, again });
    }

    /// The guest destroyed the pipeline state `id`: kept once, where the one destroy finds its
    /// create still pending and its state just stored.
    pub(crate) fn destroyed(&self, id: u64) {
        self.keep(Did::Destroyed(id));
    }

    /// Context `context` closed.
    pub(crate) fn closed(&self, context: u32) {
        self.keep(Did::Closed(context));
    }

    fn keep(&self, did: Did) {
        let now = now();
        let mut kept = self.0.lock();
        if kept.back().is_some_and(|(_, last)| *last == did) {
            return;
        }
        if kept.len() >= KEPT {
            kept.pop_front();
        }
        kept.push_back((now, did));
    }

    /// The lines a lost device's report gives of it, each a whole line's text with no newline: the
    /// newest create of each of `used`, the ids of the states the command buffers not complete
    /// set, then everything kept from [`BEFORE`] before `stopped` to [`AFTER`] after it, when the
    /// last completion was seen, which is about when the GPU stopped.
    pub(crate) fn lines(&self, used: &[u64], stopped: u64) -> Vec<String> {
        let kept = self.0.lock();
        let line = |head: &str, at: u64, did: &Did| {
            let apart = Duration::from_nanos(at.abs_diff(stopped)).as_secs_f64();
            let side = if at < stopped { "before" } else { "after" };
            let at = format!("{apart:.6} s {side} the last completion");
            format!("{head}: {}", did.text(&at))
        };
        let set = used.iter().map(|&used| {
            let create = (kept.iter().rev())
                .find(|(_, did)| matches!(did, Did::Created { id, .. } if *id == used));
            match create {
                Some((at, did)) => line("set and not complete", *at, did),
                None => format!(
                    "set and not complete: pipeline state {used:#x}, whose create is no longer kept"
                ),
            }
        });
        let stop = Duration::from_nanos(stopped);
        let near = stop.saturating_sub(BEFORE)..=stop.saturating_add(AFTER);
        let near = (kept.iter())
            .filter(|(at, _)| near.contains(&Duration::from_nanos(*at)))
            .map(|(at, did)| line("near the last completion", *at, did));
        set.chain(near).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;

    /// A state the unfinished buffers set is told by its newest create, whatever its age, and
    /// what the guest did near the stop as well; an old create of a state set by none is not, nor
    /// what came later
    #[test]
    fn a_loss_tells_what_the_unfinished_buffers_set_and_what_came_near_the_stop() {
        let makes = Makes::default();
        let created = |id, what: &str, again| Did::Created {
            id,
            what: what.to_owned(),
            again,
        };
        makes.0.lock().extend([
            (S, created(0x300_0000_0001, "render old", false)),
            (2 * S, created(0x300_0000_0002, "render first", false)),
            (3 * S, created(0x300_0000_0002, "render set", true)),
            (98 * S, created(0x100_0000_0003, "compute near", false)),
            (99 * S, Did::Closed(9)),
            (101 * S, Did::Destroyed(0x300_0000_0002)),
            (102 * S, Did::Closed(3)),
        ]);
        assert_eq!(
            makes.lines(&[0x300_0000_0002, 0x700_0000_0009], 100 * S),
            [
                "set and not complete: pipeline state 0x30000000002 of context 3 created at \
                 97.000000 s before the last completion, as one that lived: render set",
                "set and not complete: pipeline state 0x70000000009, whose create is no longer \
                 kept",
                "near the last completion: pipeline state 0x10000000003 of context 1 created at \
                 2.000000 s before the last completion, new: compute near",
                "near the last completion: context 9 closed at 1.000000 s before the last \
                 completion",
                "near the last completion: pipeline state 0x30000000002 of context 3 destroyed \
                 at 1.000000 s after the last completion",
            ]
        );
    }

    /// A create before the GPU stopped is still told by a loss that came 11 s after it, with 102
    /// states created and destroyed in each of them
    #[test]
    fn a_create_before_the_stop_outlasts_the_time_until_the_loss() {
        let makes = Makes::default();
        makes.created(1, "render set", false);
        for id in 2..2 + 11 * 102 {
            makes.created(id, "render later", false);
            makes.destroyed(id);
        }
        let lines = makes.lines(&[1], u64::MAX);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].ends_with(", new: render set"), "{}", lines[0]);
    }

    /// The record holds its last entries and no more, and a destroy told twice once
    #[test]
    fn the_record_keeps_a_fixed_number_of_entries_and_a_destroy_once() {
        let makes = Makes::default();
        for id in 0..KEPT as u64 {
            makes.created(id, "render", false);
        }
        makes.destroyed(7);
        makes.destroyed(7);
        let kept = makes.0.lock();
        assert_eq!(kept.len(), KEPT);
        assert!(matches!(
            kept.front(),
            Some((_, Did::Created { id: 1, .. }))
        ));
        assert!(matches!(kept.back(), Some((_, Did::Destroyed(7)))));
    }
}
