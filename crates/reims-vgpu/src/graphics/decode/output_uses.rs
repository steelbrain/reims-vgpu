//! What the guest's GPU work still does with a decode's output as the decode's op is walked
//! ([`OutputUses`]), for a session that decodes meanwhile and has the picture's landing wait
//! ([`super::video::GraphicsVideoSession::lands_after_uses`]).
//!
//! A decoder hands an output back to the app, and gives it out again for a later picture, while the
//! GPU still has work of the guest's that reads the picture before: Metal does not mark an
//! IOSurface in use for GPU work. The new picture may not come over the old one under that work,
//! but the decode needs the output for nothing, so only the landing waits. Were the decode to wait,
//! a program that keeps the GPU busy would hold up every decode behind it, and a guest's player
//! that sees that for half a second may stop a live video for good (docs/lessons.md, "A decode that
//! waits for the GPU").

use std::sync::Arc;

use reims_vgpu_graphics::open_wait::OpenWait;
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;

use super::commit_order::Cancel;
use super::surface_order::OrderWait;

/// How long each slice of the wait lasts, between its looks at whether a reset of the device is
/// under way.
const SLICE_MS: u64 = 100;

/// The command buffers a decode's landing in its output comes after (the module docs): those
/// committed before the decode's that use the output's device caches with no video op, each queue's
/// latest, and those of other queues its own names in its surface order.
pub(crate) struct OutputUses<P: Platform> {
    /// Each queue's end event, and the value it reaches as the queue's latest use ends.
    ends: Vec<(P::SharedEvent, u64)>,
    order: Vec<OrderWait<P>>,
    /// The device's resets, one of which ends the wait, and their count as the op was walked.
    cancel: Arc<Cancel>,
    begun: u64,
}

impl<P: Platform> OutputUses<P> {
    pub(super) fn new(
        ends: Vec<(P::SharedEvent, u64)>,
        order: Vec<OrderWait<P>>,
        cancel: &Arc<Cancel>,
    ) -> Self {
        Self {
            ends,
            order,
            cancel: Arc::clone(cancel),
            begun: cancel.now(),
        }
    }

    /// The uses that end as each of `ends` reaches its value, for the tests of the sessions, and
    /// what ends the wait for them.
    #[cfg(test)]
    pub(crate) fn of_ends(ends: Vec<(P::SharedEvent, u64)>) -> (Self, impl FnOnce()) {
        let cancel = Arc::new(Cancel::default());
        let uses = Self::new(ends, Vec::new(), &cancel);
        (uses, move || cancel.begin())
    }

    /// Whether they all ended. Waits for nothing.
    pub(crate) fn ended(&self) -> bool {
        (self.ends.iter()).all(|(event, value)| event.signaled_value() >= *value)
            && self.order.iter().all(OrderWait::done)
    }

    /// Waits on the calling thread until they all ended, however long that takes, as a Mac's video
    /// work waits for the GPU's earlier work on its surface: each ends as the platform sees its
    /// command buffer complete, which it does on every path. False where a reset of the device
    /// ended the wait. One that stands is said in the log ([`OpenWait`]).
    pub(crate) fn wait(&self) -> bool {
        let mut open = OpenWait::new("video-output-uses");
        let began = reims_vgpu_vulkan::core::long_waits::begin();
        let ended = loop {
            if self.ended() {
                break true;
            }
            if self.cancel.cut_since(self.begun) {
                break false;
            }
            if open.due() {
                open.say(format!(
                    "a decoded picture waits for the guest's GPU work on its output, of {} queues",
                    self.ends.len() + self.order.len()
                ));
            }
            // The first that goes on, a slice.
            let _ = (self.ends.iter())
                .all(|(event, value)| event.wait_until_signaled_value(*value, SLICE_MS))
                && self.order.iter().all(|order| order.wait(SLICE_MS));
        };
        began.end("video-users");
        ended
    }
}
