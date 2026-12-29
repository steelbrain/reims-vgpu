//! The rt platform's command queue ([`RtQueue`]): rt's queue, whose `commandBuffer` makes rt's
//! command buffers ([`super::command`]).

use std::sync::Weak;

use metal2vulkan_runtime as rt;

use crate::core::platform::command::CommandQueue;
use crate::core::platform::icb::LiveCommands;
use crate::core::platform::{Handle, Platform};
use crate::recorder::recorded;

use super::command::RtCommandBuffer;
use super::device::RtDevice;
use super::icb::ProcessCommands;
use super::unbuilt::rt_refused;
use super::{RtObj, RtPlatform};

/// `id<MTLCommandQueue>` on metal2vulkan-runtime.
pub struct RtQueue {
    /// rt's queue.
    rt: rt::CommandQueue,
    /// The device, which its command buffers answer.
    device: RtObj<RtDevice>,
    /// The indirect command buffers of the guest process it runs for, its command buffers' too.
    process: ProcessCommands,
}

impl RtQueue {
    /// The queue over rt's `queue` of `device`.
    pub fn new(queue: rt::CommandQueue, device: RtObj<RtDevice>) -> RtQueue {
        RtQueue {
            rt: queue,
            device,
            process: ProcessCommands::default(),
        }
    }

    /// rt's queue.
    pub fn rt(&self) -> &rt::CommandQueue {
        &self.rt
    }
}

impl CommandQueue<RtPlatform> for RtObj<RtQueue> {
    /// rt's command buffer, which waits as Metal's does while the queue's most command buffers
    /// are made and not yet completed; nil where rt refuses it, counted under the refusal's kind
    /// (a wait for room on rt's own handler thread, a quiesced device).
    fn command_buffer(&self) -> Option<<RtPlatform as Platform>::CommandBuffer> {
        recorded!(
            ("commandBuffer", self),
            || -> Option<<RtPlatform as Platform>::CommandBuffer> {
                match self.rt.command_buffer() {
                    Ok(made) => Some(RtObj::new(RtCommandBuffer::new(
                        made,
                        self.rt.clone(),
                        self.device.clone_ref(),
                        self.process.clone(),
                    ))),
                    Err(error) => {
                        rt_refused("commandBuffer", &error);
                        None
                    }
                }
            }
        )
    }

    /// Kept for its command buffers' encoders (`super::icb`'s docs, "A buffer nothing declares").
    fn runs_for(&self, commands: Weak<dyn LiveCommands<RtPlatform>>) {
        self.process.set(commands);
    }

    /// Nothing: a label is a diagnostic, and nothing reads it back.
    fn set_label(&self, label: &str) {
        let _ = label;
    }
}
