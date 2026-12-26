//! The blocks the guest's indirect command buffers and visible function tables lie in, where a VM
//! can be suspended ([`crate::pool::ObjectBlocks`]): taken as each is made, held by its entry, and
//! saved with their bytes. An indirect command buffer's bytes are its commands, as the platform
//! has them, and a table's its entries. What the CPU set of a command that the bytes don't hold
//! (its own pipeline state, its draw's primitive type, its strides and its barrier) is saved beside
//! them ([`SavedKept`]), and so is what this decoder itself keeps of an indirect command buffer,
//! the commands it drops ([`super::icb::Dropped`]).

use std::sync::Arc;

use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::icb::{KeptCommands, LiveStates};
use reims_vgpu_vulkan::core::platform::made_again::{self, Number};
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};

use super::{GraphicsDecoder, ObjHandle, context_of};
use crate::graphics::snapshot::VgpuSnapshot;
use crate::pool::{BlockCapture, MemoryClass, ObjectBlock, SavedObjectBlock};
use crate::refused::Refused;
use crate::snapshot_bytes::{Reader, Writer};

/// A dropped command of an indirect command buffer as a snapshot carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SavedDropped {
    /// The indirect command buffer.
    pub(crate) obj_id: u64,
    pub(crate) index: u64,
    /// Whether what its encode named was refused for memory.
    pub(crate) memory: bool,
}

/// What the CPU set of an indirect command buffer's commands that its bytes don't hold, as a
/// snapshot carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SavedKept {
    /// The indirect command buffer.
    pub(crate) obj_id: u64,
    /// In runs of commands alike.
    pub(crate) kept: Vec<KeptCommands>,
}

impl<P: Platform> GraphicsDecoder<P> {
    /// Makes object `obj_id` with `make` in a block of its own of `class`, `length` bytes, or in
    /// the platform's own memory where the platform places none (`length` `None`), where no block
    /// is kept for a suspend or where there is none to be had: the block, and what `make` answers.
    pub(super) fn in_a_block<T>(
        &self,
        obj_id: u64,
        class: MemoryClass,
        length: Option<u64>,
        make: impl FnOnce() -> T,
    ) -> (Option<Arc<ObjectBlock>>, T) {
        let blocks = self.shared.object_blocks.get();
        let block = blocks.zip(length).and_then(|(blocks, length)| {
            let block = blocks.take(obj_id, class, length)?;
            Some(Arc::new(block))
        });
        let place = block
            .as_ref()
            .map(|block| Number::Place(block.gpu_address()));
        let made = made_again::with(place, make);
        (block, made)
    }

    /// The blocks of the guest's live objects, by the objects' ids, each with what takes it again,
    /// for a save of a device every object of which can be made again.
    pub(crate) fn object_blocks(&self) -> Vec<SavedObjectBlock> {
        let mut saved = Vec::new();
        for context in self.contexts_in_order() {
            context.for_each_live(|obj_id, entry| {
                if let Some(capture) = entry.own_block.as_ref().and_then(|block| block.capture()) {
                    saved.push(SavedObjectBlock { obj_id, capture });
                }
            });
        }
        saved.sort_unstable_by_key(|one| one.obj_id);
        saved
    }

    /// What takes the platform's own zeros again that the commands of its indirect command buffers
    /// name ([`crate::pool::BlockSource::command_zeros`]). Err: why it can't be taken.
    pub(crate) fn command_zeros(&self) -> Result<Option<BlockCapture>, String> {
        (self.shared.object_blocks.get()).map_or(Ok(None), |blocks| blocks.zeros())
    }

    /// Takes the blocks of `snap`'s objects again, and the platform's zeros, from a source of
    /// `identity`, ahead of anything else that takes memory of the GPU: a load makes each object in
    /// its block.
    pub(crate) fn take_object_blocks(
        &self,
        snap: &VgpuSnapshot,
        identity: &[u8],
    ) -> Result<(), Refused> {
        if snap.object_blocks.is_empty() && snap.command_zeros.is_none() {
            return Ok(());
        }
        let blocks = self.shared.object_blocks.get();
        let blocks = blocks.ok_or(crate::Error::InvalidArgument)?;
        blocks.take_again(snap.command_zeros, &snap.object_blocks, identity)
    }

    /// The commands the live indirect command buffers drop.
    pub(crate) fn dropped_commands(&self) -> Vec<SavedDropped> {
        let mut saved = Vec::new();
        for context in self.contexts_in_order() {
            context.for_each_live(|obj_id, entry| {
                let dropped = entry.icb_dropped.iter().flat_map(|dropped| dropped.saved());
                saved.extend(dropped.map(|(index, memory)| SavedDropped {
                    obj_id,
                    index,
                    memory,
                }));
            });
        }
        saved
    }

    /// The live render pipeline state `obj_id`.
    pub(crate) fn live_render_pipeline(&self, obj_id: u64) -> Option<P::RenderPipeline> {
        let context = self.context_state(context_of(obj_id))?;
        context.with_live(obj_id, |entry| match &entry.handle {
            ObjHandle::RenderPipeline(state) => Some(state.clone_ref()),
            _ => None,
        })?
    }

    /// The live compute pipeline state `obj_id`.
    pub(crate) fn live_compute_pipeline(&self, obj_id: u64) -> Option<P::ComputePipeline> {
        let context = self.context_state(context_of(obj_id))?;
        context.with_live(obj_id, |entry| match &entry.handle {
            ObjHandle::ComputePipeline(state) => Some(state.clone_ref()),
            _ => None,
        })?
    }

    /// The live indirect command buffer `obj_id`.
    pub(crate) fn live_icb(&self, obj_id: u64) -> Option<P::Icb> {
        let context = self.context_state(context_of(obj_id))?;
        context.with_live(obj_id, |entry| match &entry.handle {
            ObjHandle::Icb(icb) => Some(icb.clone_ref()),
            _ => None,
        })?
    }

    /// What the CPU set of the live indirect command buffers' commands that their bytes don't hold,
    /// by the buffers' ids, for a save of a quiesced device whose GPU work is done. Err: why it
    /// can't be saved.
    pub(crate) fn kept_commands(&self, device: &P::Device) -> Result<Vec<SavedKept>, String> {
        let mut icbs = Vec::new();
        for context in self.contexts_in_order() {
            context.for_each_live(|obj_id, entry| {
                if let ObjHandle::Icb(icb) = &entry.handle {
                    icbs.push((obj_id, icb.clone_ref()));
                }
            });
        }
        icbs.sort_unstable_by_key(|&(obj_id, _)| obj_id);
        let live = LiveStates {
            render: &|id| self.live_render_pipeline(id),
            compute: &|id| self.live_compute_pipeline(id),
        };
        let mut saved = Vec::new();
        for (obj_id, icb) in icbs {
            let kept = device.kept_commands(&icb, &live)?;
            if !kept.is_empty() {
                saved.push(SavedKept { obj_id, kept });
            }
        }
        Ok(saved)
    }

    /// Sets what `saved` holds of the indirect command buffers' commands again: once every object
    /// is made again, and before their bytes are ([`Self::read_object_blocks`]).
    pub(crate) fn keep_commands_again(
        &self,
        device: &P::Device,
        saved: &[SavedKept],
    ) -> Result<(), Refused> {
        let live = LiveStates {
            render: &|id| self.live_render_pipeline(id),
            compute: &|id| self.live_compute_pipeline(id),
        };
        for one in saved {
            let refused = |why| Refused::load(crate::Error::HostResources, why);
            let icb = self.live_icb(one.obj_id).ok_or_else(|| {
                refused(format!(
                    "indirect command buffer {:#x} was not made again",
                    one.obj_id
                ))
            })?;
            (device.keep_commands_again(&icb, &one.kept, &live)).map_err(refused)?;
        }
        Ok(())
    }

    /// The live indirect command buffer `obj_id` drops its command `index`, for the tests.
    #[cfg(test)]
    #[cfg(not(windows))]
    pub(crate) fn drop_command(&self, obj_id: u64, index: u64, memory: bool) {
        let context = self.context_state(context_of(obj_id)).unwrap();
        context.with_live(obj_id, |entry| {
            let dropped = entry.icb_dropped.as_ref().unwrap();
            dropped.drop_again(index, memory);
        });
    }

    /// The live object `obj_id`'s block.
    fn block_of_object(&self, obj_id: u64) -> Option<Arc<ObjectBlock>> {
        let context = self.context_state(context_of(obj_id))?;
        context.with_live(obj_id, |entry| entry.own_block.clone())?
    }

    /// Writes the bytes of the `saved` blocks, in their order. For a quiesced device whose GPU
    /// work is done.
    pub(crate) fn write_object_blocks(
        &self,
        saved: &[SavedObjectBlock],
        to: &mut Writer<'_>,
    ) -> Result<(), Refused> {
        let gone = || Refused::from(crate::Error::HostResources);
        for one in saved {
            let block = self.block_of_object(one.obj_id).ok_or_else(gone)?;
            let blocks = self.shared.object_blocks.get().ok_or_else(gone)?;
            blocks.write_bytes(&block, to)?;
        }
        Ok(())
    }

    /// Reads the bytes [`Self::write_object_blocks`] wrote into the `saved` blocks, and has the
    /// indirect command buffers drop the commands `dropped`: once every object is made again, each
    /// in its block. Refused where a block holds none.
    pub(crate) fn read_object_blocks(
        &self,
        saved: &[SavedObjectBlock],
        dropped: &[SavedDropped],
        from: &mut Reader<'_>,
    ) -> Result<(), Refused> {
        let gone = |obj_id: u64| {
            Refused::load(
                crate::Error::HostResources,
                format!("object {obj_id:#x} was not made again in its block"),
            )
        };
        let blocks = self.shared.object_blocks.get();
        for one in saved {
            let block = self.block_of_object(one.obj_id);
            let (blocks, block) = blocks.zip(block).ok_or_else(|| gone(one.obj_id))?;
            blocks.read_bytes(&block, from)?;
        }
        if blocks.is_some_and(|blocks| blocks.any_owed()) {
            return Err(gone(0));
        }
        for one in dropped {
            let context = self.context_state(context_of(one.obj_id));
            let marked = context.and_then(|context| {
                context.with_live(one.obj_id, |entry| {
                    match (&entry.handle, &entry.icb_dropped) {
                        (ObjHandle::Icb(_), Some(dropped)) => {
                            dropped.drop_again(one.index, one.memory);
                            true
                        }
                        _ => false,
                    }
                })
            });
            if marked != Some(true) {
                return Err(gone(one.obj_id));
            }
        }
        Ok(())
    }
}
