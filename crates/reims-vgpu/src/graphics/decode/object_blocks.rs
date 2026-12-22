//! The blocks the guest's indirect command buffers and visible function tables lie in, where a VM
//! can be suspended ([`crate::pool::ObjectBlocks`]): taken as each is made, held by its entry, and
//! saved with their bytes. An indirect command buffer's bytes are its commands, as the platform
//! has them, and a table's its entries. What this decoder itself keeps of an indirect command
//! buffer, the commands it drops ([`super::icb::Dropped`]), is saved beside them.

use std::sync::Arc;

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::made_again::{self, Number};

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
