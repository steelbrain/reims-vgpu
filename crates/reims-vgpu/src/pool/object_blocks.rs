//! The blocks the host gives the guest's indirect command buffers and visible function tables
//! ([`ObjectBlocks`]), whose memory the guest picks no place for: Metal places neither. The guest
//! holds their GPU addresses all the same (`gpuResourceID`), in its argument buffers and in what
//! its kernels encoded, so a VM that comes back from a suspend has to find them where they were.
//! Where the source takes a block again at its address ([`BlockSource::replay_identity`]), each
//! such object lies in a block of its own, taken as it is made and given back with it; a save
//! writes the blocks' captures and bytes, and a load takes each block again ahead of the object
//! made in it. The runtime would take a block of the same length for the object by itself, so
//! nobody's memory grows by it.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use super::{BlockCapture, BlockId, BlockInfo, BlockSource, MemoryClass, Replayed};
use crate::Error;
use crate::refused::Refused;
use crate::snapshot_bytes::{Reader, Writer};

/// A block of the host's that holds one object of the guest's, given back as this goes: after the
/// object, whose last use on the GPU the source waits out.
pub(crate) struct ObjectBlock {
    source: Arc<dyn BlockSource>,
    block: BlockInfo,
}

impl ObjectBlock {
    /// The GPU address of its first byte.
    pub(crate) fn gpu_address(&self) -> u64 {
        self.block.gpu_address
    }

    /// What takes it again at its address, where the source gives it.
    pub(crate) fn capture(&self) -> Option<BlockCapture> {
        self.source.capture_block(self.block.id)
    }

    /// The source's number of it.
    fn id(&self) -> BlockId {
        self.block.id
    }
}

impl Drop for ObjectBlock {
    fn drop(&mut self) {
        if let Err(e) = self.source.release_block(self.block.id) {
            log::warn!("the block of one of the guest's objects was refused back: {e:?}");
        }
    }
}

/// An object's block as a snapshot carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SavedObjectBlock {
    pub(crate) obj_id: u64,
    pub(crate) capture: BlockCapture,
}

/// The source of the objects' blocks ([module doc](self)).
pub(crate) struct ObjectBlocks {
    source: Arc<dyn BlockSource>,
    /// The blocks a load took again, by the id of the object to be made in each.
    again: Mutex<HashMap<u64, ObjectBlock>>,
}

impl ObjectBlocks {
    /// Those of `source`, none given.
    pub(super) fn new(source: Arc<dyn BlockSource>) -> ObjectBlocks {
        ObjectBlocks {
            source,
            again: Mutex::default(),
        }
    }

    /// The block object `obj_id` is to be made in, of `class` and at least `length` bytes: the one
    /// a load took again for it, or a new one. `None` where the source gives none, whose object
    /// the platform places itself.
    pub(crate) fn take(&self, obj_id: u64, class: MemoryClass, length: u64) -> Option<ObjectBlock> {
        if let Some(block) = self.again.lock().remove(&obj_id) {
            return Some(block);
        }
        let block = self.source.take_block(class, length).ok()?;
        let source = Arc::clone(&self.source);
        Some(ObjectBlock { source, block })
    }

    /// Takes the `saved` blocks again at their addresses, from a source of `identity`, for the
    /// objects the load makes in them ([`Self::take`]); and first the platform's own `zeros`
    /// ([`BlockSource::command_zeros`]). Ahead of anything else that takes memory of the GPU.
    pub(crate) fn take_again(
        &self,
        zeros: Option<BlockCapture>,
        saved: &[SavedObjectBlock],
        identity: &[u8],
    ) -> Result<(), Refused> {
        if let Some(zeros) = zeros {
            (self.source.replay_command_zeros(zeros, identity)).map_err(|e| {
                Refused::load(
                    Error::HostResources,
                    format!("the indirect command buffers' zeros were not taken again: {e:?}"),
                )
            })?;
        }
        let mut taken = Replayed::new(Arc::clone(&self.source), identity);
        let mut blocks = Vec::with_capacity(saved.len());
        for one in saved {
            blocks.push((one.obj_id, taken.take(one.capture)?));
        }
        taken.keep();
        self.again
            .lock()
            .extend(blocks.into_iter().map(|(obj_id, block)| {
                let source = Arc::clone(&self.source);
                (obj_id, ObjectBlock { source, block })
            }));
        Ok(())
    }

    /// Whether a block a load took again holds no object yet.
    pub(crate) fn any_owed(&self) -> bool {
        !self.again.lock().is_empty()
    }

    /// The platform's own zeros ([`BlockSource::command_zeros`]).
    pub(crate) fn zeros(&self) -> Result<Option<BlockCapture>, String> {
        self.source.command_zeros()
    }

    /// Writes the bytes of `block`, whose object no work of the GPU's uses meanwhile.
    pub(crate) fn write_bytes(
        &self,
        block: &ObjectBlock,
        to: &mut Writer<'_>,
    ) -> Result<(), Refused> {
        (self.source).read_private_block(block.id(), &mut |bytes| to.memory(bytes))
    }

    /// Reads the bytes [`Self::write_bytes`] wrote into `block`, once its object is made in it.
    pub(crate) fn read_bytes(
        &self,
        block: &ObjectBlock,
        from: &mut Reader<'_>,
    ) -> Result<(), Refused> {
        (self.source).write_private_block(block.id(), &mut |bytes| from.memory(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BlockError, ReplayIdentity};
    use super::*;

    /// A source that gives every block it is asked for, and notes those out.
    #[derive(Default)]
    struct Source(Mutex<Vec<u64>>);

    impl Source {
        fn give(&self, class: MemoryClass, len: u64, gpu_address: u64) -> BlockInfo {
            self.0.lock().push(gpu_address);
            BlockInfo {
                id: BlockId(gpu_address),
                class,
                len,
                gpu_address,
                contents: None,
            }
        }
    }

    impl BlockSource for Source {
        fn take_block(&self, class: MemoryClass, len: u64) -> Result<BlockInfo, BlockError> {
            Ok(self.give(class, len, 0x10_0000))
        }

        fn release_block(&self, block: BlockId) -> Result<(), BlockError> {
            self.0.lock().retain(|&at| at != block.0);
            Ok(())
        }

        fn replay_identity(&self) -> Result<ReplayIdentity, String> {
            Ok(ReplayIdentity::default())
        }

        fn take_block_replayed(
            &self,
            capture: BlockCapture,
            _identity: &[u8],
        ) -> Result<BlockInfo, BlockError> {
            if capture.gpu_address == 0 {
                return Err(BlockError::Replay);
            }
            Ok(self.give(capture.class, capture.len, capture.gpu_address))
        }
    }

    fn saved(obj_id: u64, gpu_address: u64) -> SavedObjectBlock {
        SavedObjectBlock {
            obj_id,
            capture: BlockCapture {
                class: MemoryClass::Private,
                alloc_len: 0x1_0000,
                offset: 0,
                len: 0x1_0000,
                gpu_address,
                opaque_buffer_address: 1,
                opaque_memory_address: 2,
                imported: false,
                buffers_only: false,
                host_mapped: false,
            },
        }
    }

    /// An object is made in the block a load took again for it, once, and one of another id in a
    /// new block; each block goes back with its object
    #[test]
    fn a_block_taken_again_is_its_object_s() {
        let source = Arc::new(Source::default());
        let blocks = ObjectBlocks::new(Arc::clone(&source) as Arc<dyn BlockSource>);
        blocks
            .take_again(None, &[saved(7, 0x50_0000)], &[])
            .unwrap();
        assert!(blocks.any_owed());
        let other = blocks.take(8, MemoryClass::Private, 64).unwrap();
        assert_eq!(other.gpu_address(), 0x10_0000);
        let again = blocks.take(7, MemoryClass::Private, 64).unwrap();
        assert_eq!(again.gpu_address(), 0x50_0000);
        assert!(!blocks.any_owed());
        drop(again);
        assert_eq!(*source.0.lock(), [0x10_0000]);
        drop(other);
        assert!(source.0.lock().is_empty());
    }

    /// A load one of whose blocks the source refuses gives back those it took
    #[test]
    fn a_load_refused_part_way_gives_its_blocks_back() {
        let source = Arc::new(Source::default());
        let blocks = ObjectBlocks::new(Arc::clone(&source) as Arc<dyn BlockSource>);
        let both = [saved(7, 0x50_0000), saved(8, 0)];
        assert!(blocks.take_again(None, &both, &[]).is_err());
        assert!(source.0.lock().is_empty() && !blocks.any_owed());
        let zeros = Some(saved(0, 0x60_0000).capture);
        assert!(blocks.take_again(zeros, &[], &[]).is_err());
    }
}
