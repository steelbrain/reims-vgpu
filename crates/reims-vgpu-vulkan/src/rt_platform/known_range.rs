//! A range of a block the device knows ([`KnownBlocks`](super::KnownBlocks)), which a pinned buffer
//! or heap is made over ([`KnownRange`]).
//!
//! **Its bytes.** A process of the guest's uses a range of its Private block again once the object
//! there is gone, and the block itself goes to another process once it is given back. Nothing zeroes
//! it at either point, so a range may hold another process's bytes. The range keeps its block and
//! offset to itself, and a maker gets them only by saying what the new object reads there: zeros
//! ([`KnownRange::zeroed`]), or bytes it has a reason to leave ([`KnownRange::kept`], [`Bytes`]).

use metal2vulkan_runtime as rt;

use crate::core::platform::values::NilCause;

use super::RtObj;
use super::device::RtDevice;
use super::unbuilt::rt_refused_nil;

/// The range of a known block a pin names, its bytes its last owner's (the module's docs).
#[must_use]
pub(super) struct KnownRange {
    /// The block, held.
    block: rt::Block,
    /// The range's first byte in it.
    offset: u64,
    /// How many bytes.
    length: u64,
}

/// Why a range's bytes may stay as they are under a new object.
pub(super) enum Bytes {
    /// The call the range goes to writes them: rt's `new_buffer`, which zeroes what its `zero_from`
    /// says, or its `new_managed_buffer`, for the device copy it fills.
    WrittenByTheMake,
    /// They are what the object is made over: the host's memory, named by the block's mapping of it.
    TheObjects,
    /// They are a Shared block's, which no heap of the guest's lies in by the block's number: the
    /// decoder names Private blocks alone (`HeapDesc::pin_block`).
    OfNoGuest,
}

impl KnownRange {
    /// The `length` bytes at `offset` of `block`.
    pub(super) fn new(block: rt::Block, offset: u64, length: u64) -> Self {
        Self {
            block,
            offset,
            length,
        }
    }

    /// The block and the range's offset in it, a Private range zeroed, for `sel`; what the nil was
    /// for where rt refuses the fill, counted.
    ///
    /// No thread waits for the fill (rt's `zero_block_range`). It runs after the last work of the
    /// range's earlier owner, whose object goes only once every command buffer that names it has
    /// completed (docs/graphics-kext/design.md, "Private blocks"), and ahead of every command buffer
    /// committed from now on, whatever its queue and whether or not hazards are tracked: rt submits
    /// it before them, a barrier behind it. A resume writes the saved bytes only once the fills of
    /// the objects it made again have run (`GraphicsDevice::snapshot_load`).
    pub(super) fn zeroed(
        self,
        device: &RtObj<RtDevice>,
        sel: &'static str,
    ) -> Result<(rt::Block, u64), NilCause> {
        (device.rt())
            .zero_block_range(self.block.id, self.offset, self.length)
            .map_err(|error| rt_refused_nil(sel, &error))?;
        Ok((self.block, self.offset))
    }

    /// The block and the range's offset in it, its bytes left as they are, for the reason given.
    pub(super) fn kept(self, _: Bytes) -> (rt::Block, u64) {
        (self.block, self.offset)
    }
}
