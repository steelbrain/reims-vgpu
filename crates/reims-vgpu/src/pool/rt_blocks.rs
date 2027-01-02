//! [`RtBlocks`], the pool's [`BlockSource`] over metal2vulkan-runtime's blocks
//! (`Device::take_block`, `take_buffer_block` and `release_block`), the runtime the device runs on
//! from the cutover: the source of the guest's Shared pool and of its contexts' Private blocks on
//! the rt platform (`ApiPlatform::block_source`). Its tests run it on the GPU each test host holds,
//! on a Mac over Mesa's KosmicKrisp, as the platform does there.
//!
//! rt hands out a `Block` handle and takes a block back by its handle, and the pool names a block
//! by its number ([`BlockId`]). The source keeps each handle it hands out by its number, the
//! block's only handle (the pool holds plain data, [`BlockInfo`]), and a release takes the handle
//! out of the map and gives it to rt, which returns the block's range to the free ranges of the
//! allocation it was taken from. A later take may land there, under a new number: rt numbers
//! each take anew.
//!
//! **Known blocks.** The source tells the rt platform's device of each block it hands out
//! ([`Knowing`], the device's set `rt_platform::KnownBlocks`): a pinned buffer or heap the guest
//! places inside one is that range of the block, at its pin, where it would be made elsewhere at
//! rt's address. A block is known from its take until just before its handle goes back to rt.
//!
//! **The device's handle.** The source holds the platform's handle of its device
//! (`RtObj<RtDevice>`), not a plain one of rt's, so that the release's let-go of the device
//! (`RtPlatform::let_go_of_device`) counts it among the handles beyond the platform's: it waits
//! for the source to go, the pool's last holder letting go of it on whichever thread, before it
//! quiesces the device and tears it down on its own thread. A plain handle of rt's would be out
//! of that count: the let-go would quiesce the device under the source, and the source's drop,
//! on another thread, would run rt's teardown (`vkDestroyDevice` and the instance's last drop)
//! beside the process's exit. A source the pool forgot, at a release whose holds or imports
//! outlasted its bound (`pool`, "Release"), never goes: the let-go then keeps the device to the
//! exit, and the source's drop never gives back a block still imported.
//!
//! A block's bytes are undefined, new or taken again: rt zeroes nothing ahead of need, and
//! nothing here zeroes them. The platform's device takes rt's `BlockMappings` hook only to note
//! each pool allocation as rt maps it and forget it as rt unmaps it, among which a lost device's
//! fault is placed (`rt_platform::fault`'s `Allocations`); it maps nothing into the guest. rt
//! keeps each Shared allocation's host mapping for the allocation's life ([`BlockInfo`]'s
//! `contents`), and the pool maps each block it places into the guest's range itself, a piece a
//! block, through the host (`PoolHost::add`, the pool's module doc).

use std::collections::HashMap;

use metal2vulkan_runtime as rt;
use parking_lot::Mutex;
use reims_vgpu_vulkan::core::platform::values::NilCause;
use reims_vgpu_vulkan::core::trace;
use reims_vgpu_vulkan::rt_platform::{RtDevice, RtObj};

use super::replay_identity::no_replay;
use super::{
    BlockCapture, BlockError, BlockHolds, BlockId, BlockInfo, BlockSource, MemoryClass,
    ReplayIdentity,
};
use crate::Error;
use crate::refused::Refused;
use crate::snapshot_bytes::CHUNK;

/// The pool's blocks from an rt device, with the handle of each one handed out.
pub(crate) struct RtBlocks {
    /// The platform's handle of the device, which its let-go counts (the module's docs).
    device: RtObj<RtDevice>,
    /// The blocks the platform's device knows, where each block handed out is known.
    known: Box<dyn Knowing>,
    /// The handle of each block handed out, by its number.
    held: Mutex<HashMap<BlockId, rt::Block>>,
}

impl RtBlocks {
    /// A source of `device`'s blocks, with none handed out, each known in `known` (the rt
    /// platform's device's set) while it is; holding `device` until it goes.
    pub(crate) fn new(device: RtObj<RtDevice>, known: Box<dyn Knowing>) -> RtBlocks {
        RtBlocks {
            device,
            known,
            held: Mutex::new(HashMap::new()),
        }
    }

    /// Hands `block`, of `class`, out: known, its handle kept by its number. Err:
    /// [`BlockError::OutOfMemory`] for a block that states no GPU address, logged, the block given
    /// back.
    fn hand_out(&self, class: MemoryClass, block: rt::Block) -> Result<BlockInfo, BlockError> {
        let Some(gpu_address) = block.gpu_address else {
            log::error!(
                "pool: rt's block {} of {} bytes states no GPU address: the take is refused",
                block.id.get(),
                block.len
            );
            let _ = self.device.rt().release_block(block);
            return Err(BlockError::OutOfMemory);
        };
        let info = BlockInfo {
            id: BlockId(block.id.get()),
            class,
            len: block.len,
            gpu_address,
            contents: block.contents,
        };
        self.known.know(block.clone());
        self.held.lock().insert(info.id, block);
        Ok(info)
    }
}

/// The set a source of rt's blocks tells of each block it hands out, which holds a handle of the
/// block while it knows it: the rt platform's device's (`rt_platform::KnownBlocks`).
pub(crate) trait Knowing: Send + Sync {
    /// Knows `block`, handed out.
    fn know(&self, block: rt::Block);
    /// Forgets the block `id`, about to go back to rt, dropping the handle it held.
    fn forget(&self, id: rt::BlockId);
}

impl Knowing for reims_vgpu_vulkan::rt_platform::KnownBlocks {
    fn know(&self, block: rt::Block) {
        // The take reads the block's address before it knows it.
        let _ = reims_vgpu_vulkan::rt_platform::KnownBlocks::know(self, block);
    }

    fn forget(&self, id: rt::BlockId) {
        drop(reims_vgpu_vulkan::rt_platform::KnownBlocks::forget(
            self, id,
        ));
    }
}

/// What rt's refusal to take a block again was for.
fn not_again(error: &rt::Error) -> BlockError {
    match reims_vgpu_vulkan::rt_platform::unbuilt::nil_cause(error) {
        NilCause::Memory => BlockError::OutOfMemory,
        NilCause::Other => BlockError::Replay,
    }
}

impl RtBlocks {
    /// [`BlockSource::take_block`]'s and [`BlockSource::take_private_block`]'s block, for what the
    /// taker says it `holds`.
    fn take_holding(
        &self,
        class: MemoryClass,
        len: u64,
        holds: BlockHolds,
    ) -> Result<BlockInfo, BlockError> {
        let started = trace::on().then(trace::now);
        let began = reims_vgpu_vulkan::core::long_waits::begin();
        let what = match class {
            MemoryClass::Shared => "the guest's Shared pool",
            MemoryClass::Private => "the guest's Private blocks",
        };
        reims_vgpu_vulkan::rt_platform::overlap::asking(what, class, len);
        let (call, taken) = match holds {
            BlockHolds::Anything => (
                "Device::take_block",
                self.device.rt().take_block(class, len),
            ),
            BlockHolds::Buffers => (
                "Device::take_buffer_block",
                self.device.rt().take_buffer_block(class, len),
            ),
        };
        began.end("pool-take");
        if let Some(started) = started {
            // rttake: the class (0 Private, 1 Shared), the length asked, the nanoseconds rt's
            // take took, 1 where rt refused it
            let shared = u64::from(matches!(class, MemoryClass::Shared));
            let took = trace::now().saturating_sub(started);
            trace::event("rttake", &[shared, len, took, u64::from(taken.is_err())]);
        }
        let block = taken.map_err(|error| match error {
            rt::Error::Limit(rt::Limit::BlockLen { .. }) => BlockError::Length,
            rt::Error::Limit(rt::Limit::HostMemory { .. }) => {
                reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused(call, &error);
                BlockError::OutOfMemory
            }
            _ => BlockError::OutOfMemory,
        })?;
        self.hand_out(class, block)
    }
}

impl BlockSource for RtBlocks {
    /// rt's block of `class` at least `len` long, known from now. Err: [`BlockError::Length`] past
    /// the device's largest block (rt's `Limit::BlockLen`); [`BlockError::OutOfMemory`] for rt's
    /// every other answer: its other limits, a device out of memory or lost, or one quiesced; and
    /// for a block that states no GPU address (rt's `BlockInfo::gpu_address`), which rt states for
    /// every block it takes, logged, the block given back. A take rt refuses as it would take the
    /// host memory the device holds past the guest's limit (rt's `Limit::HostMemory`) is counted as
    /// the platform's creates count it, under rt's refused limits, the process's first with a line
    /// (`reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused`).
    fn take_block(&self, class: MemoryClass, len: u64) -> Result<BlockInfo, BlockError> {
        self.take_holding(class, len, BlockHolds::Anything)
    }

    /// Where rt doesn't keep the two kinds apart (`Facts::buffers_apart`): it then takes a block
    /// for buffers alone of the memory it takes any other of.
    fn mixes(&self) -> bool {
        !self.device.facts().buffers_apart
    }

    /// [`Self::take_block`]'s Private block; for buffers alone, rt's `Device::take_buffer_block`: a
    /// block rt places no heap in, and memory the driver never compresses on a card whose driver
    /// may compress a buffer's memory and read a texture over it raw.
    fn take_private_block(&self, len: u64, holds: BlockHolds) -> Result<BlockInfo, BlockError> {
        self.take_holding(MemoryClass::Private, len, holds)
    }

    /// rt's `Device::free_given_back`.
    fn free_given_back(&self) {
        self.device.rt().free_given_back();
    }

    /// rt's identity (`Device::replay_identity`: its build, the GPU and the driver), then this
    /// library's commit, as a snapshot holds more than rt's blocks; refused on a device rt takes no
    /// block again on (`Device::buffer_device_address_capture_replay`), and off Linux, where no VM
    /// is suspended.
    fn replay_identity(&self) -> Result<ReplayIdentity, String> {
        let (rt, facts) = (self.device.rt(), self.device.facts());
        if !rt.buffer_device_address_capture_replay() || !cfg!(target_os = "linux") {
            return Err(no_replay(&facts.name));
        }
        let build = reims_vgpu_vulkan::stamp::commit();
        let mut bytes = rt.replay_identity();
        bytes.extend_from_slice(build.as_bytes());
        Ok(ReplayIdentity {
            bytes,
            build: build.to_owned(),
            card: facts.name.clone(),
            registry_id: facts.registry_id,
            driver: facts.driver.clone(),
        })
    }

    /// rt's `Block::capture_info`; `None` where rt refuses it, counted under rt's refusals, or for
    /// a block not handed out.
    fn capture_block(&self, block: BlockId) -> Option<BlockCapture> {
        let handle = self.held.lock().get(&block).cloned()?;
        (handle.capture_info())
            .map_err(|error| {
                reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused("Block::capture_info", &error)
            })
            .ok()
    }

    /// rt's zeros of its indirect command buffers (`Device::indirect_command_zeros`), one block of
    /// the device's.
    fn command_zeros(&self) -> Result<Option<BlockCapture>, String> {
        let zeros = self.device.rt().indirect_command_zeros();
        zeros.map_err(|error| {
            reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused(
                "Device::indirect_command_zeros",
                &error,
            );
            format!("the runtime's zeros can't be taken again: {error}")
        })
    }

    /// `Device::replay_indirect_command_zeros`.
    fn replay_command_zeros(&self, cap: BlockCapture, identity: &[u8]) -> Result<(), BlockError> {
        if !(self.replay_identity()).is_ok_and(|own| own.bytes == identity) {
            return Err(BlockError::Replay);
        }
        let rt = self.device.rt();
        (rt.replay_indirect_command_zeros(cap, &rt.replay_identity())).map_err(|error| {
            reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused(
                "Device::replay_indirect_command_zeros",
                &error,
            );
            not_again(&error)
        })
    }

    /// rt's block at `cap`'s GPU address (`Device::take_block_replayed`), known from now. Err:
    /// [`BlockError::Replay`] for an identity that is not [`Self::replay_identity`]'s, and for rt's
    /// refusal, counted under rt's refusals, that error or, where memory ran out,
    /// [`BlockError::OutOfMemory`].
    fn take_block_replayed(
        &self,
        cap: BlockCapture,
        identity: &[u8],
    ) -> Result<BlockInfo, BlockError> {
        if !(self.replay_identity()).is_ok_and(|own| own.bytes == identity) {
            return Err(BlockError::Replay);
        }
        let rt = self.device.rt();
        let block = (rt.take_block_replayed(cap, &rt.replay_identity())).map_err(|error| {
            reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused(
                "Device::take_block_replayed",
                &error,
            );
            not_again(&error)
        })?;
        if block.gpu_address != Some(cap.gpu_address) || block.len != cap.len {
            log::error!(
                "pool: rt's replayed block is {} bytes at {:x?}, not {} at {:#x}: refused",
                block.len,
                block.gpu_address,
                cap.len,
                cap.gpu_address
            );
            let _ = rt.release_block(block);
            return Err(BlockError::Replay);
        }
        self.hand_out(cap.class, block)
    }

    /// Gives `block`'s handle back to rt, out of the map, forgotten first. Err:
    /// [`BlockError::NotHeld`] for a number the source did not hand out, or gave back already.
    fn release_block(&self, block: BlockId) -> Result<(), BlockError> {
        let handle = self.held.lock().remove(&block);
        let handle = handle.ok_or(BlockError::NotHeld)?;
        self.known.forget(handle.id);
        // The source's own device made it, so rt's one refusal, another device's block, cannot
        // be; rt drops the handle all the same.
        (self.device.rt().release_block(handle)).map_err(|_| BlockError::NotHeld)
    }

    fn read_private_block(
        &self,
        block: BlockId,
        to: &mut dyn FnMut(&[u8]) -> Result<(), Refused>,
    ) -> Result<(), Refused> {
        self.staged(block, Refused::save, |copies, stage, at| {
            copies.copy((&copies.block, at), (&copies.staging, 0), stage.len())?;
            to(stage)
        })
    }

    fn write_private_block(
        &self,
        block: BlockId,
        from: &mut dyn FnMut(&mut [u8]) -> Result<(), Refused>,
    ) -> Result<(), Refused> {
        self.staged(block, Refused::load, |copies, stage, at| {
            from(stage)?;
            copies.copy((&copies.staging, 0), (&copies.block, at), stage.len())
        })
    }
}

/// The length of the Shared memory a Private block's bytes are copied through, and so of each
/// piece of them but the last: rt's unit, which its maker keeps one of ready, and a multiple of
/// [`CHUNK`].
const STAGE: u64 = rt::MemoryClass::Shared.block_len();
const _: () = assert!(STAGE.is_multiple_of(CHUNK as u64));

/// The copies between a Private block and its staging memory.
struct Copies {
    block: rt::Buffer,
    staging: rt::Buffer,
    queue: rt::CommandQueue,
    /// [`Refused::save`] or [`Refused::load`].
    refused: fn(Error, String) -> Refused,
}

impl Copies {
    /// What refuses the save or load for rt's `error` of `call`, counted under rt's refusals.
    fn refusal(
        refused: fn(Error, String) -> Refused,
        call: &'static str,
    ) -> impl Fn(rt::Error) -> Refused {
        move |error| {
            reims_vgpu_vulkan::rt_platform::unbuilt::rt_refused(call, &error);
            refused(
                Error::HostResources,
                format!("a copy of the VM's GPU memory was refused: {error}"),
            )
        }
    }

    /// Copies `len` bytes from the buffer and offset `from` to those of `to`, and waits for the
    /// copy. Refused where it is, or ends in an error.
    fn copy(
        &self,
        from: (&rt::Buffer, u64),
        to: (&rt::Buffer, u64),
        len: usize,
    ) -> Result<(), Refused> {
        let refused = |call: &'static str| Copies::refusal(self.refused, call);
        let cb = (self.queue.command_buffer()).map_err(refused("CommandQueue::command_buffer"))?;
        let mut blit =
            (cb.blit_command_encoder()).map_err(refused("CommandBuffer::blit_command_encoder"))?;
        blit.copy_from_buffer_to_buffer(from.0, from.1, to.0, to.1, len as u64)
            .map_err(refused("BlitCommandEncoder::copy_from_buffer_to_buffer"))?;
        blit.end_encoding();
        cb.commit().map_err(refused("CommandBuffer::commit"))?;
        cb.wait_until_completed()
            .map_err(refused("CommandBuffer::wait_until_completed"))?;
        if cb.status() != rt::CommandBufferStatus::Completed {
            return Err((self.refused)(
                Error::Gpu,
                format!("a copy of the VM's GPU memory ended with {:?}", cb.error()),
            ));
        }
        Ok(())
    }
}

impl RtBlocks {
    /// Calls `step` with each piece of the Private block `block`'s bytes, from its first: the
    /// copies, the staging memory of the piece's length, and the piece's offset in the block.
    fn staged(
        &self,
        block: BlockId,
        refused: fn(Error, String) -> Refused,
        mut step: impl FnMut(&Copies, &mut [u8], u64) -> Result<(), Refused>,
    ) -> Result<(), Refused> {
        let handle = self.held.lock().get(&block).cloned();
        let handle = handle.ok_or(Error::HostResources)?;
        let len = handle.len;
        let rt = self.device.rt();
        let of = |call: &'static str| Copies::refusal(refused, call);
        let stage = rt
            .take_block(rt::MemoryClass::Shared, len.min(STAGE))
            .map_err(of("Device::take_block"))?;
        let copied = (|| {
            let most = stage.len.min(STAGE);
            let copies = Copies {
                block: (rt.new_buffer(handle.id, 0, len, None))
                    .map_err(of("Device::new_buffer"))?,
                staging: (rt.new_buffer(stage.id, 0, most, None))
                    .map_err(of("Device::new_buffer"))?,
                queue: (self.device.rt_host().new_command_queue(1))
                    .map_err(of("Device::new_command_queue"))?,
                refused,
            };
            let contents = stage.contents.ok_or(Error::HostResources)?;
            let mut at = 0;
            while at < len {
                let next = len.saturating_sub(at).min(STAGE);
                let bytes = usize::try_from(next).map_err(|_| Error::HostResources)?;
                // SAFETY: the staging block's mapping holds `STAGE` or the block's whole length,
                // lives until the block is given back below, and only the copies `step` waits for
                // read or write it beside this.
                let piece = unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), bytes) };
                step(&copies, piece, at)?;
                at = at.saturating_add(next);
            }
            Ok(())
        })();
        let _ = rt.release_block(stage);
        copied
    }
}

impl Drop for RtBlocks {
    /// Gives every block still handed out back to rt, each forgotten first, then the device.
    fn drop(&mut self) {
        let held = std::mem::take(self.held.get_mut());
        for block in held.into_values() {
            self.known.forget(block.id);
            let _ = self.device.rt().release_block(block);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use reims_vgpu_vulkan::core::platform::Handle as _;
    use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;

    use super::*;
    use crate::platform::ApiPlatform as _;
    use crate::platform::counted;

    const MIB: u64 = 1 << 20;

    /// A set of known blocks the test reads: each block's address and length, by its number.
    #[derive(Default, Clone)]
    struct Known(Arc<Mutex<HashMap<u64, (u64, u64)>>>);

    impl Knowing for Known {
        fn know(&self, block: rt::Block) {
            let at = block.gpu_address.expect("a taken block's address");
            self.0.lock().insert(block.id.get(), (at, block.len));
        }

        fn forget(&self, id: rt::BlockId) {
            self.0.lock().remove(&id.get());
        }
    }

    /// A block is taken from rt and given back by its number alone: the map hands rt its handle,
    /// and a number not handed out, or given back already, is not held. A block is known from its
    /// take until its release, Shared and Private alike. A long block given back is taken again
    /// by the next take of its length, under a new number.
    #[test]
    fn on_vulkan_rt_blocks_give_a_block_back_by_its_number() {
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        println!("rt's device: {}", device.facts().name);
        let known = Known::default();
        let blocks = RtBlocks::new(device.clone_ref(), Box::new(known.clone()));
        let shared = blocks.take_block(MemoryClass::Shared, MIB).unwrap();
        assert_eq!(shared.class, MemoryClass::Shared);
        assert!(shared.len >= MIB, "{shared:?}");
        assert!(shared.contents.is_some(), "{shared:?}");
        assert_ne!(shared.gpu_address, 0, "{shared:?}");
        let private = blocks.take_block(MemoryClass::Private, MIB).unwrap();
        assert_eq!(private.class, MemoryClass::Private);
        assert!(private.contents.is_none(), "{private:?}");
        assert_ne!(private.id, shared.id);
        assert_eq!(
            blocks.take_block(MemoryClass::Shared, u64::MAX).err(),
            Some(BlockError::Length)
        );

        let is_known = |b: &BlockInfo| known.0.lock().get(&b.id.0) == Some(&(b.gpu_address, b.len));
        assert!(is_known(&shared) && is_known(&private));

        assert_eq!(blocks.release_block(shared.id), Ok(()));
        assert!(!is_known(&shared) && is_known(&private));
        assert_eq!(blocks.release_block(shared.id), Err(BlockError::NotHeld));
        assert_eq!(
            blocks.release_block(BlockId(u64::MAX)),
            Err(BlockError::NotHeld)
        );
        assert_eq!(blocks.release_block(private.id), Ok(()));
        assert!(!is_known(&private));
        // A long block takes an allocation of its own. Given back, it is a free range of that
        // allocation at once, which the next take of its length lands in, under a new number:
        // rt counts one long reuse, and the take makes no allocation.
        let long = blocks.take_block(MemoryClass::Shared, 64 * MIB).unwrap();
        assert_eq!(blocks.release_block(long.id), Ok(()));
        let before = device.rt().counters().metrics();
        let again = blocks.take_block(MemoryClass::Shared, 64 * MIB).unwrap();
        let after = device.rt().counters().metrics();
        assert!(again.id > long.id, "{again:?} after {long:?}");
        assert_eq!(
            again.gpu_address, long.gpu_address,
            "{again:?} after {long:?}"
        );
        assert_eq!(
            (
                after.shared_long_reuses - before.shared_long_reuses,
                after.consumer_allocations - before.consumer_allocations
            ),
            (1, 0),
            "long reuses, and allocations the take made"
        );
        assert_eq!(blocks.release_block(again.id), Ok(()));
    }

    /// Whether rt refuses a heap in the block `id` as one for buffers alone; another refusal fails.
    fn no_heaps(rt: &rt::Device, id: rt::BlockId, len: u64) -> bool {
        let heap = rt::HeapRange {
            block: id,
            offset: 0,
            len,
        };
        match rt.new_heap_buffer(heap, 0, 256) {
            Ok(_) => false,
            Err(rt::Error::Refused(rt::Refusal::BuffersOnlyBlock { block })) if block == id => true,
            Err(error) => panic!("{error}"),
        }
    }

    /// A block taken for buffers alone is rt's block for them, where it makes no heap, and one for
    /// anything is not; each capture says which, and a block taken again by it is as it was.
    #[test]
    fn on_vulkan_a_block_for_buffers_alone_is_rt_s_and_again_by_its_capture() {
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        println!("rt's device: {}", device.facts().name);
        let first = RtBlocks::new(device.clone_ref(), Box::new(Known::default()));
        let refuses = |blocks: &RtBlocks, block: &BlockInfo| {
            let held = blocks.held.lock().get(&block.id).cloned();
            let held = held.expect("a block handed out");
            let word = no_heaps(blocks.device.rt(), held.id, held.len);
            assert_eq!(held.buffers_only, word);
            word
        };
        let words = [
            BlockHolds::Buffers,
            BlockHolds::Anything,
            BlockHolds::Buffers,
        ];
        let taken: Vec<BlockInfo> = [MIB, MIB, 33 * MIB]
            .iter()
            .zip(words)
            .map(|(&len, holds)| first.take_private_block(len, holds).unwrap())
            .collect();
        let expected = words.map(|holds| holds == BlockHolds::Buffers);
        for (block, word) in taken.iter().zip(expected) {
            assert_eq!(block.class, MemoryClass::Private);
            assert_eq!(refuses(&first, block), word, "{block:?}");
        }
        let Ok(identity) = first.replay_identity() else {
            println!("{}: no VM is suspended here", device.facts().name);
            return;
        };
        let captures: Vec<BlockCapture> = (taken.iter())
            .map(|block| first.capture_block(block.id).expect("a capture"))
            .collect();
        for (capture, word) in captures.iter().zip(expected) {
            assert_eq!(capture.buffers_only, word);
        }
        drop(first);
        drop(device);
        assert_eq!(platform.let_go_of_device(Duration::from_secs(10)), Ok(()));
        let device = platform.metal_device(None).expect("the GPU's next device");
        let next = RtBlocks::new(device.clone_ref(), Box::new(Known::default()));
        for ((&capture, old), word) in captures.iter().zip(&taken).zip(expected) {
            let again = next.take_block_replayed(capture, &identity.bytes).unwrap();
            assert_eq!(again.gpu_address, old.gpu_address);
            assert_eq!(refuses(&next, &again), word, "{again:?}");
            // The memory the host can map that the saver's block lay in, or did not.
            let its = next.capture_block(again.id).expect("a capture");
            assert_eq!(its.host_mapped, capture.host_mapped, "{again:?}");
        }
    }

    /// The source mixes the two kinds just where rt takes both of one memory: on a device that has
    /// no other memory for buffers, a card whose driver may compress a buffer's among them, kept
    /// apart they would take more of it and be no safer. Two blocks taken one after the other lie
    /// in one allocation where the memory is the same.
    #[test]
    fn on_vulkan_the_source_mixes_where_rt_takes_both_kinds_of_one_memory() {
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        let blocks = RtBlocks::new(device.clone_ref(), Box::new(Known::default()));
        let allocation = |holds| {
            let block = blocks.take_private_block(MIB, holds).unwrap();
            blocks.held.lock()[&block.id].allocation
        };
        let one = allocation(BlockHolds::Anything) == allocation(BlockHolds::Buffers);
        println!("{}: one memory for both: {one}", device.facts().name);
        assert_eq!(blocks.mixes(), one);
    }

    /// Blocks captured on one device are taken again on the next, made after the first went, as in
    /// a new process: a Shared and a Private one in an allocation with others, and a long one, each
    /// at its GPU address and of its length, known, and holding the bytes written back into it. A
    /// capture under another identity is refused. On a GPU rt takes no block again on, the source
    /// has no identity, gives no capture and refuses every replay.
    #[test]
    fn on_vulkan_rt_blocks_are_taken_again_at_their_addresses_on_the_next_device() {
        let bytes = |n: u8, len: u64| -> Vec<u8> {
            (0..len)
                .map(|i| u8::try_from(i % 251).unwrap() ^ n.wrapping_mul(37))
                .collect()
        };
        let asks = [
            (MemoryClass::Shared, MIB),
            (MemoryClass::Private, MIB),
            (MemoryClass::Private, 3 * MIB),
            (MemoryClass::Private, 33 * MIB),
            (MemoryClass::Shared, 48 * MIB),
        ];
        let write = |blocks: &RtBlocks, block: &BlockInfo, data: &[u8]| match block.contents {
            // SAFETY: the block's mapping is `len` bytes long, and no GPU work uses it.
            Some(at) => unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), at.as_ptr(), data.len());
            },
            None => {
                let mut left = data;
                let mut from = |into: &mut [u8]| {
                    let next = left
                        .split_off(..into.len())
                        .expect("no more bytes than the block's");
                    into.copy_from_slice(next);
                    Ok(())
                };
                blocks.write_private_block(block.id, &mut from).unwrap();
                assert!(left.is_empty(), "{} bytes left", left.len());
            }
        };
        let read = |blocks: &RtBlocks, block: &BlockInfo| -> Vec<u8> {
            let len = usize::try_from(block.len).unwrap();
            match block.contents {
                // SAFETY: as above.
                Some(at) => unsafe { std::slice::from_raw_parts(at.as_ptr(), len).to_vec() },
                None => {
                    let mut bytes = Vec::new();
                    let mut to = |piece: &[u8]| {
                        bytes.extend_from_slice(piece);
                        Ok(())
                    };
                    blocks.read_private_block(block.id, &mut to).unwrap();
                    bytes
                }
            }
        };

        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        let registry_id = device.facts().registry_id;
        let first = RtBlocks::new(device.clone_ref(), Box::new(Known::default()));
        let taken: Vec<BlockInfo> = (asks.iter())
            .map(|&(class, len)| first.take_block(class, len).unwrap())
            .collect();
        let Ok(identity) = first.replay_identity() else {
            println!("{}: no VM is suspended here", device.facts().name);
            // Off Linux a driver may give a block again.
            let blocks = device.rt().buffer_device_address_capture_replay();
            assert_eq!(first.capture_block(taken[0].id).is_some(), blocks);
            let capture = BlockCapture {
                class: MemoryClass::Shared,
                alloc_len: taken[0].len,
                offset: 0,
                len: taken[0].len,
                gpu_address: taken[0].gpu_address,
                opaque_buffer_address: 1,
                opaque_memory_address: 1,
                imported: false,
                buffers_only: false,
                host_mapped: false,
            };
            let replayed = first.take_block_replayed(capture, &[]);
            assert_eq!(replayed.err(), Some(BlockError::Replay));
            return;
        };
        println!(
            "{}: {} bytes of identity",
            device.facts().name,
            identity.bytes.len()
        );
        let captures: Vec<BlockCapture> = (taken.iter())
            .map(|block| first.capture_block(block.id).expect("a capture"))
            .collect();
        for (block, capture) in taken.iter().zip(&captures) {
            assert_eq!(
                (capture.class, capture.len, capture.gpu_address),
                (block.class, block.len, block.gpu_address)
            );
        }
        assert_eq!(first.capture_block(BlockId(u64::MAX)), None);
        drop(first);
        drop(device);
        assert_eq!(platform.let_go_of_device(Duration::from_secs(10)), Ok(()));

        let device = platform.metal_device(None).expect("the GPU's next device");
        assert_eq!(device.facts().registry_id, registry_id);
        let known = Known::default();
        let next = RtBlocks::new(device.clone_ref(), Box::new(known.clone()));
        assert_eq!(next.replay_identity().as_ref(), Ok(&identity));
        let mut other = identity.bytes.clone();
        other.push(b'x');
        let refused = next.take_block_replayed(captures[0], &other);
        assert_eq!(refused.err(), Some(BlockError::Replay));
        let again: Vec<BlockInfo> = (captures.iter())
            .map(|&capture| next.take_block_replayed(capture, &identity.bytes).unwrap())
            .collect();
        for (n, (block, old)) in again.iter().zip(&taken).enumerate() {
            assert_eq!(
                (block.class, block.len, block.gpu_address),
                (old.class, old.len, old.gpu_address)
            );
            assert_eq!(
                known.0.lock().get(&block.id.0),
                Some(&(block.gpu_address, block.len))
            );
            write(&next, block, &bytes(u8::try_from(n).unwrap(), block.len));
        }
        for (n, block) in again.iter().enumerate() {
            assert!(
                read(&next, block) == bytes(u8::try_from(n).unwrap(), block.len),
                "block {n}'s bytes"
            );
        }
        // A block taken now lies in none of them.
        let new = next.take_block(MemoryClass::Shared, MIB).unwrap();
        for block in &again {
            assert!(
                new.gpu_address + new.len <= block.gpu_address
                    || block.gpu_address + block.len <= new.gpu_address,
                "{new:?} in {block:?}"
            );
        }
    }

    /// The platform's device made under a host-memory limit (`ApiPlatform::limit_host_memory`),
    /// on the GPU the test holds: Shared blocks of 48 MiB, each in an allocation of its own, are
    /// taken until rt refuses one as it would take the host memory the device holds past the
    /// limit (rt's `Limit::HostMemory`), which the source answers as the host's memory run out
    /// ([`BlockError::OutOfMemory`]), counted once under rt's refused limits; rt's charge of that
    /// memory (`Gauges::host_bytes`) never passes the limit.
    #[test]
    fn on_vulkan_rt_blocks_refuse_a_take_past_the_host_memory_limit() {
        const LIMIT: u64 = 256 * MIB;
        const LEN: u64 = 48 * MIB;
        let platform = crate::rt_test_end::platform();
        platform.limit_host_memory(Some(LIMIT));
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        let blocks = RtBlocks::new(device.clone_ref(), Box::new(Known::default()));
        let charge = || device.rt().counters().gauges().host_bytes;
        let limit = reims_vgpu_vulkan::rt_platform::unbuilt::RtRefusal::Limit.code();
        let before = counted(limit);
        let most = usize::try_from(LIMIT / LEN).unwrap();
        let mut taken = Vec::new();
        let refused = loop {
            assert!(taken.len() <= most, "{} blocks taken", taken.len());
            let block = blocks.take_block(MemoryClass::Shared, LEN);
            assert!(charge() <= LIMIT, "rt's charge {} past {LIMIT}", charge());
            match block {
                Ok(block) => taken.push(block),
                Err(error) => break error,
            }
        };
        assert_eq!(refused, BlockError::OutOfMemory);
        assert!(!taken.is_empty(), "the limit held no block of {LEN} bytes");
        assert_eq!(counted(limit), before + 1);
        for block in taken {
            assert_eq!(blocks.release_block(block.id), Ok(()));
        }
    }

    /// The platform's source of blocks holds its device's handle, which the release's let-go of
    /// the device waits for, on the GPU the test holds: a let-go while the source lives ends at
    /// its bound by one handle beyond the platform's, the device kept, and the next ask answers
    /// the same device, whose blocks the source still takes and gives back. Once the source goes,
    /// on another thread, a block still held in it given back at its drop, the let-go tears the
    /// device down on its own thread: it returns after the source's drop, rt's gauges of the
    /// device at zero.
    #[test]
    fn on_vulkan_rt_the_let_go_of_the_device_waits_for_its_block_source() {
        const HELD: Duration = Duration::from_millis(300);
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        let counters = device.rt().counters();
        let id = device.id();
        let source = platform.block_source(&device).expect("rt's blocks");
        let block = source.take_block(MemoryClass::Shared, MIB).unwrap();
        drop(device);

        let held = platform.let_go_of_device(Duration::from_millis(200));
        assert!(
            (held.as_ref()).is_err_and(|why| why.contains("by 1 handles beyond the platform's")),
            "{held:?}"
        );
        let again = platform
            .metal_device(None)
            .expect("the device the let-go kept");
        assert_eq!(again.id(), id, "the next ask's device");
        drop(again);
        assert_eq!(source.release_block(block.id), Ok(()));
        let kept = source.take_block(MemoryClass::Private, MIB).unwrap();
        assert_eq!(kept.class, MemoryClass::Private);

        let clock = reims_vgpu_vulkan::os::OsClock::new();
        std::thread::scope(|scope| {
            let start = clock.now_mono();
            let holder = scope.spawn(move || {
                std::thread::sleep(HELD);
                drop(source);
            });
            assert_eq!(platform.let_go_of_device(Duration::from_secs(10)), Ok(()));
            let took = clock.now_mono().saturating_duration_since(start);
            assert!(
                took >= HELD,
                "the let-go took {took:?}, the source held {HELD:?}"
            );
            assert_eq!(counters.gauges(), metal2vulkan_runtime::Gauges::default());
            holder.join().expect("the source's drop");
        });
    }
}
