//! [`HostMemoryBlocks`], the guest's Shared pool's [`BlockSource`] where the host says its
//! hypervisor takes no cacheable mapping of the GPU's own memory as guest memory
//! (`GraphicsConfig::pool_host_memory`, the C API's `pool_host_memory`), on Linux:
//! each block is memory of the library's own, a memfd it maps shared
//! (`reims_vgpu_vulkan::os::RegionMemory`), imported into the rt device as a dma-buf of its pages
//! (`rt_platform::import_host_block`, rt's `Device::import_dma_buf`). The pool hands the host the
//! memfd's mapping to map into the guest (`PoolHost::add`; QEMU: a RAM region over it), as it does
//! the guest's RAM.
//!
//! The pool maps each of its blocks into the guest. Linux's KVM on arm64 takes a cacheable
//! `VM_PFNMAP` mapping, as a GPU driver's mapping of its own memory is, as a memory slot only
//! where the CPU has stage-2 forced write-back and `CACHE_DIC` (`kvm_arch_prepare_memory_region`,
//! which userspace reads as `KVM_CAP_ARM_CACHEABLE_PFNMAP_SUPPORTED`), and refuses the slot
//! elsewhere, where QEMU then exits at the pool's first piece: on an M1 Pro under Fedora Asahi
//! Remix 45's kernel `7.3.4-401.asahi.fc45`, whose Honeykrisp (Mesa 26.2.7) maps all of its
//! memory so (**measured** 2026-11-24, issue #174). A memfd's mapping is ordinary shared memory,
//! which KVM maps as guest memory as it maps the guest's RAM, cached; the host's mapping is
//! cached too, and the GPU reaches the pages through the dma-buf's import, as it reaches the
//! guest's no-copy buffers. So every view of a block is the same cached memory.
//!
//! A block is known to the rt platform's device from its take until just before it goes back
//! (`rt_platform::KnownBlocks`, as [`super::RtBlocks`]' are), which also keeps its host address,
//! the memfd's mapping, for the device's reads of the guest's bytes in it. A block given back is
//! dropped: rt frees the import once nothing of the GPU's holds it, and the import's release then
//! unmaps the memory. Each block is one import, one of the device's `maxMemoryAllocationCount`
//! allocations; the pool's blocks are 16 MiB ([`super::BLOCK_LEN`]) but for longer takes.
//!
//! A block longer than one dma-buf holds (udmabuf's `size_limit_mb`: by default 64 MiB on Linux
//! 7.2, the oldest Linux the device runs on, and `INT_MAX` MiB, no limit, from 7.3; a memfd is one
//! run of file pages, so `list_limit` never binds) is imported as several dma-bufs bound behind
//! one buffer where the device binds them so (rt's `dma_buf_granule`, which Mesa's Intel driver
//! answers none of), as a no-copy buffer's pages are; elsewhere such a take is refused, so a take
//! past one dma-buf's bytes needs that granule. The pool's own blocks, 16 MiB, fit one dma-buf;
//! only a take of a single buffer longer than the limit asks for more.
//!
//! The device's start imports one block of 64 KiB and gives it back ([`HostMemoryBlocks::check`]),
//! so a GPU that refuses host memory as a dma-buf (NVIDIA's driver, by rt's rule for dma-bufs, or a
//! host with no udmabuf) refuses the device there, with one line, rather than at the guest's
//! first take. A take refused later answers no block, counted ([`REFUSED_CODE`]), the first of
//! each cause logged.
//!
//! The source makes no Private blocks: the guest's Private blocks (`PrivateBlocks`) never reach
//! the guest's address space and take the platform's own source.

use std::collections::HashMap;
use std::ptr::NonNull;

use metal2vulkan_runtime as rt;
use parking_lot::Mutex;
use reims_vgpu_vulkan::rt_platform::{RtDevice, RtObj};

use super::rt_blocks::Knowing;
use super::{BlockError, BlockId, BlockInfo, BlockSource, MemoryClass};

/// A block's length is a multiple of this: 64 KiB, the C API's `pool_add` unit and rt's
/// granule.
const GRANULE: u64 = 64 << 10;

/// The code whose count is the takes of host memory refused: the host gave no memory, or the
/// device did not import it ([`HostMemoryBlocks::take_block`], [`HostMemoryBlocks::check`]).
pub const REFUSED_CODE: &str = "pool-host-memory-refused";

/// The pool's blocks of host memory, imported into an rt device, with the handle of each one
/// handed out (the module's docs).
pub(crate) struct HostMemoryBlocks {
    /// The platform's handle of the device, which its let-go counts (`RtBlocks`' docs).
    device: RtObj<RtDevice>,
    /// The blocks the platform's device knows, where each block handed out is known.
    known: Box<dyn Knowing>,
    /// The handle of each block handed out, by its number.
    held: Mutex<HashMap<BlockId, rt::Block>>,
}

impl HostMemoryBlocks {
    /// A source of blocks of host memory imported into `device`, with none handed out, each known
    /// in `known` while it is; holding `device` until it goes.
    pub(crate) fn new(device: RtObj<RtDevice>, known: Box<dyn Knowing>) -> HostMemoryBlocks {
        HostMemoryBlocks {
            device,
            known,
            held: Mutex::new(HashMap::new()),
        }
    }

    /// Takes a block of 64 KiB and gives it back, as the device's start does where its pool's
    /// blocks are host memory (the module's docs): why not where the take is refused, counted
    /// ([`REFUSED_CODE`]) and logged by the caller alone.
    pub(crate) fn check(&self) -> Result<(), String> {
        let block = (self.import(GRANULE))
            .inspect_err(|_| reims_vgpu_vulkan::answer::count_kind(REFUSED_CODE))?;
        self.release_block(block.id)
            .map_err(|e| format!("the device's block went back refused: {e:?}"))
    }

    /// [`BlockSource::take_block`]'s Shared block of `len` bytes, a multiple of 64 KiB: why
    /// none, uncounted.
    fn import(&self, len: u64) -> Result<BlockInfo, String> {
        let memory = reims_vgpu_vulkan::os::RegionMemory::new(len)
            .ok_or("the host gave no memory for it")?;
        let contents = NonNull::new(memory.base());
        let block = reims_vgpu_vulkan::rt_platform::import_host_block(&self.device, memory, len)?;
        let Some(gpu_address) = block.gpu_address else {
            let _ = self.device.rt().release_block(block);
            return Err("metal2vulkan-runtime states no GPU address for it".to_owned());
        };
        let info = BlockInfo {
            id: BlockId(block.id.get()),
            class: MemoryClass::Shared,
            len,
            gpu_address,
            contents,
        };
        self.known.know(block.clone());
        self.held.lock().insert(info.id, block);
        Ok(info)
    }
}

impl BlockSource for HostMemoryBlocks {
    /// A block of `len` bytes rounded up to 64 KiB of new host memory, zeros, imported into the
    /// device, known from now. Err: [`BlockError::Length`] for a Private block, which the source
    /// makes none of, and for a length of 0 or past the address space;
    /// [`BlockError::OutOfMemory`] where the host gives no memory, or the device refuses the
    /// import or states no GPU address for it, counted ([`REFUSED_CODE`]), the first of each
    /// cause logged.
    fn take_block(&self, class: MemoryClass, len: u64) -> Result<BlockInfo, BlockError> {
        if class != MemoryClass::Shared || len == 0 {
            return Err(BlockError::Length);
        }
        let len = len
            .checked_next_multiple_of(GRANULE)
            .ok_or(BlockError::Length)?;
        self.import(len).map_err(|why| {
            reims_vgpu_vulkan::counted_warn!(
                REFUSED_CODE, kind: why,
                "pool: a block of {len} bytes of host memory was not imported into the GPU: {why}; \
                 the take is refused"
            );
            BlockError::OutOfMemory
        })
    }

    /// Gives `block`'s handle back to rt, out of the map, forgotten first: rt frees the import
    /// once nothing of the GPU's holds it, and its memory goes then. Err:
    /// [`BlockError::NotHeld`] for a number the source did not hand out, or gave back already.
    fn release_block(&self, block: BlockId) -> Result<(), BlockError> {
        let handle = self.held.lock().remove(&block);
        let handle = handle.ok_or(BlockError::NotHeld)?;
        self.known.forget(handle.id);
        (self.device.rt().release_block(handle)).map_err(|_| BlockError::NotHeld)
    }

    /// rt's `Device::free_given_back`.
    fn free_given_back(&self) {
        self.device.rt().free_given_back();
    }
}

impl Drop for HostMemoryBlocks {
    /// Gives every block still handed out back to rt, each forgotten first, then the device.
    fn drop(&mut self) {
        let held: Vec<rt::Block> = self.held.get_mut().drain().map(|(_, b)| b).collect();
        for block in held {
            self.known.forget(block.id);
            let _ = self.device.rt().release_block(block);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_vulkan::core::platform::Handle as _;

    use super::*;
    use crate::platform::ApiPlatform as _;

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

    /// A Shared block is host memory imported into the device: its length the ask rounded up to
    /// 64 KiB, at a GPU address, its host mapping zeros the test writes and reads back, known from
    /// its take until its release, and given back by its number once. A Private block, and one
    /// of no bytes, are refused. Where the device imports no host memory as a dma-buf (NVIDIA's
    /// driver, or no udmabuf on the host), the start's check and a take are refused, counted, and
    /// the test says so.
    #[test]
    fn on_vulkan_host_memory_blocks_are_imported_host_memory() {
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        println!("rt's device: {}", device.facts().name);
        let known = Known::default();
        let blocks = HostMemoryBlocks::new(device.clone_ref(), Box::new(known.clone()));
        let refused = crate::platform::counted(REFUSED_CODE);
        if let Err(why) = blocks.check() {
            assert_eq!(crate::platform::counted(REFUSED_CODE), refused + 1);
            let take = blocks.take_block(MemoryClass::Shared, MIB);
            assert_eq!(take.err(), Some(BlockError::OutOfMemory));
            assert_eq!(crate::platform::counted(REFUSED_CODE), refused + 2);
            assert!(known.0.lock().is_empty());
            println!("no host memory imported here ({why}): refused, counted; the rest unchecked");
            return;
        }
        assert!(known.0.lock().is_empty(), "the check's block given back");
        let block = blocks
            .take_block(MemoryClass::Shared, MIB + 1)
            .expect("a block, as the check's");
        assert_eq!(block.class, MemoryClass::Shared);
        assert_eq!(block.len, MIB + GRANULE);
        assert_ne!(block.gpu_address, 0, "{block:?}");
        let contents = block.contents.expect("a host block's mapping");
        // SAFETY: the mapping spans the block, which the test holds while it reads and writes.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), block.len as usize) };
        assert!(bytes.iter().all(|&b| b == 0), "new memory is zeros");
        bytes.fill(0xA5);
        assert!(bytes.iter().all(|&b| b == 0xA5));
        assert_eq!(
            known.0.lock().get(&block.id.0),
            Some(&(block.gpu_address, block.len))
        );
        assert_eq!(
            blocks.take_block(MemoryClass::Private, MIB).err(),
            Some(BlockError::Length)
        );
        assert_eq!(
            blocks.take_block(MemoryClass::Shared, 0).err(),
            Some(BlockError::Length)
        );
        assert_eq!(blocks.release_block(block.id), Ok(()));
        assert!(known.0.lock().is_empty());
        assert_eq!(blocks.release_block(block.id), Err(BlockError::NotHeld));
        assert_eq!(crate::platform::counted(REFUSED_CODE), refused);
    }

    /// A take past Linux 7.2's default limit of 64 MiB a dma-buf, 64 MiB and 64 KiB: where the
    /// host's limit (`size_limit_mb`, `INT_MAX` MiB by default from 7.3) holds it, it is one
    /// dma-buf, taken whatever the device binds; where it does not, it is several dma-bufs where
    /// the device binds them behind one buffer (rt's `dma_buf_granule`), and refused, counted,
    /// where the device binds none so (the module's docs). A block taken is one mapping the host
    /// writes, its whole length known. The test says which the host's limit made it, and says so
    /// where the device imports no host memory at all.
    #[test]
    fn on_vulkan_a_take_past_64_mib_is_one_dma_buf_or_several_where_the_device_binds_them() {
        let platform = crate::rt_test_end::platform();
        let device = platform.metal_device(None).expect("rt's device on the GPU");
        println!("rt's device: {}", device.facts().name);
        let known = Known::default();
        let blocks = HostMemoryBlocks::new(device.clone_ref(), Box::new(known.clone()));
        if let Err(why) = blocks.check() {
            println!("no host memory imported here ({why}); unchecked");
            return;
        }
        // udmabuf's limit as the platform reads it: Linux 7.2's default, 64 MiB, where the host
        // shows none.
        let limit = std::fs::read_to_string("/sys/module/udmabuf/parameters/size_limit_mb");
        let limit = limit.ok().and_then(|l| l.trim().parse::<u64>().ok());
        let limit = limit.unwrap_or(64);
        let len = 64 * MIB + GRANULE;
        let several = limit.saturating_mul(MIB) < len;
        let refused = crate::platform::counted(REFUSED_CODE);
        let take = blocks.take_block(MemoryClass::Shared, len);
        let granule = device.rt().dma_buf_granule();
        let dma_bufs = if several {
            "several dma-bufs"
        } else {
            "one dma-buf"
        };
        println!("udmabuf's limit {limit} MiB: {dma_bufs}; rt's dma-buf granule {granule:?}");
        if several && granule.is_none() {
            assert_eq!(take.err(), Some(BlockError::OutOfMemory));
            assert_eq!(crate::platform::counted(REFUSED_CODE), refused + 1);
            return;
        }
        let block = take.expect("a block of the dma-bufs");
        assert_eq!(block.len, len);
        let contents = block.contents.expect("a host block's mapping");
        // SAFETY: the mapping spans the block, which the test holds while it writes and reads.
        let bytes = unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), len as usize) };
        let last = bytes.len() - 1;
        (bytes[0], bytes[last]) = (0x11, 0x22);
        assert_eq!((bytes[0], bytes[last]), (0x11, 0x22));
        // rt's block of several dma-bufs may run past the take, its last padded to the granule.
        let known_as = known.0.lock().get(&block.id.0).copied();
        assert!(
            known_as.is_some_and(|(at, known_len)| at == block.gpu_address && known_len >= len),
            "{known_as:?} for {block:?}"
        );
        assert_eq!(blocks.release_block(block.id), Ok(()));
        assert_eq!(crate::platform::counted(REFUSED_CODE), refused);
    }

    /// On the rt platform, a device whose host says its hypervisor takes no cacheable mapping of
    /// the GPU's own memory as guest memory (`pool_host_memory`) takes its pool's blocks of host
    /// memory, its start line naming them, where the GPU imports host memory as a dma-buf; where
    /// it does not (NVIDIA's driver, or no udmabuf on the host), the device is refused at its
    /// start, `Error::HostResources`, with one line, and takes no block of the GPU's own memory.
    /// A device whose host says nothing takes the GPU's own memory, its line naming it.
    #[test]
    fn on_vulkan_a_device_takes_host_memory_where_its_host_says_or_is_refused() {
        use crate::{GraphicsCallbacks, GraphicsConfig, GraphicsDevice, PoolConfig};

        let config = |host_memory| GraphicsConfig {
            callbacks: GraphicsCallbacks {
                pool_add: Some(Arc::new(|_, _, _| {})),
                pool_remove: Some(Arc::new(|_, _| {})),
                ..GraphicsCallbacks::default()
            },
            pool: Some(PoolConfig {
                physical_address: 52 << 30,
                physical_length: 16 << 30,
            }),
            pool_host_memory: host_memory,
            ..GraphicsConfig::default()
        };
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let pool_lines = || {
            (logs.take().into_iter())
                .filter(|(_, _, line)| {
                    line.contains("its blocks are") || line.contains("the device is refused")
                })
                .map(|(level, _, line)| (level, line))
                .collect::<Vec<_>>()
        };
        let platform = crate::rt_test_end::platform();
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config(false));
        assert!(device.expect("a device").pool_range().is_some());
        let lines = pool_lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0].1;
        assert!(line.ends_with("; its blocks are the GPU's own memory"));

        let refused = crate::platform::counted(REFUSED_CODE);
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config(true));
        let lines = pool_lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        let (level, line) = &lines[0];
        match device {
            Ok(device) => {
                assert!(device.pool_range().is_some());
                assert_eq!(*level, log::Level::Info);
                assert!(line.ends_with(
                    "; its blocks are host memory the GPU imports as dma-bufs, as the host's \
                     hypervisor maps no cached GPU memory into the guest"
                ));
                assert_eq!(crate::platform::counted(REFUSED_CODE), refused);
            }
            Err(error) => {
                assert_eq!(error, crate::Error::HostResources);
                assert_eq!(*level, log::Level::Warn);
                assert!(line.starts_with(
                    "pool: the host's hypervisor maps no cached GPU memory into the guest, and \
                     the GPU refused host memory in its place ("
                ));
                assert_eq!(crate::platform::counted(REFUSED_CODE), refused + 1);
                println!("the GPU imports no host memory here: the device refused at its start");
            }
        }
    }
}
