//! The rt platform's buffers ([`RtBuffer`]): rt's buffers, each a range of a block, made by the
//! device's `newBufferWithLength:options:` ([`of_length`]), `newBufferWithDescriptor:`
//! ([`of_desc`]) and `newBufferWithBytesNoCopy:length:options:deallocator:`
//! ([`over_host_memory`]), and by heaps (`super::heap`), and the textures over their bytes
//! (`super::texture::make_over`), over a plane of an IOSurface the buffer stands for among them
//! (`newTextureWithDescriptor:iosurface:plane:`, at the plane's offset and rows).
//!
//! **Blocks of its own.** A buffer the device makes takes blocks of its own (rt's `take_block`):
//! a Shared or Private one of its storage mode, and for a Managed buffer a Shared one of its
//! bytes and, on a GPU with memory of its own (rt's `has_unified_memory` false), a Private one of
//! its device copy. A take is 64 KiB at least, whatever the buffer's length: placing small buffers
//! in shared blocks is the guest's, by address ("A pinned address"). Its bytes are zeros, as
//! Metal's are: rt zeroes a Shared buffer's through the mapping and a Private one's by a GPU fill
//! ahead of the next command buffer, the platform zeroes a Managed buffer's own bytes (counted by
//! the byte, [`ZEROED_BYTES_CODE`], with a heap's it zeroes, `super::heap`), and rt its device
//! copy: rt says nothing of a block's bytes as it is taken. The buffer holds its blocks; the
//! platform's handles of them go as it is made.
//!
//! **A pinned address.** The guest picks a buffer's GPU address (`setPinnedGPUAddress:`), and rt
//! places no buffer at a chosen address: a buffer's address is Vulkan's device address. A pinned
//! Shared or Private buffer whose range lies in the block the device knows of its class
//! ([`KnownBlocks`], which the graphics lane fills with the blocks the guest sub-allocates) that its
//! descriptor names (core's `BufferDesc::pin_block`: the graphics lane names a Private block the
//! guest's process that asked for the buffer holds) is that range of the block, at the pinned
//! address. Its bytes are the block's as they are, Metal's zeros the block's owner's to give (at
//! its take) and the guest's (in the ranges it takes again), but a Private buffer's, which the
//! guest cannot reach, zeroed (rt's GPU fill). A no-copy buffer is such a range only where its
//! bytes are the block's own mapping there; its deallocator then runs as the buffer goes, the
//! block's memory held by rt for the work that still uses it. A no-copy Managed buffer on a GPU
//! with memory of its own, whose address is its device copy's, keeps that copy at the pin where the
//! known Private block its descriptor names holds it, its bytes where they lie (below); on a GPU
//! that shares the CPU's memory it keeps no copy, so a pin lies at its bytes, as a Shared one's
//! does. Any other pinned buffer is made as an unpinned one, at rt's address, which the guest
//! observes as a `gpuAddress` other than the one it pinned: counted ([`UNPINNED_CODE`]), the
//! process's first with a line. A pin's address alone names no block (`Naming`): a block is
//! found by the number its caller names or by the bytes its mapping holds, so a process's pin is
//! never a range of a block another process holds, whatever address its guest picked and wherever
//! the driver's device addresses lie. reims-vgpu's test
//! `on_vulkan_a_pin_in_another_context_s_private_block_lies_at_rt_s_own` holds it. The guest picks
//! its own addresses in its context's range, `[2^46, 2^47)` (reims-vgpu-graphics'
//! `RGFX_CONTEXT_VA_BASE`), where no device address of the driver's lay on any device measured
//! (2026-11-20, a 64 MiB Shared buffer's): RADV's on the Radeon 780M lie in the upper canonical
//! half (`0xffff8001_03400000`) and on the RX 550 below 2^46 (`0x1_0340_0000`), Intel's Windows
//! driver's on the UHD 630 in the upper half (`0xffffb802_03a80000`), and those on the RTX 3090
//! (NVIDIA) and the Iris Xe (ANV) below 2^46. Vulkan promises none of it. Where one lies there, a
//! process's own pick can be the address of a block the host gave another process: its buffer lies
//! at rt's address, counted, but a GPU pointer the guest builds from its pick reaches that block's
//! bytes. reims-vgpu's test `on_vulkan_the_host_s_own_ranges_lie_outside_every_unit` checks the
//! range on each device it runs on, for a buffer the device makes (a Shared block of rt's), an
//! import of the host's pages ("Imports") and a Private block of the pool's source: rt's three ways
//! to a block's address.
//! A no-copy buffer's bytes that a known Shared block maps are a range of that block, with no
//! import of their own: a Managed buffer's in a slab of the pool or in a pages block's
//! view, and those of a buffer whose pin no known block keeps, which then lies at the block's
//! address plus their offset.
//!
//! **Imports.** A no-copy buffer whose bytes no known block maps is a range of rt's import of the
//! host's pages that hold its bytes (rt's `import_host_memory`): the bytes rounded out to the
//! host's pages, which are mapped as the bytes are, the buffer at the bytes' offset in them;
//! Shared, or Managed over them, rt keeping the device copy where the GPU has memory of its own,
//! whose bytes past `zero_from` start as zeros. Its deallocator runs once rt freed the import,
//! after the buffer and every command buffer that used it are gone, as Metal runs it once the
//! buffer is freed; one of a buffer never made never runs, and is dropped unrun before the make
//! returns, on its thread (`let_go_unrun`). Where the GPU keeps a device copy, a Managed one's
//! bytes that its making names for that copy (all but those past `zero_from`) hold the import
//! too, until the next commit of a command buffer with commands has copied them and its copy has
//! completed (rt's `didModifyRange:` capture), so its deallocator runs no sooner, though the
//! buffer went before. Each import
//! is one Vulkan allocation; each is counted ([`IMPORTS_CODE`]), and the most live at once as that
//! code's highest value ([`IMPORTS_LIVE_MOST_CODE`]); each again, with the most live at once,
//! under the kind of the make that asked for it on its thread (`crate::answer::making_as`), or
//! [`IMPORTS_UNNAMED`] where no make named one, so the kinds' counts sum to the total. Option bit
//! 24 (read-only) is taken and answered without, as Metal does ("Read-only memory").
//!
//! **Read-only memory.** Metal's GPU drops a kernel's and a blit's writes to a no-copy buffer or
//! heap of option bit 24, and to the pages a guest process maps read-only, and the CPU and later
//! command buffers read the pages' bytes (measured on the M3 Max, the 5300M and the UHD 630,
//! docs/graphics-kext/dgpu-oracle.md, Q38); Vulkan has no memory that drops writes, and rt no
//! read-only import. So such pages are imported as a copy whose GPU writes are dropped, the pages
//! written into it at each commit that uses it (`super::copied`, "Writes dropped"), never by
//! their pointer or a dma-buf, which the GPU would write: a pages block's view its process maps
//! read-only (`import_known`'s `access`), whose address the guest's buffers over the block are
//! pinned in, and a buffer or heap of option bit 24 with no pin, over a copy of its own. Each such
//! import is counted ([`IMPORTS_READ_ONLY`]), and as a copy ([`IMPORTS_COPIED`]). A render pass's
//! store into a texture over such a copy completes and is dropped with the copy's other writes, as
//! the 5300M and the UHD 630 answer; the M3 Max faults it: counted at the pass
//! ([`super::copied::STORE_OUTS_CODE`]). A buffer or heap of option bit 24 pinned in a known block
//! that is no such copy stays there, at the guest's address, where the GPU's writes reach the
//! bytes, as the 5300M's and the UHD 630's reach a bit-24 buffer's writable pages (bit 24 does
//! nothing on the x86 Macs, Q38), where the M3 Max drops them: counted ([`READ_ONLY_CODE`]), the
//! process's first with a line.
//!
//! **Dma-bufs of the pages** (Linux). A GPU may take no pointer to some pages: RADV refuses the
//! pages of a shared mapping of a memfd at the import, as the guest's RAM, the views of its pages
//! and a graphics device's region are (rt's `import_host_memory`; the region's memory,
//! `crate::os::RegionMemory`). There the import is of a dma-buf of the files behind the
//! pages instead (`crate::os::dma_buf_of_host`, rt's `import_dma_buf`), one dma-buf a block, so
//! the bytes are the same pages the CPU's mapping reaches. One holds as many runs of file pages as
//! udmabuf's `list_limit` takes, and as many bytes as its `size_limit_mb`: at the stock limit of
//! 1,024 runs about 4 MiB of a guest buffer, whose pages are nearly each a run of their own
//! (`crate::os::linux::device_lend`'s measured note). Pages past either go as several dma-bufs,
//! cut where one's limits end at multiples of rt's granule and the last padded with zeroed memory
//! of its own (`crate::os`'s `dma_bufs_of_host`), which rt binds behind one buffer, its addresses
//! running across them as over one range (rt's `import_dma_bufs`), counted
//! ([`IMPORTS_DMA_BUFS`]). One dma-buf whose bytes are a multiple of 64 KiB is bound behind a
//! buffer so too on a device that can make the import again at its address (Mesa's RADV; rt's
//! `dma_buf_replay_granule`), by a sparse bind rt's next submission waits for
//! (`rt-sparse-binds`). Where rt binds none so on the device (no granule: Mesa's Intel driver),
//! the host makes none, or rt refuses them, counted ([`IMPORTS_DMA_BUFS_REFUSED`]), the pages are imported as a copy ("A
//! copy at the refusal point"), counted as too large with their runs and bytes
//! ([`IMPORTS_TOO_LARGE`], `super::diag::import_path`); so are pages with no file behind them. rt
//! answers no `contents` for a dma-buf's block: until it takes the mapping, the device keeps the
//! host address of the pages the dma-buf holds for it ([`KnownBlocks`]), which a buffer in the
//! block answers as its `contents` and a pinned buffer over those bytes is a range of, as over a
//! block rt maps. A Managed buffer over such a block is a range of it too, counted
//! ([`MANAGED_OVER_DMA_BUF`]): where the GPU keeps a device copy, rt fills it by a GPU copy from
//! the block at the commit that takes the ranges named since, as over any Shared block. Each
//! import is counted by the way it was made or refused ([`IMPORTS_POINTER`], [`IMPORTS_DMA_BUF`],
//! [`IMPORTS_COPIED`], [`IMPORTS_REFUSED`]). The imports of one dma-buf bound behind a buffer that
//! live a while are merged into few, their blocks and addresses as they were (`super::merge`), as
//! amdgpu takes each live import in every submission.
//!
//! On a device of one memory the dma-buf goes first, and the pages' pointer only where the host
//! makes none, the pages are more than one holds and the device binds no several, or rt refuses it:
//! a texture in place over a pointer's import has its bytes copied out and back as rt makes it, so
//! a write of the guest's CPU meanwhile is lost, and over a dma-buf's rt copies none
//! (`Buffer::new_texture_in_place_fenced`'s docs), so nothing has to wait for it. **Measured** on
//! an Iris Xe (ANV of Mesa 26.2.6), medians of two rounds: an import of 16 KiB takes 44 and 75 us
//! as a dma-buf and 23 us by its pointer, one of 1 MiB 94 and 116 us against 18 and 40, and one of
//! 64 MiB 1.9 and 2.4 ms against 0.04 and 0.06; the GPU copies 64 MiB out of either and into either
//! as fast. A make that copies bytes out and back takes about 0.5 ms more. Each dma-buf keeps a
//! file open while its import lives, so past a quarter of the process's limit pages go by their
//! pointer first (`files_left`).
//!
//! **Pages no pin takes** (Linux). A view of a guest's pages of more than one run may be mapped
//! through udmabuf's dma-bufs (`crate::os::linux`'s `vm` docs, "Views through dma-bufs"): a
//! `VM_PFNMAP` mapping, which no kernel pin takes. Its pointer never goes to rt: NVIDIA's driver
//! refused rt's import of such a pointer (`VK_ERROR_OUT_OF_DEVICE_MEMORY`, RTX 3090, driver
//! 620.70.06, 2026-11-19), and a boot whose views were so mapped then had 32 of rt's Vulkan calls
//! refused, a pipeline's among them, and a black desktop, where one with no such views had none.
//! Pages a byte of which lies in such a mapping
//! (`crate::os`'s `through_dma_bufs`) are imported as a dma-buf of the files behind them first,
//! or as several past one's limits, as above; where the host makes none or rt refuses them, they
//! are mapped from their files (`crate::os`'s `map_for_pointer`) and imported by their pointer,
//! counted ([`IMPORTS_FROM_FILES`]), and each as why no dma-buf was imported too: too large for
//! one, with their runs ([`IMPORTS_FROM_FILES_TOO_LARGE`], `super::diag`'s import paths), refused
//! by rt ([`IMPORTS_FROM_FILES_DMA_BUF_REFUSED`]), or none made by the host
//! ([`IMPORTS_FROM_FILES_NO_DMA_BUF`]), the process's first of each with a line saying why, rt's
//! refusal named; where they cannot all be mapped so (near the views' budget), or rt refuses that
//! pointer, they are imported as a copy, with no pointer of theirs asked of rt while a page of
//! them lies in a dma-buf's mapping. So that no view is mapped twice, through dma-bufs and then
//! from its files, views that would be are mapped from their files at once, as the Vulkan
//! platform's are where its device's probe finds them imported so, by rt's own answers: where the
//! device binds no several dma-bufs behind one buffer (rt's `dma_buf_granule`, `None`, read as the
//! device is made: `crate::os`'s `learn_dma_buf_granule`), each view more than one dma-buf holds,
//! from the first, counted with its runs (`crate::os`'s `views_past_one_dma_buf`, `super::diag`'s
//! import paths); and from rt's first refusal of a view's one dma-buf on, which rt answers only
//! at the call, every view (`crate::os`'s `views_need_files`). Such a view's import then takes
//! its pointer with nothing mapped again. On NVIDIA's driver rt refuses the first view's one
//! dma-buf so, by its rule for dma-bufs (it imports one only into a host-visible, host-coherent
//! type): measured on an RTX 3090 (driver 620.70.06, 2026-11-20), the query of a udmabuf's fd
//! offers types 0x11, none of them both, so a boot there counts one
//! [`IMPORTS_FROM_FILES_DMA_BUF_REFUSED`], at the process's first such view, and maps every later
//! view from its files, which the guest does not see. Pages in no dma-buf's mapping go by their
//! pointer first.
//! From before an import asks where its pages lie until rt frees an import of their pointer, the
//! platform holds their mappings as they are (`crate::os`'s `MappingsHeld`), so no fold of the
//! views maps them through dma-bufs under it (`vm`'s docs, "Folding back").
//!
//! **An address taken again** (Linux). A guest that is suspended and comes back in a later process
//! holds the GPU addresses it held, its imports' among them. Vulkan gives a buffer its address
//! again, and the memory of an import none, so rt binds an import whose bytes are multiples of a
//! granule (rt's `dma_buf_replay_granule`) behind a buffer of its own, which a later device makes
//! again at its address (rt's `import_dma_bufs_replayed`). An import made for a guest's own
//! object, in which it holds addresses (`crate::answer::MadeCodes`' `addressed`), is therefore
//! made as such dma-bufs first, on a device that has such a granule: the pages cut and padded as
//! above. Where it cannot be, the pages go as any others do, counted ([`IMPORTS_NOT_AGAIN`]). An
//! import made again (`made_again`'s number of the make) is at its address or refused: by no other
//! way. A copy's block is rt's own, taken again at its address (rt's `take_block_replayed`).
//!
//! **A copy at the refusal point.** Pages that rt imports neither by their pointer nor as
//! dma-bufs of their files (on Linux past one dma-buf's limits where no several are imported, with
//! no file behind them, near the views' budget, or refused by the driver; elsewhere wherever rt
//! refuses their pointer) are
//! imported as a copy (`super::copied`), as rt refused nothing: a Shared block of rt's own that
//! holds their bytes, which no import makes, so a texture over a buffer in it lies in place where
//! the device's linear image takes the texture, as over any Shared block of rt's; an image for
//! views in place over one is refused (`RtObj::<RtBuffer>::new_texture_in_place_for_views`). A
//! buffer in the copy's block answers the pages as its `contents`, and a pinned buffer over the
//! pages is a range of the block, as over a dma-buf's ([`KnownBlocks`]); such a pinned buffer
//! holds the copy and syncs it as the copy's own buffer does, its GPU writes dropped where the
//! copy's are. The copy is synced byte by byte: at each commit that uses it the bytes the CPU
//! changed in the pages since they and the copy last agreed are written into the copy, and at
//! each completion of a
//! command buffer whose uses of it can write it, before its completed handlers run or a waiter
//! returns, the bytes the GPU changed in the copy are written into the pages where the CPU did not
//! change them since, a byte both changed keeping the CPU's. A command buffer syncs the bytes its
//! uses reach alone, rounded out to 4 KiB chunks, up to 16 runs each for reads and writes:
//! a blit's, a buffer's and a texture's over a buffer. A heap, a texture over a heap or over
//! a buffer that went, a run past 16 and an escaped copy sync the whole copy (`super::copied`,
//! "By the bytes each use reaches"). A Managed buffer's `didModifyRange:` over a copy, on a GPU
//! where rt keeps a device copy, copies the range in as it is named (`super::copied`, "Named to a
//! device copy").
//! The import's
//! deallocator runs as the copy goes, after the objects over it and every command buffer that
//! used it are gone (`super::copied`, "Released"); rt frees the block once no buffer over it and
//! no command buffer that used it remains. Counted
//! ([`IMPORTS_COPIED`]), the process's first with a line; a copy whose block rt refuses is rt's
//! refusal of the pages, counted, and nil. Pages copied as rt
//! refused both a dma-buf of theirs and their pointer, in either order, are counted as such too
//! ([`IMPORTS_DMA_BUF_AND_POINTER_REFUSED`]), the process's first with a line naming both
//! refusals. Where it differs
//! from Metal's GPU, which reads and writes the pages in place: the GPU sees a CPU write made after
//! a commit only at the next commit, of any queue; a command buffer rt holds at its commit for a
//! shared event's value reads the bytes as they were at its commit; an event value the GPU signals
//! may be seen before its command buffer's writes are merged back; and rt's own reads and writes
//! of the block's bytes (a texture's over the buffer, on the CPU) are of the copy.
//!
//! **Answers.** A buffer's resource options are the asked ones without bits 20 and 24, Metal's
//! default hazard tracking resolved to tracked, as the Vulkan platform's runtime answers them. A
//! Private buffer's `contents` is NULL. `didModifyRange:` of a Managed buffer is rt's, which copies
//! the range into the device copy at the first commit, on any queue, of a command buffer whose
//! encoders name the buffer; of any other it does nothing, as Metal's.
//!
//! **Refusals.** What Metal refuses is nil, counted as Metal's refusal (`rt-refused-metal`): a
//! length of 0 or past rt's longest buffer, an option value Metal has none of, a Memoryless
//! buffer, option bit 24 on a buffer the device makes, a Private no-copy buffer, a deallocator of a
//! buffer that is not no-copy, a texture over a plane past 0 of a surface without planes. What rt
//! refuses is nil, counted under rt's kind, but for a linear texture of a shape rt makes no
//! texture over a buffer of (below). A buffer of bytes the device copies, which no caller asks for,
//! is unbuilt ([`Unbuilt::Buffer`]), and so is a texture over a surface's plane of a format
//! that reads beside the plane ([`Unbuilt::IosurfaceTexture`]), but for a texture over plane 0 of
//! a two-plane surface of the fifteen YCbCr formats rt holds as their planes, which rt makes
//! over both planes ([`ycbcr_conversion`], which says where they stay unbuilt).
//!
//! **Tiled textures** (`newTiledTextureWithDescriptor:offset:bytesPerRow:`): rt's tiled form
//! (`Buffer::new_tiled_texture`), of one level or more, an image of its own that takes the
//! buffer's rows at its first use and again at the first use after each `didModifyData` or
//! `replaceRegion:` of its first level, its other levels made from the first at each take, as the
//! x86 Macs' tiled texture is: a filterable format's by the device's linear filter, an integer
//! format's each the bottom-right texel of the 2x2 above it, and `RGB9E5Float`'s zero, where
//! Metal's GPUs make integer and `RGB9E5Float` levels each its own way (rt's
//! `Buffer::TILED_LEVELS_NOTE`, counted for each such texture of more than one level as rt's
//! precision notes are, `super::precision`). A GPU write into it stays in the image. rt makes one over a
//! Shared buffer and over a Managed one with no device copy, and refuses one over any other, as
//! Metal answers nil there; nil, counted under rt's kind, where rt refuses it. A block-compressed,
//! depth or stencil format is Metal's refusal at any level count, as Metal's validation ends the
//! make (rt's `Refusal::BufferTextureFormat`): nil, counted as Metal's refusal and under its
//! class's code ([`tiled_refused_code`]), whatever refuses the make. rt makes no tiled
//! texture of more than one level of a format whose levels its blits do not make on the device
//! (`Gap::MipmapFilter`: an integer format whose blits the device does not take, a float one it
//! does not filter, or one the image holds through a conversion that is not linear) or of a shape
//! it makes none over a buffer of (`Gap::TextureOverBuffer`), which the x86 Macs make: the
//! platform makes each such one by its own take, of level 0 alone, its later levels not made
//! (`super::tiled`), counted as [`TILED_LEVELS_GAP_CODE`] ([`tiled_levels_gap`]). A tiled texture
//! of more than one level is made only of rows Metal takes (`tiled::bad_layout`): any other is
//! nil, counted as Metal's refusal.
//!
//! **Textures over a buffer** (`newTextureWithDescriptor:offset:bytesPerRow:`, which the guest's
//! `newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:` asks for too): of a shape rt
//! makes over a buffer (`over_buffer_shape`). Of any other, a 2D array among them, nil, without
//! asking rt, which refuses each there as its gap, and counted nowhere.
//!
//! **Deferred memory** ([`deferred_of_length`],
//! `GpuDevice::new_deferred_buffer_of_length`). A deferred buffer is a Private one of the host's
//! own whose rt buffer, in a block of its own as any Private buffer's, is made at its first use
//! (`Buffer::make_memory`), once, as zeros: rt zeroes it ahead of the next command buffer, as any
//! Private buffer's. Until then it answers its length and options, NULL contents and GPU address 0.
//! Its callers make it ahead of each use that can answer a refusal; a texture over its bytes makes
//! it first, and is nil where rt refuses it. Any other use makes it there, and where rt refuses its
//! memory then, the process ends: that use has no refusal to answer ([`deferred_refused`]). Each
//! make is rt's take of a Private block on the thread of the use, which allocates there where no
//! free range of rt's pool fits the length; a deferred buffer whose make named an export makes an
//! exported block of its own instead (`super::export`, "Deferred exports").
//!
//! Each deferred buffer is counted as it is made and gone, with the most live at once
//! ([`DEFERRED`]); each whose memory is made ([`DEFERRED_MADE`]), and of those each made by the use
//! itself, which answers no refusal ([`DEFERRED_ON_USE_CODE`]), with the nanoseconds the makes took
//! on their threads ([`DEFERRED_MADE_NS_CODE`]) and the longest ([`DEFERRED_MADE_NS_MOST_CODE`]),
//! and the makes and the longest by what each was made for ([`DEFERRED_FOR_CODES`]);
//! each that goes unmade ([`DEFERRED_GONE_UNMADE_CODE`]); and each refusal of the memory
//! ([`DEFERRED_REFUSED_CODE`]).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::ptr::NonNull;
#[cfg(any(target_os = "linux", test))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use metal2vulkan_runtime as rt;

use crate::answer::Most;
use crate::core::host::HostPtr;
use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::platform::Handle as _;
use crate::core::platform::device::{NoCopyDeallocator, Owner};
use crate::core::platform::host_range::HostRange;
use crate::core::platform::made_again::{self, ImportCapture};
use crate::core::platform::os::Clock as _;
use crate::core::platform::resource::ExportedMemory;
use crate::core::platform::resource::{Buffer, GpuResource, MemoryFor};
use crate::core::platform::types::NsRange;
use crate::core::platform::values::{
    BufferDeallocator, BufferDesc, NilCause, PagesAccess, SurfaceFacts, SurfaceMatrix,
    SurfacePlane, TextureDesc,
};
use crate::core::raise::death::{DeathId, DeathKind, fatal_with_detail};
use crate::core::sync::Mutex;
use crate::gpu::device::descriptor_options;
use crate::recorder::recorded;
use crate::{counted, first_time};

use super::copied::Kind;
use super::descriptor::rt_texture_descriptor;
use super::device::{OVER_ROWS, RtDevice};
use super::diag::{Call, ImportPath, InBuffer, Made, Shape};
use super::known_range::{Bytes, KnownRange};
use super::texture::{self, RtTexture, refused_metal};
use super::tiled::{self, Tiled};
use super::unbuilt::{Unbuilt, refuse, rt_refused, rt_refused_nil};
use super::{RtObj, RtPlatform, TextureFields};

/// The log target of the buffers' lines.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// The code of a buffer or heap the guest pinned at an address in no block the device knows, made
/// at rt's address (the module's docs), counted per buffer or heap.
pub const UNPINNED_CODE: &str = "rt-gpu-address-unpinned";

/// The code of an import of the host's memory (a no-copy buffer's or a heap's), counted per import.
pub const IMPORTS_CODE: &str = "rt-imports";

/// The code whose count is the most imports of the host's memory live at once.
pub const IMPORTS_LIVE_MOST_CODE: &str = "rt-imports-live-most";

/// The code whose count is the KiB of the host's pages imported as they are, by their pointer or as
/// dma-bufs: every import of [`IMPORTS_CODE`] but the copies ([`IMPORTS_COPIED`]).
pub const IMPORTS_KIB: &str = "rt-imports-kib";

/// The code whose count is the KiB of the longest import counted in [`IMPORTS_KIB`].
pub const IMPORTS_MOST_KIB: &str = "rt-imports-most-kib";

/// The code of an import counted in [`IMPORTS_KIB`] that rt freed, counted per import. A driver may
/// hold a submit for the whole of a free, longer the longer the import.
pub const IMPORTS_FREED: &str = "rt-imports-freed";

/// The code whose count is the KiB of the imports counted as [`IMPORTS_FREED`].
pub const IMPORTS_FREED_KIB: &str = "rt-imports-freed-kib";

/// The codes of the imports of the host's memory made where no make named its kind
/// (`crate::answer::making_as`), counted per import, and the most live at once.
pub const IMPORTS_UNNAMED: crate::answer::MadeCodes = crate::answer::MadeCodes {
    made: "rt-imports-unnamed",
    live_most: "rt-imports-unnamed-live-most",
    addressed: false,
};

/// The codes of a deferred buffer (the module's docs, "Deferred memory"), counted as it is made and
/// as it goes, and the most live at once.
pub const DEFERRED: crate::answer::MadeCodes = crate::answer::MadeCodes {
    made: "rt-deferred-buffers",
    live_most: "rt-deferred-buffers-live-most",
    addressed: false,
};

/// The codes of a deferred buffer whose memory was made, counted as it is made and as the buffer
/// goes, and the most live at once.
pub const DEFERRED_MADE: crate::answer::MadeCodes = crate::answer::MadeCodes {
    made: "rt-deferred-buffers-made",
    live_most: "rt-deferred-buffers-made-live-most",
    addressed: false,
};

/// The code of an import for a guest that holds addresses in it, on a device that takes such an
/// import again at its address, that is not one of those (the module's docs, "An address taken
/// again"), nor a copy, counted per import: a VM that holds one is not suspended.
pub const IMPORTS_NOT_AGAIN: &str = "rt-imports-not-again";

/// The code whose count is the nanoseconds a deferred buffer's memory took to make, on the thread
/// of its first use, summed.
pub const DEFERRED_MADE_NS_CODE: &str = "rt-deferred-buffers-made-ns";

/// The code whose count is the longest a deferred buffer's memory took to make, in nanoseconds.
pub const DEFERRED_MADE_NS_MOST_CODE: &str = "rt-deferred-buffers-made-ns-most";

/// The code of a deferred buffer's memory rt refused, counted per refusal.
pub const DEFERRED_REFUSED_CODE: &str = "rt-deferred-buffers-refused";

/// The code of a deferred buffer whose memory was made by the use itself, which answers no
/// refusal ([`RtBuffer::rt`]), not ahead of it, counted per buffer.
pub const DEFERRED_ON_USE_CODE: &str = "rt-deferred-buffers-made-on-use";

/// The code of a tiled texture of more than one level that rt makes none of
/// (`Gap::TextureOverBuffer`, `Gap::MipmapFilter`; the module's docs, "Tiled textures"), counted
/// per make: such a make is the platform's own take of level 0 alone (`super::tiled`), its later
/// levels not made, where the x86 Macs make every level. The process's first such make logs a
/// line with the format, its kind and the gap.
pub const TILED_LEVELS_GAP_CODE: &str = "rt-tiled-levels-gap";

/// The code of a tiled texture of a block-compressed format, which Metal makes no texture over a
/// buffer of (rt's `Refusal::BufferTextureFormat` of the `Compressed` class; the module's docs,
/// "Tiled textures"), counted per make, of any level count, whatever refuses it: the make is nil,
/// counted as Metal's refusal too.
pub const TILED_REFUSED_COMPRESSED_CODE: &str = "rt-tiled-refused-compressed";

/// The code of a tiled texture of a format with a depth aspect, one with a stencil aspect too
/// among them, which Metal makes no texture over a buffer of (rt's `Refusal::BufferTextureFormat`
/// of the `Depth` class), counted per make, of any level count, whatever refuses it: the make is
/// nil, counted as Metal's refusal too.
pub const TILED_REFUSED_DEPTH_CODE: &str = "rt-tiled-refused-depth";

/// The code of a tiled texture of a format with a stencil aspect alone, which Metal makes no
/// texture over a buffer of (rt's `Refusal::BufferTextureFormat` of the `Stencil` class), counted
/// per make, of any level count, whatever refuses it: the make is nil, counted as Metal's refusal
/// too.
pub const TILED_REFUSED_STENCIL_CODE: &str = "rt-tiled-refused-stencil";

/// The code of a deferred buffer that went with its memory never made, counted per buffer.
pub const DEFERRED_GONE_UNMADE_CODE: &str = "rt-deferred-buffers-released-unmade";

/// The codes of a deferred buffer whose memory is not made, counted as it is made and as its
/// memory is made or it goes unmade, and the most so at once.
pub const DEFERRED_UNMADE: crate::answer::MadeCodes = crate::answer::MadeCodes {
    made: "rt-deferred-buffers-unmade",
    live_most: "rt-deferred-buffers-unmade-live-most",
    addressed: false,
};

/// The code whose count is the longest block take of a deferred buffer's memory, in nanoseconds
/// (`Device::take_block`, which allocates where no free range fits).
pub const DEFERRED_TAKE_NS_MOST_CODE: &str = "rt-deferred-buffers-take-ns-most";

/// The code whose count is the longest make of a deferred buffer's rt buffer over its block, in
/// nanoseconds (`Device::new_buffer`, which asks its zeros).
pub const DEFERRED_BUFFER_NS_MOST_CODE: &str = "rt-deferred-buffers-buffer-ns-most";

/// The code whose count is the nanoseconds of the block takes of deferred buffers' memory that made
/// an allocation of rt's pool, no free range fitting them ([`pool_allocations_here`]).
pub const DEFERRED_TAKE_ALLOCATION_NS_CODE: &str = "rt-deferred-buffers-take-allocation-ns";

/// The code whose count is the most bytes of rt's pool's Private allocations
/// (`Gauges::private_allocation_bytes`: the blocks handed out, the free ranges between them and
/// the idle allocations, process-wide) that a read right after a take of a Private block saw
/// ([`take`]), counted by its rise over the most a read before saw, so never lowered: one
/// high-water reading of the pool, taken only at those takes, not a sum of the takes. A rise
/// that no take sees, such as a texture block's, is not in it: the gauges' log's Private peak
/// reads more often (`super::device::note_private_peak`), and writes this one beside it in GiB
/// (`super::gauge_log`).
pub const PRIVATE_POOL_MOST_AT_TAKE_CODE: &str = "rt-private-pool-bytes-most-at-take";

/// The most bytes of rt's pool's Private allocations a read at a take saw
/// ([`PRIVATE_POOL_MOST_AT_TAKE_CODE`]).
static PRIVATE_POOL_MOST_AT_TAKE: AtomicU64 = AtomicU64::new(0);

/// Counts `now`, the bytes of rt's pool's Private allocations a read at a take saw, by its rise
/// over `most`, and keeps it in `most` where it rose ([`PRIVATE_POOL_MOST_AT_TAKE_CODE`]).
fn note_pool_at_take(most: &AtomicU64, now: u64) {
    let was = most.fetch_max(now, Ordering::Relaxed);
    crate::answer::count_measure_by(PRIVATE_POOL_MOST_AT_TAKE_CODE, now.saturating_sub(was));
}

/// The most bytes of rt's pool's Private allocations a read at a take saw so far
/// ([`PRIVATE_POOL_MOST_AT_TAKE_CODE`]), for the gauges' log (`super::gauge_log`).
pub(super) fn private_pool_most_at_take() -> u64 {
    PRIVATE_POOL_MOST_AT_TAKE.load(Ordering::Relaxed)
}

/// The codes of the deferred buffers' makes by what they were made for: each [`MemoryFor`]'s, by
/// its discriminant, then the use's own ([`DEFERRED_ON_USE_CODE`]): the count of makes, and the
/// longest one, in nanoseconds.
pub const DEFERRED_FOR_CODES: [(&str, &str); 9] = [
    (
        "rt-deferred-buffers-made-for-reconcile",
        "rt-deferred-buffers-made-for-reconcile-ns-most",
    ),
    (
        "rt-deferred-buffers-made-for-fill",
        "rt-deferred-buffers-made-for-fill-ns-most",
    ),
    (
        "rt-deferred-buffers-made-for-fill-shapes",
        "rt-deferred-buffers-made-for-fill-shapes-ns-most",
    ),
    (
        "rt-deferred-buffers-made-for-write-back",
        "rt-deferred-buffers-made-for-write-back-ns-most",
    ),
    (
        "rt-deferred-buffers-made-for-download",
        "rt-deferred-buffers-made-for-download-ns-most",
    ),
    (
        "rt-deferred-buffers-made-for-release",
        "rt-deferred-buffers-made-for-release-ns-most",
    ),
    (
        "rt-deferred-buffers-made-for-command",
        "rt-deferred-buffers-made-for-command-ns-most",
    ),
    (
        "rt-deferred-buffers-made-for-texture",
        "rt-deferred-buffers-made-for-texture-ns-most",
    ),
    (
        DEFERRED_ON_USE_CODE,
        "rt-deferred-buffers-made-on-use-ns-most",
    ),
];

/// The code of a no-copy buffer or a heap of option bit 24 pinned in a known block that is no copy
/// whose writes are dropped (the module's docs, "Read-only memory"): the GPU's writes reach its
/// bytes, as the x86 Macs' GPUs write a bit-24 buffer's writable pages, where the M3 Max drops a
/// kernel's and a blit's writes and faults a render pass's store (docs/graphics-kext/
/// dgpu-oracle.md, Q38). Counted per buffer or heap.
pub const READ_ONLY_CODE: &str = "rt-no-copy-read-only";

/// The code of an import of the host's memory made as a copy whose GPU writes are dropped, of
/// read-only pages (the module's docs, "Read-only memory"), counted per import, each counted as
/// [`IMPORTS_COPIED`] too.
pub const IMPORTS_READ_ONLY: &str = "rt-imports-read-only";

/// The code of an import of the host's memory made by its pointer (rt's `import_host_memory`),
/// counted per import.
pub const IMPORTS_POINTER: &str = "rt-imports-pointer";

/// The code of an import of the host's memory made as a dma-buf of the files behind its pages, the
/// GPU taking no pointer to them (the module's docs, "Dma-bufs of the pages"), counted per import.
pub const IMPORTS_DMA_BUF: &str = "rt-imports-dma-buf";

/// The code of an import of the host's memory made as several dma-bufs of the files behind its
/// pages bound behind one buffer (rt's `import_dma_bufs`), its pages more runs of file pages, or
/// more bytes, than one dma-buf holds (the module's docs, "Dma-bufs of the pages"), counted per
/// import, each counted as [`IMPORTS_DMA_BUF`] too.
pub const IMPORTS_DMA_BUFS: &str = "rt-imports-dma-bufs";

/// The code of an import of the host's memory whose pages are more runs of file pages, or more
/// bytes, than one dma-buf holds, and of which no several dma-bufs were imported: rt binds none
/// behind one buffer on the device (no granule), the host made none, or rt refused them (the
/// module's docs, "Dma-bufs of the pages"), counted per import asked, the process's first of each
/// with a line naming why. Each goes on as one dma-buf's too large ([`IMPORTS_TOO_LARGE`],
/// [`IMPORTS_FROM_FILES_TOO_LARGE`]).
pub const IMPORTS_DMA_BUFS_REFUSED: &str = "rt-imports-dma-bufs-refused";

/// The code of an import of the host's memory made by its pointer once the pages of a view mapped
/// through dma-bufs, of which no dma-buf was imported, were mapped from their files (the module's
/// docs, "Pages no pin takes"), counted per import, each counted as [`IMPORTS_POINTER`] too.
pub const IMPORTS_FROM_FILES: &str = "rt-imports-from-files";

/// The code of an import of the host's memory made by its pointer once the pages of a view mapped
/// through dma-bufs were mapped from their files, as more runs of file pages, or more bytes, than
/// one dma-buf holds (the module's docs, "Pages no pin takes"), counted per import, each counted
/// as [`IMPORTS_FROM_FILES`] too.
pub const IMPORTS_FROM_FILES_TOO_LARGE: &str = "rt-imports-from-files-too-large";

/// The code of an import of the host's memory made by its pointer once the pages of a view mapped
/// through dma-bufs were mapped from their files, rt having refused the dma-buf of them the host
/// made (the module's docs, "Pages no pin takes"), counted per import, each counted as
/// [`IMPORTS_FROM_FILES`] too.
pub const IMPORTS_FROM_FILES_DMA_BUF_REFUSED: &str = "rt-imports-from-files-dma-buf-refused";

/// The code of an import of the host's memory made by its pointer once the pages of a view mapped
/// through dma-bufs were mapped from their files, the host having made no dma-buf of them (a byte
/// with no file behind it, or udmabuf's refusal; the module's docs, "Pages no pin takes"), counted
/// per import, each counted as [`IMPORTS_FROM_FILES`] too.
pub const IMPORTS_FROM_FILES_NO_DMA_BUF: &str = "rt-imports-from-files-no-dma-buf";

/// The code of an import of the host's memory whose pages are more runs of file pages, or more
/// bytes, than one dma-buf holds, of which no several dma-bufs were imported
/// ([`IMPORTS_DMA_BUFS_REFUSED`]), the GPU taking no pointer to them (the module's docs, "Dma-bufs
/// of the pages"), made as a copy where one is ([`IMPORTS_COPIED`]), counted per import asked.
pub const IMPORTS_TOO_LARGE: &str = "rt-imports-too-large";

/// The code of an import of the host's memory that neither the pages' pointer nor a dma-buf of
/// theirs took otherwise, made as a copy where one is ([`IMPORTS_COPIED`]), or refused, counted
/// per import asked.
pub const IMPORTS_REFUSED: &str = "rt-imports-refused";

/// The code of an import of the host's memory made as a copy of its pages, counted per import made:
/// of pages whose GPU writes are dropped (the module's docs, "Read-only memory"), whose pointer rt
/// is never asked to take, each counted as [`IMPORTS_READ_ONLY`] too; of pages that neither their
/// pointer nor a dma-buf took ("A copy at the refusal point"), each counted as
/// [`IMPORTS_TOO_LARGE`] or [`IMPORTS_REFUSED`] too; and of pages whose import an earlier process
/// held as a copy, taken again as one. What the copies' syncs cost is counted apart
/// ([`super::copied::BYTES_CODES`], [`super::copied::NS_CODES`]).
pub const IMPORTS_COPIED: &str = "rt-imports-copied";

/// The code of an import of non-contiguous guest RAM runs made directly as a copy without
/// remapping host virtual memory ([`import_known_runs`]), counted per import, each counted as
/// [`IMPORTS_COPIED`] too.
pub const IMPORTS_SCATTERED: &str = "rt-imports-scattered";

/// The code of an import of pages that lie in a view mapped through dma-bufs whose map from their
/// files the views' budget had no room for, after a fold of the views no import holds
/// (`crate::os`'s `map_for_pointer`), so the import goes on as refused, a copy where one is
/// ([`IMPORTS_COPIED`]); counted per import, and its pages' KiB as
/// [`IMPORTS_UNFOLD_SHORT_KIB`]. No view's room is made for it (`reims-vgpu`'s `surface_pages`,
/// "Room").
#[cfg(target_os = "linux")]
pub const IMPORTS_UNFOLD_SHORT: &str = "rt-imports-unfold-short";

/// The code whose count is the KiB of the imports counted as [`IMPORTS_UNFOLD_SHORT`].
#[cfg(target_os = "linux")]
pub const IMPORTS_UNFOLD_SHORT_KIB: &str = "rt-imports-unfold-short-kib";

/// The code of an import of the host's memory whose pages rt refused both as a dma-buf of the
/// files behind them and by their pointer, in either order (on Linux; the module's docs, "A copy
/// at the refusal point"), counted per import asked, each counted as [`IMPORTS_REFUSED`] too.
pub const IMPORTS_DMA_BUF_AND_POINTER_REFUSED: &str = "rt-imports-dma-buf-and-pointer-refused";

/// The code of a Managed no-copy buffer asked over a dma-buf's block, a block rt does not map (the
/// module's docs, "Dma-bufs of the pages"), counted per buffer.
pub const MANAGED_OVER_DMA_BUF: &str = "rt-managed-over-dma-buf";

/// The code of the bytes the platform zeroed through a block's mapping: a Managed buffer's own
/// bytes, and a Shared heap's of its own (`super::heap`). Counted by the byte; rt's zeroing is in
/// rt's metrics.
pub const ZEROED_BYTES_CODE: &str = "rt-zeroed-bytes";

/// A buffer descriptor's `resourceOptions` before any setter: `Shared`.
pub(super) const BUFFER_DESCRIPTOR_OPTIONS: u64 = 0;

/// The resource options' CPU cache, storage and hazard tracking modes: bits 0 to 9.
pub(super) const FIELDS: u64 = 0x3ff;

/// Resource option bit 20, which Metal takes and answers without (measured).
pub(super) const BIT_20: u64 = 1 << 20;

/// Resource option bit 24, read-only, which Metal takes for a no-copy buffer and answers without,
/// and at which a buffer the device makes ends Metal's process (measured).
pub(super) const READ_ONLY: u64 = 1 << 24;

/// `MTLStorageModeManaged`, in the resource options' bits 4 to 7.
const MANAGED: u64 = 1;

/// `id<MTLBuffer>` on metal2vulkan-runtime: rt's buffer and what the platform answers of it.
pub struct RtBuffer {
    /// rt's buffer: a deferred one's from its first use (the module's docs, "Deferred memory").
    rt: OnceLock<rt::Buffer>,
    /// A deferred buffer's make, `None` for any other.
    deferred: Option<Deferred>,
    /// The device that made it.
    device: RtObj<RtDevice>,
    /// The resource options it answers (the module's docs).
    options: u64,
    /// A no-copy buffer's deallocator that runs as the buffer goes: one over a known block's
    /// mapping (the module's docs, "A pinned address").
    deallocator: Option<Slot>,
    /// An exportable buffer's export (`super::export`): a deferred one's from its first use
    /// (`super::export`, "Deferred exports").
    exported: OnceLock<super::export::Exported>,
    /// The copy of host pages it lies over (`super::copied`), which a command buffer that uses it
    /// syncs; `None` for any other.
    copied: Option<Arc<super::copied::Copied>>,
    /// Over a copy, where rt keeps a device copy of it ([`RtBuffer::gpu_copy_apart`]): the ranges
    /// `didModifyRange:` named and no commit that uses it took yet, its own, which go with it
    /// (`super::copied`'s docs, "Named to a device copy"); `None` for any other.
    pending: Option<Arc<super::copied::Pending>>,
    /// The guest's object id for it, which its release's entry in the device's history names
    /// (`super::fault`).
    named: super::fault::Named,
}

/// What a deferred buffer's memory is made of at its first use (the module's docs, "Deferred
/// memory").
struct Deferred {
    /// Its length.
    length: u64,
    /// Held while its memory is made, so that one make is made.
    making: Mutex<()>,
    /// The export its memory takes as it is made, `None` for none (`super::export`, "Deferred
    /// exports").
    export: Option<super::export::DeferredExport>,
}

impl RtBuffer {
    /// The handle of rt's buffer `rt` on `device`, answering `options`, in no heap, over no copy,
    /// not deferred, not exported and with no deallocator: what every maker starts from.
    fn over(device: &RtObj<RtDevice>, rt: OnceLock<rt::Buffer>, options: u64) -> RtBuffer {
        RtBuffer {
            named: super::fault::Named::default(),
            rt,
            deferred: None,
            device: device.clone_ref(),
            options,
            deallocator: None,
            exported: OnceLock::new(),
            copied: None,
            pending: None,
        }
    }

    /// rt's buffer where it is made: a deferred one's is not until its first use (the module's
    /// docs, "Deferred memory"). What a lost device's fault is placed among (`super::fault`),
    /// which makes nothing.
    pub(super) fn made_rt(&self) -> Option<&rt::Buffer> {
        self.rt.get()
    }

    /// The device address of its first byte where rt made it, for the device's history of
    /// released ranges and a lost device's walk (`super::fault`): rt's `gpuAddress`; `None` for
    /// an exportable buffer, in an exported block of its own (`super::export`), whose address
    /// these diagnostics never ask. rt's `gpuAddress` of a buffer in an exported block hands out
    /// an address in it (rt's `Metrics::exported_blocks_addressed`), after which a submission
    /// that writes through an address copies the textures over the block in; the block's handle
    /// states none (`BlockInfo::gpu_address`). So such a buffer is in neither the placement nor
    /// the history.
    pub(super) fn fault_address(&self) -> Option<u64> {
        let made = self.rt.get()?;
        if self.exported.get().is_some() {
            return None;
        }
        Some(made.gpu_address())
    }

    /// The exported block it lies in, by rt's number (`BlockInfo::id`), and its first byte's
    /// offset in it, where rt made it in one: an exportable buffer, in an exported block of its
    /// own (`super::export`), for a lost device's walk (`super::fault`), which names it where rt's
    /// fault line names the block (`export block N`). `None` for any other, whose range
    /// [`fault_address`](Self::fault_address) states.
    pub(super) fn exported_block(&self) -> Option<(u64, u64)> {
        let made = self.rt.get()?;
        let exported = self.exported.get().is_some();
        exported.then(|| (made.block().get(), made.offset()))
    }

    /// The guest's object id for it (`super::fault`).
    pub(super) fn named(&self) -> &super::fault::Named {
        &self.named
    }

    /// rt's buffer; a deferred one's made now where it is not yet, and where rt refuses its
    /// memory the process ends ([`deferred_refused`]): the caller's use answers no refusal.
    pub fn rt(&self) -> &rt::Buffer {
        match self.made(None) {
            Some(made) => made,
            None => deferred_refused(self.deferred.as_ref().map_or(0, |d| d.length)),
        }
    }

    /// rt's buffer; a deferred one's made now where it is not yet, `None` where rt refuses its
    /// memory, counted (the module's docs, "Deferred memory") under what it is made for, `None`
    /// where the caller is the use itself, which answers no refusal.
    fn made(&self, made_for: Option<MemoryFor>) -> Option<&rt::Buffer> {
        if let Some(made) = self.rt.get() {
            return Some(made);
        }
        let deferred = self.deferred.as_ref()?;
        let _making = deferred.making.lock();
        if let Some(made) = self.rt.get() {
            return Some(made);
        }
        // As `own`'s, its two calls of rt's timed apart ([`Split`]); an exported one's
        // make whole as its take.
        let length = deferred.length;
        let start = rt::host_time();
        let (made, taken, allocations) = match self.exported_memory(deferred) {
            Some(made) => (Some(made), rt::host_time(), 0),
            None => {
                let allocated = pool_allocations_here();
                let block = take(
                    &self.device,
                    DEFERRED_SEL,
                    rt::MemoryClass::Private,
                    length,
                    BlockHolds::Buffers,
                );
                let taken = rt::host_time();
                let allocations = pool_allocations_here().wrapping_sub(allocated);
                // Its cause is the deferred memory's own refusal's (the module's docs, "Deferred
                // memory"), which the caller answers.
                let made = block.ok().and_then(|block| {
                    match (self.device.rt()).new_buffer(block.id, 0, length, Some(0)) {
                        Ok(made) => Some(made),
                        Err(error) => {
                            rt_refused(DEFERRED_SEL, &error);
                            None
                        }
                    }
                });
                (made, taken, allocations)
            }
        };
        let end = rt::host_time();
        let took = end.saturating_sub(start);
        let Some(made) = made else {
            crate::answer::count_kind(DEFERRED_REFUSED_CODE);
            return None;
        };
        let split = Split {
            length,
            take: taken.saturating_sub(start),
            buffer: end.saturating_sub(taken),
            allocations,
        };
        let (take, over) = split.rise(&DEFERRED_SPLIT_MOST, || match made_for {
            Some(made_for) => format!("a deferred buffer's memory, made for {made_for:?},"),
            None => "a deferred buffer's memory, made for its use,".to_owned(),
        });
        crate::answer::count_measure_by(DEFERRED_TAKE_NS_MOST_CODE, take);
        crate::answer::count_measure_by(DEFERRED_BUFFER_NS_MOST_CODE, over);
        crate::answer::count_measure_by(DEFERRED_TAKE_ALLOCATION_NS_CODE, split.allocation_ns());
        crate::answer::count_made(DEFERRED_MADE);
        crate::answer::count_gone(DEFERRED_UNMADE);
        crate::answer::count_measure_by(DEFERRED_MADE_NS_CODE, took);
        DEFERRED_LONGEST.told(took);
        let made_for = made_for.map_or(DEFERRED_FOR_CODES.len() - 1, |made_for| made_for as usize);
        let (count, most_code) = DEFERRED_FOR_CODES[made_for];
        crate::answer::count_measure(count);
        let most = DEFERRED_FOR_MOST_NS[made_for].fetch_max(took, Ordering::Relaxed);
        crate::answer::count_measure_by(most_code, took.saturating_sub(most));
        Some(self.rt.get_or_init(|| made))
    }

    /// A deferred buffer's memory, exported as its make named (`super::export`, "Deferred
    /// exports"), its export kept; `None` where it names none, or where rt refuses the export,
    /// counted, and the caller makes the memory as any deferred buffer's.
    fn exported_memory(&self, deferred: &Deferred) -> Option<rt::Buffer> {
        let export = deferred.export.as_ref()?;
        let (made, exported) = export.memory(&self.device, deferred.length)?;
        let _ = self.exported.set(exported);
        Some(made)
    }

    /// Its length as an export of its memory names it, the memory made first where it is a
    /// deferred buffer's not made yet: an export is a use of it (`super::export`, "Deferred
    /// exports"). `Err` where it was not made exportable, its memory left as it is, or where rt
    /// refuses the memory.
    fn exported_length(&self) -> Result<u64, String> {
        let exports = (self.exported.get()).is_some()
            || (self.deferred.as_ref()).is_some_and(|d| d.export.is_some());
        if !exports {
            return Err("the buffer was not made exportable".to_owned());
        }
        (self.made(None).map(|made| made.length()))
            .ok_or_else(|| "metal2vulkan-runtime refused the buffer's memory".to_owned())
    }

    /// The copy of host pages it lies over, where it lies over one (`super::copied`).
    pub(super) fn copied(&self) -> Option<&Arc<super::copied::Copied>> {
        self.copied.as_ref()
    }

    /// The ranges named to its device copy and not yet taken, where it lies over a copy and rt
    /// keeps a device copy of it (`super::copied`'s docs, "Named to a device copy").
    pub(super) fn pending(&self) -> Option<&Arc<super::copied::Pending>> {
        self.pending.as_ref()
    }
}

/// The longest a deferred buffer's memory took to make, in nanoseconds.
static DEFERRED_LONGEST: Most = Most::new(DEFERRED_MADE_NS_MOST_CODE);

/// The longest take, buffer's make and whole make of a deferred buffer's memory so far, which
/// [`DEFERRED_TAKE_NS_MOST_CODE`] and [`DEFERRED_BUFFER_NS_MOST_CODE`] rise to, and past which a
/// make is logged ([`Split`]).
static DEFERRED_SPLIT_MOST: [AtomicU64; 3] =
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// A buffer's make over a block taken for it, of `length` bytes: its two calls of rt's apart, the
/// block's take (`Device::take_block`, which allocates where no free range fits) and the buffer's
/// make over it (`Device::new_buffer`, which asks a Private one's zeros), in nanoseconds; and the
/// allocations of rt's pool the take made ([`pool_allocations_here`]).
struct Split {
    length: u64,
    take: u64,
    buffer: u64,
    allocations: u64,
}

impl Split {
    /// The nanoseconds of a take that made an allocation of rt's pool; 0 for any other.
    fn allocation_ns(&self) -> u64 {
        match self.allocations {
            0 => 0,
            _ => self.take,
        }
    }

    /// Raises `most`, the longest take, buffer's make and whole make so far, to this make's: how
    /// far the first two rose, and, where the whole is the longest yet, the line that says so of
    /// `what`.
    fn rise(&self, most: &[AtomicU64; 3], what: impl FnOnce() -> String) -> (u64, u64) {
        let whole = self.take.saturating_add(self.buffer);
        let [take, buffer, longest] = [(0, self.take), (1, self.buffer), (2, whole)]
            .map(|(at, ns)| ns.saturating_sub(most[at].fetch_max(ns, Ordering::Relaxed)));
        if longest > 0 {
            let ms = |ns: u64| ns as f64 / 1e6;
            log::info!(
                target: TARGET,
                "{} of {} KiB took {:.3} ms, the longest yet: its block's take {:.3} ms \
                 (which made {} allocations of rt's pool), the buffer over it {:.3} ms",
                what(),
                self.length.div_ceil(1024),
                ms(whole),
                ms(self.take),
                self.allocations,
                ms(self.buffer)
            );
        }
        (take, buffer)
    }
}

/// The longest a deferred buffer's memory took to make for each use, in nanoseconds, by the index
/// of its codes in [`DEFERRED_FOR_CODES`].
static DEFERRED_FOR_MOST_NS: [AtomicU64; DEFERRED_FOR_CODES.len()] =
    [const { AtomicU64::new(0) }; DEFERRED_FOR_CODES.len()];

/// The selector a deferred buffer's memory is made for, as its buffer stands for one
/// `newBufferWithLength:options:` makes.
const DEFERRED_SEL: &str = "newBufferWithLength:options:";

/// The death at a use of a deferred buffer of `length` bytes that answers no refusal, where rt
/// refused its memory (the module's docs, "Deferred memory").
#[cold]
#[inline(never)]
fn deferred_refused(length: u64) -> ! {
    fatal_with_detail(
        DeathId::Platform {
            kind: DeathKind::Abort,
            call: DEFERRED_SEL,
        },
        &format!(
            "metal2vulkan-runtime refused the memory of a deferred buffer of {length} bytes at a \
             use that answers no refusal ({DEFERRED_REFUSED_CODE})"
        ),
    )
}

impl Drop for RtBuffer {
    /// Counts its release where a completed handler's run is timed (`super::handler_times`),
    /// records its range's release in its device's history where a table named it and rt made it
    /// (`super::fault`), then runs a no-copy buffer's deallocator.
    fn drop(&mut self) {
        let length = || self.rt.get().map_or(0, |made| made.length());
        super::handler_times::released("buffer", length);
        let id = self.named.id();
        if id != 0
            && let Some(made) = self.rt.get()
            && let Some(at) = self.fault_address()
        {
            let kind = self.named.kind(super::fault::ObjectKind::Buffer);
            let storage = (self.options >> 4) & 0xf;
            let releases = self.device.releases();
            releases.push(kind, id, storage, (at, made.length()));
        }
        if let Some(slot) = self.deallocator.take() {
            run(&slot);
        }
        if self.deferred.is_some() {
            crate::answer::count_gone(DEFERRED);
            match self.rt.get() {
                Some(_) => crate::answer::count_gone(DEFERRED_MADE),
                None => {
                    crate::answer::count_measure(DEFERRED_GONE_UNMADE_CODE);
                    crate::answer::count_gone(DEFERRED_UNMADE);
                }
            }
        }
    }
}

/// The blocks the device knows by their GPU address, which a pinned buffer or heap inside one is a
/// range of (the module's docs, "A pinned address"): the graphics lane's, which knows a block as it
/// hands its range to the guest and forgets it as it takes it back, just before it gives the block
/// back to rt. Each held block is a handle of it, so it lives while known, and so is the copy a
/// block that is one holds (`super::copied`, "Released"). A handle of the device's set: its clones
/// are the same set (`RtDevice::known_blocks`). With them, the host's mappings of the device's
/// dma-buf imports and the pages of its copies ([`HostMappings`]), known or not.
#[derive(Default, Clone)]
pub struct KnownBlocks {
    /// The blocks known, by their GPU address.
    known: Arc<Mutex<BTreeMap<u64, rt::Block>>>,
    /// The copy each known block that is one holds, by its block.
    copies: Arc<Mutex<BTreeMap<rt::BlockId, Arc<super::copied::Copied>>>>,
    /// The host's mapping of each live dma-buf import.
    mapped: HostMappings,
    /// The pages each live copy's import holds a copy of (the module's docs, "A copy at the
    /// refusal point"), the block's `contents` in place of rt's mapping of the copy.
    homes: HostMappings,
}

/// Interim, until rt takes the mapping of a dma-buf it imports, which it answers no `contents` for:
/// the host addresses of the pages of each live dma-buf import of the device's, the first and how
/// many bytes ([`import_pages`], the module's docs, "Dma-bufs of the pages"). It is the mapping
/// whose pages the dma-buf holds (the guest's RAM's, or a view's of it), so the CPU's writes
/// through it and the GPU's through the import reach the same pages, and each side sees the
/// other's. An import's entry goes as rt frees it, from its release, which holds this map alone: no
/// handle of rt's.
#[derive(Default, Clone)]
struct HostMappings {
    /// What the device keeps of each, by its block.
    live: Arc<Mutex<BTreeMap<rt::BlockId, Mapped>>>,
    /// The merges of those bound so that rt moves them onto another import (`super::merge`).
    #[cfg(target_os = "linux")]
    merges: super::merge::Merges<rt::BlockId, rt::Block>,
}

/// What the device keeps of an import by its block ([`HostMappings`]).
#[derive(Clone, Copy)]
struct Mapped {
    /// The host address of its first byte.
    first: u64,
    /// How many bytes the host maps there: the pages'. A copy's block is longer, rounded up by
    /// rt's `take_block`, and what the host maps past the pages is other memory.
    len: u64,
    /// What takes it at its GPU address again in a later process, for a dma-buf import made for
    /// that (the module's docs, "An address taken again"); `None` for any other.
    again: Option<ImportCapture>,
    /// Whether `first` is the copy's own, of pages that lie nowhere one after another
    /// ([`import_known_runs`]): its bytes are the pages' only as of the last commit that used it.
    of_runs: bool,
}

impl HostMappings {
    /// The host address of the first byte of the dma-buf import `id`, where it is one.
    fn of(&self, id: rt::BlockId) -> Option<u64> {
        self.live.lock().get(&id).map(|mapped| mapped.first)
    }

    /// Whether the host address `at` lies in a live copy of runs ([`Mapped::of_runs`]).
    fn in_copy_of_runs(&self, at: u64) -> bool {
        (self.live.lock().values())
            .any(|m| m.of_runs && at.checked_sub(m.first).is_some_and(|from| from < m.len))
    }

    /// The import `id` is about to be freed, its pages mapped until this returns: it is merged no
    /// more, and the host's mapping of it forgotten.
    fn forget(&self, id: rt::BlockId) {
        #[cfg(target_os = "linux")]
        self.merges.gone(id);
        self.live.lock().remove(&id);
    }

    /// The host addresses the pages of `id` are mapped at, the first and how many, where it is one.
    fn bytes(&self, id: rt::BlockId) -> Option<(u64, u64)> {
        (self.live.lock().get(&id)).map(|mapped| (mapped.first, mapped.len))
    }

    /// What takes the dma-buf import `id` at its GPU address again, where it was made for that.
    fn again(&self, id: rt::BlockId) -> Option<ImportCapture> {
        self.live.lock().get(&id)?.again
    }
}

impl KnownBlocks {
    /// Knows `block` by its GPU address, in place of a block known there before, holding the
    /// copy it is, where it is one: the address, which rt states for every block it takes or
    /// imports (`BlockInfo::gpu_address`). A block that states none, an exported one alone, which
    /// no caller hands it, is not known (no pin can lie in it): `None`.
    pub fn know(&self, block: rt::Block) -> Option<u64> {
        let at = block.gpu_address?;
        let copy = super::copied::of(block.id);
        let id = block.id;
        let replaced = self.known.lock().insert(at, block);
        let mut copies = self.copies.lock();
        let gone = replaced.and_then(|old| copies.remove(&old.id));
        let held = copy.and_then(|copy| copies.insert(id, copy));
        drop(copies);
        drop((gone, held));
        Some(at)
    }

    /// Forgets the block `id`, giving back the handle it held, and lets go of the copy it is,
    /// where it is one; `None` where none is known.
    pub fn forget(&self, id: rt::BlockId) -> Option<rt::Block> {
        let mut known = self.known.lock();
        let at = known
            .iter()
            .find(|(_, block)| block.id == id)
            .map(|(&at, _)| at)?;
        let block = known.remove(&at);
        drop(known);
        let copy = self.copies.lock().remove(&id);
        drop(copy);
        block
    }

    /// The known block that holds the `length` bytes at GPU address `address`, and their offset
    /// in it. The whole of a block is its own on the GPU, so its `len` bounds it here, as it does
    /// not bound what the host maps at its address ([`Self::mapping`]).
    pub fn at(&self, address: u64, length: u64) -> Option<(rt::Block, u64)> {
        let known = self.known.lock();
        let (&start, block) = known.range(..=address).next_back()?;
        let offset = address - start;
        let inside = offset
            .checked_add(length)
            .is_some_and(|end| end <= block.len);
        inside.then(|| (block.clone(), offset))
    }

    /// The known block at GPU address `at` that the host took for an object `sel` makes, and the
    /// object's offset in it; `None`, logged, where none is known there: an object in rt's own
    /// memory would not be where the host saves it.
    pub(super) fn placed(&self, at: u64, sel: &'static str) -> Option<(rt::BlockId, u64)> {
        let known = self.at(at, 1).map(|(block, offset)| (block.id, offset));
        if known.is_none() {
            log::error!("{sel}: no block of the host's is known at GPU address {at:#x}: nil");
        }
        known
    }

    /// The known Shared block whose mapping holds the `length` bytes at `first`, and their offset
    /// in it: rt's, or the host's of a dma-buf import or of a copy's pages
    /// ([`Self::contents_of`]). The bytes lie in what the host maps for the block
    /// ([`Self::host_bytes`]): the memory after a copy's pages, which its block's length covers, is
    /// another view's as a rule, and a buffer made over the copy's block for it would read the
    /// copy's zeros and write where no one reads. Where an import and a copy both hold them, the
    /// import, whose bytes are the memory's own.
    pub fn mapping(&self, first: HostPtr, length: u64) -> Option<(rt::Block, u64)> {
        let first = first.addr().to_u64();
        let known = self.known.lock();
        let mut copy = None;
        for block in (known.values()).filter(|block| block.class == rt::MemoryClass::Shared) {
            let Some((start, len)) = self.host_bytes(block) else {
                continue;
            };
            let offset = first.checked_sub(start);
            let holds = |&offset: &u64| (offset.checked_add(length)).is_some_and(|end| end <= len);
            let Some(offset) = offset.filter(holds) else {
                continue;
            };
            if self.home_of(block.id).is_none() {
                return Some((block.clone(), offset));
            }
            copy = copy.or_else(|| Some((block.clone(), offset)));
        }
        copy
    }

    /// The host addresses that show `block`'s bytes, the first and how many: a copy's pages, whose
    /// block is longer, a dma-buf import's, or the whole of rt's mapping of any other; `None` for
    /// a block with none ([`Self::contents_of`]).
    fn host_bytes(&self, block: &rt::Block) -> Option<(u64, u64)> {
        let home = super::copied::any().then(|| self.homes.bytes(block.id));
        if let Some(home) = home.flatten() {
            return Some(home);
        }
        match block.contents {
            Some(at) => Some((at.as_ptr().addr().to_u64(), block.len)),
            None => self.mapped.bytes(block.id),
        }
    }

    /// The host address of `block`'s first byte: for a copy's block the pages it copies
    /// ([`Self::home_of`]), else rt's mapping of it, else the host's mapping of the pages a dma-buf
    /// import of the device's holds ([`HostMappings`]); `None` for a block with none.
    pub(super) fn contents_of(&self, block: &rt::Block) -> Option<u64> {
        self.host_bytes(block).map(|(first, _)| first)
    }

    /// What takes the dma-buf import `id` at its GPU address again in a later process, where it
    /// was made for that (the module's docs, "An address taken again").
    pub(super) fn import_again(&self, id: rt::BlockId) -> Option<ImportCapture> {
        self.mapped.again(id)
    }

    /// The host address of the first byte of the pages the copy's import `id` holds a copy of,
    /// where it is one (the module's docs, "A copy at the refusal point").
    fn home_of(&self, id: rt::BlockId) -> Option<u64> {
        super::copied::any().then(|| self.homes.of(id)).flatten()
    }

    /// The merges of the device's dma-buf imports (`super::merge`).
    #[cfg(target_os = "linux")]
    pub(super) fn merges(&self) -> &super::merge::Merges<rt::BlockId, rt::Block> {
        &self.mapped.merges
    }

    /// Whether `id` is a live dma-buf import of the device's ([`HostMappings`]).
    pub(super) fn is_dma_buf(&self, id: rt::BlockId) -> bool {
        self.mapped.of(id).is_some()
    }
}

/// A buffer's storage mode, as its options give it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Storage {
    /// `MTLStorageModeShared`.
    Shared,
    /// `MTLStorageModeManaged`.
    Managed,
    /// `MTLStorageModePrivate`.
    Private,
}

/// What a buffer's raw `MTLResourceOptions` make of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Options {
    /// Its storage mode.
    storage: Storage,
    /// The options it answers (the module's docs).
    answered: u64,
    /// Whether option bit 24 is set.
    read_only: bool,
}

/// The options `raw` of a buffer, no-copy where `no_copy`; `Err` says what Metal refuses of them
/// (the module's docs, "Refusals").
fn options(raw: u64, no_copy: bool) -> Result<Options, String> {
    if raw & !(FIELDS | BIT_20 | READ_ONLY) != 0 {
        return Err(format!("resource options {raw:#x}"));
    }
    let (cache, hazard) = (raw & 0xf, (raw >> 8) & 0x3);
    if cache > 1 {
        return Err(format!("CPU cache mode {cache}"));
    }
    if hazard > 2 {
        return Err(format!("hazard tracking mode {hazard}"));
    }
    let storage = match ((raw >> 4) & 0xf, no_copy) {
        (0, _) => Storage::Shared,
        (1, _) => Storage::Managed,
        (2, false) => Storage::Private,
        (2, true) => return Err("a Private buffer over the host's memory".to_owned()),
        (mode, _) => return Err(format!("storage mode {mode} of a buffer")),
    };
    let read_only = raw & READ_ONLY != 0;
    if read_only && !no_copy {
        return Err("option bit 24 of a buffer the device makes".to_owned());
    }
    Ok(Options {
        storage,
        answered: texture::tracked(raw & !(BIT_20 | READ_ONLY)),
        read_only,
    })
}

/// `newBufferWithLength:options:` on `device`, for `sel`: a buffer of zeros in blocks of its own
/// (the module's docs). Nil where Metal or rt refuses it, counted.
pub fn of_length(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    length: u64,
    raw: u64,
) -> Option<RtObj<RtBuffer>> {
    match options(raw, false) {
        Ok(o) => made(device, sel, length, o, None, None).ok(),
        Err(why) => refused_metal(sel, &why),
    }
}

/// [`of_length`]'s buffer whose bytes its maker writes before anything reads them
/// ([`GpuDevice::new_scratch_buffer_of_length`](crate::core::platform::device::GpuDevice::new_scratch_buffer_of_length)):
/// a Shared one in a block of its own, as [`own`]'s, with its bytes as the block held them, not
/// zeroed; any other as `of_length`'s.
pub fn scratch_of_length(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    length: u64,
    raw: u64,
) -> Option<RtObj<RtBuffer>> {
    let o = match options(raw, false) {
        Ok(o) => o,
        Err(why) => return refused_metal(sel, &why),
    };
    if o.storage != Storage::Shared || length == 0 || length > rt::MAX_BUFFER_LENGTH {
        return made(device, sel, length, o, None, None).ok();
    }
    let clock = crate::os::OsClock::new();
    let allocated = pool_allocations_here();
    let began = clock.now_mono();
    let shared = rt::MemoryClass::Shared;
    let block = take(device, sel, shared, length, BlockHolds::Buffers).ok()?;
    let taken = clock.now_mono();
    let allocations = pool_allocations_here().wrapping_sub(allocated);
    let made = device.rt().new_buffer(block.id, 0, length, None);
    let split = Split {
        length,
        take: nanos(taken.saturating_duration_since(began)),
        buffer: nanos(clock.now_mono().saturating_duration_since(taken)),
        allocations,
    };
    let (take, over) = split.rise(&SCRATCH_MOST, || "a scratch buffer".to_owned());
    crate::answer::count_measure(SCRATCH_MAKES_CODE);
    crate::answer::count_measure_by(SCRATCH_TAKE_NS_CODE, split.take);
    crate::answer::count_measure_by(SCRATCH_TAKE_MAX_NS_CODE, take);
    crate::answer::count_measure_by(SCRATCH_TAKE_ALLOCATION_NS_CODE, split.allocation_ns());
    crate::answer::count_measure_by(SCRATCH_BUFFER_NS_CODE, split.buffer);
    crate::answer::count_measure_by(SCRATCH_BUFFER_MAX_NS_CODE, over);
    match made {
        Ok(made) => Some(buffer(device, made, o.answered)),
        Err(error) => {
            rt_refused(sel, &error);
            None
        }
    }
}

/// The Shared scratch buffers made ([`scratch_of_length`]); the nanoseconds their makes' two
/// calls of rt's took in all, and the longest of each: the block's take (`Device::take_block`,
/// which allocates where no free range fits) and the buffer's make over it
/// (`Device::new_buffer`); and the nanoseconds of the takes that made an allocation of rt's pool,
/// no free range fitting them ([`pool_allocations_here`]). Each new longest make is logged with
/// its split.
pub const SCRATCH_MAKES_CODE: &str = "rt-scratch-makes";
/// The nanoseconds the block takes of [`SCRATCH_MAKES_CODE`] took in all.
pub const SCRATCH_TAKE_NS_CODE: &str = "rt-scratch-take-ns";
/// The longest block take of [`SCRATCH_MAKES_CODE`], which its count rises to.
pub const SCRATCH_TAKE_MAX_NS_CODE: &str = "rt-scratch-take-max-ns";
/// The nanoseconds of the takes of [`SCRATCH_MAKES_CODE`] that made an allocation of rt's pool.
pub const SCRATCH_TAKE_ALLOCATION_NS_CODE: &str = "rt-scratch-take-allocation-ns";
/// The nanoseconds the buffers' makes over their blocks of [`SCRATCH_MAKES_CODE`] took in all.
pub const SCRATCH_BUFFER_NS_CODE: &str = "rt-scratch-buffer-ns";
/// The longest buffer's make of [`SCRATCH_MAKES_CODE`], which its count rises to.
pub const SCRATCH_BUFFER_MAX_NS_CODE: &str = "rt-scratch-buffer-max-ns";

/// The longest take, buffer's make and whole make of [`scratch_of_length`]'s so far, which
/// [`SCRATCH_TAKE_MAX_NS_CODE`] and [`SCRATCH_BUFFER_MAX_NS_CODE`] rise to, and past which a make
/// is logged.
static SCRATCH_MOST: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

thread_local! {
    /// The allocations of rt's pool made on this thread so far ([`pool_allocations_here`]).
    static POOL_ALLOCATIONS_HERE: Cell<u64> = const { Cell::new(0) };
}

/// One more allocation of rt's pool made on this thread, which the device's `BlockMappings` is
/// told of where it is made (`super::fault`'s `Allocations`).
pub(super) fn pool_allocation_made_here() {
    POOL_ALLOCATIONS_HERE.with(|n| n.set(n.get().wrapping_add(1)));
}

/// The allocations of rt's pool made on this thread so far, a thread-local read: what a take
/// ([`take`]) made is the rise across it, as rt makes an allocation in a take that no free range
/// fits on the take's own thread and tells the device's `BlockMappings` of it there. Allocations
/// of other threads beside the take, and rt's own outside the pool (a texture's image of its own,
/// a staging region), are not in it.
fn pool_allocations_here() -> u64 {
    POOL_ALLOCATIONS_HERE.with(Cell::get)
}

/// `took` in nanoseconds.
fn nanos(took: std::time::Duration) -> u64 {
    u64::try_from(took.as_nanos()).unwrap_or(u64::MAX)
}

/// [`of_length`]'s buffer whose memory is made at its first use
/// ([`GpuDevice::new_deferred_buffer_of_length`](crate::core::platform::device::GpuDevice::new_deferred_buffer_of_length),
/// the module's docs, "Deferred memory"): a Private one; any other as `of_length`'s. Nil where Metal
/// refuses it, counted.
pub fn deferred_of_length(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    length: u64,
    raw: u64,
) -> Option<RtObj<RtBuffer>> {
    let deferred = Deferred {
        length,
        making: Mutex::new(()),
        export: None,
    };
    deferred_as(device, sel, raw, deferred)
}

/// [`deferred_of_length`]'s buffer whose memory takes `export` as it is made (`super::export`,
/// "Deferred exports"); where it would not be deferred, the exportable buffer `export` names,
/// made at once.
pub(super) fn deferred_exportable(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    length: u64,
    raw: u64,
    export: super::export::DeferredExport,
) -> Option<RtObj<RtBuffer>> {
    let deferred = Deferred {
        length,
        making: Mutex::new(()),
        export: Some(export),
    };
    deferred_as(device, sel, raw, deferred)
}

/// The buffer of `deferred`'s length and options `raw`, for `sel`, whose memory `deferred` makes
/// at its first use; one made at once as [`of_length`]'s, or as its export's where it names one,
/// where the options are not Private ones or rt makes no buffer of the length.
fn deferred_as(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    raw: u64,
    deferred: Deferred,
) -> Option<RtObj<RtBuffer>> {
    let length = deferred.length;
    let o = match options(raw, false) {
        Ok(o) => o,
        Err(why) => return refused_metal(sel, &why),
    };
    if o.storage != Storage::Private || length == 0 || length > rt::MAX_BUFFER_LENGTH {
        if let Some(export) = &deferred.export {
            return export.exportable(device, length, raw);
        }
        return made(device, sel, length, o, None, None).ok();
    }
    crate::answer::count_made(DEFERRED);
    crate::answer::count_made(DEFERRED_UNMADE);
    let mut buffer = RtBuffer::over(device, OnceLock::new(), o.answered);
    buffer.deferred = Some(deferred);
    Some(RtObj::new(buffer))
}

/// `newBufferWithDescriptor:` of `desc` on `device`: a no-copy one as [`over_host_memory`]'s, its
/// deallocator given the bytes' address and the length; another as [`of_length`]'s, at the
/// pinned address where it lies in a known block, one of contents unbuilt ([`Unbuilt::Buffer`]).
/// Nil where Metal or rt refuses it, counted, with what it was for, the deallocator then dropped
/// unrun.
pub fn of_desc(
    device: &RtObj<RtDevice>,
    desc: BufferDesc<'_>,
) -> Result<RtObj<RtBuffer>, NilCause> {
    /// Metal's or rt's refusal, of no memory.
    fn other<T>(refused: Option<T>) -> Result<T, NilCause> {
        refused.ok_or(NilCause::Other)
    }
    const SEL: &str = "newBufferWithDescriptor:";
    let raw = descriptor_options(BUFFER_DESCRIPTOR_OPTIONS, &desc.options);
    let BufferDesc {
        length,
        pinned_gpu_address: pin,
        pin_block,
        contents,
        no_copy,
        deallocator,
        zero_from,
        ..
    } = desc;
    let pin = pin.map(|at| Pin {
        at,
        block: pin_block,
    });
    match (contents, no_copy, deallocator) {
        (Some(bytes), true, deallocator) => {
            let at = bytes.ptr();
            let release = deallocator.map(|d| with_bytes(d, at, length));
            if bytes.len() < length {
                drop(release);
                let why = format!("contents of {} bytes for {length}", bytes.len());
                return other(refused_metal(SEL, &why));
            }
            over_host_memory(device, SEL, bytes, length, raw, zero_from, pin, release)
        }
        (None, true, deallocator) => {
            drop(deallocator);
            other(refused_metal(SEL, &"a no-copy buffer of no contents"))
        }
        (_, false, Some(deallocator)) => {
            drop(deallocator);
            other(refused_metal(
                SEL,
                &"a deallocator of a buffer that is not no-copy",
            ))
        }
        (Some(_), false, None) => {
            refuse(Unbuilt::Buffer, SEL);
            Err(NilCause::Other)
        }
        (None, false, None) => match options(raw, false) {
            Ok(o) => made(device, SEL, length, o, pin, zero_from),
            Err(why) => other(refused_metal(SEL, &why)),
        },
    }
}

/// `deallocator`, which runs with the bytes' address `at` and the buffer's `length`.
fn with_bytes(deallocator: BufferDeallocator, at: HostPtr, length: u64) -> NoCopyDeallocator {
    Box::new(move || deallocator(at, length))
}

/// A buffer the device makes, of `length` bytes and options `o`, for `sel`: at the guest's `pin`
/// where it lies in the known block of the buffer's class the pin names, zeroed from `zero_from`
/// alone, a Private one from its first byte; else in blocks of its own, zeroed, a pin counted as
/// not kept (the module's docs). Nil where Metal or rt refuses it, counted, with what it was for.
fn made(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    length: u64,
    o: Options,
    pin: Option<Pin>,
    zero_from: Option<u64>,
) -> Result<RtObj<RtBuffer>, NilCause> {
    if length == 0 || length > rt::MAX_BUFFER_LENGTH {
        let refused = refused_metal(sel, &format!("a buffer of {length} bytes"));
        return refused.ok_or(NilCause::Other);
    }
    if let Some(pin) = pin {
        let zero_from = match o.storage {
            Storage::Private => Some(0),
            Storage::Shared | Storage::Managed => zero_from,
        };
        if let Some(made) = in_known(device, sel, length, o, pin, zero_from) {
            return made;
        }
        unpinned(sel, pin.at);
    }
    let made = match o.storage {
        Storage::Shared => own(device, sel, rt::MemoryClass::Shared, length),
        Storage::Private => own(device, sel, rt::MemoryClass::Private, length),
        Storage::Managed => own_managed(device, sel, length),
    }?;
    Ok(buffer(device, made, o.answered))
}

/// The buffer's handle, of rt's buffer `rt` answering `options`.
pub(super) fn buffer(device: &RtObj<RtDevice>, rt: rt::Buffer, options: u64) -> RtObj<RtBuffer> {
    buffer_of(device, rt, options, None, None)
}

/// The buffer's handle, of rt's buffer `rt` answering `options`, lying over `copied` where it lies
/// over a copy of host pages (`super::copied`), running `deallocator` as it goes where given.
pub(super) fn buffer_of(
    device: &RtObj<RtDevice>,
    rt: rt::Buffer,
    options: u64,
    copied: Option<Arc<super::copied::Copied>>,
    deallocator: Option<Slot>,
) -> RtObj<RtBuffer> {
    let pending = (copied.as_ref())
        .filter(|_| apart(device, options))
        .map(|copied| {
            Arc::new(super::copied::Pending::new(
                copied,
                rt.offset(),
                rt.length(),
            ))
        });
    let mut buffer = RtBuffer::over(device, OnceLock::from(rt), options);
    buffer.deallocator = deallocator;
    buffer.copied = copied;
    buffer.pending = pending;
    RtObj::new(buffer)
}

/// Whether a buffer answering `options` on `device` has a copy the GPU's work writes apart from
/// the CPU's: a `Managed` buffer of a device without unified memory, which rt gives a device copy
/// ([`RtBuffer::gpu_copy_apart`]).
fn apart(device: &RtObj<RtDevice>, options: u64) -> bool {
    (options >> 4) & 0xf == MANAGED && !device.rt().has_unified_memory()
}

/// The handle of an exportable buffer (`super::export`), of rt's buffer `rt` answering `options`,
/// keeping `exported`.
pub(super) fn with_export(
    device: &RtObj<RtDevice>,
    rt: rt::Buffer,
    options: u64,
    exported: super::export::Exported,
) -> RtObj<RtBuffer> {
    let mut buffer = RtBuffer::over(device, OnceLock::from(rt), options);
    buffer.exported = OnceLock::from(exported);
    RtObj::new(buffer)
}

/// The options a buffer of the raw options `raw` answers, where they are Private ones Metal takes
/// for a buffer the device makes; `None` otherwise.
pub(super) fn private_options(raw: u64) -> Option<u64> {
    let o = options(raw, false).ok()?;
    (o.storage == Storage::Private).then_some(o.answered)
}

/// A buffer's or heap's pinned GPU address (`setPinnedGPUAddress:`), with the block its caller
/// names it a range of, where it names one (core's `BufferDesc::pin_block`, the module's docs, "A
/// pinned address").
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    /// The address.
    pub at: u64,
    /// The number of the block (rt's `BlockId::get`) the caller names the pin a range of; `None`
    /// for the guest's own pick.
    pub block: Option<u64>,
}

/// What names the known block a pin is a range of (the module's docs, "A pinned address"): never
/// the pin's address alone.
#[derive(Clone, Copy, Debug)]
pub(super) enum Naming {
    /// The block's number, the caller's word that the pin lies in it ([`Pin::block`]).
    Block(u64),
    /// The bytes its mapping holds at the pin: rt's, or the host's of a dma-buf import
    /// (`KnownBlocks::contents_of`).
    Bytes(HostPtr),
}

/// The `length` bytes at GPU address `pin`, where a known block of `class` holds them that is the
/// one `naming` names.
pub(super) fn known_at(
    device: &RtObj<RtDevice>,
    pin: u64,
    length: u64,
    class: rt::MemoryClass,
    naming: Naming,
) -> Option<KnownRange> {
    let known = device.known_blocks();
    let (block, offset) = known.at(pin, length)?;
    let named = match naming {
        Naming::Block(id) => block.id.get() == id,
        Naming::Bytes(at) => {
            let first = known.contents_of(&block);
            first.and_then(|first| first.checked_add(offset)) == Some(at.addr().to_u64())
        }
    };
    (block.class == class && named).then(|| KnownRange::new(block, offset, length))
}

/// The buffer at `pin` of `length` bytes and options `o`, where the range lies in the known block
/// of its class (Shared or Private) the pin names, zeroed from `zero_from` alone: `Some(Err)` where
/// rt refuses it, counted; `None` where no such block holds it, or the pin names none.
fn in_known(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    length: u64,
    o: Options,
    pin: Pin,
    zero_from: Option<u64>,
) -> Option<Result<RtObj<RtBuffer>, NilCause>> {
    let class = match o.storage {
        Storage::Shared => rt::MemoryClass::Shared,
        Storage::Private => rt::MemoryClass::Private,
        Storage::Managed => return None,
    };
    let named = Naming::Block(pin.block?);
    let range = known_at(device, pin.at, length, class, named)?;
    let (block, offset) = range.kept(Bytes::WrittenByTheMake);
    match device.rt().new_buffer(block.id, offset, length, zero_from) {
        // In a copy's block, the buffer holds the copy and syncs it, as the copy's own buffer
        // does (the module's docs, "A copy at the refusal point").
        Ok(made) => {
            let copied = super::copied::of(block.id);
            Some(Ok(buffer_of(device, made, o.answered, copied, None)))
        }
        Err(error) => Some(Err(rt_refused_nil(sel, &error))),
    }
}

/// Logs that rt states no GPU address of block `block`, which it took or imported for `sel`
/// (`BlockInfo::gpu_address`): rt states one for every block it takes or imports, an exported
/// block alone stating none, so the line marks a break of rt's contract, and the caller answers
/// as where rt refuses the block. The logger writes the first such line and counts the rest.
pub(super) fn unaddressed(sel: &'static str, block: rt::BlockId) {
    log::error!(
        target: TARGET,
        "{sel}: rt's block {} states no GPU address, so the call answers as refused",
        block.get()
    );
}

/// What a block of the GPU's own memory is taken to hold, its taker's promise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockHolds {
    /// Anything a block can hold: heaps, and textures of the GPU's own layout.
    #[default]
    Anything,
    /// Buffers alone, and the textures over their bytes, which are laid out as the bytes are. No
    /// heap and no other texture is placed there, and rt refuses one
    /// (`Refusal::BuffersOnlyBlock`), so that rt can take the block of memory whose driver keeps it
    /// uncompressed (`Device::take_buffer_block`).
    Buffers,
}

#[cfg(test)]
thread_local! {
    /// Each block [`take`] took on this thread, in order: its class, and whether rt says it is for
    /// buffers alone (`BlockInfo::buffers_only`). A buffer keeps its block's memory once the
    /// block's last handle goes, but rt then answers nothing of the block by its number, and never
    /// names a Managed buffer's device copy's (the tests').
    static TAKEN_HERE: std::cell::RefCell<Vec<(rt::MemoryClass, bool)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A block of `class` for `length` bytes, for `sel`, that `holds` what it says; what the nil was
/// for where rt refuses it, counted. A Private one's take counts rt's Private allocations where
/// they rise past their most ([`PRIVATE_POOL_MOST_AT_TAKE_CODE`]), and is a read of the Private
/// peak's (`super::device::note_private_peak`).
pub(super) fn take(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    class: rt::MemoryClass,
    length: u64,
    holds: BlockHolds,
) -> Result<rt::Block, NilCause> {
    super::overlap::asking(sel, class, length);
    let taken = match holds {
        BlockHolds::Anything => device.rt().take_block(class, length),
        BlockHolds::Buffers => device.rt().take_buffer_block(class, length),
    };
    match taken {
        Ok(block) => {
            #[cfg(test)]
            TAKEN_HERE.with_borrow_mut(|taken| taken.push((class, block.buffers_only)));
            if class == rt::MemoryClass::Private {
                let gauges = device.rt().counters().gauges();
                note_pool_at_take(&PRIVATE_POOL_MOST_AT_TAKE, gauges.private_allocation_bytes);
                super::device::note_private_peak(&gauges);
            }
            Ok(block)
        }
        Err(error) => Err(rt_refused_nil(sel, &error)),
    }
}

/// rt's buffer of zeros, of `length` bytes, in a block of `class` of its own, for `sel`, which rt
/// zeroes; what the nil was for where rt refuses it, counted.
fn own(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    class: rt::MemoryClass,
    length: u64,
) -> Result<rt::Buffer, NilCause> {
    let block = take(device, sel, class, length, BlockHolds::Buffers)?;
    (device.rt().new_buffer(block.id, 0, length, Some(0)))
        .map_err(|error| rt_refused_nil(sel, &error))
}

/// rt's Managed buffer of zeros, of `length` bytes, its bytes and its device copy (where the GPU
/// keeps one) in blocks of their own, for `sel`; what the nil was for where rt refuses it, counted.
fn own_managed(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    length: u64,
) -> Result<rt::Buffer, NilCause> {
    let (shared, private) = (rt::MemoryClass::Shared, rt::MemoryClass::Private);
    let bytes = take(device, sel, shared, length, BlockHolds::Buffers)?;
    if let Some(at) = bytes.contents {
        // SAFETY: the block is this call's alone, mapped for its life, and its `len`, the length
        // rounded up, holds the `length` bytes.
        unsafe { at.as_ptr().write_bytes(0, length.to_usize()) };
        crate::answer::count_measure_by(ZEROED_BYTES_CODE, length);
    }
    let copy = match device.rt().has_unified_memory() {
        true => None,
        false => Some(take(device, sel, private, length, BlockHolds::Buffers)?),
    };
    let at = copy.as_ref().map(|copy| (copy.id, 0));
    (device.rt().new_managed_buffer((bytes.id, 0), at, length, 0))
        .map_err(|error| rt_refused_nil(sel, &error))
}

/// The slot of a no-copy buffer's deallocator, which runs it once: rt's release of its import, or
/// the buffer's drop over a known block.
pub(super) type Slot = Arc<Mutex<Option<NoCopyDeallocator>>>;

/// Runs the deallocator in `slot`, where it is still there.
fn run(slot: &Slot) {
    let deallocator = slot.lock().take();
    if let Some(deallocator) = deallocator {
        deallocator();
    }
}

/// The deallocator in `slot` of a buffer not made, never to run, as Metal runs none for a buffer
/// it does not make: taken out, then dropped unrun with the slot's lock let go, so what it holds
/// goes as a heap's refused deallocator's does (`super::heap::over_host_memory`). Its captures
/// are the host's own holds, the caller's to hand (core's `NoCopyDeallocator`); the guest's
/// deallocator never reaches the host. Kept for good, they would keep what they hold to the
/// process's end: a pool's piece its guest has emptied among it, which the pool's release then
/// waits on.
fn let_go_unrun(slot: &Slot) {
    let deallocator = slot.lock().take();
    drop(deallocator);
}

/// `newBufferWithBytesNoCopy:length:options:deallocator:` on `device`, for `sel`: a buffer of
/// `length` bytes at `bytes`' first byte (no more than `bytes` covers), at the guest's `pin` where
/// the bytes are a known block's mapping there (or, for a Managed one's device copy, in the known
/// Private block the pin names), else over rt's import of their pages at rt's address (the
/// module's docs, "A pinned address", "Imports"); a Managed one's bytes from `zero_from` read as
/// zeros by its device copy. Else what the nil is for, counted, `deallocator` dropped unrun: memory
/// where rt refused the import of the bytes' pages or memory for the buffer, or another refusal of
/// Metal's or rt's.
#[expect(
    clippy::too_many_arguments,
    reason = "the descriptor's no-copy fields, which the creators share"
)]
pub fn over_host_memory(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    bytes: HostRange<'_>,
    length: u64,
    raw: u64,
    zero_from: Option<u64>,
    pin: Option<Pin>,
    deallocator: Option<NoCopyDeallocator>,
) -> Result<RtObj<RtBuffer>, NilCause> {
    let slot: Slot = Arc::new(Mutex::new(deallocator));
    let length = length.min(bytes.len());
    let made = no_copy(device, sel, bytes.ptr(), length, raw, zero_from, pin, &slot);
    if made.is_err() {
        let_go_unrun(&slot);
    }
    made
}

/// [`over_host_memory`]'s buffer over the `length` bytes at `first`, its deallocator in `slot`.
/// Where the buffer is not made, the deallocator stays in the slot, and the answer is what the
/// nil was for: memory where rt refused the import of the pages ([`import_pages`]).
#[expect(
    clippy::too_many_arguments,
    reason = "over_host_memory's arguments and the slot"
)]
fn no_copy(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    first: HostPtr,
    length: u64,
    raw: u64,
    zero_from: Option<u64>,
    pin: Option<Pin>,
    slot: &Slot,
) -> Result<RtObj<RtBuffer>, NilCause> {
    let o = match options(raw, true) {
        Ok(o) => o,
        Err(why) => return refused_metal(sel, &why).ok_or(NilCause::Other),
    };
    if length == 0 || length > rt::MAX_BUFFER_LENGTH {
        let refused = refused_metal(sel, &format!("a buffer of {length} bytes"));
        return refused.ok_or(NilCause::Other);
    }
    // A Managed buffer's GPU copy, where the GPU keeps one, is what its address is of: at the pin
    // where the known Private block the pin names holds it, its bytes then the import of their
    // pages.
    let two_copies = o.storage == Storage::Managed && !device.rt().has_unified_memory();
    let (shared, private) = (rt::MemoryClass::Shared, rt::MemoryClass::Private);
    let copy = pin.filter(|_| two_copies).and_then(|pin| {
        let named = Naming::Block(pin.block?);
        let range = known_at(device, pin.at, length, private, named)?;
        Some(range.kept(Bytes::WrittenByTheMake))
    });
    let at = |pin: Pin| {
        let range = known_at(device, pin.at, length, shared, Naming::Bytes(first))?;
        Some(range.kept(Bytes::TheObjects))
    };
    // Whether the block was known before this make: not a copy made for it.
    let (block, offset, deallocator, known) = match pin.filter(|_| !two_copies).and_then(at) {
        Some((block, offset)) => (block, offset, Some(Arc::clone(slot)), true),
        None => {
            // Only the address names a copy of runs, whose bytes are no pages': an import of them
            // would be a copy of the copy, and show the GPU nothing written since. The caller makes
            // the buffer over the pages, mapped.
            if device
                .known_blocks()
                .homes
                .in_copy_of_runs(first.addr().to_u64())
            {
                log::debug!(
                    target: TARGET,
                    "{sel}: {length} bytes of a copy of scattered pages, in no block the device \
                     knows at the pin: not made"
                );
                return Err(NilCause::Other);
            }
            if let Some(pin) = pin
                && copy.is_none()
            {
                unpinned(sel, pin.at);
            }
            // A read-only buffer with no pin kept lies over a copy of its own, which drops the
            // GPU's writes ("Read-only memory"), and one whose import a load takes again at its
            // own address lies in that.
            let apart = o.read_only || made_again::import_asked().is_some();
            let mapping = (!apart).then(|| device.known_blocks().mapping(first, length));
            match mapping.flatten() {
                Some((block, offset)) => (block, offset, Some(Arc::clone(slot)), true),
                None => {
                    let held = Arc::clone(slot);
                    let then = move || run(&held);
                    let access = match o.read_only {
                        true => PagesAccess::ReadOnly,
                        false => PagesAccess::Writable,
                    };
                    let made = import_pages(device, sel, first, length, access, then);
                    let (block, offset) = made.ok_or(NilCause::Memory)?;
                    (block, offset, None, false)
                }
            }
        }
    };
    // A copy just made is the buffer's to hold from here (`super::copied::Fresh`).
    let _fresh = super::copied::Fresh(block.id);
    // rt fills a device copy with the buffer's first bytes from the copy at the next commit of any
    // command buffer: a copy made before the buffer may hold older bytes there, which are copied
    // in from the pages first (`super::copied`'s docs, "Named to a device copy"); a copy made for
    // it holds the pages' bytes as it is made.
    if two_copies
        && known
        && let Some(copied) = super::copied::of(block.id)
    {
        let given = zero_from.map_or(length, |from| from.min(length));
        super::copied::made(&copied, offset, given);
    }
    let copy = copy.map(|(block, offset)| (block.id, offset));
    // In place in a known block whose writes are not dropped.
    let in_place = o.read_only && !super::copied::drops(block.id);
    let (bytes, storage) = ((&block, offset), o.storage);
    // The deallocator is let go of unrun before the import goes, whose release would run it.
    let made = match range_of(device, sel, bytes, length, storage, zero_from, copy) {
        Ok(made) => made,
        Err(nil) => {
            let_go_unrun(slot);
            return Err(nil);
        }
    };
    if in_place {
        read_only(sel);
    }
    let copied = super::copied::of(block.id);
    Ok(buffer_of(device, made, o.answered, copied, deallocator))
}

/// rt's no-copy buffer of `length` bytes at `bytes`, an offset in a block, of `storage`, for `sel`:
/// Shared over the bytes, or Managed over them with a device copy where the GPU keeps one, at
/// `copy` (an offset in a known Private block) where given, else in a block of its own, whose
/// bytes from `zero_from` start as zeros. What the nil was for where rt refuses it, counted.
fn range_of(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    bytes: (&rt::Block, u64),
    length: u64,
    storage: Storage,
    zero_from: Option<u64>,
    copy: Option<(rt::BlockId, u64)>,
) -> Result<rt::Buffer, NilCause> {
    let (block, offset) = bytes;
    let made = match storage {
        Storage::Managed => {
            if device.known_blocks().is_dma_buf(block.id) {
                crate::answer::count_kind(MANAGED_OVER_DMA_BUF);
            }
            let own = match device.rt().has_unified_memory() || copy.is_some() {
                true => None,
                false => {
                    let private = rt::MemoryClass::Private;
                    Some(take(device, sel, private, length, BlockHolds::Buffers)?)
                }
            };
            let copied = zero_from.map_or(length, |from| from.min(length));
            let at = copy.or(own.as_ref().map(|own| (own.id, 0)));
            match made_again::take_gpu_wrote() {
                // A load's: the copy's bytes are its block's, which the load gives it.
                Some(wrote) => {
                    (device.rt()).restore_managed_buffer((block.id, offset), at, length, wrote)
                }
                None => (device.rt()).new_managed_buffer((block.id, offset), at, length, copied),
            }
        }
        Storage::Shared | Storage::Private => {
            (device.rt()).new_buffer(block.id, offset, length, None)
        }
    };
    made.map_err(|error| rt_refused_nil(sel, &error))
}

/// rt's import of the host's pages that hold the `length` bytes at `first`, for `sel` (the module's
/// docs, "Imports"), counted under the kind of the make running on the thread: the block, and the
/// bytes' offset in it. Where the GPU takes no pointer to the pages, on Linux, the import is of a
/// dma-buf of the files behind them ("Dma-bufs of the pages"); the pages of a view mapped through
/// dma-bufs go to rt as a dma-buf first, and by their pointer only once mapped from their files
/// ("Pages no pin takes"). Pages whose GPU writes Metal drops (`access` read-only) are imported as
/// a copy that drops them, and never otherwise ("Read-only memory"), one that reads them once
/// where they never change (`PagesAccess::Unchanging`). rt's release of the import runs
/// `then`, after the import is freed; a copy's runs it as the copy goes ("A copy at the refusal
/// point"), which the caller holds, from an object it makes over the block (`super::copied::of`),
/// until its `super::copied::Fresh` of the block drops; the release lets go of the import's record
/// in `super::diag` first (`super::diag::import_released`). `None` where Metal or rt refuses it,
/// counted, `then` dropped unrun.
pub(super) fn import_pages(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    first: HostPtr,
    length: u64,
    access: PagesAccess,
    then: impl FnOnce() + Send + 'static,
) -> Option<(rt::Block, u64)> {
    let first = first.addr().to_u64();
    let page = device.facts().page_size.max(1);
    let start = first - first % page;
    let end = (first.checked_add(length)).and_then(|end| end.checked_next_multiple_of(page));
    let at = NonNull::new(HostPtr::from_addr(start.to_usize()).as_ptr::<u8>());
    let (Some(end), Some(at)) = (end, at) else {
        return refused_metal(sel, &format!("{length} bytes at {first:#x}"));
    };
    let codes = crate::answer::making().unwrap_or(IMPORTS_UNNAMED);
    let len = end - start;
    // Where the import lies, for one a guest held in an earlier process.
    let again = made_again::take_import();
    // The import's block, once it is made ([`made_import`]): its record in the diagnostics goes
    // at its release.
    let noted: Arc<OnceLock<rt::BlockId>> = Arc::new(OnceLock::new());
    let then: Then = {
        let noted = Arc::clone(&noted);
        Arc::new(Mutex::new(Some(Box::new(move || {
            if let Some(&block) = noted.get() {
                super::diag::import_released(block);
            }
            then();
        }))))
    };
    if access.read_only() {
        let why = "pages whose GPU writes are dropped";
        let made = copied(
            device,
            sel,
            codes,
            (at, len),
            &then,
            &why,
            (Kind::of(access), again),
            |uncopied| {
                refused_uncopied(sel, uncopied);
            },
        )?;
        crate::answer::count_measure(IMPORTS_READ_ONLY);
        return Some(made_import(sel, codes, made, first - start, &noted));
    }
    if let Some(again) = again {
        let made = taken_again(device, sel, codes, (at, len), &then, again)?;
        return Some(made_import(sel, codes, made, first - start, &noted));
    }
    #[cfg(target_os = "linux")]
    if codes.addressed
        && let Some(granule) = device.rt().dma_buf_replay_granule()
    {
        let release = released_into(codes, &then, len);
        match dma_bufs_bound(device, sel, (at, len), release, granule, None) {
            Ok(made) => {
                dma_buf_made(sel, codes.made, len, &TO_TAKE_AGAIN);
                not_again(device, sel, codes, made.0.id);
                return Some(made_import(sel, codes, made, first - start, &noted));
            }
            Err(DmaBufNo::Rt(error @ rt::Error::Quiesced)) => {
                return import_refused(sel, codes.made, len, &error);
            }
            // As any other's, below.
            Err(_) => {}
        }
    }
    // Held from before the pages' mappings are asked about, so no fold maps them through dma-bufs
    // before rt takes their pointer, nor while rt holds it.
    let held = Held::of(at, len);
    #[cfg(target_os = "linux")]
    {
        if crate::os::through_dma_bufs(at, len) {
            let made = unpinnable(device, sel, codes, (at, len), &then, held)?;
            not_again(device, sel, codes, made.0.id);
            return Some(made_import(sel, codes, made, first - start, &noted));
        }
    }
    #[cfg(target_os = "linux")]
    if device.rt().has_unified_memory() && !pointers_first() && files_left(live_dma_bufs()) {
        let release = released_into(codes, &then, len);
        let several = device.rt().dma_buf_granule().is_some();
        match dma_buf(device, sel, (at, len), release, several) {
            Ok(made) => {
                dma_buf_made(sel, codes.made, len, &NO_COPY_BACK);
                not_again(device, sel, codes, made.0.id);
                return Some(made_import(sel, codes, made, first - start, &noted));
            }
            Err(DmaBufNo::Rt(error @ rt::Error::Quiesced)) => {
                return import_refused(sel, codes.made, len, &error);
            }
            // By their pointer, below.
            Err(_) => {}
        }
    }
    let made = by_pointer(device, sel, codes, (at, len), &then, held)?;
    #[cfg(target_os = "linux")]
    not_again(device, sel, codes, made.0.id);
    Some(made_import(sel, codes, made, first - start, &noted))
}

/// Counts the import `block` for `sel`, for a make of `codes`, where a guest holds addresses in it
/// and the device takes imports again at theirs, but not this one ([`IMPORTS_NOT_AGAIN`]): one made
/// neither as dma-bufs bound for it nor as a copy. The process's first logged.
#[cfg(target_os = "linux")]
fn not_again(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    block: rt::BlockId,
) {
    if !codes.addressed
        || device.rt().dma_buf_replay_granule().is_none()
        || device.known_blocks().import_again(block).is_some()
        || super::copied::of(block).is_some()
    {
        return;
    }
    counted!(
        info, IMPORTS_NOT_AGAIN, target: TARGET,
        "{sel}: the pages of a no-copy buffer or heap were imported so that no later process \
         takes the import at its GPU address again, and the VM is not suspended while it \
         lives; each such import is counted from here ({IMPORTS_NOT_AGAIN})"
    );
}

/// [`import_pages`]'s import of the `len` bytes of whole pages at `at`, for `sel`, for a make of
/// `codes`, at the GPU address `again` says, which a guest holds from an earlier process (the
/// module's docs, "An address taken again"): the import of dma-bufs of them, or the copy, it was
/// there, by no other way. `None` where it does not lie there, counted as refused.
fn taken_again(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (at, len): (NonNull<u8>, u64),
    then: &Then,
    again: ImportCapture,
) -> Option<(rt::Block, u64)> {
    if !again.imported {
        let why = "they were a copy as the VM was suspended";
        let how = (Kind::Merges, Some(again));
        return copied(device, sel, codes, (at, len), then, &why, how, |uncopied| {
            refused_uncopied(sel, uncopied);
        });
    }
    #[cfg(target_os = "linux")]
    if let Some(granule) = device.rt().dma_buf_replay_granule() {
        let release = released_into(codes, then, len);
        let made = dma_bufs_bound(device, sel, (at, len), release, granule, Some(again));
        return match made {
            Ok(made) => {
                dma_buf_made(sel, codes.made, len, &TO_TAKE_AGAIN);
                Some(made)
            }
            Err(DmaBufNo::Rt(error)) => import_refused(sel, codes.made, len, &error),
            Err(no) => {
                count_refused(codes.made, len);
                super::unbuilt::refused_as(sel, super::unbuilt::RtRefusal::Limit, &no.why());
                None
            }
        };
    }
    count_refused(codes.made, len);
    let why = "no import is taken again at its GPU address here";
    super::unbuilt::refused_as(sel, super::unbuilt::RtRefusal::Limit, &why);
    None
}

/// [`import_pages`]'s import made, `made` its block and the offset of the pages' first byte in it,
/// the bytes `skip` past that byte: counted, and noted in `super::diag` and in `noted`, whose
/// block the import's release lets go of there; the block and the bytes' offset in it.
fn made_import(
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (block, offset): (rt::Block, u64),
    skip: u64,
    noted: &OnceLock<rt::BlockId>,
) -> (rt::Block, u64) {
    imports_rise();
    let _ = noted.set(block.id);
    super::diag::imported(&block, sel);
    crate::answer::count_made(codes);
    (block, offset + skip)
}

/// What keeps the pages of an import that rt may take by their pointer mapped as they are, from
/// before [`import_pages`] asks where they lie until rt frees the import (`crate::os`'s
/// `MappingsHeld`, on Linux, where views are mapped through dma-bufs); nothing elsewhere.
#[derive(Debug)]
struct Held {
    /// The hold of the pages' mappings, until it drops.
    #[cfg(target_os = "linux")]
    _mappings: crate::os::MappingsHeld,
}

impl Held {
    /// The hold of the `len` bytes of whole pages at `at`.
    fn of(at: NonNull<u8>, len: u64) -> Held {
        #[cfg(not(target_os = "linux"))]
        let _ = (at, len);
        Held {
            #[cfg(target_os = "linux")]
            _mappings: crate::os::hold_mappings(at, len),
        }
    }
}

/// `release`, then `held` dropped: the pages' mappings kept as they are until rt frees the
/// import, whose release this is.
fn holding(release: NoCopyDeallocator, held: Held) -> NoCopyDeallocator {
    Box::new(move || {
        release();
        let _held = held;
    })
}

/// [`import_pages`]'s import of pages that lie in no dma-buf's mapping, the `len` bytes of whole
/// pages at their address, by their pointer, `held` until rt frees it; where rt refuses that, as a
/// dma-buf of the files behind them, and else as a copy ([`by_dma_buf`]).
fn by_pointer(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (at, len): (NonNull<u8>, u64),
    then: &Then,
    held: Held,
) -> Option<(rt::Block, u64)> {
    // Windows' kernel writes the first byte of each page back as it found it, so the guest, whose
    // memory it may be, is held meanwhile. Where it cannot be, the pages go to rt as a copy.
    #[cfg(windows)]
    // SAFETY: the creators' `HostRange` contracts keep the bytes mapped and readable until their
    // deallocator runs, which no path here has let run yet.
    let guest = match unsafe { crate::guest_hold::hold_over_import(at, len) } {
        Ok(guest) => guest,
        Err(why) => {
            let how = (Kind::Merges, None);
            return copied(device, sel, codes, (at, len), then, &why, how, |uncopied| {
                refused_uncopied(sel, uncopied);
            });
        }
    };
    let release = holding(released(codes, then, None, (LivePath::Pointer, len)), held);
    let imported = match pointer_refused() {
        Some(error) => Err(error),
        // SAFETY: the creators' `HostRange` contracts keep the bytes mapped and readable until
        // their deallocator runs, which runs only from the release, once rt freed the import, or
        // as the object over a known block goes, which holds no import; with none, for the rest
        // of the process. The pages they lie in, which the import covers, are mapped as they
        // are. They are mapped writable too: the no-copy creators' bytes are memory the host maps
        // readable and writable (the device's region, the host's own).
        None => unsafe { (device.rt()).import_host_memory(at, len, Some(release)) },
    };
    // The kernel has finished probing the pages. The fallback may allocate a copy
    // and wait for memory, all of which the guest can run through.
    #[cfg(windows)]
    drop(guest);
    match imported {
        Ok((block, _)) => {
            crate::answer::count_measure(IMPORTS_POINTER);
            imported_in_place(len);
            super::diag::import_path(codes.made, ImportPath::Pointer, len);
            Some((block, 0))
        }
        Err(error) => by_dma_buf(device, sel, codes, (at, len), then, &error),
    }
}

/// [`import_pages`]'s import of pages that lie in a view mapped through dma-bufs, whose pointer
/// no kernel pin takes, the `len` bytes of whole pages at their address (the module's docs,
/// "Pages no pin takes"): as a dma-buf of the files behind them, and where none is made or rt
/// refuses it, by their pointer once they are mapped from their files (`crate::os`'s
/// `map_for_pointer`), `held` until rt frees that import; where they cannot be, or rt refuses
/// that, as a copy ([`refused`]). `None` where the pages are refused, counted: their pointer is
/// never handed to rt while a page of them lies in a dma-buf's mapping.
#[cfg(target_os = "linux")]
fn unpinnable(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (at, len): (NonNull<u8>, u64),
    then: &Then,
    held: Held,
) -> Option<(rt::Block, u64)> {
    let kind = codes.made;
    let release = released_into(codes, then, len);
    let no = match dma_buf(device, sel, (at, len), release, true) {
        Ok(made) => {
            dma_buf_made(sel, kind, len, &UNPINNABLE);
            return Some(made);
        }
        Err(DmaBufNo::Rt(error @ rt::Error::Quiesced)) => {
            return import_refused(sel, kind, len, &error);
        }
        Err(no) => no,
    };
    // rt's refusal of the view's one dma-buf, which it answers only at the call: the views made
    // from now on are mapped from their files at once, so their imports map none of their pages
    // again (the module's docs, "Pages no pin takes").
    if let DmaBufNo::Rt(_) = no {
        crate::os::views_need_files(&no.why());
    }
    if !crate::os::map_for_pointer(at, len) {
        crate::answer::count_kind(IMPORTS_UNFOLD_SHORT);
        crate::answer::count_measure_by(IMPORTS_UNFOLD_SHORT_KIB, len.div_ceil(1024));
        return refused(device, sel, codes, (at, len), then, &no, None);
    }
    if crate::os::through_dma_bufs(at, len) {
        return refused(device, sel, codes, (at, len), then, &no, None);
    }
    let release = holding(released(codes, then, None, (LivePath::Pointer, len)), held);
    let imported = match pointer_refused() {
        Some(error) => Err(error),
        // SAFETY: as `by_pointer`'s: the pages are the same, mapped from their files now.
        None => unsafe { (device.rt()).import_host_memory(at, len, Some(release)) },
    };
    match imported {
        Ok((block, _)) => {
            crate::answer::count_measure(IMPORTS_POINTER);
            imported_in_place(len);
            crate::answer::count_measure(IMPORTS_FROM_FILES);
            let (path, code, said) = match &no {
                DmaBufNo::TooLarge { path, .. } => {
                    (path.from_files(), IMPORTS_FROM_FILES_TOO_LARGE, 0)
                }
                DmaBufNo::Rt(_) => (ImportPath::Pointer, IMPORTS_FROM_FILES_DMA_BUF_REFUSED, 1),
                DmaBufNo::Refused => (ImportPath::Pointer, IMPORTS_FROM_FILES_NO_DMA_BUF, 2),
            };
            crate::answer::count_kind(code);
            super::diag::import_path(kind, path, len);
            if !FROM_FILES_SAID[said].swap(true, Ordering::Relaxed) {
                log::info!(
                    target: TARGET,
                    "{sel}: no dma-buf of the pages of a view mapped through dma-bufs was \
                     imported ({}); each such view is mapped from its files and imported by its \
                     pointer ({IMPORTS_FROM_FILES}, {code}), counted from here",
                    no.why()
                );
            }
            Some((block, 0))
        }
        Err(error) => {
            if let DmaBufNo::Rt(refusal) = &no {
                both_refused(sel, refusal, &error);
            }
            refused(device, sel, codes, (at, len), then, &no, Some(&error))
        }
    }
}

/// Why the pages of a view mapped through dma-bufs go to rt as a dma-buf, which the process's
/// first such import logs ([`dma_buf_made`]).
#[cfg(target_os = "linux")]
const UNPINNABLE: &str = "the pages lie in a view mapped through dma-bufs, whose pointer no \
                          kernel pin takes";

/// Why pages go to rt as dma-bufs before their pointer ([`dma_buf_made`]): a later process can
/// take such an import again at its GPU address.
#[cfg(target_os = "linux")]
const TO_TAKE_AGAIN: &str = "a suspended VM's import is made again at its GPU address so";

/// Why pages go to rt as a dma-buf before their pointer on a device of one memory
/// ([`dma_buf_made`]).
#[cfg(target_os = "linux")]
const NO_COPY_BACK: &str = "on a GPU that shares the CPU's memory, a texture over it is made \
                            with no copy of its bytes, which a write of the guest's could be \
                            lost under";

/// The imports made as dma-bufs live now ([`live_imports`]).
#[cfg(target_os = "linux")]
fn live_dma_bufs() -> u64 {
    LIVE_BY_PATH[LivePath::DmaBuf as usize].load(Ordering::Relaxed)
}

/// Whether the process has files left for one more dma-buf beside `live` of them: each keeps one
/// open while its import lives (**measured** on ANV: 1,000 imports, 1,000 files), where a pointer's
/// import keeps none, so past a quarter of the process's limit, which it raises as it starts
/// (`crate::os`'s `install_process_services`), pages go by their pointer first.
#[cfg(target_os = "linux")]
fn files_left(live: u64) -> bool {
    static MOST: OnceLock<u64> = OnceLock::new();
    live < *MOST.get_or_init(|| crate::os::open_file_limit() / 4)
}

/// Whether the imports of a device of one memory take the pages' pointer first, as where the host
/// makes no dma-buf of them: a test's ([`take_pointers_first`]).
#[cfg(target_os = "linux")]
fn pointers_first() -> bool {
    #[cfg(any(test, feature = "testkit"))]
    return POINTERS_FIRST.load(Ordering::Relaxed);
    #[cfg(not(any(test, feature = "testkit")))]
    false
}

/// The process's imports take pointers first ([`pointers_first`]).
#[cfg(all(target_os = "linux", any(test, feature = "testkit")))]
static POINTERS_FIRST: AtomicBool = AtomicBool::new(false);

/// Has the process's imports made from now on take their pages' pointer first, for a test of what
/// a host that makes no dma-bufs of them does; off Linux, they do.
#[cfg(any(test, feature = "testkit"))]
pub fn take_pointers_first() {
    #[cfg(target_os = "linux")]
    POINTERS_FIRST.store(true, Ordering::Relaxed);
}

/// Why the pages of a view mapped through dma-bufs were refused with no pointer asked of rt: they
/// could not all be mapped from their files, the views' budget near (`crate::os`'s
/// `map_for_pointer`), or the kernel refusing a map.
#[cfg(target_os = "linux")]
const UNMAPPED: &str = "the pages of a view mapped through dma-bufs, whose dma-buf was not \
                        imported, could not be mapped from their files for their pointer";

/// Whether the process logged its first import of a view's pages mapped from their files for
/// their pointer ([`unpinnable`]), for each reason no dma-buf of them was imported: too large for
/// one, refused by rt, none made by the host.
#[cfg(target_os = "linux")]
static FROM_FILES_SAID: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

/// What an import's release runs, once: taken from its slot, which the release of an import
/// refused and that of the one made in its place share ([`import_pages`]).
type Then = Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>;

/// The release of an import made by `path` for a make of `codes`, which runs `then`: one fewer
/// import live, and, for a dma-buf's or a copy's, whose block `forget` names once it is made, the
/// host's mapping of it, or the pages it copies, forgotten first ([`HostMappings`]). It makes no
/// call into rt and drops no handle of rt's. While it lives, the import counts in
/// [`live_imports`]; as it runs, the `len` bytes of one that is no copy count as freed
/// ([`IMPORTS_FREED`], [`IMPORTS_FREED_KIB`]).
fn released(
    codes: crate::answer::MadeCodes,
    then: &Then,
    forget: Option<(HostMappings, Arc<OnceLock<rt::BlockId>>)>,
    (path, len): (LivePath, u64),
) -> NoCopyDeallocator {
    let then = Arc::clone(then);
    let live = Live::of(path);
    Box::new(move || {
        let _running = InRelease::begin();
        let _live = live;
        if !matches!(path, LivePath::Copy) {
            crate::answer::count_measure(IMPORTS_FREED);
            crate::answer::count_measure_by(IMPORTS_FREED_KIB, len >> 10);
        }
        LIVE_IMPORTS.fetch_sub(1, Ordering::Relaxed);
        crate::answer::count_gone(codes);
        if let Some((mapped, id)) = forget
            && let Some(&id) = id.get()
        {
            mapped.forget(id);
        }
        let then = then.lock().take();
        if let Some(then) = then {
            then();
        }
    })
}

thread_local! {
    /// How many imports' releases run on this thread, one inside another ([`InRelease`]).
    static IN_RELEASES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// An import's release runs on this thread while it lives ([`released`]).
struct InRelease;

impl InRelease {
    fn begin() -> InRelease {
        IN_RELEASES.set(IN_RELEASES.get() + 1);
        InRelease
    }
}

impl Drop for InRelease {
    fn drop(&mut self) {
        IN_RELEASES.set(IN_RELEASES.get() - 1);
    }
}

/// Whether an import's release runs on this thread: what a lock no release may take checks.
pub(super) fn in_a_release() -> bool {
    IN_RELEASES.get() > 0
}

/// [`released`] for a dma-buf's import, given the host's mappings it forgets its block from and
/// the slot its block's number goes into once it is made.
#[cfg(target_os = "linux")]
type Released = Box<dyn FnOnce(HostMappings, Arc<OnceLock<rt::BlockId>>) -> NoCopyDeallocator>;

/// The release of a dma-buf's import for a make of `codes` that runs `then` ([`released`]).
#[cfg(target_os = "linux")]
fn released_into(codes: crate::answer::MadeCodes, then: &Then, len: u64) -> Released {
    let then = Arc::clone(then);
    Box::new(move |mapped, id| released(codes, &then, Some((mapped, id)), (LivePath::DmaBuf, len)))
}

/// How a live import of the host's memory was made ([`live_imports`]).
#[derive(Clone, Copy, Debug)]
enum LivePath {
    /// By the pages' pointer (rt's `import_host_memory`).
    Pointer,
    /// As dma-bufs of the files behind them (rt's `import_dma_buf`, `import_dma_bufs`).
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "dma-buf imports are made on Linux alone")
    )]
    DmaBuf,
    /// As a copy, a block of rt's own (`super::copied`).
    Copy,
}

/// The imports of the host's memory live now, by [`LivePath`]: each counted from its release's
/// make ([`released`]) until it runs or drops, so from just before rt's import call until rt
/// frees the import, or drops the release of one it refused.
static LIVE_BY_PATH: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// One import counted in [`LIVE_BY_PATH`] while this lives.
struct Live(LivePath);

impl Live {
    /// Counts one import of `path` until the value drops.
    fn of(path: LivePath) -> Live {
        LIVE_BY_PATH[path as usize].fetch_add(1, Ordering::Relaxed);
        Live(path)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        LIVE_BY_PATH[self.0 as usize].fetch_sub(1, Ordering::Relaxed);
    }
}

/// The imports of the host's memory live now (no-copy buffers' and heaps' pages, the guest's RAM
/// among them): those rt took by the pages' pointer, those it took as dma-bufs of the files behind
/// them, and the copies made where it took neither or the GPU's writes are dropped, as
/// `[pointer, dma-buf, copy]`. A diagnostic, read by reims-vgpu's trip line.
pub fn live_imports() -> [u64; 3] {
    std::array::from_fn(|i| LIVE_BY_PATH[i].load(Ordering::Relaxed))
}

/// [`by_pointer`]'s import of `pages`, the `len` bytes of whole pages at their address, as a
/// dma-buf of the files behind them, where rt refused their pointer with `error` (the module's
/// docs, "Dma-bufs of the pages"), for a make of `codes`, rt's release of it running `then`: the
/// block, and the offset of the pages' first byte in it, whose host address the device keeps for
/// the block ([`HostMappings`]) until rt frees it; past what one dma-buf holds, as several
/// ([`dma_bufs`]). Where none of those is imported, with no file behind them, or where rt refuses
/// the dma-buf, as a copy ([`refused`]). `None` where the pages are
/// refused, counted: as rt's last refusal of them.
#[cfg(target_os = "linux")]
fn by_dma_buf(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (at, len): (NonNull<u8>, u64),
    then: &Then,
    error: &rt::Error,
) -> Option<(rt::Block, u64)> {
    let kind = codes.made;
    if matches!(error, rt::Error::Quiesced) {
        return import_refused(sel, kind, len, error);
    }
    let release = released_into(codes, then, len);
    match dma_buf(device, sel, (at, len), release, true) {
        Ok(made) => {
            dma_buf_made(sel, kind, len, error);
            Some(made)
        }
        Err(no) => {
            let last = match &no {
                DmaBufNo::Rt(refusal) => {
                    both_refused(sel, refusal, error);
                    refusal
                }
                DmaBufNo::TooLarge { .. } | DmaBufNo::Refused => error,
            };
            refused(device, sel, codes, (at, len), then, &no, Some(last))
        }
    }
}

/// [`import_pages`]'s import of `pages` where rt refused their pointer with `error`, off Linux: as
/// a copy ([`copied`]), counted as refused ([`IMPORTS_REFUSED`]); `None` where rt refuses that too,
/// counted as rt's refusal of the pointer.
#[cfg(not(target_os = "linux"))]
fn by_dma_buf(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (at, len): (NonNull<u8>, u64),
    then: &Then,
    error: &rt::Error,
) -> Option<(rt::Block, u64)> {
    let kind = codes.made;
    if matches!(error, rt::Error::Quiesced) {
        return import_refused(sel, kind, len, error);
    }
    count_refused(kind, len);
    let why = format!("metal2vulkan-runtime refused their pointer: {error}");
    copied(
        device,
        sel,
        codes,
        (at, len),
        then,
        &why,
        (Kind::Merges, None),
        |_| {
            rt_refused(sel, error);
        },
    )
}

/// Why a dma-buf of an import's pages was not imported ([`dma_buf`]).
#[cfg(target_os = "linux")]
#[derive(Debug)]
enum DmaBufNo {
    /// More runs of file pages, or more bytes, than one dma-buf holds.
    TooLarge {
        /// The import path counted, with the pages' runs and one dma-buf's limits.
        path: ImportPath,
        /// The pages' bytes.
        bytes: u64,
    },
    /// No dma-buf of them: a byte with no file behind it, or udmabuf's refusal.
    Refused,
    /// rt's refusal of the dma-buf.
    Rt(rt::Error),
}

#[cfg(target_os = "linux")]
impl DmaBufNo {
    /// The refusal, in words.
    fn why(&self) -> String {
        match self {
            DmaBufNo::TooLarge { .. } => "more runs or bytes than one dma-buf holds".to_owned(),
            DmaBufNo::Refused => "the host made no dma-buf of them".to_owned(),
            DmaBufNo::Rt(error) => format!("metal2vulkan-runtime refused it: {error}"),
        }
    }
}

/// rt's import of a dma-buf of the files behind `pages`, the `len` bytes of whole pages at their
/// address, for `sel`, rt's release of it from `release`, uncounted: the block, and the offset of
/// the pages' first byte in it, whose host address the device keeps for the block
/// ([`HostMappings`]) until rt frees it; else why none was imported, `release` dropped unrun.
/// Pages more than one dma-buf holds go as several bound behind one buffer ([`dma_bufs`]),
/// counted there, but where `several` is false: they are refused as too large then, uncounted, as
/// for pages whose pointer goes next on a device that binds no several.
#[cfg(target_os = "linux")]
fn dma_buf(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    (at, len): (NonNull<u8>, u64),
    release: Released,
    several: bool,
) -> Result<(rt::Block, u64), DmaBufNo> {
    use crate::os::LendRefusal;
    #[cfg(test)]
    if HOST_MAKES_NO_DMA_BUF.get() {
        return Err(DmaBufNo::Refused);
    }
    let lent = match crate::os::dma_buf_of_host(at, len, &[(0, len)]) {
        Ok(lent) => lent,
        Err(LendRefusal::TooLarge {
            pieces,
            bytes,
            most_pieces,
            most_bytes,
            ..
        }) => {
            let path = ImportPath::TooLarge {
                pieces,
                most_pieces,
                most_bytes,
            };
            let too_large = DmaBufNo::TooLarge { path, bytes };
            if !several {
                return Err(too_large);
            }
            return dma_bufs(device, sel, (at, len), release, too_large);
        }
        Err(LendRefusal::Refused(_)) => return Err(DmaBufNo::Refused),
    };
    #[cfg(test)]
    if DMA_BUF_REFUSED.get() {
        return Err(DmaBufNo::Rt(rt::Error::Vulkan {
            call: "vkAllocateMemory",
            result: ash::vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
        }));
    }
    // The pages' first byte lies `skip` into the dma-buf, whose first byte the host maps `skip`
    // before it: the host's pages are whole in it.
    let skip = lent.offsets.first().copied().unwrap_or(0);
    let mapped = device.known_blocks().mapped.clone();
    let id = Arc::new(OnceLock::new());
    let release = release(mapped.clone(), Arc::clone(&id));
    match device
        .rt()
        .import_dma_buf((lent.fd, lent.size), lent.size, Some(release))
    {
        Ok((block, _)) => {
            let _ = id.set(block.id);
            let first = at.as_ptr().addr().to_u64().wrapping_sub(skip);
            let again = None;
            let len = block.len;
            mapped.live.lock().insert(
                block.id,
                Mapped {
                    first,
                    len,
                    again,
                    of_runs: false,
                },
            );
            Ok((block, skip))
        }
        Err(refusal) => Err(DmaBufNo::Rt(refusal)),
    }
}

/// A Shared block of host memory, for a pool whose host maps only ordinary memory into its guest
/// (reims-vgpu's `pool::HostMemoryBlocks`): rt's import of a dma-buf of `memory`'s pages
/// ([`dma_buf`]), all of them, whose host address the device keeps for the block from `memory`'s
/// first byte ([`HostMappings`]) until rt frees the import. `memory` goes with the import's
/// release, after rt freed it, the block's host address forgotten first, so no CPU or GPU access
/// outlives it. Else why rt made no block, `memory` dropped.
#[cfg(target_os = "linux")]
pub fn import_host_block(
    device: &RtObj<RtDevice>,
    memory: crate::os::RegionMemory,
    len: u64,
) -> Result<rt::Block, String> {
    let at = NonNull::new(memory.base()).ok_or("the memory has no address")?;
    let release: Released = Box::new(move |mapped, id| {
        Box::new(move || {
            if let Some(&id) = id.get() {
                mapped.forget(id);
            }
            drop(memory);
        })
    });
    match dma_buf(device, "pool block", (at, len), release, true) {
        // The memory's pages start its file, so the dma-buf starts at its first byte.
        Ok((block, 0)) => Ok(block),
        Ok((block, skip)) => {
            let _ = device.rt().release_block(block);
            Err(format!(
                "the dma-buf of the memory starts {skip} bytes before it"
            ))
        }
        Err(no) => Err(no.why()),
    }
}

/// [`dma_buf`]'s import of `pages`, the `len` bytes of whole pages at their address, for `sel`,
/// where one dma-buf does not hold them, as `too_large` says: rt's import of several dma-bufs of
/// the files behind them, cut at rt's granule and the last padded, bound behind one buffer (rt's
/// `import_dma_bufs`; the module's docs, "Dma-bufs of the pages"), counted ([`IMPORTS_DMA_BUFS`]),
/// the process's first with a line; the block, whose host address the device keeps for it from
/// its first byte ([`HostMappings`]) until rt frees it, and 0. Where rt binds no dma-bufs behind
/// one buffer on the device, the host makes none, or rt refuses them, counted
/// ([`IMPORTS_DMA_BUFS_REFUSED`]), and `too_large`; rt's quiescing is rt's refusal. `release`
/// dropped unrun where none was imported.
#[cfg(target_os = "linux")]
fn dma_bufs(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    (at, len): (NonNull<u8>, u64),
    release: Released,
    too_large: DmaBufNo,
) -> Result<(rt::Block, u64), DmaBufNo> {
    let Some(granule) = device.rt().dma_buf_granule() else {
        let why = "metal2vulkan-runtime binds no dma-bufs behind one buffer here";
        dma_bufs_refused(sel, 0, &why);
        return Err(too_large);
    };
    let chunks = match crate::os::dma_bufs_of_host(at, len, granule, None) {
        Ok(chunks) => chunks,
        Err(refusal) => {
            let why = match refusal {
                crate::os::LendRefusal::TooLarge { why, .. } => why,
                crate::os::LendRefusal::Refused(why) => why,
            };
            dma_bufs_refused(sel, 1, &format_args!("the host made none: {why}"));
            return Err(too_large);
        }
    };
    let (count, bytes) = (chunks.len(), chunks.iter().map(|&(_, l)| l).sum::<u64>());
    let mapped = device.known_blocks().mapped.clone();
    let id = Arc::new(OnceLock::new());
    let release = release(mapped.clone(), Arc::clone(&id));
    // Pages one dma-buf holds by now (udmabuf's limits raised since) are that one dma-buf. The
    // block is as long as the pages, whatever the last dma-buf is padded to.
    let imported = match <[_; 1]>::try_from(chunks) {
        Ok([chunk]) => device.rt().import_dma_buf(chunk, len, Some(release)),
        Err(chunks) => device.rt().import_dma_bufs(chunks, len, Some(release)),
    };
    match imported {
        Ok((block, _)) => {
            let _ = id.set(block.id);
            let first = at.as_ptr().addr().to_u64();
            let again = None;
            mapped.live.lock().insert(
                block.id,
                Mapped {
                    first,
                    len,
                    again,
                    of_runs: false,
                },
            );
            crate::answer::count_measure(IMPORTS_DMA_BUFS);
            if first_time!() {
                log::info!(
                    target: TARGET,
                    "{sel}: the pages of a no-copy buffer or heap, more than one dma-buf holds, \
                     were imported as {count} dma-bufs of {bytes} bytes bound behind one buffer \
                     ({granule}-byte granule); each such import is counted from here \
                     ({IMPORTS_DMA_BUFS})"
                );
            }
            Ok((block, 0))
        }
        Err(error @ rt::Error::Quiesced) => Err(DmaBufNo::Rt(error)),
        Err(error) => {
            let why = format!("metal2vulkan-runtime refused {count} of {bytes} bytes: {error}");
            dma_bufs_refused(sel, 2, &why);
            Err(too_large)
        }
    }
}

/// rt's import of dma-bufs of the files behind the `len` bytes of whole pages at `at`, for `sel`,
/// that a later process can take again at its GPU address (the module's docs, "An address taken
/// again"), at the one `again` says where given: cut and padded at rt's `granule`, one or several,
/// each bound behind one buffer; the block, whose host address and capture the device keeps for it
/// ([`HostMappings`]) until rt frees it, and 0. Else why none was imported, or none that rt gives
/// a capture of, `release` dropped unrun.
#[cfg(target_os = "linux")]
fn dma_bufs_bound(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    (at, len): (NonNull<u8>, u64),
    release: Released,
    granule: u64,
    again: Option<ImportCapture>,
) -> Result<(rt::Block, u64), DmaBufNo> {
    #[cfg(test)]
    if HOST_MAKES_NO_DMA_BUF.get() {
        return Err(DmaBufNo::Refused);
    }
    let chunks = crate::os::dma_bufs_of_host(at, len, granule, Some(granule));
    let chunks = chunks.map_err(|_| DmaBufNo::Refused)?;
    let several = chunks.len() > 1;
    let (rt, mapped) = (device.rt(), device.known_blocks().mapped.clone());
    let id = Arc::new(OnceLock::new());
    let release = release(mapped.clone(), Arc::clone(&id));
    let imported = match (again, <[_; 1]>::try_from(chunks)) {
        (None, Ok([chunk])) => rt.import_dma_buf(chunk, len, Some(release)),
        (None, Err(chunks)) => rt.import_dma_bufs(chunks, len, Some(release)),
        (Some(again), chunks) => {
            let chunks = chunks.map_or_else(|chunks| chunks, Vec::from);
            let (capture, identity) = (super::again::of(&again), rt.replay_identity());
            rt.import_dma_bufs_replayed(chunks, capture, &identity, Some(release))
        }
    };
    let (block, _) = imported.map_err(DmaBufNo::Rt)?;
    let _ = id.set(block.id);
    let first = at.as_ptr().addr().to_u64();
    let again = super::again::capture_of(&block);
    mapped.live.lock().insert(
        block.id,
        Mapped {
            first,
            len,
            again,
            of_runs: false,
        },
    );
    if !several {
        let now = crate::os::OsClock::new().now_mono().as_nanos();
        mapped.merges.made(block.id, (first, len), now);
    }
    if several {
        crate::answer::count_measure(IMPORTS_DMA_BUFS);
        log::debug!(target: TARGET, "{sel}: {len} bytes imported as several dma-bufs");
    }
    Ok((block, 0))
}

/// Counts an import for `sel` whose pages one dma-buf does not hold, of which no several dma-bufs
/// were imported ([`IMPORTS_DMA_BUFS_REFUSED`]), for the reason numbered `said` (rt binds none
/// here, the host made none, rt refused them); the process's first of each logged, `why` in
/// words.
#[cfg(target_os = "linux")]
fn dma_bufs_refused(sel: &'static str, said: usize, why: &dyn std::fmt::Display) {
    crate::answer::count_kind(IMPORTS_DMA_BUFS_REFUSED);
    if !DMA_BUFS_REFUSED_SAID[said].swap(true, Ordering::Relaxed) {
        log::info!(
            target: TARGET,
            "{sel}: the pages of a no-copy buffer or heap, more than one dma-buf holds, were not \
             imported as several dma-bufs ({why}); each such import is counted from here \
             ({IMPORTS_DMA_BUFS_REFUSED}) and goes on as too large for one"
        );
    }
}

/// Whether the process logged its first import not made as several dma-bufs ([`dma_bufs`]), for
/// each reason: rt binds none here, the host made none, rt refused them.
#[cfg(target_os = "linux")]
static DMA_BUFS_REFUSED_SAID: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

/// Counts an import of `len` bytes for `sel` made as a dma-buf ([`dma_buf`]), for a make whose
/// imports are counted as `kind`; the process's first logged, with `why` the pages went so.
#[cfg(target_os = "linux")]
fn dma_buf_made(sel: &'static str, kind: &'static str, len: u64, why: &dyn std::fmt::Display) {
    crate::answer::count_measure(IMPORTS_DMA_BUF);
    imported_in_place(len);
    super::diag::import_path(kind, ImportPath::DmaBuf, len);
    if first_time!() {
        log::info!(
            target: TARGET,
            "{sel}: the pages of a no-copy buffer or heap were imported as a dma-buf of the \
             files behind them ({why}); each such import is counted from here \
             ({IMPORTS_DMA_BUF})"
        );
    }
}

/// Counts an import for `sel` whose pages rt refused both as a dma-buf, with `dma_buf`, and by
/// their pointer, with `pointer`, in either order ([`IMPORTS_DMA_BUF_AND_POINTER_REFUSED`]); the
/// process's first logged, naming both. Nothing where either is rt's quiescing.
#[cfg(target_os = "linux")]
fn both_refused(sel: &'static str, dma_buf: &rt::Error, pointer: &rt::Error) {
    if matches!(dma_buf, rt::Error::Quiesced) || matches!(pointer, rt::Error::Quiesced) {
        return;
    }
    counted!(
        info, IMPORTS_DMA_BUF_AND_POINTER_REFUSED, target: TARGET,
        "{sel}: metal2vulkan-runtime refused both a dma-buf of the pages of a no-copy buffer \
         or heap ({dma_buf}) and their pointer ({pointer}); each such import is counted from \
         here ({IMPORTS_DMA_BUF_AND_POINTER_REFUSED})"
    );
}

/// The import of `pages`, the `len` bytes of whole pages at their address, for `sel`, for a make
/// of `codes`, whose dma-buf was refused as `no`, rt's release of it running `then`: counted as
/// too large, with its runs, or as refused, and made as a copy ([`copied`]). `None` where rt
/// refuses the copy too, or `last` is rt's quiescing, counted as rt's last refusal of the pages,
/// `last`, or where rt was asked for nothing past the dma-buf (the pages left in a dma-buf's
/// mapping, [`UNMAPPED`]), as rt's limit, a gap of the platform's own.
#[cfg(target_os = "linux")]
fn refused(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (at, len): (NonNull<u8>, u64),
    then: &Then,
    no: &DmaBufNo,
    last: Option<&rt::Error>,
) -> Option<(rt::Block, u64)> {
    let kind = codes.made;
    match *no {
        DmaBufNo::TooLarge { path, bytes } => {
            crate::answer::count_kind(IMPORTS_TOO_LARGE);
            super::diag::import_path(kind, path, bytes);
        }
        DmaBufNo::Refused | DmaBufNo::Rt(_) => count_refused(kind, len),
    }
    let refuse = || match last {
        Some(error) => {
            rt_refused(sel, error);
        }
        None => {
            super::unbuilt::refused_as(sel, super::unbuilt::RtRefusal::Limit, &UNMAPPED);
        }
    };
    if matches!(last, Some(rt::Error::Quiesced)) {
        refuse();
        return None;
    }
    copied(
        device,
        sel,
        codes,
        (at, len),
        then,
        &no.why(),
        (Kind::Merges, None),
        |_| refuse(),
    )
}

/// [`import_pages`]'s import of `pages`, the `len` bytes of whole pages at their address, for
/// `sel`, for a make of `codes`, that rt took neither by their pointer nor as a dma-buf, `why` in
/// words, or whose GPU writes are dropped (`kind`, "Read-only memory"), at the GPU address `again`
/// says where given ("An address taken again"): as a copy (the module's
/// docs, "A copy at the refusal point"), whose pages the device keeps for the block
/// ([`KnownBlocks`]) until the copy goes, its release running `then`; counted
/// ([`IMPORTS_COPIED`]), the process's first with a line. The block, and the offset of the pages'
/// first byte in it. `None` where no copy is made or rt refuses its block, counted by `refuse`,
/// given why.
#[expect(
    clippy::too_many_arguments,
    reason = "the import's pages, make and release, and how the copy is made or refused"
)]
fn copied(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    (at, len): (NonNull<u8>, u64),
    then: &Then,
    why: &dyn std::fmt::Display,
    (kind, again): (Kind, Option<ImportCapture>),
    refuse: impl FnOnce(&super::copied::Uncopied),
) -> Option<(rt::Block, u64)> {
    let homes = device.known_blocks().homes.clone();
    let id = Arc::new(OnceLock::new());
    let release = released(
        codes,
        then,
        Some((homes.clone(), Arc::clone(&id))),
        (LivePath::Copy, len),
    );
    // SAFETY: the creators' `HostRange` contracts keep the bytes mapped until their deallocator
    // runs, which runs only from `then`, from the copy's release, as the copy goes, once nothing
    // syncs it; the pages they lie in are mapped readable, as `by_pointer`'s are, and writable
    // unless `kind` drops the GPU's writes, where nothing writes them.
    match unsafe { super::copied::import(device.rt(), (at, len), (kind, again), release) } {
        Ok(block) => {
            let _ = id.set(block.id);
            let first = at.as_ptr().addr().to_u64();
            let again = None;
            (homes.live.lock()).insert(
                block.id,
                Mapped {
                    first,
                    len,
                    again,
                    of_runs: false,
                },
            );
            super::diag::copy_made(block.id);
            counted!(
                info, IMPORTS_COPIED, target: TARGET,
                "{sel}: the pages of a no-copy buffer or heap were imported as a copy ({why}), \
                 synced at each commit and completion that uses them; each such import is counted \
                 from here ({IMPORTS_COPIED})"
            );
            Some((block, 0))
        }
        Err(uncopied) => {
            if first_time!() {
                log::warn!(
                    target: TARGET,
                    "{sel}: the pages of a no-copy buffer or heap were imported neither by their \
                     pointer nor as a dma-buf ({why}), nor as a copy ({uncopied}): refused"
                );
            }
            refuse(&uncopied);
            None
        }
    }
}

/// Counts the refusal of a copy of read-only pages for `sel` ([`import_pages`]), `uncopied` why:
/// rt's refusal of its block, or the host's memory or rt's mapping of the block, a limit.
fn refused_uncopied(sel: &'static str, uncopied: &super::copied::Uncopied) {
    match uncopied {
        super::copied::Uncopied::Rt(error) => {
            rt_refused(sel, error);
        }
        super::copied::Uncopied::NoMemory | super::copied::Uncopied::Unmapped => {
            super::unbuilt::refused_as(sel, super::unbuilt::RtRefusal::Limit, uncopied);
        }
    }
}

/// Counts rt's refusal `error` of an import of `len` bytes for `sel`, for a make whose imports are
/// counted as `kind` ([`IMPORTS_REFUSED`]). `None`.
fn import_refused<T>(
    sel: &'static str,
    kind: &'static str,
    len: u64,
    error: &rt::Error,
) -> Option<T> {
    count_refused(kind, len);
    rt_refused(sel, error);
    None
}

/// Counts an import of `len` bytes, for a make whose imports are counted as `kind`, that neither
/// the pages' pointer nor a dma-buf of theirs took ([`IMPORTS_REFUSED`]).
fn count_refused(kind: &'static str, len: u64) {
    crate::answer::count_kind(IMPORTS_REFUSED);
    super::diag::import_path(kind, ImportPath::Refused, len);
}

#[cfg(test)]
thread_local! {
    /// Whether this thread's imports find their pointer refused, with nothing asked of rt, as
    /// RADV refuses a memfd's pages at the import (the tests').
    static POINTER_REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, target_os = "linux"))]
thread_local! {
    /// Whether this thread's imports find the host making no dma-buf of their pages (the tests').
    static HOST_MAKES_NO_DMA_BUF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether this thread's imports find rt refusing the dma-buf the host made of their pages,
    /// with nothing asked of rt (the tests').
    static DMA_BUF_REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the GPU takes the page of the host's memory at `at` by its pointer, mapped readable and
/// writable: asked by an import of it, let go of at once. On Linux a driver may refuse the pages of
/// one kind of mapping, as RADV does a memfd's (the module's docs, "Dma-bufs of the pages"), whose
/// imports are of dma-bufs then, over which a make in place copies nothing out and back
/// (reims-vgpu's `decode::surface_cache::shapes`, "The hold").
/// Any refusal is a no. `then` runs once rt freed the import, and drops where it made none.
///
/// # Safety
/// The page is mapped, readable and writable, until `then` runs or drops.
#[cfg(target_os = "linux")]
pub unsafe fn takes_pointer(
    device: &RtObj<RtDevice>,
    at: HostPtr,
    then: NoCopyDeallocator,
) -> bool {
    let page = device.facts().page_size.max(1);
    let first = at.addr().to_u64();
    let start = HostPtr::from_addr((first - first % page).to_usize());
    let Some(start) = NonNull::new(start.as_ptr::<u8>()) else {
        return false;
    };
    let made = match pointer_refused() {
        Some(error) => Err(error),
        // SAFETY: the caller's contract; nothing is made over the import, which goes below.
        None => unsafe { (device.rt()).import_host_memory(start, page, Some(then)) },
    };
    match made {
        Ok((block, _)) => {
            let _ = device.rt().release_block(block);
            true
        }
        Err(_) => false,
    }
}

/// The tests' refusal of the thread's pointers (`POINTER_REFUSED`), RADV's to a memfd's pages;
/// never outside the tests.
fn pointer_refused() -> Option<rt::Error> {
    #[cfg(test)]
    if POINTER_REFUSED.get() {
        return Some(rt::Error::Vulkan {
            call: "vkAllocateMemory",
            result: ash::vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
        });
    }
    None
}

/// Imports non-contiguous host RAM runs `runs` (`length` bytes total) directly into a Shared
/// suballocator copy block (`super::copied::import_runs`) without remapping host virtual memory,
/// and records the copy's own contiguous host pointer in `KnownBlocks::homes` for `length` bytes.
fn try_copy_runs(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    codes: crate::answer::MadeCodes,
    runs: &[(NonNull<u8>, u64)],
    length: u64,
    then: &Then,
    (kind, again): (Kind, Option<ImportCapture>),
) -> Option<(rt::Block, HostPtr)> {
    let homes = device.known_blocks().homes.clone();
    let id = Arc::new(OnceLock::new());
    let release = released(
        codes,
        then,
        Some((homes.clone(), Arc::clone(&id))),
        (LivePath::Copy, length),
    );
    // SAFETY: the caller guarantees every run in `runs` stays mapped until `then` runs (held by
    // `SurfaceView`'s guest RAM lease), readable, and writable unless `kind` drops GPU writes.
    match unsafe { super::copied::import_runs(device.rt(), runs, length, (kind, again), release) } {
        Ok(block) => {
            let copy = block.contents?;
            let _ = id.set(block.id);
            let first = copy.as_ptr().addr().to_u64();
            (homes.live.lock()).insert(
                block.id,
                Mapped {
                    first,
                    len: length,
                    again: None,
                    of_runs: true,
                },
            );
            super::diag::copy_made(block.id);
            crate::answer::count_measure(IMPORTS_COPIED);
            crate::answer::count_measure(IMPORTS_SCATTERED);
            Some((block, HostPtr::from_ptr(copy.as_ptr())))
        }
        Err(uncopied) => {
            log::debug!(
                target: TARGET,
                "{sel}: direct scattered copy of {length} bytes ({} runs) failed: {uncopied}",
                runs.len()
            );
            None
        }
    }
}

/// rt's direct zero-remap import of host guest-RAM runs `runs` (`length` bytes total) as a known
/// Shared copy block (`super::copied::import_runs`), without remapping them into a contiguous host
/// virtual address range. Returns `(block, copy_ptr, gpu_address)` where `copy_ptr` is the
/// contiguous Shared block host address keyed in [`KnownBlocks`] for pinned `BUFFER_OVER_PAGES`
/// buffers over the view; `None` if validation fails, a suspend/resume replay requires an in-place
/// import, or rt refuses the copy block (so the caller falls back to mapped [`import_known`]).
///
/// # Safety
///
/// Every `(ptr, run_len)` in `runs` is non-null, `CHUNK`-aligned (`run_len > 0` and a multiple of
/// 4 KiB, `ptr` 8-byte aligned), their lengths sum to `length`, and every byte remains mapped
/// readable until `then` runs (and writable unless `access` is read-only).
pub unsafe fn import_known_runs(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    runs: &[(HostPtr, u64)],
    length: u64,
    access: PagesAccess,
    then: impl FnOnce() + Send + 'static,
) -> Option<(rt::Block, HostPtr, u64)> {
    let chunk = super::copied::CHUNK.to_u64();
    if runs.is_empty() || length == 0 || !length.is_multiple_of(chunk) {
        return None;
    }
    // Peek before consuming: if a resumed VM requires an in-place dma-buf import at its saved
    // address, leave the capture intact and let the caller fall back to mapped `import_known`.
    if made_again::import_asked().is_some_and(|again| again.imported) {
        return None;
    }
    let mut ptrs = Vec::with_capacity(runs.len());
    let mut total = 0_u64;
    for &(ptr, run_len) in runs {
        let nn = NonNull::new(ptr.as_ptr::<u8>())?;
        if run_len == 0 || !run_len.is_multiple_of(chunk) || !ptr.addr().is_multiple_of(8) {
            return None;
        }
        total = total.checked_add(run_len)?;
        ptrs.push((nn, run_len));
    }
    if total != length {
        return None;
    }
    let codes = crate::answer::making().unwrap_or(IMPORTS_UNNAMED);
    let again = made_again::take_import();
    let noted: Arc<OnceLock<rt::BlockId>> = Arc::new(OnceLock::new());
    let then: Then = {
        let noted = Arc::clone(&noted);
        Arc::new(Mutex::new(Some(Box::new(move || {
            if let Some(&block) = noted.get() {
                super::diag::import_released(block);
            }
            then();
        }))))
    };
    let (block, copy_ptr) = try_copy_runs(
        device,
        sel,
        codes,
        &ptrs,
        length,
        &then,
        (Kind::of(access), again),
    )?;
    if access.read_only() {
        crate::answer::count_measure(IMPORTS_READ_ONLY);
    }
    let (block, offset) = made_import(sel, codes, (block, 0), 0, &noted);
    let _fresh = super::copied::Fresh(block.id);
    let Some(at) = device.known_blocks().know(block.clone()) else {
        unaddressed(sel, block.id);
        return None;
    };
    Some((block, copy_ptr, at.saturating_add(offset)))
}

/// rt's import of the host's pages that hold the `length` bytes at `first`, as a no-copy buffer's
/// is made and counted ([`import_pages`]), as a copy that drops the GPU's writes where `access` is
/// read-only (the module's docs, "Read-only memory"), read once where the pages never change
/// (`PagesAccess::Unchanging`), known to `device` from now (`KnownBlocks::know`): the
/// block, the bytes' offset in it and their GPU address, the block's plus the offset. A no-copy
/// buffer over the bytes pinned at that address is then that range of the block ("A pinned
/// address"), with no import of its own. The caller forgets the block (`KnownBlocks::forget`) as
/// the last such buffer goes; rt frees the import once no buffer over it and no command buffer
/// that used it lives, then runs `then`; a copy's release runs it as the copy goes, which the
/// known block holds until forgotten (the module's docs, "A copy at the refusal point"). `None`
/// where Metal or rt refuses it, counted, `then` dropped unrun; and where rt states no GPU
/// address of the import, which it states for every import ([`unaddressed`]): the import is then
/// not known, and rt runs `then` as it frees it.
pub fn import_known(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    first: HostPtr,
    length: u64,
    access: PagesAccess,
    then: impl FnOnce() + Send + 'static,
) -> Option<(rt::Block, u64, u64)> {
    let (block, offset) = import_pages(device, sel, first, length, access, then)?;
    let _fresh = super::copied::Fresh(block.id);
    let Some(at) = device.known_blocks().know(block.clone()) else {
        unaddressed(sel, block.id);
        return None;
    };
    Some((block, offset, at.saturating_add(offset)))
}

/// The imports of the host's memory live now.
static LIVE_IMPORTS: AtomicU64 = AtomicU64::new(0);

/// The most imports of the host's memory live at once.
static MOST_IMPORTS: Most = Most::new(IMPORTS_LIVE_MOST_CODE);

/// The longest import of the host's pages as they are, in KiB.
static MOST_KIB: Most = Most::new(IMPORTS_MOST_KIB);

/// Counts the `len` bytes of whole pages of an import made that is no copy ([`IMPORTS_KIB`],
/// [`IMPORTS_MOST_KIB`]); its release counts them freed ([`released`]).
fn imported_in_place(len: u64) {
    crate::answer::count_measure_by(IMPORTS_KIB, len >> 10);
    MOST_KIB.told(len >> 10);
}

/// Counts an import made ([`IMPORTS_CODE`]), one more live, and a new most as
/// [`IMPORTS_LIVE_MOST_CODE`]'s rise to it.
fn imports_rise() {
    crate::answer::count_measure(IMPORTS_CODE);
    MOST_IMPORTS.told(LIVE_IMPORTS.fetch_add(1, Ordering::Relaxed) + 1);
}

/// Counts a buffer or heap pinned at `pin` and made at rt's address ([`UNPINNED_CODE`]); the
/// process's first writes its line.
pub(super) fn unpinned(sel: &'static str, pin: u64) {
    counted!(
        warn, UNPINNED_CODE, target: TARGET,
        "{sel}: the guest pinned it at {pin:#x}, in no block the device knows that it names, \
         so it lies at metal2vulkan-runtime's address, which the guest's pointers to it do not \
         hold ({UNPINNED_CODE}), counted from here"
    );
}

/// Counts a no-copy buffer or a heap of option bit 24 ([`READ_ONLY_CODE`]); the process's first
/// writes its line.
pub(super) fn read_only(sel: &'static str) {
    counted!(
        warn, READ_ONLY_CODE, target: TARGET,
        "{sel}: option bit 24 (read-only) is taken and answered without, and the GPU's \
         writes reach a no-copy buffer's bytes in a known block, as the x86 Macs' GPUs write \
         them, where the M3 Max drops a kernel's and a blit's writes and faults a render \
         pass's store ({READ_ONLY_CODE}), counted from here"
    );
}

impl RtBuffer {
    /// The host address of its first byte, as `contents` answers it: NULL for a Private buffer,
    /// as Metal's, and for a deferred one whose memory is not made; a buffer in a dma-buf's block
    /// answers the host's mapping of its pages, and one in a copy's block the pages it copies
    /// (`KnownBlocks::contents_of`).
    pub(crate) fn host_contents(&self) -> HostPtr {
        // A deferred buffer, Private, whose memory is not made: none to answer.
        let Some(made) = self.rt.get() else {
            return HostPtr::NULL;
        };
        let known = self.device.known_blocks();
        let home = known.home_of(made.block());
        if let Some(at) = home.and_then(|first| first.checked_add(made.offset())) {
            return HostPtr::from_addr(at.to_usize());
        }
        if let Some(at) = made.contents() {
            return HostPtr::from_ptr(at.as_ptr());
        }
        let mapped = known.mapped.of(made.block());
        match mapped.and_then(|first| first.checked_add(made.offset())) {
            Some(at) => HostPtr::from_addr(at.to_usize()),
            None => HostPtr::NULL,
        }
    }

    /// Whether the GPU's work writes a copy of it apart from the CPU's: a `Managed` buffer of a
    /// device without unified memory, which rt gives a device copy.
    pub(crate) fn gpu_copy_apart(&self) -> bool {
        apart(&self.device, self.options)
    }

    /// Its length, as `length` answers it: a deferred buffer's own, whose memory is not made.
    pub(crate) fn byte_length(&self) -> u64 {
        match (self.rt.get(), &self.deferred) {
            (Some(made), _) => made.length(),
            (None, Some(deferred)) => deferred.length,
            (None, None) => 0,
        }
    }
}

/// Whether rt makes a texture of `desc`'s shape over a buffer (rt's `Buffer::new_texture`): a
/// texture buffer, or a 2D texture of one level, sample and slice. rt refuses any other shape
/// there as its gap (`Gap::TextureOverBuffer`). A descriptor rt's has no value of answers yes, so
/// that its make refuses it as Metal's, counted, as before ([`rt_texture_descriptor`]).
fn over_buffer_shape(desc: &TextureDesc) -> bool {
    let Ok(d) = rt_texture_descriptor(desc) else {
        return true;
    };
    let one = d.mipmap_level_count == 1 && d.sample_count == 1 && d.array_length == 1;
    match d.texture_type {
        rt::TextureType::TextureBuffer => true,
        rt::TextureType::Type2D => one,
        _ => false,
    }
}

/// The bytes of a buffer of `length` bytes that a texture of `desc` over it from `offset`, rows
/// `bytes_per_row` apart, lies over: its image, each slice of a 2D array's a 128-byte multiple
/// apart, a texture buffer's from its offset's 16-byte boundary, as the Vulkan platform reads one.
/// For the recorder, which writes them as the buffer's.
fn texel_bytes(desc: &TextureDesc, offset: u64, bytes_per_row: u64, length: u64) -> Range<u64> {
    /// `MTLTextureType2DArray`.
    const TYPE_2D_ARRAY: u64 = 3;
    /// `MTLTextureTypeTextureBuffer`.
    const TYPE_TEXTURE_BUFFER: u64 = 9;
    let image = bytes_per_row.saturating_mul(desc.height.max(1));
    let (slices, pitch) = match desc.texture_type {
        TYPE_2D_ARRAY => (
            desc.array_length.max(1),
            image.checked_next_multiple_of(128).unwrap_or(u64::MAX),
        ),
        _ => (1, image),
    };
    let start = match desc.texture_type {
        TYPE_TEXTURE_BUFFER => offset - offset % 16,
        _ => offset,
    };
    let span = (pitch.saturating_mul(slices - 1)).saturating_add(image);
    start.min(length)..offset.saturating_add(span).min(length)
}

/// The name a texture not made in place counts its why under, of rt's cause `cause`
/// (`OverCause`): rt's own counts' name for it (`rt-over-copies-<why>`, `super::device`'s
/// `over_copy_counts`). A plane layout's is one name whichever check found it (rt's
/// `PlaneLayoutCause`), as rt's counts are one.
fn over_cause_why(cause: rt::OverCause) -> &'static str {
    (OVER_ROWS.iter())
        .find(|row| row.cause.index() == cause.index())
        .map_or("other-cause", |row| row.why)
}

/// What a make of a texture in place over host memory's import on a device of one memory runs
/// around the span in which it copies the bytes under the texture out and back (rt's
/// `RestoreFence`): `before` once the make has waited for the GPU work submitted before it, whose
/// refusal makes nothing in place (and runs no `after`); `after` once the bytes are back, on every
/// exit of the make once `before` agreed; both on the make's own thread.
pub use rt::RestoreFence;

/// The whys ([`over_cause_why`]) of rt's causes of a texture over a buffer that is not in place
/// which come from the device's queries of the descriptor alone (pixel format, usage and size) and
/// the kind of memory the buffer's bytes lie in: each holds for every buffer of that kind at every
/// place, so a caller may keep it per descriptor and kind of memory and import no further buffer
/// to ask (rt's `Buffer::texture_copy_cause`). Its pitch cause holds for every buffer of the kind
/// at every place too, at the pitch it was asked of, but over a dma-buf ([`holds_at_its_pitch`]).
/// Its other causes (spilled, alignment, render-reach, image-memory, plane-layout) depend on the
/// buffer and its place, and allocations on the device's allocations and textures' own imports of
/// dma-bufs live when it is asked, and on the process's spare fds.
const KIND_ONLY_WHYS: [&str; 7] = [
    "host-memory",
    "dma-buf",
    "dma-bufs",
    "dedicated",
    "linear",
    "linear-features",
    "view-storage",
];

/// The why ([`over_cause_why`]) of rt's cause of a texture whose rows lie at another pitch than
/// those of the device's linear image of its descriptor (rt's `OverCause::Pitch`).
const PITCH_WHY: &str = "pitch";

/// Whether `why`, a refusal of a texture in place over a buffer
/// ([`RtObj::<RtBuffer>::new_texture_in_place_for_views`]), holds for every texture of the same
/// descriptor and pitch over any buffer of the same kind of memory, at any place, and tells
/// nothing of another pitch: rt compares the pitch asked with the row pitch the device gives its
/// linear image of the descriptor, before it reads the buffer's place or length. Where the device
/// lays the image at another pitch without a usage rt adds of its own than with it, another place
/// could still take it: such a texture is then copied where it need not be, never misread.
///
/// Over a dma-buf it does not hold so: rt then asks for an image of the rows' own place and pitch,
/// so its answer depends on those, on the dma-buf's length and on the imports and fds live when it
/// is asked. No such answer is kept, as the platform names no kind of memory where the host's
/// pages may be imported as dma-bufs ([`pages_memory_kind`], [`RtObj::<RtBuffer>::kept_memory`]).
pub fn holds_at_its_pitch(why: &str) -> bool {
    why == PITCH_WHY
}

/// The kind of memory every import of the host's pages lies in where rt takes it, known before
/// the import ([`import_pages`]): off Linux, the pages' pointer (rt's `import_host_memory`), named
/// `host-memory`, as an in-place refusal's kind is ([`RtObj::<RtBuffer>::kept_memory`]).
/// `None` on Linux, where each import's way is chosen at it: a dma-buf, several, or the pointer
/// ("Dma-bufs of the pages"). A pointer rt refuses is imported as a copy, a block of rt's own,
/// whose kind is `own`.
pub fn pages_memory_kind() -> Option<&'static str> {
    (!cfg!(target_os = "linux")).then_some("host-memory")
}

impl RtObj<RtBuffer> {
    /// `range` of the buffer changed, and with `only` no other byte: `didModifyRange:`
    /// ([`Buffer::did_modify_range`]) and [`Buffer::did_modify_range_only`].
    fn modified(&self, range: NsRange, only: bool) {
        let recorded_call = crate::recorder::rec_call!("didModifyRange:", self, range);
        if self.storage_mode() == MANAGED {
            // The bytes rt's copy may read: the range, or the whole buffer.
            let read = match self.rt().modified_range(range.location, range.length) {
                Ok(named) if !only => named.range(),
                _ => (range.location, range.length),
            };
            let read = NsRange::new(read.0, read.1);
            crate::recorder::before_modify(&recorded_call, self, &read);
            // Over a copy, those bytes are copied in before rt is told, and pending once it was:
            // rt fills its device copy from the copy at the first commit, on any queue, of a
            // command buffer whose encoders name the buffer, which syncs them again
            // (`super::copied`'s docs, "Named to a device copy").
            let named = read.location..read.location.saturating_add(read.length);
            let named = named.start.min(self.byte_length())..named.end.min(self.byte_length());
            if let Some(copied) = &self.copied
                && self.gpu_copy_apart()
            {
                super::copied::modified(copied, self.rt().offset(), named.clone());
            }
            let told = match only {
                true => self
                    .rt()
                    .did_modify_range_only(range.location, range.length),
                false => self.rt().did_modify_range(range.location, range.length),
            };
            match told {
                Ok(()) => {
                    if let Some(pending) = &self.pending {
                        pending.name(named);
                    }
                }
                Err(error) => {
                    rt_refused("didModifyRange:", &error);
                }
            }
        } else {
            crate::recorder::before_modify(&recorded_call, self, &range);
        }
        crate::recorder::rec_done!(recorded_call, ());
    }
}

impl RtObj<RtDevice> {
    /// Why an image of `desc` in place over a buffer over the import of `length` bytes of the
    /// host's pages, from the first byte of one, its texels from `offset` and its rows
    /// `bytes_per_row` apart, would be refused, asked before that import (rt's
    /// `Device::texture_copy_cause` of a planned buffer, which makes no texture and imports
    /// nothing): the why [`RtObj::<RtBuffer>::new_texture_in_place_for_views`] would refuse it
    /// for over the import, and the kind of memory that holds for, as
    /// [`RtObj::<RtBuffer>::kept_memory`] answers it. `None` where it would be made, and where
    /// the kind of memory is chosen at each import ([`pages_memory_kind`]).
    pub fn texture_over_pages_refused(
        &self,
        length: u64,
        desc: &TextureDesc,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<(&'static str, Option<&'static str>)> {
        let memory = pages_memory_kind()?;
        let Ok(d) = rt_texture_descriptor(desc) else {
            return Some(("descriptor", None));
        };
        let len = length.checked_next_multiple_of(self.facts().page_size.max(1))?;
        let planned = rt::PlannedBuffer {
            memory: rt::PlannedMemory::HostMemory { len },
            offset: 0,
            length,
        };
        match (self.rt()).texture_copy_cause(planned, &d, offset, bytes_per_row) {
            Ok(cause) => {
                let why = over_cause_why(cause?);
                Some((why, keepable(why).then_some(memory)))
            }
            Err(error) => {
                rt_refused("newTextureWithDescriptor:offset:bytesPerRow:", &error);
                Some(("refused", None))
            }
        }
    }
}

/// Whether `why`, a refusal of a texture in place, may be kept for the kind of memory of its
/// buffer: for every texture of the descriptor ([`KIND_ONLY_WHYS`]), or for each at its pitch
/// ([`holds_at_its_pitch`]).
fn keepable(why: &str) -> bool {
    KIND_ONLY_WHYS.contains(&why) || holds_at_its_pitch(why)
}

impl RtObj<RtBuffer> {
    /// The kind of memory this buffer's bytes lie in, as [`pages_memory_kind`] names it, where
    /// `why`, its refusal of a texture in place ([`Self::new_texture_in_place_for_views`]), is one
    /// of rt's causes that hold for every buffer of that kind ([`KIND_ONLY_WHYS`]), or for every
    /// one at the texture's pitch ([`holds_at_its_pitch`]), so that it may be kept: `own` in a
    /// copy of the host's pages, a block of rt's own (`super::copied`), else the pages' pointer's
    /// kind where the platform imports every one so. `None` for any other why, where the kind is
    /// chosen at each import (Linux), or where rt holds no buffer yet.
    pub fn kept_memory(&self, why: &'static str) -> Option<&'static str> {
        if !keepable(why) {
            return None;
        }
        let pointer = pages_memory_kind()?;
        let made = self.rt.get()?;
        Some(match super::copied::of(made.block()) {
            Some(_) => "own",
            None => pointer,
        })
    }

    /// The texture `sel` makes of `descriptor` over the buffer's bytes from `offset`, rows
    /// `bytes_per_row` apart (`super::texture::make_over`), which keeps what bytes of the buffer
    /// it lies over (`RtTexture::over`), and its diagnostics where it lies in the buffer
    /// (`super::diag::Made::in_buffer`).
    pub(super) fn texture(
        &self,
        by: Owner<'_, RtPlatform>,
        sel: &'static str,
        descriptor: &RtObj<TextureFields>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<RtObj<RtTexture>> {
        let rows = (offset, bytes_per_row);
        self.texture_taking(by, sel, descriptor, rows, texture::STORAGE_BITS)
    }

    /// [`Self::texture`]'s, from `offset`, rows `bytes_per_row` apart, answering the buffer's
    /// resource options' bits `taken` (its storage mode; a heap buffer's, its heap's modes,
    /// `super::heap`), the descriptor's otherwise.
    pub(super) fn texture_taking(
        &self,
        by: Owner<'_, RtPlatform>,
        sel: &'static str,
        descriptor: &RtObj<TextureFields>,
        (offset, bytes_per_row): (u64, u64),
        taken: u64,
    ) -> Option<RtObj<RtTexture>> {
        let over = |made: &rt::Buffer, d: &rt::TextureDescriptor, index: Option<u32>| {
            // Over an import of the guest's pages by their pointer, on a GPU that shares the CPU's
            // memory, rt's make in place writes the texture's bytes back as it found them: the
            // guest is held meanwhile. Over any other memory nothing is.
            if self.device.rt().has_unified_memory() {
                let mut fence = crate::guest_hold::HoldFence::default();
                let rows = (offset, bytes_per_row);
                match made.new_texture_in_place_fenced(d, index, rows.0, rows.1, &mut fence) {
                    Err(rt::Error::Refused(rt::Refusal::TextureNotInPlace { .. })) => {}
                    answer => return answer,
                }
            }
            made.new_texture(d, index, offset, bytes_per_row)
        };
        self.texture_made(by, sel, descriptor, (offset, bytes_per_row), taken, over)
    }

    /// rt's texture of a two-plane YCbCr format over plane 0 of the surface the buffer stands
    /// for, as [`Self::texture`] makes one: its luma plane from `planes[0]`'s offset, rows its
    /// bytes per row apart, its chroma plane from `planes[1]`'s, read by the surface's range and
    /// matrix `conversion` (rt's `Buffer::new_ycbcr_texture`). Of `RGB10A8_2P_XR10`, its colour
    /// words from `planes[0]` and its alpha bytes from `planes[1]`, `conversion` unread
    /// ([`ycbcr_conversion`]). It lies over the first plane's bytes ([`Self::lies_under`]),
    /// noted as over both planes (`RtTexture::set_two_plane`), so a command buffer's use of it
    /// syncs every byte of the buffer in a copy (`super::copied`). Nil where rt refuses it,
    /// counted under rt's kind.
    fn ycbcr_texture(
        &self,
        by: Owner<'_, RtPlatform>,
        sel: &'static str,
        descriptor: &RtObj<TextureFields>,
        planes: [(u64, u64); 2],
        conversion: (rt::YCbCrRange, rt::YCbCrMatrix),
    ) -> Option<RtObj<RtTexture>> {
        let over = |made: &rt::Buffer, d: &rt::TextureDescriptor, index: Option<u32>| {
            made.new_ycbcr_texture(d, index, planes, conversion)
        };
        let texture =
            self.texture_made(by, sel, descriptor, planes[0], texture::STORAGE_BITS, over);
        if let Some(tex) = &texture {
            tex.set_two_plane();
        }
        texture
    }

    /// The texture `over` makes of the buffer's rt buffer, rt's descriptor and its index, lying
    /// from `offset`, rows `bytes_per_row` apart, as [`Self::texture_taking`] says.
    fn texture_made(
        &self,
        by: Owner<'_, RtPlatform>,
        sel: &'static str,
        descriptor: &RtObj<TextureFields>,
        (offset, bytes_per_row): (u64, u64),
        taken: u64,
        over: impl FnOnce(
            &rt::Buffer,
            &rt::TextureDescriptor,
            Option<u32>,
        ) -> Result<rt::Texture, rt::Error>,
    ) -> Option<RtObj<RtTexture>> {
        // A deferred buffer's memory first: nil where rt refuses it, counted.
        let made = self.made(Some(MemoryFor::Texture))?;
        let program = self.device.rt_for(by);
        let over = |d: &rt::TextureDescriptor, index: Option<u32>| {
            over(&made.in_program(program)?, d, index)
        };
        let held = (self.options, taken);
        let in_buffer = InBuffer {
            bytes_per_row,
            offset,
            buffer_length: self.byte_length(),
        };
        let diag = |shape: &Shape| Made::over_buffer(made, shape, in_buffer);
        let (desc, copied) = (descriptor.desc(), self.copied.as_ref());
        let texture = texture::make_over(&self.device, sel, &desc, held, over, diag, copied);
        self.lies_under(texture.as_ref(), &desc, offset, bytes_per_row);
        texture
    }

    /// rt's texture of `desc` over the buffer's bytes from `offset`, rows `bytes_per_row` apart,
    /// in place alone, an image for views with no index of its own (rt's
    /// `Buffer::new_texture_in_place` with none, reached through its views alone): the image under
    /// the guest's textures over an IOSurface shape in place over its pages (reims-vgpu's
    /// `surface_cache::shapes`, "In place"). Over host memory's import on a device of one memory,
    /// rt's make moves the image home in a submission of its own and returns once it completed,
    /// so the bytes the host wrote before the make and after its return are kept. Refused, with
    /// no texture made and no copy counted, where rt would make the counted copy, its why the
    /// copies' cause ([`over_cause_why`]); refused as "recording" while the process records,
    /// whose stream holds no such make, and as "refused" where rt refuses it otherwise, counted
    /// as rt's refusals are. Refused as "copied", with nothing asked of rt, where the buffer lies
    /// in a copy of the host's pages (the module's docs, "A copy at the refusal point"): a command
    /// buffer syncs a copy with its pages only through the objects it uses that name the copy
    /// from their make (`super::copied`'s `Used`), and a view a retarget moves onto the image
    /// from another (`super::texture`'s docs, "Retargets") names what it was made over, so the
    /// pages would miss the GPU's writes through such a view, and the view the CPU's writes to
    /// the pages. Shaders reach it through its views alone, each at the guest's index: it is
    /// never bound to a slot itself, as no guest texture is the image, only its views. A make
    /// that copies the bytes under it out and back runs `fence` around that span
    /// ([`RestoreFence`]), and is refused with the fence's why where `before` refuses.
    pub fn new_texture_in_place_for_views(
        &self,
        desc: &TextureDesc,
        offset: u64,
        bytes_per_row: u64,
        fence: &mut dyn RestoreFence,
    ) -> Result<RtObj<RtTexture>, &'static str> {
        if crate::recorder::on() {
            return Err("recording");
        }
        if self.copied.is_some() {
            return Err("copied");
        }
        let sel = "newTextureWithDescriptor:offset:bytesPerRow:";
        let d = rt_texture_descriptor(desc).map_err(|_| "descriptor")?;
        let made = self.made(Some(MemoryFor::Texture)).ok_or("memory")?;
        let answer = (made.in_program(self.device.rt_host())).and_then(|made| {
            made.new_texture_in_place_fenced(&d, None, offset, bytes_per_row, fence)
        });
        if let Err(rt::Error::Refused(rt::Refusal::RestoreFenceRefused { reason })) = &answer {
            return Err(*reason);
        }
        if let Err(rt::Error::Refused(rt::Refusal::TextureNotInPlace { cause })) = &answer {
            return Err(over_cause_why(*cause));
        }
        let options = desc.resource_options.unwrap_or(0);
        let options = (options & !texture::STORAGE_BITS) | (self.options & texture::STORAGE_BITS);
        let texture = texture::in_place_for_views(&self.device, sel, desc, options, answer)
            .ok_or("refused")?;
        self.lies_under(Some(&texture), desc, offset, bytes_per_row);
        Ok(texture)
    }

    /// Notes that `texture`, where made, of `desc` from `offset`, rows `bytes_per_row` apart,
    /// lies over this buffer's bytes ([`texel_bytes`]).
    fn lies_under(
        &self,
        texture: Option<&RtObj<RtTexture>>,
        desc: &TextureDesc,
        offset: u64,
        bytes_per_row: u64,
    ) {
        if let Some(texture) = texture {
            let bytes = texel_bytes(desc, offset, bytes_per_row, self.byte_length());
            texture.set_over(RtObj::downgrade(self), bytes);
        }
    }
}

/// Whether rt's refusal `error` of a tiled texture of `d` for `sel` is one the platform makes by
/// its own take (`super::tiled`): where `d` has more than one level and the refusal is
/// `Gap::TextureOverBuffer` or `Gap::MipmapFilter`, counted as [`TILED_LEVELS_GAP_CODE`], the
/// process's first such logging the format, its kind ([`tiled_levels_gap_kind`]) and the gap.
/// Any other refusal is rt's kind's alone, the make nil.
fn tiled_levels_gap(sel: &'static str, d: &rt::TextureDescriptor, error: &rt::Error) -> bool {
    let gap = match error {
        rt::Error::Unsupported(rt::Gap::TextureOverBuffer { .. }) => "TextureOverBuffer",
        rt::Error::Unsupported(rt::Gap::MipmapFilter { .. }) => "MipmapFilter",
        _ => return false,
    };
    if d.mipmap_level_count <= 1 {
        return false;
    }
    counted!(
        warn,
        TILED_LEVELS_GAP_CODE,
        "{sel}: a tiled texture of {} levels of {:?}, a {} format, {}x{}: level 0 alone, by \
         the platform's own take, as the runtime makes no such levels (Gap::{gap}), where \
         the x86 Macs make them ({TILED_LEVELS_GAP_CODE}), counted from here",
        d.mipmap_level_count,
        d.pixel_format,
        tiled_levels_gap_kind(d.pixel_format),
        d.width,
        d.height,
    );
    true
}

/// Whether rt's tiled texture of `d` makes its levels past the first as no answer of Metal's makes
/// for every GPU, under rt's static note of them (`Buffer::TILED_LEVELS_NOTE`, counted under its
/// code by `super::precision`): of more than one level, of an integer format, each of whose texels
/// rt picks from the 2x2 above it, or of `RGB9E5Float`, whose levels rt clears to zero, as rt
/// decides by the pixel format alone (the module's docs, "Tiled textures").
fn gpu_defined_levels(d: &rt::TextureDescriptor) -> bool {
    use metal2vulkan::metal::format;
    use metal2vulkan::pipeline::SampledType;
    let integer = matches!(
        format::sampled_type(d.pixel_format),
        Some(SampledType::Uint | SampledType::Sint | SampledType::Uint64)
    );
    d.mipmap_level_count > 1 && (integer || d.pixel_format == rt::PixelFormat::RGB9E5Float)
}

/// The kind of `format` a tiled texture of more levels is made of level 0 alone of
/// ([`tiled_levels_gap`]): `integer`, or `unfilterable` for any other (one the device's blits do
/// not filter, or held through a conversion that is not linear). A block-compressed, depth or
/// stencil format is Metal's refusal before any gap ([`tiled_refused_code`]).
fn tiled_levels_gap_kind(format: rt::PixelFormat) -> &'static str {
    use metal2vulkan::metal::format;
    use metal2vulkan::pipeline::SampledType;
    match format::sampled_type(format) {
        Some(SampledType::Uint | SampledType::Sint | SampledType::Uint64) => "integer",
        _ => "unfilterable",
    }
}

/// The code a tiled texture of `format` counts under as one Metal makes no texture over a buffer
/// of, by rt's rule for its `Refusal::BufferTextureFormat`, which reads the format alone: of a
/// format of a block extent [`TILED_REFUSED_COMPRESSED_CODE`]; else of one with a depth aspect,
/// one with a stencil aspect too among them, [`TILED_REFUSED_DEPTH_CODE`]; else of one with a
/// stencil aspect [`TILED_REFUSED_STENCIL_CODE`]. `None` for any other format.
pub(super) fn tiled_refused_code(format: rt::PixelFormat) -> Option<&'static str> {
    use metal2vulkan::metal::format;
    use metal2vulkan::vk::ImageAspectFlags;
    let aspects = format::aspects(format);
    let has = |aspect| aspects.is_some_and(|aspects| aspects.contains(aspect));
    if format::block_extent(format).is_some() {
        Some(TILED_REFUSED_COMPRESSED_CODE)
    } else if has(ImageAspectFlags::DEPTH) {
        Some(TILED_REFUSED_DEPTH_CODE)
    } else if has(ImageAspectFlags::STENCIL) {
        Some(TILED_REFUSED_STENCIL_CODE)
    } else {
        None
    }
}

impl GpuResource<RtPlatform> for RtObj<RtBuffer> {
    fn device(&self) -> Option<RtObj<RtDevice>> {
        Some(self.device.clone_ref())
    }

    /// The asked ones without bits 20 and 24, hazard tracking resolved (the module's docs).
    fn resource_options(&self) -> u64 {
        self.options
    }

    /// Labels are diagnostics: none is kept.
    fn set_label(&self, label: &str) {
        let _ = label;
    }

    /// Bits 4 to 7 of its resource options.
    fn storage_mode(&self) -> u64 {
        (self.options >> 4) & 0xf
    }
}

impl Buffer<RtPlatform> for RtObj<RtBuffer> {
    /// rt's: NULL for a Private buffer, as Metal's. A buffer in a dma-buf's block, which rt maps
    /// no bytes of, answers the host's mapping of its pages (`KnownBlocks::contents_of`, interim
    /// until rt takes that mapping), and one in a copy's block the pages it copies.
    fn contents(&self) -> HostPtr {
        self.host_contents()
    }

    /// Of a buffer rt maps the bytes of, a touch of each stretch the kernel maps at once
    /// (`crate::os`'s `fault_in`), on Linux. Of any other, nothing.
    #[cfg(target_os = "linux")]
    fn map_pages(&self) {
        let rt = self.rt.get();
        if let Some((first, rt)) = rt.and_then(|rt| Some((rt.contents()?, rt))) {
            // SAFETY: rt keeps the buffer's bytes mapped while the buffer lives.
            unsafe { crate::os::fault_in(first, rt.length()) };
        }
    }

    /// Of a Managed buffer, rt's, which copies the range into its device copy at the next commit,
    /// or the whole of a short buffer whose device copy the GPU wrote nothing of (rt's
    /// `Buffer::did_modify_range`), as an AMD Mac does
    /// (docs/graphics-kext/dgpu-oracle.md, Q2); a range past the buffer changes nothing, counted,
    /// where Metal's validation aborts. Over a copy of host pages, on a GPU where rt keeps a
    /// device copy, the bytes rt may read are first copied into the copy (`super::copied`, "Named
    /// to a device copy"). Of any other, nothing, as Metal. In a process that records, the
    /// recorder first writes each chunk of the bytes rt may read that differs from what the
    /// stream last recorded ([`crate::recorder::before_modify`]).
    fn did_modify_range(&self, range: NsRange) {
        self.modified(range, false);
    }

    /// As [`did_modify_range`](Self::did_modify_range), of the range alone (rt's
    /// `Buffer::did_modify_range_only`). A stream holds it as a `didModifyRange:`, whose player
    /// may copy bytes past the range, which nothing changed.
    fn did_modify_range_only(&self, range: NsRange) {
        self.modified(range, true);
    }

    /// rt's `Buffer::device_copy_written`.
    fn gpu_wrote(&self) -> bool {
        self.rt.get().is_some_and(rt::Buffer::device_copy_written)
    }

    /// rt's: the Vulkan device address of its first byte (of a Managed buffer's device copy where
    /// it has one); 0 for a deferred buffer whose memory is not made (the module's docs,
    /// "Deferred memory").
    fn gpu_address(&self) -> u64 {
        self.rt.get().map_or(0, rt::Buffer::gpu_address)
    }

    /// Its import's, or its copy's block's, where it lies in one that a later process can take
    /// again (the module's docs, "An address taken again").
    fn import_capture(&self) -> Option<ImportCapture> {
        if let Some(copied) = &self.copied {
            return copied.block().and_then(super::again::capture_of);
        }
        (self.device.known_blocks()).import_again(self.rt.get()?.block())
    }

    /// The copy of host pages it lies over (`super::copied`), where it lies over one.
    fn escaped_copy(&self) -> Option<crate::core::platform::command::EscapedCopy> {
        let copied = self.copied.as_ref()?;
        Some(Arc::clone(copied) as crate::core::platform::command::EscapedCopy)
    }

    /// rt's; a deferred buffer's own, whose memory is not made.
    fn length(&self) -> u64 {
        self.byte_length()
    }

    /// A deferred buffer's memory, made now where it is not yet: `false` where rt refuses it,
    /// counted (the module's docs, "Deferred memory"). Any other buffer holds its memory.
    fn make_memory(&self, made_for: MemoryFor) -> bool {
        self.made(Some(made_for)).is_some()
    }

    /// Whether it holds its memory: a deferred buffer's once made (the module's docs, "Deferred
    /// memory").
    fn memory_made(&self) -> bool {
        self.deferred.is_none() || self.rt.get().is_some()
    }

    /// rt's texture over the buffer's bytes (rt's `Buffer::new_texture`), at an index as
    /// `newTextureWithDescriptor:`'s, of the buffer's storage mode. Nil for a shape rt makes none
    /// of over a buffer (`over_buffer_shape`), without asking it, and where rt refuses it (rows or
    /// an offset off the format's texels), counted.
    fn new_texture_for(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &RtObj<TextureFields>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<RtObj<RtTexture>> {
        recorded!(
            (
                "newTextureWithDescriptor:offset:bytesPerRow:",
                self,
                descriptor,
                offset,
                bytes_per_row
            ),
            || -> Option<RtObj<RtTexture>> {
                if !over_buffer_shape(&descriptor.desc()) {
                    return None;
                }
                let sel = "newTextureWithDescriptor:offset:bytesPerRow:";
                self.texture(by, sel, descriptor, offset, bytes_per_row)
            }
        )
    }

    /// rt's tiled texture over the buffer's bytes from `offset`, rows `bytes_per_row` apart (rt's
    /// `Buffer::new_tiled_texture`, the module's docs, "Tiled textures"), of any level count, at
    /// an index as `newTextureWithDescriptor:`'s, of the buffer's storage mode. Nil where rt
    /// refuses it, counted under rt's kind; but of more than one level of a format rt makes no
    /// such levels of, rt's texture of the descriptor, whose level 0 the platform's own take fills
    /// (`super::tiled`), counted ([`tiled_levels_gap`]). Of more than one level, nil, counted as
    /// Metal's refusal, for rows Metal's validation stops (`tiled::bad_layout`). Each texture rt
    /// makes of levels no answer of Metal's makes for every GPU counts rt's note of them
    /// ([`gpu_defined_levels`]). Each make of a format Metal makes no texture over a buffer of
    /// counts its class's code ([`tiled_refused_code`]), whatever refuses it.
    fn new_tiled_texture_for(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &RtObj<TextureFields>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<RtObj<RtTexture>> {
        recorded!(
            (
                "newTiledTextureWithDescriptor:offset:bytesPerRow:",
                self,
                descriptor,
                offset,
                bytes_per_row
            ),
            || -> Option<RtObj<RtTexture>> {
                let sel = "newTiledTextureWithDescriptor:offset:bytesPerRow:";
                let (desc, rt_device) = (descriptor.desc(), self.device.rt_for(by));
                // Of a format Metal makes no texture over a buffer of, its class counted, whatever
                // refuses the make.
                if let Some(format) = crate::gpu::runtime_pixel_format(desc.pixel_format)
                    && let Some(code) = tiled_refused_code(format)
                {
                    crate::answer::count_kind(code);
                }
                // Of more than one level, rows Metal takes alone (`tiled::bad_layout`).
                if desc.mipmap_level_count > 1
                    && let Some(why) =
                        tiled::bad_layout(rt_device, &desc, self.length(), offset, bytes_per_row)
                {
                    return refused_metal(sel, &why);
                }
                // A deferred buffer's memory first, which the takes read: nil where rt refuses it,
                // counted.
                let made = self.made(Some(MemoryFor::Texture))?;
                // Where rt makes no such levels of the format, the platform's own take; where rt
                // makes them as each GPU of Metal's makes its own, rt's note of them.
                let (own, noted) = (Cell::new(false), Cell::new(false));
                let over = |d: &rt::TextureDescriptor, index: Option<u32>| {
                    let texture = (made.in_program(rt_device))
                        .and_then(|made| made.new_tiled_texture(d, index, offset, bytes_per_row));
                    if matches!(&texture, Err(error) if tiled_levels_gap(sel, d, error)) {
                        own.set(true);
                        return rt_device.new_texture(d, index);
                    }
                    noted.set(texture.is_ok() && gpu_defined_levels(d));
                    texture
                };
                let held = (self.options, texture::STORAGE_BITS);
                let diag = |_: &Shape| Made::new(Call::Tiled);
                let copied = self.copied.as_ref();
                let texture =
                    texture::make_over(&self.device, sel, &desc, held, over, diag, copied);
                if own.get()
                    && let Some(texture) = &texture
                {
                    texture.set_tiled(Tiled::new(texture.rt(), self, offset, bytes_per_row));
                }
                if copied.is_some()
                    && let Some(texture) = &texture
                {
                    texture.set_tiled_over();
                }
                if noted.get() && texture.is_some() {
                    super::precision::noted(sel, [rt::Buffer::TILED_LEVELS_NOTE]);
                }
                self.lies_under(texture.as_ref(), &desc, offset, bytes_per_row);
                texture
            }
        )
    }

    /// rt's answer for the buffer's bytes (rt's `Buffer::texture_copy_cause`, which makes
    /// nothing, and which the make answers alike): `None` where the buffer holds no memory yet,
    /// or rt cannot answer for the descriptor.
    fn texture_lies_in_place(
        &self,
        descriptor: &RtObj<TextureFields>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Option<bool> {
        let made = self.rt.get()?;
        let d = rt_texture_descriptor(&descriptor.desc()).ok()?;
        let cause = made.texture_copy_cause(&d, offset, bytes_per_row).ok()?;
        Some(cause.is_none())
    }

    /// An exportable buffer's memory as a new opaque handle (`super::export`), a deferred one's
    /// made first where it is not yet (`super::export`, "Deferred exports"); `Err` for any other,
    /// and where rt refused the memory or its export.
    fn export_memory(&self) -> Result<ExportedMemory, String> {
        let length = self.exported_length()?;
        let exported = (self.exported.get()).ok_or("the buffer was not made exportable")?;
        exported.export(super::export::opaque_handle(), length)
    }

    /// A dma-buf buffer's memory as a new dma-buf (`super::export`), a deferred one's made first
    /// where it is not yet (`super::export`, "Deferred exports"); `Err` for any other, and where
    /// rt refused the memory or its export.
    fn export_dma_buf(&self) -> Result<ExportedMemory, String> {
        let length = self.exported_length()?;
        let exported = (self.exported.get()).ok_or("the buffer was not made exportable")?;
        exported.export(rt::ExportHandle::DmaBuf, length)
    }

    /// rt's acquire of what another API wrote into an exportable buffer's block
    /// (`super::export`, "The acquire"); `Err` for any other buffer, which no other API writes.
    fn external_write_done(&self) -> Result<(), String> {
        recorded!(
            (crate::recorder::EXTERNAL_WRITE_DONE, self),
            || -> Result<(), String> {
                let exported = (self.exported.get()).ok_or("the buffer was not made exportable")?;
                exported.acquire()
            }
        )
    }

    /// rt's texture over the buffer's bytes at the plane's offset, rows its bytes per row apart, as
    /// [`Self::new_texture`] makes one: the buffer stands for the surface. Of the surface's facts,
    /// Metal's answers: a plane past 0 of a surface without planes is Metal's refusal
    /// (`rt-refused-metal`), where Metal asserts, and a plane past a planar surface's last is nil,
    /// as Metal's. A format that reads beside its plane over a surface of two planes or more (a
    /// two-plane YCbCr format the Vulkan platform's runtime reads, a two-plane XR10 one:
    /// `crate::gpu::device::plane_facts_taken`) is unbuilt: nil ([`Unbuilt::IosurfaceTexture`]), as
    /// rt's texture over a buffer reads one plane; but over plane 0, a format rt holds as its
    /// planes, `RGB8_420_2P` (540), `RGB8_444_2P` (542), `RGB10_420_2P` (543), `YCBCR8_420_2P`
    /// (500), `YCBCR8_444_2P` (503), `YCBCR10_420_2P` (505), their 4:2:2 and 10-bit 4:4:4 kin
    /// (502, 506, 507) or the `_sRGB` twin of a converted one (520, 522, 523, 525,
    /// 526, 527), is rt's texture over both planes, plane 1 where the facts place it,
    /// read by the surface's range and matrix ([`ycbcr_conversion`], which says where it stays
    /// unbuilt), and so is `RGB10A8_2P_XR10` (550), its colour words over plane 0 and its alpha
    /// bytes over plane 1; each nil where rt refuses it, counted under rt's kind. Metal makes such
    /// a texture over plane 1 too, which stays unbuilt, and of the sRGB twin `RGB10A8_2P_XR10_sRGB`
    /// (551), which rt makes none of. Without facts the texture is the buffer's.
    fn new_texture_over_surface_plane_for(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &RtObj<TextureFields>,
        plane: SurfacePlane,
    ) -> Option<RtObj<RtTexture>> {
        recorded!(
            (
                "newTextureWithDescriptor:iosurface:plane:",
                self,
                descriptor,
                plane
            ),
            || -> Option<RtObj<RtTexture>> {
                let sel = "newTextureWithDescriptor:iosurface:plane:";
                if let Some(facts) = plane.facts {
                    if plane.plane != 0 && facts.plane_count == 0 {
                        let what = format!("plane {} of a surface without planes", plane.plane);
                        return texture::refused_metal(sel, &what);
                    }
                    if facts.plane_count != 0 && plane.plane >= facts.plane_count {
                        return None;
                    }
                    let raw = u32::try_from(descriptor.desc().pixel_format).ok();
                    let pf =
                        raw.and_then(|raw| metal2vulkan::metal::PixelFormat::try_from(raw).ok());
                    let beside = pf.and_then(crate::gpu::device::plane_facts_taken);
                    if beside.is_some() && facts.plane_count >= 2 {
                        let conversion = (pf.filter(|_| plane.plane == 0))
                            .and_then(|pf| ycbcr_conversion(pf, &facts));
                        let Some(conversion) = conversion else {
                            refuse(Unbuilt::IosurfaceTexture, sel);
                            return None;
                        };
                        let planes = [
                            (plane.offset, plane.bytes_per_row),
                            (facts.chroma_offset, facts.chroma_bytes_per_row),
                        ];
                        return self.ycbcr_texture(by, sel, descriptor, planes, conversion);
                    }
                }
                self.texture(by, sel, descriptor, plane.offset, plane.bytes_per_row)
            }
        )
    }
}

/// The range and matrix of rt's texture of `pf` over plane 0 of a two-plane surface of `facts`
/// (rt's `Buffer::new_ycbcr_texture`), for the fifteen formats rt holds as their planes
/// (`metal2vulkan::metal::format::plane_formats`): `RGB8_420_2P` (540), `RGB8_444_2P` (542) and
/// `RGB10_420_2P` (543), whose texels are their codes, a ten-bit one over 1023, and `YCBCR8_420_2P`
/// (500), `YCBCR8_422_2P` (502), `YCBCR8_444_2P` (503), `YCBCR10_420_2P` (505), `YCBCR10_422_2P`
/// (506) and `YCBCR10_444_2P` (507), whose texels are their codes converted by the range and
/// matrix, and their `_sRGB` twins (520, 522, 523, 525, 526 and 527, in that order), over
/// the same surfaces as their formats, whose texels are those colours decoded by the sRGB curve.
/// A texture of `RGB10A8_2P_XR10` (550) reads neither. `None` for any other format, and for a
/// converted one over a surface whose OSType names no range here or whose matrix has no value here, each of
/// which stays unbuilt.
///
/// `RGB10A8_2P_XR10` (550), a format with a second plane of its own
/// (`metal2vulkan::metal::format::second_plane`), is rt's texture over both planes over a surface
/// of any OSType (Metal's are `'b3a8'`): its own image, `BGR10_XR`'s, over plane 0, the colour
/// words, and an `R8Unorm` texture over plane 1, the alpha bytes, from which a function lowered
/// for it reads its alpha. rt reads neither the range nor the matrix of it (read from code:
/// metal2vulkan ea3ae5c095's `new_ycbcr_texture` takes such a format to its `over_two_planes`,
/// which takes no conversion, and the texture keeps its own word), so it takes video range and
/// BT.601, which nothing reads. Each plane is in place where the device's linear image lies at
/// its offset and pitch, and elsewhere rt's counted copy (`rt-over-copies` and its cause's
/// `rt-over-copies-<cause>`, `super::device`): on the RTX 2080 and 3090 (NVIDIA 620.70.06),
/// whose linear images render neither plane's format, both planes of a render target are copied
/// (metal2vulkan's docs, measured). rt refuses shader-write usage, Metal's unknown usage among
/// it, as its gap `TextureOverBuffer` (`rt-refused-gap`), and a view of the texture in another
/// pixel format that shaders read or a pass renders as its gap `TextureView` of `SecondPlane`; a
/// view in its own format takes both planes (metal2vulkan 37fb6b7e91). Its sRGB twin,
/// `RGB10A8_2P_XR10_sRGB` (551), is `None`: rt holds that format raw and makes no texture of it
/// (its `TextureFormat` gap), so it stays unbuilt.
///
/// A linear sample of a converted texture is rt's `PlaneSampleConversion` note: rt filters each
/// plane, then converts and clamps, where Metal converts and clamps each texel and then filters;
/// "a nearest sample, a read and a pixel fetch are Metal's texel exactly" (metal2vulkan's
/// docs/API.md at ce1d6ab05b, read). For `YCBCR10_420_2P` the bound depends on the surface's
/// range and matrix, and the same docs record two pairs, each over 12 x 6 texels of 10-bit noise
/// codes under edge, border and repeat addressing and over a smooth gradient. Full range and
/// BT.601, taken on an `'xf20'` surface with no matrix attached: up to 0.2735 from Metal's sample
/// on the cards and KosmicKrisp and 0.2732 on lavapipe, and up to 0.0211 over the gradient. Video
/// range and BT.2020, taken on an `'x420'` surface whose `IOSurfaceYCbCrMatrix` is `ITU_R_2020`:
/// up to 0.3320 on each, lavapipe among them, and up to 0.0248 over the gradient. The other four
/// pairs, video range with BT.601 or BT.709 and full range with BT.709 or BT.2020, are not
/// recorded. Past a border edge its texels are the border colour under both border modes, as
/// Metal's are, and under clamp to edge and repeat it clamps to its edge (the same docs).
///
/// The range is the one CoreVideo's `CVPixelBuffer.h` names for the surface's OSType, of the
/// format's own layout: `'420v'` video and `'420f'` full range for 8-bit 4:2:0, `'444v'` and
/// `'444f'` for 8-bit 4:4:4, `'422v'` and `'422f'` for 8-bit 4:2:2, `'x420'` and `'xf20'` for
/// 10-bit 4:2:0, `'x422'` and `'xf22'`
/// for 10-bit 4:2:2 and `'x444'` and `'xf44'` for 10-bit 4:4:4. Told of Apple2, an arm64 guest's
/// WindowServer draws a layer over such a 10-bit surface, a frame of a ProRes film among them,
/// through 505, 506 or 507, and leaves it black where the texture is nil. Of an 8-bit surface it
/// makes 500, 502 or 503, so `'422v'` and `'422f'` are 502 (measured on an Apple M3 Max under
/// macOS 27.0.1: the textures `CARenderer` asks for, also where the device says Apple2 is its
/// highest family). The matrix is the surface's `kIOSurfaceYCbCrMatrix`: `ITU_R_601_4`,
/// `ITU_R_709_2` and `ITU_R_2020` are rt's BT.601, BT.709 and BT.2020. A `YCBCR8_420_2P` texture
/// with no matrix reads as BT.601
/// (docs/graphics-kext/dgpu-oracle.md, Q13). Measured on an Apple M4 Pro under macOS 27.2.1,
/// three runs over each of `'420v'` and `'420f'` with varying luma and chroma, every texel of
/// 32 x 16 read as with `ITU_R_601_4`, bit for bit. A `YCBCR8_444_2P` texture does too
/// (measured: metal2vulkan's conformance case `ycbcr-plane-reads`, recorded on an Apple M3 Max
/// under macOS 27.0.1, 3 runs, reads one over a `'444f'` surface with no matrix as rt's BT.601
/// conversion of full range, bit for bit), and so does a `YCBCR10_420_2P` texture, of either
/// range (read from metal2vulkan's conformance suite at ce1d6ab05b: its Metal side gives a
/// surface of BT.601 no matrix, as a surface with none reads as BT.601 on an Apple M3 Max under
/// macOS 27.0.1, and its `'xf20'` cases, whose bound is above, sample such a surface).
/// Textures of 502, 506, 507, 522, 526 and 527 do as well, and read a surface of
/// `SMPTE_240M_1995` as one of BT.709 (measured on an Apple M3 Max under macOS 27.0.1: every texel
/// of 192 x 64 random codes, by a read, bit for bit, each in both ranges).
/// `SMPTE_240M_1995` is rt's BT.709: Metal reads 500, 503 and 505 with it as with `ITU_R_709_2`,
/// bit for bit, in both ranges (measured on an Apple M3 Max under macOS 27.0.1: every texel of
/// 64 x 64 random codes, two patterns, by a read, a nearest sample and a linear one between
/// texels). rt has no value of `DCI_P3`, `P3_D65` or any other.
///
/// A texture of codes reads neither the range nor the matrix (read from code: metal2vulkan's
/// `lower::texture::planes` reads them in its conversions alone, and its texel of codes is red
/// Cr, green Y and blue Cb "whatever the range and matrix"): over a surface of any OSType it takes
/// the surface's range and matrix where they have rt's values, else video range and BT.601, which
/// nothing reads.
///
/// The guest's bundle writes the same range and matrix into the word a shader reads the texture by
/// (`rgfxSurfaceWord`, `guest/bundle/src/RgfxTextureWord.hpp`): a format taken here is one there,
/// which `gpu::tests::the_guest_s_texture_words_are_the_runtime_s` holds.
pub(crate) fn ycbcr_conversion(
    pf: metal2vulkan::metal::PixelFormat,
    facts: &SurfaceFacts,
) -> Option<(rt::YCbCrRange, rt::YCbCrMatrix)> {
    use metal2vulkan::metal::PixelFormat as P;
    // The OSTypes of the format's video and full range, whether its texels are its codes, and
    // whether a surface with no matrix reads as BT.601 (the doc above).
    let (video, full, codes, unmatrixed) = match pf {
        P::RGB84202P => (*b"420v", *b"420f", true, false),
        P::RGB84442P => (*b"444v", *b"444f", true, false),
        P::RGB104202P => (*b"x420", *b"xf20", true, false),
        P::YCBCR84202P | P::YCBCR84202PSRGB => (*b"420v", *b"420f", false, true),
        P::YCBCR84442P | P::YCBCR84442PSRGB => (*b"444v", *b"444f", false, true),
        P::YCBCR104202P | P::YCBCR104202PSRGB => (*b"x420", *b"xf20", false, true),
        P::YCBCR84222P | P::YCBCR84222PSRGB => (*b"422v", *b"422f", false, true),
        P::YCBCR104222P | P::YCBCR104222PSRGB => (*b"x422", *b"xf22", false, true),
        P::YCBCR104442P | P::YCBCR104442PSRGB => (*b"x444", *b"xf44", false, true),
        // RGB10A8_2P_XR10: its texture reads neither (the doc above says why).
        P::RGB10A82PXR10 => return Some((rt::YCbCrRange::Video, rt::YCbCrMatrix::Bt601)),
        _ => return None,
    };
    let os_type = facts.pixel_format.to_be_bytes();
    let range = if os_type == video {
        Some(rt::YCbCrRange::Video)
    } else if os_type == full {
        Some(rt::YCbCrRange::Full)
    } else {
        None
    };
    let matrix = match facts.ycbcr_matrix {
        None => unmatrixed.then_some(rt::YCbCrMatrix::Bt601),
        Some(SurfaceMatrix::Itu601) => Some(rt::YCbCrMatrix::Bt601),
        Some(SurfaceMatrix::Itu709 | SurfaceMatrix::Smpte240M1995) => Some(rt::YCbCrMatrix::Bt709),
        Some(SurfaceMatrix::Itu2020) => Some(rt::YCbCrMatrix::Bt2020),
        Some(SurfaceMatrix::DciP3 | SurfaceMatrix::P3D65 | SurfaceMatrix::Other) => None,
    };
    match codes {
        true => Some((
            range.unwrap_or(rt::YCbCrRange::Video),
            matrix.unwrap_or(rt::YCbCrMatrix::Bt601),
        )),
        false => Some((range?, matrix?)),
    }
}

#[cfg(test)]
mod tests {
    use std::alloc::Layout;
    use std::time::Duration;

    use super::*;
    use crate::answer::counted;
    use crate::core::platform::Platform as _;
    use crate::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::values::{OptionSet, TextureDesc};
    use crate::core::testkit::DeallocatorWatch;
    use crate::rt_platform::RtRefusal;

    /// The dma-bufs imported first keep a file each, so they go up to a quarter of the process's
    /// limit of open files and no further: past it the pages' pointer goes first.
    #[cfg(target_os = "linux")]
    #[test]
    fn dma_bufs_go_first_while_three_quarters_of_the_files_are_left() {
        let limit = crate::os::open_file_limit();
        assert!(files_left(0) && files_left(limit / 4 - 1));
        assert!(!files_left(limit / 4) && !files_left(limit));
    }

    /// Each use a deferred buffer's memory is made for counts under the codes that name it: its
    /// place among the uses finds its codes, so a use that comes or goes takes its row along.
    #[test]
    fn a_deferred_make_counts_under_the_codes_of_its_use() {
        let uses = [
            (MemoryFor::Reconcile, "reconcile"),
            (MemoryFor::Fill, "fill"),
            (MemoryFor::FillShapes, "fill-shapes"),
            (MemoryFor::WriteBack, "write-back"),
            (MemoryFor::Download, "download"),
            (MemoryFor::Release, "release"),
            (MemoryFor::Command, "command"),
            (MemoryFor::Texture, "texture"),
        ];
        for (made_for, name) in uses {
            let count = format!("rt-deferred-buffers-made-for-{name}");
            let most = format!("{count}-ns-most");
            assert_eq!(
                DEFERRED_FOR_CODES[made_for as usize],
                (count.as_str(), most.as_str())
            );
        }
        assert_eq!(uses.len() + 1, DEFERRED_FOR_CODES.len());
        assert_eq!(DEFERRED_FOR_CODES[uses.len()].0, DEFERRED_ON_USE_CODE);
    }

    /// The counts line's high-water of rt's pool's Private allocations at the takes of Private
    /// blocks is named for what it is, `rt-private-pool-bytes-most-at-take`, and counts one
    /// reading at its highest, never lowered and never a sum of the takes' reads
    /// ([`PRIVATE_POOL_MOST_AT_TAKE_CODE`]): a lower read leaves it as it was, and a higher one
    /// raises it to itself.
    #[test]
    fn the_private_pool_at_take_counts_its_high_water_not_a_sum() {
        assert_eq!(
            PRIVATE_POOL_MOST_AT_TAKE_CODE,
            "rt-private-pool-bytes-most-at-take"
        );
        let count = || crate::answer::counted(PRIVATE_POOL_MOST_AT_TAKE_CODE);
        let before = count();
        let most = AtomicU64::new(0);
        note_pool_at_take(&most, 3 << 30);
        note_pool_at_take(&most, 2 << 30);
        assert_eq!(count() - before, 3 << 30);
        note_pool_at_take(&most, 5 << 30);
        note_pool_at_take(&most, 5 << 30);
        assert_eq!(count() - before, 5 << 30);
        assert_eq!(most.load(Ordering::Relaxed), 5 << 30);
    }

    /// An import counts live by its path while its release lives, and no longer once the release
    /// runs or drops
    #[test]
    fn an_import_counts_live_by_its_path_while_its_release_lives() {
        let before = live_imports();
        let freed = || (counted(IMPORTS_FREED), counted(IMPORTS_FREED_KIB));
        let freed_before = freed();
        let release = released(
            IMPORTS_UNNAMED,
            &Arc::new(Mutex::new(None)),
            None,
            (LivePath::Copy, 1 << 20),
        );
        let dropped = released(
            IMPORTS_UNNAMED,
            &Arc::new(Mutex::new(None)),
            None,
            (LivePath::Pointer, 1 << 20),
        );
        let live = live_imports();
        assert_eq!((live[0], live[2]), (before[0] + 1, before[2] + 1));
        drop(dropped);
        // The release counts one fewer import live of every path too, as rt frees it.
        LIVE_IMPORTS.fetch_add(1, Ordering::Relaxed);
        release();
        assert_eq!(live_imports(), before);
        // A copy's release frees no pages of the host's, nor does a release that never runs.
        assert_eq!(freed(), freed_before);
        let pages = released(
            IMPORTS_UNNAMED,
            &Arc::new(Mutex::new(None)),
            None,
            (LivePath::Pointer, 3 << 20),
        );
        LIVE_IMPORTS.fetch_add(1, Ordering::Relaxed);
        pages();
        assert_eq!(freed(), (freed_before.0 + 1, freed_before.1 + 3072));
    }

    /// What an import's release runs is known to run in one, on its thread until it returns: a
    /// lock no release may take is refused there (`RtDevice::tiled_takes`)
    #[test]
    fn what_a_release_runs_is_known_to_run_in_one() {
        let seen = Arc::new(AtomicBool::new(false));
        let saw = Arc::clone(&seen);
        let then: Box<dyn FnOnce() + Send> =
            Box::new(move || saw.store(in_a_release(), Ordering::Relaxed));
        let release = released(
            IMPORTS_UNNAMED,
            &Arc::new(Mutex::new(Some(then))),
            None,
            (LivePath::Copy, 4096),
        );
        assert!(!in_a_release());
        // As rt's import, which the release counts off.
        LIVE_IMPORTS.fetch_add(1, Ordering::Relaxed);
        release();
        assert!(seen.load(Ordering::Relaxed));
        assert!(!in_a_release());
    }

    /// A buffer's options: Shared, Private and Managed, Metal's default hazard tracking answered
    /// tracked, bits 20 and 24 answered without; Metal's refusals refused.
    #[test]
    fn a_buffer_s_options_are_metal_s() {
        let made = |raw, no_copy| options(raw, no_copy).map(|o| (o.storage, o.answered));
        assert_eq!(made(0, false), Ok((Storage::Shared, 0x200)));
        assert_eq!(made(0x20, false), Ok((Storage::Private, 0x220)));
        assert_eq!(made(0x10, true), Ok((Storage::Managed, 0x210)));
        assert_eq!(made(0x101 | BIT_20, false), Ok((Storage::Shared, 0x101)));
        let read_only = options(READ_ONLY | 0x200, true);
        assert_eq!(
            read_only.map(|o| (o.answered, o.read_only)),
            Ok((0x200, true))
        );
        for (raw, no_copy) in [
            (READ_ONLY, false),
            (0x20, true),
            (0x30, false),
            (0x2, false),
            (0x300, false),
            (1 << 30, false),
        ] {
            assert!(options(raw, no_copy).is_err(), "{raw:#x} {no_copy}");
        }
    }

    /// `length` bytes at `at`, read.
    fn read(at: HostPtr, length: usize) -> Vec<u8> {
        // SAFETY: the callers' pointers are a live buffer's contents or a block's mapping, at
        // least `length` bytes long.
        unsafe { std::slice::from_raw_parts(at.as_ptr::<u8>(), length) }.to_vec()
    }

    /// A Shared or Private buffer descriptor of 64 bytes pinned at `pin`, no-copy over `contents`
    /// where given.
    fn pinned(pin: u64, options: u64, contents: Option<HostRange<'_>>) -> BufferDesc<'_> {
        BufferDesc {
            length: 64,
            options: vec![OptionSet::ResourceOptions(options)],
            pinned_gpu_address: Some(pin),
            pin_block: None,
            no_copy: contents.is_some(),
            contents,
            deallocator: None,
            zero_from: None,
        }
    }

    /// Asks `done` every 10 ms, up to 1000 times (about 10 s).
    fn waits_for(done: impl Fn() -> bool) -> bool {
        for _ in 0..1000 {
            if done() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        done()
    }

    /// Buffers on the GPU the test holds: Shared, Private and Managed ones of zeros, answering
    /// their options, a Private one's contents NULL; Metal's refusals nil and counted; a Managed
    /// buffer's range past its end counted, a Shared one's not; no-copy buffers over the host's
    /// memory at its bytes, their deallocators run once rt freed the import, with the bytes and
    /// the length through a descriptor; a pin in no known block made at rt's address, counted;
    /// pins in known blocks at the pin, a Shared one keeping the bytes the CPU wrote there, a
    /// no-copy one over the block's mapping its deallocator run as it goes, and one pinned
    /// elsewhere a range of the block still, with no import; a Managed no-copy one's device copy
    /// in a Private block where the GPU keeps one, which a blit reads, its deallocator run once
    /// the commit captured its bytes and the buffer went; a texture over a buffer.
    #[test]
    fn buffers_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let of = |length, options| device.new_buffer_of_length(length, options);
        let of = |length, options| of(length, options);

        for (options, answered) in [(0, 0x200), (0x20, 0x220), (0x10, 0x210)] {
            let buffer = of(100, options).expect("a buffer");
            let mode = (options >> 4) & 0xf;
            assert_eq!(buffer.length(), 100);
            assert_eq!(
                (buffer.resource_options(), buffer.storage_mode()),
                (answered, mode)
            );
            assert_ne!(buffer.gpu_address(), 0);
            match options {
                0x20 => assert_eq!(buffer.contents(), HostPtr::NULL),
                _ => assert_eq!(read(buffer.contents(), 100), [0; 100]),
            }
        }

        let metal = RtRefusal::Refused.code();
        let before = counted(metal);
        assert!(of(0, 0).is_none() && of(64, 0x30).is_none() && of(64, READ_ONLY).is_none());
        assert_eq!(counted(metal), before + 3);
        let managed = of(64, 0x10).expect("a Managed buffer");
        let shared = of(64, 0).expect("a Shared buffer");
        managed.did_modify_range(NsRange::new(0, 64));
        shared.did_modify_range(NsRange::new(32, 64));
        assert_eq!(counted(metal), before + 3);
        // Past the Managed buffer's end: rt's refusal on a rule of its own
        // (`Refusal::ModifiedRange`).
        let ours = (RtRefusal::Ours.code(), counted(RtRefusal::Ours.code()));
        managed.did_modify_range(NsRange::new(32, 64));
        assert_eq!(counted(ours.0), ours.1 + 1);
        assert_eq!(counted(metal), before + 3);

        // A no-copy buffer 16 bytes into memory of the host's own.
        let layout = Layout::from_size_align(0x20000, 0x10000).expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let at = HostPtr::from_ptr(memory.wrapping_add(16));
        let imports = (counted(IMPORTS_CODE), counted(IMPORTS_LIVE_MOST_CODE));
        let unnamed = counted(IMPORTS_UNNAMED.made);
        // The pages imported as they are, and those freed, in KiB; a copy counts in neither.
        let pages = || (counted(IMPORTS_KIB), counted(IMPORTS_FREED_KIB));
        let (pages_before, copied) = (pages(), counted(IMPORTS_COPIED));
        let freed = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&freed);
        let deallocator: NoCopyDeallocator = Box::new(move || done.store(true, Ordering::Release));
        // SAFETY: the memory stays allocated until the deallocator ran (below).
        let bytes = unsafe { HostRange::new(at, 1000) };
        let made = device.new_buffer_over_host_memory(bytes, 0, Some(deallocator));
        let buffer = made.expect("a no-copy buffer");
        assert_eq!((buffer.contents(), buffer.length()), (at, 1000));
        assert_eq!(counted(IMPORTS_CODE), imports.0 + 1);
        assert!(counted(IMPORTS_LIVE_MOST_CODE) >= imports.1.max(1));
        assert_eq!(counted(IMPORTS_UNNAMED.made), unnamed + 1);
        assert_eq!(crate::answer::live_now(IMPORTS_UNNAMED), 1);
        assert!(!freed.load(Ordering::Acquire));
        drop(buffer);
        let ran = || freed.load(Ordering::Acquire);
        assert!(waits_for(ran), "the deallocator ran");
        assert_eq!(crate::answer::live_now(IMPORTS_UNNAMED), 0);
        let made = pages().0 - pages_before.0;
        assert_eq!(made > 0, counted(IMPORTS_COPIED) == copied, "{made} KiB");
        assert_eq!(
            pages().1 - pages_before.1,
            made,
            "as many freed as imported"
        );
        assert!(counted(IMPORTS_MOST_KIB) >= made);

        // Through a descriptor, read-only, with no pin: over a copy of its own whose GPU writes are
        // dropped, which no in-place count counts; the deallocator takes the bytes and the length.
        let given = Arc::new(Mutex::new(None));
        let take = Arc::clone(&given);
        let read_only_before = counted(READ_ONLY_CODE);
        let copies = (counted(IMPORTS_READ_ONLY), counted(IMPORTS_COPIED));
        // Made as a kind of make of the test's, which its import counts under.
        const MADE: crate::answer::MadeCodes = crate::answer::MadeCodes {
            made: "rt-imports-test",
            live_most: "rt-imports-test-live-most",
            addressed: false,
        };
        let (imports, unnamed) = (counted(IMPORTS_CODE), counted(IMPORTS_UNNAMED.made));
        // SAFETY: as above.
        let bytes = unsafe { HostRange::new(at, 1000) };
        let made = crate::answer::making_as(MADE, || {
            device.new_buffer(BufferDesc {
                length: 1000,
                options: vec![OptionSet::ResourceOptions(READ_ONLY)],
                pinned_gpu_address: None,
                pin_block: None,
                contents: Some(bytes),
                no_copy: true,
                deallocator: Some(Box::new(move |at, length| {
                    *take.lock() = Some((at.addr(), length));
                })),
                zero_from: None,
            })
        });
        let buffer = made.expect("a read-only no-copy buffer");
        assert_eq!(buffer.resource_options(), 0x200);
        assert_eq!(counted(IMPORTS_CODE), imports + 1);
        assert_eq!(counted(MADE.made), 1);
        assert_eq!(counted(IMPORTS_UNNAMED.made), unnamed);
        assert_eq!(counted(READ_ONLY_CODE), read_only_before);
        let copies_now = (counted(IMPORTS_READ_ONLY), counted(IMPORTS_COPIED));
        assert_eq!(copies_now, (copies.0 + 1, copies.1 + 1));
        drop(buffer);
        assert!(waits_for(|| given.lock().is_some()));
        assert_eq!(*given.lock(), Some((at.addr(), 1000)));
        // SAFETY: both deallocators ran: rt holds no import of the memory.
        unsafe { std::alloc::dealloc(memory, layout) };

        // A pin in no known block.
        let unpinned = counted(UNPINNED_CODE);
        let pin = 1 << 46;
        let made = device.new_buffer(pinned(pin, 0, None));
        assert_ne!(made.expect("a buffer at rt's address").gpu_address(), pin);
        assert_eq!(counted(UNPINNED_CODE), unpinned + 1);

        // Pins in known blocks: a buffer with no bytes there is a range of the one its descriptor
        // names (`pin_block`), its class's; the pin's address alone names none, so one that names
        // no block, or another, lies at rt's address, counted.
        let shared = (device.rt()).take_block(rt::MemoryClass::Shared, 0x10000);
        let private = (device.rt()).take_block(rt::MemoryClass::Private, 0x10000);
        let (shared, private) = (
            shared.expect("a Shared block"),
            private.expect("a Private one"),
        );
        let known = device.known_blocks().clone();
        let shared_at = known.know(shared.clone()).expect("a taken block's address");
        let private_at = known
            .know(private.clone())
            .expect("a taken block's address");
        let (shared_id, private_id) = (Some(shared.id.get()), Some(private.id.get()));
        let named = |pin, options, block| BufferDesc {
            pin_block: block,
            ..pinned(pin, options, None)
        };
        let mapping = shared.contents.expect("a Shared block's mapping").as_ptr();
        let written = HostPtr::from_ptr(mapping.wrapping_add(0x100));
        // SAFETY: the block is mapped while it lives, and 0x100 + 64 bytes lie in it.
        unsafe { written.as_ptr::<u8>().write_bytes(0xab, 64) };
        let pin = shared_at + 0x100;
        let made = device.new_buffer(named(pin, 0, shared_id));
        let made = made.expect("a buffer in the known block");
        assert_eq!((made.gpu_address(), made.contents()), (pin, written));
        assert_eq!(read(made.contents(), 64), [0xab; 64]);
        for block in [None, private_id] {
            let made = device.new_buffer(named(pin, 0, block));
            let made = made.expect("a buffer at rt's address");
            assert_ne!(made.gpu_address(), pin, "naming {block:?}");
        }
        let pin = private_at + 0x200;
        let made = device.new_buffer(named(pin, 0x20, private_id));
        assert_eq!(
            made.expect("a Private buffer in its block").gpu_address(),
            pin
        );
        let pin = shared_at + 0x100;
        let made = device.new_buffer(named(pin, 0x20, shared_id));
        assert_ne!(made.expect("a Private buffer, unpinned").gpu_address(), pin);

        // A no-copy one over the known block's mapping.
        let ran = Arc::new(AtomicBool::new(false));
        let run = Arc::clone(&ran);
        // SAFETY: the block's mapping lives while the test holds the block.
        let bytes = unsafe { HostRange::new(written, 64) };
        let desc = BufferDesc {
            deallocator: Some(Box::new(move |_, _| run.store(true, Ordering::Release))),
            ..pinned(pin, 0, Some(bytes))
        };
        let imports = counted(IMPORTS_CODE);
        let made = device.new_buffer(desc);
        let made = made.expect("a no-copy buffer in the known block");
        assert_eq!((made.gpu_address(), made.contents()), (pin, written));
        assert_eq!(counted(IMPORTS_CODE), imports);
        assert!(!ran.load(Ordering::Acquire));
        drop(made);
        assert!(ran.load(Ordering::Acquire));
        assert_eq!(counted(UNPINNED_CODE), unpinned + 4);

        // Over the Shared block's mapping, pinned elsewhere: a range of the block with no import, a
        // Shared one at the block's address, counted as not kept; a Managed one's device copy at
        // the pin in the Private block its descriptor names where the GPU keeps one, else counted
        // as not kept too; one that names no block keeps no copy at the pin, counted.
        let unified = device.rt().has_unified_memory();
        let (unpinned, imports) = (counted(UNPINNED_CODE), counted(IMPORTS_CODE));
        let pin = private_at + 0x800;
        for (options, kept) in [(0, false), (0x10, !unified)] {
            // SAFETY: the block's mapping lives while the test holds the block.
            let bytes = unsafe { HostRange::new(written, 64) };
            let desc = BufferDesc {
                pin_block: private_id,
                ..pinned(pin, options, Some(bytes))
            };
            let made = device.new_buffer(desc);
            let made = made.expect("a buffer over the block");
            let at = if kept { pin } else { shared_at + 0x100 };
            assert_eq!((made.gpu_address(), made.contents()), (at, written));
        }
        // SAFETY: the block's mapping lives while the test holds the block.
        let bytes = unsafe { HostRange::new(written, 64) };
        let made = device.new_buffer(pinned(pin, 0x10, Some(bytes)));
        let made = made.expect("a Managed buffer over the block");
        assert_ne!(made.gpu_address(), pin, "a Managed buffer naming no block");
        assert_eq!(made.contents(), written);
        assert_eq!(counted(IMPORTS_CODE), imports);
        assert_eq!(counted(UNPINNED_CODE), unpinned + 2 + u64::from(unified));

        // A Managed no-copy one over memory of the host's own, pinned in the Private block: its
        // device copy at the pin where the GPU keeps one; else lying at its bytes' import, the
        // pin not kept, counted. A blit reads the bytes the CPU wrote. Its deallocator runs once
        // rt freed the import: where the GPU keeps a copy, after the commit that captured the
        // bytes its making named (the module's docs, "Imports").
        let unpinned = counted(UNPINNED_CODE);
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let at = HostPtr::from_ptr(memory.wrapping_add(16));
        // SAFETY: the 64 bytes at `at` lie in the memory, which nothing else uses yet.
        unsafe { at.as_ptr::<u8>().write_bytes(0xcd, 64) };
        let freed = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&freed);
        let pin = private_at + 0x400;
        // SAFETY: the memory stays allocated until the deallocator ran (below).
        let bytes = unsafe { HostRange::new(at, 64) };
        let desc = BufferDesc {
            deallocator: Some(Box::new(move |_, _| done.store(true, Ordering::Release))),
            pin_block: private_id,
            ..pinned(pin, 0x10, Some(bytes))
        };
        let made = device.new_buffer(desc);
        let made = made.expect("a Managed no-copy buffer");
        assert_eq!(made.contents(), at);
        assert_eq!(made.gpu_address() == pin, !unified);
        assert_eq!(counted(UNPINNED_CODE), unpinned + u64::from(unified));
        let out = of(64, 0).expect("a buffer");
        let queue = device.new_command_queue().expect("a command queue");
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&made),
            source_offset: 0,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: 64,
        };
        assert_eq!(
            encoder.encode(copy),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(read(out.contents(), 64), [0xcd; 64]);
        drop((encoder, commands, made));
        let ran = || freed.load(Ordering::Acquire);
        assert!(waits_for(ran), "the deallocator ran");
        // SAFETY: the deallocator ran: rt holds no import of the memory.
        unsafe { std::alloc::dealloc(memory, layout) };
        assert!(known.forget(shared.id).is_some() && known.forget(private.id).is_some());
        assert!(known.forget(shared.id).is_none());

        // A texture over a Shared buffer.
        let buffer = of(64 * 64 * 4, 0).expect("a buffer");
        let descriptor = platform.texture_descriptor(&TextureDesc {
            width: 64,
            height: 64,
            usage: 0x1,
            ..TextureDesc::default()
        });
        let texture = buffer.new_texture(&descriptor, 0, 256);
        assert!(texture.is_some());
    }

    /// Textures over a Shared buffer on the GPU the test holds: a 2D texture of one level made; a
    /// 2D array of 2 slices, which a guest's linear texture may ask, and a 2D texture of 2 levels,
    /// which rt makes no texture over a buffer of, nil without asking rt: no refusal counted under
    /// any of rt's kinds, and no `TextureOverBuffer` gap in the boot diagnostics.
    #[test]
    fn a_texture_over_a_buffer_is_a_2d_one_of_one_level_alone_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let buffer = device.new_buffer_of_length(64 * 64 * 4, 0);
        let buffer = buffer.expect("a buffer");
        let over = |desc: &TextureDesc| {
            let descriptor = platform.texture_descriptor(desc);
            buffer.new_texture(&descriptor, 0, 256)
        };
        let refusals = || {
            let counts = crate::answer::counts().into_iter();
            let rt_s = counts.filter(|(code, _)| code.starts_with("rt-refused-"));
            let gaps = crate::rt_platform::diag::gaps_named("TextureOverBuffer");
            (rt_s.collect::<Vec<_>>(), gaps)
        };
        let before = refusals();
        let plain = TextureDesc {
            width: 64,
            height: 4,
            ..TextureDesc::default()
        };
        assert!(over(&plain).is_some(), "a 2D texture of one level");
        let array = TextureDesc {
            texture_type: 3,
            array_length: 2,
            ..TextureDesc::default()
        };
        let levels = TextureDesc {
            mipmap_level_count: 2,
            ..plain
        };
        for desc in [array, levels] {
            assert!(over(&desc).is_none(), "{desc:?}");
        }
        assert_eq!(refusals(), before, "nothing counted");
    }

    /// A tiled texture of a format Metal makes no texture over a buffer of is nil, of one level
    /// or more, and counts the code of rt's own class of its refusal of the format
    /// (`Refusal::BufferTextureFormat`), which [`tiled_refused_code`] gives, format by format:
    /// `BC1_RGBA` compressed, `Depth16Unorm`, `Depth32Float` and `Depth32Float_Stencil8` depth,
    /// `Stencil8` and `X32_Stencil8` stencil. A colour format (`RGBA8Unorm`) has none, and the
    /// platform makes its tiled texture.
    #[test]
    fn a_tiled_texture_metal_refuses_counts_rt_s_class_of_its_refusal_on_vulkan() {
        const RGBA8_UNORM: u64 = 70;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let buffer = device.new_buffer_of_length(64 * 512, 0);
        let buffer = buffer.expect("a buffer");
        let desc = |pixel_format: u64, mipmap_level_count: u64| TextureDesc {
            pixel_format,
            width: 64,
            height: 64,
            mipmap_level_count,
            ..TextureDesc::default()
        };
        // rt's class of its refusal of the format's tiled texture of one level, as its code: rt
        // refuses the format before it asks for the index none is given here.
        let rt_s = |pixel_format: u64| {
            let d = rt_texture_descriptor(&desc(pixel_format, 1)).expect("a descriptor rt takes");
            let class = match buffer.rt().new_tiled_texture(&d, None, 0, 512) {
                Err(rt::Error::Refused(rt::Refusal::BufferTextureFormat { class, .. })) => class,
                Ok(_) => panic!("{pixel_format}: made"),
                Err(error) => panic!("{pixel_format}: {error}"),
            };
            match class {
                rt::BufferTextureClass::Compressed => TILED_REFUSED_COMPRESSED_CODE,
                rt::BufferTextureClass::Depth => TILED_REFUSED_DEPTH_CODE,
                rt::BufferTextureClass::Stencil => TILED_REFUSED_STENCIL_CODE,
                other => panic!("{pixel_format}: a class of no code, {other:?}"),
            }
        };
        let ours = |pixel_format: u64| {
            let format = crate::gpu::runtime_pixel_format(pixel_format).expect("a format rt names");
            tiled_refused_code(format)
        };
        let codes = [
            TILED_REFUSED_COMPRESSED_CODE,
            TILED_REFUSED_DEPTH_CODE,
            TILED_REFUSED_STENCIL_CODE,
        ];
        let counts = || codes.map(counted);
        let mut want = counts();
        for pixel_format in [130, 250, 252, 260, 253, 261] {
            let code = rt_s(pixel_format);
            assert_eq!(ours(pixel_format), Some(code), "{pixel_format}");
            let at = codes.iter().position(|c| *c == code);
            let at = at.expect("one of the codes");
            for levels in [1, 7] {
                let descriptor = platform.texture_descriptor(&desc(pixel_format, levels));
                let made = buffer.new_tiled_texture(&descriptor, 0, 512);
                let what = format!("{pixel_format}, {levels} levels");
                assert!(made.is_none(), "{what}");
                want[at] += 1;
                assert_eq!(counts(), want, "{what}");
            }
        }
        assert_eq!(ours(RGBA8_UNORM), None);
        let descriptor = platform.texture_descriptor(&desc(RGBA8_UNORM, 7));
        let made = buffer.new_tiled_texture(&descriptor, 0, 512);
        assert!(made.is_some(), "a colour format's");
        assert_eq!(counts(), want, "nothing counted of a colour format");
    }

    /// A buffer descriptor of `length` bytes and `options`, over `contents` where given,
    /// `no_copy` as given, with no deallocator.
    fn described(
        contents: Option<HostRange<'_>>,
        length: u64,
        no_copy: bool,
        options: u64,
    ) -> BufferDesc<'_> {
        BufferDesc {
            length,
            options: vec![OptionSet::ResourceOptions(options)],
            pinned_gpu_address: None,
            pin_block: None,
            contents,
            no_copy,
            deallocator: None,
            zero_from: None,
        }
    }

    /// A no-copy buffer Metal or rt refuses on the GPU the test holds drops its deallocator unrun
    /// before the make returns, on the caller's thread ([`let_go_unrun`]): over host memory, a
    /// Private one and one of no bytes; through a descriptor, one of fewer contents than its
    /// length, one of none, one with a deallocator that is not no-copy, and a Private one.
    #[test]
    fn a_refused_no_copy_buffer_drops_its_deallocator_unrun_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let memory = vec![0_u8; 0x1000];
        for (bytes, options) in [(&memory[..], 0x20), (&memory[..0], 0)] {
            let watch = DeallocatorWatch::new();
            let bytes = HostRange::of_slice(bytes);
            let made =
                device.new_buffer_over_host_memory(bytes, options, Some(watch.deallocator()));
            let what = format!("{options:#x}, {} bytes", bytes.len());
            assert!(made.is_none(), "{what}");
            assert!(watch.dropped_unrun_here(), "{what}");
        }
        let bytes = Some(HostRange::of_slice(&memory));
        for (what, desc) in [
            ("fewer contents", described(bytes, 0x2000, true, 0)),
            ("no contents", described(None, 64, true, 0)),
            ("not no-copy", described(bytes, 64, false, 0)),
            ("Private", described(bytes, 64, true, 0x20)),
        ] {
            let watch = DeallocatorWatch::new();
            let desc = BufferDesc {
                deallocator: Some(watch.buffer_deallocator()),
                ..desc
            };
            assert!(device.new_buffer(desc).is_none(), "{what}");
            assert!(watch.dropped_unrun_here(), "{what}");
        }
    }

    /// On the GPU the test holds, kept busy: a no-copy buffer of 17 MiB over memory of the host's
    /// own, rt's import of its pages, released while command buffers are in flight, has its
    /// deallocator run while that load still runs, once rt freed the import (the module's docs,
    /// "Imports"), with no wait for the load's later work. Under each of two loads, the test
    /// commits command buffers of buffer fills, the next as the oldest completes: 3 in flight of
    /// a GiB of fills each, as
    /// `texture::tests::released_textures_go_while_the_gpu_stays_busy_on_vulkan` keeps, and 8 in
    /// flight of one 4-byte fill each. It releases the buffer, which no work uses, once the load is
    /// in flight, and keeps the load up until the deallocator ran or `LOADED` passed. Where it did
    /// not run by then, the load stops, and the test waits up to `AFTER` more to say which it saw:
    /// the deallocator run only once the load stopped, or never.
    #[test]
    fn a_released_no_copy_buffer_is_deallocated_while_the_gpu_stays_busy_on_vulkan() {
        use std::collections::VecDeque;

        use crate::core::platform::os::{Clock as _, MonoTime};
        use crate::core::platform::types::CommandBufferStatus;
        use crate::rt_platform::RtCommandBuffer;
        // The no-copy buffer's length.
        const LEN: u64 = 17 << 20;
        // How long the load runs past the release for the deallocator. The work committed before
        // the release is at most 3 command buffers of a GiB of fills, about 0.24 s each on the
        // UHD 630, the slowest GPU the tests run on (the texture test's 60 in 14.3 s,
        // job 63591): 10 s is some 14 times theirs, for a host loaded by other tests too.
        const LOADED: Duration = Duration::from_secs(10);
        // How long the test then waits for the deallocator with the GPU idle, looking every
        // 10 ms: twice `LOADED`, so the test's waits stay near a minute for both loads.
        const AFTER: Duration = Duration::from_secs(20);
        // Each load: its name, command buffers in flight, the filled buffer's length and options,
        // and each command buffer's fills and their bytes.
        let loads = [
            (
                "3 in flight of a GiB of fills each",
                3,
                32 << 20,
                0x20,
                32,
                32 << 20,
            ),
            ("8 in flight of a 4-byte fill each", 8, 4096, 0, 1, 4),
        ];
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let queue = device.new_command_queue().expect("a command queue");
        let clock = platform.clock();
        let waited = |commands: &RtObj<RtCommandBuffer>| {
            commands.wait_until_completed();
            assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
        };
        let mut seen = Vec::new();
        let mut deallocated = true;
        for (load, depth, length, options, fills, fill) in loads {
            let filled = device.new_buffer_of_length(length, options);
            let filled = filled.expect("a buffer");
            let commit = || {
                let commands = queue.command_buffer();
                let commands = commands.expect("a command buffer");
                let encoder = commands.blit_encoder();
                let encoder = encoder.expect("a blit encoder");
                for _ in 0..fills {
                    let cmd = BlitCmd::FillBuffer {
                        buffer: &filled,
                        range: NsRange::new(0, fill),
                        value: 0x5a,
                    };
                    assert_eq!(
                        encoder.encode(cmd),
                        crate::core::platform::Encoded::RECORDED
                    );
                }
                assert_eq!(
                    encoder.encode(BlitCmd::EndEncoding),
                    crate::core::platform::Encoded::RECORDED
                );
                assert_eq!(commands.commit(), Ok(()));
                commands
            };
            // Every byte of the host's memory written, as rt's test writes its own.
            let layout = Layout::from_size_align(LEN.to_usize(), 0x10000).expect("a layout");
            // SAFETY: the layout's size is not 0.
            let memory = unsafe { std::alloc::alloc(layout) };
            assert!(!memory.is_null());
            // SAFETY: the `LEN` bytes at `memory` are the allocation's.
            unsafe { memory.write_bytes(0xa5, LEN.to_usize()) };
            let ran: Arc<OnceLock<MonoTime>> = Arc::default();
            let set = Arc::clone(&ran);
            let deallocator: NoCopyDeallocator = Box::new(move || {
                let _ = set.set(crate::os::OsClock::new().now_mono());
            });
            let pointers = counted(IMPORTS_POINTER);
            // SAFETY: the memory stays allocated until the deallocator ran, and for good where it
            // never does.
            let bytes = unsafe { HostRange::new(HostPtr::from_ptr(memory), LEN) };
            let made = device.new_buffer_over_host_memory(bytes, 0, Some(deallocator));
            let buffer = made.expect("a no-copy buffer");
            let by = match counted(IMPORTS_POINTER) > pointers {
                true => "imported by its pointer",
                false => "not imported by its pointer",
            };
            let mut flight: VecDeque<_> = (0..depth).map(|_| commit()).collect();
            let mut commits = depth;
            let released = clock.now_mono();
            drop(buffer);
            while ran.get().is_none()
                && clock.now_mono().saturating_duration_since(released) < LOADED
            {
                waited(&flight.pop_front().expect("the oldest in flight"));
                flight.push_back(commit());
                commits += 1;
            }
            let stopped = clock.now_mono();
            for commands in &flight {
                waited(commands);
            }
            let idle = clock.now_mono();
            while ran.get().is_none() && clock.now_mono().saturating_duration_since(idle) < AFTER {
                std::thread::sleep(Duration::from_millis(10));
            }
            let ms = |from: MonoTime, to: MonoTime| to.saturating_duration_since(from).as_millis();
            let what = format!("{load}, {commits} committed, {by}");
            match ran.get().copied() {
                Some(at) if at <= stopped => {
                    let after = ms(released, at);
                    seen.push(format!("{what}: deallocated {after} ms after the release"));
                }
                Some(at) => {
                    deallocated = false;
                    seen.push(format!(
                        "{what}: released only after the load stopped (after {} ms; its last \
                         command buffers completed {} ms after it stopped, {} ms after the \
                         release)",
                        ms(stopped, at),
                        ms(stopped, idle),
                        ms(released, at),
                    ));
                }
                None => {
                    deallocated = false;
                    seen.push(format!(
                        "{what}: never released (waited {} s after the load stopped)",
                        clock
                            .now_mono()
                            .saturating_duration_since(stopped)
                            .as_secs(),
                    ));
                }
            }
            if ran.get().is_some() {
                // SAFETY: the deallocator ran: rt holds no import of the memory.
                unsafe { std::alloc::dealloc(memory, layout) };
            }
        }
        let seen = seen.join("; ");
        eprintln!("{seen}");
        assert!(
            deallocated,
            "a no-copy buffer of {LEN} bytes released under load: {seen}"
        );
    }

    /// Runs `cmds` in a blit encoder of a new command buffer of `queue`, and waits for it.
    fn blit_and_wait(
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        cmds: Vec<BlitCmd<'_, RtPlatform>>,
    ) {
        blit_and_wait_of(queue, None, cmds);
    }

    /// [`blit_and_wait`], the command buffer of the process whose escaped copies are `escapes`
    /// where given (`reaches_escaped`).
    fn blit_and_wait_of(
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        escapes: Option<&crate::core::platform::command::EscapedCopies>,
        cmds: Vec<BlitCmd<'_, RtPlatform>>,
    ) {
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        if let Some(escapes) = escapes {
            commands.reaches_escaped(escapes);
        }
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        for cmd in cmds {
            assert_eq!(
                encoder.encode(cmd),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
    }

    /// The length of the deferred buffers the tests make: 128 KiB.
    const DEFERRED_LENGTH: u64 = 0x2_0000;

    /// The counts of deferred buffers made, made with their memory, made by a use itself, and
    /// gone unmade (the module's docs, "Deferred memory").
    fn deferred_counts() -> [u64; 4] {
        let codes = [
            DEFERRED.made,
            DEFERRED_MADE.made,
            DEFERRED_ON_USE_CODE,
            DEFERRED_GONE_UNMADE_CODE,
        ];
        codes.map(counted)
    }

    /// `device`'s deferred buffer of [`DEFERRED_LENGTH`] bytes.
    fn deferred(device: &RtObj<RtDevice>) -> RtObj<RtBuffer> {
        let made = device.new_deferred_buffer_of_length(DEFERRED_LENGTH, 0x20);
        made.expect("a deferred buffer")
    }

    /// On the GPU the test holds: a deferred buffer holds no memory until it is made, answering
    /// its length, NULL contents and GPU address 0; made, once, ahead of its first use, a read,
    /// it reads zeros, though a Private buffer of its length held other bytes just before it;
    /// counted as made ahead of its use, and one gone unmade counted so
    #[test]
    fn a_deferred_buffer_reads_zeros_before_any_write_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let shared = |options| {
            let made = device.new_buffer_of_length(DEFERRED_LENGTH, options);
            made.expect("a buffer")
        };
        let out = shared(0);
        let earlier = shared(0x20);
        let fill = BlitCmd::FillBuffer {
            buffer: &earlier,
            range: NsRange::new(0, DEFERRED_LENGTH),
            value: 0xab,
        };
        blit_and_wait(&queue, vec![fill]);
        drop(earlier);
        let before = deferred_counts();

        let buffer = deferred(&device);
        assert!(!buffer.memory_made());
        assert_eq!(
            (buffer.length(), buffer.gpu_address()),
            (DEFERRED_LENGTH, 0)
        );
        assert!(buffer.contents().is_null());
        assert!(buffer.make_memory(MemoryFor::Fill));
        assert!(buffer.memory_made());
        assert!(buffer.make_memory(MemoryFor::Fill), "made already");
        assert_ne!(buffer.gpu_address(), 0);
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&buffer),
            source_offset: 0,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: DEFERRED_LENGTH,
        };
        blit_and_wait(&queue, vec![copy]);
        let read_out = read(out.contents(), DEFERRED_LENGTH.to_usize());
        assert!(read_out.iter().all(|&b| b == 0), "zeros");
        drop(deferred(&device));
        let after = deferred_counts();
        let counts: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(
            counts,
            [2, 1, 0, 1],
            "made, with memory, on a use, gone unmade"
        );
    }

    /// On the GPU the test holds: a deferred buffer whose memory rt refuses, here for a length no
    /// buffer has, stays unmade, and the refusal is counted among the degradations, which a boot's
    /// check for refusals reads, and not among the measures
    #[test]
    fn a_deferred_buffer_s_refused_memory_is_a_degradation_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let mut buffer = RtBuffer::over(&device, OnceLock::new(), 0x20);
        buffer.deferred = Some(Deferred {
            length: 1 << 50,
            making: Mutex::new(()),
            export: None,
        });
        assert!(buffer.made(Some(MemoryFor::Fill)).is_none());
        assert!(buffer.rt.get().is_none());
        assert_eq!(crate::answer::degraded(DEFERRED_REFUSED_CODE), 1);
    }

    /// On the GPU the test holds: a deferred buffer whose first use writes it, a copy of two
    /// planes' bytes into it that makes its memory there, reads those bytes after, its zeroing
    /// ahead of that write; counted as made by the use itself
    #[test]
    fn a_deferred_buffer_holds_the_planes_bytes_after_a_write_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let shared = || {
            let made = device.new_buffer_of_length(DEFERRED_LENGTH, 0);
            made.expect("a Shared buffer")
        };
        let (from, out) = (shared(), shared());
        let length = DEFERRED_LENGTH.to_usize();
        // A luma plane of two thirds of the bytes, then a chroma plane, each of its own bytes.
        let luma = DEFERRED_LENGTH / 3 * 2;
        let bytes: Vec<u8> = (0..length)
            .map(|i| match i < luma.to_usize() {
                true => u8::try_from(i % 251).expect("a byte"),
                false => u8::try_from(i % 239).expect("a byte") ^ 0x5a,
            })
            .collect();
        // SAFETY: a Shared buffer's contents are mapped, `length` bytes long.
        unsafe {
            (from.contents().as_ptr::<u8>()).copy_from_nonoverlapping(bytes.as_ptr(), length)
        };
        let before = deferred_counts();

        let buffer = deferred(&device);
        assert!(!buffer.memory_made());
        let plane = |at: u64, size: u64| BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&from),
            source_offset: at,
            destination_buffer: Some(&buffer),
            destination_offset: at,
            size,
        };
        blit_and_wait(
            &queue,
            vec![plane(0, luma), plane(luma, DEFERRED_LENGTH - luma)],
        );
        assert!(buffer.memory_made(), "made by the write");
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&buffer),
            source_offset: 0,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: DEFERRED_LENGTH,
        };
        blit_and_wait(&queue, vec![copy]);
        assert!(read(out.contents(), length) == bytes, "the planes' bytes");
        let after = deferred_counts();
        let counts: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(
            counts,
            [1, 1, 1, 0],
            "made, with memory, on a use, gone unmade"
        );
    }

    /// On the GPU the test holds: a Private buffer pinned in a known block is zeroed at each
    /// placement, rt saying nothing of the block's bytes: the block's first, one over an earlier
    /// one's written bytes, one straddling them, and one past every earlier placement all read
    /// zero
    #[test]
    fn pinned_private_buffers_are_zeroed_at_each_placement_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let block = (device.rt()).take_block(rt::MemoryClass::Private, 0x10000);
        let block = block.expect("a Private block");
        let known = device.known_blocks().clone();
        let block_at = known.know(block.clone()).expect("a taken block's address");
        let queue = device.new_command_queue().expect("a command queue");
        let out = device.new_buffer_of_length(64, 0);
        let out = out.expect("a Shared buffer");
        let private = |at: u64| {
            let made = device.new_buffer(BufferDesc {
                pin_block: Some(block.id.get()),
                ..pinned(block_at + at, 0x20, None)
            });
            let made = made.expect("a Private buffer in its block");
            assert_eq!(made.gpu_address(), block_at + at);
            made
        };
        let read_back = |buffer: &RtObj<RtBuffer>| {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(buffer),
                source_offset: 0,
                destination_buffer: Some(&out),
                destination_offset: 0,
                size: 64,
            };
            blit_and_wait(&queue, vec![copy]);
            read(out.contents(), 64)
        };

        // The block's first placement.
        let first = private(0x100);
        assert_eq!(read_back(&first), [0; 64]);
        let fill = BlitCmd::FillBuffer {
            buffer: &first,
            range: NsRange::new(0, 64),
            value: 0xab,
        };
        blit_and_wait(&queue, vec![fill]);
        assert_eq!(read_back(&first), [0xab; 64]);
        drop(first);

        // Over the first one's bytes.
        let again = private(0x100);
        assert_eq!(read_back(&again), [0; 64]);
        drop(again);
        // Straddling them: some of its bytes were the first one's.
        let straddling = private(0x120);
        assert_eq!(read_back(&straddling), [0; 64]);
        // Past every placement.
        let past = private(0x1000);
        assert_eq!(read_back(&past), [0; 64]);
        drop((straddling, past));
        assert!(known.forget(block.id).is_some());
    }

    /// On the GPU the test holds: every way a Private buffer, or a Managed one's device copy, gets
    /// its memory is a block for buffers alone, as rt says where the library takes it: a Private
    /// buffer of its own memory and a deferred one, a Managed one of its own memory, a no-copy
    /// Managed one whose copy lies in no known block, named or not, and one whose copy lies at its
    /// pin in the guest's block, taken so, in which rt makes no heap while its handle is held. A
    /// heap's memory is not such a block.
    #[test]
    fn a_buffer_s_card_memory_is_a_block_for_buffers_alone_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let refuses = |block, offset, len| {
            let heap = rt::HeapRange { block, offset, len };
            match device.rt().new_heap_buffer(heap, 0, 64) {
                Ok(_) => false,
                Err(rt::Error::Refused(rt::Refusal::BuffersOnlyBlock { .. })) => true,
                Err(error) => panic!("{error}"),
            }
        };
        // The card's blocks the library took since the last ask, each for buffers alone or not.
        let taken = || {
            let taken = TAKEN_HERE.take().into_iter();
            let private = taken.filter(|(class, _)| *class == rt::MemoryClass::Private);
            private.map(|(_, alone)| alone).collect::<Vec<bool>>()
        };
        taken();
        let own = |options| {
            let made = device.new_buffer_of_length(DEFERRED_LENGTH, options);
            made.expect("a buffer")
        };
        let _private = own(0x20);
        assert_eq!(taken(), [true], "a Private buffer's own memory");
        let late = deferred(&device);
        assert!(late.make_memory(MemoryFor::Fill));
        assert_eq!(taken(), [true], "a deferred buffer's memory");
        let managed = own(MANAGED << 4);
        let copies = usize::from(managed.gpu_copy_apart());
        assert_eq!(taken(), vec![true; copies], "a Managed buffer's own copy");

        let guest = device.rt();
        let guest = guest.take_buffer_block(rt::MemoryClass::Private, 0x10000);
        let guest = guest.expect("a Private block for buffers");
        assert!(refuses(guest.id, 0, 0x1000), "the guest's block");
        let known = device.known_blocks().clone();
        let guest_at = known.know(guest.clone()).expect("a taken block's address");
        let (pages, _) = test_pages(&device, 1);
        // The guest names the block its copy lies in; one that names none, or no address, and one
        // whose address lies in no known block, get a copy of the library's own.
        let ways = [
            (
                "in the guest's block",
                Some((guest_at + 0x100, Some(guest.id))),
            ),
            ("naming no block", Some((guest_at + 0x100, None))),
            ("in no known block", Some((1 << 44, Some(guest.id)))),
            ("at no address", None),
        ];
        for (n, (way, pin)) in ways.into_iter().enumerate() {
            // SAFETY: the test's pages, never freed.
            let bytes = unsafe { HostRange::new(pages, 64) };
            let desc = BufferDesc {
                pinned_gpu_address: pin.map(|(at, _)| at),
                pin_block: pin.and_then(|(_, block)| block).map(rt::BlockId::get),
                ..pinned(0, MANAGED << 4, Some(bytes))
            };
            let made = device.new_buffer(desc);
            let made = made.expect("a Managed buffer over the pages");
            if !made.gpu_copy_apart() {
                println!("{way}: the GPU reads the pages, and no copy is made");
                continue;
            }
            let at_its_pin = pin.is_some_and(|(at, _)| made.gpu_address() == at);
            assert_eq!(at_its_pin, n == 0, "{way}");
            assert_eq!(taken(), vec![true; usize::from(!at_its_pin)], "{way}");
        }

        let heap = take(
            &device,
            "test",
            rt::MemoryClass::Private,
            0x10000,
            BlockHolds::Anything,
        );
        let heap = heap.expect("a Private block for anything");
        assert_eq!(taken(), [false], "a heap's own block");
        assert!(!refuses(heap.id, 0, 0x1000), "a heap's own block");
        assert!(known.forget(guest.id).is_some());
    }

    /// On the GPU the test holds: once the wait for ready Shared memory ends, rt holds a unit of 16
    /// MiB no block lies in, though the takes ahead of it left none, so the next take makes nothing
    #[test]
    fn shared_memory_is_ready_after_the_wait_for_it_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let unit = rt::MemoryClass::Shared.block_len();
        let scratch = || (device.new_scratch_buffer_of_length(unit, 0)).expect("a scratch buffer");
        let taken: Vec<_> = (0..4).map(|_| scratch()).collect();
        assert!(device.wait_shared_ready(std::time::Duration::from_secs(10)));
        assert!(device.rt().counters().gauges().shared_idle_bytes >= unit);
        let made = pool_allocations_here();
        let next = scratch();
        assert_eq!(pool_allocations_here(), made, "the next take makes nothing");
        drop((taken, next));
    }

    /// Once its pages are mapped, a write to each page of a scratch buffer waits for nothing: on the
    /// GPU the test holds, in 16 MiB nobody touched, it faults on fewer than one page in 64, where a
    /// driver that maps 16 at a fault takes one in 16. Such a fault beside a make of the driver's can
    /// hold every vCPU (`os/linux/first_touch.rs`). No claim for a CPU device, whose memory is the
    /// process's own.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_scratch_buffer_s_mapped_pages_take_writes_without_a_fault_on_vulkan() {
        const PAGE: usize = 4 << 10;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let raw = device.rt().raw();
        // SAFETY: the instance and physical device are rt's, read only, while the device lives.
        let properties =
            unsafe { (raw.instance).get_physical_device_properties(raw.physical_device) };
        if properties.device_type == ash::vk::PhysicalDeviceType::CPU {
            return;
        }
        let faults = || {
            // SAFETY: `rusage` is plain numbers, all zeros valid, and the call fills it.
            unsafe {
                let mut usage: libc::rusage = std::mem::zeroed();
                assert_eq!(libc::getrusage(libc::RUSAGE_THREAD, &mut usage), 0);
                usage.ru_minflt + usage.ru_majflt
            }
        };
        let len = rt::MemoryClass::Shared.block_len();
        let piece = (device.new_scratch_buffer_of_length(len, 0)).expect("a scratch buffer");
        piece.map_pages();
        let first = piece.contents().as_ptr::<u8>();
        assert!(!first.is_null());
        let before = faults();
        for at in (0..len.to_usize()).step_by(PAGE) {
            // SAFETY: a byte of the buffer, which nothing else uses.
            unsafe { first.add(at).write_volatile(1) };
        }
        let took = faults() - before;
        let pages = len.to_usize() / PAGE;
        assert!(
            took < i64::try_from(pages / 64).unwrap(),
            "{took} faults over {pages} pages"
        );
    }

    /// On the GPU the test holds: a scratch buffer is a Shared buffer of the length asked,
    /// answering its options, its bytes mapped and none of them zeroed, where
    /// `new_buffer_of_length`'s all read zero, zeroed ([`own`]); a Private one is made as
    /// `new_buffer_of_length` makes it, so; Metal's refusals nil.
    #[test]
    fn scratch_buffers_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let zeroed = || device.rt().counters().metrics().bytes_zeroed;
        let scratch = |length, options| device.new_scratch_buffer_of_length(length, options);

        let before = zeroed();
        let buffer = scratch(100_000, 0).expect("a Shared scratch buffer");
        assert_eq!(
            (
                buffer.length(),
                buffer.storage_mode(),
                buffer.resource_options()
            ),
            (100_000, 0, 0x200)
        );
        assert_ne!(buffer.contents(), HostPtr::NULL);
        assert_ne!(buffer.gpu_address(), 0);
        assert_eq!(zeroed(), before, "a scratch buffer's bytes are not zeroed");

        let before = zeroed();
        let plain = device.new_buffer_of_length(100_000, 0);
        let plain = plain.expect("a Shared buffer");
        assert!(
            zeroed() >= before + 100_000,
            "a new buffer's bytes are zeros"
        );
        assert!(read(plain.contents(), 100_000).iter().all(|&b| b == 0));

        let before = zeroed();
        let private = scratch(4096, 0x20).expect("a Private scratch buffer");
        assert_eq!(
            (private.storage_mode(), private.contents()),
            (2, HostPtr::NULL)
        );
        assert!(
            zeroed() >= before + 4096,
            "a Private one is made as any, its bytes zeros"
        );

        assert!(scratch(0, 0).is_none() && scratch(64, 0x30).is_none());
    }

    /// A take that no free range fits makes its allocation on its own thread, which the device's
    /// `BlockMappings` counts there ([`pool_allocations_here`]), on the GPU the test holds: a
    /// take of 64 KiB lands in the Shared allocation the device made as it was made, and makes
    /// none; one of 40 MiB, longer than the pool's 16 MiB allocations, makes one of its own on
    /// the thread that takes it, and none on any other.
    #[test]
    fn a_take_counts_the_pool_s_allocation_it_made_on_its_own_thread_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let taken = |length| {
            let before = pool_allocations_here();
            let shared = rt::MemoryClass::Shared;
            let block = take(&device, "test", shared, length, BlockHolds::Buffers);
            let made = pool_allocations_here() - before;
            (block.expect("a Shared block"), made)
        };
        let (small, made) = taken(64 << 10);
        assert_eq!(made, 0, "a take a free range fits makes no allocation");
        let here = pool_allocations_here();
        let (long, made) = std::thread::scope(|s| {
            (s.spawn(|| taken(40 << 20)).join()).expect("the other thread's take")
        });
        assert_eq!(
            (made, pool_allocations_here()),
            (1, here),
            "a long take makes its allocation on its own thread, counted there alone"
        );
        drop((small, long));
    }

    /// On a device the platform made under a host-memory limit
    /// ([`RtPlatform::set_host_memory_limit`]), on the GPU the test holds: Shared buffers of
    /// 48 MiB, each longer than the pool's 16 MiB allocations and so in one of its own, are made
    /// until rt refuses one as it would take the host memory the device holds past the limit
    /// (rt's `Limit::HostMemory`). rt's charge of that memory (`Gauges::host_bytes`) never passes
    /// the limit; the nil is for memory ([`NilCause::Memory`]), as Metal's where its memory runs
    /// out, and counted once under rt's refused limits; and once a buffer made is released, one
    /// of its length is made again.
    #[test]
    fn a_shared_buffer_past_the_host_memory_limit_is_nil_for_memory_on_vulkan() {
        const LIMIT: u64 = 256 << 20;
        const LEN: u64 = 48 << 20;
        let platform = RtPlatform::new();
        platform.set_host_memory_limit(Some(LIMIT));
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let shared = || BufferDesc {
            length: LEN,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
            contents: None,
            no_copy: false,
            deallocator: None,
            zero_from: None,
        };
        let make = || device.new_buffer_or_cause(shared());
        let charge = || device.rt().counters().gauges().host_bytes;
        let limit = RtRefusal::Limit.code();
        let before = counted(limit);
        let most = usize::try_from(LIMIT / LEN).unwrap();
        let mut made = Vec::new();
        let refused = loop {
            assert!(
                made.len() <= most,
                "{} buffers of {LEN} bytes made under a limit of {LIMIT}",
                made.len()
            );
            let buffer = make();
            assert!(charge() <= LIMIT, "rt's charge {} past {LIMIT}", charge());
            assert_eq!(device.memory_room(), Some(LIMIT - charge()));
            match buffer {
                Ok(buffer) => made.push(buffer),
                Err(cause) => break cause,
            }
        };
        println!(
            "{} buffers of {LEN} bytes made, rt's charge {}",
            made.len(),
            charge()
        );
        assert_eq!(refused, NilCause::Memory);
        assert!(!made.is_empty(), "the limit held no buffer of {LEN} bytes");
        assert_eq!(counted(limit), before + 1);
        drop(made.pop());
        // The released buffer's allocation goes idle, which rt frees before it refuses a take.
        let mut again = None;
        for _ in 0..1000 {
            if let Ok(buffer) = make() {
                again = Some(buffer);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            again.is_some(),
            "a buffer of {LEN} bytes made again in 10 s"
        );
        assert!(charge() <= LIMIT, "rt's charge {} past {LIMIT}", charge());
        drop((again, made));
    }

    /// Textures over the planes of a two-plane surface a Shared buffer stands for, on the GPU the
    /// test holds: each reads its plane's texels at the plane's offset and rows, the CPU's writes
    /// after it was made among them. Of the surface's facts, Metal's answers: a plane past 0 of a
    /// surface without planes is Metal's refusal, counted, and a plane past the last nil; a
    /// `YCBCR8_420_2P` over the wrong OSType, and a texture of either 4:2:0 format over
    /// plane 1, are unbuilt, counted. A `YCBCR10_420_2P` texture over
    /// plane 0 of an `'x420'` surface with no matrix and of one of BT.709 that one is rt's texture
    /// over both planes, answering its descriptor, or on a device whose limits hold no
    /// second-plane array rt's gap, counted, and the test says so; without facts the texture is
    /// the buffer's. The two-plane XR10 format
    /// (`RGB10A8_2P_XR10`) over plane 0 of a `'b3a8'` surface's two planes is rt's texture over
    /// both, of render-target and shader-read usage (0x5), the guest's: it answers its
    /// descriptor, and a copy out of it moves plane 0's colour words; of shader-write usage
    /// (0x3) and Metal's unknown usage (0) it is rt's gap `TextureOverBuffer`, counted; over
    /// plane 1 it is unbuilt, counted.
    #[test]
    fn textures_over_surface_planes_on_vulkan() {
        use crate::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use crate::core::platform::resource::Texture as _;
        use crate::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize};
        use crate::core::platform::values::SurfaceFacts;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let queue = device.new_command_queue().expect("a command queue");
        let of = |length| {
            let made = device.new_buffer_of_length(length, 0);
            made.expect("a Shared buffer")
        };
        // An 8 x 4 'x420' surface: plane 0, of 16-bit luma, 32 bytes in, and plane 1, of 2 x
        // 16-bit chroma, after it, rows 32 bytes apart.
        let surface = of(4096);
        let facts = SurfaceFacts {
            pixel_format: 0x7834_3230,
            plane_count: 2,
            width: 8,
            height: 4,
            chroma_offset: 160,
            chroma_bytes_per_row: 32,
            ycbcr_matrix: None,
        };
        let plane = |plane, offset, facts| SurfacePlane {
            plane,
            offset,
            bytes_per_row: 32,
            planar: true,
            facts,
        };
        let descriptor = |pixel_format, width, height| {
            platform.texture_descriptor(&TextureDesc {
                pixel_format,
                width,
                height,
                usage: 0x1,
                ..TextureDesc::default()
            })
        };
        let over = |desc: RtObj<TextureFields>, at: SurfacePlane| {
            surface.new_texture_over_surface_plane(&desc, at)
        };
        // R16Unorm and RG16Unorm.
        let luma = over(descriptor(20, 8, 4), plane(0, 32, Some(facts)));
        let chroma = over(descriptor(60, 4, 2), plane(1, 160, Some(facts)));
        let (luma, chroma) = (
            luma.expect("a texture over plane 0"),
            chroma.expect("a texture over plane 1"),
        );

        // The planes' texels as the GPU reads them, each row's 16 bytes packed.
        let out = of(96);
        let gpu_texels = || {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let encoder = made.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            for (texture, (width, height), at) in [(&luma, (8, 4), 0), (&chroma, (4, 2), 64)] {
                let cmd = BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(texture),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::default(),
                    source_size: MtlSize::new(width, height, 1),
                    destination_buffer: Some(&out),
                    destination_offset: at,
                    destination_bytes_per_row: 16,
                    destination_bytes_per_image: 16 * height,
                    options: None,
                };
                assert_eq!(
                    encoder.encode(cmd),
                    crate::core::platform::Encoded::RECORDED
                );
            }
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
            assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
            read(out.contents(), 96)
        };
        // Writes the surface's bytes from `seed`: its planes' texels, each row's packed.
        let fill = |seed: u8| {
            let bytes: Vec<u8> = (0..4096_usize)
                .map(|i| u8::try_from(i % 251).expect("a byte").wrapping_add(seed))
                .collect();
            // SAFETY: a Shared buffer's contents are mapped, 4096 bytes long.
            unsafe {
                let at = surface.contents().as_ptr::<u8>();
                at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            let rows = |offset: usize, count: usize| -> Vec<u8> {
                (0..count)
                    .flat_map(|row| bytes[offset + 32 * row..][..16].to_vec())
                    .collect()
            };
            [rows(32, 4), rows(160, 2)].concat()
        };
        let texels = fill(3);
        assert_eq!(gpu_texels(), texels);
        let texels = fill(101);
        assert_eq!(gpu_texels(), texels);

        // Surface textures over a Shared buffer of rt's own are in place: no copy is counted.
        let diag = crate::rt_platform::diag::surface_texture::<RtObj<RtTexture>>;
        let (copies, copy_bytes) = (
            crate::rt_platform::diag::SURFACE_PLANE_COPIES_CODE,
            crate::rt_platform::diag::SURFACE_PLANE_COPY_BYTES_CODE,
        );
        diag(&luma, (0x5a00_0001, 0));
        diag(&chroma, (0x5a00_0001, 1));
        let before = (counted(copies), counted(copy_bytes));
        assert_eq!(gpu_texels(), texels);
        assert_eq!((counted(copies), counted(copy_bytes)), before);

        // Over a buffer in an imported block, rt copies a texture into an image of its own at each
        // submission that uses it: counted once a committed command buffer where it is a surface
        // texture, with its rows' bytes, 32 apart times 4; not before the decoder noted it as one.
        let layout = Layout::from_size_align(0x10000, 0x10000).expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        for i in 0..4096 {
            // SAFETY: within the allocation.
            unsafe { memory.add(i).write(u8::try_from(i % 239).expect("a byte")) };
        }
        let at = memory.expose_provenance();
        let free: NoCopyDeallocator = Box::new(move || {
            // SAFETY: allocated above with `layout`, and freed once, as rt lets the import go.
            unsafe { std::alloc::dealloc(std::ptr::with_exposed_provenance_mut(at), layout) }
        });
        // SAFETY: the memory stays allocated until the deallocator runs.
        let bytes = unsafe { HostRange::new(HostPtr::from_ptr(memory), 4096) };
        let made = device.new_buffer_over_host_memory(bytes, 0, Some(free));
        let imported = made.expect("a no-copy buffer");
        let made = imported
            .new_texture_over_surface_plane(&descriptor(20, 8, 4), plane(0, 32, Some(facts)));
        let luma = made.expect("a texture over an import's plane 0");
        let copied = || {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let encoder = made.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            // Twice, which counts once.
            for _ in 0..2 {
                let cmd = BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(&luma),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::default(),
                    source_size: MtlSize::new(8, 4, 1),
                    destination_buffer: Some(&out),
                    destination_offset: 0,
                    destination_bytes_per_row: 16,
                    destination_bytes_per_image: 64,
                    options: None,
                };
                assert_eq!(
                    encoder.encode(cmd),
                    crate::core::platform::Encoded::RECORDED
                );
            }
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
            assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
            read(out.contents(), 64)
        };
        let rows: Vec<u8> = (0..4_usize)
            .flat_map(|row| {
                (32 + 32 * row..48 + 32 * row).map(|i| u8::try_from(i % 239).expect("a byte"))
            })
            .collect();
        assert_eq!(copied(), rows);
        assert_eq!((counted(copies), counted(copy_bytes)), before);
        diag(&luma, (0x5a00_0002, 0));
        assert_eq!(copied(), rows);
        assert_eq!(
            (counted(copies), counted(copy_bytes)),
            (before.0 + 1, before.1 + 128)
        );

        let (metal, unbuilt) = (RtRefusal::Refused.code(), Unbuilt::IosurfaceTexture.code());
        let before = (counted(metal), counted(unbuilt));
        let lone = SurfaceFacts {
            plane_count: 0,
            chroma_offset: 0,
            chroma_bytes_per_row: 0,
            ..facts
        };
        let lone = SurfacePlane {
            planar: false,
            ..plane(1, 0, Some(lone))
        };
        assert!(over(descriptor(20, 8, 4), lone).is_none());
        assert_eq!(counted(metal), before.0 + 1);
        assert!(over(descriptor(20, 8, 4), plane(2, 160, Some(facts))).is_none());
        // YCBCR8_420_2P over 'x420', and YCBCR10_420_2P over plane 1.
        assert!(over(descriptor(500, 8, 4), plane(0, 32, Some(facts))).is_none());
        assert!(over(descriptor(505, 4, 2), plane(1, 160, Some(facts))).is_none());
        assert_eq!(
            (counted(metal), counted(unbuilt)),
            (before.0 + 1, before.1 + 2)
        );
        // YCBCR10_420_2P over plane 0 of the 'x420' surface with no matrix, and of one of BT.709,
        // is rt's texture over both planes (`ycbcr_conversion`), or rt's gap on a device whose
        // limits hold no second-plane array.
        let bt709 = SurfaceFacts {
            ycbcr_matrix: Some(SurfaceMatrix::Itu709),
            ..facts
        };
        let (gap, named) = (RtRefusal::Gap.code(), "YCbCrPlanes");
        let gaps = || crate::rt_platform::diag::gaps_named(named);
        for (matrix, at) in [("no matrix", facts), ("BT.709", bt709)] {
            let before_gap = (counted(gap), gaps());
            match over(descriptor(505, 8, 4), plane(0, 32, Some(at))) {
                Some(made) => assert_eq!(
                    (made.pixel_format(), made.width(), made.height()),
                    (505, 8, 4),
                    "505 over plane 0 of a surface of {matrix}: its descriptor"
                ),
                None => {
                    assert_eq!(
                        (counted(gap), gaps()),
                        (before_gap.0 + 1, before_gap.1 + 1),
                        "505 over plane 0 of a surface of {matrix}: refused as rt's gap"
                    );
                    eprintln!(
                        "SKIPPED 505 ({matrix}): the device holds no second-plane array; refused, \
                         counted"
                    );
                }
            }
        }
        assert_eq!(counted(unbuilt), before.1 + 2);
        let video = SurfaceFacts {
            pixel_format: u32::from_be_bytes(*b"420v"),
            ..facts
        };
        assert!(over(descriptor(500, 4, 2), plane(1, 160, Some(video))).is_none());
        assert_eq!(counted(unbuilt), before.1 + 3, "500 over plane 1");
        assert!(over(descriptor(20, 8, 4), plane(0, 32, None)).is_some());

        // RGB10A8_2P_XR10 over a 'b3a8' surface's two planes: plane 0, 8 x 4 colour words, 32
        // bytes in, rows 32 apart, and plane 1, 8 x 4 alpha bytes, where the facts place it.
        let b3a8 = SurfaceFacts {
            pixel_format: u32::from_be_bytes(*b"b3a8"),
            ..facts
        };
        let xr10 = |usage| {
            platform.texture_descriptor(&TextureDesc {
                pixel_format: 550,
                width: 8,
                height: 4,
                usage,
                ..TextureDesc::default()
            })
        };
        let made = over(xr10(0x5), plane(0, 32, Some(b3a8)));
        let made = made.expect("an RGB10A8_2P_XR10 texture over the surface's planes");
        assert_eq!(
            (made.pixel_format(), made.width(), made.height()),
            (550, 8, 4),
            "its descriptor"
        );
        // A copy out of it moves its colour words alone, as Metal's does: plane 0's.
        let words = of(128);
        let made_cb = queue.command_buffer();
        let made_cb = made_cb.expect("a command buffer");
        let encoder = made_cb.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        let cmd = BlitCmd::CopyTextureToBuffer {
            source_texture: Some(&made),
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::default(),
            source_size: MtlSize::new(8, 4, 1),
            destination_buffer: Some(&words),
            destination_offset: 0,
            destination_bytes_per_row: 32,
            destination_bytes_per_image: 128,
            options: None,
        };
        assert_eq!(
            encoder.encode(cmd),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(made_cb.commit(), Ok(()));
        made_cb.wait_until_completed();
        assert_eq!(made_cb.status(), CommandBufferStatus::COMPLETED);
        let surface_bytes = read(surface.contents(), 4096);
        let plane_0: Vec<u8> = (0..4_usize)
            .flat_map(|row| surface_bytes[32 + 32 * row..][..32].to_vec())
            .collect();
        assert_eq!(
            read(words.contents(), 128),
            plane_0,
            "plane 0's colour words"
        );
        // Shader-write usage, and Metal's unknown usage, which takes it, are rt's gap; over plane
        // 1 the texture is unbuilt.
        let (gap, named) = (RtRefusal::Gap.code(), "TextureOverBuffer");
        let gaps = || crate::rt_platform::diag::gaps_named(named);
        let before = (counted(gap), gaps(), counted(unbuilt));
        assert!(over(xr10(0x3), plane(0, 32, Some(b3a8))).is_none());
        assert!(over(xr10(0x0), plane(0, 32, Some(b3a8))).is_none());
        assert_eq!(
            (counted(gap), gaps(), counted(unbuilt)),
            (before.0 + 2, before.1 + 2, before.2),
            "shader write and unknown usage: rt's gap"
        );
        assert!(over(xr10(0x5), plane(1, 160, Some(b3a8))).is_none());
        assert_eq!(counted(unbuilt), before.2 + 1, "over plane 1: unbuilt");
    }

    /// The converted formats of 4:2:0, 4:2:2 and 4:4:4 at 8 and 10 bits take a range and a matrix
    /// over the surfaces of their own two OSTypes, and over no other, and their `_sRGB` twins
    /// (520, 522, 523, 525, 526, 527) over every surface what they take (`ycbcr_conversion`); a
    /// packed one and 4:2:2's codes, which rt holds as no planes, take none, with no GPU.
    #[test]
    fn srgb_twins_take_their_formats_range_and_matrix() {
        use metal2vulkan::metal::PixelFormat as P;
        let matrices = [
            None,
            Some(SurfaceMatrix::Itu601),
            Some(SurfaceMatrix::Itu709),
            Some(SurfaceMatrix::Itu2020),
            Some(SurfaceMatrix::P3D65),
        ];
        let pairs = [
            (P::YCBCR84202P, P::YCBCR84202PSRGB, 520, [b"420v", b"420f"]),
            (P::YCBCR84442P, P::YCBCR84442PSRGB, 523, [b"444v", b"444f"]),
            (
                P::YCBCR104202P,
                P::YCBCR104202PSRGB,
                525,
                [b"x420", b"xf20"],
            ),
            (P::YCBCR84222P, P::YCBCR84222PSRGB, 522, [b"422v", b"422f"]),
            (
                P::YCBCR104222P,
                P::YCBCR104222PSRGB,
                526,
                [b"x422", b"xf22"],
            ),
            (
                P::YCBCR104442P,
                P::YCBCR104442PSRGB,
                527,
                [b"x444", b"xf44"],
            ),
        ];
        for os_type in pairs.iter().flat_map(|(_, _, _, own)| *own) {
            for ycbcr_matrix in matrices {
                let facts = SurfaceFacts {
                    pixel_format: u32::from_be_bytes(*os_type),
                    plane_count: 2,
                    width: 4,
                    height: 2,
                    chroma_offset: 512,
                    chroma_bytes_per_row: 256,
                    ycbcr_matrix,
                };
                for (format, twin, raw, own) in pairs {
                    assert_eq!(P::try_from(raw), Ok(twin));
                    let taken = ycbcr_conversion(twin, &facts);
                    assert_eq!(taken, ycbcr_conversion(format, &facts));
                    let made = own.contains(&os_type) && ycbcr_matrix != Some(SurfaceMatrix::P3D65);
                    assert_eq!(
                        taken.is_some(),
                        made,
                        "{raw} over {os_type:?} of {ycbcr_matrix:?}"
                    );
                }
                for unheld in [P::YCBCR104202PPACKED, P::RGB104222P] {
                    assert_eq!(ycbcr_conversion(unheld, &facts), None);
                }
            }
        }
    }

    /// `YCBCR8_420_2P` (500) over an 8-bit 4:2:0 surface, `'420v'` or `'420f'`, takes the
    /// surface's range and its matrix, BT.601 where it has none and BT.709 for SMPTE 240M, as rt's
    /// texture over both planes (`ycbcr_conversion`), with no GPU: over a surface of another OSType,
    /// or of a matrix rt has no value of, it takes none and stays unbuilt.
    #[test]
    fn eight_bit_4_2_0_surfaces_map_to_ycbcr8_420_2p() {
        use metal2vulkan::metal::PixelFormat as P;
        let facts = |os_type: &[u8; 4], ycbcr_matrix| SurfaceFacts {
            pixel_format: u32::from_be_bytes(*os_type),
            plane_count: 2,
            width: 4,
            height: 2,
            chroma_offset: 512,
            chroma_bytes_per_row: 256,
            ycbcr_matrix,
        };
        let (video, full) = (rt::YCbCrRange::Video, rt::YCbCrRange::Full);
        let matrices = [
            (None, rt::YCbCrMatrix::Bt601),
            (Some(SurfaceMatrix::Itu601), rt::YCbCrMatrix::Bt601),
            (Some(SurfaceMatrix::Itu709), rt::YCbCrMatrix::Bt709),
            (Some(SurfaceMatrix::Smpte240M1995), rt::YCbCrMatrix::Bt709),
            (Some(SurfaceMatrix::Itu2020), rt::YCbCrMatrix::Bt2020),
        ];
        for (os_type, range) in [(b"420v", video), (b"420f", full)] {
            for (matrix, read_as) in matrices {
                assert_eq!(
                    ycbcr_conversion(P::YCBCR84202P, &facts(os_type, matrix)),
                    Some((range, read_as)),
                    "{os_type:?} of {matrix:?}"
                );
            }
        }
        for (os_type, matrix) in [
            (b"444f", None),
            (b"x420", None),
            (b"420v", Some(SurfaceMatrix::Other)),
            (b"420f", Some(SurfaceMatrix::P3D65)),
        ] {
            assert_eq!(
                ycbcr_conversion(P::YCBCR84202P, &facts(os_type, matrix)),
                None,
                "{os_type:?} of {matrix:?}"
            );
        }
    }

    /// Textures of the fifteen two-plane YCbCr formats rt holds as their planes, over plane 0 of a
    /// 4 x 2 surface a Shared buffer stands for, on the GPU the test holds: `YCBCR8_420_2P` over
    /// `'420v'` and `'420f'` with no matrix, BT.601, BT.709 and BT.2020, `RGB10_420_2P` over an
    /// `'x420'` one of BT.2020 and an `'xf20'` one with no matrix, `RGB8_420_2P` over a
    /// `'420f'` surface, `RGB8_444_2P` over a `'444v'` one of BT.709, `YCBCR8_444_2P` over a
    /// `'444f'` one with no matrix, and `YCBCR10_420_2P` over an `'x420'` one of BT.2020, an
    /// `'xf20'` one with no matrix and an `'x420'` one with no matrix, `YCBCR10_422_2P` over an
    /// `'x422'` one of BT.709 and an `'xf22'` one with no matrix, `YCBCR10_444_2P` over an `'x444'`
    /// one with no matrix and an `'xf44'` one of BT.2020, `YCBCR8_422_2P` over a `'422v'` one of
    /// BT.709 and a `'422f'` one with no matrix, and the `_sRGB` twins of the converted formats over one each. Each is made, answers its
    /// descriptor, carries the surface's range and matrix in its word, BT.601 where the surface has
    /// none (`ycbcr_conversion`), and a kernel's nearest samples read Metal's texels of its planes
    /// (metal2vulkan's `bind::ycbcr_convert`, measured): a format of codes red Cr, green Y and blue
    /// Cb, 8-bit ones exactly and ten-bit ones within a step of the kernel's 8-bit packing; a
    /// converted one its conversion, a twin's decoded by the sRGB curve, within such a step. A converted format over a surface whose
    /// OSType or matrix has no value here stays unbuilt, counted; a format of codes is made over
    /// either, its word video range and BT.601 where the surface's have no value. On a device whose
    /// limits hold no second-plane array rt refuses each make, counted as its gap, and the test
    /// says so. With a sample and a fill on the same copy, only the fill's chunk is merged back. A
    /// render pass writes both planes.
    #[test]
    fn ycbcr_textures_over_a_surface_s_luma_plane_on_vulkan() {
        use metal2vulkan::metal::resource_word::TextureWord;

        use super::super::copied::{BYTES_CODES, CHUNK};
        use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use crate::core::platform::resource::{Library as _, Texture as _};
        use crate::core::platform::types::{ClearColor, MtlSize};
        use crate::core::platform::values::{AttachmentDesc, RenderPassDesc, SamplerDesc};
        const SAMPLE: &[u8] = include_bytes!("../../../../tests/shaders/compute_sample.metallib");
        /// The surface's rows, of either plane, and its chroma plane's first byte.
        const ROW: u64 = 256;
        const CHROMA_AT: u64 = 2 * ROW;
        /// A fill between the planes on a two-page copy, in its first 4 KiB chunk.
        const FILL_AT: u64 = 2048;
        /// Each column's luma code, every row alike, and the chroma plane's one Cb and Cr pair,
        /// of 8 bits and of 10.
        const LUMA: [[u16; 4]; 2] = [[16, 100, 180, 235], [64, 400, 720, 940]];
        const CHROMA: [[u16; 2]; 2] = [[90, 200], [360, 800]];

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let shared = |length: u64| {
            let made = device.new_buffer_of_length(length, 0);
            made.expect("a Shared buffer")
        };
        let library = device.new_library(SAMPLE);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("sample_k");
        let function = function.expect("a function of the table");
        let state = device.new_compute_pipeline_state_for_function(Some(&function));
        let state = state.expect("a compute state").expect("a compute state");
        // Metal's default: nearest filters, clamped to the edge.
        let sampler = device.new_sampler_state(&SamplerDesc::default());
        let sampler = sampler.expect("a sampler state");
        // `sample_k`'s 8 samples, packed: column 0's left of the texture, then each column's centre
        // of the middle row. Where asked, fill 64 bytes in the same command buffer.
        let sampled = |texture: &RtObj<RtTexture>, fill: Option<&RtObj<RtBuffer>>| -> Vec<u32> {
            let out = shared(32);
            let cb = queue.command_buffer();
            let cb = cb.expect("a command buffer");
            let encoder = cb.compute_encoder();
            let encoder = encoder.expect("a compute encoder");
            let cmds = [
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state),
                },
                ComputeCmd::SetTextures {
                    textures: &[Some(texture)],
                    range: NsRange::new(0, 1),
                },
                ComputeCmd::SetSamplerStates {
                    samplers: &[Some(&sampler)],
                    range: NsRange::new(0, 1),
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&out)],
                    offsets: &[0],
                    range: NsRange::new(0, 1),
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(8, 1, 1),
                    threads_per_threadgroup: MtlSize::new(8, 1, 1),
                },
                ComputeCmd::EndEncoding,
            ];
            for cmd in cmds {
                let encoded = encoder.encode(cmd);
                encoded.go_on();
            }
            if let Some(buffer) = fill {
                let blit = cb.blit_encoder().expect("a blit");
                let fill = BlitCmd::FillBuffer {
                    buffer,
                    range: NsRange::new(FILL_AT, 64),
                    value: 0x55,
                };
                for cmd in [fill, BlitCmd::EndEncoding] {
                    assert_eq!(blit.encode(cmd), crate::core::platform::Encoded::RECORDED);
                }
            }
            assert_eq!(cb.commit(), Ok(()));
            cb.wait_until_completed();
            let bytes = read(out.contents(), 32);
            let (words, _) = bytes.as_chunks::<4>();
            words.iter().map(|&w| u32::from_le_bytes(w)).collect()
        };
        // A surface of `os_type` and `matrix` for a format of `bits`-bit codes, its chroma plane
        // `chroma_width` pairs wide and `chroma_height` high: the buffer that stands for it and its
        // facts.
        let surface = |os_type: &[u8; 4], matrix, bits: u32, (chroma_width, chroma_height)| {
            let buffer = shared(4096);
            let ten = usize::from(bits == 10);
            let mut bytes = vec![0u8; 4096];
            let mut put = |at: u64, code: u16| {
                let at = at.to_usize();
                match ten {
                    1 => bytes[at..at + 2].copy_from_slice(&(code << 6).to_le_bytes()),
                    _ => bytes[at] = u8::try_from(code).expect("a byte code"),
                }
            };
            let unit = 1 + ten.to_u64();
            for y in 0..2 {
                for (x, &code) in (0..).zip(&LUMA[ten]) {
                    put(y * ROW + x * unit, code);
                }
            }
            for y in 0..chroma_height {
                for x in 0..chroma_width {
                    let at = CHROMA_AT + y * ROW + 2 * x * unit;
                    put(at, CHROMA[ten][0]);
                    put(at + unit, CHROMA[ten][1]);
                }
            }
            // SAFETY: a Shared buffer's contents are mapped, 4096 bytes long.
            unsafe {
                let at = buffer.contents().as_ptr::<u8>();
                at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            let facts = SurfaceFacts {
                pixel_format: u32::from_be_bytes(*os_type),
                plane_count: 2,
                width: 4,
                height: 2,
                chroma_offset: CHROMA_AT,
                chroma_bytes_per_row: ROW,
                ycbcr_matrix: matrix,
            };
            (buffer, facts)
        };
        let make = |pf, usage, (buffer, facts): &(RtObj<RtBuffer>, SurfaceFacts)| {
            let desc = platform.texture_descriptor(&TextureDesc {
                pixel_format: pf,
                width: 4,
                height: 2,
                usage,
                ..TextureDesc::default()
            });
            let at = SurfacePlane {
                plane: 0,
                offset: 0,
                bytes_per_row: ROW,
                planar: true,
                facts: Some(*facts),
            };
            buffer.new_texture_over_surface_plane(&desc, at)
        };
        let over = |pf, held: &(RtObj<RtBuffer>, SurfaceFacts)| make(pf, 0x1, held);
        // Metal's texel of luma code `y` and the chroma pair, packed as `sample_k` packs it: a
        // format of codes red Cr, green Y and blue Cb; a converted one of the range and matrix,
        // each channel `v / 2048`, `v = clamp((L + kb Cb' + kr Cr' + 2048) >> 12, 0, 2048)` of the
        // channel's `(kb, kr)` (metal2vulkan's `bind::ycbcr_convert`, its coefficients for the
        // pairs used here), a full-range `L` of a code of `b` bits `256 ((32768 Y + m / 2) / m)`,
        // `m = 2^b - 1`; alpha 1.
        let texel = |pf: u64, ten: usize, y: u16, conversion| -> u32 {
            let (range, matrix): (rt::YCbCrRange, rt::YCbCrMatrix) = conversion;
            let [cb, cr] = CHROMA[ten];
            if matches!(pf, 540 | 542) {
                return u32::from(cr) | u32::from(y) << 8 | u32::from(cb) << 16 | 0xff << 24;
            }
            if pf == 543 {
                let byte = |code: u16| (u32::from(code) * 255 + 511) / 1023;
                return byte(cr) | byte(y) << 8 | byte(cb) << 16 | 0xff << 24;
            }
            let full = range == rt::YCbCrRange::Full;
            let weights = match (full, matrix) {
                (true, rt::YCbCrMatrix::Bt601) => [(-8, 11483), (-2816, -5850), (14518, 8)],
                (false, rt::YCbCrMatrix::Bt601) => [(-9, 13123), (-3218, -6686), (16591, 9)],
                (true, rt::YCbCrMatrix::Bt709) => [(-1, 12900), (-1534, -3835), (15201, 1)],
                (false, rt::YCbCrMatrix::Bt709) => [(-1, 14743), (-1753, -4383), (17373, 1)],
                (true, rt::YCbCrMatrix::Bt2020) => [(0, 12080), (-1348, -4680), (15412, -1)],
                (false, rt::YCbCrMatrix::Bt2020) => [(0, 13806), (-1540, -5349), (17614, -1)],
                other => panic!("{pf}: no case of {other:?}"),
            };
            let u = 2 - 2 * u32::try_from(ten).expect("0 or 1");
            let (y, cb, cr) = (
                i64::from(y),
                i64::from(cb << u) - 512,
                i64::from(cr << u) - 512,
            );
            let max = (1 << (10 - u)) - 1;
            let luma = match full {
                true => 256 * ((32768 * y + max / 2) / max),
                false => 9576 * ((y << u) - 64),
            };
            let channel = |(kb, kr): (i64, i64)| {
                let v = ((luma + kb * cb + kr * cr + 2048) >> 12).clamp(0, 2048);
                let v = v as f64 / 2048.0;
                // A twin's channel is that value decoded by the sRGB curve.
                let v = match pf {
                    520 | 522 | 523 | 525..=527 if v <= 0.04045 => v / 12.92,
                    520 | 522 | 523 | 525..=527 => ((v + 0.055) / 1.055).powf(2.4),
                    _ => v,
                };
                let byte = (v * 255.0).round();
                u32::from(u8::try_from(byte as i64).expect("a byte"))
            };
            let [r, g, b] = weights.map(channel);
            r | g << 8 | b << 16 | 0xff << 24
        };
        let within_a_step = |got: u32, want: u32| {
            let (got, want) = (got.to_le_bytes(), want.to_le_bytes());
            got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1)
        };
        // Format, OSType, matrix, the word's range and matrix, bits, chroma pairs across and down.
        let (video, full) = (rt::YCbCrRange::Video, rt::YCbCrRange::Full);
        let (bt601, bt709) = (rt::YCbCrMatrix::Bt601, rt::YCbCrMatrix::Bt709);
        let (bt2020, itu2020) = (rt::YCbCrMatrix::Bt2020, Some(SurfaceMatrix::Itu2020));
        let itu601 = Some(SurfaceMatrix::Itu601);
        let itu709 = Some(SurfaceMatrix::Itu709);
        let cases = [
            (500, b"420v", None, (video, bt601), 8, (2, 1)),
            (500, b"420v", itu601, (video, bt601), 8, (2, 1)),
            (500, b"420v", itu709, (video, bt709), 8, (2, 1)),
            (500, b"420v", itu2020, (video, bt2020), 8, (2, 1)),
            (500, b"420f", None, (full, bt601), 8, (2, 1)),
            (500, b"420f", itu601, (full, bt601), 8, (2, 1)),
            (500, b"420f", itu709, (full, bt709), 8, (2, 1)),
            (500, b"420f", itu2020, (full, bt2020), 8, (2, 1)),
            (540, b"420f", None, (full, bt601), 8, (2, 1)),
            (542, b"444v", itu709, (video, bt709), 8, (4, 2)),
            (543, b"x420", itu2020, (video, bt2020), 10, (2, 1)),
            (543, b"xf20", None, (full, bt601), 10, (2, 1)),
            (503, b"444f", None, (full, bt601), 8, (4, 2)),
            (505, b"x420", itu2020, (video, bt2020), 10, (2, 1)),
            (505, b"xf20", None, (full, bt601), 10, (2, 1)),
            (505, b"x420", None, (video, bt601), 10, (2, 1)),
            (520, b"420v", None, (video, bt601), 8, (2, 1)),
            (520, b"420f", itu709, (full, bt709), 8, (2, 1)),
            (523, b"444f", None, (full, bt601), 8, (4, 2)),
            (525, b"x420", itu2020, (video, bt2020), 10, (2, 1)),
            (506, b"x422", itu709, (video, bt709), 10, (2, 2)),
            (506, b"xf22", None, (full, bt601), 10, (2, 2)),
            (507, b"x444", None, (video, bt601), 10, (4, 2)),
            (507, b"xf44", itu2020, (full, bt2020), 10, (4, 2)),
            (526, b"x422", None, (video, bt601), 10, (2, 2)),
            (527, b"xf44", itu709, (full, bt709), 10, (4, 2)),
            (502, b"422v", itu709, (video, bt709), 8, (2, 2)),
            (502, b"422f", None, (full, bt601), 8, (2, 2)),
            (522, b"422v", None, (video, bt601), 8, (2, 2)),
        ];
        let (gap, unbuilt) = (RtRefusal::Gap.code(), Unbuilt::IosurfaceTexture.code());
        for (pf, os_type, matrix, conversion, bits, chroma) in cases {
            let held = surface(os_type, matrix, bits, chroma);
            let before = (
                counted(gap),
                crate::rt_platform::diag::gaps_named("YCbCrPlanes"),
            );
            let Some(texture) = over(pf, &held) else {
                assert_eq!(
                    (
                        counted(gap),
                        crate::rt_platform::diag::gaps_named("YCbCrPlanes")
                    ),
                    (before.0 + 1, before.1 + 1),
                    "{pf}: refused as rt's gap"
                );
                eprintln!("SKIPPED {pf}: the device holds no second-plane array; refused, counted");
                continue;
            };
            assert_eq!(
                (texture.pixel_format(), texture.width(), texture.height()),
                (pf, 4, 2),
                "{pf}: its descriptor"
            );
            let word = TextureWord(texture.rt().gpu_resource_id().word);
            assert_eq!(
                word.ycbcr_conversion(),
                Ok(Some(conversion)),
                "{pf}: its word"
            );
            let ten = usize::from(bits == 10);
            let want: Vec<u32> = [0, 0, 0, 0, 0, 1, 2, 3]
                .map(|x| texel(pf, ten, LUMA[ten][x], conversion))
                .to_vec();
            let got = sampled(&texture, None);
            match pf {
                540 | 542 => assert_eq!(got, want, "{pf}: its codes"),
                _ => assert!(
                    got.iter().zip(&want).all(|(&g, &w)| within_a_step(g, w)),
                    "{pf}: its texels {got:08x?}, Metal's {want:08x?}"
                ),
            }

            // RGB8_420_2P over a copy. A fill keeps this block writable after rt's wrote_block
            // check. The sample reads both pages but must leave only the fill's chunk to merge
            // back, even with ShaderWrite in usage, explicit or through Unknown.
            if pf == 540 {
                let page = device.facts().page_size;
                for (usage, answer) in [(0x7, 0x7), (0, 0x17)] {
                    let c = over_a_copy(&device, false);
                    let facts = SurfaceFacts {
                        chroma_offset: page,
                        ..held.1
                    };
                    let copy = (c.buffer.clone_ref(), facts);
                    let texture = make(pf, usage, &copy).expect("both planes over a copy");
                    assert_eq!(texture.usage(), answer);
                    let chroma = c.pages.wrapping_add(page);
                    // SAFETY: the first four bytes of the test's second page, before the GPU uses it.
                    unsafe { chroma.as_ptr::<u8>().write_bytes(0x44, 4) };
                    let compared = || counted(BYTES_CODES[0]);
                    let before = compared();
                    assert_eq!(sampled(&texture, Some(&c.buffer)), [0xff44_1144; 8]);
                    assert_eq!(read(c.pages.wrapping_add(FILL_AT), 64), [0x55; 64]);
                    assert_eq!(compared() - before, 2 * page + CHUNK.to_u64());

                    // A pass into that same texture still writes both planes.
                    let pass = RenderPassDesc::of_color(AttachmentDesc {
                        load_action: 2,
                        clear: ClearColor {
                            red: 1.0,
                            alpha: 1.0,
                            ..ClearColor::default()
                        },
                        ..AttachmentDesc::color(&texture)
                    });
                    render_and_wait_of(&queue, None, &pass, vec![]);
                    assert_eq!(read(c.pages, 4), [0; 4]);
                    assert_eq!(read(c.pages.wrapping_add(ROW), 4), [0; 4]);
                    assert_eq!(read(chroma, 4), [0, 0xff, 0, 0xff]);
                    assert_eq!(read(c.pages.wrapping_add(FILL_AT), 64), [0x55; 64]);
                }
            }
        }

        // Over a surface whose OSType names no range for the format, and over one whose matrix rt
        // has no value of.
        let before = counted(unbuilt);
        for (os_type, matrix) in [
            (b"444f", None),
            (b"420v", Some(SurfaceMatrix::Other)),
            (b"420f", Some(SurfaceMatrix::P3D65)),
        ] {
            assert!(over(500, &surface(os_type, matrix, 8, (2, 1))).is_none());
        }
        assert_eq!(counted(unbuilt), before + 3, "500 three times");
        let before = counted(unbuilt);
        let odd = [(b"420f", None), (b"444f", Some(SurfaceMatrix::P3D65))];
        for (os_type, matrix) in odd {
            assert!(over(503, &surface(os_type, matrix, 8, (4, 2))).is_none());
            let made = over(542, &surface(os_type, matrix, 8, (4, 2)));
            if let Some(texture) = made {
                let word = TextureWord(texture.rt().gpu_resource_id().word);
                let unread = match os_type {
                    b"444f" => (full, bt601),
                    _ => (video, bt601),
                };
                assert_eq!(
                    word.ycbcr_conversion(),
                    Ok(Some(unread)),
                    "542 over {os_type:?}"
                );
            }
        }
        assert_eq!(counted(unbuilt), before + 2, "503 twice, 542 never");
    }

    /// What a pass draws into a `YCBCR8_422_2P`, `YCBCR10_422_2P` or `YCBCR10_444_2P` texture
    /// comes back from both planes of its surface, on the GPU the test holds: over each of
    /// `'422v'`, `'422f'`, `'x422'`, `'xf22'`, `'x444'` and `'xf44'`, 16 x 4 texels, of BT.709 and
    /// with no matrix (BT.601), a pass clears to one colour and draws another over all but the
    /// first five columns and the first row, and each plane then holds the codes of the picture,
    /// within one: luma a texel's own, chroma a texel's own at 4:4:4 and at 4:2:2 the mean of its
    /// two texels, the pair the drawn edge runs through among them. No byte beside the planes'
    /// texels changes, and nothing is refused. WindowServer draws a screen recording in one of
    /// these formats by such a pass.
    #[test]
    fn a_picture_drawn_in_4_2_2_and_ten_bit_4_4_4_is_in_both_planes_on_vulkan() {
        use crate::core::platform::render::{RenderCmd, RenderStage};
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::{ClearColor, MtlScissorRect};
        use crate::core::platform::values::{
            AttachmentDesc, ColorAttachmentDesc, FullRenderPipelineDesc, RenderPassDesc,
        };
        const VERT: &[u8] = include_bytes!("../../../../tests/shaders/vert.metallib");
        const FLAT: &[u8] = include_bytes!("../../../../tests/shaders/render_flat.metallib");
        const LENGTH: u64 = 4096;
        const ROW: usize = 256;
        const CHROMA_AT: usize = 4 * ROW;
        const SIZE: (usize, usize) = (16, 4);
        /// The drawn colour's first column, in the middle of a chroma pair, and its first row.
        const DRAWN_FROM: (usize, usize) = (5, 1);
        const CLEARED: [f32; 3] = [0.75, 0.25, 0.125];
        const DRAWN: [f32; 3] = [0.125, 0.5, 0.875];

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let func = |bytes: &[u8], name: &str| {
            let library = device.new_library(bytes);
            let library = library.expect("a metallib").expect("a library");
            library.new_function(name).expect("a function")
        };
        let (vert, flat) = (func(VERT, "tri_vert"), func(FLAT, "render_flat"));
        let color = device.new_buffer_of_length(16, 0).expect("a Shared buffer");
        let drawn = [DRAWN[0], DRAWN[1], DRAWN[2], 1.0];
        // SAFETY: a Shared buffer's contents are mapped, 16 bytes long.
        unsafe {
            let at = color.contents().as_ptr::<u8>().cast::<[f32; 4]>();
            at.write_unaligned(drawn);
        }
        // The luma, Cb and Cr code of `rgb`, unrounded: 219 and 224 codes of 8 bits about black
        // and gray in video range, the whole range in full, by the matrix's red and blue weights.
        let codes = |rgb: [f32; 3], full: bool, matrix: Option<SurfaceMatrix>, up: f64| {
            let [r, g, b] = rgb.map(f64::from);
            let (kr, kb) = match matrix {
                None => (0.299, 0.114),
                _ => (0.2126, 0.0722),
            };
            let y = kr * r + (1.0 - kr - kb) * g + kb * b;
            let (cb, cr) = ((b - y) / (2.0 - 2.0 * kb), (r - y) / (2.0 - 2.0 * kr));
            match full {
                true => [
                    (256.0 * up - 1.0) * y,
                    up * (128.0 + 256.0 * cb),
                    up * (128.0 + 256.0 * cr),
                ],
                false => [
                    up * (16.0 + 219.0 * y),
                    up * (128.0 + 224.0 * cb),
                    up * (128.0 + 224.0 * cr),
                ],
            }
        };
        // Format, OSType, whether of full range, bits, a chroma pair's texels.
        let formats = [
            (502, b"422v", false, 8, 2),
            (502, b"422f", true, 8, 2),
            (506, b"x422", false, 10, 2),
            (506, b"xf22", true, 10, 2),
            (507, b"x444", false, 10, 1),
            (507, b"xf44", true, 10, 1),
        ];
        let gap = RtRefusal::Gap.code();
        let cases = (formats.iter())
            .flat_map(|of| [Some(SurfaceMatrix::Itu709), None].map(|matrix| (*of, matrix)));
        for ((pf, os_type, full, bits, pair), matrix) in cases {
            let name = format!("{} of {matrix:?}", String::from_utf8_lossy(os_type));
            let buffer = device.new_buffer_of_length(LENGTH, 0);
            let buffer = buffer.expect("a Shared buffer");
            // SAFETY: a Shared buffer's contents are mapped, LENGTH bytes long.
            unsafe {
                let at = buffer.contents().as_ptr::<u8>();
                at.write_bytes(0x5a, LENGTH.to_usize());
            }
            let desc = platform.texture_descriptor(&TextureDesc {
                pixel_format: pf,
                width: SIZE.0.to_u64(),
                height: SIZE.1.to_u64(),
                usage: 0x5,
                ..TextureDesc::default()
            });
            let at = SurfacePlane {
                plane: 0,
                offset: 0,
                bytes_per_row: ROW.to_u64(),
                planar: true,
                facts: Some(SurfaceFacts {
                    pixel_format: u32::from_be_bytes(*os_type),
                    plane_count: 2,
                    width: SIZE.0.to_u64(),
                    height: SIZE.1.to_u64(),
                    chroma_offset: CHROMA_AT.to_u64(),
                    chroma_bytes_per_row: ROW.to_u64(),
                    ycbcr_matrix: matrix,
                }),
            };
            let before = counted(gap);
            let Some(texture) = buffer.new_texture_over_surface_plane(&desc, at) else {
                assert_eq!(counted(gap), before + 1, "{name}: refused as rt's gap");
                eprintln!("SKIPPED {name}: the device holds no second-plane array");
                continue;
            };
            let mut state = FullRenderPipelineDesc::new(&vert, Some(&flat));
            let target = ColorAttachmentDesc {
                pixel_format: pf,
                ..ColorAttachmentDesc::default()
            };
            state.fields.colors = vec![(0, target)];
            let state = device.new_render_pipeline_state_full(&state);
            let state = state.expect("a render state").expect("a render state");
            let [red, green, blue] = CLEARED.map(f64::from);
            let pass = RenderPassDesc::of_color(AttachmentDesc {
                load_action: 2,
                clear: ClearColor {
                    red,
                    green,
                    blue,
                    alpha: 1.0,
                },
                ..AttachmentDesc::color(&texture)
            });
            let bound = [Some(&color)];
            let cmds = vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&state),
                },
                RenderCmd::SetScissorRect {
                    rect: MtlScissorRect {
                        x: DRAWN_FROM.0.to_u64(),
                        y: DRAWN_FROM.1.to_u64(),
                        width: (SIZE.0 - DRAWN_FROM.0).to_u64(),
                        height: (SIZE.1 - DRAWN_FROM.1).to_u64(),
                    },
                },
                RenderCmd::SetBuffers {
                    stage: RenderStage::Fragment,
                    buffers: &bound,
                    offsets: &[0],
                    range: NsRange::new(0, 1),
                },
                RenderCmd::primitives(3, 0, 3),
            ];
            render_and_wait_of(&queue, None, &pass, cmds);
            assert_eq!(counted(gap), before, "{name}: its refusals");

            let mut planes = read(buffer.contents(), LENGTH.to_usize());
            let bytes = bits / 8 + usize::from(bits == 10);
            // The code at a byte, whose place then reads as never written.
            let mut code = |at: usize| {
                let value = match bytes {
                    1 => u16::from(planes[at]),
                    _ => u16::from_le_bytes([planes[at], planes[at + 1]]),
                };
                planes[at..at + bytes].fill(0x5a);
                match bytes {
                    1 => value,
                    _ => {
                        assert_eq!(value & 0x3f, 0, "{name}: a code's six low bits");
                        value >> 6
                    }
                }
            };
            let up = f64::from(1_u32 << (bits - 8));
            let picture = |x: usize, y: usize| {
                let drawn = x >= DRAWN_FROM.0 && y >= DRAWN_FROM.1;
                codes(if drawn { DRAWN } else { CLEARED }, full, matrix, up)
            };
            for (y, x) in (0..SIZE.1).flat_map(|y| (0..SIZE.0).map(move |x| (y, x))) {
                let mut held = vec![(code(y * ROW + x * bytes), picture(x, y)[0], "luma")];
                if x % pair == 0 {
                    let at = CHROMA_AT + y * ROW + 2 * (x / pair) * bytes;
                    for (n, plane) in [(1, "Cb"), (2, "Cr")] {
                        let sum: f64 = (x..x + pair).map(|x| picture(x, y)[n]).sum();
                        let mean = sum / f64::from(u32::try_from(pair).expect("1 or 2"));
                        held.push((code(at + (n - 1) * bytes), mean, plane));
                    }
                }
                for (got, want, plane) in held {
                    assert!(
                        (f64::from(got) - want).abs() <= 1.0,
                        "{name}: {plane} at {x}, {y} is {got}, the picture's {want}"
                    );
                }
            }
            assert!(
                planes.iter().all(|&byte| byte == 0x5a),
                "{name}: a byte beside its planes' texels"
            );
        }
    }

    /// A kernel's write at a slot of a two-plane texture, over plane 0 of a 4 x 2 surface a Shared
    /// buffer stands for, on the GPU the test holds: of a 4:2:0 one, `RGB8_420_2P` and
    /// `YCBCR8_420_2P`, it changes no byte of either plane; of a 4:4:4 one, `RGB8_444_2P`, it stores
    /// each texel's green as the luma code and its blue and red as the chroma pair, and no byte
    /// beside them. Each command buffer completes and nothing is refused, as with Metal.
    #[test]
    fn a_kernel_s_write_of_a_two_plane_texture_stores_as_metal_s_on_vulkan() {
        use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::{CommandBufferStatus, MtlSize};
        const TEXWRITE: &[u8] =
            include_bytes!("../../../../tests/shaders/compute_texwrite.metallib");
        const LENGTH: u64 = 4096;
        // `MTLTextureUsageShaderRead` and `MTLTextureUsageShaderWrite`.
        const USAGE: u64 = 0x3;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(TEXWRITE);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("tex_write");
        let function = function.expect("a function of the table");
        let state = device.new_compute_pipeline_state_for_function(Some(&function));
        let state = state.expect("a compute state").expect("a compute state");
        let gap = RtRefusal::Gap.code();
        for (pf, os_type) in [(540, b"420f"), (500, b"420v"), (542, b"444f")] {
            let buffer = device.new_buffer_of_length(LENGTH, 0);
            let buffer = buffer.expect("a Shared buffer");
            // SAFETY: a Shared buffer's contents are mapped, LENGTH bytes long.
            unsafe {
                let at = buffer.contents().as_ptr::<u8>();
                at.write_bytes(0x5a, LENGTH.to_usize());
            }
            let desc = platform.texture_descriptor(&TextureDesc {
                pixel_format: pf,
                width: 4,
                height: 2,
                usage: USAGE,
                ..TextureDesc::default()
            });
            let at = SurfacePlane {
                plane: 0,
                offset: 0,
                bytes_per_row: 256,
                planar: true,
                facts: Some(SurfaceFacts {
                    pixel_format: u32::from_be_bytes(*os_type),
                    plane_count: 2,
                    width: 4,
                    height: 2,
                    chroma_offset: 512,
                    chroma_bytes_per_row: 256,
                    ycbcr_matrix: None,
                }),
            };
            let Some(texture) = buffer.new_texture_over_surface_plane(&desc, at) else {
                eprintln!("SKIPPED {pf}: the device holds no second-plane array");
                continue;
            };
            let before = counted(gap);
            let cb = queue.command_buffer().expect("a command buffer");
            let encoder = cb.compute_encoder().expect("a compute encoder");
            for cmd in [
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state),
                },
                ComputeCmd::SetTextures {
                    textures: &[Some(&texture)],
                    range: NsRange::new(0, 1),
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(4, 2, 1),
                    threads_per_threadgroup: MtlSize::new(4, 2, 1),
                },
                ComputeCmd::EndEncoding,
            ] {
                encoder.encode(cmd).go_on();
            }
            assert_eq!(cb.commit(), Ok(()));
            cb.wait_until_completed();
            assert_eq!(counted(gap), before, "{pf}: its refusals");
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED, "{pf}");
            let mut planes = vec![0x5a; LENGTH.to_usize()];
            if pf == 542 {
                // `tex_write`'s texel (x, y) is {x, y, 0x80, 0xff}: red Cr, green Y and blue Cb.
                for (y, x) in (0..2u8).flat_map(|y| (0..4u8).map(move |x| (y, x))) {
                    let (row, column) = (256 * usize::from(y), usize::from(x));
                    planes[row + column] = y;
                    planes[512 + row + 2 * column..][..2].copy_from_slice(&[0x80, x]);
                }
            }
            assert_eq!(
                read(buffer.contents(), LENGTH.to_usize()),
                planes,
                "{pf}: its planes"
            );
        }
    }

    /// On Linux, on the GPU the test holds: the no-copy buffer of a make a guest holds addresses
    /// in, over a page, over a view of pages in more runs than one dma-buf takes, and over pages
    /// with no file behind them, which go to a copy, says what takes its memory again. The GPU's
    /// next device, as a later process's, makes each that does at the address it had, its
    /// `contents` the pages, whose bytes a blit there reads; and one made there anew lies in none
    /// of them. A buffer of no such make says nothing.
    ///
    /// Where rt takes an import again at its GPU address, the first two are imports and all three
    /// say so. Where it takes none (Mesa's Intel driver), an import says nothing, and one asked for
    /// at an address is refused: the page's says nothing where the device imports its dma-buf. A
    /// copy, a block of rt's own, still says what takes it where rt takes a block again: the
    /// view's, which goes to one where the device binds no several dma-bufs, and the third.
    #[cfg(target_os = "linux")]
    #[test]
    fn imports_are_taken_again_at_their_addresses_on_the_next_device_on_vulkan() {
        use crate::core::platform::made_again::Number;
        use crate::core::platform::os::vm::HostVm as _;

        const GUEST_S: crate::answer::MadeCodes = crate::answer::MadeCodes {
            made: "test-imports-a-guest-s",
            live_most: "test-imports-a-guest-s-live-most",
            addressed: true,
        };
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        // So that the pages with no file behind them go to a copy.
        POINTER_REFUSED.set(true);
        let page = device.facts().page_size;
        let first = crate::os::allocate_aliasable(page).expect("pages of a file");
        if crate::os::dma_buf_of_host(
            NonNull::new(first.as_ptr::<u8>()).expect("a mapped page"),
            page,
            &[(0, page)],
        )
        .is_err()
        {
            eprintln!("the host makes no dma-buf: unchecked");
            return;
        }
        // A view of every other page of a file: 2,000 runs, past udmabuf's stock limit.
        let ram = crate::os::allocate_aliasable(4000 * page).expect("pages of a file");
        let runs: Vec<_> = (0..2000)
            .map(|i| (ram.wrapping_add(2 * i * page), page))
            .collect();
        let vm = crate::os::OsVm::new();
        let view = vm
            .allocate_anywhere(2000 * page)
            .expect("a range for a view");
        assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
        let no_file = std::alloc::Layout::from_size_align(0x4000, 0x4000).expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(no_file) };
        assert!(!memory.is_null());
        let copied = HostPtr::from_ptr(memory);
        let ranges = [(first, page), (view, 2000 * page), (copied, 0x4000)];
        for (n, &(at, len)) in (0x11..).zip(&ranges) {
            // SAFETY: the test's own pages, mapped writable, which no GPU work uses yet.
            unsafe { at.as_ptr::<u8>().write_bytes(n, len.to_usize()) };
        }
        let make = |device: &RtObj<RtDevice>, (at, len), again: Option<ImportCapture>| {
            // SAFETY: the pages are the test's own, never freed.
            let bytes = unsafe { HostRange::new(at, len) };
            let make = || device.new_buffer_over_host_memory(bytes, 0, None);
            crate::answer::making_as(GUEST_S, || {
                made_again::with(again.map(Number::Import), make)
            })
        };
        let made = ranges.map(|range| make(&device, range, None).expect("a buffer"));
        let captures: Vec<_> = made.iter().map(Buffer::import_capture).collect();
        eprintln!("{}: {captures:x?}", device.facts().name);
        let imported = captures.iter().map(|c| c.map(|c| c.imported));
        let imported = imported.collect::<Vec<_>>();
        if device.rt().dma_buf_replay_granule().is_some() {
            assert_eq!(imported, [Some(true), Some(true), Some(false)]);
        } else {
            assert!(made[2].copied.is_some(), "no file is behind the third's");
            let blocks = device.rt().buffer_device_address_capture_replay();
            let copies = made
                .iter()
                .map(|b| (blocks && b.copied.is_some()).then_some(false));
            assert_eq!(imported, copies.collect::<Vec<_>>());
            let at = ImportCapture {
                imported: true,
                alloc_len: 0x1_0000,
                offset: 0,
                len: page,
                gpu_address: made[0].gpu_address(),
                opaque_buffer_address: 1,
                opaque_memory_address: 0,
            };
            assert!(make(&device, ranges[0], Some(at)).is_none());
        }
        // SAFETY: as above.
        let bytes = unsafe { HostRange::new(first, page) };
        let plain = device.new_buffer_over_host_memory(bytes, 0, None);
        let plain = plain.expect("a buffer");
        assert_eq!(plain.import_capture(), None);
        // Each taken again: its byte, its pages, its capture and its address.
        let taken: Vec<_> = (0x11u8..)
            .zip(ranges)
            .zip(captures.iter().zip(&made))
            .filter_map(|((n, range), (capture, buffer))| {
                Some((n, range, (*capture)?, buffer.gpu_address()))
            })
            .collect();
        if taken.is_empty() {
            eprintln!("nothing is taken again here");
            return;
        }
        for &(_, (_, len), capture, at) in &taken {
            assert!(
                capture.holds(at, len),
                "{capture:x?}: {len} bytes at {at:#x}"
            );
        }
        drop((plain, made, device));
        assert_eq!(
            platform.let_go_of_device(std::time::Duration::from_secs(10)),
            Ok(())
        );

        let device = platform
            .system_default_device()
            .expect("the GPU's next device");
        let again: Vec<_> = (taken.iter())
            .map(|&(_, range, at, _)| make(&device, range, Some(at)).expect("made again"))
            .collect();
        let new = make(&device, ranges[0], None).expect("a buffer");
        let queue = device.new_command_queue().expect("a queue");
        for (buffer, &(n, (pages, len), _, at)) in again.iter().zip(&taken) {
            assert_eq!((buffer.gpu_address(), buffer.length()), (at, len));
            assert_eq!(buffer.contents(), pages);
            let to = device.new_buffer_of_length(64, 0);
            let to = to.expect("a Shared buffer");
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(buffer),
                source_offset: len - 64,
                destination_buffer: Some(&to),
                destination_offset: 0,
                size: 64,
            };
            blit_and_wait(&queue, vec![copy]);
            // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
            let read = unsafe { std::slice::from_raw_parts(to.contents().as_ptr::<u8>(), 64) };
            assert_eq!(read, [n; 64], "at {at:#x}");
            let lies = new.gpu_address();
            assert!(
                lies + page <= at || at + len <= lies,
                "{lies:#x} in {at:#x}"
            );
        }
    }

    /// On Linux, on the GPU the test holds, where the GPU takes no pointer to a no-copy buffer's
    /// pages (`POINTER_REFUSED`, as RADV refuses a memfd's): over pages with no file behind them,
    /// the buffer is made over a copy of them, counted as refused and as copied, its `contents`
    /// the pages, a deallocator run once rt freed the copy. Over pages in more runs of file pages
    /// than one dma-buf takes, it is a range of rt's import of several dma-bufs of them, counted,
    /// where rt binds dma-bufs behind one buffer and imports one of a page; else it is made over a
    /// copy, counted as too large, as copied and as no several dma-bufs imported. Over pages with
    /// a file behind them, the buffer is a
    /// range of rt's import of a dma-buf of them, counted, its `contents` its bytes, which the
    /// CPU's writes and a blit's reach both ways; a known import's block holds a no-copy buffer
    /// pinned over its bytes, with no import of its own, and a Managed one over them too, counted,
    /// its `contents` the bytes; each release runs once rt freed its import, and the device then
    /// forgets its mapping. Where the device imports no dma-buf, the buffer is made over a copy,
    /// counted, and the test says so.
    #[cfg(target_os = "linux")]
    #[test]
    fn dma_bufs_of_pages_on_vulkan() {
        use crate::core::num::ToU64 as _;
        use crate::core::platform::os::vm::HostVm as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        POINTER_REFUSED.set(true);
        let page = device.facts().page_size;
        let flag = || {
            let ran = Arc::new(AtomicBool::new(false));
            let run = Arc::clone(&ran);
            (ran, move || run.store(true, Ordering::Release))
        };
        let codes = [
            IMPORTS_POINTER,
            IMPORTS_DMA_BUF,
            IMPORTS_REFUSED,
            IMPORTS_TOO_LARGE,
            IMPORTS_COPIED,
            IMPORTS_DMA_BUFS,
            IMPORTS_DMA_BUFS_REFUSED,
        ];
        let counts = || codes.map(counted);
        let plus = |before: [u64; 7], counted: &[usize]| {
            let mut after = before;
            counted.iter().for_each(|&i| after[i] += 1);
            after
        };

        // Pages with no file behind them.
        let layout = Layout::from_size_align(0x4000, 0x1000).expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let before = counts();
        let (freed, deallocator) = flag();
        // SAFETY: the memory is never freed.
        let bytes = unsafe { HostRange::new(HostPtr::from_ptr(memory), 0x1000) };
        let made = device.new_buffer_over_host_memory(bytes, 0, Some(Box::new(deallocator)));
        let copy = made.expect("a buffer over a copy");
        assert_eq!(counts(), plus(before, &[2, 4]));
        assert_eq!(copy.contents(), HostPtr::from_ptr(memory));
        drop(copy);
        assert!(
            waits_for(|| freed.load(Ordering::Acquire)),
            "its deallocator ran"
        );

        // Pages with a file behind them, the test's own, which the process ends with: 0x11s, 16
        // bytes in. Whether the host makes a dma-buf of them (udmabuf).
        let pages = crate::os::allocate_aliasable(4 * page).expect("pages of a file");
        let at = pages.wrapping_add(16);
        // SAFETY: fresh pages of the test's own, which nothing uses yet.
        unsafe { at.as_ptr::<u8>().write_bytes(0x11, 128) };
        let first = NonNull::new(pages.as_ptr::<u8>()).expect("mapped pages");
        let lent = crate::os::dma_buf_of_host(first, page, &[(0, page)]).is_ok();
        // Whether rt binds dma-bufs behind one buffer here, and imports one of a page.
        let one = crate::os::dma_buf_of_host(first, page, &[(0, page)]);
        let imports = |one: crate::os::LentDmaBuf| {
            (device.rt()).import_dma_buf((one.fd, one.size), one.size, None)
        };
        let takes =
            device.rt().dma_buf_granule().is_some() && one.is_ok_and(|one| imports(one).is_ok());

        // Pages in more runs than one dma-buf takes (udmabuf's `list_limit` as the host has it):
        // a view of every other page of a file. Where it takes more runs than the test makes, or
        // the host makes no dma-buf, unchecked.
        let limit = std::fs::read_to_string("/sys/module/udmabuf/parameters/list_limit");
        let limit = limit
            .ok()
            .and_then(|limit| limit.trim().parse::<u64>().ok());
        match limit.filter(|&limit| lent && limit < 4096) {
            Some(limit) => {
                let n = limit + 1;
                let ram = crate::os::allocate_aliasable(2 * n * page).expect("pages of a file");
                let runs: Vec<_> = (0..n)
                    .map(|i| (ram.wrapping_add(2 * i * page), page))
                    .collect();
                let vm = crate::os::OsVm::new();
                let view = vm.allocate_anywhere(n * page).expect("a range for a view");
                assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
                let before = counts();
                // SAFETY: the view and its pages are the test's own, never freed.
                let bytes = unsafe { HostRange::new(view, n * page) };
                let made = device.new_buffer_over_host_memory(bytes, 0, None);
                let buffer = made.expect("a buffer over the view");
                let several = device.known_blocks().is_dma_buf(buffer.rt().block());
                assert_eq!(several, takes, "several dma-bufs where rt takes them");
                let made = if takes { &[1, 5][..] } else { &[3, 4, 6] };
                assert_eq!(counts(), plus(before, made));
                assert_eq!(buffer.contents(), view);
                eprintln!("a view of {n} runs: imported as several dma-bufs {several}");
            }
            None => eprintln!("udmabuf takes {limit:?} runs, dma-bufs {lent}: unchecked past it"),
        }

        // Over the pages with a file behind them.
        let before = counts();
        let (freed, deallocator) = flag();
        // SAFETY: the pages are the test's own, never freed.
        let bytes = unsafe { HostRange::new(at, 1000) };
        let made = device.new_buffer_over_host_memory(bytes, 0, Some(Box::new(deallocator)));
        let buffer = made.expect("a buffer over the pages");
        if !device.known_blocks().is_dma_buf(buffer.rt().block()) {
            assert_eq!(counts(), plus(before, &[2, 4]));
            eprintln!("no dma-buf imported here: made over a copy, counted; the rest unchecked");
            return;
        }
        assert_eq!(counts(), plus(before, &[1]));
        assert_eq!((buffer.contents(), buffer.length()), (at, 1000));
        let id = buffer.rt().block();
        assert!(device.known_blocks().is_dma_buf(id));
        assert_eq!(read(buffer.contents(), 128), [0x11; 128]);

        // A blit reads the CPU's bytes through the import, and writes the pages the CPU reads.
        let of = |length, options| device.new_buffer_of_length(length, options);
        let of = |length| of(length, 0).expect("a buffer");
        let (out, source) = (of(64), of(64));
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        let queue = device.new_command_queue().expect("a command queue");
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        for (from, to, offset) in [(&buffer, &out, 0), (&source, &buffer, 64)] {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: 0,
                destination_buffer: Some(to),
                destination_offset: offset,
                size: 64,
            };
            assert_eq!(
                encoder.encode(copy),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(read(out.contents(), 64), [0x11; 64]);
        assert_eq!(read(at.wrapping_add(64), 64), [0x77; 64]);
        drop((encoder, commands, buffer));
        let ran = || freed.load(Ordering::Acquire);
        assert!(waits_for(ran), "the deallocator ran");
        assert!(!device.known_blocks().is_dma_buf(id));

        // A known import of the pages: a no-copy buffer pinned over its bytes is a range of its
        // block, with no import of its own; so is a Managed one, counted.
        let at = pages.wrapping_add(2 * page + 32);
        let (released, then) = flag();
        let known = import_known(
            &device,
            "a test's import",
            at,
            256,
            PagesAccess::Writable,
            then,
        );
        let (block, offset, pin) = known.expect("a known import, as the buffer's above");
        let mapped = device.known_blocks().contents_of(&block);
        assert_eq!(block.contents, None);
        assert_eq!(mapped.map(|first| first + offset), Some(at.addr().to_u64()));
        let address = block.gpu_address.expect("an import's address");
        assert_eq!(pin, address + offset);
        let imports = counted(IMPORTS_CODE);
        // SAFETY: the pages are the test's own, never freed.
        let bytes = unsafe { HostRange::new(at, 64) };
        let made = device.new_buffer(pinned(pin, 0, Some(bytes)));
        let made = made.expect("a buffer in the block");
        assert_eq!((made.gpu_address(), made.contents()), (pin, at));
        let managed = counted(MANAGED_OVER_DMA_BUF);
        // SAFETY: as above.
        let bytes = unsafe { HostRange::new(at, 64) };
        let over = device.new_buffer(pinned(pin, 0x10, Some(bytes)));
        let over = over.expect("a Managed buffer in the block");
        assert_eq!(over.contents(), at);
        assert_eq!(counted(MANAGED_OVER_DMA_BUF), managed + 1);
        assert_eq!(counted(IMPORTS_CODE), imports);
        drop((over, made));
        let id = block.id;
        assert!(device.known_blocks().forget(id).is_some());
        drop(block);
        let ran = || released.load(Ordering::Acquire);
        assert!(waits_for(ran), "the known import's release ran");
        assert!(!device.known_blocks().is_dma_buf(id));
    }

    /// On Linux, on the GPU the test holds, where rt binds dma-bufs at addresses it takes again:
    /// no-copy buffers of a page over a file's pages, each made with an import of its own, lie on one
    /// merged import once they lived a while and command buffers completed with nothing in flight.
    /// Each keeps its address and its bytes: the GPU reads and writes the pages the CPU does there,
    /// for a command buffer recorded before the merge and committed after it too, and each
    /// deallocator runs once its own buffer went. Elsewhere, unchecked, and the test says so.
    #[cfg(target_os = "linux")]
    #[test]
    fn imports_merged_into_one_keep_addresses_and_bytes_on_vulkan() {
        use crate::core::num::ToUsize as _;

        const BUFFERS: u64 = 12;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if device.rt().dma_buf_replay_granule().is_none() {
            eprintln!("rt binds no dma-bufs at addresses it takes again here: unchecked");
            return;
        }
        let page = device.facts().page_size;
        let ram = crate::os::allocate_aliasable(2 * BUFFERS * page).expect("pages of a file");
        let codes = crate::answer::MadeCodes {
            made: "rt-imports-a-merge-test",
            live_most: "rt-imports-a-merge-test-live-most",
            addressed: true,
        };
        let byte = |i: u64| 0x10 + u8::try_from(i).expect("a few");
        let gone: Vec<_> = (0..BUFFERS)
            .map(|_| Arc::new(AtomicBool::new(false)))
            .collect();
        // Every other page, so each is a run of its own.
        let mut buffers: Vec<_> = (0..BUFFERS)
            .map(|i| {
                let at = ram.wrapping_add(2 * i * page);
                // SAFETY: fresh pages of the test's own, never freed.
                unsafe { at.as_ptr::<u8>().write_bytes(byte(i), page.to_usize()) };
                // SAFETY: as above.
                let bytes = unsafe { HostRange::new(at, page) };
                let ran = Arc::clone(&gone[i.to_usize()]);
                let run = Box::new(move || ran.store(true, Ordering::Release));
                let made = crate::answer::making_as(codes, || {
                    device.new_buffer_over_host_memory(bytes, 0, Some(run))
                });
                Some(made.expect("a buffer over a page"))
            })
            .collect();
        let first = buffers[0].as_ref().expect("made").rt().block();
        if device.known_blocks().import_again(first).is_none() {
            eprintln!("the host makes no dma-buf of a file's pages here: unchecked");
            return;
        }
        let addresses: Vec<_> = (buffers.iter().flatten())
            .map(|b| b.gpu_address())
            .collect();
        let queue = device.new_command_queue().expect("a command queue");
        let of = |length| (device.new_buffer_of_length(length, 0)).expect("a buffer");
        let (out, source) = (of(BUFFERS * page), of(page));
        // One command buffer that copies `size` bytes each, not committed.
        let recorded = |ranges: &[(&RtObj<RtBuffer>, u64, &RtObj<RtBuffer>, u64)], size: u64| {
            let commands = queue.command_buffer().expect("a command buffer");
            let encoder = commands.blit_encoder().expect("a blit encoder");
            for &(from, source_offset, to, destination_offset) in ranges {
                let copy = BlitCmd::CopyBufferToBuffer {
                    source_buffer: Some(from),
                    source_offset,
                    destination_buffer: Some(to),
                    destination_offset,
                    size,
                };
                assert_eq!(
                    encoder.encode(copy),
                    crate::core::platform::Encoded::RECORDED
                );
            }
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
            commands
        };
        // The same, committed and waited for.
        let copies = |ranges: &[(&RtObj<RtBuffer>, u64, &RtObj<RtBuffer>, u64)], size: u64| {
            let commands = recorded(ranges, size);
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
        };
        // Each buffer's bytes, as the GPU reads them.
        let read_all = |buffers: &[Option<RtObj<RtBuffer>>]| {
            // SAFETY: the Shared buffer's bytes, mapped while it lives.
            unsafe {
                (out.contents().as_ptr::<u8>()).write_bytes(0, (BUFFERS * page).to_usize());
            }
            let ranges: Vec<_> = (0..)
                .zip(buffers)
                .filter_map(|(i, buffer)| Some((buffer.as_ref()?, 0, &out, i * page)))
                .collect();
            copies(&ranges, page);
        };
        let shows = |i: u64, byte: u8| {
            let read = read(out.contents().wrapping_add(i * page), page.to_usize());
            assert_eq!(read, vec![byte; page.to_usize()], "buffer {i}");
        };

        // However long making them took: nothing looked for any to merge yet.
        device.known_blocks().merges().all_settled();
        read_all(&buffers);
        (0..BUFFERS).for_each(|i| shows(i, byte(i)));
        // One recorded before the merge and committed after it, as a guest's long command buffer is
        // recorded while the guest encodes it: it holds up no merge, and reads and writes the pages.
        let kept = of(page);
        let member = |i: usize| buffers[i].as_ref().expect("made");
        let early = recorded(
            &[(member(7), 0, &kept, 0), (&source, 0, member(8), 0)],
            page,
        );
        // Each command buffer completes with nothing else in flight.
        let merged = waits_for(|| {
            read_all(&buffers);
            device.known_blocks().merges().on_merged() == (BUFFERS.to_usize(), 1)
        });
        let on = device.known_blocks().merges().on_merged();
        assert!(
            merged,
            "every import merged: (blocks, merged imports) are {on:?}"
        );
        eprintln!("{BUFFERS} imports merged into one");
        read_all(&buffers);
        (0..BUFFERS).for_each(|i| shows(i, byte(i)));
        let after: Vec<_> = (buffers.iter().flatten())
            .map(|b| b.gpu_address())
            .collect();
        assert_eq!(after, addresses);

        // The CPU's bytes and the GPU's are each other's, in the pages of that buffer alone.
        let at = |i: u64| ram.wrapping_add(2 * i * page);
        // SAFETY: the test's own pages, which no work of the GPU's uses now.
        unsafe { at(3).as_ptr::<u8>().write_bytes(0xaa, page.to_usize()) };
        // SAFETY: the Shared buffer's bytes, mapped while it lives.
        unsafe { (source.contents().as_ptr::<u8>()).write_bytes(0xbb, page.to_usize()) };
        // SAFETY: the test's own pages, which no work of the GPU's uses now.
        unsafe { at(7).as_ptr::<u8>().write_bytes(0xcc, page.to_usize()) };
        assert_eq!(early.commit(), Ok(()));
        early.wait_until_completed();
        let seen = read(kept.contents(), page.to_usize());
        assert_eq!(
            seen,
            vec![0xcc; page.to_usize()],
            "recorded before the merge"
        );
        copies(&[(&source, 0, buffers[5].as_ref().expect("made"), 0)], page);
        read_all(&buffers);
        for i in 0..BUFFERS {
            let byte = match i {
                3 => 0xaa,
                5 | 8 => 0xbb,
                7 => 0xcc,
                _ => byte(i),
            };
            shows(i, byte);
            assert_eq!(read(at(i), page.to_usize()), vec![byte; page.to_usize()]);
            let between = read(at(i).wrapping_add(page), page.to_usize());
            assert_eq!(
                between,
                vec![0; page.to_usize()],
                "the page after buffer {i}"
            );
        }

        // One goes: its deallocator runs, and the others stay as they are.
        buffers[4] = None;
        assert!(waits_for(|| gone[4].load(Ordering::Acquire)));
        assert_eq!(gone.iter().filter(|g| g.load(Ordering::Acquire)).count(), 1);
        read_all(&buffers);
        shows(4, 0);
        shows(6, byte(6));
        buffers.clear();
        assert!(waits_for(|| gone.iter().all(|g| g.load(Ordering::Acquire))));
    }

    /// On Linux, on the GPU the test holds, where rt binds dma-bufs at addresses it takes again:
    /// no-copy buffers over memory in pieces, one of 300 pages in 225 runs, some over pages of each
    /// other's ([`crate::os::Scattered`]), lie on one merged import, and each reads and writes at
    /// each place the page it did, as the CPU sees it in its file, and no other. So do two textures
    /// over one of them, in place: one made before the merge, whose image stays on the import the
    /// buffer came with, and one made after it. Elsewhere, unchecked, and the test says so.
    #[cfg(target_os = "linux")]
    #[test]
    fn scattered_imports_merged_into_one_keep_every_page_on_vulkan() {
        use crate::core::num::{ToU64 as _, ToUsize as _};
        use crate::core::platform::types::{MtlOrigin, MtlSize};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if device.rt().dma_buf_replay_granule().is_none() {
            eprintln!("rt binds no dma-bufs at addresses it takes again here: unchecked");
            return;
        }
        let all = crate::os::Scattered::new();
        let page = all.page;
        all.write(1);
        let every: Vec<_> = (0..all.members.len()).collect();
        // As a guest's own buffers are made, in which it holds addresses: those alone are merged.
        let codes = crate::answer::MadeCodes {
            made: "rt-imports-a-scattered-test",
            live_most: "rt-imports-a-scattered-test-live-most",
            addressed: true,
        };
        let bytes_of = |pages: &[u64]| pages.len().to_u64() * page;
        let buffers: Vec<_> = (all.members.iter())
            .map(|(first, pages)| {
                // SAFETY: the test's own pages, never freed.
                let bytes = unsafe { HostRange::new(*first, bytes_of(pages)) };
                let make = || device.new_buffer_over_host_memory(bytes, 0, None);
                crate::answer::making_as(codes, make).expect("a buffer over the pages")
            })
            .collect();
        let again = |b: &RtObj<RtBuffer>| device.known_blocks().import_again(b.rt().block());
        if buffers.iter().any(|b| again(b).is_none()) {
            eprintln!("the host makes no dma-buf of these pages here: unchecked");
            return;
        }
        let addresses = || buffers.iter().map(|b| b.gpu_address()).collect::<Vec<_>>();
        let made_at = addresses();

        // Each member's bytes in the Shared buffers the GPU reads them into and writes them from.
        let mut total = 0;
        let starts: Vec<_> = (all.members.iter())
            .map(|(_, pages)| {
                total += bytes_of(pages);
                total - bytes_of(pages)
            })
            .collect();
        let queue = device.new_command_queue().expect("a command queue");
        let of = || (device.new_buffer_of_length(total, 0)).expect("a buffer");
        let (out, source) = (of(), of());
        let fills = |member: usize, round: u32| {
            let pages = all.members[member].1.iter();
            let bytes: Vec<u8> = pages.flat_map(|&n| all.pattern(n, round)).collect();
            let at = source.contents().wrapping_add(starts[member]);
            // SAFETY: the Shared buffer's bytes, mapped while it lives, which no work uses now.
            unsafe { (at.as_ptr::<u8>()).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        };
        let read_out = |member: usize, round: u32| {
            let pages = &all.members[member].1;
            let at = out.contents().wrapping_add(starts[member]);
            let read = read(at, bytes_of(pages).to_usize());
            for (i, (&n, read)) in (pages.iter())
                .zip(read.chunks_exact(page.to_usize()))
                .enumerate()
            {
                assert!(
                    read == all.pattern(n, round),
                    "page {i} of member {member} in round {round}: not {n}"
                );
            }
        };
        // Copies every member out, or in.
        let copies = |out_of_them: bool| {
            let copies = buffers.iter().enumerate().map(|(member, buffer)| {
                let ((from, source_offset), (to, destination_offset)) = match out_of_them {
                    true => ((buffer, 0), (&out, starts[member])),
                    false => ((&source, starts[member]), (buffer, 0)),
                };
                BlitCmd::CopyBufferToBuffer {
                    source_buffer: Some(from),
                    source_offset,
                    destination_buffer: Some(to),
                    destination_offset,
                    size: bytes_of(&all.members[member].1),
                }
            });
            blit_and_wait(&queue, copies.collect());
        };
        let reads = |round: u32| {
            copies(true);
            every.iter().for_each(|&member| read_out(member, round));
        };
        // A texture over all ten pages of one member, each a run of its own.
        let over = crate::os::Scattered::REVERSED;
        let align = device
            .rt()
            .minimum_linear_texture_alignment(rt::PixelFormat::BGRA8Unorm);
        let pitch = 256_u64.next_multiple_of(align.expect("BGRA8Unorm's alignment"));
        let len = bytes_of(&all.members[over].1);
        let texture = || {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: 80,
                width: pitch / 4,
                height: len / pitch,
                usage: 0x1,
                ..TextureDesc::default()
            });
            let made = buffers[over].new_texture(&descriptor, 0, pitch);
            made.expect("a texture over the buffer")
        };
        let size = MtlSize::new(pitch / 4, len / pitch, 1);
        let over_copies = || device.rt().counters().metrics().over_copies;
        let before = over_copies();

        let older = texture();
        // As in the test before.
        device.known_blocks().merges().all_settled();
        reads(1);
        // Each command buffer completes with nothing else in flight.
        let merged = waits_for(|| {
            copies(true);
            device.known_blocks().merges().on_merged() == (every.len(), 1)
        });
        let on = device.known_blocks().merges().on_merged();
        assert!(
            merged,
            "every import merged: (blocks, merged imports) are {on:?}"
        );
        assert_eq!(addresses(), made_at);
        reads(1);
        // The CPU writes and the GPU reads, then the GPU writes and the CPU reads.
        all.write(2);
        reads(2);
        every.iter().for_each(|&member| fills(member, 3));
        copies(false);
        all.shows(&every, 3, 2);
        reads(3);

        let newer = texture();
        for (texture, round) in [(&older, 4), (&newer, 6)] {
            all.write(round);
            let read = BlitCmd::CopyTextureToBuffer {
                source_texture: Some(texture),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: size,
                destination_buffer: Some(&out),
                destination_offset: starts[over],
                destination_bytes_per_row: pitch,
                destination_bytes_per_image: len,
                options: None,
            };
            blit_and_wait(&queue, vec![read]);
            read_out(over, round);
            fills(over, round + 1);
            let write = BlitCmd::CopyBufferToTexture {
                source_buffer: Some(&source),
                source_offset: starts[over],
                source_bytes_per_row: pitch,
                source_bytes_per_image: len,
                source_size: size,
                destination_texture: Some(texture),
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::new(0, 0, 0),
                options: None,
            };
            blit_and_wait(&queue, vec![write]);
            all.shows(&[over], round + 1, round);
            copies(true);
            read_out(over, round + 1);
        }
        assert_eq!(over_copies(), before, "the textures lie in place");
        eprintln!("{} scattered imports merged into one", every.len());
    }

    /// On Linux, on the GPU the test holds, a no-copy buffer over a view of two runs of a file's
    /// pages, out of order, which the library maps through a dma-buf where udmabuf is the
    /// process's ("Pages no pin takes"): its pointer never goes to rt while a page of it lies in
    /// that mapping. It is a range of rt's import of a dma-buf of the pages where the GPU takes
    /// that (RADV's), and else of rt's import of its pointer once the view is mapped from its
    /// files (NVIDIA's driver, which refused the dma-buf), counted, as refused by rt or as none
    /// made by the host, and not as too large for one dma-buf; its bytes are the pages the view
    /// shows, which a blit reads and writes. The device then makes buffers, and imports a run of
    /// pages, as before.
    #[cfg(target_os = "linux")]
    #[test]
    fn views_of_two_runs_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::HostVm as _;

        // As a process starts, whatever the tests before it in the process set.
        let _fresh = crate::os::FreshImports::hold();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let codes = [
            IMPORTS_POINTER,
            IMPORTS_DMA_BUF,
            IMPORTS_REFUSED,
            IMPORTS_TOO_LARGE,
            IMPORTS_FROM_FILES,
            IMPORTS_FROM_FILES_TOO_LARGE,
            IMPORTS_FROM_FILES_DMA_BUF_REFUSED,
            IMPORTS_FROM_FILES_NO_DMA_BUF,
        ];
        let counts = || codes.map(counted);

        // Two pages of a file, 0x22s then 0x33s, and a view of them, the second first.
        let ram = crate::os::allocate_aliasable(2 * page).expect("pages of a file");
        // SAFETY: fresh pages of the test's own, which nothing uses yet.
        unsafe {
            ram.as_ptr::<u8>().write_bytes(0x22, page.to_usize());
            (ram.wrapping_add(page).as_ptr::<u8>()).write_bytes(0x33, page.to_usize());
        }
        let vm = crate::os::OsVm::new();
        let view = vm.allocate_anywhere(2 * page).expect("a range for a view");
        let runs = [(ram.wrapping_add(page), page), (ram, page)];
        assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
        let first = NonNull::new(view.as_ptr::<u8>()).expect("a mapped view");
        let through = crate::os::through_dma_bufs(first, 2 * page);

        let before = counts();
        let freed = Arc::new(AtomicBool::new(false));
        let free = Arc::clone(&freed);
        let deallocator = move || free.store(true, Ordering::Release);
        // SAFETY: the view and its pages are the test's own, never freed.
        let bytes = unsafe { HostRange::new(view, 2 * page) };
        let made = device.new_buffer_over_host_memory(bytes, 0, Some(Box::new(deallocator)));
        let buffer = made.expect("a buffer over the view");
        let after = counts();
        let delta: [u64; 8] = std::array::from_fn(|i| after[i] - before[i]);
        let as_dma_buf = delta == [0, 1, 0, 0, 0, 0, 0, 0];
        let from_files = delta == [1, 0, 0, 0, 1, 0, 1, 0] || delta == [1, 0, 0, 0, 1, 0, 0, 1];
        let by_pointer = delta == [1, 0, 0, 0, 0, 0, 0, 0];
        assert!(
            as_dma_buf || (through && from_files) || (!through && by_pointer),
            "imports {delta:?}, the view through a dma-buf {through}"
        );
        let id = buffer.rt().block();
        assert_eq!(device.known_blocks().is_dma_buf(id), as_dma_buf);
        if through && !as_dma_buf {
            assert!(
                !crate::os::through_dma_bufs(first, 2 * page),
                "mapped from its files"
            );
        }
        eprintln!(
            "the view through a dma-buf {through}: imported as {}",
            match (as_dma_buf, from_files, delta[6] == 1) {
                (true, ..) => "a dma-buf",
                (false, true, true) => "its pointer from its files, rt refusing the dma-buf",
                (false, true, false) => "its pointer from its files, no dma-buf made",
                (false, false, _) => "its pointer",
            }
        );
        assert_eq!((buffer.contents(), buffer.length()), (view, 2 * page));
        assert_eq!(read(view, 16), [0x33; 16]);
        assert_eq!(read(view.wrapping_add(page), 16), [0x22; 16]);

        // Made after the import: buffers of the device's own, and an import of one run of pages.
        let of = |length, options| device.new_buffer_of_length(length, options);
        let of = |length| of(length, 0).expect("a buffer");
        let (out, source) = (of(64), of(64));
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        let run = crate::os::allocate_aliasable(page).expect("a page of a file");
        // SAFETY: the page is the test's own, never freed.
        let bytes = unsafe { HostRange::new(run, page) };
        let one = device.new_buffer_over_host_memory(bytes, 0, None);
        let one = one.expect("a buffer over one run");

        // A blit reads the view's pages through the import, and writes the pages it shows: its
        // second page, the file's first.
        let queue = device.new_command_queue().expect("a command queue");
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        let copies = [
            (&buffer, &out, 0),
            (&source, &buffer, page),
            (&source, &one, 0),
        ];
        for (from, to, offset) in copies {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: 0,
                destination_buffer: Some(to),
                destination_offset: offset,
                size: 64,
            };
            assert_eq!(
                encoder.encode(copy),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(read(out.contents(), 64), [0x33; 64]);
        assert_eq!(read(ram, 64), [0x77; 64]);
        assert_eq!(read(run, 64), [0x77; 64]);
        drop((encoder, commands, buffer, one));
        let ran = || freed.load(Ordering::Acquire);
        assert!(waits_for(ran), "the deallocator ran");
        assert!(!device.known_blocks().is_dma_buf(id));
    }

    /// On Linux, on the GPU the test holds, where the GPU takes no pointer to a no-copy buffer's
    /// pages (`POINTER_REFUSED`, as RADV refuses a memfd's): a buffer over whole pages of a
    /// graphics device's region (`crate::os::RegionMemory`), as the window's scanout and the
    /// guest's no-copy buffers over its blocks are made, is a range of rt's import of a dma-buf of
    /// the region's file, counted, never by pointer nor over a copy; its `contents` are the span,
    /// whose bytes a blit reads and writes through the import. Its deallocator runs once rt freed
    /// the import, and the device then forgets it. Where the host makes no dma-buf (no udmabuf),
    /// the buffer is made over a copy, counted, and the test says so.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_region_span_imports_as_a_dma_buf_where_no_pointer_is_taken_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        POINTER_REFUSED.set(true);
        let page = device.facts().page_size;
        let region = crate::os::RegionMemory::new(64 * page).expect("a region's memory");
        let base = HostPtr::from_ptr(region.base());
        let at = base.wrapping_add(3 * page);
        let length = 5 * page;
        // SAFETY: the span's first 128 bytes, fresh pages of the test's own region.
        unsafe { at.as_ptr::<u8>().write_bytes(0x5a, 128) };
        let codes = [
            IMPORTS_POINTER,
            IMPORTS_DMA_BUF,
            IMPORTS_REFUSED,
            IMPORTS_COPIED,
            IMPORTS_DMA_BUFS,
        ];
        let counts = || codes.map(counted);
        let before = counts();
        let freed = Arc::new(AtomicBool::new(false));
        let ran = Arc::clone(&freed);
        let deallocator = move || ran.store(true, Ordering::Release);
        // SAFETY: the region's pages, which live to the test's end.
        let bytes = unsafe { HostRange::new(at, length) };
        let made = device.new_buffer_over_host_memory(bytes, 0, Some(Box::new(deallocator)));
        let buffer = made.expect("a buffer over the span");
        assert_eq!((buffer.contents(), buffer.length()), (at, length));
        let id = buffer.rt().block();
        if !device.known_blocks().is_dma_buf(id) {
            let mut copied = before;
            (copied[2], copied[3]) = (before[2] + 1, before[3] + 1);
            assert_eq!(counts(), copied);
            eprintln!("no dma-buf imported here: made over a copy, counted; the rest unchecked");
            return;
        }
        let mut imported = before;
        imported[1] += 1;
        assert_eq!(counts(), imported, "one dma-buf, no pointer, no copy");
        assert_eq!(read(buffer.contents(), 128), [0x5a; 128]);

        // A blit reads the region's bytes through the import, and writes the pages the CPU reads.
        let of = |length, options| device.new_buffer_of_length(length, options);
        let of = |length| of(length, 0).expect("a buffer");
        let (out, source) = (of(64), of(64));
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        let queue = device.new_command_queue().expect("a command queue");
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        for (from, to, offset) in [(&buffer, &out, 0), (&source, &buffer, 4 * page)] {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: 0,
                destination_buffer: Some(to),
                destination_offset: offset,
                size: 64,
            };
            assert_eq!(
                encoder.encode(copy),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(read(out.contents(), 64), [0x5a; 64]);
        assert_eq!(read(at.wrapping_add(4 * page), 64), [0x77; 64]);
        drop((encoder, commands, buffer));
        let ran = || freed.load(Ordering::Acquire);
        assert!(waits_for(ran), "the deallocator ran");
        assert!(!device.known_blocks().is_dma_buf(id));
        drop(region);
    }

    /// On Linux, on the GPU the test holds, a no-copy buffer over a view of more runs of a file's
    /// pages than one dma-buf takes (udmabuf's `list_limit` as the host has it), every other page
    /// of the file ("Pages no pin takes"): made by the view's pointer where the GPU takes it; else
    /// as several dma-bufs of the pages where rt takes them, counted, its bytes the pages, which a
    /// blit reads across every cut and writes across the first; else by the view's pointer once
    /// the view is mapped from its files where it lay in dma-bufs' mappings, counted as from its
    /// files, too large for one dma-buf and as no several dma-bufs imported; else made over a
    /// copy, counted as too large, copied and as no several dma-bufs imported. Its `contents` are
    /// the view, whose last page is the file's last run. Where the host makes no dma-buf, or
    /// udmabuf takes more runs than the test makes, unchecked.
    #[cfg(target_os = "linux")]
    #[test]
    fn views_past_one_dma_buf_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::HostVm as _;

        // As a process starts, whatever the tests before it in the process set.
        let _fresh = crate::os::FreshImports::hold();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let codes = [
            IMPORTS_POINTER,
            IMPORTS_FROM_FILES,
            IMPORTS_FROM_FILES_TOO_LARGE,
            IMPORTS_TOO_LARGE,
            IMPORTS_REFUSED,
            IMPORTS_COPIED,
            IMPORTS_FROM_FILES_DMA_BUF_REFUSED,
            IMPORTS_FROM_FILES_NO_DMA_BUF,
            IMPORTS_DMA_BUF,
            IMPORTS_DMA_BUFS,
            IMPORTS_DMA_BUFS_REFUSED,
        ];
        let counts = || codes.map(counted);
        let one = crate::os::allocate_aliasable(page).expect("a page of a file");
        let first = NonNull::new(one.as_ptr::<u8>()).expect("a mapped page");
        let lent = crate::os::dma_buf_of_host(first, page, &[(0, page)]).is_ok();
        let limit = std::fs::read_to_string("/sys/module/udmabuf/parameters/list_limit");
        let limit = limit
            .ok()
            .and_then(|limit| limit.trim().parse::<u64>().ok());
        let Some(n) = limit.filter(|&limit| lent && limit < 4096).map(|l| l + 1) else {
            eprintln!("udmabuf takes {limit:?} runs, dma-bufs {lent}: unchecked");
            return;
        };

        // A view of every other page of a file, the last of them 0x44s and each before it the
        // byte its place in the view gives ([`run_byte`]).
        let ram = crate::os::allocate_aliasable(2 * n * page).expect("pages of a file");
        let last = ram.wrapping_add(2 * (n - 1) * page);
        let run_byte = |i: u64| (i % 199 + 1).to_le_bytes()[0];
        for i in 0..n - 1 {
            let run = ram.wrapping_add(2 * i * page).as_ptr::<u8>();
            // SAFETY: a fresh page of the test's own, which nothing uses yet.
            unsafe { run.write_bytes(run_byte(i), page.to_usize()) };
        }
        // SAFETY: a fresh page of the test's own, which nothing uses yet.
        unsafe { last.as_ptr::<u8>().write_bytes(0x44, page.to_usize()) };
        let runs: Vec<_> = (0..n)
            .map(|i| (ram.wrapping_add(2 * i * page), page))
            .collect();
        let vm = crate::os::OsVm::new();
        let view = vm.allocate_anywhere(n * page).expect("a range for a view");
        assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
        let at = NonNull::new(view.as_ptr::<u8>()).expect("a mapped view");
        let through = crate::os::through_dma_bufs(at, n * page);

        let before = counts();
        // SAFETY: the view and its pages are the test's own, never freed.
        let bytes = unsafe { HostRange::new(view, n * page) };
        let made = device.new_buffer_over_host_memory(bytes, 0, None);
        let buffer = made.expect("a buffer over the view");
        let after = counts();
        let delta: [u64; 11] = std::array::from_fn(|i| after[i] - before[i]);
        let several = delta == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0];
        let from_files = delta == [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1];
        let by_pointer = delta == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let copied = delta == [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1];
        assert!(
            several || (through && from_files) || (!through && by_pointer) || copied,
            "imports {delta:?}, the view through dma-bufs {through}"
        );
        let block = buffer.rt().block();
        assert_eq!(device.known_blocks().is_dma_buf(block), several);
        eprintln!(
            "a view of {n} runs, through dma-bufs {through}: imported as {}",
            match (several, from_files, by_pointer) {
                (true, ..) => "several dma-bufs",
                (_, true, _) => "its pointer, mapped from its files",
                (.., true) => "its pointer",
                _ => "a copy",
            }
        );
        assert_eq!((buffer.contents(), buffer.length()), (view, n * page));
        assert_eq!(read(view.wrapping_add((n - 1) * page), 16), [0x44; 16]);
        let Some(granule) = device.rt().dma_buf_granule().filter(|_| several) else {
            return;
        };

        // A blit reads every page through the dma-bufs, and writes two pages across the first
        // cut, where the first dma-buf's runs end, which the view then shows.
        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        let (out, source) = (of(n * page), of(2 * page));
        // SAFETY: the Shared buffer's bytes, mapped while it lives.
        unsafe { (source.contents().as_ptr::<u8>()).write_bytes(0x99, (2 * page).to_usize()) };
        let cut = (n - 1) * page / granule * granule;
        assert!(cut >= 2 * page, "a cut inside the view");
        let queue = device.new_command_queue().expect("a command queue");
        // The read, then the write, each its own command buffer, waited for.
        let copies = [
            (&buffer, 0, &out, 0, n * page),
            (&source, 0, &buffer, cut - page, 2 * page),
        ];
        for (from, source_offset, to, destination_offset, size) in copies {
            let commands = queue.command_buffer();
            let commands = commands.expect("a command buffer");
            let encoder = commands.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset,
                destination_buffer: Some(to),
                destination_offset,
                size,
            };
            assert_eq!(
                encoder.encode(copy),
                crate::core::platform::Encoded::RECORDED
            );
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
        }
        for i in 0..n {
            let byte = if i == n - 1 { 0x44 } else { run_byte(i) };
            let at = out.contents().wrapping_add(i * page);
            assert_eq!(
                read(at, page.to_usize()),
                vec![byte; page.to_usize()],
                "page {i}"
            );
        }
        let written = read(view.wrapping_add(cut - page), (2 * page).to_usize());
        assert_eq!(written, vec![0x99; (2 * page).to_usize()]);
        let run = ram.wrapping_add(2 * (cut / page) * page);
        assert_eq!(read(run, 16), [0x99; 16], "the run after the cut");
        let before_cut = read(view.wrapping_add(cut - page - 16), 16);
        assert_eq!(before_cut, vec![run_byte(cut / page - 2); 16]);
    }

    /// On Linux, on the GPU the test holds, a no-copy buffer over a view of two runs of a file's
    /// pages, where the host makes no dma-buf of them (`HOST_MAKES_NO_DMA_BUF`), and again where
    /// rt refuses the one it makes (`DMA_BUF_REFUSED`): where the view lay in a dma-buf's mapping,
    /// made by its pointer once it is mapped from its files, counted as from its files and as why
    /// no dma-buf went, each once; else by its pointer. Where rt refuses that pointer too (RADV's,
    /// of a file's pages), made over a copy, counted as refused and copied. Its bytes are the
    /// pages the view shows.
    #[cfg(target_os = "linux")]
    #[test]
    fn views_whose_dma_buf_went_nowhere_count_why_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::HostVm as _;

        // As a process starts, whatever the tests before it in the process set.
        let _fresh = crate::os::FreshImports::hold();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let codes = [
            IMPORTS_POINTER,
            IMPORTS_DMA_BUF,
            IMPORTS_FROM_FILES,
            IMPORTS_FROM_FILES_NO_DMA_BUF,
            IMPORTS_FROM_FILES_DMA_BUF_REFUSED,
            IMPORTS_FROM_FILES_TOO_LARGE,
            IMPORTS_REFUSED,
            IMPORTS_COPIED,
        ];
        let counts = || codes.map(counted);
        let vm = crate::os::OsVm::new();
        let hooks = [(&HOST_MAKES_NO_DMA_BUF, 3), (&DMA_BUF_REFUSED, 4)];
        for (hook, why) in hooks {
            // Two pages of a file, 0x55s then 0x66s, and a view of them, the second first.
            let ram = crate::os::allocate_aliasable(2 * page).expect("pages of a file");
            // SAFETY: fresh pages of the test's own, which nothing uses yet.
            unsafe {
                ram.as_ptr::<u8>().write_bytes(0x55, page.to_usize());
                (ram.wrapping_add(page).as_ptr::<u8>()).write_bytes(0x66, page.to_usize());
            }
            let view = vm.allocate_anywhere(2 * page).expect("a range for a view");
            let runs = [(ram.wrapping_add(page), page), (ram, page)];
            assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
            let first = NonNull::new(view.as_ptr::<u8>()).expect("a mapped view");
            let through = crate::os::through_dma_bufs(first, 2 * page);

            let before = counts();
            hook.set(true);
            // SAFETY: the view and its pages are the test's own, never freed.
            let bytes = unsafe { HostRange::new(view, 2 * page) };
            let made = device.new_buffer_over_host_memory(bytes, 0, None);
            hook.set(false);
            let buffer = made.expect("a buffer over the view");
            let after = counts();
            let delta: [u64; 8] = std::array::from_fn(|i| after[i] - before[i]);
            let mut from_files = [1, 0, 1, 0, 0, 0, 0, 0];
            from_files[why] = 1;
            let by_pointer = [1, 0, 0, 0, 0, 0, 0, 0];
            let copied = [0, 0, 0, 0, 0, 0, 1, 1];
            let taken = if through { from_files } else { by_pointer };
            assert!(
                delta == taken || delta == copied,
                "imports {delta:?}, the view through a dma-buf {through}"
            );
            assert!(!device.known_blocks().is_dma_buf(buffer.rt().block()));
            assert_eq!((buffer.contents(), buffer.length()), (view, 2 * page));
            assert_eq!(read(view, 16), [0x66; 16]);
            assert_eq!(read(view.wrapping_add(page), 16), [0x55; 16]);
        }
    }

    /// On Linux, on the GPU the test holds, where views are mapped through dma-bufs: the first
    /// import of one whose one dma-buf rt refuses (`DMA_BUF_REFUSED`) maps every view made after
    /// it from its files at once (`crate::os`'s `views_need_files`). A view of two runs made then
    /// lies in no dma-buf's mapping, and its no-copy buffer maps none of its pages from their
    /// files again: by its pointer, or, where rt refuses that (RADV's, of a file's pages), as a
    /// dma-buf of the files behind them, or a copy, none counted as from its files. Its bytes are
    /// the pages the view shows. Where views are not mapped through dma-bufs here, unchecked.
    #[cfg(target_os = "linux")]
    #[test]
    fn views_after_one_refused_through_dma_bufs_are_mapped_from_files_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::HostVm as _;

        // As a process starts, whatever the tests before it in the process set.
        let _fresh = crate::os::FreshImports::hold();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let vm = crate::os::OsVm::new();
        // Two pages of a file, `first`s then `second`s, and a view of them, the second first.
        let view = |first: u8, second: u8| {
            let ram = crate::os::allocate_aliasable(2 * page).expect("pages of a file");
            // SAFETY: fresh pages of the test's own, which nothing uses yet.
            unsafe {
                ram.as_ptr::<u8>().write_bytes(first, page.to_usize());
                (ram.wrapping_add(page).as_ptr::<u8>()).write_bytes(second, page.to_usize());
            }
            let view = vm.allocate_anywhere(2 * page).expect("a range for a view");
            let runs = [(ram.wrapping_add(page), page), (ram, page)];
            assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
            let at = NonNull::new(view.as_ptr::<u8>()).expect("a mapped view");
            (view, crate::os::through_dma_bufs(at, 2 * page))
        };
        let (refused, through) = view(0x55, 0x66);
        if !through {
            eprintln!("views are not mapped through dma-bufs here: unchecked");
            return;
        }
        assert!(
            !crate::os::imports_need_files(),
            "no import refused a view before"
        );

        DMA_BUF_REFUSED.set(true);
        // SAFETY: the view and its pages are the test's own, never freed.
        let bytes = unsafe { HostRange::new(refused, 2 * page) };
        let made = device.new_buffer_over_host_memory(bytes, 0, None);
        DMA_BUF_REFUSED.set(false);
        let first = made.expect("a buffer over the view");
        assert!(
            crate::os::imports_need_files(),
            "views are mapped from their files now"
        );

        let (later, through) = view(0x77, 0x88);
        assert!(
            !through,
            "a view made after it lies in no dma-buf's mapping"
        );
        let from_files = counted(IMPORTS_FROM_FILES);
        // SAFETY: the view and its pages are the test's own, never freed.
        let bytes = unsafe { HostRange::new(later, 2 * page) };
        let made = device.new_buffer_over_host_memory(bytes, 0, None);
        let buffer = made.expect("a buffer over the view");
        assert_eq!(
            counted(IMPORTS_FROM_FILES),
            from_files,
            "nothing mapped again"
        );
        assert_eq!((buffer.contents(), buffer.length()), (later, 2 * page));
        assert_eq!(read(later, 16), [0x88; 16]);
        assert_eq!(read(later.wrapping_add(page), 16), [0x77; 16]);
        drop((first, buffer));
    }

    /// On Linux, on the GPU the test holds: the rt platform's device, as it is made, learns from
    /// rt's `dma_buf_granule` whether it binds no several dma-bufs behind one buffer
    /// (`crate::os`'s `learn_dma_buf_granule`); where it binds them, the test gives the answer of a
    /// device that binds none (NVIDIA's driver's). A view of one run more than one dma-buf holds
    /// (udmabuf's `list_limit` and one), made then, the first of the process, lies in no dma-buf's
    /// mapping, and its no-copy buffer maps none of its pages from their files again: by its
    /// pointer, or, where rt refuses that (RADV's, of a file's pages), as dma-bufs of the files
    /// behind them, or a copy, none counted as from its files. Nothing set views from their files
    /// for every view. The import-paths lines count the view as mapped from its files as too large,
    /// with its runs as the most. Its bytes are the pages the view shows. Where the host makes no
    /// dma-buf, or udmabuf takes 4,096 runs or more, unchecked.
    #[cfg(target_os = "linux")]
    #[test]
    fn views_past_one_dma_buf_are_mapped_from_files_where_none_several_bind_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::HostVm as _;

        // As a process starts, whatever the tests before it in the process set.
        let _fresh = crate::os::FreshImports::hold();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let granule = device.rt().dma_buf_granule();
        assert_eq!(
            crate::os::several_dma_bufs_refused(),
            granule.is_none(),
            "the device's answer, learned as it was made"
        );
        crate::os::learn_dma_buf_granule(None);
        assert!(crate::os::several_dma_bufs_refused());
        let one = crate::os::allocate_aliasable(page).expect("a page of a file");
        let first = NonNull::new(one.as_ptr::<u8>()).expect("a mapped page");
        let lent = crate::os::dma_buf_of_host(first, page, &[(0, page)]).is_ok();
        let limit = std::fs::read_to_string("/sys/module/udmabuf/parameters/list_limit");
        let limit = limit
            .ok()
            .and_then(|limit| limit.trim().parse::<u64>().ok());
        let Some(n) = limit.filter(|&limit| lent && limit < 4096).map(|l| l + 1) else {
            eprintln!("udmabuf takes {limit:?} runs, dma-bufs {lent}: unchecked");
            return;
        };

        // A view of every other page of a file, each the byte its place in the view gives.
        let ram = crate::os::allocate_aliasable(2 * n * page).expect("pages of a file");
        let run_byte = |i: u64| (i % 199 + 1).to_le_bytes()[0];
        for i in 0..n {
            let run = ram.wrapping_add(2 * i * page).as_ptr::<u8>();
            // SAFETY: a fresh page of the test's own, which nothing uses yet.
            unsafe { run.write_bytes(run_byte(i), page.to_usize()) };
        }
        let runs: Vec<_> = (0..n)
            .map(|i| (ram.wrapping_add(2 * i * page), page))
            .collect();
        let vm = crate::os::OsVm::new();
        let view = vm.allocate_anywhere(n * page).expect("a range for a view");
        assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
        let at = NonNull::new(view.as_ptr::<u8>()).expect("a mapped view");
        assert!(
            !crate::os::through_dma_bufs(at, n * page),
            "the view lies in no dma-buf's mapping"
        );

        let from_files = counted(IMPORTS_FROM_FILES);
        // SAFETY: the view and its pages are the test's own, never freed.
        let bytes = unsafe { HostRange::new(view, n * page) };
        let made = device.new_buffer_over_host_memory(bytes, 0, None);
        let buffer = made.expect("a buffer over the view");
        assert_eq!(
            counted(IMPORTS_FROM_FILES),
            from_files,
            "nothing mapped again"
        );
        assert!(
            !crate::os::imports_need_files(),
            "views of one dma-buf as before"
        );
        let views = format!("; views from files as too large 1 (most {n} runs)");
        let lines = super::super::diag::paths_lines();
        assert!(
            lines.iter().any(|line| line.ends_with(&views)),
            "the view and its runs on the import-paths lines: {lines:?}"
        );
        assert_eq!((buffer.contents(), buffer.length()), (view, n * page));
        for i in [0, 1, n / 2, n - 1] {
            let at = view.wrapping_add(i * page);
            assert_eq!(read(at, 16), [run_byte(i); 16], "page {i}");
        }
    }

    /// On Linux, on the GPU the test holds, where rt refuses both pages' pointer
    /// (`POINTER_REFUSED`) and the dma-buf the host makes of them (`DMA_BUF_REFUSED`): a no-copy
    /// buffer over a view of two runs of a file's pages, whose dma-buf goes first where the view
    /// lies in a dma-buf's mapping, and one over a run of a file's pages, whose pointer goes
    /// first, are each made over a copy, counted as refused, copied, and as both refused once.
    /// Their `contents` are the pages. Where the host makes no dma-buf, unchecked.
    #[cfg(target_os = "linux")]
    #[test]
    fn imports_whose_dma_buf_and_pointer_rt_refuses_count_so_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::HostVm as _;

        // As a process starts, whatever the tests before it in the process set.
        let _fresh = crate::os::FreshImports::hold();
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let codes = [
            IMPORTS_POINTER,
            IMPORTS_DMA_BUF,
            IMPORTS_FROM_FILES,
            IMPORTS_REFUSED,
            IMPORTS_COPIED,
            IMPORTS_DMA_BUF_AND_POINTER_REFUSED,
        ];
        let counts = || codes.map(counted);

        // Two pages of a file, 0x55s then 0x66s, a view of them, the second first, and a run.
        let ram = crate::os::allocate_aliasable(2 * page).expect("pages of a file");
        // SAFETY: fresh pages of the test's own, which nothing uses yet.
        unsafe {
            ram.as_ptr::<u8>().write_bytes(0x55, page.to_usize());
            (ram.wrapping_add(page).as_ptr::<u8>()).write_bytes(0x66, page.to_usize());
        }
        let vm = crate::os::OsVm::new();
        let view = vm.allocate_anywhere(2 * page).expect("a range for a view");
        let runs = [(ram.wrapping_add(page), page), (ram, page)];
        assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
        let run = crate::os::allocate_aliasable(page).expect("a page of a file");
        // SAFETY: a fresh page of the test's own, which nothing uses yet.
        unsafe { run.as_ptr::<u8>().write_bytes(0x77, page.to_usize()) };
        let one = NonNull::new(run.as_ptr::<u8>()).expect("a mapped page");
        if crate::os::dma_buf_of_host(one, page, &[(0, page)]).is_err() {
            eprintln!("no dma-buf made here: unchecked");
            return;
        }

        POINTER_REFUSED.set(true);
        DMA_BUF_REFUSED.set(true);
        for (at, length, first) in [(view, 2 * page, 0x66), (run, page, 0x77)] {
            let before = counts();
            // SAFETY: the pages are the test's own, never freed.
            let bytes = unsafe { HostRange::new(at, length) };
            let made = device.new_buffer_over_host_memory(bytes, 0, None);
            let buffer = made.expect("a buffer over a copy");
            let after = counts();
            let delta: [u64; 6] = std::array::from_fn(|i| after[i] - before[i]);
            assert_eq!(delta, [0, 0, 0, 1, 1, 1], "{length} bytes");
            assert_eq!((buffer.contents(), buffer.length()), (at, length));
            assert_eq!(read(at, 16), [first; 16]);
        }
        POINTER_REFUSED.set(false);
        DMA_BUF_REFUSED.set(false);
    }

    /// On the GPU the test holds, where the GPU takes no pointer to pages with no file behind them
    /// (`POINTER_REFUSED`, as RADV refuses a memfd's) and no dma-buf of them is made: a no-copy
    /// buffer over them is made over a copy ("A copy at the refusal point"), counted, its
    /// `contents` the pages and rt's mapping the copy. The CPU's writes before a commit reach a
    /// blit's read; the blit's writes reach the pages once its command buffer completed, held for a
    /// shared event's value meanwhile, and the bytes beside them that the CPU wrote while it was
    /// held keep the CPU's. A known import made over a copy holds a no-copy buffer pinned over its
    /// bytes, with no import of its own. Each deallocator runs once rt freed its copy, whose pages
    /// the device then forgets.
    #[test]
    fn copies_of_pages_on_vulkan() {
        use crate::core::num::{ToU64 as _, ToUsize as _};
        use crate::core::platform::event::{EventRef, SharedEvent as _};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        POINTER_REFUSED.set(true);
        let page = device.facts().page_size;
        let flag = || {
            let ran = Arc::new(AtomicBool::new(false));
            let run = Arc::clone(&ran);
            (ran, move || run.store(true, Ordering::Release))
        };

        // Pages of the process's own, with no file behind them: 0x11s.
        let layout = Layout::from_size_align((4 * page).to_usize(), page.to_usize());
        let layout = layout.expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let at = HostPtr::from_ptr(memory);
        // SAFETY: the memory is the test's own, never freed.
        unsafe { memory.write_bytes(0x11, (4 * page).to_usize()) };
        let copied = counted(IMPORTS_COPIED);
        let (freed, deallocator) = flag();
        // SAFETY: the memory is never freed.
        let bytes = unsafe { HostRange::new(at, 2 * page) };
        let made = device.new_buffer_over_host_memory(bytes, 0, Some(Box::new(deallocator)));
        let buffer = made.expect("a buffer over a copy");
        assert_eq!(counted(IMPORTS_COPIED), copied + 1);
        assert_eq!((buffer.contents(), buffer.length()), (at, 2 * page));
        let mapping = buffer.rt().contents().expect("rt's mapping of the copy");
        let mapping = HostPtr::from_ptr(mapping.as_ptr());
        assert_ne!(mapping, at);
        assert_eq!(read(mapping, 64), [0x11; 64]);
        let id = buffer.rt().block();

        // The CPU writes 0x22s at 128 after the make, before the commit.
        let page_at = |offset: u64| at.wrapping_add(offset).as_ptr::<u8>();
        // SAFETY: inside the test's memory.
        unsafe { page_at(128).write_bytes(0x22, 64) };
        let of = |length, options| device.new_buffer_of_length(length, options);
        let of = |length| of(length, 0).expect("a buffer");
        let (out, source) = (of(64), of(64));
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };

        // A blit reads them, and writes 0x77s at the second page, held for a shared event's value;
        // meanwhile the CPU writes 0x99s beside the blit's bytes.
        let shared = device.new_shared_event().expect("a shared event");
        let queue = device.new_command_queue().expect("a command queue");
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        let wait = commands.encode_wait(Some(EventRef::Shared(&shared)), 1);
        assert_eq!(wait, Ok(()));
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        let copies = [(&buffer, 128, &out, 0), (&source, 0, &buffer, page)];
        for (from, source_offset, to, destination_offset) in copies {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset,
                destination_buffer: Some(to),
                destination_offset,
                size: 64,
            };
            assert_eq!(
                encoder.encode(copy),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        // SAFETY: inside the test's memory.
        unsafe { page_at(page + 64).write_bytes(0x99, 8) };
        shared.set_signaled_value(1);
        commands.wait_until_completed();
        assert_eq!(read(out.contents(), 64), [0x22; 64]);
        assert_eq!(read(at.wrapping_add(page), 64), [0x77; 64]);
        let beside = read(at.wrapping_add(page + 64), 16);
        assert_eq!(beside, [[0x99; 8], [0x11; 8]].concat());

        // A known import of the pages, made over a copy: a no-copy buffer pinned over its bytes
        // is a range of its block, with no import of its own.
        let first = at.wrapping_add(2 * page + 32);
        let (released, then) = flag();
        let known = import_known(
            &device,
            "a test's import",
            first,
            256,
            PagesAccess::Writable,
            then,
        );
        let (block, offset, pin) = known.expect("a known import over a copy");
        let home = device.known_blocks().contents_of(&block);
        assert_eq!(home.map(|home| home + offset), Some(first.addr().to_u64()));
        let address = block.gpu_address.expect("a copy's address");
        assert_eq!(pin, address + offset);
        let imports = counted(IMPORTS_CODE);
        // SAFETY: the memory is never freed.
        let bytes = unsafe { HostRange::new(first, 64) };
        let made = device.new_buffer(pinned(pin, 0, Some(bytes)));
        let made = made.expect("a buffer in the block");
        assert_eq!((made.gpu_address(), made.contents()), (pin, first));
        assert_eq!(counted(IMPORTS_CODE), imports);
        drop(made);
        let known = block.id;
        assert!(device.known_blocks().forget(known).is_some());
        drop(block);
        assert!(
            waits_for(|| released.load(Ordering::Acquire)),
            "the release ran"
        );
        assert_eq!(device.known_blocks().homes.of(known), None);

        drop((encoder, commands, buffer));
        assert!(
            waits_for(|| freed.load(Ordering::Acquire)),
            "the deallocator ran"
        );
        assert_eq!(device.known_blocks().homes.of(id), None);
    }

    /// On the GPU the test holds: a no-copy buffer of option bit 24 (read-only) with no pin lies
    /// over a copy of its own whose GPU writes are dropped ("Read-only memory"), counted as such
    /// and not as one whose writes reach its bytes. A blit's fill and copy into it complete, and
    /// once their command buffer completed the pages hold the CPU's bytes alone, as after
    /// Metal's; a later command buffer reads those, a CPU write made before its commit among them,
    /// as the first commit that uses the copy after a command buffer that can write it writes
    /// the whole of the pages into it, counted.
    /// A render pass that stores into a texture over it completes with its store dropped too,
    /// counted at the pass, as the 5300M and the UHD 630 answer.
    #[test]
    fn read_only_copies_drop_the_gpu_s_writes_on_vulkan() {
        use super::super::copied::{
            BYTES_CODES, COMMITS_CODES, MADE_READ_ONLY_CODE, STORE_OUTS_CODE,
        };
        use crate::core::num::ToUsize as _;
        use crate::core::platform::render::{RenderCmd, RenderEncoder as _};
        use crate::core::platform::types::{ClearColor, CommandBufferStatus, NsRange};
        use crate::core::platform::values::{AttachmentDesc, RenderPassDesc};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let layout = Layout::from_size_align((2 * page).to_usize(), page.to_usize());
        let layout = layout.expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let at = HostPtr::from_ptr(memory);
        // SAFETY: the test's own memory, freed once the deallocator ran.
        unsafe { memory.write_bytes(0x11, (2 * page).to_usize()) };
        let in_place = counted(READ_ONLY_CODE);
        let copies = (counted(IMPORTS_READ_ONLY), counted(IMPORTS_COPIED));
        let refused = counted(IMPORTS_REFUSED);
        let mutable = counted(MADE_READ_ONLY_CODE);
        let freed = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&freed);
        // SAFETY: the memory stays allocated until the deallocator ran (below).
        let bytes = unsafe { HostRange::new(at, 2 * page) };
        let made = device.new_buffer(BufferDesc {
            length: 2 * page,
            options: vec![OptionSet::ResourceOptions(READ_ONLY)],
            pinned_gpu_address: None,
            pin_block: None,
            contents: Some(bytes),
            no_copy: true,
            deallocator: Some(Box::new(move |_, _| done.store(true, Ordering::Release))),
            zero_from: None,
        });
        let buffer = made.expect("a read-only no-copy buffer");
        assert_eq!(buffer.contents(), at);
        assert_eq!(counted(READ_ONLY_CODE), in_place, "none in place");
        let copies_now = (counted(IMPORTS_READ_ONLY), counted(IMPORTS_COPIED));
        assert_eq!(copies_now, (copies.0 + 1, copies.1 + 1));
        assert_eq!(counted(IMPORTS_REFUSED), refused, "no pointer was offered");
        assert_eq!(counted(MADE_READ_ONLY_CODE), mutable + 1);

        // A fill of its first 64 bytes and a copy of 0x77s into the next 64: both dropped.
        let queue = device.new_command_queue().expect("a command queue");
        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        let (source, out) = (of(64), of(128));
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        let codes = [COMMITS_CODES[1], BYTES_CODES[1]];
        let counts = codes.map(counted);
        let fill = BlitCmd::FillBuffer {
            buffer: &buffer,
            range: NsRange::new(0, 64),
            value: 0x55,
        };
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&source),
            source_offset: 0,
            destination_buffer: Some(&buffer),
            destination_offset: 64,
            size: 64,
        };
        blit_and_wait(&queue, vec![fill, copy]);
        assert_eq!(read(at, 128), [0x11; 128], "the pages as the CPU left them");
        let copied_now = [counts[0] + 1, counts[1] + 2 * page];
        assert_eq!(
            codes.map(counted),
            copied_now,
            "the pages written whole at the commit"
        );

        // The CPU writes 0x22s at 128; a later command buffer reads them beside the dropped bytes.
        // SAFETY: inside the test's memory.
        unsafe { memory.wrapping_add(128).write_bytes(0x22, 64) };
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&buffer),
            source_offset: 64,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: 128,
        };
        blit_and_wait(&queue, vec![copy]);
        assert_eq!(read(out.contents(), 128), [[0x11; 64], [0x22; 64]].concat());
        let copied_now = [counts[0] + 2, counts[1] + 4 * page];
        assert_eq!(codes.map(counted), copied_now, "and again at the next");

        // A render pass that clears and stores a texture over the second page: it completes, its
        // store dropped, counted at the pass.
        let descriptor = platform.texture_descriptor(&TextureDesc {
            width: 64,
            height: 4,
            usage: 0x4,
            ..TextureDesc::default()
        });
        let texture = buffer.new_texture(&descriptor, page, 256);
        let texture = texture.expect("a texture over the buffer");
        let pass = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            clear: ClearColor {
                red: 1.0,
                alpha: 1.0,
                ..ClearColor::default()
            },
            ..AttachmentDesc::color(&texture)
        });
        let store_outs = counted(STORE_OUTS_CODE);
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        let encoder = commands.render_encoder(&pass);
        let encoder = encoder.expect("a render encoder");
        assert_eq!(counted(STORE_OUTS_CODE), store_outs + 1);
        assert_eq!(
            encoder.encode(RenderCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
        let second = at.wrapping_add(page);
        assert_eq!(read(second, 1024), [0x11; 1024], "the store dropped");

        drop((encoder, commands, texture, buffer));
        assert!(
            waits_for(|| freed.load(Ordering::Acquire)),
            "the deallocator ran"
        );
        // SAFETY: the deallocator ran: rt holds no copy of the memory.
        unsafe { std::alloc::dealloc(memory, layout) };
    }

    /// A buffer over a copy of two pages of the test's own, 0x11s, and rt's mapping of the copy
    /// (`super::super::copied`'s docs).
    struct OverACopy {
        /// The buffer, whose `contents` are the pages.
        buffer: RtObj<RtBuffer>,
        /// The pages.
        pages: HostPtr,
        /// rt's mapping of the copy.
        copy: HostPtr,
        /// Whether the GPU's writes to the copy are dropped.
        drops: bool,
    }

    /// A buffer over a copy of two fresh pages of 0x11s on `device`: read-only (option bit 24),
    /// whose GPU writes are dropped, where `drops`, else one whose pointer the GPU takes not
    /// (`POINTER_REFUSED`). The pages are never freed.
    fn over_a_copy(device: &RtObj<RtDevice>, drops: bool) -> OverACopy {
        use crate::core::num::ToUsize as _;

        let page = device.facts().page_size;
        let layout = Layout::from_size_align((2 * page).to_usize(), page.to_usize());
        let layout = layout.expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: the test's own memory.
        unsafe { memory.write_bytes(0x11, (2 * page).to_usize()) };
        let pages = HostPtr::from_ptr(memory);
        let copied = counted(IMPORTS_COPIED);
        // SAFETY: the memory is never freed.
        let bytes = unsafe { HostRange::new(pages, 2 * page) };
        let made = match drops {
            true => device.new_buffer(BufferDesc {
                length: 2 * page,
                options: vec![OptionSet::ResourceOptions(READ_ONLY)],
                pinned_gpu_address: None,
                pin_block: None,
                contents: Some(bytes),
                no_copy: true,
                deallocator: None,
                zero_from: None,
            }),
            false => {
                POINTER_REFUSED.set(true);
                let made = device.new_buffer_over_host_memory(bytes, 0, None);
                POINTER_REFUSED.set(false);
                made
            }
        };
        let buffer = made.expect("a buffer over a copy");
        assert_eq!(counted(IMPORTS_COPIED), copied + 1);
        let copy = buffer.rt().contents().expect("rt's mapping of the copy");
        let copy = HostPtr::from_ptr(copy.as_ptr());
        assert_ne!(copy, pages);
        OverACopy {
            buffer,
            pages,
            copy,
            drops,
        }
    }

    impl OverACopy {
        /// Where the copy's GPU writes reach its pages, its chunks first take their bases at the
        /// commit of a command buffer of `queue` that declares the buffer for writing
        /// (`useResources:`), as an earlier writer's commit gives them (`super::super::copied`'s
        /// docs, "The base"). Then the CPU writes 0x22s at the pages' first 64 bytes, and 0x33s at
        /// the copy's 64 from 128, as the GPU of a command buffer in flight writes it.
        fn mark(&self, queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue) {
            use crate::core::platform::blit::ResourceRef;

            if !self.drops {
                let declare = ComputeCmd::UseResources {
                    resources: &[Some(ResourceRef::Buffer(&self.buffer))],
                    usage: 3,
                };
                compute_and_wait(queue, vec![declare]);
            }
            // SAFETY: inside the test's pages and the copy, which no command buffer in flight
            // writes.
            unsafe {
                self.pages.as_ptr::<u8>().write_bytes(0x22, 64);
                self.copy
                    .wrapping_add(128)
                    .as_ptr::<u8>()
                    .write_bytes(0x33, 64);
            }
        }

        /// What a commit and completion did with the copy since [`OverACopy::mark`]: whether
        /// the CPU's bytes reached the copy, and whether the copy's reached the pages, or where
        /// its writes are dropped, were put back from the pages' bytes. The pages of a copy
        /// whose writes are dropped never change.
        fn synced(&self) -> (bool, bool) {
            let copied_in = read(self.copy, 64) == [0x22; 64];
            let back = match self.drops {
                false => read(self.pages.wrapping_add(128), 64) == [0x33; 64],
                true => {
                    assert_eq!(read(self.pages.wrapping_add(128), 64), [0x11; 64]);
                    read(self.copy.wrapping_add(128), 64) == [0x11; 64]
                }
            };
            (copied_in, back)
        }
    }

    /// Runs `cmds` in a compute encoder of a new command buffer of `queue`, and waits for it.
    fn compute_and_wait(
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        cmds: Vec<ComputeCmd<'_, RtPlatform>>,
    ) {
        compute_and_wait_of(queue, None, cmds);
    }

    /// On the GPU the test holds: a copy a compute encoder binds with `setBuffers:` is synced for
    /// its command buffer (`super::super::copied`'s docs, "Synced for the command buffers that use
    /// it"): a dispatch reads the bytes the CPU wrote before the commit, and once the command
    /// buffer completed the bytes a dispatch wrote into the copy are in the pages, or, where the
    /// copy's writes are dropped, never there, the commit having written the whole of the pages
    /// into the copy, counted.
    #[test]
    fn a_copy_bound_by_set_buffers_is_synced_at_commit_and_completion_on_vulkan() {
        use super::super::copied::COMMITS_CODES;
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::{MtlSize, NsRange};

        const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(ADD);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("add_one");
        let function = function.expect("a function of the table");
        let add = device.new_compute_pipeline_state_for_function(Some(&function));
        let add = add.expect("a compute state").expect("a compute state");
        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        for drops in [false, true] {
            let c = over_a_copy(&device, drops);
            let (out, zeros) = (of(16), of(16));
            // SAFETY: inside the test's pages.
            unsafe { c.pages.as_ptr::<u8>().write_bytes(0x22, 16) };
            let commits = counted(COMMITS_CODES[usize::from(drops)]);
            let threads = || ComputeCmd::DispatchThreads {
                threads_per_grid: MtlSize::new(4, 1, 1),
                threads_per_threadgroup: MtlSize::new(4, 1, 1),
            };
            // Reads the copy's first 4 words into `out`, then writes 1s into its 4 from 128.
            compute_and_wait(
                &queue,
                vec![
                    ComputeCmd::SetComputePipelineState { state: Some(&add) },
                    ComputeCmd::SetBuffers {
                        buffers: &[Some(&out), Some(&c.buffer)],
                        offsets: &[0, 0],
                        range: NsRange::new(0, 2),
                    },
                    threads(),
                    ComputeCmd::SetBuffers {
                        buffers: &[Some(&c.buffer), Some(&zeros)],
                        offsets: &[128, 0],
                        range: NsRange::new(0, 2),
                    },
                    threads(),
                ],
            );
            assert_eq!(read(out.contents(), 16), [0x23, 0x22, 0x22, 0x22].repeat(4));
            let back = read(c.pages.wrapping_add(128), 16);
            match drops {
                false => assert_eq!(back, [1, 0, 0, 0].repeat(4)),
                true => assert_eq!(back, [0x11; 16]),
            }
            let counts = counted(COMMITS_CODES[usize::from(drops)]);
            assert_eq!(counts, commits + 1, "drops: {drops}: its commit counted");
        }
    }

    /// On the GPU the test holds: a copy a blit names is synced for its command buffer as one an
    /// encoder binds: a copy out of it reads the bytes the CPU wrote before the commit, and once
    /// the command buffer completed a copy into it is in the pages, or dropped.
    #[test]
    fn a_copy_bound_by_a_blit_is_synced_at_commit_and_completion_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        for drops in [false, true] {
            let c = over_a_copy(&device, drops);
            let (out, source) = (of(64), of(64));
            // SAFETY: the Shared buffer's 64 bytes, mapped while it lives, and the test's pages.
            unsafe {
                source.contents().as_ptr::<u8>().write_bytes(0x77, 64);
                c.pages.as_ptr::<u8>().write_bytes(0x22, 64);
            }
            let copy = |(from, to, destination_offset)| BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: 0,
                destination_buffer: Some(to),
                destination_offset,
                size: 64,
            };
            let cmds = [(&c.buffer, &out, 0), (&source, &c.buffer, 128)];
            blit_and_wait(&queue, cmds.into_iter().map(copy).collect());
            assert_eq!(read(out.contents(), 64), [0x22; 64]);
            let back = read(c.pages.wrapping_add(128), 64);
            assert_eq!(back, [if drops { 0x11 } else { 0x77 }; 64]);
        }
    }

    /// On the GPU the test holds: a buffer pinned in the block of an import made as a copy of
    /// host pages (`import_known`, as a pages block's view is, with their pointer refused, or
    /// read-only), a range of the copy's block at the pages' second page, holds the copy and syncs
    /// it as the copy's own buffer does, at its offset in the block: a blit out of it reads the
    /// bytes the CPU wrote into the pages before the commit, and once the command buffer completed
    /// a blit into it is in the pages, or, where the pages are read-only and the copy's GPU writes
    /// are dropped, the pages keep their bytes.
    #[test]
    fn a_buffer_pinned_in_a_copy_s_block_syncs_the_copy_on_vulkan() {
        use crate::core::num::ToUsize as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let page = device.facts().page_size;
        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        for access in [PagesAccess::Writable, PagesAccess::ReadOnly] {
            let drops = matches!(access, PagesAccess::ReadOnly);
            let layout = Layout::from_size_align((2 * page).to_usize(), page.to_usize());
            let layout = layout.expect("a layout");
            // SAFETY: the layout's size is not 0.
            let memory = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!memory.is_null());
            // SAFETY: the test's own memory, never freed.
            unsafe { memory.write_bytes(0x11, (2 * page).to_usize()) };
            let pages = HostPtr::from_ptr(memory);
            POINTER_REFUSED.set(true);
            let known = import_known(&device, "a test's view", pages, 2 * page, access, || {});
            POINTER_REFUSED.set(false);
            let (block, offset, at) = known.expect("an import known to the device");
            assert!(
                super::super::copied::of(block.id).is_some(),
                "drops: {drops}: a copy"
            );
            let pin = at + page + 64;
            let desc = BufferDesc {
                length: 256,
                pin_block: Some(block.id.get()),
                ..pinned(pin, 0, None)
            };
            let made = device.new_buffer(desc);
            let pinned = made.expect("a buffer pinned in the copy's block");
            assert_eq!(pinned.gpu_address(), pin);
            assert_eq!(pinned.rt().offset(), offset + page + 64);
            assert!(
                pinned.copied().is_some(),
                "drops: {drops}: it holds the copy"
            );
            let (out, source) = (of(64), of(64));
            // SAFETY: the Shared buffer's 64 bytes, mapped while it lives, and the test's pages,
            // which no command buffer in flight uses.
            unsafe {
                source.contents().as_ptr::<u8>().write_bytes(0x77, 64);
                (pages.wrapping_add(page + 64).as_ptr::<u8>()).write_bytes(0x22, 64);
            }
            let copy = |(from, to, destination_offset)| BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: 0,
                destination_buffer: Some(to),
                destination_offset,
                size: 64,
            };
            let cmds = [(&pinned, &out, 0), (&source, &pinned, 128)];
            blit_and_wait(&queue, cmds.into_iter().map(copy).collect());
            assert_eq!(read(out.contents(), 64), [0x22; 64], "drops: {drops}");
            let back = read(pages.wrapping_add(page + 192), 64);
            assert_eq!(
                back,
                [if drops { 0x11 } else { 0x77 }; 64],
                "drops: {drops}"
            );
            drop(pinned);
            drop(device.known_blocks().forget(block.id));
        }
    }

    /// On the GPU the test holds: a buffer over the page after a known copy's lies in its own
    /// memory, not in the copy's block, whose length rt rounds up past the copied page. Shared or
    /// Managed, the GPU reads the page's bytes, and what it writes there is in the page once a
    /// Managed one is synchronized. An OpenCL kernel in a guest read zeros from inputs whose views
    /// lay after one of a window's read-only pages.
    #[test]
    fn a_buffer_after_a_copy_s_pages_lies_in_its_own_memory_on_vulkan() {
        use crate::core::num::ToUsize as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let queue = device.new_command_queue().expect("a command queue");
        let page = device.facts().page_size;
        let layout = Layout::from_size_align((3 * page).to_usize(), page.to_usize());
        let layout = layout.expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: the test's own memory, never freed.
        unsafe { memory.write_bytes(0x11, (3 * page).to_usize()) };
        let copied = HostPtr::from_ptr(memory);
        let known = import_known(
            &device,
            "a test's view",
            copied,
            page,
            PagesAccess::ReadOnly,
            || {},
        );
        let (block, ..) = known.expect("a copy known to the device");
        assert!(super::super::copied::of(block.id).is_some(), "a copy");
        assert!(block.len >= 2 * page, "its block reaches past its page");

        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        for (index, storage) in (1u64..).zip([MANAGED, 0]) {
            let first = copied.wrapping_add(index * page);
            // SAFETY: the test's pages, which no command buffer in flight uses.
            unsafe { first.as_ptr::<u8>().write_bytes(0x33, page.to_usize()) };
            // SAFETY: the memory is never freed.
            let bytes = unsafe { HostRange::new(first, page) };
            let made = device.new_buffer_over_host_memory(bytes, storage << 4, None);
            let buffer = made.expect("a buffer over the page");
            let (out, source) = (of(64), of(64));
            // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
            unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
            let copy = |(from, to, destination_offset)| BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: 0,
                destination_buffer: Some(to),
                destination_offset,
                size: 64,
            };
            let mut cmds: Vec<_> = [(&buffer, &out, 0), (&source, &buffer, 128)]
                .map(copy)
                .into();
            if storage == MANAGED {
                cmds.push(BlitCmd::SynchronizeResource {
                    resource: Some(crate::core::platform::blit::ResourceRef::Buffer(&buffer)),
                });
            }
            blit_and_wait(&queue, cmds);
            assert_eq!(read(out.contents(), 64), [0x33; 64], "storage {storage}");
            let written = read(first.wrapping_add(128), 64);
            assert_eq!(written, [0x77; 64], "storage {storage}");
            assert_ne!(buffer.rt().block(), block.id, "storage {storage}");
        }
        drop(device.known_blocks().forget(block.id));
    }

    /// Of a copy and an import of the same page known to the device, whichever was made first, the
    /// import is the block a buffer over the page lies in: its bytes are the page's own, where the
    /// copy's are those of its make or its last sync.
    #[test]
    fn an_import_of_a_page_comes_before_a_copy_of_it() {
        use crate::core::num::ToUsize as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let page = device.facts().page_size;
        let access = [PagesAccess::ReadOnly, PagesAccess::Writable];
        for order in [access, [access[1], access[0]]] {
            let layout = Layout::from_size_align(page.to_usize(), page.to_usize());
            // SAFETY: the layout's size is not 0.
            let memory = unsafe { std::alloc::alloc_zeroed(layout.expect("a layout")) };
            assert!(!memory.is_null());
            let first = HostPtr::from_ptr(memory);
            let blocks = order.map(|access| {
                let known = import_known(&device, "a test's view", first, page, access, || {});
                known.expect("a block known to the device").0
            });
            let is_copy = |block: &rt::Block| super::super::copied::of(block.id).is_some();
            let copies = blocks.each_ref().map(is_copy);
            let (found, offset) = (device.known_blocks().mapping(first, page)).expect("a block");
            assert_eq!(offset, 0);
            // A GPU that takes no pointer to the page and no dma-buf of it copies it both times.
            if copies != [true; 2] {
                assert!(!is_copy(&found), "{copies:?}");
            }
            for block in blocks {
                drop(device.known_blocks().forget(block.id));
            }
        }
    }

    /// On the GPU the test holds: a Managed buffer over a copy of host pages, its pointer refused,
    /// whose CPU bytes `didModifyRange:` names, reads them at the first commit of a command buffer
    /// that names the buffer: where rt keeps a device copy (a GPU with memory of its own), the
    /// empty command buffer committed first names no buffer and takes nothing, and the blit's
    /// commit, which names it, takes the range, pending until then, into the device copy
    /// (`super::copied`'s docs, "Named to a device copy"); elsewhere the blit's commit syncs the
    /// range it reads.
    #[test]
    fn a_managed_copy_s_named_range_reaches_the_gpu_at_a_commit_that_names_it_on_vulkan() {
        use crate::core::num::ToUsize as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let page = device.facts().page_size;
        let layout = Layout::from_size_align(page.to_usize(), page.to_usize());
        let layout = layout.expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: the test's own memory, never freed.
        unsafe { memory.write_bytes(0x11, page.to_usize()) };
        let pages = HostPtr::from_ptr(memory);
        // SAFETY: the memory is never freed.
        let bytes = unsafe { HostRange::new(pages, page) };
        POINTER_REFUSED.set(true);
        let made = device.new_buffer_over_host_memory(bytes, MANAGED << 4, None);
        POINTER_REFUSED.set(false);
        let managed = made.expect("a Managed buffer over a copy");
        assert!(managed.copied().is_some());
        println!("rt keeps a device copy: {}", managed.gpu_copy_apart());
        // SAFETY: the test's pages, which no command buffer in flight uses.
        unsafe { (pages.wrapping_add(256).as_ptr::<u8>()).write_bytes(0x22, 64) };
        managed.did_modify_range(NsRange::new(256, 64));
        let empty = queue.command_buffer();
        let empty = empty.expect("a command buffer");
        assert_eq!(empty.commit(), Ok(()));
        empty.wait_until_completed();
        let out = device.new_buffer_of_length(64, 0);
        let out = out.expect("a buffer");
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&managed),
            source_offset: 256,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: 64,
        };
        blit_and_wait(&queue, vec![copy]);
        assert_eq!(read(out.contents(), 64), [0x22; 64]);
    }

    /// On the GPU the test holds: `didModifyRange:` of 64 bytes of a two-page Managed buffer whose
    /// device copy the GPU wrote nothing of brings the bytes the CPU changed in its other page
    /// too, which nothing names, as an AMD Mac does (docs/graphics-kext/dgpu-oracle.md, Q2):
    /// Memoji's meshes keep their matrices so. `did_modify_range_only` of them, and a
    /// `didModifyRange:` once the GPU wrote the buffer, leave the other page to the device copy
    /// where rt keeps one. Of a buffer of rt's own memory and of one over a copy of host pages,
    /// whose other page is then copied in as well.
    #[test]
    fn a_named_range_brings_the_unnamed_bytes_of_a_buffer_the_gpu_wrote_nothing_of_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let page = device.facts().page_size;
        for over_copy in [false, true] {
            let managed = if over_copy {
                let (pages, _) = test_pages(&device, 2);
                managed_over(&device, pages, 2 * page)
            } else {
                let made = device.new_buffer_of_length(2 * page, MANAGED << 4);
                made.expect("a Managed buffer")
            };
            let apart = managed.gpu_copy_apart();
            println!("over a copy: {over_copy}; rt keeps a device copy: {apart}");
            // The CPU's bytes, `of` for the 64 named and for the 64 of the other page.
            let write = |of: u8| {
                let at = managed.contents();
                for offset in [256, page + 512] {
                    // SAFETY: the buffer's own bytes, which no command buffer in flight uses.
                    unsafe { (at.wrapping_add(offset).as_ptr::<u8>()).write_bytes(of, 64) };
                }
            };
            let named = NsRange::new(256, 64);
            let gpu = || {
                let [named, other] = [256, page + 512].map(|offset| {
                    let bytes = blit_out(&device, &queue, &managed, offset);
                    assert!(bytes.iter().all(|byte| *byte == bytes[0]));
                    bytes[0]
                });
                (named, other)
            };
            write(1);
            managed.did_modify_range(named);
            assert_eq!(gpu(), (1, 1), "the first bytes");
            write(2);
            managed.did_modify_range(named);
            assert_eq!(gpu(), (2, 2), "nothing of the GPU's in the device copy");
            write(3);
            managed.did_modify_range_only(named);
            assert_eq!(gpu(), (3, if apart { 2 } else { 3 }), "the range alone");
            // The GPU writes 64 bytes of neither range.
            let zeros = device.new_buffer_of_length(64, 0);
            let zeros = zeros.expect("a buffer");
            let written = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&zeros),
                source_offset: 0,
                destination_buffer: Some(&managed),
                destination_offset: page + 1024,
                size: 64,
            };
            blit_and_wait(&queue, vec![written]);
            write(4);
            managed.did_modify_range(named);
            assert_eq!(gpu(), (4, if apart { 2 } else { 4 }), "the GPU wrote it");
        }
    }

    /// On the GPU the test holds: which part of a command buffer takes the ranges named of the
    /// `Managed` buffers it reads, as an upload chunk's are (rt's `managed_bytes_captured`), where
    /// rt keeps a device copy. A part cut before any encoder names none of them, so it copies
    /// nothing. A part whose one compute encoder declares them read (`useResources:`), with no
    /// dispatch, takes them all, and completes, its copies done, while the rest is still to be
    /// committed; the rest, which reads them, copies nothing more and reads the bytes.
    #[test]
    fn a_first_part_that_declares_the_buffers_a_command_buffer_reads_copies_them_in_on_vulkan() {
        use crate::core::platform::blit::ResourceRef;
        const CHUNK: u64 = 0x1_0000;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let command_buffer = || queue.command_buffer().expect("a command buffer");
        let chunks: Vec<_> = (0..4)
            .map(|_| {
                let made = device.new_buffer_of_length(CHUNK, MANAGED << 4);
                made.expect("a Managed buffer")
            })
            .collect();
        let apart = chunks[0].gpu_copy_apart();
        println!("rt keeps a device copy: {apart}");
        // The bytes the buffers were made with go at the next commit, whatever it names.
        let empty = command_buffer();
        assert_eq!(empty.commit(), Ok(()));
        empty.wait_until_completed();
        let captured = || device.rt().counters().metrics().managed_bytes_captured;
        let out = device.new_buffer_of_length(64, 0);
        let out = out.expect("a buffer");
        let whole = 4 * CHUNK;
        for (byte, declares) in [(0x21, false), (0x42, true)] {
            for chunk in &chunks {
                // SAFETY: the buffer's own bytes, which no command buffer in flight uses.
                unsafe { (chunk.contents().as_ptr::<u8>()).write_bytes(byte, 0x1_0000) };
                let all = NsRange::new(0, CHUNK);
                chunk.did_modify_range_only(all);
            }
            let first = command_buffer();
            if declares {
                let encoder = first.compute_encoder();
                let encoder = encoder.expect("a compute encoder");
                let read: Vec<_> = (chunks.iter())
                    .map(|chunk| Some(ResourceRef::Buffer(chunk)))
                    .collect();
                for cmd in [
                    ComputeCmd::UseResources {
                        resources: &read,
                        usage: 1,
                    },
                    ComputeCmd::EndEncoding,
                ] {
                    let encoded = encoder.encode(cmd);
                    assert_eq!(encoded, crate::core::platform::Encoded::RECORDED);
                }
            }
            let before = captured();
            let rest = first.split().expect("never a raise").expect("a part");
            let took = captured() - before;
            let want = if apart && declares { whole } else { 0 };
            assert_eq!(took, want, "declares: {declares}");
            first.wait_until_completed();
            let before = captured();
            let encoder = rest.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            for (chunk, at) in chunks.iter().zip((0..).step_by(16)) {
                let copy = BlitCmd::CopyBufferToBuffer {
                    source_buffer: Some(chunk),
                    source_offset: CHUNK - 16,
                    destination_buffer: Some(&out),
                    destination_offset: at,
                    size: 16,
                };
                let encoded = encoder.encode(copy);
                assert_eq!(encoded, crate::core::platform::Encoded::RECORDED);
            }
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
            assert_eq!(rest.commit(), Ok(()));
            let took = captured() - before;
            let want = if apart && !declares { whole } else { 0 };
            assert_eq!(took, want, "the rest, declares: {declares}");
            rest.wait_until_completed();
            assert_eq!(read(out.contents(), 64), [byte; 64]);
        }
    }

    /// What copying a command buffer's upload chunks in a command buffer of their own costs the
    /// thread that commits it, and how long the copy takes, by the chunks' bytes: from none, the
    /// price of a command buffer whose encoder declares nothing, to the 8 MiB of a frame of 30,000
    /// draws. What a copy started ahead of a walk saves is the copy's time past none's, where the
    /// walk is as long. The median of 300 each, the sizes taken in turn.
    #[test]
    #[ignore = "a measurement, run by hand in a release build holding the GPU: prints the times"]
    #[allow(clippy::disallowed_methods)] // a measurement: real time is what it measures
    fn what_a_copy_of_upload_chunks_costs_on_vulkan() {
        use crate::core::platform::blit::ResourceRef;
        use std::time::Instant;
        const CHUNK: u64 = 0x1_0000;
        const ROUNDS: usize = 300;
        const CHUNKS: [usize; 9] = [0, 1, 2, 4, 8, 16, 32, 64, 128];
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let chunks: Vec<_> = (0..CHUNKS[CHUNKS.len() - 1])
            .map(|_| {
                let made = device.new_buffer_of_length(CHUNK, MANAGED << 4);
                made.expect("a Managed buffer")
            })
            .collect();
        println!("rt keeps a device copy: {}", chunks[0].gpu_copy_apart());
        let mut taken = CHUNKS.map(|_| [Vec::new(), Vec::new()]);
        for round in 0..ROUNDS + 20 {
            for (n, taken) in CHUNKS.iter().zip(&mut taken) {
                for chunk in &chunks[..*n] {
                    let all = NsRange::new(0, CHUNK);
                    chunk.did_modify_range_only(all);
                }
                let read: Vec<_> = (chunks[..*n].iter())
                    .map(|chunk| Some(ResourceRef::Buffer(chunk)))
                    .collect();
                let start = Instant::now();
                let cb = queue.command_buffer();
                let cb = cb.expect("a command buffer");
                let encoder = cb.compute_encoder();
                let encoder = encoder.expect("a compute encoder");
                let declares = ComputeCmd::UseResources {
                    resources: &read,
                    usage: 1,
                };
                for cmd in [declares, ComputeCmd::EndEncoding] {
                    let encoded = encoder.encode(cmd);
                    assert_eq!(encoded, crate::core::platform::Encoded::RECORDED);
                }
                assert_eq!(cb.commit(), Ok(()));
                let committed = start.elapsed();
                cb.wait_until_completed();
                if round >= 20 {
                    taken[0].push(committed);
                    taken[1].push(start.elapsed());
                }
            }
        }
        println!("     KiB   to its commit's return us   to its completion us (median)");
        for (n, taken) in CHUNKS.iter().zip(&mut taken) {
            let [committed, completed] = taken.each_mut().map(|times| {
                times.sort_unstable();
                times[times.len() / 2].as_secs_f64() * 1e6
            });
            println!("{:>8} {committed:>27.1} {completed:>22.1}", n * 64);
        }
    }

    /// A Managed buffer over a copy of host pages for the tests: `length` bytes at `pages`, their
    /// pointer refused, so over a copy made for it, or over the copy made before it of those pages.
    fn managed_over(device: &RtObj<RtDevice>, pages: HostPtr, length: u64) -> RtObj<RtBuffer> {
        // SAFETY: the callers' memory, never freed.
        let bytes = unsafe { HostRange::new(pages, length) };
        POINTER_REFUSED.set(true);
        let made = device.new_buffer_over_host_memory(bytes, MANAGED << 4, None);
        POINTER_REFUSED.set(false);
        let managed = made;
        let managed = managed.expect("a Managed buffer over a copy");
        assert!(managed.copied().is_some(), "over a copy");
        managed
    }

    /// The block of a known import of the `length` bytes at `pages`, their pointer refused, so a
    /// copy of them (`import_known`, as a pages block's view is), which a no-copy buffer over them
    /// then lies over. The test forgets it as it ends.
    fn known_copy(device: &RtObj<RtDevice>, pages: HostPtr, length: u64) -> rt::Block {
        let access = PagesAccess::Writable;
        POINTER_REFUSED.set(true);
        let known = import_known(device, "a test's view", pages, length, access, || {});
        POINTER_REFUSED.set(false);
        let (block, _, _) = known.expect("an import known to the device");
        assert!(super::super::copied::of(block.id).is_some(), "a copy");
        block
    }

    /// `pages` pages of 0x11 of the test's own, never freed, and the page size.
    fn test_pages(device: &RtObj<RtDevice>, pages: u64) -> (HostPtr, u64) {
        use crate::core::num::ToUsize as _;

        let page = device.facts().page_size;
        let layout = Layout::from_size_align((pages * page).to_usize(), page.to_usize());
        let layout = layout.expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: the test's own memory, never freed.
        unsafe { memory.write_bytes(0x11, (pages * page).to_usize()) };
        (HostPtr::from_ptr(memory), page)
    }

    /// The 64 bytes of `buffer` at `offset`, read by a blit into a Shared buffer of `device`'s on
    /// `queue`.
    fn blit_out(
        device: &RtObj<RtDevice>,
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        buffer: &RtObj<RtBuffer>,
        offset: u64,
    ) -> Vec<u8> {
        let out = device.new_buffer_of_length(64, 0);
        let out = out.expect("a buffer");
        let copy = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(buffer),
            source_offset: offset,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: 64,
        };
        blit_and_wait(queue, vec![copy]);
        read(out.contents(), 64)
    }

    /// On the GPU the test holds: a Managed buffer made over a copy of host pages made before it
    /// (a known import's, as a pages block's view is), the pages written since the copy last read
    /// them, reads the pages' bytes at its make though it is first used two commits later: where
    /// rt keeps a device copy, rt fills it from the copy at the next commit of any command buffer,
    /// the first empty one here, so the bytes are copied in at the make (`super::copied`'s docs,
    /// "Named to a device copy"); elsewhere the blit's commit syncs the bytes it reads.
    #[test]
    fn a_managed_buffer_over_an_older_copy_reads_its_bytes_at_the_make_two_commits_later_on_vulkan()
    {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let (pages, page) = test_pages(&device, 1);
        // A known import of the pages makes their copy, of their bytes then.
        let block = known_copy(&device, pages, page);
        let copy = super::super::copied::of(block.id).expect("a copy");
        // SAFETY: the test's pages, which no command buffer in flight uses.
        unsafe { pages.as_ptr::<u8>().write_bytes(0x44, 64) };
        let managed = managed_over(&device, pages, page);
        let over = managed.copied().expect("over a copy");
        assert!(Arc::ptr_eq(over, &copy), "over the copy made before it");
        println!("rt keeps a device copy: {}", managed.gpu_copy_apart());
        for _ in 0..2 {
            let empty = queue.command_buffer();
            let empty = empty.expect("a command buffer");
            assert_eq!(empty.commit(), Ok(()));
            empty.wait_until_completed();
        }
        let made = blit_out(&device, &queue, &managed, 0);
        assert_eq!(made, [0x44; 64], "the pages' bytes at the make");
        drop(managed);
        drop(device.known_blocks().forget(block.id));
    }

    /// On the GPU the test holds: a CPU write to a Managed buffer over a copy of host pages, inside
    /// a range `didModifyRange:` named, made after the name and before the commit of the first
    /// command buffer that names the buffer, reaches the GPU, as rt's copy of the range reads the
    /// copy's bytes there (`super::copied`'s docs, "Named to a device copy"). Where rt keeps a
    /// device copy, that commit compares the whole of a short buffer the GPU has not written, or
    /// just the range's chunk for `did_modify_range_only`. The next commit compares nothing.
    /// Elsewhere each blit's commit compares the chunk it reads.
    #[test]
    fn a_write_after_a_name_reaches_the_device_copy_at_the_commit_that_takes_it_on_vulkan() {
        use crate::core::num::ToU64 as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let (pages, page) = test_pages(&device, 2);
        let length = 2 * page;
        let managed = managed_over(&device, pages, length);
        let apart = managed.gpu_copy_apart();
        println!("rt keeps a device copy: {apart}");
        let compared = super::super::copied::BYTES_CODES[0];
        let chunk = super::super::copied::CHUNK.to_u64();
        let at = pages.wrapping_add(256);
        let named = NsRange::new(256, 64);
        for (only, byte) in [(false, 0x33), (true, 0x44)] {
            // SAFETY: the test's pages, which no command buffer in flight uses.
            unsafe { at.as_ptr::<u8>().write_bytes(0x22, 64) };
            if only {
                managed.did_modify_range_only(named);
            } else {
                managed.did_modify_range(named);
            }
            // SAFETY: as above.
            unsafe { at.as_ptr::<u8>().write_bytes(byte, 64) };
            let first = if apart && !only && length <= rt::WHOLE_COPY_IN {
                length
            } else {
                chunk
            };
            let again = if apart { 0 } else { chunk };
            for expected in [first, again] {
                let before = counted(compared);
                assert_eq!(blit_out(&device, &queue, &managed, 256), [byte; 64]);
                assert_eq!(
                    counted(compared),
                    before + expected,
                    "apart: {apart}, only: {only}"
                );
            }
        }
    }

    /// On the GPU the test holds: the ranges named to a Managed buffer's device copy go with the
    /// buffer (`super::copied`'s docs, "Named to a device copy"): a Managed buffer made again over
    /// the same copy of host pages (a known import's), after one over them went with a range
    /// named and never taken, holds none, so where rt keeps a device copy the commit of the first
    /// command buffer that names the new one compares nothing; elsewhere it compares the chunk
    /// the blit reads.
    #[test]
    fn a_managed_buffer_made_again_over_a_copy_holds_no_range_named_to_the_last_on_vulkan() {
        use crate::core::num::ToU64 as _;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let (pages, page) = test_pages(&device, 2);
        let block = known_copy(&device, pages, 2 * page);
        let copy = super::super::copied::of(block.id).expect("a copy");
        let first = managed_over(&device, pages, 2 * page);
        let over = first.copied().expect("over a copy");
        assert!(Arc::ptr_eq(over, &copy), "over the copy");
        let apart = first.gpu_copy_apart();
        println!("rt keeps a device copy: {apart}");
        // SAFETY: the test's pages, which no command buffer in flight uses.
        unsafe { (pages.wrapping_add(page).as_ptr::<u8>()).write_bytes(0x55, 64) };
        first.did_modify_range(NsRange::new(page, 64));
        drop(first);
        let again = managed_over(&device, pages, page);
        let over = again.copied().expect("over a copy");
        assert!(Arc::ptr_eq(over, &copy), "over the same copy");
        let compared = super::super::copied::BYTES_CODES[0];
        let chunk = super::super::copied::CHUNK.to_u64();
        let before = counted(compared);
        assert_eq!(blit_out(&device, &queue, &again, 0), [0x11; 64]);
        let compared_now = if apart { 0 } else { chunk };
        assert_eq!(counted(compared), before + compared_now, "apart: {apart}");
        drop(again);
        drop(device.known_blocks().forget(block.id));
    }

    /// On the GPU the test holds: copies between a texture and buffers over copies of host
    /// pages, whose rows lie a page apart, sync the rows' bytes: the CPU's bytes of the source's
    /// rows reach the texture, and the texture's rows reach the destination's pages, a byte the
    /// CPU wrote just past a row kept.
    #[test]
    fn texture_blits_sync_only_the_buffer_rows_on_vulkan() -> Result<(), &'static str> {
        use crate::core::platform::types::{MtlOrigin, MtlSize};

        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let source = over_a_copy(&device, false);
        let destination = over_a_copy(&device, false);
        let page = device.facts().page_size;
        let pitch = page;
        let offset = 16;
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 70,
            width: 4,
            height: 2,
            ..TextureDesc::default()
        });
        let texture = device.new_texture(&descriptor).ok_or("no texture")?;
        // SAFETY: the two 16-byte rows and the padding are inside the source's two pages.
        unsafe {
            source
                .pages
                .wrapping_add(offset)
                .as_ptr::<u8>()
                .write_bytes(0x22, 16);
            source
                .pages
                .wrapping_add(offset + pitch)
                .as_ptr::<u8>()
                .write_bytes(0x33, 16);
            destination
                .pages
                .wrapping_add(offset + 16)
                .as_ptr::<u8>()
                .write(0x44);
        }
        let size = MtlSize::new(4, 2, 1);
        let origin = MtlOrigin::new(0, 0, 0);
        blit_and_wait(
            &queue,
            vec![
                BlitCmd::CopyBufferToTexture {
                    source_buffer: Some(&source.buffer),
                    source_offset: offset,
                    source_bytes_per_row: pitch,
                    source_bytes_per_image: 0,
                    source_size: size,
                    destination_texture: Some(&texture),
                    destination_slice: 0,
                    destination_level: 0,
                    destination_origin: origin,
                    options: None,
                },
                BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(&texture),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: origin,
                    source_size: size,
                    destination_buffer: Some(&destination.buffer),
                    destination_offset: offset,
                    destination_bytes_per_row: pitch,
                    destination_bytes_per_image: 0,
                    options: None,
                },
            ],
        );
        let mut first = [0x22; 17];
        first[16] = 0x44;
        assert_eq!(read(destination.pages.wrapping_add(offset), 17), first);
        assert_eq!(
            read(destination.pages.wrapping_add(offset + pitch), 16),
            [0x33; 16]
        );
        Ok(())
    }

    /// A no-copy buffer read as widely spaced rows. Four commits read 16 or more rows,
    /// the last two crossing a 4 KiB boundary. A GPU write between them must be discarded
    /// across the entire copy at the next read, including bytes outside those rows.
    #[test]
    fn sparse_read_only_buffer_rows_reach_a_texture_on_vulkan() -> Result<(), &'static str> {
        use super::super::copied::{BYTES_CODES, CHUNK};
        use crate::core::num::ToUsize as _;
        use crate::core::platform::types::{MtlOrigin, MtlSize, NsRange};
        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let len = (256 * CHUNK).to_u64();
        let (pages, _) = test_pages(&device, len.div_ceil(device.facts().page_size));
        // SAFETY: test_pages keeps all the requested pages mapped for the process's life.
        let host = unsafe { HostRange::new(pages, len) };
        let source = over_host_memory(&device, "test", host, len, READ_ONLY, None, None, None)
            .map_err(|_| "no read-only copy")?;
        let copy = HostPtr::from_ptr(source.rt().contents().ok_or("no copy mapping")?.as_ptr());
        assert_ne!(pages, copy);
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 128,
            height: 64,
            usage: 1,
            ..TextureDesc::default()
        });
        let texture = device.new_texture(&descriptor).ok_or("no texture")?;
        let out = device.new_buffer_of_length(64 * 512, 0).ok_or("output")?;
        let gap = (2 * CHUNK + 64).to_u64();
        let origin = MtlOrigin::new(0, 0, 0);
        let pitch = (4 * CHUNK).to_u64();
        let code = BYTES_CODES[1];
        // SAFETY: outside the first window's rows, in the next window's first row.
        unsafe { pages.wrapping_add(gap).as_ptr::<u8>().write_bytes(0x42, 64) };
        for (i, (start, height)) in [
            (0, 16),
            (2 * CHUNK, 17),
            (CHUNK - 256, 64),
            (CHUNK - 256, 64),
        ]
        .into_iter()
        .enumerate()
        {
            let offset = start.to_u64();
            let size = MtlSize::new(128, height, 1);
            let last = offset + (height - 1) * pitch + 511;
            // SAFETY: the last byte of the last requested row lies inside the host buffer.
            unsafe {
                pages
                    .wrapping_add(last)
                    .as_ptr::<u8>()
                    .write(0x70 + u8::try_from(i).unwrap())
            };
            let before = counted(code);
            blit_and_wait(
                &queue,
                vec![
                    BlitCmd::CopyBufferToTexture {
                        source_buffer: Some(&source),
                        source_offset: offset,
                        source_bytes_per_row: pitch,
                        source_bytes_per_image: 0,
                        source_size: size,
                        destination_texture: Some(&texture),
                        destination_slice: 0,
                        destination_level: 0,
                        destination_origin: origin,
                        options: None,
                    },
                    BlitCmd::CopyTextureToBuffer {
                        source_texture: Some(&texture),
                        source_slice: 0,
                        source_level: 0,
                        source_origin: origin,
                        source_size: size,
                        destination_buffer: Some(&out),
                        destination_offset: 0,
                        destination_bytes_per_row: 512,
                        destination_bytes_per_image: 0,
                        options: None,
                    },
                ],
            );
            let expected = match i {
                0 | 1 => height * CHUNK.to_u64(),
                2 => 2 * height * CHUNK.to_u64(),
                _ => len,
            };
            assert_eq!(counted(code) - before, expected, "bytes copied on turn {i}");
            let rows: Vec<_> = (0..height)
                .flat_map(|y| read(pages.wrapping_add(offset + y * pitch), 512))
                .collect();
            assert_eq!(read(out.contents(), (512 * height).to_usize()), rows);
            assert_eq!(read(pages.wrapping_add(gap), 64), [0x42; 64]);
            let expected_gap = if i == 0 { 0x11 } else { 0x42 };
            assert_eq!(read(copy.wrapping_add(gap), 64), [expected_gap; 64]);
            if i == 2 {
                blit_and_wait(
                    &queue,
                    vec![BlitCmd::FillBuffer {
                        buffer: &source,
                        range: NsRange::new(gap, 64),
                        value: 0xaa,
                    }],
                );
                assert_eq!(read(pages.wrapping_add(gap), 64), [0x42; 64]);
            }
        }
        Ok(())
    }

    /// On the GPU the test holds: a copy a compute encoder declares with `useResources:`, as a
    /// shader that reaches it through an argument buffer's address asks, and binds not, is synced
    /// for its command buffer: the CPU's bytes copied in at the commit, and, declared for writing
    /// (`MTLResourceUsageRead | Write`), the copy's merged back at the completion; declared for
    /// reading alone, no work of its command buffer writes it, and its completion leaves the
    /// copy's bytes and the pages' as they were (`super::super::copied`'s docs, "Merged back at the
    /// completions of the command buffers that can write it"). A copy whose GPU writes are dropped
    /// takes the whole of its pages at the commit however it is declared, the GPU's bytes put
    /// back ("Writes dropped").
    #[test]
    fn a_copy_declared_with_use_resources_is_synced_on_vulkan() {
        use crate::core::platform::blit::ResourceRef;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        for (drops, usage) in [(false, 1), (true, 1), (false, 3), (true, 3)] {
            let c = over_a_copy(&device, drops);
            c.mark(&queue);
            let declare = ComputeCmd::UseResources {
                resources: &[Some(ResourceRef::Buffer(&c.buffer))],
                usage,
            };
            compute_and_wait(&queue, vec![declare]);
            let writes = usage & 2 != 0;
            let synced = (true, writes || drops);
            assert_eq!(c.synced(), synced, "drops: {drops}, usage: {usage}");
        }
    }

    /// On the GPU the test holds: a command buffer made before a reset of the device began, whose
    /// fill of a buffer over a copy of pages that the GPU's writes reach completes after it,
    /// writes nothing back into the pages, counted (`super::super::copied`'s docs, "Not after a
    /// reset"), and so does one made before the reset's end that completes after it; one made
    /// after the reset ended merges its fill back as before.
    #[test]
    fn a_completion_after_a_reset_merges_nothing_back_on_vulkan() {
        use super::super::copied::SKIPPED_AT_RESET_CODE;
        use crate::core::platform::types::NsRange;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let c = over_a_copy(&device, false);
        // A fill of the copy's 64 bytes from 128 with `value`, `between` its command buffer's make
        // and its encoding.
        let fill = |value: u8, between: &dyn Fn()| {
            let commands = queue.command_buffer();
            let commands = commands.expect("a command buffer");
            between();
            let encoder = commands.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            let fill = BlitCmd::FillBuffer {
                buffer: &c.buffer,
                range: NsRange::new(128, 64),
                value,
            };
            for cmd in [fill, BlitCmd::EndEncoding] {
                assert_eq!(
                    encoder.encode(cmd),
                    crate::core::platform::Encoded::RECORDED
                );
            }
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
        };
        let skipped = counted(SKIPPED_AT_RESET_CODE);
        fill(0x33, &|| device.reset_begins());
        let filled = || read(c.pages.wrapping_add(128), 64);
        assert_eq!(filled(), [0x11; 64], "merged back after the reset began");
        fill(0x44, &|| device.reset_ends());
        assert_eq!(filled(), [0x11; 64], "merged back after the reset ended");
        assert_eq!(counted(SKIPPED_AT_RESET_CODE), skipped + 2);
        fill(0x55, &|| {});
        assert_eq!(filled(), [0x55; 64], "not merged back after the reset");
        assert_eq!(counted(SKIPPED_AT_RESET_CODE), skipped + 2);
    }

    /// On the GPU the test holds, over a copy of pages the CPU writes, read-only pages' and
    /// others': a commit that reads a tiled texture over it, or a view of one, syncs the bytes it
    /// lies over where the texture takes them, at its first use and at the first after a
    /// `didModifyData`, and at no other, which copies nothing and reads what was taken. A command
    /// buffer that is never committed takes nothing: the next one that uses the texture takes the
    /// bytes as they are then. Of two command buffers that used it before either was committed,
    /// the first committed takes them.
    #[test]
    fn a_tiled_texture_over_a_copy_syncs_it_as_it_takes_the_bytes_alone_on_vulkan() {
        use super::super::copied::{BYTES_CODES, TILED_KEPT_CODE};
        use crate::core::platform::resource::Texture as _;
        use crate::core::platform::types::{MtlOrigin, MtlSize};
        use crate::rt_platform::RtCommandBuffer;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 64,
            height: 2,
            usage: 0x1,
            ..TextureDesc::default()
        });
        for drops in [true, false] {
            let c = over_a_copy(&device, drops);
            let texture = c.buffer.new_tiled_texture(&descriptor, 0, 256);
            let texture = texture.expect("a tiled texture over the buffer");
            assert!(texture.copied().is_some(), "over the copy");
            let view = texture.new_texture_view(80).expect("a view");
            // SAFETY: inside the test's own two pages, which no thread else writes.
            let write = |value: u8| unsafe { c.pages.as_ptr::<u8>().write_bytes(value, 512) };
            let synced = || counted(BYTES_CODES[usize::from(drops)]);
            // A command buffer that reads `texture` into a buffer of its own, not committed.
            let reads = |texture: &RtObj<RtTexture>| {
                let out = device.new_buffer_of_length(512, 0).expect("a buffer");
                let commands = queue.command_buffer().expect("a command buffer");
                let encoder = commands.blit_encoder().expect("a blit encoder");
                let copy = BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(texture),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::new(0, 0, 0),
                    source_size: MtlSize::new(64, 2, 1),
                    destination_buffer: Some(&out),
                    destination_offset: 0,
                    destination_bytes_per_row: 256,
                    destination_bytes_per_image: 512,
                    options: None,
                };
                let recorded = crate::core::platform::Encoded::RECORDED;
                assert_eq!(encoder.encode(copy), recorded);
                assert_eq!(encoder.encode(BlitCmd::EndEncoding), recorded);
                drop(encoder);
                (commands, out)
            };
            // What it read, once committed and complete, and whether its commit synced a byte.
            let ran = |(commands, out): (RtObj<RtCommandBuffer>, RtObj<RtBuffer>)| {
                let before = synced();
                assert_eq!(commands.commit(), Ok(()));
                commands.wait_until_completed();
                let bytes = read(out.contents(), 512);
                assert!(bytes.iter().all(|b| *b == bytes[0]), "{bytes:x?}");
                (bytes[0], synced() != before)
            };

            // Never committed: it takes nothing, and the next takes the bytes written since.
            write(0x21);
            drop(reads(&texture));
            write(0x22);
            assert_eq!(ran(reads(&texture)), (0x22, true), "its first take");
            let kept = counted(TILED_KEPT_CODE);
            write(0x23);
            for texture in [&texture, &view, &texture] {
                assert_eq!(ran(reads(texture)), (0x22, false), "no take, no sync");
            }
            assert_eq!(counted(TILED_KEPT_CODE), kept + 3);

            // Told of the write, through the view too, and taken once.
            for (told, value) in [(&texture, 0x24), (&view, 0x25)] {
                write(value);
                told.did_modify_data();
                drop(reads(&view));
                assert_eq!(ran(reads(&texture)), (value, true), "told of the write");
                assert_eq!(ran(reads(&view)), (value, false), "and once");
            }

            // Both used it before either was committed: the first committed takes the bytes.
            write(0x26);
            texture.did_modify_data();
            let (first, second) = (reads(&texture), reads(&view));
            write(0x27);
            assert_eq!(ran(second), (0x27, true), "committed first");
            write(0x28);
            assert_eq!(ran(first), (0x27, false), "encoded first");
        }
    }

    /// On the GPU the test holds: a texture over a buffer over a copy whose GPU writes are
    /// dropped, of a pitch at rt's alignment for its format, lies in the copy's block in place,
    /// with no copy of rt's between the buffer and an image of its own (rt's over-copies), as the
    /// copy is a Shared block of rt's ("A copy at the refusal point"). The CPU's writes to the
    /// pages before each commit reach a blit's read of the texture, copied in before the work
    /// that reads them; a command buffer whose use of the copy reads it alone puts nothing back
    /// at its completion.
    #[test]
    fn a_texture_over_a_read_only_copy_lies_in_place_on_vulkan() {
        use super::super::copied::{BACK_BYTES_CODE, COMMITS_CODES};
        use crate::core::platform::types::{MtlOrigin, MtlSize};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let c = over_a_copy(&device, true);
        let align = device
            .rt()
            .minimum_linear_texture_alignment(rt::PixelFormat::BGRA8Unorm);
        let pitch = (4 * 64_u64).next_multiple_of(align.expect("BGRA8Unorm's alignment"));
        assert!(
            2 * pitch <= 2 * device.facts().page_size,
            "two rows in the pages"
        );
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 64,
            height: 2,
            usage: 0x1,
            ..TextureDesc::default()
        });
        let texture = c.buffer.new_texture(&descriptor, 0, pitch);
        let texture = texture.expect("a texture over the buffer");
        let out = device.new_buffer_of_length(512, 0);
        let out = out.expect("a buffer");
        let metrics = || device.rt().counters().metrics();
        let over = |m: rt::Metrics| (m.over_copies, m.over_copies_imported);
        let codes = [BACK_BYTES_CODE, COMMITS_CODES[1]];
        let (before, counts) = (over(metrics()), codes.map(counted));
        let row = |y: u64| c.pages.wrapping_add(y * pitch).as_ptr::<u8>();
        for (y, value) in [(0, 0x22_u8), (1, 0x44)] {
            // SAFETY: inside the test's pages: two rows of the pitch, within two pages.
            unsafe { row(y).write_bytes(value, 256) };
            let copy = BlitCmd::CopyTextureToBuffer {
                source_texture: Some(&texture),
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: MtlSize::new(64, 2, 1),
                destination_buffer: Some(&out),
                destination_offset: 0,
                destination_bytes_per_row: 256,
                destination_bytes_per_image: 512,
                options: None,
            };
            blit_and_wait(&queue, vec![copy]);
            let rows = match y {
                0 => [[0x22; 256], [0x11; 256]].concat(),
                _ => [[0x22; 256], [0x44; 256]].concat(),
            };
            assert_eq!(
                read(out.contents(), 512),
                rows,
                "after the write of row {y}"
            );
        }
        assert_eq!(over(metrics()), before, "no over-copy");
        let counts_now = codes.map(counted);
        assert_eq!(
            counts_now,
            [counts[0], counts[1] + 2],
            "nothing merged back"
        );
        assert_eq!(read(c.copy, 256), [0x22; 256]);
    }

    /// Only a partial blit of a root texture with its own buffer layout, placed in the
    /// read-only copy, can narrow the sync. A view and a dead parent keep the broad fallback.
    #[test]
    fn partial_texture_readback_scopes_only_a_live_linear_root_on_vulkan()
    -> Result<(), &'static str> {
        use super::super::copied::{BYTES_CODES, CHUNK};
        use crate::core::num::ToUsize as _;
        use crate::core::platform::resource::Texture as _;
        use crate::core::platform::types::{MtlOrigin, MtlSize};
        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no device")?;
        let queue = device.new_command_queue().ok_or("no queue")?;
        let len = 2_u64 << 20;
        let (pages, _) = test_pages(&device, len.div_ceil(device.facts().page_size));
        // SAFETY: the test owns these pages for the rest of the process's life.
        let host = unsafe { HostRange::new(pages, len) };
        let source = over_host_memory(&device, "test", host, len, READ_ONLY, None, None, None)
            .map_err(|_| "source")?;
        let desc = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 4096,
            height: 64,
            usage: 1,
            ..TextureDesc::default()
        });
        let offset = 64_u64 << 10;
        let pitch = 4 * CHUNK.to_u64();
        let image = source.new_texture(&desc, offset, pitch).ok_or("texture")?;
        let placed = source
            .texture_lies_in_place(&desc, offset, pitch)
            .ok_or("placement")?;
        let view = image.new_texture_view(80).ok_or("view")?;
        let out = device.new_buffer_of_length(64 * pitch, 0).ok_or("output")?;
        let code = BYTES_CODES[1];
        let blit = |tex: &RtObj<RtTexture>, full: bool, expected: u64, value: u8| {
            let (x, y, w, h) = if full {
                (0, 0, 4096, 64)
            } else {
                (960, 8, 128, 17)
            };
            let at = offset + y * pitch + 4 * x;
            let row = w * 4;
            let last = at + (h - 1) * pitch + row - 1;
            // SAFETY: the first and last byte of each requested rectangle lie within len.
            // The next blit starts after the preceding one has completed.
            unsafe {
                pages.wrapping_add(at).as_ptr::<u8>().write(value);
                pages.wrapping_add(last).as_ptr::<u8>().write(value + 1);
            }
            let before = counted(code);
            blit_and_wait(
                &queue,
                vec![BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(tex),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::new(x, y, 0),
                    source_size: MtlSize::new(w, h, 1),
                    destination_buffer: Some(&out),
                    destination_offset: 0,
                    destination_bytes_per_row: row,
                    destination_bytes_per_image: 0,
                    options: None,
                }],
            );
            assert_eq!(counted(code) - before, expected);
            let expected: Vec<_> = (0..h)
                .flat_map(|dy| read(pages.wrapping_add(at + pitch * dy), row.to_usize()))
                .collect();
            assert_eq!(read(out.contents(), expected.len()), expected);
        };
        let whole = 64 * pitch;
        let narrow = if placed { 34 * CHUNK.to_u64() } else { whole };
        blit(&image, false, narrow, 0x21);
        blit(&image, false, narrow, 0x31);
        // A region copied into an independent private texture, then read back.
        let temp_desc = platform.texture_descriptor(&TextureDesc {
            pixel_format: 80,
            width: 128,
            height: 17,
            usage: 1,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        });
        let temp = device.new_texture(&temp_desc).ok_or("private image")?;
        let extent = MtlSize::new(128, 17, 1);
        let first_byte = offset + 8 * pitch + 4 * 960;
        // SAFETY: a texel inside the rectangle, after the previous blit completed.
        unsafe {
            pages
                .wrapping_add(first_byte + 12 * pitch + 288)
                .as_ptr::<u8>()
                .write(0xfe);
        }
        let before = counted(code);
        blit_and_wait(
            &queue,
            vec![
                BlitCmd::CopyTextureRegion {
                    source_texture: &image,
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::new(960, 8, 0),
                    source_size: extent,
                    destination_texture: &temp,
                    destination_slice: 0,
                    destination_level: 0,
                    destination_origin: MtlOrigin::default(),
                },
                BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(&temp),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::default(),
                    source_size: extent,
                    destination_buffer: Some(&out),
                    destination_offset: 0,
                    destination_bytes_per_row: 512,
                    destination_bytes_per_image: 0,
                    options: None,
                },
            ],
        );
        assert_eq!(counted(code) - before, narrow);
        let expected: Vec<_> = (0..17)
            .flat_map(|dy| read(pages.wrapping_add(first_byte + pitch * dy), 512))
            .collect();
        assert_eq!(read(out.contents(), expected.len()), expected);
        blit(&view, false, whole, 0x41);
        blit(&image, true, whole, 0x51);
        drop(source);
        blit(&image, false, len, 0x61);
        Ok(())
    }

    /// Threads that write pages without a pause, as a guest's vCPUs do, until they are held.
    #[cfg(not(target_os = "linux"))]
    struct Writers {
        /// The holds that last.
        holds: Arc<AtomicU64>,
        /// Whether each writes now.
        writing: Arc<[AtomicBool; 4]>,
        stop: Arc<AtomicBool>,
        threads: Vec<std::thread::JoinHandle<Vec<(usize, u32)>>>,
    }

    #[cfg(not(target_os = "linux"))]
    impl Writers {
        /// Four over the `pages` pages of `page` bytes at `first`: each adds 1 again and again to
        /// the first and the middle word of every fourth page.
        #[allow(clippy::disallowed_methods)] // a test's helper threads, which call no driver
        fn over(first: HostPtr, page: u64, pages: u64) -> Writers {
            let (holds, stop) = (
                Arc::new(AtomicU64::new(0)),
                Arc::new(AtomicBool::new(false)),
            );
            let writing: Arc<[AtomicBool; 4]> = Arc::default();
            let threads = (0..4_u64)
                .map(|n| {
                    let (holds, stop) = (Arc::clone(&holds), Arc::clone(&stop));
                    let writing = Arc::clone(&writing);
                    let words: Vec<usize> = (n..pages)
                        .step_by(4)
                        .flat_map(|p| [p * page, p * page + page / 2])
                        .map(|at| first.wrapping_add(at).as_ptr::<u32>().addr())
                        .collect();
                    std::thread::spawn(move || {
                        let mut sums: Vec<(usize, u32)> =
                            words.into_iter().map(|at| (at, 0)).collect();
                        // SAFETY: a word of the test's own pages, which this thread alone writes.
                        let word = |at: usize| std::ptr::with_exposed_provenance_mut::<u32>(at);
                        for (at, sum) in &mut sums {
                            // SAFETY: as above.
                            *sum = unsafe { word(*at).read_volatile() };
                        }
                        let me = &writing[usize::try_from(n).expect("small")];
                        while !stop.load(Ordering::SeqCst) {
                            for some in sums.chunks_mut(64) {
                                if holds.load(Ordering::SeqCst) != 0 {
                                    std::thread::yield_now();
                                    continue;
                                }
                                me.store(true, Ordering::SeqCst);
                                if holds.load(Ordering::SeqCst) == 0 {
                                    for (at, sum) in some {
                                        // SAFETY: as above.
                                        unsafe {
                                            let at = word(*at);
                                            at.write_volatile(at.read_volatile().wrapping_add(1));
                                        }
                                        *sum = sum.wrapping_add(1);
                                    }
                                }
                                me.store(false, Ordering::SeqCst);
                            }
                        }
                        sums
                    })
                })
                .collect();
            Writers {
                holds,
                writing,
                stop,
                threads,
            }
        }

        /// A host's way to hold them, which where `true` waits until none writes; where `holds`
        /// is false it answers yes and holds none.
        fn hold(&self, holds: bool) -> crate::guest_hold::HoldFn {
            let (count, writing) = (Arc::clone(&self.holds), Arc::clone(&self.writing));
            Arc::new(move |on| {
                match (holds, on) {
                    (false, _) => {}
                    (true, false) => {
                        count.fetch_sub(1, Ordering::SeqCst);
                    }
                    (true, true) => {
                        count.fetch_add(1, Ordering::SeqCst);
                        while writing.iter().any(|w| w.load(Ordering::SeqCst)) {
                            std::hint::spin_loop();
                        }
                    }
                }
                true
            })
        }

        /// Ends them: how many words hold another sum than what was added to them.
        fn lost(self) -> usize {
            self.stop.store(true, Ordering::SeqCst);
            (self.threads.into_iter())
                .flat_map(|t| t.join().expect("a writer"))
                .filter(|&(at, sum)| {
                    let word = std::ptr::with_exposed_provenance::<u32>(at);
                    // SAFETY: the test's own pages, which no thread writes any more.
                    unsafe { word.read_volatile() != sum }
                })
                .count()
        }
    }

    /// The host lets its guest run before the fallback for a refused pointer begins.
    /// The refusal is counted on entry to the fallback, before it allocates the copy.
    #[cfg(windows)]
    #[test]
    fn the_guest_runs_while_a_refused_pointer_is_copied_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let before = counted(IMPORTS_REFUSED);
        let observed = Arc::new(AtomicU64::new(u64::MAX));
        let at_release = Arc::clone(&observed);
        let guest = crate::guest_hold::guest(Some(Arc::new(move |hold| {
            if !hold {
                at_release.store(counted(IMPORTS_REFUSED), Ordering::Release);
            }
            true
        })));
        let copy = over_a_copy(&device, false);
        drop(guest);
        assert_eq!(observed.load(Ordering::Acquire), before);
        assert_eq!(counted(IMPORTS_REFUSED), before + 1);
        assert_eq!(copy.buffer.contents(), copy.pages);
        assert_eq!(read(copy.pages, 64), [0x11; 64]);
    }

    /// Off Linux, on the GPU the test holds: while the pages of a 1920 by 1080 picture are given to
    /// the GPU by their pointer, 24 times, without a texture and with one made over them, four
    /// threads write them without a pause, as a guest's do. No write is lost where the host holds
    /// them (`crate::guest_hold`), beside a thread for each of the host's CPUs that keeps it busy
    /// too. The test says how many words lost a write under a host that says it holds them and does
    /// not, and how long the holds were.
    #[cfg(not(target_os = "linux"))]
    #[test]
    #[allow(clippy::disallowed_methods)] // a test's helper threads, which call no driver
    fn no_write_of_the_guest_is_lost_as_its_pages_go_to_the_gpu_on_vulkan() {
        use crate::guest_hold::{HELD_CODE, HELD_MOST_CODE, HOLDS_CODE};

        const PITCH: u64 = 1920 * 4;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let page = device.facts().page_size;
        let length = (PITCH * 1080).next_multiple_of(page);
        let (first, _) = test_pages(&device, length / page);
        for run in 0..8 {
            let (textured, busy, holds) = (run & 4 != 0, run & 2 != 0, run & 1 != 0);
            let done = Arc::new(AtomicBool::new(false));
            let cpus = std::thread::available_parallelism().map_or(1, usize::from);
            let load: Vec<_> = (0..if busy { cpus } else { 0 })
                .map(|_| {
                    let done = Arc::clone(&done);
                    std::thread::spawn(move || {
                        while !done.load(Ordering::Relaxed) {
                            std::hint::spin_loop();
                        }
                    })
                })
                .collect();
            let writers = Writers::over(first, page, length / page);
            let guest = crate::guest_hold::guest(Some(writers.hold(holds)));
            let before = [HOLDS_CODE, HELD_CODE].map(counted);
            for _ in 0..24 {
                let known = import_known(
                    &device,
                    "a test's view",
                    first,
                    length,
                    PagesAccess::Writable,
                    || {},
                );
                let (block, _, address) = known.expect("an import known to the device");
                // SAFETY: the region's pages, which live to the test's end.
                let bytes = unsafe { HostRange::new(first, length) };
                let buffer = device.new_buffer(BufferDesc {
                    length,
                    options: vec![OptionSet::ResourceOptions(0)],
                    pinned_gpu_address: Some(address),
                    pin_block: None,
                    contents: Some(bytes),
                    no_copy: true,
                    deallocator: None,
                    zero_from: None,
                });
                let buffer = buffer.expect("a buffer in the block");
                if textured {
                    let descriptor = platform.texture_descriptor(&TextureDesc {
                        pixel_format: 80,
                        width: 1920,
                        height: 1080,
                        usage: 0x1,
                        ..TextureDesc::default()
                    });
                    let texture = buffer.new_texture(&descriptor, 0, PITCH);
                    drop(texture.expect("a texture over the buffer"));
                }
                drop(buffer);
                drop(device.known_blocks().forget(block.id));
            }
            drop(guest);
            let lost = writers.lost();
            done.store(true, Ordering::Relaxed);
            for thread in load {
                thread.join().expect("a busy thread");
            }
            let [times, us] = [HOLDS_CODE, HELD_CODE].map(counted);
            eprintln!(
                "{}, {}, {}: {lost} words lost a write; the guest held {} times, {} us in all, the \
                 longest so far {} us",
                if textured {
                    "import and texture"
                } else {
                    "import"
                },
                if busy { "busy" } else { "quiet" },
                if holds { "held" } else { "not held" },
                times - before[0],
                us - before[1],
                counted(HELD_MOST_CODE),
            );
            assert!(!holds || lost == 0, "{lost} words lost a write");
        }
    }

    /// On the GPU the test holds: an image for views in place over a buffer that lies in a copy of
    /// the host's pages whose GPU writes reach them (the import's floor where rt takes neither
    /// their pointer nor a dma-buf of theirs) is refused as "copied", with no texture made: its
    /// views, and those a retarget moves onto it, would name no copy, so the command buffers that
    /// use them would sync none, and the pages would miss the GPU's writes through them and they
    /// the CPU's (`RtObj::<RtBuffer>::new_texture_in_place_for_views`). An IOSurface's shape then
    /// takes an image of its own, as for any refusal (reims-vgpu's `surface_cache::shapes`, "In
    /// place").
    #[test]
    fn an_image_for_views_over_a_merging_copy_is_refused_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let c = over_a_copy(&device, false);
        assert!(!c.drops, "a copy whose GPU writes reach the pages");
        let align = device
            .rt()
            .minimum_linear_texture_alignment(rt::PixelFormat::BGRA8Unorm);
        let pitch = (4 * 64_u64).next_multiple_of(align.expect("BGRA8Unorm's alignment"));
        let desc = TextureDesc {
            pixel_format: 80,
            width: 64,
            height: 2,
            usage: 0x1,
            ..TextureDesc::default()
        };
        let mut fence = Unasked;
        let made = (c.buffer).new_texture_in_place_for_views(&desc, 0, pitch, &mut fence);
        assert_eq!(
            made.err(),
            Some("copied"),
            "no image in place over the copy"
        );
    }

    /// On the GPU the test holds, off Linux: the answer ahead of an import of the host's pages is
    /// the one an image for views in place over that import then gets, its why and the kind of
    /// memory it is kept for among it, for each usage, pitch and place of a table whose rows are
    /// made and refused; and the asking imports nothing.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn the_answer_ahead_of_an_import_is_the_make_s_over_it_on_vulkan() {
        /// A fence that lets every make go on.
        struct Open;
        impl RestoreFence for Open {
            fn before(&mut self) -> Result<(), &'static str> {
                Ok(())
            }

            fn after(&mut self) {}
        }

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let (pages, page) = test_pages(&device, 2);
        let length = 2 * page;
        let mut rows = Vec::new();
        for usage in [0x0, 0x1, 0x2, 0x4, 0x5] {
            for bytes_per_row in [128, 192, 256] {
                for offset in [0, 256, length - 8 * bytes_per_row] {
                    let desc = TextureDesc {
                        pixel_format: 80,
                        width: 32,
                        height: 8,
                        usage,
                        ..TextureDesc::default()
                    };
                    rows.push((desc, offset, bytes_per_row));
                }
            }
        }
        let imports = counted(IMPORTS_CODE);
        let ahead: Vec<_> = (rows.iter())
            .map(|(desc, offset, pitch)| {
                device.texture_over_pages_refused(length, desc, *offset, *pitch)
            })
            .collect();
        assert_eq!(counted(IMPORTS_CODE), imports, "nothing imported");

        // SAFETY: the test's own pages, never freed.
        let bytes = unsafe { HostRange::new(pages, length) };
        let buffer = device.new_buffer(BufferDesc {
            length,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
            contents: Some(bytes),
            no_copy: true,
            deallocator: None,
            zero_from: None,
        });
        let buffer = buffer.expect("a no-copy buffer");
        for ((desc, offset, pitch), ahead) in rows.iter().zip(ahead) {
            let made = buffer.new_texture_in_place_for_views(desc, *offset, *pitch, &mut Open);
            let refused = made.err().map(|why| (why, buffer.kept_memory(why)));
            assert_eq!(ahead, refused, "{desc:?} at {offset}, rows of {pitch}");
        }
    }

    /// A fence no make reaches: each of its calls fails the test.
    struct Unasked;

    impl RestoreFence for Unasked {
        fn before(&mut self) -> Result<(), &'static str> {
            panic!("nothing asked of rt over a copy");
        }

        fn after(&mut self) {
            panic!("nothing asked of rt over a copy");
        }
    }

    /// On the GPU the test holds: the completed handlers of a command buffer whose use of a copy
    /// can write it are handed on off rt's completion thread (`super::super::command`'s docs,
    /// "Handed on"): its wait returns once they ran, the copy's bytes merged back first, and those
    /// of a command buffer of its queue committed after it run after them.
    #[test]
    fn a_merging_command_buffer_s_handlers_run_in_order_before_its_wait_returns_on_vulkan() {
        use crate::core::platform::command::{CompletedHandler, CompletedInfo};
        use crate::core::platform::types::NsRange;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        let (source, other) = (of(64), of(64));
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        for round in 0..4 {
            let c = over_a_copy(&device, false);
            let ran = Arc::new(Mutex::new(Vec::new()));
            let see = |name: &'static str| -> CompletedHandler {
                let (ran, pages) = (Arc::clone(&ran), c.pages.wrapping_add(128).addr());
                Box::new(move |_: CompletedInfo| {
                    let merged = read(HostPtr::from_addr(pages), 64) == [0x77; 64];
                    ran.lock().push((name, merged));
                })
            };
            let blit = |cmd, name| {
                let commands = queue.command_buffer();
                let commands = commands.expect("a command buffer");
                commands.add_completed_handler(see(name));
                let encoder = commands.blit_encoder();
                let encoder = encoder.expect("a blit encoder");
                assert_eq!(
                    encoder.encode(cmd),
                    crate::core::platform::Encoded::RECORDED
                );
                assert_eq!(
                    encoder.encode(BlitCmd::EndEncoding),
                    crate::core::platform::Encoded::RECORDED
                );
                assert_eq!(commands.commit(), Ok(()));
                commands
            };
            let into = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&source),
                source_offset: 0,
                destination_buffer: Some(&c.buffer),
                destination_offset: 128,
                size: 64,
            };
            let fill = BlitCmd::FillBuffer {
                buffer: &other,
                range: NsRange::new(0, 64),
                value: 0x55,
            };
            let (first, second) = (blit(into, "merging"), blit(fill, "after"));
            first.wait_until_completed();
            assert_eq!(
                ran.lock().first().copied(),
                Some(("merging", true)),
                "round {round}: its handlers ran, the copy merged back first"
            );
            second.wait_until_completed();
            let names: Vec<&str> = ran.lock().iter().map(|(name, _)| *name).collect();
            assert_eq!(names, ["merging", "after"], "round {round}");
        }
    }

    /// On the GPU the test holds: a command buffer that waited for one of another queue, by an
    /// event that one signals, runs its completed handlers with the other's copy merged back into
    /// the pages, though the other's own handlers have not merged it: they are stopped as they
    /// begin, or are behind an earlier one of their queue that stays (`super::super::owed_merges`).
    /// The stop ends once the second's have run.
    #[test]
    fn a_command_buffer_completes_behind_the_merge_of_the_one_it_waited_for_on_vulkan() {
        use crate::core::platform::Encoded;
        use crate::core::platform::command::{CompletedHandler, CompletedInfo};
        use crate::core::platform::event::EventRef;
        use crate::core::platform::types::NsRange;
        use crate::rt_platform::RtCommandBuffer;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = || device.new_command_queue().expect("a command queue");
        let (queue, other) = (queue(), queue());
        let of = || device.new_buffer_of_length(64, 0).expect("a buffer");
        let (source, filled) = (of(), of());
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        for behind in [true, false] {
            let c = over_a_copy(&device, false);
            let event = device.new_event().expect("an event");
            let (begin, began) = std::sync::mpsc::channel();
            let (go, stopped) = std::sync::mpsc::channel::<()>();
            let (end, ended) = std::sync::mpsc::channel();
            let stay = move || {
                let _ = begin.send(());
                let seen = stopped.recv_timeout(std::time::Duration::from_secs(2));
                let _ = end.send(seen.is_ok());
            };
            let blit = |commands: &RtObj<RtCommandBuffer>, cmd| {
                let encoder = commands.blit_encoder().expect("a blit encoder");
                for cmd in [cmd, BlitCmd::EndEncoding] {
                    assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
                }
            };
            let fill = || BlitCmd::FillBuffer {
                buffer: &filled,
                range: NsRange::new(0, 64),
                value: 0x55,
            };
            if behind {
                let stays = queue.command_buffer().expect("a command buffer");
                blit(&stays, fill());
                stays.add_completed_handler(Box::new(move |_: CompletedInfo| stay()));
                assert_eq!(stays.commit(), Ok(()));
                // With no merge due yet, so on rt's thread, not among the handlers handed on.
                assert_eq!(began.recv(), Ok(()));
            } else {
                *device.owed_merges().stop.lock() = Some(Box::new(stay));
            }
            let first = queue.command_buffer().expect("a command buffer");
            let into = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&source),
                source_offset: 0,
                destination_buffer: Some(&c.buffer),
                destination_offset: 128,
                size: 64,
            };
            blit(&first, into);
            first.encode_signal(Some(EventRef::Event(&event)), 1);
            assert_eq!(first.commit(), Ok(()));

            let second = other.command_buffer().expect("a command buffer");
            assert_eq!(second.encode_wait(Some(EventRef::Event(&event)), 1), Ok(()));
            blit(&second, fill());
            let pages = c.pages.wrapping_add(128).addr();
            let merged = Arc::new(Mutex::new(None));
            let see = Arc::clone(&merged);
            let handler: CompletedHandler = Box::new(move |_: CompletedInfo| {
                *see.lock() = Some(read(HostPtr::from_addr(pages), 64) == [0x77; 64]);
                let _ = go.send(());
            });
            second.add_completed_handler(handler);
            assert_eq!(second.commit(), Ok(()));
            second.wait_until_completed();
            assert_eq!(
                *merged.lock(),
                Some(true),
                "behind one that stays: {behind}"
            );
            assert_eq!(ended.recv(), Ok(true), "run in the stop: {behind}");
            first.wait_until_completed();
            assert_eq!(read(HostPtr::from_addr(pages), 64), [0x77; 64]);
        }
    }

    /// On the GPU the test holds: a command buffer that waited for a signal in the middle of one of
    /// another queue, whose copy is written before it, completes while that one still waits behind
    /// it, and does not wait for its merge (`super::super::owed_merges`), which comes with its end.
    #[test]
    fn a_command_buffer_does_not_wait_for_the_merge_of_one_still_running_on_vulkan() {
        use crate::core::platform::Encoded;
        use crate::core::platform::event::{EventRef, SharedEvent as _};
        use crate::core::platform::types::{CommandBufferStatus, NsRange};
        use crate::rt_platform::RtCommandBuffer;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = || device.new_command_queue().expect("a command queue");
        let (queue, other) = (queue(), queue());
        let of = || device.new_buffer_of_length(64, 0).expect("a buffer");
        let (source, filled) = (of(), of());
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        let c = over_a_copy(&device, false);
        let event = device.new_event().expect("an event");
        let host = device.new_shared_event().expect("a shared event");
        let blit = |commands: &RtObj<RtCommandBuffer>, cmd| {
            let encoder = commands.blit_encoder().expect("a blit encoder");
            for cmd in [cmd, BlitCmd::EndEncoding] {
                assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
            }
        };
        let fill = || BlitCmd::FillBuffer {
            buffer: &filled,
            range: NsRange::new(0, 64),
            value: 0x55,
        };
        let first = queue.command_buffer().expect("a command buffer");
        let into = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&source),
            source_offset: 0,
            destination_buffer: Some(&c.buffer),
            destination_offset: 128,
            size: 64,
        };
        blit(&first, into);
        first.encode_signal(Some(EventRef::Event(&event)), 1);
        assert_eq!(first.encode_wait(Some(EventRef::Shared(&host)), 1), Ok(()));
        blit(&first, fill());
        assert_eq!(first.commit(), Ok(()));
        let second = other.command_buffer().expect("a command buffer");
        assert_eq!(second.encode_wait(Some(EventRef::Event(&event)), 1), Ok(()));
        blit(&second, fill());
        assert_eq!(second.commit(), Ok(()));
        second.wait_until_completed();
        assert_eq!(second.status(), CommandBufferStatus::COMPLETED);
        assert_ne!(first.status(), CommandBufferStatus::COMPLETED);
        let pages = c.pages.wrapping_add(128);
        assert_eq!(read(pages, 64), [0x11; 64], "merged at its end alone");
        host.set_signaled_value(1);
        first.wait_until_completed();
        assert_eq!(read(pages, 64), [0x77; 64]);
    }

    /// On the GPU the test holds: the completed handlers of a command buffer whose use of a copy
    /// can write it, handed on off rt's completion thread (`super::super::command`'s docs,
    /// "Handed on"), post the guest's completions and raise its interrupt, so they run with the
    /// wake slice (`crate::os::ask_wake_slice`) on the platform's queue of handlers handed on,
    /// whose thread the platform names with the first 15 bytes of `reims-vgpu.rt-handed-on`, all
    /// Linux keeps (`os/linux/threads.rs`). A rename of the queue, or its handlers run before
    /// the thread asked, shows here.
    #[cfg(target_os = "linux")]
    #[test]
    fn handlers_handed_on_run_with_the_wake_slice_on_vulkan() {
        use crate::core::platform::command::{CompletedHandler, CompletedInfo};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let source = device.new_buffer_of_length(64, 0);
        let source = source.expect("a buffer");
        let c = over_a_copy(&device, false);
        let ran = Arc::new(Mutex::new(Vec::new()));
        let note = Arc::clone(&ran);
        let handler: CompletedHandler = Box::new(move |_: CompletedInfo| {
            let name = std::thread::current().name().map(str::to_owned);
            note.lock().push((name, crate::os::own_slice()));
        });
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        commands.add_completed_handler(handler);
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        let into = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&source),
            source_offset: 0,
            destination_buffer: Some(&c.buffer),
            destination_offset: 128,
            size: 64,
        };
        let recorded = crate::core::platform::Encoded::RECORDED;
        assert_eq!(encoder.encode(into), recorded);
        assert_eq!(encoder.encode(BlitCmd::EndEncoding), recorded);
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        let ran = ran.lock();
        let [(name, slice)] = ran.as_slice() else {
            panic!("one handler run: {ran:?}")
        };
        let name = name.as_deref().unwrap_or("unnamed");
        assert!(
            name.len() == 15 && "reims-vgpu.rt-handed-on".starts_with(name),
            "the handed-on queue's thread: {name}"
        );
        assert_eq!(*slice, crate::os::WAKE_SLICE_NS, "{name}");
    }

    /// On the GPU the test holds: a command buffer that uses no copy, of a process none of whose
    /// copies escaped, syncs none, as the platform's own command buffers, its fills and
    /// write-backs, use none, though another process's copy escaped: a live copy keeps what it
    /// holds and its pages theirs, and no sync is counted.
    #[test]
    fn a_command_buffer_that_uses_no_copy_syncs_none_on_vulkan() {
        use super::super::copied::{
            BACK_BYTES_CODE, COMMITS_CODES, IN_BYTES_CODE, NS_CODES, SYNC_NS_CODE,
        };
        use crate::core::platform::command::EscapedCopies;
        use crate::core::platform::types::NsRange;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let other = device.new_buffer_of_length(64, 0);
        let other = other.expect("a buffer");
        let codes = [
            IN_BYTES_CODE,
            BACK_BYTES_CODE,
            SYNC_NS_CODE,
            COMMITS_CODES[0],
            COMMITS_CODES[1],
            NS_CODES[0],
            NS_CODES[1],
        ];
        for drops in [false, true] {
            let c = over_a_copy(&device, drops);
            let (ours, others) = (EscapedCopies::default(), EscapedCopies::default());
            others.add(&c.buffer.escaped_copy().expect("the copy under the buffer"));
            c.mark(&queue);
            let counts = codes.map(counted);
            let fill = BlitCmd::FillBuffer {
                buffer: &other,
                range: NsRange::new(0, 64),
                value: 0x55,
            };
            blit_and_wait_of(&queue, Some(&ours), vec![fill]);
            assert_eq!(read(other.contents(), 64), [0x55; 64]);
            assert_eq!(c.synced(), (false, false), "drops: {drops}");
            assert_eq!(codes.map(counted), counts, "no sync counted");
        }
    }

    /// Runs `cmds` in a compute encoder of a new command buffer of `queue`, optionally carrying
    /// `escapes`, and waits for it to complete.
    fn compute_and_wait_of(
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        escapes: Option<&crate::core::platform::command::EscapedCopies>,
        cmds: Vec<ComputeCmd<'_, RtPlatform>>,
    ) {
        use crate::core::platform::types::CommandBufferStatus;

        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        if let Some(escapes) = escapes {
            commands.reaches_escaped(escapes);
        }
        let encoder = commands.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        for cmd in cmds {
            assert_eq!(
                encoder.encode(cmd),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            encoder.encode(ComputeCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
    }

    /// Runs `cmds` in a render pass of a new command buffer of `queue`, optionally carrying
    /// `escapes`, and waits for it to complete.
    fn render_and_wait_of(
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        escapes: Option<&crate::core::platform::command::EscapedCopies>,
        pass: &crate::core::platform::values::RenderPassDesc<'_, RtPlatform>,
        cmds: Vec<crate::core::platform::render::RenderCmd<'_, RtPlatform>>,
    ) {
        use crate::core::platform::render::{RenderCmd, RenderEncoder as _};
        use crate::core::platform::types::CommandBufferStatus;

        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        if let Some(escapes) = escapes {
            commands.reaches_escaped(escapes);
        }
        let encoder = commands.render_encoder(pass);
        let encoder = encoder.expect("a render encoder");
        for cmd in cmds {
            assert_eq!(
                encoder.encode(cmd),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            encoder.encode(RenderCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
    }

    /// Creates a `Private` buffer initialized with `bytes` via a separate staging blit (call
    /// before sampling `coherence()` so the setup blit does not add Shared flushes to the window).
    fn private_bytes(
        device: &RtObj<RtDevice>,
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        bytes: &[u8],
    ) -> RtObj<RtBuffer> {
        let len = bytes.len() as u64;
        let staging = device.new_buffer_of_length(len, 0).expect("staging");
        let dst = device
            .new_buffer_of_length(len, 0x20)
            .expect("private buffer");
        // SAFETY: `staging` is Shared and `bytes.len()` bytes long.
        unsafe {
            staging
                .contents()
                .as_ptr::<u8>()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        blit_and_wait(
            queue,
            vec![BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&staging),
                source_offset: 0,
                destination_buffer: Some(&dst),
                destination_offset: 0,
                size: len,
            }],
        );
        dst
    }

    /// Runs a read-only unbound compute dispatch (`sum_args`, `reads_unbound && !writes_unbound`)
    /// using pre-populated `Private` `args` and `out` buffers, carrying `escapes` (zero bound
    /// Shared memory).
    fn dispatch_sum_args_private(
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        sum_args: &RtObj<crate::rt_platform::RtComputePipeline>,
        args: &RtObj<RtBuffer>,
        out: &RtObj<RtBuffer>,
        escapes: Option<&crate::core::platform::command::EscapedCopies>,
    ) {
        use crate::core::platform::types::{MtlSize, NsRange};

        compute_and_wait_of(
            queue,
            escapes,
            vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(sum_args),
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(args), Some(out)],
                    offsets: &[0, 0],
                    range: NsRange::new(0, 2),
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(1, 1, 1),
                    threads_per_threadgroup: MtlSize::new(1, 1, 1),
                },
            ],
        );
    }

    /// Prepares the `Private` written texture, argument buffer and target
    /// [`draw_argwrite_private`] draws with, ahead of any `coherence()` window.
    fn argwrite_private_setup(
        platform: &RtPlatform,
        device: &RtObj<RtDevice>,
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
    ) -> (
        RtObj<super::super::texture::RtTexture>,
        RtObj<RtBuffer>,
        RtObj<super::super::texture::RtTexture>,
    ) {
        use crate::core::platform::resource::Texture as _;

        let target = device
            .new_texture(&platform.texture_descriptor(&TextureDesc {
                width: 1,
                height: 1,
                usage: 4,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }))
            .expect("private target");
        let written = device
            .new_texture(&platform.texture_descriptor(&TextureDesc {
                width: 1,
                height: 1,
                usage: 3,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }))
            .expect("private written");
        let args = private_bytes(device, queue, &written.gpu_resource_id().to_le_bytes());
        (written, args, target)
    }

    /// Runs a writing unbound render pass (`tri_vert` + `render_argwrite`, `writes_unbound`)
    /// against pre-allocated `Private` resources alone, carrying `escapes` (zero bound Shared
    /// memory).
    fn draw_argwrite_private(
        queue: &<RtPlatform as crate::core::platform::Platform>::CommandQueue,
        argwrite: &RtObj<super::super::render_pipeline::RtRenderPipeline>,
        written: &RtObj<super::super::texture::RtTexture>,
        args: &RtObj<RtBuffer>,
        target: &RtObj<super::super::texture::RtTexture>,
        escapes: Option<&crate::core::platform::command::EscapedCopies>,
    ) {
        use crate::core::platform::blit::ResourceRef;
        use crate::core::platform::render::{RenderCmd, RenderStage};
        use crate::core::platform::types::{ClearColor, NsRange};
        use crate::core::platform::values::{AttachmentDesc, RenderPassDesc};

        let declared = [Some(ResourceRef::Texture(written))];
        let pass = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            store_action: 0,
            clear: ClearColor::default(),
            ..AttachmentDesc::color(target)
        });
        render_and_wait_of(
            queue,
            escapes,
            &pass,
            vec![
                RenderCmd::UseResources {
                    resources: &declared,
                    usage: 2,
                },
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(argwrite),
                },
                RenderCmd::SetBuffers {
                    stage: RenderStage::Fragment,
                    buffers: &[Some(args)],
                    offsets: &[0],
                    range: NsRange::new(0, 1),
                },
                RenderCmd::primitives(3, 0, 3),
            ],
        );
    }

    /// Compiles `sum_args` (`reads_unbound && !writes_unbound`) and `tri_vert` + `render_argwrite`
    /// (`writes_unbound`) on `device`.
    fn unbound_pipelines(
        device: &RtObj<RtDevice>,
    ) -> (
        RtObj<crate::rt_platform::RtComputePipeline>,
        RtObj<super::super::render_pipeline::RtRenderPipeline>,
    ) {
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::values::{ColorAttachmentDesc, FullRenderPipelineDesc};

        const ARGS: &[u8] = include_bytes!("../../../../tests/shaders/argument_buffers.metallib");
        const VERT: &[u8] = include_bytes!("../../../../tests/shaders/vert.metallib");
        const ARGWRITE: &[u8] =
            include_bytes!("../../../../tests/shaders/render_argwrite.metallib");
        let func = |bytes: &[u8], name: &str| {
            let lib = device
                .new_library(bytes)
                .expect("metallib")
                .expect("library");
            lib.new_function(name).expect("function")
        };
        let sum = func(ARGS, "sum_args");
        let sum_pipe = device
            .new_compute_pipeline_state_for_function(Some(&sum))
            .expect("sum_args state")
            .expect("sum_args state");
        let vert = func(VERT, "tri_vert");
        let frag = func(ARGWRITE, "render_argwrite");
        let mut desc = FullRenderPipelineDesc::new(&vert, Some(&frag));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        let write_pipe = device
            .new_render_pipeline_state_full(&desc)
            .expect("argwrite state")
            .expect("argwrite state");
        (sum_pipe, write_pipe)
    }

    /// On the GPU the test holds: a copy whose identity escaped (`super::super::copied`'s docs,
    /// "And for every command buffer of its process once it escaped"), as an app's read of its
    /// buffer's `gpuAddress`, or of the `gpuResourceID` of a texture over it, makes it, is synced
    /// at the commits of its process's command buffers whose commands may reach memory outside
    /// their bound slots, though none of their encoders sets or declares it: skipped by a commit
    /// of a plain blit, which reaches none; synced as a read at a commit whose one kernel may
    /// only read such memory (`sum_args`, rt's `reads_unbound` alone): the CPU's bytes copied in,
    /// a copy whose GPU writes reach the pages not merged back, and one whose writes are dropped
    /// put back by that copy-in; and synced as a write at a commit of a pass that may write such
    /// memory (`render_argwrite`, rt's `writes_unbound`): copied in, and merged back or put back.
    /// The test reads the copy and the pages (`OverACopy::synced`): the kernel's and the pass's
    /// own outputs are Private and unread, their commits there for what rt finds of them.
    #[test]
    fn an_escaped_copy_no_encoder_names_is_synced_at_its_process_s_commits_on_vulkan() {
        use crate::core::platform::command::EscapedCopies;
        use crate::core::platform::types::NsRange;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let (sum_args, argwrite) = unbound_pipelines(&device);
        let other = device.new_buffer_of_length(64, 0);
        let other = other.expect("a buffer");
        for drops in [false, true] {
            let c = over_a_copy(&device, drops);
            let escapes = EscapedCopies::default();
            escapes.add(&c.buffer.escaped_copy().expect("the copy under the buffer"));
            c.mark(&queue);
            let fill = BlitCmd::FillBuffer {
                buffer: &other,
                range: NsRange::new(0, 64),
                value: 0x55,
            };
            // 1. Plain blit (`!reads_unbound && !writes_unbound`): escaped copy is skipped.
            blit_and_wait_of(&queue, Some(&escapes), vec![fill]);
            assert_eq!(read(other.contents(), 64), [0x55; 64]);
            assert_eq!(
                c.synced(),
                (false, false),
                "drops: {drops}: plain blit skips escaped copy"
            );

            // 2. Unbound read alone (`reads_unbound && !writes_unbound`): copied in, no merge-back
            //    on a merging copy (`copy_drops` still puts back offset 128 on `drops == true`).
            let addr = c.buffer.gpu_address().to_le_bytes();
            let args = private_bytes(&device, &queue, &[addr, addr].concat());
            let private_out = device.new_buffer_of_length(16, 0x20).expect("private out");
            dispatch_sum_args_private(&queue, &sum_args, &args, &private_out, Some(&escapes));
            assert_eq!(
                c.synced(),
                (true, drops),
                "drops: {drops}: unbound read copies in without merge-back"
            );

            // 3. Unbound write (`writes_unbound`): fresh copy verifies both copy-in and merge-back.
            let cw = over_a_copy(&device, drops);
            let escapes_w = EscapedCopies::default();
            escapes_w.add(&cw.buffer.escaped_copy().expect("the copy under the buffer"));
            cw.mark(&queue);
            let (written_tex, write_args, write_target) =
                argwrite_private_setup(&platform, &device, &queue);
            draw_argwrite_private(
                &queue,
                &argwrite,
                &written_tex,
                &write_args,
                &write_target,
                Some(&escapes_w),
            );
            assert_eq!(
                cw.synced(),
                (true, true),
                "drops: {drops}: unbound write syncs both ways"
            );
        }
    }

    /// On the GPU the test holds: each copy whose identity escaped is declared to rt at each
    /// commit of its process's command buffers that syncs it, though no encoder binds or declares
    /// it, and nothing else is (`super::super::copied`'s docs, "Declared to rt"): a copy listed as
    /// an app's read of its buffer's `gpuAddress` lists it, and a residency set of three members
    /// lists the copy under the one that lies over a copy, as the decoder lists at each member's
    /// note, and nothing for the other two, a Shared and a Private buffer of rt's own; a live copy
    /// no object of which escaped is listed nowhere. A commit of another process declares none,
    /// and a commit of a plain blit, which reaches no memory outside its bound slots, syncs and
    /// declares none. A commit whose one kernel may only read such memory (`sum_args`, rt's
    /// `reads_unbound` alone) declares the two listed copies as reads (rt's
    /// `declare_read_block`), and one of a pass that may write it (`render_argwrite`, rt's
    /// `writes_unbound`) as writes (rt's `use_heap`): each counts a declaration for each of the
    /// two copies it synced, not the set's members, and the commit once. Where rt flushes the
    /// Shared memory a command buffer binds (a fill of a Shared buffer shows it), it flushes the
    /// read declarations' blocks before the submission and invalidates none at the completion,
    /// and flushes the write declarations' before the submission and flushes then invalidates
    /// them before the completion (rt's docs, "Shared memory's coherence"), with no call
    /// failing; where it does not, its counts stay as they were. rt reads a host-coherent type as
    /// not coherent only in its own tests, which check `declare_read_block`'s flush, so on a device
    /// whose Shared memory is host-coherent the flush arms here do not run.
    #[test]
    fn an_escaped_copy_is_declared_to_rt_at_the_commit_that_syncs_it_on_vulkan() {
        use super::super::copied::{DECLARATIONS_CODE, DECLARING_COMMITS_CODE};
        use crate::core::platform::command::EscapedCopies;
        use crate::core::platform::types::NsRange;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let (sum_args, argwrite) = unbound_pipelines(&device);
        let of = |options| device.new_buffer_of_length(64, options);
        let of = |options| of(options).expect("a buffer");
        // `MTLResourceStorageModePrivate`: the escaped commits bind no Shared memory of their own.
        let (shared, private) = (of(0), of(0x20));
        let fill = |buffer| BlitCmd::FillBuffer {
            buffer,
            range: NsRange::new(0, 64),
            value: 0x55,
        };
        // rt's Shared coherence calls: flushes and their bytes, invalidates and their bytes, and
        // those that failed.
        let coherence = || {
            let m = device.rt().counters().metrics();
            [
                m.shared_flushes,
                m.shared_flushed_bytes,
                m.shared_invalidates,
                m.shared_invalidated_bytes,
                m.shared_coherence_failures,
            ]
        };
        let since = |before: [u64; 5]| {
            let now = coherence();
            [0, 1, 2, 3, 4].map(|i| now[i] - before[i])
        };
        let before = coherence();
        blit_and_wait(&queue, vec![fill(&shared)]);
        let flushes = since(before)[1] > 0;
        let codes = [DECLARATIONS_CODE, DECLARING_COMMITS_CODE];
        for drops in [false, true] {
            let (address, residency) = (over_a_copy(&device, drops), over_a_copy(&device, drops));
            // Live on the device, but no object over it escaped.
            let resident = over_a_copy(&device, drops);
            let (escapes, others) = (EscapedCopies::default(), EscapedCopies::default());
            escapes.add(
                &address
                    .buffer
                    .escaped_copy()
                    .expect("the copy under the buffer"),
            );
            let set = [&shared, &residency.buffer, &private];
            let mut listed = 0;
            for member in set {
                if let Some(copy) = member.escaped_copy() {
                    escapes.add(&copy);
                    listed += 1;
                }
            }
            assert_eq!(listed, 1, "the set's one member over a copy");
            let mut blocks = 0;
            for c in [&address, &residency] {
                let copied = c.buffer.copied().expect("a copy under the buffer");
                blocks += copied.block().expect("rt's block of the copy").len;
            }
            for c in [&address, &residency, &resident] {
                c.mark(&queue);
            }
            let (written_tex, write_args, write_target) =
                argwrite_private_setup(&platform, &device, &queue);
            let counts = codes.map(counted);
            // 1. Another process's unbound write declares none of our escaped copies.
            draw_argwrite_private(
                &queue,
                &argwrite,
                &written_tex,
                &write_args,
                &write_target,
                Some(&others),
            );
            assert_eq!(
                codes.map(counted),
                counts,
                "drops: {drops}: another process's"
            );

            // 2. Plain blit on our process (`!reads_unbound && !writes_unbound`) declares none.
            let before = coherence();
            blit_and_wait_of(&queue, Some(&escapes), vec![fill(&private)]);
            assert_eq!(
                since(before),
                [0; 5],
                "drops: {drops}: plain blit makes no coherence calls"
            );
            assert_eq!(codes.map(counted), counts, "drops: {drops}: plain blit");
            assert_eq!(address.synced(), (false, false), "drops: {drops}");
            assert_eq!(residency.synced(), (false, false), "drops: {drops}");

            // 3. Unbound read alone (`reads_unbound && !writes_unbound`): `declare_read_block`
            //    flushes before submission with zero completion invalidates.
            let read_args = private_bytes(
                &device,
                &queue,
                &[
                    address.buffer.gpu_address().to_le_bytes(),
                    residency.buffer.gpu_address().to_le_bytes(),
                ]
                .concat(),
            );
            let read_out = of(0x20);
            let before = coherence();
            dispatch_sum_args_private(&queue, &sum_args, &read_args, &read_out, Some(&escapes));
            let [
                flushed,
                flushed_bytes,
                invalidated,
                invalidated_bytes,
                failed,
            ] = since(before);
            if flushes {
                assert!(
                    flushed >= 1 && flushed_bytes >= blocks,
                    "drops: {drops}: declare_read_block flushed the escaped copies' blocks"
                );
                assert_eq!(
                    (invalidated, invalidated_bytes),
                    (0, 0),
                    "drops: {drops}: declare_read_block does not invalidate on completion"
                );
            } else {
                let calls = [flushed, flushed_bytes, invalidated, invalidated_bytes];
                assert_eq!(calls, [0; 4], "drops: {drops}: no call where rt makes none");
            }
            assert_eq!(failed, 0, "drops: {drops}: no coherence call failed");
            assert_eq!(address.synced(), (true, drops), "drops: {drops}");
            assert_eq!(residency.synced(), (true, drops), "drops: {drops}");
            assert_eq!(
                resident.synced(),
                (false, false),
                "drops: {drops}: never escaped"
            );
            assert_eq!(
                codes.map(counted),
                [counts[0] + 2, counts[1] + 1],
                "drops: {drops}: read-only unbound commit declared the two escaped copies once"
            );

            // 4. Unbound write (`writes_unbound`): fresh copies verify `use_heap` flushes and
            //    invalidates both blocks and syncs both ways.
            let (addr_w, res_w, resident_w) = (
                over_a_copy(&device, drops),
                over_a_copy(&device, drops),
                over_a_copy(&device, drops),
            );
            let escapes_w = EscapedCopies::default();
            for c in [&addr_w, &res_w] {
                escapes_w.add(&c.buffer.escaped_copy().expect("the copy under the buffer"));
            }
            let mut blocks_w = 0;
            for c in [&addr_w, &res_w] {
                let copied = c.buffer.copied().expect("a copy under the buffer");
                blocks_w += copied.block().expect("rt's block of the copy").len;
            }
            for c in [&addr_w, &res_w, &resident_w] {
                c.mark(&queue);
            }
            let counts = codes.map(counted);
            let before = coherence();
            draw_argwrite_private(
                &queue,
                &argwrite,
                &written_tex,
                &write_args,
                &write_target,
                Some(&escapes_w),
            );
            let [
                flushed,
                flushed_bytes,
                invalidated,
                invalidated_bytes,
                failed,
            ] = since(before);
            eprintln!(
                "drops {drops}: rt flushes bound Shared memory: {flushes}; the escaped copies' \
                 blocks: {blocks_w} bytes; at the escaped write commit and its completion: \
                 shared_flushes +{flushed}, shared_flushed_bytes +{flushed_bytes}, \
                 shared_invalidates +{invalidated}, shared_invalidated_bytes \
                 +{invalidated_bytes}, shared_coherence_failures +{failed}"
            );
            if flushes {
                assert!(
                    flushed >= 1 && flushed_bytes >= blocks_w,
                    "drops: {drops}: rt flushed the escaped copies' blocks"
                );
                assert!(
                    invalidated >= 1 && invalidated_bytes >= blocks_w,
                    "drops: {drops}: rt invalidated the escaped copies' blocks"
                );
            } else {
                let calls = [flushed, flushed_bytes, invalidated, invalidated_bytes];
                assert_eq!(calls, [0; 4], "drops: {drops}: no call where rt makes none");
            }
            assert_eq!(failed, 0, "drops: {drops}: no coherence call failed");
            assert_eq!(addr_w.synced(), (true, true), "drops: {drops}");
            assert_eq!(res_w.synced(), (true, true), "drops: {drops}");
            assert_eq!(
                resident_w.synced(),
                (false, false),
                "drops: {drops}: never escaped"
            );
            assert_eq!(
                codes.map(counted),
                [counts[0] + 2, counts[1] + 1],
                "drops: {drops}: the two copies the commit synced declared at it, not the \
                 residency set's {} members nor the copy that never escaped",
                set.len()
            );
        }
    }

    /// On the GPU the test holds: a buffer pinned over 256 bytes of the second page of a copy of
    /// two pages, their pointer refused, bound through `setBuffers:` (`super::copied`'s
    /// `Used::buffer`):
    /// - bound to a read-only compute slot (`add_one`'s `in`), `refine_writes` demotes it to
    ///   read-only: page 1 is copied in once (`compared + 4096`), `add_one` sees the CPU bytes,
    ///   page 1's copy bytes at +128 are not merged back, and page 0 stays untouched;
    /// - bound to a written compute slot (`add_one`'s `out`), `rt.wrote_block` keeps the write:
    ///   page 1 is compared twice (`compared + 2 * 4096`), the GPU's write merges back to page 1,
    ///   and page 0 stays untouched;
    /// - synchronized alone (`synchronizeResource:`): rt records nothing for a buffer with no
    ///   device copy (rt's `BlitCommandEncoder::synchronize_resource`), so no command writes the
    ///   copy's block and its use reads it alone: page 1 is copied in once (`compared + 4096`),
    ///   the copy's bytes there are not merged back, and page 0 stays untouched.
    #[test]
    fn a_pinned_sub_buffer_syncs_only_its_own_chunks_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::blit::ResourceRef;
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::{MtlSize, NsRange};

        const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device
            .new_library(ADD)
            .expect("a metallib")
            .expect("a library");
        let function = library.new_function("add_one").expect("a function");
        let add = device
            .new_compute_pipeline_state_for_function(Some(&function))
            .expect("a compute state")
            .expect("a compute state");
        let of = |length| device.new_buffer_of_length(length, 0).expect("a buffer");
        let (out, zeros) = (of(16), of(16));
        let page = device.facts().page_size;
        let layout = Layout::from_size_align((2 * page).to_usize(), page.to_usize())
            .expect("a two-page layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: the test's own memory, freed below once the copy's release ran.
        unsafe { memory.write_bytes(0x11, (2 * page).to_usize()) };
        let pages = HostPtr::from_ptr(memory);
        let released = Arc::new(AtomicBool::new(false));
        let release = Arc::clone(&released);
        POINTER_REFUSED.set(true);
        let known = import_known(
            &device,
            "sub-buffer scope test",
            pages,
            2 * page,
            PagesAccess::Writable,
            move || release.store(true, Ordering::Release),
        );
        POINTER_REFUSED.set(false);
        let (block, _, at) = known.expect("an import known to the device");
        let copy = block.contents.expect("rt's mapping of the copy");
        let copy = HostPtr::from_ptr(copy.as_ptr());
        let desc = BufferDesc {
            length: 256,
            pin_block: Some(block.id.get()),
            ..pinned(at + page, 0, None)
        };
        let sub = device
            .new_buffer(desc)
            .expect("a sub-buffer pinned on page 1");
        let threads = || ComputeCmd::DispatchThreads {
            threads_per_grid: MtlSize::new(4, 1, 1),
            threads_per_threadgroup: MtlSize::new(4, 1, 1),
        };
        let compared = super::super::copied::BYTES_CODES[0];

        // 1. Read-only slot (`in`): `refine_writes` skips merge-back; only page 1 is copied in.
        // SAFETY: offsets lie within the two-page allocations; no command buffer is in flight.
        unsafe {
            pages.as_ptr::<u8>().write_bytes(0x22, 64);
            pages
                .wrapping_add(page)
                .as_ptr::<u8>()
                .write_bytes(0x44, 16);
            copy.wrapping_add(128).as_ptr::<u8>().write_bytes(0x33, 64);
            copy.wrapping_add(page + 128)
                .as_ptr::<u8>()
                .write_bytes(0x55, 64);
        }
        let before = counted(compared);
        compute_and_wait(
            &queue,
            vec![
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&out), Some(&sub)],
                    offsets: &[0, 0],
                    range: NsRange::new(0, 2),
                },
                threads(),
            ],
        );
        assert_eq!(counted(compared), before + 4096, "one chunk copied in once");
        assert_eq!(read(out.contents(), 16), [0x45, 0x44, 0x44, 0x44].repeat(4));
        assert_eq!(read(copy, 64), [0x11; 64], "page 0 not copied in");
        assert_eq!(
            read(pages.wrapping_add(128), 64),
            [0x11; 64],
            "page 0 not merged back"
        );
        assert_eq!(
            read(pages.wrapping_add(page + 128), 64),
            [0x11; 64],
            "page 1 not merged back on read-only slot"
        );

        // 2. Written slot (`out`): `rt.wrote_block` keeps the write; page 1 merges back, page 0
        //    stays untouched.
        let before = counted(compared);
        compute_and_wait(
            &queue,
            vec![
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&sub), Some(&zeros)],
                    offsets: &[128, 0],
                    range: NsRange::new(0, 2),
                },
                threads(),
            ],
        );
        assert_eq!(counted(compared), before + 2 * 4096, "one chunk, twice");
        assert_eq!(read(copy, 64), [0x11; 64], "page 0 still not copied in");
        assert_eq!(
            read(pages.wrapping_add(128), 64),
            [0x11; 64],
            "page 0 still not merged back"
        );
        assert_eq!(
            read(pages.wrapping_add(page + 128), 16),
            [1, 0, 0, 0].repeat(4),
            "page 1 merged back"
        );

        // 3. Synchronized alone: rt records nothing, so its use reads the copy alone; page 1 is
        //    copied in once, the copy's bytes at +192 are not merged back, page 0 stays untouched.
        // SAFETY: offsets lie within the two-page allocations; no command buffer is in flight.
        unsafe {
            pages
                .wrapping_add(page + 16)
                .as_ptr::<u8>()
                .write_bytes(0x66, 16);
            copy.wrapping_add(page + 192)
                .as_ptr::<u8>()
                .write_bytes(0x77, 64);
        }
        let before = counted(compared);
        blit_and_wait(
            &queue,
            vec![BlitCmd::SynchronizeResource {
                resource: Some(ResourceRef::Buffer(&sub)),
            }],
        );
        assert_eq!(counted(compared), before + 4096, "one chunk copied in once");
        assert_eq!(
            read(copy.wrapping_add(page + 16), 16),
            [0x66; 16],
            "page 1 copied in"
        );
        assert_eq!(
            read(pages.wrapping_add(page + 192), 64),
            [0x11; 64],
            "page 1 not merged back after a synchronize alone"
        );
        assert_eq!(read(copy, 64), [0x11; 64], "page 0 still not copied in");
        assert_eq!(
            read(pages.wrapping_add(128), 64),
            [0x11; 64],
            "page 0 still not merged back"
        );
        drop(sub);
        drop(device.known_blocks().forget(block.id));
        let ran = || released.load(Ordering::Acquire);
        assert!(waits_for(ran), "the copy's release ran");
        // SAFETY: the copy's release ran: nothing reads or writes the pages since.
        unsafe { std::alloc::dealloc(memory, layout) };
    }

    /// On the GPU the test holds: a kernel's write of a Managed buffer over a copy of host pages,
    /// their pointer refused, reaches the pages as Metal's Managed rule has it. Where rt keeps a
    /// device copy (a GPU with memory of its own) the kernel writes that copy, and rt's
    /// `wrote_block` names no write of the copy's block (`super::copied`'s docs, "Refined by what
    /// rt's recorded commands actually write"): a command buffer that only dispatches leaves the
    /// pages as they were, and its commit compares nothing, none of the buffer's bytes named to
    /// the device copy (`super::copied`'s docs, "Named to a device copy"); a later
    /// `synchronizeResource:` alone, rt's copy of the device copy into the block, is merged back
    /// (the page compared twice); and a dispatch with a synchronize after it in one command
    /// buffer is merged back at its completion. Where rt keeps none, the buffer's bytes are the
    /// block's, as a Shared buffer's: the dispatch alone is merged back, and the synchronize alone
    /// records nothing and merges nothing.
    #[test]
    fn a_managed_copy_s_kernel_write_reaches_its_pages_at_a_synchronize_on_vulkan() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::blit::ResourceRef;
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::{CommandBufferStatus, MtlSize, NsRange};

        const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(ADD);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("add_one");
        let function = function.expect("a function");
        let add = device.new_compute_pipeline_state_for_function(Some(&function));
        let add = add.expect("a compute state").expect("a compute state");
        let of = |length| device.new_buffer_of_length(length, 0);
        let of = |length| of(length).expect("a buffer");
        let (zeros, twos) = (of(16), of(16));
        let words = twos.contents().as_ptr::<[u32; 4]>();
        // SAFETY: the Shared buffer's 16 bytes, mapped while it lives.
        unsafe { words.write([2; 4]) };
        let page = device.facts().page_size;
        let layout = Layout::from_size_align(page.to_usize(), page.to_usize());
        let layout = layout.expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: the test's own memory, never freed.
        unsafe { memory.write_bytes(0x11, page.to_usize()) };
        let pages = HostPtr::from_ptr(memory);
        // SAFETY: the memory is never freed.
        let bytes = unsafe { HostRange::new(pages, page) };
        POINTER_REFUSED.set(true);
        let made = device.new_buffer_over_host_memory(bytes, MANAGED << 4, None);
        POINTER_REFUSED.set(false);
        let managed = made.expect("a Managed buffer over a copy");
        assert!(managed.copied().is_some(), "over a copy");
        let apart = managed.gpu_copy_apart();
        println!("rt keeps a device copy: {apart}");
        let compared = super::super::copied::BYTES_CODES[0];
        let threads = || ComputeCmd::DispatchThreads {
            threads_per_grid: MtlSize::new(4, 1, 1),
            threads_per_threadgroup: MtlSize::new(4, 1, 1),
        };
        let synchronize = || BlitCmd::SynchronizeResource {
            resource: Some(ResourceRef::Buffer(&managed)),
        };
        let back = || read(pages.wrapping_add(128), 16);

        // 1. The dispatch alone: `add_one`'s `out` is the buffer's 16 bytes from 128, `in` zeros.
        let before = counted(compared);
        compute_and_wait(
            &queue,
            vec![
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&managed), Some(&zeros)],
                    offsets: &[128, 0],
                    range: NsRange::new(0, 2),
                },
                threads(),
            ],
        );
        match apart {
            true => {
                assert_eq!(back(), [0x11; 16], "in the device copy alone");
                assert_eq!(counted(compared), before, "compared 0 at the commit");
            }
            false => {
                assert_eq!(back(), [1, 0, 0, 0].repeat(4), "merged back");
                let twice = before + 2 * page;
                assert_eq!(counted(compared), twice, "commit and completion");
            }
        }

        // 2. The synchronize alone.
        let before = counted(compared);
        blit_and_wait(&queue, vec![synchronize()]);
        assert_eq!(back(), [1, 0, 0, 0].repeat(4), "apart: {apart}");
        let times = if apart { 2 } else { 1 };
        assert_eq!(counted(compared), before + times * page, "apart: {apart}");

        // 3. The dispatch, `in` twos, then the synchronize, in one command buffer.
        let commands = queue.command_buffer();
        let commands = commands.expect("a command buffer");
        let encoder = commands.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        for cmd in [
            ComputeCmd::SetComputePipelineState { state: Some(&add) },
            ComputeCmd::SetBuffers {
                buffers: &[Some(&managed), Some(&twos)],
                offsets: &[128, 0],
                range: NsRange::new(0, 2),
            },
            threads(),
            ComputeCmd::EndEncoding,
        ] {
            assert_eq!(
                encoder.encode(cmd),
                crate::core::platform::Encoded::RECORDED
            );
        }
        let encoder = commands.blit_encoder();
        let encoder = encoder.expect("a blit encoder");
        for cmd in [synchronize(), BlitCmd::EndEncoding] {
            assert_eq!(
                encoder.encode(cmd),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
        assert_eq!(back(), [3, 0, 0, 0].repeat(4), "merged, apart: {apart}");
    }

    /// On the GPU the test holds: a copy rebound inside one command buffer, under one compute
    /// state, from `add_one`'s read slot to its written one is merged back at the completion. rt
    /// finds a kernel's written slots, and marks the Shared blocks bound there as written, once
    /// for its facts, which a binding resets (rt's compute encoder, "once for the facts"): the
    /// first dispatch writes only a Private buffer, so its facts name no Shared write, and the
    /// second, the same state's, writes the copy, which `wrote_block` must name for the copy's
    /// use to stay written (`super::super::copied`'s docs, "Refined by what rt's recorded
    /// commands actually write").
    #[test]
    fn a_copy_rebound_from_a_read_slot_to_a_written_one_is_merged_back_on_vulkan() {
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::{MtlSize, NsRange};

        const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(ADD);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("add_one");
        let function = function.expect("a function");
        let add = device.new_compute_pipeline_state_for_function(Some(&function));
        let add = add.expect("a compute state").expect("a compute state");
        let of = |options| device.new_buffer_of_length(16, options);
        let of = |options| of(options).expect("a buffer");
        // `MTLResourceStorageModePrivate`: the first dispatch writes no Shared memory.
        let (private, zeros) = (of(0x20), of(0));
        let c = over_a_copy(&device, false);
        assert!(!c.drops, "a copy whose GPU writes reach the pages");
        let threads = || ComputeCmd::DispatchThreads {
            threads_per_grid: MtlSize::new(4, 1, 1),
            threads_per_threadgroup: MtlSize::new(4, 1, 1),
        };
        compute_and_wait(
            &queue,
            vec![
                ComputeCmd::SetComputePipelineState { state: Some(&add) },
                // `out` the Private buffer, `in` the copy: read alone.
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&private), Some(&c.buffer)],
                    offsets: &[0, 0],
                    range: NsRange::new(0, 2),
                },
                threads(),
                // `out` the copy's 16 bytes from 128, `in` zeros, slot by slot.
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&c.buffer)],
                    offsets: &[128],
                    range: NsRange::new(0, 1),
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&zeros)],
                    offsets: &[0],
                    range: NsRange::new(1, 1),
                },
                threads(),
            ],
        );
        let back = read(c.pages.wrapping_add(128), 16);
        assert_eq!(back, [1, 0, 0, 0].repeat(4), "the second write merged back");
        assert_eq!(read(c.pages, 16), [0x11; 16], "not written");
    }

    /// A texture of 64 by 2 RGBA8Unorm texels over the whole of `c`'s buffer, of `usage`, its
    /// rows at rt's linear alignment apart, and that pitch.
    fn rgba_over(
        platform: &RtPlatform,
        device: &RtObj<RtDevice>,
        c: &OverACopy,
        usage: u64,
    ) -> (RtObj<RtTexture>, u64) {
        let align = device
            .rt()
            .minimum_linear_texture_alignment(rt::PixelFormat::RGBA8Unorm);
        let pitch = (4 * 64_u64).next_multiple_of(align.expect("RGBA8Unorm's alignment"));
        assert!(
            2 * pitch <= 2 * device.facts().page_size,
            "two rows in the pages"
        );
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: 70,
            width: 64,
            height: 2,
            usage,
            ..TextureDesc::default()
        });
        let texture = c.buffer.new_texture(&descriptor, 0, pitch);
        let texture = texture.expect("a texture over the buffer");
        (texture, pitch)
    }

    /// On the GPU the test holds: `replaceRegion:` of a texture over a buffer over a copy whose
    /// GPU writes reach the pages writes the copy, outside any command buffer, after commits that
    /// only read it, and its bytes stay there: the next command buffer that reads the texture
    /// reads them, the pages unwritten, and a command buffer that can write the chunk they lie in
    /// writes them into the pages at its completion (`super::super::copied`'s docs, "Written on
    /// the CPU through rt"). Refused where the process has no memory for the copy's base.
    #[test]
    fn a_replace_region_over_a_merging_copy_stays_until_a_write_merges_it_on_vulkan() {
        use crate::core::platform::resource::Texture as _;
        use crate::core::platform::types::{MtlOrigin, MtlRegion, MtlSize};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let c = over_a_copy(&device, false);
        assert!(!c.drops, "a copy whose GPU writes reach the pages");
        let (texture, pitch) = rgba_over(&platform, &device, &c, 0x1);
        assert!(
            pitch + 4 <= 4096,
            "row 1's start in the first 4 KiB, row 0's chunk"
        );
        let out = device.new_buffer_of_length(512, 0);
        let out = out.expect("a buffer");
        let read_texture = || BlitCmd::CopyTextureToBuffer {
            source_texture: Some(&texture),
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::new(0, 0, 0),
            source_size: MtlSize::new(64, 2, 1),
            destination_buffer: Some(&out),
            destination_offset: 0,
            destination_bytes_per_row: 256,
            destination_bytes_per_image: 512,
            options: None,
        };
        blit_and_wait(&queue, vec![read_texture()]);
        assert_eq!(read(out.contents(), 512), [0x11; 512], "the pages' bytes");
        let row = [0x5a_u8; 256];
        let region = MtlRegion::new(MtlOrigin::new(0, 0, 0), MtlSize::new(64, 1, 1));
        // With no memory for the copy's base, refused, and nothing written: its bytes could reach
        // the pages at no completion.
        let replace = || texture.replace_region(region, 0, 0, HostRange::of_slice(&row), 256, 0);
        super::super::copied::NO_MEMORY.set(true);
        assert_eq!(replace(), crate::core::platform::Encoded::REFUSED);
        super::super::copied::NO_MEMORY.set(false);
        blit_and_wait(&queue, vec![read_texture()]);
        assert_eq!(read(out.contents(), 512), [0x11; 512], "nothing written");
        assert_eq!(replace(), crate::core::platform::Encoded::RECORDED);
        blit_and_wait(&queue, vec![read_texture()]);
        let rows = [[0x5a; 256], [0x11; 256]].concat();
        assert_eq!(
            read(out.contents(), 512),
            rows,
            "the replaced row, read by the GPU"
        );
        assert_eq!(read(c.pages, 256), [0x11; 256], "the pages not written yet");
        // Row 1's first texel copied onto itself: a write of the chunk row 0 lies in.
        let rewrite = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&out),
            source_offset: 256,
            destination_buffer: Some(&c.buffer),
            destination_offset: pitch,
            size: 4,
        };
        blit_and_wait(&queue, vec![rewrite]);
        assert_eq!(
            read(c.pages, 256),
            [0x5a; 256],
            "the replaced row in the pages"
        );
        assert_eq!(read(c.pages.wrapping_add(pitch), 256), [0x11; 256]);
    }

    /// On the GPU the test holds: a kernel's write of a texture over a buffer over a copy whose
    /// GPU writes reach the pages is merged back at its completion: rt's `wrote_block` names the
    /// write of a texture over a Shared buffer as one of the buffer's block (rt's
    /// `TextureObject::shared_block`), so the copy's use stays written (`super::copied`'s docs,
    /// "Refined by what rt's recorded commands actually write").
    #[test]
    fn a_kernel_s_texture_write_over_a_merging_copy_is_merged_back_on_vulkan() {
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::MtlSize;

        const TEXWRITE: &[u8] =
            include_bytes!("../../../../tests/shaders/compute_texwrite.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(TEXWRITE);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("tex_write");
        let function = function.expect("a function");
        let write = device.new_compute_pipeline_state_for_function(Some(&function));
        let write = write.expect("a compute state").expect("a compute state");
        let c = over_a_copy(&device, false);
        assert!(!c.drops, "a copy whose GPU writes reach the pages");
        let (texture, pitch) = rgba_over(&platform, &device, &c, 0x2);
        compute_and_wait(
            &queue,
            vec![
                ComputeCmd::SetComputePipelineState {
                    state: Some(&write),
                },
                ComputeCmd::SetTexture {
                    texture: Some(&texture),
                    index: 0,
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(64, 2, 1),
                    threads_per_threadgroup: MtlSize::new(64, 1, 1),
                },
            ],
        );
        for y in 0..2_u8 {
            let row: Vec<u8> = (0..64).flat_map(|x| [x, y, 0x80, 0xff]).collect();
            let at = c.pages.wrapping_add(u64::from(y) * pitch);
            assert_eq!(read(at, 256), row, "row {y} merged back");
        }
    }

    /// On the GPU the test holds: a render pass's clear and store into a texture over a buffer
    /// over a copy whose GPU writes reach the pages is merged back at its completion: rt's
    /// `wrote_block` names a pass's attachment over a Shared buffer as a write of the buffer's
    /// block, as it does a kernel's texture write
    /// (`a_kernel_s_texture_write_over_a_merging_copy_is_merged_back_on_vulkan`).
    #[test]
    fn a_pass_s_store_into_a_texture_over_a_merging_copy_is_merged_back_on_vulkan() {
        use crate::core::platform::types::ClearColor;
        use crate::core::platform::values::{AttachmentDesc, RenderPassDesc};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let c = over_a_copy(&device, false);
        assert!(!c.drops, "a copy whose GPU writes reach the pages");
        let (texture, pitch) = rgba_over(&platform, &device, &c, 0x4);
        let pass = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            clear: ClearColor {
                red: 1.0,
                alpha: 1.0,
                ..ClearColor::default()
            },
            ..AttachmentDesc::color(&texture)
        });
        render_and_wait_of(&queue, None, &pass, vec![]);
        for y in 0..2 {
            let at = c.pages.wrapping_add(y * pitch);
            assert_eq!(
                read(at, 256),
                [0xff, 0, 0, 0xff].repeat(64),
                "row {y} merged back"
            );
        }
    }

    /// On the GPU the test holds: a texture over a buffer whose offset and rows are multiples of 16
    /// bytes, an Apple GPU's linear alignment, and of no larger power of two reads the buffer's
    /// bytes and writes them, whatever pitch the device's own linear images take: a blit out of it, a
    /// kernel's write and a render pass's clear, over a Shared buffer, and over a Private one read
    /// back through a blit of the buffer. No byte between the rows, before the first or past the last
    /// changes. An arm64 guest's bundle makes such textures (`RgfxBuffer.mm`,
    /// `rgfxAtLinearAlignment:`).
    #[test]
    fn a_texture_at_16_byte_rows_reads_and_writes_its_buffer_on_vulkan() {
        use crate::core::platform::resource::Library as _;
        use crate::core::platform::types::{ClearColor, MtlOrigin, MtlSize};
        use crate::core::platform::values::{AttachmentDesc, RenderPassDesc};

        const TEXWRITE: &[u8] =
            include_bytes!("../../../../tests/shaders/compute_texwrite.metallib");
        /// 37 RGBA8 texels, 148 bytes, in rows of 176 from byte 48.
        const WIDTH: usize = 37;
        const HEIGHT: usize = 9;
        const OFFSET: usize = 48;
        const PITCH: usize = 176;
        const LENGTH: usize = 4096;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let library = device.new_library(TEXWRITE);
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function("tex_write");
        let function = function.expect("a function");
        let write = device.new_compute_pipeline_state_for_function(Some(&function));
        let write = write.expect("a compute state").expect("a compute state");
        let shared = || {
            let made = device.new_buffer_of_length(LENGTH.to_u64(), 0);
            made.expect("a Shared buffer")
        };
        let size = MtlSize::new(WIDTH.to_u64(), HEIGHT.to_u64(), 1);
        // The buffer's bytes with each texel's, 4 bytes, as `texel` gives them.
        let bytes_with = |filled: &[u8], texel: &dyn Fn(u8, u8) -> [u8; 4]| {
            let mut bytes = filled.to_vec();
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let at = OFFSET + y * PITCH + 4 * x;
                    let (x, y) = (u8::try_from(x).unwrap(), u8::try_from(y).unwrap());
                    bytes[at..at + 4].copy_from_slice(&texel(x, y));
                }
            }
            bytes
        };
        for storage in [0_u64, 0x20] {
            // What the CPU wrote, each byte its place's.
            let filled: Vec<u8> = (0..LENGTH)
                .map(|at| u8::try_from((at * 7 + at / 251) % 256).unwrap())
                .collect();
            let (source, back, out) = (shared(), shared(), shared());
            // SAFETY: the Shared buffer's contents are mapped, LENGTH bytes long.
            unsafe {
                let to = source.contents().as_ptr::<u8>();
                to.copy_from_nonoverlapping(filled.as_ptr(), LENGTH);
            }
            let buffer = device.new_buffer_of_length(LENGTH.to_u64(), storage);
            let buffer = buffer.expect("the buffer");
            let whole = |from: &RtObj<RtBuffer>, to: &RtObj<RtBuffer>| {
                blit_and_wait(
                    &queue,
                    vec![BlitCmd::CopyBufferToBuffer {
                        source_buffer: Some(from),
                        source_offset: 0,
                        destination_buffer: Some(to),
                        destination_offset: 0,
                        size: LENGTH.to_u64(),
                    }],
                );
            };
            let bytes_now = || {
                whole(&buffer, &back);
                read(back.contents(), LENGTH)
            };
            whole(&source, &buffer);
            let descriptor = platform.texture_descriptor(&TextureDesc {
                pixel_format: 70,
                width: WIDTH.to_u64(),
                height: HEIGHT.to_u64(),
                usage: 0x7,
                resource_options: Some(storage),
                ..TextureDesc::default()
            });
            let texture = buffer.new_texture(&descriptor, OFFSET.to_u64(), PITCH.to_u64());
            let texture = texture.expect("a texture over the buffer");

            // Read: its texels are the buffer's bytes at the rows.
            let row = 4 * WIDTH;
            blit_and_wait(
                &queue,
                vec![BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(&texture),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::new(0, 0, 0),
                    source_size: size,
                    destination_buffer: Some(&out),
                    destination_offset: 0,
                    destination_bytes_per_row: row.to_u64(),
                    destination_bytes_per_image: (row * HEIGHT).to_u64(),
                    options: None,
                }],
            );
            let rows: Vec<u8> = (0..HEIGHT)
                .flat_map(|y| &filled[OFFSET + y * PITCH..][..row])
                .copied()
                .collect();
            assert_eq!(read(out.contents(), rows.len()), rows, "read, {storage:#x}");

            // A kernel's write.
            compute_and_wait(
                &queue,
                vec![
                    ComputeCmd::SetComputePipelineState {
                        state: Some(&write),
                    },
                    ComputeCmd::SetTexture {
                        texture: Some(&texture),
                        index: 0,
                    },
                    ComputeCmd::DispatchThreads {
                        threads_per_grid: size,
                        threads_per_threadgroup: MtlSize::new(8, 1, 1),
                    },
                ],
            );
            let written = bytes_with(&filled, &|x, y| [x, y, 0x80, 0xff]);
            assert_eq!(bytes_now(), written, "a kernel's write, {storage:#x}");

            // A render pass's clear.
            let pass = RenderPassDesc::of_color(AttachmentDesc {
                load_action: 2,
                clear: ClearColor {
                    red: 1.0,
                    alpha: 1.0,
                    ..ClearColor::default()
                },
                ..AttachmentDesc::color(&texture)
            });
            render_and_wait_of(&queue, None, &pass, vec![]);
            let cleared = bytes_with(&filled, &|_, _| [0xff, 0, 0, 0xff]);
            assert_eq!(bytes_now(), cleared, "a pass's clear, {storage:#x}");
        }
    }

    /// On the GPU the test holds: [`import_known_runs`] imports non-contiguous 4 KiB page runs in
    /// arbitrary order directly into a known Shared copy block without remapping host virtual
    /// memory; a pinned `ReadOnly` buffer over it reads each page in run order, sees subsequent
    /// CPU writes at the next commit, and drops GPU writes without touching the host pages.
    #[test]
    fn import_known_runs_syncs_scattered_pages_on_vulkan() {
        use crate::answer::counted;
        use crate::core::platform::blit::{BlitCmd, BlitEncoder as _};
        use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");

        let chunk = super::super::copied::CHUNK;
        let mut p0 = vec![0x11_u8; chunk];
        let mut p1 = vec![0x22_u8; chunk];
        let mut p2 = vec![0x33_u8; chunk];
        let runs = [
            (HostPtr::from_ptr(p2.as_mut_ptr()), chunk.to_u64()),
            (HostPtr::from_ptr(p0.as_mut_ptr()), chunk.to_u64()),
            (HostPtr::from_ptr(p1.as_mut_ptr()), chunk.to_u64()),
        ];
        let total = (3 * chunk).to_u64();
        let before = counted(IMPORTS_SCATTERED);

        // SAFETY: `p0`, `p1`, `p2` outlive `block` and every buffer over it.
        let (block, copy_ptr, at) = unsafe {
            import_known_runs(&device, "test", &runs, total, PagesAccess::ReadOnly, || {})
        }
        .expect("import_known_runs");
        assert!(
            counted(IMPORTS_SCATTERED) > before,
            "counted as a scattered import"
        );

        let range = unsafe { HostRange::new(copy_ptr, total) };
        let pinned = over_host_memory(
            &device,
            "test",
            range,
            total,
            READ_ONLY,
            None,
            Some(Pin { at, block: None }),
            None,
        )
        .expect("pinned read-only buffer over scattered copy");
        assert_eq!(pinned.gpu_address(), at);

        let out = device
            .new_buffer_of_length(total, 0)
            .expect("output buffer");
        let run_copy = |src: &RtObj<RtBuffer>, dst: &RtObj<RtBuffer>| {
            let cb = queue.command_buffer().expect("cb");
            let e = cb.blit_encoder().expect("blit");
            e.encode(BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(src),
                source_offset: 0,
                destination_buffer: Some(dst),
                destination_offset: 0,
                size: total,
            })
            .go_on();
            e.encode(BlitCmd::EndEncoding).go_on();
            cb.commit().expect("commit");
            cb.wait_until_completed();
            assert!(cb.error().is_none(), "{:?}", cb.error());
        };

        run_copy(&pinned, &out);
        let got = read(out.contents(), total.to_usize());
        assert_eq!(&got[..chunk], &vec![0x33; chunk][..]);
        assert_eq!(&got[chunk..2 * chunk], &vec![0x11; chunk][..]);
        assert_eq!(&got[2 * chunk..], &vec![0x22; chunk][..]);

        // CPU updates page 0 (`p0`, chunk 1 in run order) -> visible at the next commit.
        p0[16] = 0xab;
        run_copy(&pinned, &out);
        assert_eq!(read(out.contents(), total.to_usize())[chunk + 16], 0xab);

        // GPU write into the ReadOnly scattered copy is dropped and never mutates host pages.
        let cb = queue.command_buffer().expect("cb");
        let e = cb.blit_encoder().expect("blit");
        e.encode(BlitCmd::FillBuffer {
            buffer: &pinned,
            range: NsRange::new(0, total),
            value: 0x77,
        })
        .go_on();
        e.encode(BlitCmd::EndEncoding).go_on();
        cb.commit().expect("commit");
        cb.wait_until_completed();
        assert_eq!(p2[0], 0x33, "read-only host page untouched");
        assert_eq!(p0[16], 0xab, "read-only host page untouched");
        assert_eq!(p1[0], 0x22, "read-only host page untouched");

        run_copy(&pinned, &out);
        assert_eq!(
            read(out.contents(), total.to_usize())[0],
            0x33,
            "GPU write dropped on subsequent read"
        );

        // Once the device knows the block no more, no buffer is made over the copy's own bytes,
        // which would be a copy of the copy, pinned or not. The buffer over it keeps the copy.
        drop(device.known_blocks().forget(block.id));
        for pin in [Some(Pin { at, block: None }), None] {
            // SAFETY: the copy's bytes, mapped while `pinned` lives.
            let range = unsafe { HostRange::new(copy_ptr, total) };
            let made = over_host_memory(&device, "test", range, total, READ_ONLY, None, pin, None);
            assert!(matches!(made, Err(NilCause::Other)), "a copy of the copy");
        }
        drop(pinned);
        drop(out);
        drop(block);
    }

    /// On the GPU the test holds, with the process out of memory for the base of a copy the GPU
    /// writes (`super::super::copied`, "The base"): the commit of the command buffer that would
    /// first write it is refused for want of memory, which ends it in the guest with Metal's error
    /// of that, nothing it would have written anywhere and its waits returned; it is not made with
    /// its bytes then lost. One that only reads the copy completes; and once there is memory, one
    /// that writes it completes with its bytes in the pages.
    #[test]
    fn a_write_with_no_memory_for_a_copy_s_base_is_refused_on_vulkan() {
        use super::super::copied::{NO_BASE_CODE, NO_MEMORY};
        use crate::core::platform::blit::BlitEncoder as _;
        use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
        use crate::core::raise::RaiseId;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let c = over_a_copy(&device, false);
        let source = device.new_buffer_of_length(64, 0).expect("a buffer");
        let out = device.new_buffer_of_length(64, 0).expect("a buffer");
        // SAFETY: the Shared buffer's 64 bytes, mapped while it lives.
        unsafe { source.contents().as_ptr::<u8>().write_bytes(0x77, 64) };
        // What the commit of a command buffer that copies 64 bytes raised, and its error's code,
        // once it was waited for.
        let copied = |from: &RtObj<RtBuffer>, to: &RtObj<RtBuffer>, offsets: (u64, u64)| {
            let cb = queue.command_buffer().expect("a command buffer");
            let blit = cb.blit_encoder().expect("a blit encoder");
            blit.encode(BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: offsets.0,
                destination_buffer: Some(to),
                destination_offset: offsets.1,
                size: 64,
            })
            .go_on();
            blit.encode(BlitCmd::EndEncoding).go_on();
            let raised = cb.commit().map_err(|raise| raise.id()).err();
            cb.wait_until_completed();
            (raised, cb.error().map(|error| error.code))
        };
        let refused = counted(NO_BASE_CODE);
        NO_MEMORY.set(true);
        /// `MTLCommandBufferErrorOutOfMemory`.
        const OUT_OF_MEMORY: i64 = 8;
        let refusal = (Some(RaiseId::Memory), Some(OUT_OF_MEMORY));
        assert_eq!(copied(&source, &c.buffer, (0, 128)), refusal);
        assert_eq!(read(c.pages.wrapping_add(128), 64), [0x11; 64]);
        assert_eq!(counted(NO_BASE_CODE), refused + 1);
        assert_eq!(
            copied(&c.buffer, &out, (0, 0)),
            (None, None),
            "a reader needs no base"
        );
        assert_eq!(read(out.contents(), 64), [0x11; 64]);
        NO_MEMORY.set(false);
        assert_eq!(copied(&source, &c.buffer, (0, 128)), (None, None));
        assert_eq!(read(c.pages.wrapping_add(128), 64), [0x77; 64]);
    }
}
