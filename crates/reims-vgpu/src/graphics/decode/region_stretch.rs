//! The region's memory imported whole, so that the objects over its blocks share imports: a stretch
//! of it at a time, or a block at a time ([`Unit`]).
//!
//! **Stretches.** Every buffer over a block of the region (`BUFFER_OVER_HOST_MEMORY`) that lies
//! inside one stretch is a range of its one import. Each of the guest's processes keeps a copy
//! reserve, a buffer of 64 KiB over a block of its own (`guest/bundle/src/RgfxUploads.mm`), and the
//! guest's kext gives the blocks out side by side. An import each is a cost at every command
//! buffer: amdgpu takes each live import in every submission it is asked for, whichever the command
//! buffer uses (**measured** on a Radeon 780M: 0.58 to 0.70 us an import a submission). So the first
//! buffer in a stretch of [`STRETCH`] bytes has the platform import the stretch as a block it knows
//! ([`ViewImports`]), and each buffer over bytes of it, that one too, is made at the import's
//! address plus its offset, which takes no import. The buffers hold the stretch, and the platform
//! frees its import once the last of them went.
//!
//! - **What has none.** A buffer that no one stretch holds, one in the device's own part of the
//!   region (its rings), a heap, a buffer with a GPU copy of its own, and one whose stretch the
//!   platform refuses: each has an import of its own.
//! - **What it costs.** The import pins the host memory of the whole stretch, 4 MiB at most, while
//!   one buffer over it lives. A shader that reads past its buffer finds the region's bytes there,
//!   as in a slab of the guest's pool.
//! - **A resumed VM.** The stretch's import is saved as that of the first object the guest holds in
//!   it, whose create makes the stretch again at its address ahead of everything else
//!   ([`super::imports`]); the others find it there. A create that a load gives another import is
//!   made with that, in no stretch.
//!
//! **Blocks.** Where an import may write the first byte of each of its pages back as it found it
//! ([`crate::platform::ApiPlatform::imports_write_pages`]), a write to such a byte while the import
//! runs, by a CPU of the guest's or by the GPU through an earlier import, is lost. A stretch cannot
//! be imported there: the guest writes the blocks beside the one asked about meanwhile. So the
//! import is the kext's block (`BLOCK_GRANT`, `BLOCK_SHARE`), whole, and there is one for as long as
//! anyone holds the block:
//!
//! - **Nobody writes the block while it is imported.** The first create over it makes the import,
//!   and the guest's bundle writes the block's memory once that create is answered
//!   (`RgfxSerializer::regionImported`). Another process that holds a shared block, a surface's copy,
//!   does so too, so none of the block's holders writes it before the one import is made. (Each
//!   clears the surface's writers before its create, which never lie at a page's first byte.)
//! - **Every later create finds it**, in whichever process and over whichever bytes of the block:
//!   buffers whose bytes overlap in part, a buffer over bytes a buffer's `contents` named, a
//!   `Managed` buffer over its CPU copy and a heap are ranges of that import. A process that drew a
//!   surface's last frame and let go of its texture may have the GPU write the block still, so the
//!   import stays when its last object goes: until the block's `BLOCK_RELEASE`
//!   ([`GraphicsDecoder::region_block_released`]), or its context's close where the block is no
//!   shared one ([`GraphicsDecoder::region_context_closed`]). The kext gives the memory out again
//!   once that is answered, which waits for the GPU's work in it.
//! - **What has none.** An object in no block the kext gave a process, one the guest made read-only,
//!   whose import is a copy that writes nothing back, and one whose block the platform refuses: each
//!   has an import of its own.
//! - **What it costs.** Nothing more than an import each: the bundle lays one object over most
//!   blocks, which covers the block. The guest's create waits for it: 0.2 ms for 64 KiB, and for a
//!   1080p or 4K surface's copy 0.4 to 5 ms at the median and up to 17 ms (**measured** on Windows
//!   on a UHD 630, without the guest's own round trip). Each is counted with its time
//!   ([`BLOCK_IMPORTS`]), and so are the objects the guest asks about ([`ASKED`]).
//!
//! **Ahead of the guest.** Until the device's make returns, no one else has the region, so nothing
//! writes it, and a stretch can be imported where a later one could not. The make imports the first
//! [`AHEAD`] stretches of the kext's blocks ([`GraphicsDecoder::prepare_region_imports`]), where the
//! kext lays most of a boot's small blocks: a block that lies whole in one of them is a range of its
//! import from its first create on, which then waits for no import. The kext's reserve and other
//! large blocks lie elsewhere, and so does a block that reaches into the next stretch: each is
//! imported at its first create, as above.
//! - **What it costs.** The start waits for the imports, and they pin 16 MiB of the host's memory
//!   for the device's life, on any GPU.
//! - **What does not change.** A block's memory is given out again only once the GPU's work in it
//!   has ended: the release and the reset wait for that work itself, not for the import's end.
//! - **What has none.** A stretch the platform refuses, and those after it: none is asked for
//!   again. A device made to load a VM's state, or whose GPU memory another process could take
//!   again, whose blocks' imports are saved with their objects.
//! - **Counted**: the stretches imported so, their time and the longest ([`AHEAD_IMPORTS`]), and the
//!   objects that found one ([`AHEAD_USES`]).

use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use reims_vgpu_graphics::wire::{RGFX_ALLOCATIONS_OFFSET, RGFX_CONTEXT_ALLOCATIONS_OFFSET};
use reims_vgpu_vulkan::answer::Timed;
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::made_again::{self, ImportCapture};
use reims_vgpu_vulkan::core::platform::os::Clock as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::values::{NilCause, PagesAccess};
use reims_vgpu_vulkan::core::platform::{HostRange, Platform};

use super::GraphicsDecoder;
use super::surface_pages::{READ_ONLY_OPTION, known_import};
use super::unkept::Kind;
use crate::platform::ViewImports;

/// The bytes of a stretch, each at a multiple of them in the region, whose last may be shorter.
const STRETCH: u64 = 4 << 20;

/// How many stretches a device's make imports ahead of the guest (the module doc).
const AHEAD: u64 = 4;

/// The stretches a device's make asked for ahead of the guest, the nanoseconds they took in all, and
/// the longest.
static AHEAD_IMPORTS: Timed = Timed::new(
    "region-ahead-imports",
    "region-ahead-import-ns",
    "region-ahead-import-max-ns",
);

/// The objects over a block that lies in a stretch imported ahead of the guest.
const AHEAD_USES: &str = "region-ahead-uses";

/// The blocks of the region imported, each once while held, the nanoseconds their imports took in
/// all, and the longest: none where an import writes nothing.
static BLOCK_IMPORTS: Timed = Timed::new(
    "region-block-imports",
    "region-block-import-ns",
    "region-block-import-max-ns",
);

/// The objects over the region the guest asked about (`PAGES_BUFFER_ADDRESS`), whose answer its
/// create waits for: each process's copy reserve on every host, and each slab of the region's; where
/// an import may write its pages, the first object of every other block too.
const ASKED: &str = "region-objects-asked";

/// The guest asked about a buffer or heap over the region ([`ASKED`]).
pub(super) fn asked_about() {
    reims_vgpu_vulkan::answer::count_measure(ASKED);
}

/// What of the region one import covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unit {
    /// A stretch of [`STRETCH`] bytes: an import writes nothing.
    Stretch,
    /// A block of the kext's: an import may write its pages.
    Block,
}

impl Unit {
    /// The one for a platform whose imports may write their pages where `writes`.
    pub(crate) fn of(writes: bool) -> Unit {
        match writes {
            true => Unit::Block,
            false => Unit::Stretch,
        }
    }
}

/// What is made over a span of the region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Over {
    /// A buffer whose GPU address is its bytes'.
    Buffer,
    /// A `Managed` buffer with a GPU copy of its own, at an address of its own.
    CpuCopy,
    /// A heap.
    Heap,
}

/// A block of the kext's imported whole.
struct Imported<P: Platform> {
    /// Its offset in the region and its size.
    span: (u64, u64),
    /// Whether it is a shared block, which a `BLOCK_RELEASE` ends whoever closed before.
    shared: bool,
    /// The buffer over the whole of it, which holds its import.
    buffer: Arc<P::Buffer>,
}

/// The region's imports live.
pub(super) struct Stretches<P: Platform> {
    /// What imports them, and what each covers; `None` where none is imported.
    imports: Option<(ViewImports<P>, Unit)>,
    /// The buffer over the whole of each stretch, which holds its import, by its offset in the
    /// region.
    live: BTreeMap<u64, Weak<P::Buffer>>,
    /// The buffer over the whole of each stretch imported ahead of the guest, by its offset in the
    /// region: the device's, to its end.
    prepared: BTreeMap<u64, Arc<P::Buffer>>,
    /// The blocks, each until no one holds it.
    blocks: Vec<Imported<P>>,
}

impl<P: Platform> Default for Stretches<P> {
    fn default() -> Self {
        Stretches {
            imports: None,
            live: BTreeMap::new(),
            prepared: BTreeMap::new(),
            blocks: Vec::new(),
        }
    }
}

/// Where an object lies in an import of the region, which it holds.
pub(super) struct Placed<P: Platform> {
    /// The GPU address of its bytes, where that is the object's.
    pub(super) at: Option<u64>,
    /// The buffer over the whole import.
    _whole: Arc<P::Buffer>,
}

/// The stretch of a region of `size` bytes that holds the `length` bytes at `at`: its offset and
/// its bytes.
fn stretch_of(size: u64, (at, length): (u64, u64)) -> Option<(u64, u64)> {
    let first = at - at % STRETCH;
    let len = size.checked_sub(first)?.min(STRETCH);
    let holds = (at - first).checked_add(length)? <= len;
    (first >= RGFX_ALLOCATIONS_OFFSET && holds).then_some((first, len))
}

/// Whether the span `whole` holds all of `part`.
fn covers(whole: (u64, u64), part: (u64, u64)) -> bool {
    let end = |(at, length): (u64, u64)| at.saturating_add(length);
    whole.0 <= part.0 && end(part) <= end(whole)
}

impl<P: Platform> GraphicsDecoder<P> {
    /// The region is imported through `imports` from now on, a `unit` at a time.
    pub(crate) fn set_region_imports(&self, imports: ViewImports<P>, unit: Unit) {
        self.shared.region_stretches.lock().imports = Some((imports, unit));
    }

    /// Imports the first stretches of the kext's blocks on `device`, where an import may write its
    /// pages (the module doc, "Ahead of the guest"); nothing elsewhere. Called once, by the
    /// device's make, while no one else has the region.
    pub(in crate::graphics) fn prepare_region_imports(&self, device: &P::Device) {
        let imports = match &self.shared.region_stretches.lock().imports {
            Some((imports, Unit::Block)) => Arc::clone(imports),
            Some((_, Unit::Stretch)) | None => return,
        };
        let clock = self.platform.clock();
        for i in 0..AHEAD {
            let first = RGFX_CONTEXT_ALLOCATIONS_OFFSET + i * STRETCH;
            if first + STRETCH > self.region.size() {
                break;
            }
            let start = clock.now_mono();
            let made = self.import_region(&imports, device, (first, STRETCH));
            let took = clock.now_mono().saturating_duration_since(start);
            AHEAD_IMPORTS.took(u64::try_from(took.as_nanos()).unwrap_or(u64::MAX));
            // Not one the platform made over a copy of the pages: each command buffer that may
            // reach it would bring the whole copy up to date.
            let Some(buffer) = made.filter(|made| made.escaped_copy().is_none()) else {
                break;
            };
            self.shared
                .region_stretches
                .lock()
                .prepared
                .insert(first, buffer);
        }
    }

    /// Where what `over` is, made with `options` over the `span` of the region, its offset and
    /// length, which the caller checked lies in a block of the sender's, lies in the import of its
    /// stretch or block, made on `device` where there is none; `None` where it is to have an import
    /// of its own (the module doc). Err where a load gives the create that import and it is not made
    /// there.
    pub(super) fn region_import(
        &self,
        device: &P::Device,
        span: (u64, u64),
        over: Over,
        options: u64,
    ) -> Result<Option<Placed<P>>, NilCause> {
        let mut stretches = self.shared.region_stretches.lock();
        let Some((imports, unit)) = stretches.imports.clone() else {
            return Ok(None);
        };
        let whole = match unit {
            Unit::Stretch if over == Over::Buffer => stretch_of(self.region.size(), span),
            Unit::Stretch => None,
            Unit::Block if options & u64::from(READ_ONLY_OPTION) != 0 => None,
            Unit::Block => (self.region.block_of(span.0, span.1))
                .filter(|&(at, _)| at >= RGFX_CONTEXT_ALLOCATIONS_OFFSET),
        };
        let Some(whole) = whole else {
            return Ok(None);
        };
        let again = made_again::import_asked();
        if again.is_some_and(|import| import.len != whole.1) {
            return Ok(None);
        }
        // The whole block lies in it, not `span` alone: an import of the block, which another object
        // over it would make otherwise, writes the pages of this one's too.
        if again.is_none()
            && let Some((first, _)) = stretch_of(self.region.size(), whole)
            && let Some(buffer) = stretches.prepared.get(&first)
        {
            reims_vgpu_vulkan::answer::count_measure(AHEAD_USES);
            return Ok(Some(Placed {
                at: (over != Over::CpuCopy).then(|| buffer.gpu_address() + (span.0 - first)),
                _whole: Arc::clone(buffer),
            }));
        }
        let live = match unit {
            Unit::Stretch => (stretches.live.get(&whole.0).and_then(Weak::upgrade))
                .map(|stretch| (whole.0, stretch)),
            // An import of the memory made for a block before this one serves as well: the
            // region's pages are the same ones as long as the region lives.
            Unit::Block => (stretches.blocks.iter())
                .find(|block| covers(block.span, whole))
                .map(|block| (block.span.0, Arc::clone(&block.buffer))),
        };
        let (first, buffer) = match live {
            Some(live) => live,
            None => {
                let clock = self.platform.clock();
                let start = clock.now_mono();
                let buffer = self.import_region(&imports, device, whole);
                if unit == Unit::Block {
                    let took = clock.now_mono().saturating_duration_since(start);
                    BLOCK_IMPORTS.took(u64::try_from(took.as_nanos()).unwrap_or(u64::MAX));
                }
                let Some(buffer) = buffer else {
                    return match again {
                        Some(_) => Err(NilCause::Memory),
                        None => Ok(None),
                    };
                };
                match unit {
                    Unit::Stretch => {
                        stretches.live.retain(|_, held| held.strong_count() > 0);
                        stretches.live.insert(whole.0, Arc::downgrade(&buffer));
                    }
                    Unit::Block => stretches.blocks.push(Imported {
                        span: whole,
                        shared: self.region.is_shared(whole.0),
                        buffer: Arc::clone(&buffer),
                    }),
                }
                (whole.0, buffer)
            }
        };
        Ok(Some(Placed {
            at: (over != Over::CpuCopy).then(|| buffer.gpu_address() + (span.0 - first)),
            _whole: buffer,
        }))
    }

    /// The buffer over the `length` bytes of the region at `first`, imported on `device`; `None`
    /// where the platform refuses it.
    fn import_region(
        &self,
        imports: &ViewImports<P>,
        device: &P::Device,
        (first, length): (u64, u64),
    ) -> Option<Arc<P::Buffer>> {
        let keep = Arc::clone(&self.region);
        // SAFETY: the bytes lie inside the region, which stays mapped until its last reference
        // goes; the import holds one until the platform frees it, after the buffer.
        let bytes = unsafe {
            let at = self.region.base().add(first as usize);
            HostRange::new(HostPtr::from_ptr(at), length)
        };
        let (then, access) = (Box::new(move || drop(keep)), PagesAccess::Writable);
        let made = Kind::Region.making(|| known_import::<P>(imports, device, bytes, access, then));
        made.map(|(buffer, _)| Arc::new(buffer))
    }

    /// The kext's block at `offset` is released, with no object left in it: its import goes, where
    /// no block that someone holds lies in it. The release is answered once the GPU's work in the
    /// block has finished.
    pub(super) fn region_block_released(&self, offset: u64) {
        self.region_blocks_go(|block| covers(block.span, (offset, 1)));
    }

    /// A context closed, its blocks no one's to name any more: the imports of those go. A shared
    /// block's stays, as another process may hold the block by a `BLOCK_SHARE` not carried out yet
    /// (`Region::revoke_context`): its release ends it.
    pub(super) fn region_context_closed(&self) {
        self.region_blocks_go(|block| !block.shared);
    }

    /// Lets go of the imports of the blocks that `may_go` and in which no one holds a block.
    fn region_blocks_go(&self, may_go: impl Fn(&Imported<P>) -> bool) {
        let mut stretches = self.shared.region_stretches.lock();
        let held = |(at, length): (u64, u64)| self.region.any_held_in(at, length);
        let goes = |block: &mut Imported<P>| may_go(block) && !held(block.span);
        let gone: Vec<_> = stretches.blocks.extract_if(.., goes).collect();
        // Their buffers' release runs the platform's code, with no lock of ours held.
        drop(stretches);
        drop(gone);
    }

    /// The device's reset: the kext grants its blocks afresh.
    pub(super) fn region_reset(&self) {
        let blocks = std::mem::take(&mut self.shared.region_stretches.lock().blocks);
        drop(blocks);
    }

    /// What takes the import of the stretch or block that holds GPU address `at` at its own again,
    /// where one holds it and the platform gives it back.
    pub(super) fn region_import_capture(&self, at: u64) -> Option<ImportCapture> {
        let stretches = self.shared.region_stretches.lock();
        let live: Vec<_> = (stretches.live.values())
            .filter_map(Weak::upgrade)
            .chain(
                stretches
                    .blocks
                    .iter()
                    .map(|block| Arc::clone(&block.buffer)),
            )
            .collect();
        drop(stretches);
        (live.iter().filter_map(|whole| whole.import_capture())).find(|made| made.holds(at, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer lies in the stretch that holds all its bytes, the region's last cut at its end, and
    /// in none where it reaches into a second or lies in the device's own part
    #[test]
    fn a_stretch_holds_a_buffer_whole() {
        let size = 3 * STRETCH + 0x2000;
        assert_eq!(
            stretch_of(size, (STRETCH, STRETCH)),
            Some((STRETCH, STRETCH))
        );
        assert_eq!(
            stretch_of(size, (3 * STRETCH - 1, 1)),
            Some((2 * STRETCH, STRETCH))
        );
        assert_eq!(stretch_of(size, (3 * STRETCH - 1, 2)), None);
        assert_eq!(
            stretch_of(size, (3 * STRETCH, 0x2000)),
            Some((3 * STRETCH, 0x2000))
        );
        assert_eq!(stretch_of(size, (3 * STRETCH, 0x2001)), None);
        assert_eq!(stretch_of(size, (STRETCH - 0x1000, 0x1000)), None);
        assert_eq!(stretch_of(size, (4 * STRETCH, 1)), None);
    }

    /// Writes to a block of the region on the Vulkan platform while objects are made over it.
    mod while_made {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

        use reims_vgpu_graphics::region::Region;
        use reims_vgpu_graphics::wire::{
            RGFX_CMD_BUFFER_OVER_HOST_MEMORY, RGFX_CMD_HEAP_OVER_HOST_MEMORY,
            RGFX_CMD_OBJECT_DESTROY, RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CURSOR_SPAN,
            RgfxBufferOverHostMemory, RgfxHeapOverHostMemory, RgfxMsgHeader, RgfxObjectDestroy,
        };
        use reims_vgpu_vulkan::RtPlatform;
        use zerocopy::IntoBytes as _;

        use super::super::{GraphicsDecoder, Unit};
        use crate::platform::ApiPlatform as _;

        /// A stretch imported ahead of the guest serves each block that lies whole in it, whoever
        /// holds it and however often its memory is given out, and no write to a page's first byte
        /// is lost while objects are made over it. A block no one holds has no object, and one that
        /// reaches past the stretch or lies past the last takes an import of its own pages alone
        #[test]
        fn on_vulkan_the_first_region_imports_serve_whole_grants_only() {
            use super::super::{Over, READ_ONLY_OPTION, STRETCH};
            use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
            let _pool = reims_vgpu_vulkan::core::work::Pool::here();
            let platform = RtPlatform::process();
            let device = platform.metal_device(None).unwrap();
            let size = BLOCK + 5 * STRETCH + RGFX_CURSOR_SPAN;
            let region = Arc::new(crate::platform::test_region(&*platform, size as usize));
            let dec = GraphicsDecoder::new(Arc::clone(&platform), Arc::clone(&region));
            dec.set_region_imports(platform.view_imports().unwrap(), Unit::Block);
            dec.prepare_region_imports(&device);
            let first = {
                let held = dec.shared.region_stretches.lock();
                assert_eq!(held.prepared.len(), 4);
                Arc::clone(&held.prepared[&BLOCK])
            };
            let buffer = Over::Buffer;
            const SMALL: u64 = 65536;
            let span = (BLOCK + SMALL, SMALL);
            let over = |span, kind, opts| dec.region_import(&device, span, kind, opts).unwrap();
            assert!(over(span, buffer, 0).is_none());
            for context in [1, 2] {
                region.grant(context, span.0, span.1);
                assert!(over(span, buffer, u64::from(READ_ONLY_OPTION)).is_none());
                let (writes, lost) =
                    written_during(&region, &[SMALL, SMALL + 4096, 3 * SMALL], || {
                        for _ in 0..40 {
                            for kind in [buffer, Over::Heap, Over::CpuCopy] {
                                let got = over((span.0 + 4096, 4096), kind, 0).unwrap();
                                assert!(Arc::ptr_eq(&got._whole, &first));
                                assert_eq!(
                                    got.at,
                                    (kind != Over::CpuCopy)
                                        .then(|| first.gpu_address() + SMALL + 4096)
                                );
                            }
                        }
                    });
                assert!(writes > 0);
                assert_eq!(lost, 0);
                assert!(dec.shared.region_stretches.lock().blocks.is_empty());
                assert_eq!(region.revoke(span.0), [context]);
                dec.region_block_released(span.0);
                assert!(over(span, buffer, 0).is_none());
            }
            for at in [BLOCK + STRETCH - SMALL, BLOCK + 4 * STRETCH] {
                region.grant(3, at, 2 * SMALL);
                // The view itself would fit. The underlying grant may cross a boundary.
                let given = over((at, 4096), buffer, 0).unwrap();
                assert!(!Arc::ptr_eq(&given._whole, &first));
                assert_eq!(given._whole.length(), 2 * SMALL);
                drop(given);
                assert_eq!(region.revoke(at), [3]);
                dec.region_block_released(at);
                assert!(dec.shared.region_stretches.lock().blocks.is_empty());
            }
        }

        /// Where the platform refuses the first stretch ahead of the guest, no other is asked for, and
        /// a block over it is imported alone at its first create
        #[test]
        fn on_vulkan_a_refused_region_preparation_falls_back_to_the_exact_block() {
            use super::super::{Over, STRETCH};
            use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
            use std::sync::atomic::AtomicUsize;
            let _pool = reims_vgpu_vulkan::core::work::Pool::here();
            let platform = RtPlatform::process();
            let device = platform.metal_device(None).unwrap();
            let region = Arc::new(crate::platform::test_region(
                &*platform,
                (BLOCK + 5 * STRETCH + RGFX_CURSOR_SPAN) as usize,
            ));
            let dec = GraphicsDecoder::new(Arc::clone(&platform), Arc::clone(&region));
            let calls = Arc::new(AtomicUsize::new(0));
            let count = Arc::clone(&calls);
            let imports = platform.view_imports().unwrap();
            dec.set_region_imports(
                Arc::new(move |d, ptr, len, access, then| {
                    if count.fetch_add(1, Ordering::Relaxed) == 0 {
                        assert_eq!(len, STRETCH);
                        return None;
                    }
                    assert_eq!(len, 65536);
                    imports(d, ptr, len, access, then)
                }),
                Unit::Block,
            );
            dec.prepare_region_imports(&device);
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            region.grant(1, BLOCK, 65536);
            let held = dec
                .region_import(&device, (BLOCK, 4096), Over::Buffer, 0)
                .unwrap()
                .unwrap();
            assert_eq!(held._whole.length(), 65536);
            assert_eq!(calls.load(Ordering::Relaxed), 2);
        }

        /// The kext's block, and its size.
        const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
        const SIZE: u64 = 0x20_0000;

        /// A `BUFFER_OVER_HOST_MEMORY` of `options` over the `length` bytes of the block at `at`.
        fn buffer(obj_id: u64, at: u64, length: u64, options: u32) -> Vec<u8> {
            let header = RgfxMsgHeader::of(
                RGFX_CMD_BUFFER_OVER_HOST_MEMORY,
                size_of::<RgfxBufferOverHostMemory>(),
                0,
            );
            let create = RgfxBufferOverHostMemory {
                header,
                obj_id,
                region_offset: BLOCK + at,
                length,
                options,
                ..RgfxBufferOverHostMemory::default()
            };
            create.as_bytes().to_vec()
        }

        /// A Shared placement heap over the `size_bytes` of the block at `at`.
        fn heap(obj_id: u64, at: u64, size_bytes: u64) -> Vec<u8> {
            let header = RgfxMsgHeader::of(
                RGFX_CMD_HEAP_OVER_HOST_MEMORY,
                size_of::<RgfxHeapOverHostMemory>(),
                0,
            );
            let create = RgfxHeapOverHostMemory {
                header,
                obj_id,
                region_offset: BLOCK + at,
                size_bytes,
                heap_type: 1,
                ..RgfxHeapOverHostMemory::default()
            };
            create.as_bytes().to_vec()
        }

        fn destroy(obj_id: u64) -> Vec<u8> {
            let header =
                RgfxMsgHeader::of(RGFX_CMD_OBJECT_DESTROY, size_of::<RgfxObjectDestroy>(), 0);
            let destroy = RgfxObjectDestroy { header, obj_id };
            destroy.as_bytes().to_vec()
        }

        /// The byte of the block at `at`.
        fn byte(region: &Region, at: u64) -> &AtomicU8 {
            // SAFETY: the byte lies in the region, which outlives the borrow, and every access of
            // the test's to it is atomic.
            unsafe { AtomicU8::from_ptr(region.base().add((BLOCK + at) as usize)) }
        }

        /// Runs `make` while a thread writes the first byte of the pages at `pages`, one after the
        /// other: how many it wrote, and how many it found at an older value than it wrote.
        fn written_during(region: &Region, pages: &[u64], make: impl FnOnce()) -> (u64, u64) {
            let (begun, stop) = (AtomicBool::new(false), AtomicBool::new(false));
            std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    let mut last: Vec<u8> = (pages.iter())
                        .map(|&at| byte(region, at).load(Ordering::SeqCst))
                        .collect();
                    let (mut writes, mut lost) = (0, 0);
                    loop {
                        let ending = stop.load(Ordering::SeqCst);
                        for (&at, last) in pages.iter().zip(&mut last) {
                            let byte = byte(region, at);
                            lost += u64::from(byte.load(Ordering::SeqCst) != *last);
                            *last = last.wrapping_add(1);
                            byte.store(*last, Ordering::SeqCst);
                            writes += 1;
                        }
                        begun.store(true, Ordering::SeqCst);
                        if ending {
                            return (writes, lost);
                        }
                    }
                });
                while !begun.load(Ordering::SeqCst) {
                    std::hint::spin_loop();
                }
                make();
                stop.store(true, Ordering::SeqCst);
                writer.join().unwrap()
            })
        }

        /// Once a create over a block is answered, no other create over it undoes a write to it:
        /// not a buffer over the same bytes, over some of them, or over bytes that only overlap
        /// them, nor a `Managed` one or a heap, while the first buffer lives and once it is gone.
        /// Where an import writes each page's first byte back (Windows, **measured** on a UHD 630),
        /// a second import of the block's pages does undo them
        #[test]
        fn on_vulkan_no_create_over_a_block_undoes_a_write_to_it() {
            let _pool = reims_vgpu_vulkan::core::work::Pool::here();
            let platform = RtPlatform::process();
            let device = platform.metal_device(None).unwrap();
            let size = BLOCK + SIZE + RGFX_CURSOR_SPAN;
            let region = Arc::new(crate::platform::test_region(&*platform, size as usize));
            region.grant(1, BLOCK, SIZE);
            let mut dec = GraphicsDecoder::new(Arc::clone(&platform), Arc::clone(&region));
            let unit = Unit::of(platform.imports_write_pages());
            dec.set_region_imports(platform.view_imports().unwrap(), unit);
            let mut send = |message: &[u8]| {
                assert_eq!(dec.decode(&device, message).unwrap(), Ok(()));
            };
            const HALF: u64 = 0x8_0000;
            /// The creates of each kind, of which about one in four loses a write where each has an
            /// import of its own (**measured** on Windows on a UHD 630).
            const ROUNDS: u32 = 40;
            // `MTLResourceStorageModeManaged`.
            const MANAGED: u32 = 1 << 4;
            let others = [
                ("the same bytes", buffer(11, 0, 2 * HALF, 0)),
                ("some of them", buffer(11, HALF, 0x1_0000, 0)),
                ("bytes that overlap them", buffer(11, HALF, 2 * HALF, 0)),
                ("a Managed buffer", buffer(11, HALF, 0x1_0000, MANAGED)),
                ("a heap", heap(11, HALF, 0x1_0000)),
            ];
            for first_lives in [true, false] {
                send(&buffer(10, 0, 2 * HALF, 0));
                if !first_lives {
                    send(&destroy(10));
                }
                for (what, other) in &others {
                    let (mut writes, mut lost) = (0, 0);
                    for _ in 0..ROUNDS {
                        let (w, l) = written_during(&region, &[HALF], || send(other));
                        send(&destroy(11));
                        (writes, lost) = (writes + w, lost + l);
                    }
                    assert_eq!(
                        lost, 0,
                        "of {writes} writes in {ROUNDS} creates over {what}, the first buffer \
                         living: {first_lives}"
                    );
                }
                if first_lives {
                    send(&destroy(10));
                }
            }
        }
    }
}
