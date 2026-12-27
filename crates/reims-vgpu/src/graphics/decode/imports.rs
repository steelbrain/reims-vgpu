//! The host pages the guest's no-copy objects lie over, as a suspended VM's snapshot carries them.
//!
//! The pages are the guest's own RAM or its device's region, which the VM's host moves; the guest
//! keeps GPU addresses in them. The platform picks each: a pages block's view's import's
//! (`super::surface_pages`, "Addresses the host gives"), and that of an object whose create imports
//! pages: one over the region, whose stretch's import the first object in it makes
//! (`super::region_stretch`), or a heap over one run of RAM. So a save takes what gives
//! each such import back at its address ([`ImportCapture`]), and a load makes them all again before
//! the device takes anything else of the GPU ([`GraphicsDecoder::pages_block_again`],
//! `GraphicsControl::replay_imports`). An object that lies in none of them, nor in a block of the
//! pool's or a Private one, is not made again as the guest holds it (`super::record`).
//!
//! **Where no import is taken again** (Mesa's Intel driver): a buffer over one is made again at
//! whatever address its new import has, where nothing holds the old one
//! ([`super::escape::Escape::unheld`]): the guest did not place it there, did not ask for the
//! address and noted no escape of it, no command of an indirect command buffer names the buffer,
//! and no kernel or draw it was bound for runs a function that may have kept its address, as the
//! pipelines answer when a save asks
//! ([`ComputePipeline::kept_addresses`](reims_vgpu_vulkan::core::platform::resource::ComputePipeline::kept_addresses)).
//! The guest's bundle asks the address of one buffer over the region in each process too, its copy
//! reserve, to learn that the host made it, and keeps none of it, so that ask holds nothing. A
//! save is refused while one is held. **Measured** 2026-12-22 on an Iris Xe (Mesa ANV 26.2.6), an
//! x86-64 macOS 26.7.2 guest with a WebGL page, Photos, Maps, Chess and QuickTime Player open: 84
//! to 203 such buffers live, none escaped, and none seen given to a kernel, a draw or an indirect
//! command buffer, though a bind right before its draw was not counted then: WindowServer makes
//! such binds on every desktop. One texture lay over each of those over an app's pages, which the
//! load makes again at the index the guest holds. There too, a desktop with a WebGL page held 137
//! and 139 of them at two suspends in a row, 24 of them copy reserves: neither save was refused,
//! and both came back drawn as they were.
//!
//! An IOSurface's pages take no such import: the guest is told no GPU address in them, and its
//! block's device cache is given again beside the objects (`super::surface_cache::saved`).

use std::collections::{BTreeMap, BTreeSet};

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::made_again::ImportCapture;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Heap as _};

use super::surface_cache::saved::SavedSurfaces;
use super::surface_pages::SurfaceViews;
use super::surface_pages::saved::SavedPages;
use super::{GraphicsDecoder, ObjHandle};
use crate::graphics::snapshot::SurfacePagesRecord;

/// What a load takes again at its GPU address besides the blocks of the pool and the Private ones.
pub(crate) struct Imports {
    /// The pages blocks.
    pub(crate) pages: SavedPages,
    /// The IOSurface blocks, each with its device cache.
    pub(crate) surfaces: SavedSurfaces,
    /// The IOSurface blocks that have pages and no device cache a load gives them again.
    pub(crate) lost_surfaces: BTreeSet<u64>,
    /// The imports the guest's creates made of their own, by their records' numbers.
    pub(super) own: BTreeMap<u64, ImportCapture>,
    /// The GPU ranges, each its first address and length, of all of it and of the blocks: where an
    /// object of a load's lies as the guest holds it.
    pub(crate) ranges: Vec<(u64, u64)>,
}

impl Imports {
    /// Whether the `length` bytes at GPU address `at` lie in one of the ranges.
    pub(super) fn hold(&self, at: u64, length: u64) -> bool {
        (self.ranges.iter()).any(|&range| holds(range, at, length))
    }
}

/// Whether the `length` bytes at `at` lie in the `whole` bytes at `first`.
fn holds((first, whole): (u64, u64), at: u64, length: u64) -> bool {
    at.checked_sub(first)
        .and_then(|in_it| in_it.checked_add(length))
        .is_some_and(|end| end <= whole)
}

impl<P: Platform> GraphicsDecoder<P> {
    /// The imports of the guest's no-copy objects as a snapshot carries them, with `blocks`, the
    /// GPU ranges of the pool's pieces and the Private blocks.
    pub(crate) fn imports(&self, mut blocks: Vec<(u64, u64)>) -> Imports {
        let (pages, named) = {
            let views = self.shared.surface_views.lock();
            let named: Vec<u64> = views.surface_blocks().collect();
            (views.saved_pages(), named)
        };
        let surfaces = self.surface_caches.saved();
        let lost_surfaces = (named.into_iter())
            .filter(|block| !surfaces.since.contains_key(block))
            .collect();
        let views: Vec<(u64, u64)> = (pages.blocks.iter())
            .filter_map(|block| block.view.as_ref())
            .map(|view| (view.import.gpu_address, view.import.len))
            .collect();
        let mut own = BTreeMap::new();
        for context in self.contexts_in_order() {
            context.for_each_live(|_, entry| {
                let (at, import) = match &entry.handle {
                    ObjHandle::Buffer(buffer) => (buffer.gpu_address(), buffer.import_capture()),
                    ObjHandle::Heap(heap) => (heap.gpu_address(), heap.import_capture()),
                    _ => return,
                };
                let maker = entry.record.as_ref().and_then(|r| r.imports_pages());
                // The import of a `Managed` buffer over another object's bytes is its own, not that
                // object's, and one with a GPU copy apart has no address in an import.
                let own_make = entry.record.as_ref().map(|r| r.number()) == maker;
                if entry.managed.is_some() && !(own_make && self.unified()) {
                    return;
                }
                // A stretch or a block of the region is one import, which the first create of an
                // object in it makes again, and those after it find.
                let import = self.region_import_capture(at).or(import);
                if let (Some(import), Some(maker)) = (import, maker)
                    && !views.iter().any(|&view| holds(view, at, 1))
                    && !own.values().any(|made: &ImportCapture| made.holds(at, 1))
                {
                    own.entry(maker).or_insert(import);
                }
            });
        }
        blocks.extend(views);
        blocks.extend(own.values().map(|import| (import.gpu_address, import.len)));
        Imports {
            pages,
            surfaces,
            lost_surfaces,
            own,
            ranges: blocks,
        }
    }

    /// Makes the pages block `saved` again on `device`, its view at its address, posting nothing to
    /// the guest; `shared` where the next block shares its import. Err: why it is not as the guest
    /// holds it.
    pub(crate) fn pages_block_again(
        &self,
        device: &P::Device,
        saved: &SurfacePagesRecord,
        shared: bool,
    ) -> Result<(), String> {
        self.replay_surface_pages(device, &saved.pages, &saved.runs, saved.flags, saved.layout)?;
        let Some(view) = &saved.view else {
            return Ok(());
        };
        let (views, block) = (&self.shared.surface_views, saved.pages.block_offset);
        SurfaceViews::view_again(views, &self.platform, device, block, view, shared)
    }

    /// Gives the IOSurface block `saved` its device cache again on `device`, posting nothing to
    /// the guest. Err: why it has none.
    pub(crate) fn surface_again(
        &self,
        device: &P::Device,
        saved: &SurfacePagesRecord,
    ) -> Result<(), String> {
        let block = saved.pages.block_offset;
        self.replay_surface_pages(device, &saved.pages, &saved.runs, saved.flags, saved.layout)?;
        if !self.surface_caches.has(block) {
            return Err("it has no device cache".to_owned());
        }
        Ok(())
    }
}
