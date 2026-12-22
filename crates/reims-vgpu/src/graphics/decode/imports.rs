//! The host pages the guest's no-copy objects lie over, as a suspended VM's snapshot carries them.
//!
//! The pages are the guest's own RAM or its device's region, which the VM's host moves; the guest
//! keeps GPU addresses in them. The platform picks each: a pages block's view's import's
//! (`super::surface_pages`, "Addresses the host gives"), and that of an object whose create imports
//! pages of its own, one over the region or a heap over one run of RAM. So a save takes what gives
//! each such import back at its address ([`ImportCapture`]), and a load makes them all again before
//! the device takes anything else of the GPU ([`GraphicsDecoder::pages_block_again`],
//! `GraphicsControl::replay_imports`). An object that lies in none of them, nor in a block of the
//! pool's or a Private one, is not made again as the guest holds it (`super::record`).

use std::collections::BTreeMap;

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::made_again::ImportCapture;
use reims_vgpu_vulkan::core::platform::resource::{Buffer as _, Heap as _};

use super::surface_pages::SurfaceViews;
use super::{GraphicsDecoder, ObjHandle};
use crate::graphics::snapshot::SurfacePagesRecord;

/// What a load takes again at its GPU address besides the blocks of the pool and the Private ones.
pub(crate) struct Imports {
    /// The pages blocks, those that share an import beside one another.
    pub(crate) pages: Vec<SurfacePagesRecord>,
    /// How many pages blocks have a view that does not come back at its address.
    pub(crate) lost_pages: usize,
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
        let (pages, lost_pages) = self.shared.surface_views.lock().saved_pages();
        let views: Vec<(u64, u64)> = (pages.iter())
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
                if let (Some(import), Some(maker)) = (import, maker)
                    && !views.iter().any(|&view| holds(view, at, 1))
                {
                    own.entry(maker).or_insert(import);
                }
            });
        }
        blocks.extend(views);
        blocks.extend(own.values().map(|import| (import.gpu_address, import.len)));
        Imports {
            pages,
            lost_pages,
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
}
