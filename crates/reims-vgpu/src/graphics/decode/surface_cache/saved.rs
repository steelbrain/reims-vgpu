//! The cached blocks as a snapshot carries them: each block's `SURFACE_PAGES`, by which a load
//! gives it its device cache again, and none of the cache's bytes where the surface's own pages
//! hold them.
//!
//! **What names a block.** Each cache keeps the runs its block was named by last, where the device
//! keeps what makes the guest's objects again (`super::super::record`); it goes with the cache. A
//! deferred block whose pages were named since is saved as a block with pages: its cache's bytes
//! are in them.
//!
//! **Its bytes.** A save copies each cache into its pages first, as a download does, and a load's
//! cache owes its first fill from them, as any new cache does. A deferred block's cache has no
//! pages yet: the save carries its buffer's bytes ([`super::Caches::export_unattached`]), and it
//! names again the pages it carried, which it still owes its first fill where it did.
//!
//! **What lies over a cache.** A block may be named over again, for another surface, while an
//! object the guest made over its last one lives on in the host's hands. Such an object is made
//! again over the wrong surface, so a save tells them apart by the order of the makes
//! ([`SavedSurfaces::since`]).

use std::collections::HashMap;

use reims_vgpu_graphics::wire::{
    RGFX_SURFACE_PAGES_ASK_CACHE, RGFX_SURFACE_PAGES_CACHED, RGFX_SURFACE_PAGES_DEFERRED,
    RgfxPageRun, RgfxSurfacePages, RgfxSurfacePagesLayout,
};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::values::PagesPlane;

use super::{Caches, SurfaceCache};
use crate::graphics::snapshot::SurfacePagesRecord;

/// The `SURFACE_PAGES` that named a cached block last.
pub(super) struct NamedBy {
    /// The place of the message that made the cache among the guest's creates.
    number: u64,
    pages: RgfxSurfacePages,
    runs: Box<[RgfxPageRun]>,
}

/// The cached blocks a save carries.
#[derive(Default)]
pub(crate) struct SavedSurfaces {
    /// Their `SURFACE_PAGES`, in the order of the caches' makes.
    pub(crate) blocks: Vec<SurfacePagesRecord>,
    /// The place of each block's cache's make among the guest's creates, by the block's offset: an
    /// object over the block made before it lies over a cache the block had before.
    pub(crate) since: HashMap<u64, u64>,
}

/// The layout message of `planes`; `None` where it holds no such count of them.
pub(crate) fn layout_of(planes: &[PagesPlane]) -> Option<RgfxSurfacePagesLayout> {
    let mut layout = RgfxSurfacePagesLayout {
        plane_count: u32::try_from(planes.len()).ok()?,
        ..RgfxSurfacePagesLayout::default()
    };
    for (to, plane) in layout
        .planes
        .get_mut(..planes.len())?
        .iter_mut()
        .zip(planes)
    {
        to.offset = plane.offset;
        to.bytes_per_row = plane.bytes_per_row;
        to.row_bytes = plane.row_bytes;
        to.rows = plane.rows;
    }
    Some(layout)
}

impl<P: Platform> SurfaceCache<P> {
    /// The block as a snapshot carries it, on a device whose deferrals ask where `asks`; `None`
    /// where a load would give it another cache than the guest's work left: one whose make no
    /// record holds, or whose wide home is a stand-in, which holds bytes the pages lack.
    fn saved(&self, asks: bool) -> Option<(u64, SurfacePagesRecord)> {
        let named = self.named.as_ref()?;
        if self.wide.as_ref().is_some_and(|home| !home.pages) {
            return None;
        }
        let layout = match &self.layout {
            None => None,
            Some(planes) => Some(layout_of(planes)?),
        };
        let flags = match (&self.pages, asks) {
            (Some(_), _) => RGFX_SURFACE_PAGES_CACHED,
            (None, false) => RGFX_SURFACE_PAGES_CACHED | RGFX_SURFACE_PAGES_DEFERRED,
            (None, true) => {
                RGFX_SURFACE_PAGES_CACHED
                    | RGFX_SURFACE_PAGES_DEFERRED
                    | RGFX_SURFACE_PAGES_ASK_CACHE
            }
        };
        let record = SurfacePagesRecord {
            pages: named.pages,
            runs: named.runs.to_vec(),
            flags,
            layout,
            view: None,
            view_elsewhere: false,
        };
        Some((named.number, record))
    }
}

impl<P: Platform> Caches<P> {
    /// The cached block `pages` names was answered `OK`, its runs `runs`: its cache, where it has
    /// one, keeps them for a save, and `number`, the place of the message among the guest's
    /// creates, where the message made it.
    pub(crate) fn note_named(&self, number: u64, pages: &RgfxSurfacePages, runs: &[RgfxPageRun]) {
        let mut state = self.lock();
        if let Some(cache) = state.by_block.get_mut(&pages.block_offset) {
            // A cache the block keeps as its pages are named, or named again, is the one it had.
            let number = cache.named.as_ref().map_or(number, |named| named.number);
            cache.named = Some(Box::new(NamedBy {
                number,
                pages: *pages,
                runs: runs.into(),
            }));
        }
    }

    /// The cached blocks as a snapshot carries them, those a load would not make again left out.
    pub(crate) fn saved(&self) -> SavedSurfaces {
        let state = self.lock();
        let asks = state.deferred_asks();
        let mut saved: Vec<(u64, SurfacePagesRecord)> = (state.by_block.values())
            .filter_map(|cache| cache.saved(asks))
            .collect();
        drop(state);
        saved.sort_unstable_by_key(|(number, _)| *number);
        SavedSurfaces {
            since: (saved.iter())
                .map(|(number, record)| (record.pages.block_offset, *number))
                .collect(),
            blocks: saved.into_iter().map(|(_, record)| record).collect(),
        }
    }
}
