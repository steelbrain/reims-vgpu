//! The pages blocks as a snapshot carries them (the parent's doc, "Pages blocks"): each block's
//! `SURFACE_PAGES`, and what takes its view's import at the GPU address the guest's pointers into
//! the block hold ([`SavedView`]). A load carries them out before the device takes anything else of
//! the GPU, which could lie at one of the addresses ([`SurfaceViews::view_again`]).
//!
//! Two blocks over the same runs share one view through the cache, and so one import. A load makes
//! the import once, for the first of them, and caches its view for the next, which it takes as a
//! block over the same runs takes any cached view. The last of them takes the view out of the
//! cache: a block over those runs whose view was its own is given its own again.

use std::collections::HashMap;

use reims_vgpu_graphics::wire::{
    RGFX_CMD_SURFACE_PAGES, RGFX_SURFACE_PAGES_ASK_CACHE, RGFX_SURFACE_PAGES_COPY_ON_WRITE,
    RGFX_SURFACE_PAGES_PRIVATE, RGFX_SURFACE_PAGES_READ_ONLY, RGFX_SURFACE_PAGES_UNCHANGING,
    RGFX_SURFACE_PAGES_WHY_SHIFT, RgfxMsgHeader, RgfxPageRun, RgfxSurfacePages,
};
use reims_vgpu_vulkan::core::platform::made_again::{self, Number};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::values::PagesAccess;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};
use reims_vgpu_vulkan::core::raise::refusals;

use super::{Cached, Private, SurfaceViews, ViewsLock};
use crate::graphics::decode::surface_cache::saved::layout_of;
use crate::graphics::snapshot::{SavedView, SurfacePagesRecord};

/// The flags of a `SURFACE_PAGES` that makes a pages block of `access`, its guest's `why`
/// ([`super::whys`]) with them.
fn flags_of(access: PagesAccess, why: u8) -> u32 {
    let maps = match access {
        PagesAccess::Writable => 0,
        PagesAccess::ReadOnly => {
            RGFX_SURFACE_PAGES_READ_ONLY | u32::from(why) << RGFX_SURFACE_PAGES_WHY_SHIFT
        }
        PagesAccess::Unchanging { copy_on_write } => {
            let copied = if copy_on_write {
                RGFX_SURFACE_PAGES_COPY_ON_WRITE
            } else {
                0
            };
            RGFX_SURFACE_PAGES_READ_ONLY | RGFX_SURFACE_PAGES_UNCHANGING | copied
        }
    };
    RGFX_SURFACE_PAGES_PRIVATE | maps
}

impl<P: Platform> Private<P> {
    /// The block, at region offset `block`, as a snapshot carries it: its view to be made again
    /// elsewhere where the platform does not give its import back at its address and the guest was
    /// not told that address, `None` where it was.
    fn saved(&self, block: u64) -> Option<SurfacePagesRecord> {
        let kept = self.view.as_ref().and_then(|(_, import)| {
            let import = import.as_ref().filter(|_| self.known)?;
            Some(SavedView {
                import: import.import_capture()?,
                gpu_address: import.gpu_address(),
                told: self.address.is_some(),
            })
        });
        let view_elsewhere = self.view.is_some() && kept.is_none();
        if view_elsewhere && self.told {
            return None;
        }
        let runs: Vec<RgfxPageRun> = (self.runs.iter())
            .map(|&(address, length)| RgfxPageRun { address, length })
            .collect();
        Some(SurfacePagesRecord {
            pages: RgfxSurfacePages {
                header: RgfxMsgHeader {
                    r#type: RGFX_CMD_SURFACE_PAGES,
                    size: size_of::<RgfxSurfacePages>() as u32,
                    seqno: 0,
                },
                context: self.context,
                run_count: u32::try_from(runs.len()).ok()?,
                block_offset: block,
                block_size: self.block_size,
                runs_offset: 0,
                length: self.length,
            },
            runs,
            flags: flags_of(self.access, self.why),
            layout: None,
            view: kept,
            view_elsewhere,
        })
    }
}

/// The pages blocks a save carries.
#[derive(Default)]
pub(crate) struct SavedPages {
    /// Them, those that share an import beside one another.
    pub(crate) blocks: Vec<SurfacePagesRecord>,
    /// How many have a view the platform does not give back at the address the guest was told.
    pub(crate) lost: usize,
    /// The place of each block's `SURFACE_PAGES` among the guest's creates, by the block's offset.
    pub(crate) since: HashMap<u64, u64>,
}

impl<P: Platform> SurfaceViews<P> {
    /// The `SURFACE_PAGES` of the pages block at `block` was carried out, in place `number` among
    /// the guest's creates.
    pub(crate) fn pages_since(&mut self, block: u64, number: u64) {
        if let Some(p) = self.private.get_mut(&block) {
            p.since = number;
        }
    }

    /// The pages blocks as a snapshot carries them.
    pub(crate) fn saved_pages(&self) -> SavedPages {
        let mut saved: Vec<SurfacePagesRecord> = (self.private.iter())
            .filter_map(|(&block, p)| p.saved(block))
            .collect();
        saved.sort_unstable_by_key(|s| {
            let at = s.view.as_ref().map(|view| view.import.gpu_address);
            (at, s.pages.block_offset)
        });
        SavedPages {
            lost: self.private.len() - saved.len(),
            blocks: saved,
            since: (self.private.iter())
                .map(|(&block, p)| (block, p.since))
                .collect(),
        }
    }

    /// The IOSurface blocks whose pages the guest named: by a view of them, or by their runs with
    /// no view.
    pub(crate) fn surface_blocks(&self) -> impl Iterator<Item = u64> + '_ {
        self.by_block.keys().chain(self.by_runs.keys()).copied()
    }

    /// The blocks answered that they need a device cache, whose cached `SURFACE_PAGES` is still to
    /// come, as a snapshot carries them: an ask of each one's layout, which that message takes
    /// ([`Self::take_layout`]).
    pub(crate) fn saved_asks(&self) -> Vec<SurfacePagesRecord> {
        let mut asks: Vec<SurfacePagesRecord> = (self.laid_out.iter())
            .filter_map(|(&block, planes)| {
                Some(SurfacePagesRecord {
                    pages: RgfxSurfacePages {
                        block_offset: block,
                        ..RgfxSurfacePages::default()
                    },
                    runs: Vec::new(),
                    flags: RGFX_SURFACE_PAGES_ASK_CACHE,
                    layout: Some(layout_of(planes)?),
                    view: None,
                    view_elsewhere: false,
                })
            })
            .collect();
        asks.sort_unstable_by_key(|ask| ask.pages.block_offset);
        asks
    }

    /// Makes the view `saved` of the pages block at `block`, whose `SURFACE_PAGES` a load carried
    /// out, at its address on `device`, and caches it where `shared`, for the next block of the
    /// load to take; else the cache keeps it no more. Err: why it does not lie there.
    pub(crate) fn view_again(
        views: &ViewsLock<P>,
        platform: &P,
        device: &P::Device,
        block: u64,
        saved: &SavedView,
        shared: bool,
    ) -> Result<(), String> {
        let made = made_again::with(Some(Number::Import(saved.import)), || {
            refusals::refusing(|| Self::private_view(views, platform, device, block, 0, None))
        });
        match made {
            Ok(Ok(Some(_))) => {}
            Ok(Ok(None)) => return Err("its view was not made".to_owned()),
            Ok(Err(raise)) => return Err(raise.to_string()),
            Err(refusal) => return Err(refusal.to_string()),
        }
        let mut v = views.lock();
        let at = (v.private.get(&block))
            .and_then(|p| p.view.as_ref()?.1.as_ref())
            .map(|import| import.gpu_address());
        if at != Some(saved.gpu_address) {
            return Err("its view lies at another address than the guest holds".to_owned());
        }
        if saved.told {
            v.pages_address(block);
            v.told(block);
        }
        let gone = if shared {
            v.cache_held(block)
        } else {
            v.uncache_held(block).into_iter().collect()
        };
        drop(v);
        drop(gone);
        Ok(())
    }

    /// Takes the view the pages block at `block` holds out of the cache, where it is there, for
    /// the caller to let go of the cache's hold of it with no lock held.
    fn uncache_held(&mut self, block: u64) -> Option<Cached<P>> {
        let (view, _) = self.private.get(&block)?.view.as_ref()?;
        let turn = self.cache.turn_of(view)?;
        self.cache.remove(turn)
    }

    /// Caches the view the pages block at `block` holds, as its release would
    /// ([`Self::released`]): what leaves the cache for it, for the caller to let go of with no lock
    /// held.
    fn cache_held(&mut self, block: u64) -> Vec<Cached<P>> {
        let Some(p) = self.private.get(&block) else {
            return Vec::new();
        };
        let Some((view, Some(import))) = &p.view else {
            return Vec::new();
        };
        if self.cache.holds(view) {
            return Vec::new();
        }
        let kinds = (p.known, p.access, p.switch.clone());
        let (runs, view, import) = (p.runs.clone(), view.clone(), import.clone_ref());
        let evicted = self.cache_view(runs, view, Some(import), kinds);
        self.cache.rise();
        evicted
    }
}
