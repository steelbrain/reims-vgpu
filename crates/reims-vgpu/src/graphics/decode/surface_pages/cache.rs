//! The cache of views that [`super::SurfaceViews`] keeps (`surface_pages`' module doc, "The
//! cache"): the views, in the order they were cached or taken last, each found by its runs' hash
//! ([`super::runs_hash`]), the runs of those of the same hash compared whole, and by the view
//! itself; with what they keep summed as views come and go, and the most of it kept at once so
//! far, as the bounds leave it once a view is cached ([`Cache::rise`]), counted, the views'
//! gauges (no degradation):
//! - [`MOST_KIB`], the most KiB of guest pages the cached views mapped at once;
//! - [`MOST_IMPORTS`], the most imports of their pages they held at once (a view of a read-only
//!   pages block whose buffers lie over copies holds none, nor one whose import was dropped);
//! - [`MOST_MAPPINGS`], the most kernel mappings they took at once, counted a mapping a run, the
//!   most a view's runs take: fewer where runs join, or the platform mapped the view another way
//!   (on Linux through dma-bufs, `HostVm::view_mappings`);
//! - [`MOST_VIEWS`], the most views it kept at once.
//!
//! It also keeps the turns of the views that hold an import apart ([`Cache::imported`]), so a walk
//! over the imports visits none of the views that keep their mapping alone, which a cache bounded
//! by bytes alone can hold by the hundred thousand (1 GiB of one-page views).
//!
//! The bounds the views are let go of at are the cache's owner's (`SurfaceViews::cache_view`);
//! here the oldest go first where it asks.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use reims_vgpu_vulkan::core::num::ToU64 as _;
use reims_vgpu_vulkan::core::platform::Platform;

use super::{Cached, SurfaceView};
use crate::platform::KnownSwitch;

/// The code whose count is the most KiB of guest pages the cache's views mapped at once (the
/// module doc; no degradation).
pub(crate) const MOST_KIB: &str = "views-cached-most-kib";

/// The code whose count is the most imports of their pages the cache's views held at once (the
/// module doc; no degradation).
pub(crate) const MOST_IMPORTS: &str = "views-cached-imports-most";

/// The code whose count is the most kernel mappings the cache's views took at once, a mapping a
/// run (the module doc; no degradation).
pub(crate) const MOST_MAPPINGS: &str = "views-cached-mappings-most";

/// The code whose count is the most views the cache kept at once (the module doc; no
/// degradation).
pub(crate) const MOST_VIEWS: &str = "views-cached-most";

/// A view's place in the order: a view takes the next as it is cached or taken, so the oldest
/// has the least.
pub(super) type Turn = u64;

/// What views keep: the bytes of guest pages they map, the imports of them they hold, and the
/// kernel mappings they take, a mapping a run; and how many they are (the module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Kept {
    pub(super) bytes: u64,
    pub(super) imports: u64,
    pub(super) mappings: u64,
    pub(super) views: u64,
}

impl Kept {
    /// What `cached` keeps.
    fn of<P: Platform>(cached: &Cached<P>) -> Self {
        Kept {
            bytes: cached.view.length(),
            imports: u64::from(cached.import.is_some()),
            mappings: cached.runs.len().to_u64(),
            views: 1,
        }
    }
}

/// The cache's views, by turn, by their runs' hash and by view (the module doc).
pub(super) struct Cache<P: Platform> {
    /// The views, the oldest first.
    by_turn: BTreeMap<Turn, Cached<P>>,
    /// The turns of the views of each runs' hash.
    by_hash: HashMap<u64, Vec<Turn>>,
    /// The turn of each view, by its address.
    by_view: HashMap<usize, Turn>,
    /// The turns of the views that hold an import (the module doc).
    imported: BTreeSet<Turn>,
    /// The turn the next view cached or taken takes.
    next: Turn,
    /// What the views keep now.
    kept: Kept,
    /// The most of each kept at once so far, which the gauges' counts rose to.
    most: Kept,
}

impl<P: Platform> Default for Cache<P> {
    fn default() -> Self {
        Cache {
            by_turn: BTreeMap::new(),
            by_hash: HashMap::new(),
            by_view: HashMap::new(),
            imported: BTreeSet::new(),
            next: 0,
            kept: Kept::default(),
            most: Kept::default(),
        }
    }
}

/// `view`'s key in [`Cache::by_view`]: its address, which no other view has while it lives.
fn view_key<P: Platform>(view: &Arc<SurfaceView<P>>) -> usize {
    Arc::as_ptr(view).addr()
}

impl<P: Platform> Cache<P> {
    /// How many views it keeps.
    pub(super) fn len(&self) -> usize {
        self.by_turn.len()
    }

    /// Whether it keeps none.
    pub(super) fn is_empty(&self) -> bool {
        self.by_turn.is_empty()
    }

    /// What its views keep now.
    pub(super) fn kept(&self) -> Kept {
        self.kept
    }

    /// `cached` at the back, the latest.
    pub(super) fn push(&mut self, cached: Cached<P>) {
        let turn = self.next;
        self.next += 1;
        self.insert(turn, cached);
    }

    /// `cached`, taken out at `turn`, back in its place: a take that did not go through.
    pub(super) fn put_back(&mut self, turn: Turn, cached: Cached<P>) {
        self.insert(turn, cached);
    }

    /// `cached` at `turn`, its keep added.
    fn insert(&mut self, turn: Turn, cached: Cached<P>) {
        let keeps = Kept::of(&cached);
        self.by_hash.entry(cached.hash).or_default().push(turn);
        self.by_view.insert(view_key(&cached.view), turn);
        if cached.import.is_some() {
            self.imported.insert(turn);
        }
        self.by_turn.insert(turn, cached);
        self.kept = Kept {
            bytes: self.kept.bytes.saturating_add(keeps.bytes),
            imports: self.kept.imports.saturating_add(keeps.imports),
            mappings: self.kept.mappings.saturating_add(keeps.mappings),
            views: self.kept.views.saturating_add(keeps.views),
        };
    }

    /// The view at `turn`, out of the cache, its keep taken off.
    pub(super) fn remove(&mut self, turn: Turn) -> Option<Cached<P>> {
        let cached = self.by_turn.remove(&turn)?;
        if let Some(turns) = self.by_hash.get_mut(&cached.hash) {
            turns.retain(|&t| t != turn);
            if turns.is_empty() {
                self.by_hash.remove(&cached.hash);
            }
        }
        self.by_view.remove(&view_key(&cached.view));
        self.imported.remove(&turn);
        let keeps = Kept::of(&cached);
        self.kept = Kept {
            bytes: self.kept.bytes.saturating_sub(keeps.bytes),
            imports: self.kept.imports.saturating_sub(keeps.imports),
            mappings: self.kept.mappings.saturating_sub(keeps.mappings),
            views: self.kept.views.saturating_sub(keeps.views),
        };
        Some(cached)
    }

    /// The turn of the oldest view of `runs`, whose hash is `hash` ([`super::runs_hash`]), that
    /// `fits`.
    pub(super) fn find(
        &self,
        runs: &[(u64, u64)],
        hash: u64,
        fits: impl Fn(&Cached<P>) -> bool,
    ) -> Option<Turn> {
        (self.by_hash.get(&hash)?.iter().copied())
            .filter(|turn| {
                (self.by_turn.get(turn)).is_some_and(|c| c.runs.as_slice() == runs && fits(c))
            })
            .min()
    }

    /// The view at `turn`.
    pub(super) fn get(&self, turn: Turn) -> Option<&Cached<P>> {
        self.by_turn.get(&turn)
    }

    /// The turn of `view`, where the cache keeps it.
    pub(super) fn turn_of(&self, view: &Arc<SurfaceView<P>>) -> Option<Turn> {
        self.by_view.get(&view_key(view)).copied()
    }

    /// Whether the cache keeps `view`.
    pub(super) fn holds(&self, view: &Arc<SurfaceView<P>>) -> bool {
        self.by_view.contains_key(&view_key(view))
    }

    /// The views with their turns, the oldest first.
    pub(super) fn iter(&self) -> impl DoubleEndedIterator<Item = (Turn, &Cached<P>)> {
        self.by_turn.iter().map(|(&turn, cached)| (turn, cached))
    }

    /// The views that hold an import, with their turns, the latest first: those alone, however
    /// many views keep their mapping alone (the module doc).
    pub(super) fn imported(&self) -> impl DoubleEndedIterator<Item = (Turn, &Cached<P>)> {
        (self.imported.iter().rev())
            .filter_map(|&turn| self.by_turn.get(&turn).map(|cached| (turn, cached)))
    }

    /// How many views [`Self::imported`] gives: how many a walk over the imports visits.
    #[cfg(test)]
    pub(super) fn imported_len(&self) -> usize {
        self.imported.len()
    }

    /// The import of the view at `turn`, with what switched it where it was a known one, taken
    /// out, the view kept with its mapping, marked as one whose import was dropped (the module
    /// doc of `surface_pages`, "The cache"); `None` where the cache keeps no view there, or it
    /// holds no import.
    pub(super) fn drop_import(&mut self, turn: Turn) -> Option<(P::Buffer, Option<KnownSwitch>)> {
        let cached = self.by_turn.get_mut(&turn)?;
        let import = cached.import.take()?;
        cached.dropped = true;
        cached.known = false;
        self.imported.remove(&turn);
        self.kept.imports = self.kept.imports.saturating_sub(1);
        Some((import, cached.switch.take()))
    }

    /// `import`, made again, as the import of the view at `turn`, a block the platform knows
    /// where `known`, switched by `switch`; both handed back where the cache keeps no view there,
    /// or it holds an import.
    pub(super) fn set_import(
        &mut self,
        turn: Turn,
        import: P::Buffer,
        (known, switch): (bool, Option<KnownSwitch>),
    ) -> Option<(P::Buffer, Option<KnownSwitch>)> {
        let Some(cached) = (self.by_turn.get_mut(&turn)).filter(|c| c.import.is_none()) else {
            return Some((import, switch));
        };
        cached.import = Some(import);
        cached.dropped = false;
        cached.known = known;
        cached.switch = switch;
        self.imported.insert(turn);
        self.kept.imports = self.kept.imports.saturating_add(1);
        None
    }

    /// The view at `turn` marked again as one whose import was dropped, where it holds none: the
    /// import a block that took it made again was not made, or the block went first.
    pub(super) fn mark_dropped(&mut self, turn: Turn) {
        if let Some(cached) = (self.by_turn.get_mut(&turn)).filter(|c| c.import.is_none()) {
            cached.dropped = true;
        }
    }

    /// The views, the oldest first, for the age's marks: what keys them, their runs and their
    /// view, and what they keep, their view and its import, stay as they are.
    pub(super) fn marks(&mut self) -> impl Iterator<Item = &mut Cached<P>> {
        self.by_turn.values_mut()
    }

    /// The oldest view that `which` picks, out of the cache.
    pub(super) fn pop_oldest(&mut self, which: impl Fn(&Cached<P>) -> bool) -> Option<Cached<P>> {
        let turn = (self.by_turn.iter())
            .find(|(_, cached)| which(cached))
            .map(|(&turn, _)| turn)?;
        self.remove(turn)
    }

    /// Every view, the oldest first, out of the cache (the device's reset); the most kept so far
    /// stays, as the gauges' counts do.
    pub(super) fn take(&mut self) -> Vec<Cached<P>> {
        self.by_hash.clear();
        self.by_view.clear();
        self.imported.clear();
        self.kept = Kept::default();
        std::mem::take(&mut self.by_turn).into_values().collect()
    }

    /// The gauges' counts risen to what the views keep, where it is more than the most so far:
    /// called once a view is cached and the bounds let go of what they do, so the gauges show
    /// what the cache keeps between messages, not a view's push past a bound.
    pub(super) fn rise(&mut self) {
        let (now, most) = (self.kept, &mut self.most);
        let kib = |bytes: u64| bytes.div_ceil(1024);
        if now.bytes > most.bytes {
            let more = kib(now.bytes).saturating_sub(kib(most.bytes));
            reims_vgpu_vulkan::answer::count_measure_by(MOST_KIB, more);
            most.bytes = now.bytes;
        }
        if now.imports > most.imports {
            reims_vgpu_vulkan::answer::count_measure_by(MOST_IMPORTS, now.imports - most.imports);
            most.imports = now.imports;
        }
        if now.mappings > most.mappings {
            reims_vgpu_vulkan::answer::count_measure_by(
                MOST_MAPPINGS,
                now.mappings - most.mappings,
            );
            most.mappings = now.mappings;
        }
        if now.views > most.views {
            reims_vgpu_vulkan::answer::count_measure_by(MOST_VIEWS, now.views - most.views);
            most.views = now.views;
        }
    }
}
