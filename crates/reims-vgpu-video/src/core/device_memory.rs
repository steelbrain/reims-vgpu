//! A guest surface's memory as a device reaches it, for a backend whose GPU
//! writes a decoded frame into the guest's pages itself rather than leaving
//! it for the CPU to copy (ours).
//!
//! - [`DeviceMemory`] is what a host gives of a surface's pages: a dma-buf,
//!   for a GPU that imports one (VA-API), or one contiguous view in the
//!   host's address space, for one that registers host memory (NVIDIA's
//!   `cuMemHostRegister`). Each is the same pages the guest reads, so what a
//!   device writes there is what the guest reads.
//! - [`MemoryIdentity`] names one mapping of one surface's pages: the same
//!   for every hold on that mapping, and never the same for another mapping,
//!   before or after, so an import kept by it can never be used for a
//!   surface the guest has mapped over other pages since. The host makes a
//!   [`MemoryLife`] with each mapping and drops it with the mapping, which
//!   tells everything that kept something by its identity.
//! - [`DeviceImports`] keeps a backend's imports by identity and a variant of
//!   the backend's own, made once for each and dropped, on a thread of its
//!   own, the runtime's
//!   ([`crate::core::runtime`]), as soon as that mapping is gone: never kept past
//!   it, and never dropped on the host's thread, which may hold the host's
//!   locks.
//! - [`GuestTarget`] is a surface's layout checked against its memory, so
//!   that a device told to write its planes writes nowhere else.
//!
//! What may be written, and when, is the CPU copy's: only while the host
//! holds the surface, in the window the copy wrote it in. A hold keeps the
//! mapping and its pages as they are.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::Hash;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Weak};

use crate::core::backend::PixelFormat;
use crate::core::num::ToU64;
use crate::core::runtime::{Runtime, park_for_good};
use crate::core::surfaces::{PlaneLayout, SurfaceError, SurfaceLayout};
use crate::core::sync::Mutex;

/// The next identity's key: one counter for the process, so no two
/// mappings ever share one.
static NEXT_KEY: AtomicU64 = AtomicU64::new(1);

/// What is told when a mapping goes.
type Gone = Box<dyn FnOnce() + Send>;

/// One mapping's life, held by the host for as long as the mapping lives
/// (module docs). Dropping it runs what [`MemoryIdentity::when_gone`] was
/// given, on the dropping thread.
pub struct MemoryLife(Arc<LifeState>);

struct LifeState {
    key: u64,
    /// What to tell when the mapping goes; `None` once it has gone.
    gone: Mutex<Option<Vec<Gone>>>,
}

impl MemoryLife {
    /// A new mapping's life, with a key no other mapping in the process has
    /// had.
    pub fn new() -> Self {
        Self(Arc::new(LifeState {
            key: NEXT_KEY.fetch_add(1, Ordering::Relaxed),
            gone: Mutex::new(Some(Vec::new())),
        }))
    }

    /// Its identity, which does not keep it alive.
    pub fn identity(&self) -> MemoryIdentity {
        MemoryIdentity {
            key: self.0.key,
            life: Arc::downgrade(&self.0),
        }
    }
}

impl Default for MemoryLife {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for MemoryLife {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MemoryLife").field(&self.0.key).finish()
    }
}

impl Drop for MemoryLife {
    fn drop(&mut self) {
        let gone = self.0.gone.lock().take().unwrap_or_default();
        for tell in gone {
            tell();
        }
    }
}

/// Which mapping of which pages a surface's memory is (module docs).
#[derive(Clone)]
pub struct MemoryIdentity {
    key: u64,
    life: Weak<LifeState>,
}

impl MemoryIdentity {
    /// Its key: unique to this mapping in the process, never reused.
    pub fn key(&self) -> u64 {
        self.key
    }

    /// Whether the mapping still lives.
    pub fn is_live(&self) -> bool {
        self.life
            .upgrade()
            .is_some_and(|life| life.gone.lock().is_some())
    }

    /// Runs `gone` once the mapping is gone, or at once if it is. It runs on
    /// the thread that drops the mapping, which may hold the host's locks,
    /// so it must only pass the word on, as a channel's send does: never call a driver, and never
    /// wait.
    pub fn when_gone(&self, gone: impl FnOnce() + Send + 'static) {
        let gone: Gone = Box::new(gone);
        let Some(life) = self.life.upgrade() else {
            gone();
            return;
        };
        let mut waiting = life.gone.lock();
        match &mut *waiting {
            Some(list) => list.push(gone),
            None => {
                drop(waiting);
                gone();
            }
        }
    }
}

impl fmt::Debug for MemoryIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryIdentity")
            .field("key", &self.key)
            .field("live", &self.is_live())
            .finish()
    }
}

/// A held surface's memory as a device reaches it, outside a lend (module
/// docs). It is valid while the hold it came from lives.
pub trait DeviceMemory: Send + Sync {
    /// Which mapping of which pages it is.
    fn identity(&self) -> MemoryIdentity;

    /// The bytes from the surface's first byte to the end of its
    /// allocation.
    fn length(&self) -> usize;

    /// A dma-buf of `ranges` of the surface's bytes, each an offset from
    /// its first byte and a length, in ascending order and apart, made for
    /// this call: the whole pages each range lies in, in order, a page two
    /// ranges share given once, and where each range's first byte lies in
    /// it. The caller keeps it by [`DeviceMemory::identity`]. `Err` says why
    /// not: [`DmaBufError::TooLarge`] where the pages are more than one
    /// dma-buf holds here, as where they lie in more runs than udmabuf
    /// takes in one, so that ranges of fewer pages may still be had.
    #[cfg(unix)]
    fn dma_buf_of(&self, ranges: &[(usize, usize)]) -> Result<SurfaceDmaBuf, DmaBufError> {
        let _ = ranges;
        Err(DmaBufError::Refused(
            "this host makes no dma-buf of a surface".to_owned(),
        ))
    }

    /// One contiguous view of the surface's pages in the host's address
    /// space, as the CPU reaches them, and a hold that keeps it
    /// mapped: the caller keeps both by [`DeviceMemory::identity`]. `Err`,
    /// with why, where the host has none.
    fn host_view(&self) -> Result<HostView, SurfaceError> {
        Err(SurfaceError::Unreachable(
            "this host lends no view of a surface's pages".to_owned(),
        ))
    }
}

/// A dma-buf of ranges of a surface's bytes ([`DeviceMemory::dma_buf_of`]).
#[cfg(unix)]
#[derive(Debug)]
pub struct SurfaceDmaBuf {
    /// The dma-buf.
    pub fd: OwnedFd,
    /// Its bytes: the ranges' pages, whole.
    pub size: u64,
    /// Where each range's first byte lies in it, in the ranges' order.
    pub offsets: Vec<u64>,
}

/// Why no dma-buf was made of a surface's ranges
/// ([`DeviceMemory::dma_buf_of`]).
#[cfg(unix)]
#[derive(Debug, thiserror::Error)]
pub enum DmaBufError {
    /// The ranges' pages are more than one dma-buf holds here: `pieces`
    /// runs of pages and `bytes` bytes, where one holds `most_pieces` runs
    /// and `most_bytes` bytes (udmabuf's `list_limit` and `size_limit_mb`).
    /// Ranges of fewer pages may fit.
    #[error("{why}")]
    TooLarge {
        /// The ranges' runs of pages.
        pieces: u64,
        /// Their bytes, whole pages.
        bytes: u64,
        /// The most runs one dma-buf holds.
        most_pieces: u64,
        /// The most bytes one dma-buf holds.
        most_bytes: u64,
        /// The host's words, for the log.
        why: String,
    },
    /// No dma-buf of these pages is to be had, with why.
    #[error("{0}")]
    Refused(String),
}

/// A view of a surface's whole pages in the host's address space
/// ([`DeviceMemory::host_view`]), mapped while `hold` lives.
pub struct HostView {
    /// The view's first byte: a page's.
    pub first: NonNull<u8>,
    /// Its bytes: the surface's pages, whole.
    pub size: usize,
    /// Where the surface's first byte lies in it.
    pub offset: usize,
    /// What keeps it mapped.
    pub hold: Box<dyn Send + Sync>,
}

// SAFETY: the view is the host's mapping of guest pages, which any thread
// may reach while `hold` keeps it mapped; this carries its address only.
#[expect(unsafe_code, reason = "a mapping of guest pages crosses threads")]
unsafe impl Send for HostView {}
// SAFETY: as above; nothing here is written through `&self`.
#[expect(unsafe_code, reason = "a mapping of guest pages crosses threads")]
unsafe impl Sync for HostView {}

impl fmt::Debug for HostView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostView")
            .field("first", &self.first)
            .field("size", &self.size)
            .field("offset", &self.offset)
            .finish_non_exhaustive()
    }
}

/// One plane of a [`GuestTarget`]: where it lies in the surface's memory,
/// its bytes from one row to the next, and its size in samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetPlane {
    /// Its first byte's offset from the surface's first byte.
    pub offset: usize,
    /// The bytes from one row to the next.
    pub bytes_per_row: usize,
    /// Its rows.
    pub rows: u32,
    /// The bytes of each row a frame as wide as the surface fills: its
    /// samples, an interleaved Cb and Cr pair for every two luma samples
    /// (4:2:0 and 4:2:2) or for every one (4:4:4).
    pub row_bytes: usize,
}

/// A guest buffer as a backend's device may write it: its memory, and its
/// layout checked against that memory (module docs).
///
/// What [`GuestTarget::new`] checks, so that a device that writes a plane's
/// rows writes inside the surface's allocation and nowhere else: a 4:2:0,
/// 4:2:2 or 4:4:4 format in two planes, luma then interleaved chroma, in ascending order
/// without overlapping, each row at least as long as the plane's samples,
/// and each plane ending inside the memory. Where a driver writes the rows, a plane ends
/// with its whole last row, padding included ([`GuestTarget::new`]); where the host's own
/// code copies them (the NVDEC arm's copies), it ends with its last row's samples
/// ([`GuestTarget::of_copies`]), so that a tile of the surface's bottom row right of its
/// first column, whose whole last row runs past the surface, is still taken. A backend
/// checks besides what its driver takes (pitches, alignments, sizes) and how far its device
/// writes, and declines what it cannot hold to these bounds.
pub struct GuestTarget<'a> {
    memory: &'a dyn DeviceMemory,
    format: PixelFormat,
    width: u32,
    height: u32,
    planes: [TargetPlane; 2],
    padding_unobserved: bool,
}

impl fmt::Debug for GuestTarget<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuestTarget")
            .field("identity", &self.memory.identity())
            .field("length", &self.memory.length())
            .field("format", &self.format)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("planes", &self.planes)
            .field("padding_unobserved", &self.padding_unobserved)
            .finish()
    }
}

/// How far a plane of a [`GuestTarget`] reaches into its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// Its whole rows, padding included, as its layout gives them: a device may write any byte
    /// of a row it writes.
    WholeRows,
    /// Its last row's samples: the host's copies write each row's samples alone.
    Samples,
}

impl<'a> GuestTarget<'a> {
    /// `layout` over `memory`, checked (type docs), for a device to write its planes' whole
    /// rows; `Err` says why not.
    pub fn new(layout: &SurfaceLayout, memory: &'a dyn DeviceMemory) -> Result<Self, String> {
        Self::reaching(layout, memory, Reach::WholeRows)
    }

    /// `layout` over `memory`, checked (type docs), for the host's own copies, which write each
    /// row's samples alone: each plane ends with its last row's samples; `Err` says why not.
    pub fn of_copies(layout: &SurfaceLayout, memory: &'a dyn DeviceMemory) -> Result<Self, String> {
        Self::reaching(layout, memory, Reach::Samples)
    }

    /// `layout` over `memory`, checked (type docs), each plane reaching as `reach` says.
    fn reaching(
        layout: &SurfaceLayout,
        memory: &'a dyn DeviceMemory,
        reach: Reach,
    ) -> Result<Self, String> {
        let format = PixelFormat::from_fourcc(layout.pixel_format).ok_or_else(|| {
            format!(
                "the buffer is '{}', which no device writes",
                layout.pixel_format
            )
        })?;
        let [luma, chroma] = layout.planes[..] else {
            return Err(format!(
                "the buffer has {} planes, not two",
                layout.planes.len()
            ));
        };
        let sample = format.bytes_per_sample();
        let width = usize::try_from(layout.width).map_err(|_| "too wide".to_owned())?;
        // A Cb and Cr pair for every two columns and two rows of 4:2:0, every two columns of
        // 4:2:2, every one of 4:4:4.
        let (pairs, chroma_rows) = format.chroma().plane_size(width, layout.height);
        let row_bytes = [width.checked_mul(sample), pairs.checked_mul(2 * sample)];
        let rows = [layout.height, chroma_rows];
        let length = memory.length();
        let mut planes = [TargetPlane {
            offset: 0,
            bytes_per_row: 0,
            rows: 0,
            row_bytes: 0,
        }; 2];
        let mut after = 0usize;
        for (((plane, (row_bytes, rows)), name), slot) in [luma, chroma]
            .into_iter()
            .zip(row_bytes.into_iter().zip(rows))
            .zip(["luma", "chroma"])
            .zip(&mut planes)
        {
            let row_bytes = row_bytes.ok_or_else(|| format!("{name}: rows too long"))?;
            let PlaneLayout {
                offset,
                bytes_per_row,
                height,
                ..
            } = plane;
            if bytes_per_row < row_bytes {
                return Err(format!(
                    "{name}: {bytes_per_row} bytes a row hold no {row_bytes} bytes of samples"
                ));
            }
            if height < rows {
                return Err(format!(
                    "{name}: {height} rows, where the picture has {rows}"
                ));
            }
            if offset < after {
                return Err(format!("{name}: at {offset}, inside the plane before it"));
            }
            let target = TargetPlane {
                offset,
                bytes_per_row,
                rows,
                row_bytes,
            };
            let end = match reach {
                Reach::WholeRows => (usize::try_from(height).ok())
                    .and_then(|height| bytes_per_row.checked_mul(height))
                    .and_then(|bytes| bytes.checked_add(offset)),
                Reach::Samples => match rows.checked_sub(1) {
                    None => Some(offset),
                    Some(last) => (usize::try_from(last).ok())
                        .and_then(|last| bytes_per_row.checked_mul(last))
                        .and_then(|bytes| bytes.checked_add(offset))
                        .and_then(|bytes| bytes.checked_add(row_bytes)),
                },
            };
            let end = end.ok_or_else(|| format!("{name}: past the address space"))?;
            if end > length {
                return Err(format!(
                    "{name}: ends at {end}, past the surface's {length} bytes"
                ));
            }
            *slot = target;
            after = end;
        }
        Ok(Self {
            memory,
            format,
            width: layout.width,
            height: layout.height,
            planes,
            padding_unobserved: false,
        })
    }

    /// The same target, the bytes of each row past its samples, up to its pitch, the host's and
    /// read by no one, so that a device may write them, as a driver that writes rows out to whole
    /// alignments writes them (the VA crate's `ImportWrite::whole_rows`). A guest's buffer never
    /// says so, its padding the guest's to read; a scratch of the host's, or the memory of a
    /// surface's images, read nowhere but inside its samples' rows, does.
    pub fn with_padding_unobserved(self) -> Self {
        Self {
            padding_unobserved: true,
            ..self
        }
    }

    /// Whether the bytes of its rows past their samples are the host's and read by no one
    /// ([`GuestTarget::with_padding_unobserved`]).
    pub fn padding_unobserved(&self) -> bool {
        self.padding_unobserved
    }

    /// The memory the planes lie in.
    pub fn memory(&self) -> &'a dyn DeviceMemory {
        self.memory
    }

    /// The buffer's pixel format.
    pub fn pixel_format(&self) -> PixelFormat {
        self.format
    }

    /// The buffer's width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The buffer's height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Its luma plane, then its chroma plane.
    pub fn planes(&self) -> [TargetPlane; 2] {
        self.planes
    }
}

/// What [`DeviceImports`] keeps an import by: the mapping's key, and a
/// variant of the backend's own, such as the size of frame and the place of
/// the planes in the mapping it was made for.
type ImportKey<V> = (u64, V);

/// A backend's variant of an import ([`DeviceImports`]): what besides its
/// mapping an import is made for, compared whole.
pub trait ImportVariant: Copy + Eq + Hash + Send + 'static {}

impl<V: Copy + Eq + Hash + Send + 'static> ImportVariant for V {}

/// Imports by mapping and variant. The primary LRU holds up to the requested
/// capacity. An opt-in second LRU holds only displaced small allocations.
/// Capacity victims drop on the caller, gone mappings on the reaper.
pub struct DeviceImports<T: Send + Sync + 'static, V: ImportVariant = u64> {
    name: &'static str,
    capacity: usize,
    extra: usize,
    allocation_size: Option<fn(&T) -> u64>,
    shared: Arc<Shared<T, V>>,
    /// Where the reaper's thread comes from.
    runtime: Arc<dyn Runtime>,
}

/// The name of the thread that drops imports whose mapping went (ours).
const REAPER_THREAD_NAME: &str = "reims-vgpu-video.imports";

struct Shared<T, V> {
    state: Mutex<State<T, V>>,
}

struct Cached<T> {
    import: Arc<T>,
    used: u64,
    compact: bool,
}

type Entries<T, V> = HashMap<ImportKey<V>, Cached<T>>;

fn oldest<T, V: ImportVariant>(entries: &mut Entries<T, V>) -> Option<(ImportKey<V>, Cached<T>)> {
    let key = entries
        .iter()
        .min_by_key(|(_, entry)| entry.used)
        .map(|(key, _)| *key)?;
    entries.remove_entry(&key)
}

struct State<T, V> {
    entries: Entries<T, V>,
    // A key is in at most one of these maps. Never allocated for a one-tier cache.
    secondary: Entries<T, V>,
    /// The mappings told to say when they go.
    watched: HashSet<u64>,
    /// The order of use: each use's count.
    uses: u64,
    /// The thread that drops imports whose mapping went, started with the
    /// first watch.
    reaper: Option<Sender<Reap>>,
    /// Imports dropped since made, for the log.
    dropped: u64,
}

impl<T, V: ImportVariant> State<T, V> {
    // Collect keys before removing anything, so a predicate panic cannot
    // drop an import under the lock. Both tiers share the mapping watch.
    fn remove_where(&mut self, goes: impl Fn(u64, &T) -> bool) -> Vec<Arc<T>> {
        let keys: Vec<_> = self
            .entries
            .iter()
            .chain(&self.secondary)
            .filter(|((mapping, _), entry)| goes(*mapping, &entry.import))
            .map(|(key, _)| *key)
            .collect();
        keys.into_iter()
            .filter_map(|key| {
                self.entries
                    .remove(&key)
                    .or_else(|| self.secondary.remove(&key))
                    .map(|entry| entry.import)
            })
            .collect()
    }
}

enum Reap {
    Gone(u64),
    Stop,
}

impl<T: Send + Sync + 'static, V: ImportVariant> DeviceImports<T, V> {
    /// No imports yet, at most `capacity` at once, dropped on a thread
    /// `runtime` starts; `name` names its log lines.
    pub fn new(runtime: &Arc<dyn Runtime>, name: &'static str, capacity: usize) -> Self {
        Self {
            name,
            runtime: Arc::clone(runtime),
            capacity: capacity.max(1),
            extra: 0,
            allocation_size: None,
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    entries: HashMap::new(),
                    secondary: HashMap::new(),
                    watched: HashSet::new(),
                    uses: 0,
                    reaper: None,
                    dropped: 0,
                }),
            }),
        }
    }

    /// Keep up to 160 more displaced imports of 1 byte to 768 KiB each.
    /// The size is the full allocation, read once outside the lock. A view
    /// into a large allocation is not small. Extra allocations total at most 120 MiB.
    #[cfg(any(windows, test))]
    pub fn with_compact_lru(
        runtime: &Arc<dyn Runtime>,
        name: &'static str,
        capacity: usize,
        allocation_size: fn(&T) -> u64,
    ) -> Self {
        let mut imports = Self::new(runtime, name, capacity);
        imports.extra = 160;
        imports.allocation_size = Some(allocation_size);
        imports
    }

    // Insert an absent key at the primary MRU end. A displaced small entry
    // keeps its time of last use. At most one victim leaves both tiers,
    // even on promotion into a primary full of large allocations.
    fn admit(
        &self,
        state: &mut State<T, V>,
        key: ImportKey<V>,
        mut entry: Cached<T>,
    ) -> Option<Arc<T>> {
        debug_assert!(!state.entries.contains_key(&key) && !state.secondary.contains_key(&key));
        let mut victim = None;
        if state.entries.len() == self.capacity
            && let Some((old_key, old)) = oldest(&mut state.entries)
        {
            if old.compact && self.extra != 0 {
                if state.secondary.len() == self.extra {
                    victim = oldest(&mut state.secondary).map(|(_, entry)| entry.import);
                }
                state.secondary.insert(old_key, old);
            } else {
                victim = Some(old.import);
            }
        }
        entry.used = state.uses;
        state.entries.insert(key, entry);
        state.dropped += u64::from(victim.is_some());
        victim
    }

    /// The import of `identity`'s memory for `variant`: the one kept, or
    /// one `make` makes now, which is kept until the mapping goes. `make`
    /// runs on the caller's thread with nothing of this held, so it may call
    /// a driver. A mapping already gone gets none, and `gone` makes the
    /// error.
    pub fn get_or_make<E>(
        &self,
        identity: &MemoryIdentity,
        variant: V,
        make: impl FnOnce() -> Result<T, E>,
        gone: impl FnOnce() -> E,
    ) -> Result<Arc<T>, E> {
        let key = (identity.key(), variant);
        {
            let mut state = self.shared.state.lock();
            state.uses += 1;
            let uses = state.uses;
            if let Some(entry) = state.entries.get_mut(&key) {
                entry.used = uses;
                return Ok(Arc::clone(&entry.import));
            }
            if let Some(entry) = state.secondary.remove(&key) {
                let import = Arc::clone(&entry.import);
                let victim = self.admit(&mut state, key, entry);
                drop(state);
                drop(victim);
                return Ok(import);
            }
        }
        if !identity.is_live() {
            return Err(gone());
        }
        let import = Arc::new(make()?);
        let compact = self
            .allocation_size
            .is_some_and(|size| (1..=(768 * 1024)).contains(&size(&import)));
        let (watch, evicted, legacy_victim) = {
            let mut state = self.shared.state.lock();
            state.uses += 1;
            let used = state.uses;
            // A one-tier consumer keeps the previous evict-before-insert
            // rule even when another make published this key meanwhile.
            let legacy_victim = if self.extra == 0 && state.entries.len() == self.capacity {
                state.dropped += 1;
                oldest(&mut state.entries).map(|(_, entry)| entry.import)
            } else {
                None
            };
            let evicted = if let Some(entry) = state.entries.get_mut(&key) {
                // A concurrent make in the primary is replaced in place.
                entry.used = used;
                entry.compact = compact;
                Some(std::mem::replace(&mut entry.import, Arc::clone(&import)))
            } else {
                // Another make may even have been demoted before we finished.
                // Promote that winner. This caller owns its own fresh import,
                // so this operation never destroys two driver objects.
                let entry = state.secondary.remove(&key).unwrap_or_else(|| Cached {
                    import: Arc::clone(&import),
                    used,
                    compact,
                });
                self.admit(&mut state, key, entry)
            };
            let watch = state.watched.insert(key.0).then(|| self.reaper(&mut state));
            (watch, evicted, legacy_victim)
        };
        // Dropped here, outside the lock: an evicted import's drop may call
        // its driver.
        drop((legacy_victim, evicted));
        if let Some(Some(reaper)) = watch {
            identity.when_gone(move || {
                // An Err is a reaper that has stopped: nothing is kept.
                let _ = reaper.send(Reap::Gone(key.0));
            });
        }
        // Gone while it was made: its watch has run, or runs now, and drops
        // what was kept; this caller still writes under its hold.
        Ok(import)
    }

    /// Drops the imports kept that `goes` names, on this thread, for a backend
    /// whose device they hold open: one a caller still holds goes as it lets
    /// go of it, and the next ask makes one again.
    pub fn drop_where(&self, goes: impl Fn(&T) -> bool) {
        let gone: Vec<Arc<T>> = {
            let mut state = self.shared.state.lock();
            let gone = state.remove_where(|_, import| goes(import));
            state.dropped += gone.len().to_u64();
            gone
        };
        // Outside the lock: an import's drop may call its driver.
        drop(gone);
    }

    /// The reaper's sender, starting it if it has not started; `None` where
    /// no thread starts, and imports are then dropped as others are made.
    fn reaper(&self, state: &mut State<T, V>) -> Option<Sender<Reap>> {
        if let Some(reaper) = &state.reaper {
            return Some(reaper.clone());
        }
        let (send, receive) = mpsc::channel::<Reap>();
        let shared = Arc::downgrade(&self.shared);
        let name = self.name;
        let runtime = Arc::clone(&self.runtime);
        let started = self.runtime.spawn(
            REAPER_THREAD_NAME,
            Box::new(move || {
                while let Ok(Reap::Gone(key)) = receive.recv() {
                    let Some(shared) = shared.upgrade() else {
                        return;
                    };
                    // The imports' drops call their driver: a step of the host's exit gate.
                    let Some(_step) = runtime.exit_step() else {
                        park_for_good()
                    };
                    let dropped: Vec<Arc<T>> = {
                        let mut state = shared.state.lock();
                        state.watched.remove(&key);
                        let dropped = state.remove_where(|mapping, _| mapping == key);
                        state.dropped += dropped.len().to_u64();
                        dropped
                    };
                    // Each import's drop, outside the lock, on this thread.
                    drop(dropped);
                }
            }),
        );
        match started {
            Ok(()) => {
                state.reaper = Some(send.clone());
                Some(send)
            }
            Err(error) => {
                log::warn!("{name}: no thread to drop imports whose surfaces go: {error}");
                None
            }
        }
    }

    /// The imports kept now.
    pub fn len(&self) -> usize {
        let state = self.shared.state.lock();
        state.entries.len() + state.secondary.len()
    }

    /// Whether none is kept.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The imports dropped since this was made: their mappings gone, or
    /// evicted.
    pub fn dropped(&self) -> u64 {
        self.shared.state.lock().dropped
    }
}

impl<T: Send + Sync + 'static, V: ImportVariant> Drop for DeviceImports<T, V> {
    /// Drops every import kept, on this thread, and stops the reaper.
    fn drop(&mut self) {
        let (entries, secondary, reaper) = {
            let mut state = self.shared.state.lock();
            (
                std::mem::take(&mut state.entries),
                std::mem::take(&mut state.secondary),
                state.reaper.take(),
            )
        };
        if let Some(reaper) = reaper {
            let _ = reaper.send(Reap::Stop);
        }
        drop((entries, secondary));
    }
}

impl<T: Send + Sync + 'static, V: ImportVariant> fmt::Debug for DeviceImports<T, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceImports")
            .field("name", &self.name)
            .field("kept", &self.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
