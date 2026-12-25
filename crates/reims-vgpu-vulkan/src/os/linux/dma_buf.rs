//! Dma-bufs of the pages behind a range the backing table resolves ([`crate::os::files`]), for a
//! device that imports no shared memory as host memory.
//!
//! RADV imports host memory as an amdgpu userptr, which Mesa asks for with
//! `AMDGPU_GEM_USERPTR_ANONONLY`, so the kernel refuses every page with a file behind it: the
//! guest's RAM (QEMU's `memory-backend-memfd`) and every range the library makes a view of are
//! shared mappings of memfds, and none of them imports. `/dev/udmabuf` makes a dma-buf of those
//! same memfd pages (`UDMABUF_CREATE_LIST`), and RADV imports that
//! (`VK_EXT_external_memory_dma_buf`). Measured on a Radeon 780M (RADV of Mesa 26.0.8, Linux 7.0,
//! 2026-10-11), with no runtime between:
//! - a sealed memfd mapped shared: `vkGetMemoryHostPointerPropertiesEXT` answers
//!   `VK_ERROR_UNKNOWN`; private anonymous memory imports;
//! - a udmabuf of two pieces of that memfd 6 MiB apart imports as types 5 and 10 (host-visible,
//!   coherent and cached); the GPU read the bytes the CPU wrote through the shared mapping, and a
//!   fill across both pieces reached the file's pages, seen through that mapping after the fence,
//!   with no map, flush or invalidate of the import;
//! - a udmabuf of one piece takes about 9 ms per 64 MiB, the kernel pinning its pages; one of
//!   16,201 scattered 4 KiB pieces (with the limits below raised) 19 ms the first time and 3 ms
//!   after, and RADV imports it in about 50 µs; two over the same pages both import.
//!
//! **Chunks.** udmabuf takes at most `list_limit` pieces and `size_limit_mb` MiB in one dma-buf,
//! parameters of the `udmabuf` module only root can raise, and the library asks no one to. By
//! default `list_limit` is 1,024 and `size_limit_mb` 64 on Linux 7.2, the oldest Linux the device
//! runs on; from 7.3 `size_limit_mb` is `INT_MAX`, no limit, and `list_limit` still 1,024
//! (**read**, upstream `drivers/dma-buf/udmabuf.c` at v7.2 and v7.3). An import of a macOS 26
//! guest's boot took up to 16,201 runs of file pages (`docs/qemu.md`, "Linux hosts: AMD GPUs and
//! udmabuf"), so a window is cut into chunks, each a dma-buf within the limits the host has now
//! ([`within_limits`]), cut only where the runtime can bind the next ([`chunks`]); the runtime
//! binds them in order behind one buffer.
//!
//! **Whole granules.** The runtime binds each dma-buf behind one buffer in whole granules of its
//! own (64 KiB on RADV), so the last of several is padded to one with zeroed memory of the
//! import's own ([`padded`]). An import that a later process makes again at its GPU address
//! (`replay`) is bound so even where one dma-buf holds it, so that one is padded too. The pad is
//! less than a granule an import, and the buffer over it keeps the window's length.
//!
//! **Costs** (measured on the same host, 2026-10-12): a udmabuf pins every page it takes,
//! allocating those never touched (64 MiB of untouched memory in 18 ms), and keeps showing a page
//! the file later drops. Each import the device holds adds about 0.55 µs to every submission
//! (RADV passes each in a list on every submit): 1,024 live imports cost 642 µs a submit, 4,096
//! about 2.5 ms. So the fewest chunks are made, and an import goes with its buffer.
//!
//! **Several pieces.** RADV binds each chunk of a sparse buffer as a GPU VA operation of its own,
//! and amdgpu updates its page tables for each, at the bind and again at the release, besides
//! the import's place in every submission's list ("Costs", above): another reason the fewest
//! chunks are made.
//!
//! **The pages' size** (**measured** 2026-10-26, RADV of Mesa 26.2.4, raw Vulkan with no runtime
//! between, kernels of our own reading 64 MiB and writing 64 MiB, the median GPU time of five in
//! ms; what else the pages cost is in `super::import`):
//! - on the RX 7900 XTX, 16 scattered loads a thread within a 4 MiB window took 1.2 ms over 2 MiB
//!   pages, a memfd's huge pages through a dma-buf as anonymous ones by pointer, 3.6 ms through a
//!   dma-buf of those pages in 64 KiB pieces out of order, and 7.3 (by pointer) to 11.6 (dma-buf)
//!   over 4 KiB pages; each workgroup's 64 rows from a 4 MiB window 1.0 ms over 2 MiB pages and
//!   1.5 to 1.7 over 4 KiB ones. Over all 64 MiB the pages' size changed nothing there;
//! - on the Radeon 780M scattered loads over all 64 MiB took 8.9 ms over anonymous 2 MiB pages by
//!   pointer (9.2 in device-local memory), and 16.8 to 16.9 over 4 KiB pages and through a dma-buf
//!   of a memfd's 2 MiB pages alike; within a 4 MiB window that dma-buf took 3.3 ms, as 2 MiB
//!   pages by pointer did (3.1), against 5.3 over 4 KiB pages.
//!
//! So a dma-buf of huge pages helps the RX 7900 XTX as the pages themselves would, and the Radeon
//! 780M only within a window of a few MiB. QEMU puts guest RAM's memfd on huge pages (its advice
//! and a collapse after the prealloc, `vendor/qemu/backends/hostmem.c`), and a udmabuf of them
//! binds right on the Linux a VM on the device needs, 7.2 or later (reims-ctl's start check and
//! the device's realize refuse an older one): 7.2 builds a udmabuf's table from its pages
//! themselves (`sg_alloc_table_from_pages` in `get_sg_table`, upstream 5bf888673e0d, read from
//! code). Linux 6.11 to 7.1 built it with an entry a base page that names a large folio's head
//! page and the page's offset in it, past `PAGE_SIZE` (`sg_set_folio`), and amdgpu's import
//! (`drm_prime_sg_to_dma_addr_array`, under dma-direct, as an AMD integrated GPU runs by default)
//! binds an entry at a folio's page k to k + 1 pages, so the buffer's pages after the first lie
//! on other pages: a macOS guest's kernel memory was overwritten so on a Radeon 890M with Linux
//! 6.18.59 (issue 185).
//!
//! What udmabuf takes besides ([`Refusal`]): memfds sealed against shrinking (`F_SEAL_SHRINK`,
//! which QEMU's `seal=on`, its default, sets, and [`super::vm::memfd`] sets on the library's own),
//! at page offsets. The device node is the `kvm` group's on Ubuntu.

use std::fmt;
use std::io;
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::core::num::ToU64 as _;
use crate::core::platform::os::vm::VmProt;
use crate::core::sync::Mutex;

use super::vm;
use crate::os::files;

/// `UDMABUF_FLAGS_CLOEXEC`.
const FLAGS_CLOEXEC: u32 = 0x01;

/// `UDMABUF_CREATE_LIST`, `_IOW('u', 0x43, struct udmabuf_create_list)`: the header's 8 bytes.
const CREATE_LIST: u64 = (1 << 30) | (8 << 16) | ((b'u' as u64) << 8) | 0x43;

/// udmabuf's defaults on Linux 7.2, the oldest Linux the device runs on, taken where the system
/// shows no parameters: from 7.3 `size_limit_mb` is `INT_MAX` by default, so a dma-buf within
/// these fits the defaults of every Linux the device runs on (module docs, "Chunks").
const DEFAULT_LIST_LIMIT: u64 = 1024;
const DEFAULT_SIZE_LIMIT_MB: u64 = 64;

/// A dma-buf of pages ([`of_pages`]): `length` bytes of `file`.
#[derive(Debug)]
pub(crate) struct DmaBufChunk {
    pub(crate) file: Arc<OwnedFd>,
    pub(crate) length: u64,
}

/// Why no dma-bufs were made of a range.
#[derive(Debug)]
pub(crate) enum Refusal {
    /// A byte of the range has no file behind it in the backing table.
    Unresolved,
    /// `/dev/udmabuf` would not open: absent (the module not loaded), or not the process's to
    /// open (Ubuntu gives it to the `kvm` group).
    Device(Arc<io::Error>),
    /// The range cannot be cut into chunks within udmabuf's limits at the runtime's granule: a
    /// granule holds more pieces or bytes than one dma-buf may, or the runtime binds no chunks
    /// (its granule is the whole window) and the window is past the limits.
    Limit {
        pieces: u64,
        bytes: u64,
        granule: u64,
        limits: Limits,
    },
    /// The kernel refused the call otherwise (a file it takes no pages of, unsealed or not a
    /// memfd, or no memory to pin the pages).
    Kernel(io::Error),
    /// The kernel gave no file for zeros the range takes, a pad's ([`vm::memfd`], which counts it
    /// as the host's memory running out).
    NoFile(io::Error),
    /// A view would write through a dma-buf of a file the process holds open read-only, whose
    /// pages the kernel maps writable from the file for no one ([`of_view`]).
    ReadOnlyFile,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Unresolved => write!(f, "a byte of the range has no file behind it"),
            Refusal::Device(e) => write!(
                f,
                "/dev/udmabuf would not open ({e}): load the udmabuf module, and put the user in \
                 the group that owns the node (kvm on Ubuntu)"
            ),
            Refusal::Limit {
                pieces,
                bytes,
                granule,
                limits,
            } => {
                write!(f, "{pieces} pieces of {bytes:#x} bytes")?;
                if granule < bytes {
                    write!(f, " cut at {granule:#x}")?;
                }
                write!(
                    f,
                    " do not fit udmabuf's list_limit {} and size_limit_mb {}",
                    limits.pieces,
                    limits.bytes >> 20,
                )
            }
            Refusal::Kernel(e) => write!(f, "UDMABUF_CREATE_LIST failed: {e}"),
            Refusal::NoFile(e) => write!(f, "the kernel gave no file for zeros of the range: {e}"),
            Refusal::ReadOnlyFile => write!(f, "a writable view of a file open read-only"),
        }
    }
}

/// What one dma-buf may hold: pieces, and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    pub(crate) pieces: u64,
    pub(crate) bytes: u64,
}

/// udmabuf's limits as the host has them, Linux 7.2's defaults where it shows none: read from the
/// module's parameters at most once a second ([`LIMITS`]), so they are the host's within a second
/// of now, and read again at a refusal they may have caused ([`within_limits`]). Each read of the
/// two parameters cost a texture over a no-copy buffer's pages about 9% of its making's CPU on a
/// Radeon 780M (**measured** 2026-11-15, Geekbench 7.1.0's compute pass, 606 such textures). The
/// tests read them so; the library reads them through [`within_limits`].
#[cfg(test)]
fn limits() -> Limits {
    LIMITS.at(mono_now())
}

/// How long a read of udmabuf's limits stands, in nanoseconds (`limits`).
const LIMITS_STAND_NS: u64 = 1_000_000_000;

/// udmabuf's limits as last read from the host (`limits`).
static LIMITS: KeptLimits = KeptLimits::new(host_limits);

/// Limits read by `read` and kept for [`LIMITS_STAND_NS`] ([`within_limits`]).
struct KeptLimits {
    read: fn() -> Limits,
    /// The limits last read, and when, on the monotonic clock ([`mono_now`]).
    kept: Mutex<Option<(u64, Limits)>>,
}

impl KeptLimits {
    const fn new(read: fn() -> Limits) -> KeptLimits {
        KeptLimits {
            read,
            kept: Mutex::new(None),
        }
    }

    /// The limits read less than [`LIMITS_STAND_NS`] before `now`, else read now.
    fn at(&self, now: u64) -> Limits {
        if let Some((read, limits)) = *self.kept.lock()
            && now.saturating_sub(read) < LIMITS_STAND_NS
        {
            return limits;
        }
        self.read_now(now)
    }

    /// The limits read now, kept from `now`.
    fn read_now(&self, now: u64) -> Limits {
        let limits = (self.read)();
        *self.kept.lock() = Some((now, limits));
        limits
    }
}

/// The monotonic clock now, in nanoseconds.
fn mono_now() -> u64 {
    use crate::core::platform::os::Clock as _;
    super::clock::LinuxClock::new().now_mono().as_nanos()
}

/// `attempt` within udmabuf's limits, read through [`LIMITS`]; where they refuse it
/// ([`Refusal::Limit`]), or the kernel does (it refuses a list past limits lowered since they were
/// read), once more within the limits read from the host now, where those differ from the ones it
/// was refused at: a limit raised or lowered while the process runs is taken at the first refusal
/// it would change, as when every call read the host's limits.
fn within_limits<T>(attempt: impl FnMut(Limits) -> Result<T, Refusal>) -> Result<T, Refusal> {
    within(&LIMITS, mono_now(), attempt)
}

/// [`within_limits`] at `now`, of the limits `kept`.
fn within<T>(
    kept: &KeptLimits,
    now: u64,
    mut attempt: impl FnMut(Limits) -> Result<T, Refusal>,
) -> Result<T, Refusal> {
    let limits = kept.at(now);
    let refused = match attempt(limits) {
        Err(refused @ (Refusal::Limit { .. } | Refusal::Kernel(_))) => refused,
        answered => return answered,
    };
    let host = kept.read_now(now);
    if host == limits {
        return Err(refused);
    }
    attempt(host)
}

/// udmabuf's limits as the host has them now, Linux 7.2's defaults where it shows none.
fn host_limits() -> Limits {
    limits_of(|name| {
        let path = format!("/sys/module/udmabuf/parameters/{name}");
        std::fs::read_to_string(path).ok()
    })
}

/// udmabuf's limits from its parameters as `read` gives each by name: Linux 7.2's defaults
/// ([`DEFAULT_LIST_LIMIT`], [`DEFAULT_SIZE_LIMIT_MB`]) for one it gives none of, or none that
/// parses.
fn limits_of(read: impl Fn(&str) -> Option<String>) -> Limits {
    let parameter = |name: &str, default: u64| {
        read(name)
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(default)
    };
    Limits {
        pieces: parameter("list_limit", DEFAULT_LIST_LIMIT),
        bytes: parameter("size_limit_mb", DEFAULT_SIZE_LIMIT_MB) << 20,
    }
}

/// `/dev/udmabuf`, opened once for the process.
fn device() -> Result<&'static OwnedFd, Refusal> {
    static DEVICE: OnceLock<Result<OwnedFd, Arc<io::Error>>> = OnceLock::new();
    let opened = DEVICE.get_or_init(|| {
        // SAFETY: a NUL-terminated path.
        let raw = unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if raw < 0 {
            return Err(Arc::new(io::Error::last_os_error()));
        }
        // SAFETY: a descriptor just opened, owned from here on.
        Ok(unsafe { OwnedFd::from_raw_fd(raw) })
    });
    opened.as_ref().map_err(|e| Refusal::Device(Arc::clone(e)))
}

/// Whether `/dev/udmabuf` is the process's to open ([`device`]).
pub(super) fn opens() -> bool {
    device().is_ok()
}

/// A run of file pages: `length` bytes of `file` from `offset`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Run<F> {
    file: F,
    offset: u64,
    length: u64,
}

/// `runs`, the window's pages in order, cut into chunks: each at most `limits.pieces` runs and
/// `limits.bytes` bytes, and each but the last a multiple of `granule` long, so every cut lies a
/// multiple of `granule` from the window's start. A chunk takes as much as fits, so the fewest
/// chunks are made; a run is cut where a chunk ends inside it. `None` where a granule does not fit
/// one chunk.
fn chunks<F: Clone>(runs: &[Run<F>], granule: u64, limits: Limits) -> Option<Vec<Vec<Run<F>>>> {
    let length: u64 = runs.iter().map(|r| r.length).sum();
    let mut made = Vec::new();
    // The next byte to place, as a run and an offset into it, and its offset in the window.
    let (mut run, mut into, mut at) = (0, 0, 0);
    while at < length {
        // The farthest the limits reach from `at`.
        let room = limits.bytes.min(length - at);
        let (mut reach, mut pieces, mut r, mut i) = (0, 0, run, into);
        while reach < room && pieces < limits.pieces {
            let take = (runs[r].length - i).min(room - reach);
            reach += take;
            pieces += 1;
            (r, i) = if i + take == runs[r].length {
                (r + 1, 0)
            } else {
                (r, i + take)
            };
        }
        // Cut there, or at the granule before it unless the window ends there.
        let size = if at + reach == length {
            reach
        } else {
            reach - reach % granule
        };
        if size == 0 {
            return None;
        }
        let mut chunk = Vec::new();
        let mut left = size;
        while left > 0 {
            let take = (runs[run].length - into).min(left);
            chunk.push(Run {
                file: runs[run].file.clone(),
                offset: runs[run].offset + into,
                length: take,
            });
            left -= take;
            (run, into) = if into + take == runs[run].length {
                (run + 1, 0)
            } else {
                (run, into + take)
            };
        }
        made.push(chunk);
        at += size;
    }
    Some(made)
}

/// [`chunks`] of `runs`, padded where they are more than one, or `one_too`: then they come to the
/// window's length rounded up to `granule`, as the runtime binds each chunk at a multiple of it,
/// and the last ends with a run `pad` makes of the bytes past the window, a file of the import's
/// own, so a GPU write past the window's end reaches nothing else. `None` where they fit no
/// chunks, or `pad` makes none.
fn padded<F: Clone>(
    runs: &mut Vec<Run<F>>,
    (granule, one_too): (u64, bool),
    limits: Limits,
    pad: impl FnOnce(u64) -> Option<Run<F>>,
) -> Option<Vec<Vec<Run<F>>>> {
    let cut = chunks(runs, granule, limits)?;
    let length: u64 = runs.iter().map(|r| r.length).sum();
    let past = length.next_multiple_of(granule) - length;
    if past == 0 || (cut.len() == 1 && !one_too) {
        return Some(cut);
    }
    runs.push(pad(past)?);
    chunks(runs, granule, limits)
}

/// The runs of file pages behind the `length` bytes from `first`, whole pages, each resolved
/// through the backing table, added to `runs` in order: one for each run of a file's pages that
/// follow on, the one before included. Refused with `runs` as they were where a byte has no file
/// behind it.
///
/// The table's stretches are joined here as they are walked ([`files::each_stretch`]), a file's
/// `Arc` cloned only for a run that starts: resolved as pieces first, each holding a clone, and
/// joined after, the runs took 42% of the CPU of a texture's making over a no-copy buffer's pages
/// on a Radeon 780M (**measured** 2026-11-15, Geekbench 7.1.0's compute pass).
fn add_runs(runs: &mut Vec<Run<Arc<OwnedFd>>>, first: u64, length: u64) -> Result<(), Refusal> {
    let page = vm::page_size();
    debug_assert!(first.is_multiple_of(page) && length.is_multiple_of(page));
    let (count, last_length) = (runs.len(), runs.last().map(|r| r.length));
    let resolved = files::each_stretch(first, length, |file, offset, bytes| {
        if let Some(last) = runs.last_mut()
            && Arc::ptr_eq(&last.file, file)
            && last.offset + last.length == offset
        {
            last.length += bytes;
            return;
        }
        runs.push(Run {
            file: Arc::clone(file),
            offset,
            length: bytes,
        });
    });
    if !resolved {
        runs.truncate(count);
        if let (Some(run), Some(length)) = (runs.last_mut(), last_length) {
            run.length = length;
        }
        return Err(Refusal::Unresolved);
    }
    Ok(())
}

/// One dma-buf of the pages of `ranges`, each a first byte and a length, whole pages in
/// ascending order and apart, which in order are those pages (as [`add_runs`] resolves them);
/// refused with udmabuf's limits where they are more than one dma-buf takes.
pub(crate) fn of_ranges(ranges: &[(u64, u64)]) -> Result<OwnedFd, Refusal> {
    let mut runs = Vec::new();
    for &(first, length) in ranges {
        add_runs(&mut runs, first, length)?;
    }
    let device = device()?;
    let bytes: u64 = ranges.iter().map(|&(_, length)| length).sum();
    within_limits(|limits| {
        if runs.len() as u64 > limits.pieces || bytes > limits.bytes {
            return Err(Refusal::Limit {
                pieces: runs.len() as u64,
                bytes,
                granule: bytes,
                limits,
            });
        }
        create(device, &runs)
    })
}

/// One dma-buf of `members`, each the whole pages of a first byte and a length, in their order,
/// each padded with zeroed pages to a multiple of `granule`, so that each starts at one: with its
/// length. The pad is one granule of memory of the dma-buf's own, which every member's pad is, so a
/// GPU write past one's end reaches no guest page. Refused where a byte of them has no file behind
/// it, or they are more than one dma-buf takes.
pub(crate) fn of_members(members: &[(u64, u64)], granule: u64) -> Result<(OwnedFd, u64), Refusal> {
    let mut runs: Vec<Run<Arc<OwnedFd>>> = Vec::new();
    let mut spare: Option<Arc<OwnedFd>> = None;
    let mut bytes = 0;
    for &(first, length) in members {
        add_runs(&mut runs, first, length)?;
        let pad = length.next_multiple_of(granule) - length;
        bytes += length + pad;
        if pad == 0 {
            continue;
        }
        let file = match &spare {
            Some(file) => Arc::clone(file),
            None => Arc::clone(spare.insert(vm::memfd(granule).map_err(Refusal::NoFile)?)),
        };
        runs.push(Run {
            file,
            offset: 0,
            length: pad,
        });
    }
    let device = device()?;
    let pieces = runs.len().to_u64();
    within_limits(
        |limits| match pieces <= limits.pieces && bytes <= limits.bytes {
            true => create(device, &runs),
            false => Err(Refusal::Limit {
                pieces,
                bytes,
                granule: bytes,
                limits,
            }),
        },
    )
    .map(|fd| (fd, bytes))
}

/// The runs of file pages behind the `length` bytes from `first`, whole pages; `None` where a byte
/// has no file behind it.
pub(crate) fn runs_behind(first: u64, length: u64) -> Option<u64> {
    let mut runs = Vec::new();
    add_runs(&mut runs, first, length).ok()?;
    Some(runs.len().to_u64())
}

/// Whether one dma-buf takes the pages `pieces` show, in order, a view's: refused, with their runs
/// of file pages, where they are more runs, or more bytes, than one takes. A run of file pages
/// that goes on from one piece into the next counts once, as [`add_runs`] makes it one. Asked as
/// the view is made (`super::vm`'s `map_view`).
pub(crate) fn fits_view(pieces: &[files::Piece]) -> Result<(), u64> {
    let mut runs: u64 = 0;
    let mut bytes: u64 = 0;
    // The last piece's file and the offset past its end.
    let mut last: Option<(&Arc<OwnedFd>, u64)> = None;
    for piece in pieces {
        let follows = matches!(
            last,
            Some((fd, end)) if Arc::ptr_eq(fd, &piece.backing.file) && end == piece.backing.offset
        );
        if !follows {
            runs += 1;
        }
        last = Some((&piece.backing.file, piece.backing.offset + piece.length));
        bytes = bytes.saturating_add(piece.length);
    }
    fits_pieces(runs, bytes).map_err(|_| runs)
}

/// Whether one dma-buf takes `pieces` pieces of `bytes` bytes in all, within udmabuf's limits as
/// the host has them now: refused, with the limits named, past them.
fn fits_pieces(pieces: u64, bytes: u64) -> Result<(), Refusal> {
    within_limits(|limits| {
        if pieces > limits.pieces || bytes > limits.bytes {
            return Err(Refusal::Limit {
                pieces,
                bytes,
                granule: bytes,
                limits,
            });
        }
        Ok(())
    })
}

/// Dma-bufs of the `length` bytes from `first`, whole pages, each resolved through the backing
/// table, which in order are those bytes ([`add_runs`]), cut into chunks within udmabuf's limits
/// at multiples of `granule` from `first` (module docs). Where a later process is to import the
/// pages again at the same GPU address, `replay` is the granule the runtime binds such an import
/// in, which is then what they are cut at, and each dma-buf is a whole number of it long, one
/// alone too: their lengths then come to more than `length` where that is not.
pub(crate) fn of_pages(
    first: u64,
    length: u64,
    granule: u64,
    replay: Option<u64>,
) -> Result<Vec<DmaBufChunk>, Refusal> {
    of_pages_counted(first, length, granule, replay).map(|(chunks, _)| chunks)
}

/// [`of_pages`], and the runs of file pages the chunks hold, the pad's among them.
fn of_pages_counted(
    first: u64,
    length: u64,
    granule: u64,
    replay: Option<u64>,
) -> Result<(Vec<DmaBufChunk>, u64), Refusal> {
    let page = vm::page_size();
    let mut runs: Vec<Run<Arc<OwnedFd>>> = Vec::new();
    add_runs(&mut runs, first, length)?;
    let device = device()?;
    let granule = replay.unwrap_or(granule).max(page);
    let pads_one = replay.is_some() && !length.is_multiple_of(granule);
    let resolved = runs.len();
    within_limits(|limits| {
        // A pad an attempt before this one added goes.
        runs.truncate(resolved);
        // Runs one dma-buf takes are one chunk of them all, as `chunks` cuts them, made of the
        // runs themselves: a texture's pages, at a granule of their length, always are.
        if !pads_one
            && !runs.is_empty()
            && resolved.to_u64() <= limits.pieces
            && length <= limits.bytes
        {
            let chunk = DmaBufChunk {
                file: Arc::new(create(device, &runs)?),
                length,
            };
            return Ok((vec![chunk], resolved.to_u64()));
        }
        let refused = |runs: &[Run<Arc<OwnedFd>>]| Refusal::Limit {
            pieces: runs.len() as u64,
            bytes: length,
            granule,
            limits,
        };
        // The kernel's refusal of the pad's file, where it gave none ([`vm::memfd`]).
        let no_file = std::cell::Cell::new(None);
        let pad = |pad| match vm::memfd(pad) {
            Ok(file) => Some(Run {
                file,
                offset: 0,
                length: pad,
            }),
            Err(e) => {
                no_file.set(Some(e));
                None
            }
        };
        let cut = padded(&mut runs, (granule, pads_one), limits, pad).ok_or_else(|| {
            no_file
                .take()
                .map_or_else(|| refused(&runs), Refusal::NoFile)
        })?;
        let made = cut.iter().map(|chunk| {
            let fd = create(device, chunk)?;
            Ok(DmaBufChunk {
                file: Arc::new(fd),
                length: chunk.iter().map(|r| r.length).sum(),
            })
        });
        Ok((made.collect::<Result<_, _>>()?, runs.len().to_u64()))
    })
}

/// One dma-buf of a view's pages ([`of_view`]): `length` bytes of the view from `at`, to map with
/// protection `prot`.
#[derive(Debug)]
pub(crate) struct ViewBuf {
    pub(crate) fd: OwnedFd,
    pub(crate) at: u64,
    pub(crate) length: u64,
    pub(crate) prot: VmProt,
}

/// Dma-bufs of the pages `pieces` show, in order, which mapped one after another are those pages
/// (`super::vm`'s module docs, "Views through dma-bufs"): each piece's file pages, cut into
/// chunks within udmabuf's limits and where the protection changes, the fewest that fit. Refused
/// where `/dev/udmabuf` would not open or the kernel refuses a piece's file (one not a memfd, or
/// not sealed against shrinking), with nothing made; and where a writable piece's file is open
/// read-only, which udmabuf does not ask, as a map of the file shared and writable is refused
/// (`EACCES`), so the view is no way past that.
pub(crate) fn of_view(pieces: &[files::Piece]) -> Result<Vec<ViewBuf>, Refusal> {
    let device = device()?;
    let mut writable: Vec<&Arc<OwnedFd>> = Vec::new();
    for piece in pieces
        .iter()
        .filter(|p| p.prot.raw() & libc::PROT_WRITE != 0)
    {
        let fd = &piece.backing.file;
        if writable.iter().any(|w| Arc::ptr_eq(w, fd)) {
            continue;
        }
        // SAFETY: a query of an open descriptor's flags.
        let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) };
        if flags < 0 || flags & libc::O_ACCMODE != libc::O_RDWR {
            return Err(Refusal::ReadOnlyFile);
        }
        writable.push(fd);
    }
    let page = vm::page_size();
    within_limits(|limits| {
        let mut made = Vec::new();
        let mut from = 0;
        while from < pieces.len() {
            // The pieces from `from` of one protection.
            let prot = pieces[from].prot;
            let to = (from..pieces.len())
                .find(|&i| pieces[i].prot != prot)
                .unwrap_or(pieces.len());
            let runs: Vec<Run<Arc<OwnedFd>>> = pieces[from..to]
                .iter()
                .map(|p| Run {
                    file: Arc::clone(&p.backing.file),
                    offset: p.backing.offset,
                    length: p.length,
                })
                .collect();
            let mut at = pieces[from].at;
            let cut = chunks(&runs, page, limits).ok_or(Refusal::Limit {
                pieces: runs.len() as u64,
                bytes: runs.iter().map(|r| r.length).sum(),
                granule: page,
                limits,
            })?;
            for chunk in cut {
                let length = chunk.iter().map(|r| r.length).sum();
                made.push(ViewBuf {
                    fd: create(device, &chunk)?,
                    at,
                    length,
                    prot,
                });
                at += length;
            }
            from = to;
        }
        Ok(made)
    })
}

/// One dma-buf of `runs`, in order (`UDMABUF_CREATE_LIST`).
fn create(device: &OwnedFd, runs: &[Run<Arc<OwnedFd>>]) -> Result<OwnedFd, Refusal> {
    // `struct udmabuf_create_list` of Linux's `include/uapi/linux/udmabuf.h` as little-endian
    // words: `flags` and `count`, then each `struct udmabuf_create_item`'s `memfd` and its
    // padding, `offset` and `size`.
    let count = u32::try_from(runs.len()).unwrap_or(u32::MAX);
    let mut call = Vec::with_capacity(1 + 3 * runs.len());
    call.push(u64::from(FLAGS_CLOEXEC) | (u64::from(count) << 32));
    for run in runs {
        let memfd = u32::try_from(run.file.as_raw_fd()).unwrap_or(u32::MAX);
        call.extend([u64::from(memfd), run.offset, run.length]);
    }
    // SAFETY: the list describes open memfds the backing table holds through the call; the kernel reads the header and its items.
    let made = unsafe { libc::ioctl(device.as_raw_fd(), CREATE_LIST as _, call.as_ptr()) };
    if made < 0 {
        return Err(Refusal::Kernel(io::Error::last_os_error()));
    }
    #[cfg(test)]
    MADE.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the dma-buf the call just made, owned from here on.
    Ok(unsafe { OwnedFd::from_raw_fd(made) })
}

/// How many dma-bufs the process made ([`create`]), for tests that count them.
#[cfg(test)]
pub(super) static MADE: AtomicU64 = AtomicU64::new(0);

/// What guest buffers lie over where the guest's memory is in pieces, for the tests of a dma-buf of
/// several members, with every page's bytes its own.
#[cfg(test)]
pub(crate) mod scattered {
    use super::vm;
    use crate::core::num::{ToU64 as _, ToUsize as _};
    use crate::core::platform::os::vm::{HostAddr, HostVm as _};

    /// The pages of each of the two files.
    const FILE: u64 = 512;

    /// Members over the pages of two files of the test's own, which the process ends with.
    pub(crate) struct Scattered {
        /// The host's page size.
        pub(crate) page: u64,
        /// The two files, mapped whole.
        files: [HostAddr; 2],
        /// Each member's first byte, and the numbers of its pages in its order: those of the first
        /// file from 0, the second's behind them.
        pub(crate) members: Vec<(HostAddr, Vec<u64>)>,
    }

    impl Scattered {
        /// The member of ten pages, each a run of its own, the last first.
        pub(crate) const REVERSED: usize = 1;

        /// Eight members: one of 300 pages in 225 runs out of order, half of them two pages that
        /// touch and the others two that do so backwards; ten pages backwards; one that shares two
        /// pages with the first and has one of the second file; 64 KiB of one run on 4 KiB pages,
        /// mapped by no view; pages at offsets that follow on, in two files; every other page; a
        /// page twice; and two pages that touch, which the second member has too.
        pub(crate) fn new() -> Self {
            let page = vm::page_size();
            let files = [(); 2].map(|()| vm::allocate_aliasable(FILE * page).unwrap());
            let big = (0..150u64).map(|i| i * 67 % 150).flat_map(|group| {
                let (first, second) = (3 * group, 3 * group + 1);
                match group % 2 {
                    0 => [first, second],
                    _ => [second, first],
                }
            });
            let whole: Vec<u64> = (480..496).collect();
            let lists = [
                big.collect(),
                (460..470).rev().collect(),
                vec![1, FILE + 88, 15],
                whole.clone(),
                vec![470, FILE + 471, 472],
                vec![500, 502, 504],
                vec![476, 476, 477],
                vec![460, 461],
            ];
            let mut all = Scattered {
                page,
                files,
                members: Vec::new(),
            };
            for pages in lists {
                let first = match pages == whole {
                    true => all.at(whole[0]),
                    false => {
                        let vm = vm::LinuxVm::new();
                        let view = (vm.allocate_anywhere(pages.len().to_u64() * page)).unwrap();
                        let runs: Vec<_> = pages.iter().map(|&n| (all.at(n), page)).collect();
                        assert!(vm.remap_runs_shared_overwrite(view, &runs).is_ok());
                        view
                    }
                };
                all.members.push((first, pages));
            }
            all
        }

        /// The first byte of page `n`, in its file's mapping.
        fn at(&self, n: u64) -> HostAddr {
            self.files[(n / FILE).to_usize()].wrapping_add(n % FILE * self.page)
        }

        /// The bytes of page `n` in `round`: no other page's, nor another round's.
        pub(crate) fn pattern(&self, n: u64, round: u32) -> Vec<u8> {
            let n = u32::try_from(n).unwrap();
            let words = u32::try_from(self.page / 4).unwrap();
            (0..words)
                .flat_map(|word| ((round << 28) | (n << 12) | word).to_le_bytes())
                .collect()
        }

        /// The pages of both files, by their numbers.
        fn pages(&self) -> std::ops::Range<u64> {
            0..2 * FILE
        }

        /// The CPU writes each page of both files its bytes of `round`.
        pub(crate) fn write(&self, round: u32) {
            for n in self.pages() {
                let bytes = self.pattern(n, round);
                // SAFETY: a page of the test's own files, which no work of the GPU's uses now.
                unsafe {
                    (self.at(n).as_ptr::<u8>())
                        .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                }
            }
        }

        /// The pages of the members `of` hold their bytes of `round`, as the CPU reads them in
        /// their files, and every other page its of `others`.
        pub(crate) fn shows(&self, of: &[usize], round: u32, others: u32) {
            for n in self.pages() {
                let named = of.iter().any(|&member| self.members[member].1.contains(&n));
                // SAFETY: a page of the test's own files, which no work of the GPU's uses now.
                let bytes = unsafe {
                    std::slice::from_raw_parts(self.at(n).as_ptr::<u8>(), self.page.to_usize())
                };
                let round = if named { round } else { others };
                assert!(
                    bytes == self.pattern(n, round),
                    "page {n}, of a member {named}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::core::num::ToUsize as _;
    use crate::core::platform::os::vm::{HostAddr, HostVm as _};

    use super::*;

    /// Whether this host has a udmabuf device this process opens: where it has none, the tests
    /// say so and check nothing.
    fn udmabuf() -> bool {
        match device() {
            Ok(_) => true,
            Err(refusal) => {
                eprintln!("skipped: {refusal}");
                false
            }
        }
    }

    /// Writes `byte` at `offset` of the dma-buf, through a mapping of it.
    fn write_through(chunk: &DmaBufChunk, offset: u64, byte: u8) {
        let length = usize::try_from(chunk.length).unwrap();
        // SAFETY: a fresh shared mapping of the dma-buf, written once and unmapped.
        unsafe {
            let at = libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                chunk.file.as_raw_fd(),
                0,
            );
            assert_ne!(at, libc::MAP_FAILED);
            (at.cast::<u8>())
                .add(usize::try_from(offset).unwrap())
                .write_volatile(byte);
            libc::munmap(at, length);
        }
    }

    /// The dma-buf's byte at `offset`, read through a mapping of it.
    fn read_through(chunk: &DmaBufChunk, offset: u64) -> u8 {
        let length = usize::try_from(chunk.length).unwrap();
        // SAFETY: a fresh read-only mapping of the dma-buf, read once and unmapped.
        unsafe {
            let at = libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ,
                libc::MAP_SHARED,
                chunk.file.as_raw_fd(),
                0,
            );
            assert_ne!(at, libc::MAP_FAILED);
            let byte = (at.cast::<u8>())
                .add(usize::try_from(offset).unwrap())
                .read_volatile();
            libc::munmap(at, length);
            byte
        }
    }

    fn run(file: u32, offset: u64, length: u64) -> Run<u32> {
        Run {
            file,
            offset,
            length,
        }
    }

    /// One dma-buf of several ranges' pages shows each at its granule, a write through it reaches
    /// that range's page alone, and one past a range's end none
    #[test]
    fn a_dma_buf_of_members_shows_each_at_its_granule() {
        const GRANULE: u64 = 0x1_0000;
        if !udmabuf() {
            return;
        }
        let page = vm::page_size();
        let ranges = [3 * page, GRANULE, page].map(|length| {
            let made = super::super::vm::RegionMemory::new(length).unwrap();
            (made, length)
        });
        let at = |n: usize| ranges[n].0.base().addr().to_u64();
        let members: Vec<_> = (0..3).map(|n| (at(n), ranges[n].1)).collect();
        for (n, (memory, length)) in ranges.iter().enumerate() {
            // SAFETY: the memory's own bytes, which nothing else reaches.
            unsafe { memory.base().write_bytes(n as u8 + 1, length.to_usize()) };
        }
        let (fd, length) = of_members(&members, GRANULE).unwrap();
        assert_eq!(length, 3 * GRANULE);
        let made = DmaBufChunk {
            file: Arc::new(fd),
            length,
        };
        for (n, (_, length)) in (0..).zip(&ranges) {
            for at in [0, length - 1] {
                assert_eq!(u64::from(read_through(&made, n * GRANULE + at)), n + 1);
            }
        }
        write_through(&made, 3 * page, 0x55);
        write_through(&made, 2 * GRANULE + 7, 0x66);
        // SAFETY: as above.
        let byte =
            |n: usize, at: u64| unsafe { ranges[n].0.base().add(at.to_usize()).read_volatile() };
        assert_eq!([byte(0, 3 * page - 1), byte(1, 0), byte(2, 0)], [1, 2, 3]);
        assert_eq!(byte(2, 7), 0x66);
    }

    /// One dma-buf of members in many runs, out of order, touching, in two files and over pages of
    /// each other's, names each member's own page at each place of it: every byte is read there and
    /// written there, those of the pages beside them are not, and the pads are zeros
    #[test]
    fn a_dma_buf_of_scattered_members_names_each_page_in_its_place() {
        const GRANULE: u64 = 0x1_0000;
        if !udmabuf() {
            return;
        }
        let all = scattered::Scattered::new();
        let page = all.page;
        let ranges: Vec<_> = (all.members.iter())
            .map(|(first, pages)| (first.addr().to_u64(), pages.len() as u64 * page))
            .collect();
        let (fd, length) = of_members(&ranges, GRANULE).unwrap();
        // SAFETY: a fresh shared mapping of the whole dma-buf.
        let mapped = unsafe {
            let prot = libc::PROT_READ | libc::PROT_WRITE;
            let fd = fd.as_raw_fd();
            libc::mmap(
                std::ptr::null_mut(),
                length.to_usize(),
                prot,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_ne!(mapped, libc::MAP_FAILED);
        // SAFETY: inside the mapping above, for the places below its length.
        let at = |place: usize| unsafe { mapped.cast::<u8>().add(place) };
        // SAFETY: as above, and nothing writes the pages while the bytes are compared.
        let shows = |place, bytes: &[u8]| unsafe {
            std::slice::from_raw_parts(at(place), bytes.len()) == bytes
        };

        let page = page.to_usize();
        let (mut start, mut starts) = (0, Vec::new());
        all.write(1);
        for (m, (_, pages)) in all.members.iter().enumerate() {
            for (i, &n) in pages.iter().enumerate() {
                assert!(
                    shows(start + i * page, &all.pattern(n, 1)),
                    "page {i} of member {m}: not {n}"
                );
            }
            starts.push(start);
            let end = start + pages.len() * page;
            start = end.next_multiple_of(GRANULE.to_usize());
            assert!(shows(end, &vec![0; start - end]), "member {m}'s pad");
        }
        assert_eq!(start, length.to_usize());
        for (m, (_, pages)) in all.members.iter().enumerate() {
            for (i, &n) in pages.iter().enumerate() {
                let bytes = all.pattern(n, 2);
                let there = at(starts[m] + i * page);
                // SAFETY: a page of the mapping, which nothing else uses meanwhile.
                unsafe { there.copy_from_nonoverlapping(bytes.as_ptr(), page) };
            }
            all.shows(&[m], 2, 1);
            all.write(1);
        }
        // SAFETY: the mapping above, read no more.
        unsafe { libc::munmap(mapped, length.to_usize()) };
    }

    /// Runs within the limits make one chunk; past them, chunks as full as the limits let, cut
    /// at granules from the window's start, a run cut where a chunk ends in it; a granule past
    /// the limits makes none
    #[test]
    fn a_window_is_cut_into_chunks_within_the_limits_at_granules() {
        let limits = Limits {
            pieces: 3,
            bytes: 0x10000,
        };
        let one = [run(1, 0, 0x1000), run(2, 0x5000, 0x2000)];
        assert_eq!(
            chunks(&one, 0x1000, limits),
            Some(vec![vec![run(1, 0, 0x1000), run(2, 0x5000, 0x2000)]])
        );
        // Five one-page runs, three a chunk.
        let scattered: Vec<_> = (0..5u32)
            .map(|i| run(i, u64::from(i) * 0x3000, 0x1000))
            .collect();
        assert_eq!(
            chunks(&scattered, 0x1000, limits),
            Some(vec![
                vec![
                    run(0, 0, 0x1000),
                    run(1, 0x3000, 0x1000),
                    run(2, 0x6000, 0x1000)
                ],
                vec![run(3, 0x9000, 0x1000), run(4, 0xc000, 0x1000)],
            ])
        );
        // At a granule of two pages the first chunk ends at two pages; the last ends with the
        // window, at no granule.
        assert_eq!(
            chunks(&scattered, 0x2000, limits),
            Some(vec![
                vec![run(0, 0, 0x1000), run(1, 0x3000, 0x1000)],
                vec![
                    run(2, 0x6000, 0x1000),
                    run(3, 0x9000, 0x1000),
                    run(4, 0xc000, 0x1000)
                ],
            ])
        );
        // A run longer than a chunk's bytes is cut where each chunk ends.
        let long = [run(7, 0x1000, 0x25000)];
        assert_eq!(
            chunks(&long, 0x1000, limits),
            Some(vec![
                vec![run(7, 0x1000, 0x10000)],
                vec![run(7, 0x11000, 0x10000)],
                vec![run(7, 0x21000, 0x5000)],
            ])
        );
        // A run cut at a granule inside it: three runs reach 0x5000, the granule 0x2000 cuts
        // the third.
        let mixed = [
            run(1, 0, 0x1000),
            run(2, 0, 0x2000),
            run(3, 0, 0x2000),
            run(4, 0, 0x1000),
        ];
        assert_eq!(
            chunks(&mixed, 0x2000, limits),
            Some(vec![
                vec![run(1, 0, 0x1000), run(2, 0, 0x2000), run(3, 0, 0x1000)],
                vec![run(3, 0x1000, 0x1000), run(4, 0, 0x1000)],
            ])
        );
        // A granule of four single pages past three pieces fits no chunk; the whole window as
        // its granule fits only within the limits.
        assert_eq!(chunks(&scattered, 0x4000, limits), None);
        assert_eq!(chunks(&scattered, 0x5000, limits), None);
        assert!(chunks(&one, 0x3000, limits).is_some());
        // The most runs one import of a macOS 26 guest's boot took, at Linux 7.2's defaults.
        let boot: Vec<_> = (0..16_201u32)
            .map(|i| run(i, u64::from(i) * 0x2000, 0x1000))
            .collect();
        let defaults = Limits {
            pieces: DEFAULT_LIST_LIMIT,
            bytes: DEFAULT_SIZE_LIMIT_MB << 20,
        };
        let cut = chunks(&boot, 0x1000, defaults).unwrap();
        assert_eq!(cut.len(), 16);
        assert!(cut.iter().all(|c| c.len() as u64 <= DEFAULT_LIST_LIMIT));
        assert_eq!(cut.iter().map(Vec::len).sum::<usize>(), 16_201);
    }

    /// Chunks past one come to the window's length rounded up to the granule, the last ending
    /// with the pad's run; one chunk, or a window of whole granules, takes no pad
    #[test]
    fn several_chunks_are_padded_to_the_granule() {
        let limits = Limits {
            pieces: 2,
            bytes: 0x10000,
        };
        let pad = |length| Some(run(99, 0, length));
        let mut one = vec![run(1, 0, 0x1000)];
        assert_eq!(
            padded(&mut one, (0x4000, false), limits, pad),
            Some(vec![vec![run(1, 0, 0x1000)]])
        );
        let mut whole: Vec<_> = (0..4u32).map(|i| run(i, 0, 0x2000)).collect();
        assert_eq!(
            padded(&mut whole, (0x4000, false), limits, pad)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(whole.len(), 4, "no pad");
        // Three single pages at a granule of two: two chunks, the last padded by a page.
        let mut three: Vec<_> = (0..3u32).map(|i| run(i, 0, 0x1000)).collect();
        assert_eq!(
            padded(&mut three, (0x2000, false), limits, pad),
            Some(vec![
                vec![run(0, 0, 0x1000), run(1, 0, 0x1000)],
                vec![run(2, 0, 0x1000), run(99, 0, 0x1000)],
            ])
        );
        // Five pages at two a chunk: the pad joins the last page's chunk.
        let mut five: Vec<_> = (0..5u32).map(|i| run(i, 0, 0x1000)).collect();
        let cut = padded(&mut five, (0x2000, false), limits, pad).unwrap();
        assert_eq!(cut.iter().flatten().map(|r| r.length).sum::<u64>(), 0x6000);
        assert_eq!(cut.last().unwrap().last().unwrap().file, 99);
    }

    /// An import made again at its address is of whole granules in one dma-buf too: a window of
    /// whole granules takes no pad, one that ends inside a granule takes one run of pad, and one
    /// of as many runs as a dma-buf may hold is cut in two by its pad, each of whole granules
    #[test]
    fn a_replayed_import_is_padded_in_one_chunk_too() {
        let limits = Limits {
            pieces: 4,
            bytes: 0x10000,
        };
        let pad = |length| Some(run(99, 0, length));
        let mut whole = vec![run(1, 0, 0x3000), run(2, 0, 0x1000)];
        assert_eq!(
            padded(&mut whole, (0x4000, true), limits, |_| None),
            Some(vec![vec![run(1, 0, 0x3000), run(2, 0, 0x1000)]]),
            "no pad is asked for"
        );
        let mut short = vec![run(1, 0x7000, 0x5000)];
        assert_eq!(
            padded(&mut short, (0x4000, true), limits, pad),
            Some(vec![vec![run(1, 0x7000, 0x5000), run(99, 0, 0x3000)]])
        );
        let mut full: Vec<_> = (0..4u32)
            .map(|i| run(i, 0, if i < 3 { 0x2000 } else { 0x1000 }))
            .collect();
        assert_eq!(
            padded(&mut full, (0x2000, true), limits, pad),
            Some(vec![
                vec![run(0, 0, 0x2000), run(1, 0, 0x2000), run(2, 0, 0x2000)],
                vec![run(3, 0, 0x1000), run(99, 0, 0x1000)],
            ])
        );
    }

    /// The dma-bufs of a view show the pages the view shows, in the view's order, and a range
    /// with no file behind it is refused
    #[test]
    fn a_dma_buf_shows_the_pages_of_its_range() {
        if !udmabuf() {
            return;
        }
        let page = vm::page_size();
        let at = vm::allocate_aliasable(4 * page).unwrap().addr().to_u64();
        for i in 0..4 {
            // SAFETY: the range this test just allocated, read and write.
            unsafe {
                vm::ptr(at + i * page)
                    .cast::<u8>()
                    .write_volatile(0x10 + i as u8)
            };
        }
        let chunks = of_pages(at + page, 2 * page, page, None).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].length, 2 * page);
        assert_eq!(read_through(&chunks[0], 0), 0x11);
        assert_eq!(read_through(&chunks[0], page), 0x12);
        // SAFETY: as above.
        unsafe { vm::ptr(at + page).cast::<u8>().write_volatile(0x5a) };
        assert_eq!(
            read_through(&chunks[0], 0),
            0x5a,
            "the same pages, not a copy"
        );
        let private = vm::anonymous(None, page, "a test's private page").unwrap();
        assert!(matches!(
            of_pages(private, page, page, None),
            Err(Refusal::Unresolved)
        ));
    }

    /// The runs of a range's file pages join as the table is walked, a range's first to the run
    /// before it where its pages follow on in the file; a range a byte of which has no file behind
    /// it adds none, and leaves the run it would have joined as it was. It needs no udmabuf
    #[test]
    fn runs_join_as_the_table_is_walked_and_a_refusal_adds_none() {
        let page = vm::page_size();
        let at = vm::allocate_aliasable(3 * page).unwrap().addr().to_u64();
        let shape = |runs: &[Run<Arc<OwnedFd>>]| -> Vec<(u64, u64)> {
            runs.iter().map(|r| (r.offset, r.length)).collect()
        };
        let mut runs = Vec::new();
        add_runs(&mut runs, at, page).unwrap();
        assert_eq!(runs.len(), 1);
        let offset = runs[0].offset;
        // The table forgets the third page: no file is behind it from now on.
        files::forget(at + 2 * page, page);
        assert!(matches!(
            add_runs(&mut runs, at + page, 2 * page),
            Err(Refusal::Unresolved)
        ));
        assert_eq!(shape(&runs), [(offset, page)]);
        add_runs(&mut runs, at + page, page).unwrap();
        assert_eq!(shape(&runs), [(offset, 2 * page)]);
    }

    /// A view of more scattered pages than one dma-buf may hold is made of several, in order,
    /// each within the host's limits
    #[test]
    fn a_view_past_the_limits_is_made_of_chunks() {
        if !udmabuf() {
            return;
        }
        let page = vm::page_size();
        let limits = limits();
        // Every other page of a range, so no two pieces follow on in the file.
        let count = limits.pieces + 2;
        let source = vm::allocate_aliasable(2 * count * page).unwrap();
        let view = vm::allocate_aliasable(count * page).unwrap();
        let host = super::super::LinuxVm::new();
        for i in 0..count {
            let from = source.addr().to_u64() + 2 * i * page;
            // SAFETY: the source range this test allocated, read and write.
            unsafe { vm::ptr(from).cast::<u8>().write_volatile((i % 251) as u8) };
            let to = view.addr().to_u64() + i * page;
            let (to, from) = (
                HostAddr::from_addr(to.to_usize()),
                HostAddr::from_addr(from.to_usize()),
            );
            assert!(host.remap_shared_overwrite(to, from, page).is_ok());
        }
        let chunks = of_pages(view.addr().to_u64(), count * page, page, None).unwrap();
        assert!(chunks.len() >= 2);
        assert_eq!(chunks.iter().map(|c| c.length).sum::<u64>(), count * page);
        let mut at = 0;
        for chunk in &chunks {
            assert!(chunk.length <= limits.bytes);
            assert!(chunk.length / page <= limits.pieces);
            for offset in (0..chunk.length).step_by(usize::try_from(page).unwrap()) {
                let i = at + offset / page;
                assert_eq!(read_through(chunk, offset), (i % 251) as u8);
            }
            at += chunk.length / page;
        }
    }

    /// udmabuf's limits are read from the module's parameters where the host shows them, and
    /// are Linux 7.2's defaults where it does not
    #[test]
    fn the_limits_are_the_hosts() {
        let read = |name: &str| {
            std::fs::read_to_string(format!("/sys/module/udmabuf/parameters/{name}"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        };
        let expected = Limits {
            pieces: read("list_limit").unwrap_or(DEFAULT_LIST_LIMIT),
            bytes: read("size_limit_mb").unwrap_or(DEFAULT_SIZE_LIMIT_MB) << 20,
        };
        assert_eq!(limits(), expected);
    }

    /// A parameter the host shows none of, or none that parses, is Linux 7.2's default, the oldest
    /// Linux the device runs on: 1,024 runs and 64 MiB; one it shows is the host's, 7.3's default
    /// `size_limit_mb` of `INT_MAX` among them
    #[test]
    fn limits_the_host_shows_none_of_are_linux_7_2s_defaults() {
        let linux_7_2 = Limits {
            pieces: 1024,
            bytes: 64 << 20,
        };
        assert_eq!(limits_of(|_| None), linux_7_2);
        assert_eq!(limits_of(|_| Some(String::new())), linux_7_2);
        let linux_7_3 = |name: &str| match name {
            "size_limit_mb" => Some("2147483647\n".to_owned()),
            _ => Some("1024\n".to_owned()),
        };
        let expected = Limits {
            pieces: 1024,
            bytes: 2_147_483_647 << 20,
        };
        assert_eq!(limits_of(linux_7_3), expected);
    }

    /// The limits are read from the host at most once a second: a read less than a second after
    /// the last answers the limits kept, one a second or more after it reads the host again
    #[test]
    fn the_limits_are_read_at_most_once_a_second() {
        static READS: AtomicU64 = AtomicU64::new(0);
        fn read() -> Limits {
            let reads = READS.fetch_add(1, Ordering::Relaxed) + 1;
            Limits {
                pieces: reads,
                bytes: 0x10000,
            }
        }
        let kept = KeptLimits::new(read);
        let t0 = 5_000_000_000;
        assert_eq!(kept.at(t0).pieces, 1);
        assert_eq!(kept.at(t0 + LIMITS_STAND_NS - 1).pieces, 1);
        assert_eq!(READS.load(Ordering::Relaxed), 1);
        assert_eq!(kept.at(t0 + LIMITS_STAND_NS).pieces, 2);
        assert_eq!(kept.at(t0 + LIMITS_STAND_NS + 1).pieces, 2);
        assert_eq!(READS.load(Ordering::Relaxed), 2);
    }

    /// A refusal at the limits kept tries once more at the host's limits read now, where they
    /// changed since: a list limit raised within the second is taken at the first refusal it
    /// changes, and so is one lowered, which the kernel refuses a list past. Where the host's
    /// limits are those it was refused at, and for a refusal not of the limits, the refusal
    /// stands after one attempt
    #[test]
    fn a_refusal_at_the_limits_kept_tries_again_at_the_hosts() {
        static HOST: AtomicU64 = AtomicU64::new(2);
        static READS: AtomicU64 = AtomicU64::new(0);
        fn read() -> Limits {
            READS.fetch_add(1, Ordering::Relaxed);
            Limits {
                pieces: HOST.load(Ordering::Relaxed),
                bytes: 0x10_0000,
            }
        }
        let kept = KeptLimits::new(read);
        let now = 1;
        let tries = std::cell::Cell::new(0);
        // Three pieces, past a list limit of 2; a list the kernel refuses past the host's limit.
        let three = |limits: Limits| {
            tries.set(tries.get() + 1);
            if limits.pieces > HOST.load(Ordering::Relaxed) {
                return Err(Refusal::Kernel(io::Error::from_raw_os_error(libc::EINVAL)));
            }
            if limits.pieces < 3 {
                return Err(Refusal::Limit {
                    pieces: 3,
                    bytes: 0x3000,
                    granule: 0x3000,
                    limits,
                });
            }
            Ok(limits.pieces)
        };
        // The host's limits, read now, refuse it: one attempt.
        assert!(matches!(
            within(&kept, now, three),
            Err(Refusal::Limit { .. })
        ));
        assert_eq!((tries.replace(0), READS.load(Ordering::Relaxed)), (1, 2));
        // Raised within the second: refused at the kept 2, taken at the host's 4.
        HOST.store(4, Ordering::Relaxed);
        assert_eq!(within(&kept, now, three).unwrap(), 4);
        assert_eq!(tries.replace(0), 2);
        assert_eq!(within(&kept, now, three).unwrap(), 4);
        assert_eq!(tries.replace(0), 1);
        // Lowered within the second, below what it needs: the kernel refuses the list made at the
        // kept 4, and the host's 1 refuses it.
        HOST.store(1, Ordering::Relaxed);
        assert!(matches!(
            within(&kept, now, three),
            Err(Refusal::Limit { .. })
        ));
        assert_eq!(tries.replace(0), 2);
        // A refusal not of the limits reads nothing.
        let reads = READS.load(Ordering::Relaxed);
        let unresolved = |_: Limits| -> Result<(), Refusal> { Err(Refusal::Unresolved) };
        assert!(matches!(
            within(&kept, now, unresolved),
            Err(Refusal::Unresolved)
        ));
        assert_eq!(READS.load(Ordering::Relaxed), reads);
    }

    /// A range of the guest's RAM for a test: a memfd of `pages` pages mapped shared, each page's
    /// first byte its number (modulo 256), and registered as the guest's RAM while it lives.
    struct TestRam {
        at: u64,
        length: u64,
        file: Arc<OwnedFd>,
        _registration: files::Registration,
    }

    impl TestRam {
        fn new(pages: u64) -> TestRam {
            let page = vm::page_size();
            let length = pages * page;
            let file = vm::memfd(length).unwrap();
            // SAFETY: a fresh shared mapping of the file, unmapped as the range drops.
            let start = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    length.to_usize(),
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(start, libc::MAP_FAILED);
            let at = start.addr().to_u64();
            for i in 0..pages {
                // SAFETY: a page of the mapping above.
                unsafe { vm::ptr(at + i * page).cast::<u8>().write_volatile(i as u8) };
            }
            let backing = files::Backing {
                file: Arc::clone(&file),
                offset: 0,
            };
            let registration = files::Registration::guest_ram(at, length, backing);
            TestRam {
                at,
                length,
                file,
                _registration: registration,
            }
        }
    }

    impl Drop for TestRam {
        fn drop(&mut self) {
            // SAFETY: the mapping `new` made.
            unsafe { libc::munmap(vm::ptr(self.at), self.length.to_usize()) };
        }
    }

    /// A view of [`TestRam`] pages for a test: its runs, each a RAM, its first page and its
    /// pages, mapped shared one after another from the RAM's files and registered as showing them
    /// while it lives, or recorded as one view's runs, as the library's views of the guest's pages
    /// are.
    struct TestView {
        at: u64,
        length: u64,
        registrations: Vec<files::Registration>,
        recorded: bool,
    }

    impl TestView {
        fn new(runs: &[(&TestRam, u64, u64)]) -> TestView {
            TestView::made(runs, false)
        }

        fn made(runs: &[(&TestRam, u64, u64)], recorded: bool) -> TestView {
            let page = vm::page_size();
            let length: u64 = runs.iter().map(|&(_, _, n)| n * page).sum();
            // SAFETY: a fresh reservation, which the runs are mapped over and the view unmaps.
            let start = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    length.to_usize(),
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(start, libc::MAP_FAILED);
            let at = start.addr().to_u64();
            let mut registrations = Vec::new();
            let mut pieces = Vec::new();
            let mut to = at;
            for &(ram, first, n) in runs {
                // SAFETY: a shared mapping of the RAM's file over the view's own reservation.
                let mapped = unsafe {
                    libc::mmap(
                        vm::ptr(to),
                        (n * page).to_usize(),
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_FIXED,
                        ram.file.as_raw_fd(),
                        libc::off_t::try_from(first * page).unwrap(),
                    )
                };
                assert_eq!(mapped.addr().to_u64(), to);
                let backing = files::Backing {
                    file: Arc::clone(&ram.file),
                    offset: first * page,
                };
                match recorded {
                    true => pieces.push(files::Piece {
                        at: to - at,
                        length: n * page,
                        backing,
                        prot: VmProt::READ | VmProt::WRITE,
                    }),
                    false => registrations.push(files::Registration::new(to, n * page, backing)),
                }
                to += n * page;
            }
            if recorded {
                files::record_pieces(at, pieces);
            }
            TestView {
                at,
                length,
                registrations,
                recorded,
            }
        }
    }

    impl Drop for TestView {
        fn drop(&mut self) {
            // Its registrations, or its runs, go before its pages are unmapped.
            self.registrations.clear();
            if self.recorded {
                files::forget(self.at, self.length);
            }
            // SAFETY: the mapping `new` made.
            unsafe { libc::munmap(vm::ptr(self.at), self.length.to_usize()) };
        }
    }

    /// A buffer's or heap's pages in several runs, of one file or of several, take one dma-buf of
    /// their own, one list of their runs (`UDMABUF_CREATE_LIST` takes runs of several memfds) at
    /// offset 0, whatever the granule a split would take, which shows the pages in their order:
    /// the runtime binds a plain buffer to it, with no sparse binding. So does one run across a
    /// region's end (module docs, "Regions")
    #[test]
    fn pages_in_several_runs_take_one_dma_buf_of_their_own() {
        if !udmabuf() {
            return;
        }
        let page = vm::page_size();
        let ram = TestRam::new(32);
        let other = TestRam::new(8);
        let view = TestView::new(&[(&ram, 16, 16), (&ram, 0, 16), (&other, 3, 2)]);
        let length = 34 * page;
        let (chunks, runs) = of_pages_counted(view.at, length, 16 * page, None).unwrap();
        assert_eq!(
            (chunks.len(), runs),
            (1, 3),
            "one dma-buf of the three runs"
        );
        assert_eq!(chunks[0].length, length);
        assert_eq!(
            Arc::strong_count(&chunks[0].file),
            1,
            "a dma-buf of its own"
        );
        let shown: Vec<u8> = [0, 15, 16, 31, 32, 33]
            .iter()
            .map(|&i| read_through(&chunks[0], i * page))
            .collect();
        assert_eq!(
            shown,
            [16, 31, 0, 15, 3, 4],
            "the pages in the view's order"
        );
        drop(view);
        let (across, runs) =
            of_pages_counted(ram.at + 12 * page, 8 * page, 4 * page, None).unwrap();
        assert_eq!(
            (across.len(), runs),
            (1, 1),
            "one run across a region's end"
        );
        assert_eq!(read_through(&across[0], 7 * page), 19);
    }

    /// A buffer's or heap's pages in more runs than one dma-buf takes (udmabuf's `list_limit` as
    /// the host has it) take chunks, the fewest within the limits, each a dma-buf of its own: the
    /// only requests the runtime binds in several chunks. Where the limits take more runs than the
    /// test makes, it says so and checks nothing
    #[test]
    fn pages_past_the_list_limit_take_chunks() {
        if !udmabuf() {
            return;
        }
        let page = vm::page_size();
        let limits = limits();
        let n = limits.pieces + 1;
        if n > 4096 || n * page > limits.bytes {
            eprintln!(
                "skipped: udmabuf takes {} runs of {:#x} bytes",
                limits.pieces, limits.bytes
            );
            return;
        }
        let ram = TestRam::new(2 * n);
        let runs: Vec<(&TestRam, u64, u64)> = (0..n).map(|i| (&ram, 2 * i, 1)).collect();
        let view = TestView::new(&runs);
        let (chunks, made) = of_pages_counted(view.at, n * page, page, None).unwrap();
        assert_eq!((chunks.len(), made), (2, n), "two chunks");
        assert_eq!(
            (chunks[0].length, chunks[1].length),
            (limits.pieces * page, page)
        );
        assert_eq!(read_through(&chunks[1], 0), (2 * (n - 1)) as u8);
        // To be made again at its address, each is of whole granules, the last padded.
        let granule = 16 * page;
        let (chunks, made) = of_pages_counted(view.at, n * page, page, Some(granule)).unwrap();
        assert!(chunks.len() > 1);
        assert_eq!(made, n + 1, "the pad is one run");
        assert!(chunks.iter().all(|c| c.length.is_multiple_of(granule)));
        assert_eq!(
            chunks.iter().map(|c| c.length).sum::<u64>(),
            (n * page).next_multiple_of(granule)
        );
    }

    /// An import to be made again at its address, of pages that end inside a granule, is one
    /// dma-buf padded to the granule with zeroed memory no other import and no page of the guest's
    /// shares: a write into one import's pad shows in neither. One of whole granules is its pages
    /// alone, and one made at any address takes no pad
    #[test]
    fn a_replayed_import_s_pad_is_its_own() {
        if !udmabuf() {
            return;
        }
        let page = vm::page_size();
        let granule = 16 * page;
        let ram = TestRam::new(32);
        let made = |pages: u64, replay| {
            let (mut chunks, runs) = of_pages_counted(ram.at, pages * page, page, replay).unwrap();
            assert_eq!(chunks.len(), 1);
            (chunks.remove(0), runs)
        };
        let (first, runs) = made(3, Some(granule));
        assert_eq!((first.length, runs), (granule, 2));
        assert_eq!(read_through(&first, 2 * page), 2, "the window's last page");
        assert_eq!(
            read_through(&first, 3 * page),
            0,
            "the pad, not the RAM's page 3"
        );
        let (second, _) = made(3, Some(granule));
        write_through(&first, 3 * page, 0x5a);
        assert_eq!(read_through(&first, 3 * page), 0x5a);
        assert_eq!(read_through(&second, 3 * page), 0, "a pad of its own");
        // SAFETY: a page of the test's RAM, mapped while `ram` lives.
        let next = unsafe { vm::ptr(ram.at + 3 * page).cast::<u8>().read_volatile() };
        assert_eq!(next, 3, "the page after the window");

        let (whole, runs) = made(16, Some(granule));
        assert_eq!((whole.length, runs), (granule, 1), "no pad");
        assert_eq!(read_through(&whole, 15 * page), 15);
        let (fresh, runs) = made(3, None);
        assert_eq!((fresh.length, runs), (3 * page, 1), "no pad");
    }
}
