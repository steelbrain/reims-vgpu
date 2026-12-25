//! Dma-bufs of host memory lent to a device outside the runtime, which writes into it itself: the
//! host video decoders' GPU, writing a decoded frame into the reims-graphics device's surface views
//! and region blocks with no copy by the CPU ([`dma_buf_of_host`]). What a dma-buf holds is the
//! whole pages ranges of the memory a device names lie in, in their order, made by udmabuf of the
//! files behind them as the runtime's imports are made ([`super::dma_buf::of_ranges`]), in one
//! piece, with the offset of each range's first byte in it. One with more runs of file pages than
//! udmabuf's `list_limit` takes, or more bytes than its `size_limit_mb`, is refused with both
//! limits and its own count ([`LendRefusal::TooLarge`]), so that a device may ask for fewer pages
//! at a time: nearly every page of a guest's buffer is a run of its own, so at the stock
//! `list_limit` of 1,024 one dma-buf holds about 4 MiB of one. A device that pins a pointer's
//! pages instead is given the memory's pages mapped from their files ([`map_for_pointer`]).

use std::os::fd::OwnedFd;
use std::ptr::NonNull;

use crate::core::num::ToU64 as _;

use super::dma_buf::{self, Refusal};
use super::vm;

/// A dma-buf of ranges of host memory ([`dma_buf_of_host`]): the descriptor, its size, and where
/// each range's first byte lies in it.
#[derive(Debug)]
pub struct LentDmaBuf {
    /// The dma-buf.
    pub fd: OwnedFd,
    /// Its size in bytes: whole pages.
    pub size: u64,
    /// Where each range's first byte lies in it, in the ranges' order.
    pub offsets: Vec<u64>,
}

/// Why no dma-buf of ranges of host memory was made ([`dma_buf_of_host`]).
#[derive(Debug)]
pub enum LendRefusal {
    /// More runs of file pages, or more bytes, than one udmabuf takes: `pieces` runs and `bytes`
    /// bytes, where one takes `most_pieces` and `most_bytes`. Ranges of fewer pages may fit.
    TooLarge {
        /// The ranges' runs of file pages.
        pieces: u64,
        /// Their bytes, whole pages.
        bytes: u64,
        /// udmabuf's `list_limit`.
        most_pieces: u64,
        /// udmabuf's `size_limit_mb`, in bytes.
        most_bytes: u64,
        /// udmabuf's refusal, its limits named.
        why: String,
    },
    /// Refused otherwise, with why.
    Refused(String),
}

/// A dma-buf of `ranges` of the `length` bytes from `first`, memory the library mapped from files
/// or the host registered (module docs): the whole pages each range lies in, in their order, a
/// page two of them share given once, in one piece. Each range is an offset from `first` and a
/// length, in ascending order and apart; the pages are resolved through the backing table, so
/// `Err` where a byte of them has no file behind it, as well as udmabuf's refusal, its limits
/// named where they are what refused.
///
/// The caller keeps the `length` bytes from `first` mapped for the call.
pub fn dma_buf_of_host(
    first: NonNull<u8>,
    length: u64,
    ranges: &[(u64, u64)],
) -> Result<LentDmaBuf, LendRefusal> {
    let first = first.as_ptr().addr().to_u64();
    let (pages, offsets) = pages_of(first, length, vm::page_size(), ranges)
        .map_err(|why| LendRefusal::Refused(why.to_owned()))?;
    let size = pages.iter().map(|&(_, length)| length).sum();
    match dma_buf::of_ranges(&pages) {
        Ok(fd) => Ok(LentDmaBuf { fd, size, offsets }),
        Err(refusal) => Err(lend_refusal(refusal)),
    }
}

/// Dma-bufs of the whole pages of the `length` bytes from `first`, memory the library mapped from
/// files or the host registered, in their order, for a device that binds several dma-bufs behind
/// one buffer, as rt's `import_dma_bufs` does, where one dma-buf does not hold them
/// ([`dma_buf_of_host`]'s [`LendRefusal::TooLarge`]): each dma-buf with its length, the pages cut
/// where one dma-buf's runs or bytes end, at multiples of `granule` from the first, and the last
/// padded to a multiple of `granule` with zeroed memory of its own, which no other mapping shows
/// ([`super::dma_buf::of_pages`]). One dma-buf of the pages' own length where one holds them now,
/// unless `replay` gives the granule the runtime binds an import in that a later process makes
/// again at its GPU address: then one too is padded to it, and a multiple of it is where the
/// pages are cut.
/// Refused as [`dma_buf_of_host`] is: too large only where a granule of the pages is more runs or
/// bytes than one dma-buf holds.
///
/// The caller keeps the `length` bytes from `first` mapped for the call.
pub(crate) fn dma_bufs_of_host(
    first: NonNull<u8>,
    length: u64,
    granule: u64,
    replay: Option<u64>,
) -> Result<Vec<(OwnedFd, u64)>, LendRefusal> {
    let (start, end) = whole_pages(first, length);
    let chunks = dma_buf::of_pages(start, end - start, granule, replay).map_err(lend_refusal)?;
    let fds = chunks.into_iter().map(|chunk| {
        // Each chunk's file is its own, made for it: no other handle of it is held.
        let fd = std::sync::Arc::try_unwrap(chunk.file).or_else(|file| file.try_clone());
        let fd = fd.map_err(|e| LendRefusal::Refused(format!("a dma-buf not taken: {e}")))?;
        Ok((fd, chunk.length))
    });
    fds.collect()
}

/// One dma-buf of `members`, each the whole pages of a first byte and a length, memory the library
/// mapped from files or the host registered, in their order, each at a multiple of `granule`, with
/// its length ([`super::dma_buf::of_members`]). The caller keeps the members mapped for the call.
pub(crate) fn dma_buf_of_members(
    members: &[(u64, u64)],
    granule: u64,
) -> Result<(OwnedFd, u64), LendRefusal> {
    dma_buf::of_members(members, granule).map_err(lend_refusal)
}

/// The runs of file pages behind the `length` bytes from `first`, whole pages
/// ([`super::dma_buf::runs_behind`]).
pub(crate) fn runs_behind(first: u64, length: u64) -> Option<u64> {
    dma_buf::runs_behind(first, length)
}

/// udmabuf's `refusal` of a dma-buf of host memory, as a device outside the runtime is given it:
/// too large where its limits refused it, with them named.
fn lend_refusal(refusal: Refusal) -> LendRefusal {
    match refusal {
        refusal @ Refusal::Limit {
            pieces,
            bytes,
            limits,
            ..
        } => LendRefusal::TooLarge {
            pieces,
            bytes,
            most_pieces: limits.pieces,
            most_bytes: limits.bytes,
            why: refusal.to_string(),
        },
        refusal => LendRefusal::Refused(refusal.to_string()),
    }
}

/// Maps what of the `length` bytes from `first` lies in views through dma-bufs from its files
/// instead, for a device outside the runtime that pins a pointer's pages, as CUDA's registration
/// of host memory does (NVIDIA's `cuMemHostRegister`), which no driver does of a dma-buf's
/// mapping (`super::vm`'s module docs, "Imports of views"): a view one dma-buf holds is mapped
/// through it from the first on a device that takes it so. True where every page of them is
/// mapped from its file then; false where mapping them so would come within the headroom of the
/// views' budget, and they are left as they were. The caller keeps the bytes mapped for the call.
pub fn map_for_pointer(first: NonNull<u8>, length: u64) -> bool {
    let page = vm::page_size();
    let first = first.as_ptr().addr().to_u64();
    let start = first & !(page - 1);
    let end = first.saturating_add(length).next_multiple_of(page);
    vm::unfold(start, end).is_ok()
}

/// Whether a page of the `length` bytes from `first` lies in a view mapped through a dma-buf
/// (`super::vm`'s module docs, "Views through dma-bufs"): a `VM_PFNMAP` mapping, which no kernel
/// pin takes, so no driver imports its pointer, and the rt platform hands rt none
/// (`crate::rt_platform`'s `buffer::import_pages`). False where every page of them is mapped
/// otherwise: from its file, or with no file behind it.
pub(crate) fn through_dma_bufs(first: NonNull<u8>, length: u64) -> bool {
    let (start, end) = whole_pages(first, length);
    !crate::os::files::through_pieces(start, end).is_empty()
}

/// The pages of a range kept as they are mapped while it lives: no fold of the views maps them
/// through dma-bufs (`super::vm`'s module docs, "Folding back"), as for the pages of an import a
/// device may pin (`super::import`'s `Pinned`). The rt platform holds one for each import it
/// may hand rt by its pointer, from before it asks where the pages lie ([`through_dma_bufs`])
/// until rt frees the import, so no pointer it hands rt comes to lie in a dma-buf's mapping; a
/// device outside the runtime that pins a pointer's pages holds one from before
/// [`map_for_pointer`] until it lets go of them, as CUDA's registration of a guest buffer does.
#[derive(Debug)]
pub struct MappingsHeld {
    /// The record no fold maps through dma-bufs, until it drops.
    _pinned: super::import::Pinned,
}

/// The whole pages of the `length` bytes from `first`, held as they are mapped while the answer
/// lives ([`MappingsHeld`]).
pub fn hold_mappings(first: NonNull<u8>, length: u64) -> MappingsHeld {
    let (start, end) = whole_pages(first, length);
    MappingsHeld {
        _pinned: super::import::Pinned::of(start, end),
    }
}

/// Whether a live hold ([`hold_mappings`]) covers every whole page of the `length` bytes from
/// `first`, so that no fold of the views maps them through dma-bufs now.
pub fn mappings_held(first: NonNull<u8>, length: u64) -> bool {
    let (start, end) = whole_pages(first, length);
    (super::import::pinned().iter()).any(|held| held.start <= start && end <= held.end)
}

/// The first byte of the first host page the `length` bytes from `first` lie in, and the end of
/// the last.
fn whole_pages(first: NonNull<u8>, length: u64) -> (u64, u64) {
    let page = vm::page_size();
    let first = first.as_ptr().addr().to_u64();
    let start = first & !(page - 1);
    (start, first.saturating_add(length).next_multiple_of(page))
}

/// The pages of some ranges ([`pages_of`]): each run of them a first byte and a length, and where
/// each range's first byte lies in the runs laid end to end.
type RangesPages = (Vec<(u64, u64)>, Vec<u64>);

/// The whole pages of `ranges`, each an offset from `first` and a length, inside the `length`
/// bytes from `first`, in ascending order and apart: each run of pages a first byte and a length,
/// those that share or meet a page merged, and where each range's first byte lies in the runs
/// laid end to end. `Err` says why where the ranges are not so.
fn pages_of(
    first: u64,
    length: u64,
    page: u64,
    ranges: &[(u64, u64)],
) -> Result<RangesPages, &'static str> {
    // Each run of pages as its first byte and its end.
    let mut pages: Vec<(u64, u64)> = Vec::new();
    let mut offsets = Vec::with_capacity(ranges.len());
    // The bytes of the runs before the last.
    let mut before = 0;
    let mut after = 0;
    for &(at, bytes) in ranges {
        let end = at.checked_add(bytes).ok_or("a range past the lent bytes")?;
        if bytes == 0 {
            return Err("an empty range");
        }
        if at < after {
            return Err("ranges out of order or overlapping");
        }
        if end > length {
            return Err("a range past the lent bytes");
        }
        after = end;
        // Inside the lent bytes, whose pages are mapped: neither overflows.
        let (from, to) = (first + at, first + end);
        let (start, stop) = (from - from % page, to.next_multiple_of(page));
        match pages.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(stop),
            _ => {
                before += pages.last().map_or(0, |&(start, stop)| stop - start);
                pages.push((start, stop));
            }
        }
        let run = pages.last().map_or(start, |&(start, _)| start);
        offsets.push(before + (from - run));
    }
    let pages = pages.into_iter().map(|(start, stop)| (start, stop - start));
    Ok((pages.collect(), offsets))
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd as _;

    use crate::core::host::HostPtr;
    use crate::core::num::ToUsize as _;
    use crate::core::platform::os::vm::HostVm as _;

    use super::super::vm::{LinuxVm, allocate_aliasable};
    use super::*;

    /// `count` fresh pages a view can be made of, each byte its page's index, and the runs of
    /// them a guest's surface names, last first, so that its view is of pages out of order.
    fn scattered_pages(count: u64) -> (u64, Vec<(HostPtr, u64)>) {
        let page = vm::page_size();
        let at = allocate_aliasable(count * page).unwrap().addr().to_u64();
        for i in 0..count {
            // SAFETY: the pages were just mapped, readable and writable.
            unsafe {
                std::ptr::write_bytes(
                    std::ptr::with_exposed_provenance_mut::<u8>((at + i * page).to_usize()),
                    u8::try_from(i).unwrap(),
                    page.to_usize(),
                );
            }
        }
        let runs = (0..count)
            .rev()
            .map(|i| (HostPtr::from_addr((at + i * page).to_usize()), page))
            .collect();
        (at, runs)
    }

    /// A view of `runs`' pages in their order, made as the device's views of a guest's pages are
    /// (`remap_runs_shared_overwrite`): its first byte, freed with [`free`].
    fn view_of(runs: &[(HostPtr, u64)]) -> u64 {
        let vm = LinuxVm::new();
        let length = runs.iter().map(|&(_, length)| length).sum();
        let at = vm.allocate_anywhere(length).unwrap();
        assert!(vm.remap_runs_shared_overwrite(at, runs).is_ok());
        at.addr().to_u64()
    }

    fn read(at: u64) -> u8 {
        // SAFETY: the tests' mapped memory.
        unsafe { std::ptr::with_exposed_provenance::<u8>(at.to_usize()).read_volatile() }
    }

    fn free(at: u64, length: u64) {
        let vm = LinuxVm::new();
        let at = crate::core::host::HostPtr::from_addr(at.to_usize());
        assert!(vm.deallocate(at, length).is_success());
    }

    /// A shared mapping of the whole dma-buf, `f` given its bytes, unmapped after.
    fn through<T>(made: &LentDmaBuf, f: impl FnOnce(&mut [u8]) -> T) -> T {
        let length = made.size.to_usize();
        // SAFETY: a fresh shared mapping of the dma-buf, unmapped below.
        unsafe {
            let at = libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                made.fd.as_raw_fd(),
                0,
            );
            assert_ne!(at, libc::MAP_FAILED);
            let r = f(std::slice::from_raw_parts_mut(at.cast::<u8>(), length));
            libc::munmap(at, length);
            r
        }
    }

    /// A dma-buf of ranges of a view of a guest's pages holds the pages each lies in, in order, a
    /// page two share once, and says where each range starts in it: a write there reaches the
    /// guest's page the view shows at that range
    #[test]
    fn a_dma_buf_of_ranges_holds_their_pages_in_order() {
        let page = vm::page_size();
        let (at, runs) = scattered_pages(4);
        let first = view_of(&runs);
        let base = first + 0x40;
        let lent =
            NonNull::new(std::ptr::with_exposed_provenance_mut::<u8>(base.to_usize())).unwrap();
        // From 0x40 into the view's first page: a range in its first page, one in its third, and
        // one starting in that third page's last bytes and ending in the fourth.
        let wanted = [
            (0x100, 0x200),
            (2 * page, 0x100),
            (3 * page - 0x40 - 0x40, 0x100),
        ];
        match dma_buf_of_host(lent, 4 * page - 0x40, &wanted) {
            Ok(made) => {
                assert_eq!(made.size, 3 * page);
                assert_eq!(made.offsets, [0x140, page + 0x40, 2 * page - 0x40]);
                let seen = through(&made, |bytes| {
                    bytes[(page + 0x40).to_usize()] = 0x5a;
                    [0, page, 2 * page].map(|at| bytes[at.to_usize()])
                });
                // The view's pages 0, 2 and 3, each its file page's index: 3, 1 and 0.
                assert_eq!(seen, [3, 1, 0]);
                assert_eq!(read(first + 2 * page + 0x40), 0x5a, "the view");
                assert_eq!(read(at + page + 0x40), 0x5a, "the guest's page");
            }
            Err(why) => eprintln!("no dma-buf here, the rest checked: {why:?}"),
        }
        free(first, 4 * page);
        free(at, 4 * page);
    }

    /// A dma-buf of a view the library mapped holds the pages the view shows there; memory no
    /// file is behind is refused
    #[test]
    fn a_dma_buf_of_host_memory_holds_the_pages_its_mapping_shows() {
        let page = vm::page_size();
        let (at, runs) = scattered_pages(3);
        let view = view_of(&runs);
        let first =
            NonNull::new(std::ptr::with_exposed_provenance_mut::<u8>(view.to_usize())).unwrap();
        match dma_buf_of_host(first, 3 * page, &[(page + 0x80, 0x100)]) {
            Ok(made) => {
                assert_eq!((made.size, &made.offsets[..]), (page, &[0x80][..]));
                // The view's page 1 shows file page 1, its pages being the guest's last first.
                assert_eq!(through(&made, |bytes| bytes[0]), 1);
            }
            Err(why) => eprintln!("no dma-buf here, the rest checked: {why:?}"),
        }
        // SAFETY: a fresh private anonymous mapping, unmapped below.
        let anonymous = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                page.to_usize(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(anonymous, libc::MAP_FAILED);
        let plain = NonNull::new(anonymous.cast::<u8>()).unwrap();
        let refused = dma_buf_of_host(plain, page, &[(0, page)]);
        assert!(
            matches!(refused, Err(LendRefusal::Refused(_))),
            "{refused:?}"
        );
        // SAFETY: the mapping made above, which nothing holds.
        unsafe { libc::munmap(anonymous, page.to_usize()) };
        free(view, 3 * page);
        free(at, 3 * page);
    }

    /// A view of a guest's pages lies in a dma-buf's mapping where the library maps views so
    /// (udmabuf the process's), all of it or a byte of it; the pages' own mapping from their file
    /// and memory no file is behind never do, nor does the view once mapped from its files for a
    /// pointer ([`map_for_pointer`]), which then shows the same pages
    #[test]
    fn views_through_dma_bufs_are_told_from_pages_a_pin_takes() {
        // As a process starts, whatever the tests before it in the process set.
        let _fresh = super::super::import::FreshImports::hold();
        let page = vm::page_size();
        let ptr = |at: u64| {
            NonNull::new(std::ptr::with_exposed_provenance_mut::<u8>(at.to_usize())).unwrap()
        };
        let (at, runs) = scattered_pages(3);
        let view = view_of(&runs);
        let through = super::super::import::views_through_dma_bufs();
        assert_eq!(through_dma_bufs(ptr(view), 3 * page), through);
        assert_eq!(through_dma_bufs(ptr(view + page + 0x10), 1), through);
        assert!(
            !through_dma_bufs(ptr(at), 3 * page),
            "the pages' own mapping"
        );
        // SAFETY: a fresh private anonymous mapping, unmapped below.
        let anonymous = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                page.to_usize(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(anonymous, libc::MAP_FAILED);
        let plain = NonNull::new(anonymous.cast::<u8>()).unwrap();
        assert!(!through_dma_bufs(plain, page), "memory no file is behind");
        // SAFETY: the mapping made above, which nothing holds.
        unsafe { libc::munmap(anonymous, page.to_usize()) };
        if through {
            assert!(map_for_pointer(ptr(view), 3 * page));
            assert!(
                !through_dma_bufs(ptr(view), 3 * page),
                "mapped from its files"
            );
            // The view's pages are the file's last first, each byte its page's index.
            assert_eq!([0, page, 2 * page].map(|i| read(view + i)), [2, 1, 0]);
        } else {
            eprintln!("views are mapped from their files here: the dma-bufs' side unchecked");
        }
        free(view, 3 * page);
        free(at, 3 * page);
    }

    /// A view mapped from its files for a pointer stays so through a fold of the views while its
    /// pages are held ([`hold_mappings`]), and is folded back into a dma-buf's mapping once they
    /// are not, showing the same pages, where views are mapped through dma-bufs here
    #[test]
    fn held_pages_stay_mapped_from_their_files_through_a_fold() {
        // As a process starts, whatever the tests before it in the process set.
        let _fresh = super::super::import::FreshImports::hold();
        let page = vm::page_size();
        if !super::super::import::views_through_dma_bufs() {
            eprintln!("views are mapped from their files here: unchecked");
            return;
        }
        let (at, runs) = scattered_pages(5);
        let view = view_of(&runs);
        let first =
            NonNull::new(std::ptr::with_exposed_provenance_mut::<u8>(view.to_usize())).unwrap();
        assert!(through_dma_bufs(first, 5 * page));
        let held = hold_mappings(first, 5 * page);
        assert!(map_for_pointer(first, 5 * page));
        vm::fold_idle();
        assert!(!through_dma_bufs(first, 5 * page), "held");
        drop(held);
        vm::fold_idle();
        assert!(through_dma_bufs(first, 5 * page), "folded once let go");
        assert_eq!([0, 4].map(|i| read(view + i * page)), [4, 0]);
        free(view, 5 * page);
        free(at, 5 * page);
    }

    /// The pages of ranges: merged where two share or meet a page, each range's offset in the
    /// runs end to end; ranges out of order, overlapping, empty or past the bytes refused
    #[test]
    fn ranges_take_their_whole_pages_once() {
        let page = 0x1000;
        let first = 0x10_0040;
        // One range: its pages, its offset into the first.
        assert_eq!(
            pages_of(first, 0x8000, page, &[(0, 0x10)]),
            Ok((vec![(0x10_0000, page)], vec![0x40]))
        );
        // Two in one page, one meeting the page after, one apart.
        assert_eq!(
            pages_of(
                first,
                0x8000,
                page,
                &[(0, 0x10), (0x100, 0x10), (0xfc0, 0x10), (0x4000, 0x20)]
            ),
            Ok((
                vec![(0x10_0000, 2 * page), (0x10_4000, page)],
                vec![0x40, 0x140, 0x1000, 2 * page + 0x40]
            ))
        );
        for bad in [
            &[(0x100, 0x10), (0, 0x10)][..],
            &[(0, 0x20), (0x10, 0x10)],
            &[(0, 0)],
            &[(0x7ff0, 0x20)],
            &[(u64::MAX, 2)],
        ] {
            assert!(pages_of(first, 0x8000, page, bad).is_err(), "{bad:?}");
        }
    }
}
