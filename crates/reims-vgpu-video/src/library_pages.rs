//! The code of the driver's libraries, read ahead of a decode.
//!
//! The pages of a library's code and read-only data are the file's: a host short of memory, or
//! one whose pages were not used for a while, takes them back, and the next call into the library
//! reads them from the disk again, a few at a time, each read waited for.
//!
//! `loading` keeps which objects a driver's load brought into the process: whatever their
//! names, as VA-API's driver is the host's choice and loads libraries of its own.
//! [`remember_used`] keeps which parts of their files the process has in use, once the video
//! opened and after each session that landed a picture, and [`read_ahead`] asks the kernel for
//! those at once, as a guest asks what the host decodes or opens a session. It asks on a thread
//! of its own that nothing waits for, and by the files (`POSIX_FADV_WILLNEED`), not by the
//! process's addresses, so a library unloaded since costs a read at the most. The pages stay the
//! file's: nothing is copied or locked, and the host may take them back.
//!
//! What is in use is read from the process's own page map (`/proc/self/pagemap`): `mincore`
//! answers that every page of a file the caller neither owns nor may write is in memory. Where
//! the map cannot be read nothing is kept, and nothing is read ahead.
//!
//! **Measured** (2026-12-26, the first picture of a 4K HEVC Main 10 stream, the pages of the
//! driver's libraries dropped before each, medians): on Intel's iHD with a quiet disk 47 ms, and
//! 21 ms with the pages asked for as the decode began; on an RTX 5080 Laptop GPU with a busy disk
//! 124 ms, 80 ms with them asked for as the decode began and 58 ms where the ask came 100 ms
//! before it. The ask took the thread that made it 0.1 ms, and what is in use 0.5 ms to keep. A
//! guest's session begins some 5 ms before its first decode (`docs/video/bugs.md`, B92).
//!
//! The libraries are not asked for whole: Mesa's are some 210 MiB with their compiler, of which a
//! decode uses about 10, and the reads of the rest would hold up those it waits for.

use std::sync::Arc;

use crate::core::runtime::Runtime;

/// Runs `load`, which loads a driver's libraries, and keeps which objects it brought into the
/// process, for [`remember_used`]; on Windows it runs `load` alone.
#[cfg(any(target_os = "linux", windows))]
pub(crate) fn loading<T>(load: impl FnOnce() -> T) -> T {
    #[cfg(target_os = "linux")]
    return linux::loading(load);
    #[cfg(windows)]
    load()
}

/// Keeps which pages of the drivers' libraries the process has in use now, for [`read_ahead`],
/// in place of those it kept before: called after a decode. It does nothing on another host than
/// Linux.
pub fn remember_used() {
    #[cfg(target_os = "linux")]
    linux::remember_used();
}

/// Has the kernel read in the pages [`remember_used`] kept that the host took back, on a thread
/// of `runtime`'s, and returns without waiting (module doc). Pages in memory are not read again.
/// It does nothing on another host than Linux.
pub fn read_ahead(runtime: &Arc<dyn Runtime>) {
    #[cfg(target_os = "linux")]
    linux::read_ahead(runtime);
    #[cfg(not(target_os = "linux"))]
    let _ = runtime;
}

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{CStr, OsStr, c_int, c_void};
    use std::fs::File;
    use std::ops::Range;
    use std::os::fd::AsRawFd as _;
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::FileExt as _;
    use std::path::PathBuf;
    use std::sync::Arc;

    use crate::core::runtime::Runtime;
    use crate::core::sync::Mutex;

    /// The name of the thread that asks for the pages (ours).
    const THREAD_NAME: &str = "reims-vgpu-video.read-ahead";

    /// The most of a file one ask is for: the kernel reads no more of an ask's range than the
    /// disk's read-ahead, 128 KiB unless the host set another.
    const ASK: usize = 128 << 10;

    /// The longest run of pages not in use that is asked for with those on its two sides.
    const GAP: usize = 64 << 10;

    /// A segment of a loaded object that is never written, its code or read-only data.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) struct Segment {
        /// Where it is mapped, from a page's start.
        pub(super) address: usize,
        /// Its length in bytes.
        pub(super) length: usize,
        /// Where [`Self::address`] is in the object's file.
        pub(super) offset: usize,
    }

    /// An object the process has loaded.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) struct Object {
        /// Where its program headers are, which no two loaded objects share.
        headers: usize,
        /// Its file, as the loader found it.
        pub(super) file: PathBuf,
        pub(super) segments: Vec<Segment>,
    }

    /// The program headers' addresses of the objects the drivers' loads brought in.
    static DRIVERS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    /// The parts of the drivers' files in use as [`remember_used`] last found them.
    pub(super) static USED: Mutex<Vec<(PathBuf, Vec<Range<usize>>)>> = Mutex::new(Vec::new());

    pub(super) fn loading<T>(load: impl FnOnce() -> T) -> T {
        let before = objects();
        let loaded = load();
        // One another thread loads meanwhile is kept too, and costs a read of what it uses.
        let new = objects().into_iter().filter(|o| !before.contains(o));
        let mut drivers = DRIVERS.lock();
        for object in new {
            if !drivers.contains(&object.headers) {
                drivers.push(object.headers);
            }
        }
        loaded
    }

    pub(super) fn remember_used() {
        let drivers = DRIVERS.lock().clone();
        let map = match File::open("/proc/self/pagemap") {
            Ok(map) => map,
            Err(error) => {
                log::info!(
                    "hardware video: the driver's code is not read ahead of a decode: no page \
                     map: {error}"
                );
                return;
            }
        };
        let used: Vec<_> = (objects().into_iter())
            .filter(|o| drivers.contains(&o.headers))
            .map(|o| {
                let parts = o.segments.iter().flat_map(|segment| used_of(&map, segment));
                (o.file, parts.collect::<Vec<_>>())
            })
            .filter(|(_, parts)| !parts.is_empty())
            .collect();
        if !used.is_empty() {
            *USED.lock() = used;
        }
    }

    pub(super) fn read_ahead(runtime: &Arc<dyn Runtime>) {
        if USED.lock().is_empty() {
            return;
        }
        let asked = runtime.spawn(
            THREAD_NAME,
            Box::new(|| {
                let used = USED.lock().clone();
                for (file, parts) in used {
                    // One that went is not read, as a package's update replaces it.
                    if let Ok(file) = File::open(file) {
                        parts.into_iter().for_each(|part| ask(&file, part));
                    }
                }
            }),
        );
        if let Err(error) = asked {
            log::debug!("hardware video: the driver's code is not read ahead: {error}");
        }
    }

    /// Asks the kernel to read `part` of `file` into memory, without waiting for it.
    fn ask(file: &File, part: Range<usize>) {
        for at in part.clone().step_by(ASK) {
            let length = ASK.min(part.end - at);
            if let (Ok(at), Ok(length)) = (at.try_into(), length.try_into()) {
                // SAFETY: an advice on an open file, which touches no memory of the process.
                unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), at, length, libc::POSIX_FADV_WILLNEED)
                };
            }
        }
    }

    /// The parts of its file that hold the pages of `segment` this process has mapped, by `map`,
    /// its page map (the kernel's `pagemap.rst`: 64 bits a page, the top one set for a page in
    /// memory, bit 61 for one of a file). A page that is the process's own, as one its host keeps
    /// in memory, is not of the file any more, and no read of the file brings it. None where the
    /// map does not read.
    fn used_of(map: &File, segment: &Segment) -> Vec<Range<usize>> {
        const ENTRY: usize = size_of::<u64>();
        const IN_MEMORY_OF_THE_FILE: u64 = 1 << 63 | 1 << 61;
        let page = page_size();
        let mut entries = vec![0_u8; segment.length.div_ceil(page) * ENTRY];
        let place = u64::try_from(segment.address / page * ENTRY).unwrap_or(u64::MAX);
        if map.read_exact_at(&mut entries, place).is_err() {
            return Vec::new();
        }
        let in_use = (entries.as_chunks::<ENTRY>().0.iter())
            .map(|entry| !u64::from_ne_bytes(*entry) & IN_MEMORY_OF_THE_FILE == 0);
        (runs(in_use, page).into_iter())
            .map(|run| segment.offset + run.start..segment.offset + run.end)
            .collect()
    }

    /// The runs of pages of `page` bytes that are `in_use`, by their offset, each with the gaps
    /// of at most [`GAP`] in it.
    pub(super) fn runs(in_use: impl Iterator<Item = bool>, page: usize) -> Vec<Range<usize>> {
        let mut runs: Vec<Range<usize>> = Vec::new();
        for (i, _) in in_use.enumerate().filter(|(_, used)| *used) {
            let at = i * page;
            match runs.last_mut() {
                Some(run) if at - run.end <= GAP => run.end = at + page,
                _ => runs.push(at..at + page),
            }
        }
        runs
    }

    /// The objects loaded in the process now.
    pub(super) fn objects() -> Vec<Object> {
        /// Adds the object `info` describes to the `Vec<Object>` at `all`.
        unsafe extern "C" fn add(
            info: *mut libc::dl_phdr_info,
            _: usize,
            all: *mut c_void,
        ) -> c_int {
            // SAFETY: dl_iterate_phdr hands a valid description for the call, and `all` is the
            // vector below, which nothing else touches meanwhile.
            let (info, all) = unsafe { (&*info, &mut *all.cast::<Vec<Object>>()) };
            if info.dlpi_phdr.is_null() || info.dlpi_name.is_null() {
                return 0;
            }
            // SAFETY: the object's program headers, of the count beside them, and its name,
            // NUL-terminated: both there while it is loaded, and the loader's lock keeps it
            // loaded for the call.
            let (headers, name) = unsafe {
                (
                    std::slice::from_raw_parts(info.dlpi_phdr, usize::from(info.dlpi_phnum)),
                    CStr::from_ptr(info.dlpi_name),
                )
            };
            all.push(Object {
                headers: info.dlpi_phdr.expose_provenance(),
                file: OsStr::from_bytes(name.to_bytes()).into(),
                segments: (headers.iter())
                    .filter_map(|header| segment(info.dlpi_addr, header))
                    .collect(),
            });
            0
        }
        let mut all: Vec<Object> = Vec::new();
        // SAFETY: `add` takes the pointer as the vector it is, and dl_iterate_phdr keeps neither.
        unsafe { libc::dl_iterate_phdr(Some(add), (&raw mut all).cast()) };
        all
    }

    /// The segment of `header`, of an object whose addresses are from `base`, where it is loaded
    /// and never written.
    fn segment(base: libc::Elf64_Addr, header: &libc::Elf64_Phdr) -> Option<Segment> {
        if header.p_type != libc::PT_LOAD || header.p_flags & libc::PF_W != 0 {
            return None;
        }
        let from = usize::try_from(base.wrapping_add(header.p_vaddr)).ok()?;
        // Its place in its page is the same in the file.
        let within = from % page_size();
        Some(Segment {
            address: from - within,
            length: usize::try_from(header.p_filesz).ok()? + within,
            offset: usize::try_from(header.p_offset).ok()?.checked_sub(within)?,
        })
    }

    /// The size of a page.
    pub(super) fn page_size() -> usize {
        // SAFETY: a query of a constant of the system's.
        usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096)
    }
}

/// A driver library whose pages the host takes back, for the tests of what reads them ahead, here
/// and in the crate's host.
#[cfg(all(target_os = "linux", any(test, feature = "testkit")))]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::missing_panics_doc,
    reason = "a test's helper, whose failure is the test's"
)]
pub mod testkit {
    use std::ffi::{CStr, CString, c_void};
    use std::fs::File;
    use std::ops::Range;
    use std::os::fd::AsRawFd as _;
    use std::path::PathBuf;
    use std::ptr::with_exposed_provenance_mut;
    use std::time::Duration;

    use super::linux::{Segment, USED, objects, page_size};
    use crate::dl::{Library, Search};

    /// A copy of a small library every process here has, loaded as a driver's is, its every page
    /// in use.
    #[allow(
        missing_debug_implementations,
        reason = "a test's, which prints its counts"
    )]
    pub struct DriverLibrary {
        path: PathBuf,
        segments: Vec<Segment>,
    }

    impl DriverLibrary {
        /// Copies the library beside the test's program, on a disk rather than in a `/tmp` that
        /// is memory, loads it and reads each of its pages.
        ///
        /// # Panics
        ///
        /// Where one of these fails.
        pub fn loaded() -> Self {
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
            let from = (maps.lines())
                .filter_map(|line| line.split_whitespace().nth(5))
                .find(|file| file.contains("libgcc_s"))
                .expect("the program's unwinder");
            let program = std::env::current_exe().unwrap();
            static COPIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let copy = COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = program.with_file_name(format!(
                "rvg-driver-library-{}-{copy}.so",
                std::process::id()
            ));
            std::fs::copy(from, &path).unwrap();
            let before = objects();
            let name: &'static CStr = Box::leak(
                CString::new(path.to_str().unwrap())
                    .unwrap()
                    .into_boxed_c_str(),
            );
            Library::open(name, Search::Path).unwrap();
            let segments = (objects().into_iter())
                .find(|o| !before.contains(o))
                .expect("the copy is loaded")
                .segments;
            let library = Self { path, segments };
            for &Segment {
                address, length, ..
            } in &library.segments
            {
                for at in (0..length).step_by(page_size()) {
                    let byte = std::ptr::with_exposed_provenance::<u8>(address + at);
                    // SAFETY: a byte of a loaded library's read-only segment.
                    std::hint::black_box(unsafe { byte.read_volatile() });
                }
            }
            library
        }

        /// Takes its pages out of the process and out of memory, as a host short of it does.
        ///
        /// # Panics
        ///
        /// Where most of them stay.
        pub fn take_back(&self) {
            for &Segment {
                address, length, ..
            } in &self.segments
            {
                // SAFETY: the segments are a loaded library's, which are never written:
                // the next use of a dropped one reads it from the file again.
                let dropped = unsafe {
                    libc::madvise(
                        with_exposed_provenance_mut(address),
                        length,
                        libc::MADV_DONTNEED,
                    )
                };
                assert_eq!(dropped, 0, "{}", std::io::Error::last_os_error());
            }
            let file = File::open(&self.path).unwrap();
            // Pages not yet on the disk are not dropped.
            file.sync_all().unwrap();
            // SAFETY: an open file, whose cached pages the call drops.
            let dropped =
                unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            assert_eq!(dropped, 0);
            let (held, all) = self.held();
            assert!(held * 2 < all, "{held} of {all} pages stay in memory");
        }

        /// Makes each of its pages the process's own, with the same bytes, as a host does that
        /// keeps them in memory.
        ///
        /// # Panics
        ///
        /// Where the kernel refuses that.
        pub fn becomes_the_processs(&self) {
            for &Segment {
                address, length, ..
            } in &self.segments
            {
                let all = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
                // SAFETY: the segment's pages, which nothing but the tests uses.
                let writable =
                    unsafe { libc::mprotect(with_exposed_provenance_mut(address), length, all) };
                assert_eq!(writable, 0, "{}", std::io::Error::last_os_error());
                for at in (address..address + length).step_by(page_size()) {
                    let byte = with_exposed_provenance_mut::<u8>(at);
                    // SAFETY: a byte of a page that is writable now.
                    unsafe { byte.write_volatile(byte.read_volatile()) };
                }
            }
        }

        /// How many of its pages are in memory, and how many it has.
        fn held(&self) -> (usize, usize) {
            let (mut held, mut all) = (0, 0);
            for &Segment {
                address, length, ..
            } in &self.segments
            {
                let mut pages = vec![0_u8; length.div_ceil(page_size())];
                let at: *mut c_void = with_exposed_provenance_mut(address);
                // SAFETY: a mapped range, and a byte for each of its pages.
                let asked = unsafe { libc::mincore(at, length, pages.as_mut_ptr()) };
                assert_eq!(asked, 0, "{}", std::io::Error::last_os_error());
                held += pages.iter().filter(|page| **page & 1 != 0).count();
                all += pages.len();
            }
            (held, all)
        }

        /// Whether all of it is kept as in use ([`super::remember_used`]).
        pub fn is_kept(&self) -> bool {
            let kept = USED.lock();
            let parts = kept.iter().filter(|(file, _)| *file == self.path);
            let parts: Vec<_> = parts.flat_map(|(_, parts)| parts).collect();
            let has = |part: &Range<usize>, s: &Segment| {
                part.start <= s.offset && s.offset + s.length <= part.end
            };
            (self.segments.iter()).all(|s| parts.iter().any(|part| has(part, s)))
        }

        /// Whether all its pages come into memory within ten seconds, none of them used.
        fn comes_in(&self) -> bool {
            let all_in = (0..1000).any(|_| {
                std::thread::sleep(Duration::from_millis(10));
                let (held, all) = self.held();
                held == all
            });
            if !all_in {
                let ((held, all), kept) = (self.held(), self.is_kept());
                println!("{held} of {all} pages came in, all kept as in use: {kept}");
            }
            all_in
        }

        /// Whether `ask` has the pages of a library read in that were in use and that the host took
        /// back. `ask` is given the library with its pages in use, calls [`Self::take_back`] and
        /// then has them read.
        ///
        /// The kernel takes such a read as an advice: one short of memory leaves out pages of it,
        /// and may have taken some back before they were kept as in use. So up to three libraries
        /// are asked for, one after another, and one that comes in whole is enough.
        pub fn is_read_in(mut ask: impl FnMut(&Self)) -> bool {
            (0..3).any(|_| {
                let library = Self::loaded();
                ask(&library);
                library.comes_in()
            })
        }
    }

    impl Drop for DriverLibrary {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::core::runtime::StdRuntime;

    /// The pages of a driver's library that were in use, and that the host took back, are read in
    /// by one call, which uses none of them.
    #[test]
    fn a_driver_library_s_used_pages_the_host_took_back_are_read_in() {
        assert!(testkit::DriverLibrary::is_read_in(|library| {
            remember_used();
            library.take_back();
            read_ahead(&StdRuntime::shared());
        }));
    }

    /// Pages of a driver's library that are the process's own are not read ahead: the file has
    /// nothing for them.
    #[test]
    fn a_driver_library_s_pages_of_the_process_s_own_are_not_read_ahead() {
        let [of_the_file, own] = std::array::from_fn(|_| testkit::DriverLibrary::loaded());
        own.becomes_the_processs();
        remember_used();
        assert!(of_the_file.is_kept() && !own.is_kept());
    }

    /// The pages asked for are those in use, with the short gaps between them and no long one.
    #[test]
    fn the_pages_asked_for_are_those_in_use() {
        let page = 4096;
        let used = [2..4, 20..21, 38..40];
        let in_use = (0..100).map(|i| used.iter().any(|r| r.contains(&i)));
        // Pages 4 to 19 are 64 KiB; 21 to 37 are 68.
        assert_eq!(
            linux::runs(in_use, page),
            [2 * page..21 * page, 38 * page..40 * page]
        );
    }
}
