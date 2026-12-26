//! The program's code and constants in memory of the process's own, in place of pages of its file
//! ([`keep_code_in_memory`]).
//!
//! **Why.** Linux drops pages of files while memory is free: it frees them to make 2 MiB blocks
//! for whoever asks for one, another program's huge pages among them. A page of the program's code
//! goes with them, and the thread that next runs it waits for the disk. Where another program
//! keeps the disk busy, that wait is long, and the guest waits with the thread. **Measured** on a
//! Radeon 780M beside builds and image copies, with 15 GiB free, over two plays of a game: 55 of
//! its frames took 100 ms or more, 16.1 s in all, and for 6.1 s of that a thread of QEMU stood in
//! a page fault outside any system call. For 5.0 s of the 6.1 s the thread ran the program's own
//! code, and the rest the GPU driver's. In one play the file's pages in memory fell from 36 MiB
//! to 7. On a machine with another card and an idle disk, 12 such plays had no frame past 211 ms.
//!
//! Pages of the process's own (anonymous) are never dropped. A system with swap may write them
//! there, as it may the rest of the process.
//!
//! **How.** A thread copies each segment of the program that is never written, but the one that
//! starts with the ELF header, gives the copy the segment's protection, and puts it in the
//! segment's place with one `mremap`. The kernel replaces the one with the other under the lock of
//! the process's address space, so no thread finds the place empty: one that runs into it
//! meanwhile, the copying thread among them, waits in its fault and goes on with the same bytes.
//! The segment with the header stays the file's, so a backtrace finds the file and its symbols as
//! before; `perf` gives the copied code no names. On arm64 the kernel makes a page's instructions
//! coherent as the page becomes executable, at the `mprotect`, and the move keeps the page (read in
//! its source; not run on an arm64 Linux host).
//!
//! **When.** The process's first graphics device on its own platform starts the thread, so a
//! process that makes none, a test's among them, copies nothing.
//!
//! **Costs.** The segments' bytes for each VM (42 MiB in a release QEMU), where the file's pages
//! would be shared, and one read of them from the disk as the device is made, on the thread.
//!
//! Where the system refuses a step (SELinux's `execmem`, a kernel that lets no memory become code,
//! no memory), before anything is replaced, the segment stays the file's and no further one is
//! tried.

use std::ffi::c_void;
use std::io::{Error, Result};
use std::ops::Range;

use crate::core::platform::os::Clock as _;

use super::clock::LinuxClock;
use super::threads::try_spawn_thread;
use super::vm::page_size;

/// The copying thread's stack: it copies and logs a line.
const STACK: usize = 256 * 1024;

/// A segment of the program that is never written: its whole pages, and their protection.
type Segment = (Range<usize>, libc::c_int);

/// Puts the program's code and constants in memory of the process's own, on a thread of its own,
/// once in the process (the module docs).
pub fn keep_code_in_memory() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let body = || {
            super::hints::drop_inherited_floor();
            let clock = LinuxClock::new();
            let started = clock.now_mono();
            match copy_segments() {
                Ok(bytes) => log::info!(
                    "{} KiB of the program's code and constants are in memory of the process's \
                     own, in {} ms",
                    bytes / 1024,
                    clock
                        .now_mono()
                        .saturating_duration_since(started)
                        .as_millis()
                ),
                Err(error) => log::info!("the program's code stays pages of its file: {error}"),
            }
        };
        if let Err(error) = try_spawn_thread("reims-vgpu.code", STACK, Box::new(body)) {
            log::warn!("the program's code stays pages of its file, for want of a thread: {error}");
        }
    });
}

/// Copies each segment and puts the copy in its place, up to the first the system refuses; their
/// bytes.
fn copy_segments() -> Result<usize> {
    let mut segments: Vec<Segment> = Vec::new();
    // SAFETY: `find` takes each object's entry as the call gives it, and `segments` outlives it.
    unsafe { libc::dl_iterate_phdr(Some(find), (&raw mut segments).cast()) };
    for segment in &segments {
        copy(segment)?;
    }
    Ok(segments.iter().map(|(pages, _)| pages.len()).sum())
}

/// `dl_iterate_phdr`'s callback: fills the `Vec<Segment>` at `found` from the object that holds
/// this function, the program or a library, and ends the walk there.
unsafe extern "C" fn find(
    object: *mut libc::dl_phdr_info,
    _size: libc::size_t,
    found: *mut c_void,
) -> libc::c_int {
    // SAFETY: the loader gives a whole entry, whose headers stay while the object is loaded, and
    // `copy_segments` gave `found`.
    let (object, headers, found) = unsafe {
        let object = &*object;
        let headers = std::slice::from_raw_parts(object.dlpi_phdr, object.dlpi_phnum.into());
        (object, headers, &mut *found.cast::<Vec<Segment>>())
    };
    let page = page_size() as usize;
    let pages = |header: &libc::Elf64_Phdr| {
        let start = (object.dlpi_addr + header.p_vaddr) as usize;
        start & !(page - 1)..(start + header.p_memsz as usize).next_multiple_of(page)
    };
    let loaded = || headers.iter().filter(|h| h.p_type == libc::PT_LOAD);
    if !loaded().any(|h| pages(h).contains(&(find as *const () as usize))) {
        return 0;
    }
    let kept = |h: &&libc::Elf64_Phdr| h.p_flags & libc::PF_W == 0 && h.p_offset != 0;
    found.extend(loaded().filter(kept).map(|h| {
        let runs = h.p_flags & libc::PF_X != 0;
        (
            pages(h),
            libc::PROT_READ | if runs { libc::PROT_EXEC } else { 0 },
        )
    }));
    1
}

/// Puts a copy of `segment`, in memory of the process's own, in its place.
fn copy((pages, protection): &Segment) -> Result<()> {
    let (bytes, place) = (
        pages.len(),
        std::ptr::with_exposed_provenance_mut::<c_void>(pages.start),
    );
    // SAFETY: the segment's pages are mapped readable and never written, and `copy` is a new
    // mapping of as many bytes that nothing else names. The move replaces the segment with the
    // same bytes under the same protection (the module docs, "How").
    unsafe {
        let (mode, kind) = (
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
        );
        let copy = libc::mmap(std::ptr::null_mut(), bytes, mode, kind, -1, 0);
        if copy == libc::MAP_FAILED {
            return Err(Error::last_os_error());
        }
        std::ptr::copy_nonoverlapping(place.cast::<u8>(), copy.cast(), bytes);
        let there = libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED;
        if libc::mprotect(copy, bytes, *protection) != 0
            || libc::mremap(copy, bytes, bytes, there, place) == libc::MAP_FAILED
        {
            let error = Error::last_os_error();
            libc::munmap(copy, bytes);
            return Err(error);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    /// The protection and the file `/proc/self/maps` lists for the mapping that holds `at`.
    fn mapping_of(at: usize) -> (String, Option<String>) {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let of = |line: &str| {
            let mut fields = line.split_ascii_whitespace();
            let (first, end) = fields.next()?.split_once('-')?;
            let hex = |field| usize::from_str_radix(field, 16).unwrap();
            let protection = fields.next()?.to_owned();
            (hex(first)..hex(end))
                .contains(&at)
                .then(|| (protection, fields.nth(3).map(str::to_owned)))
        };
        maps.lines().find_map(of).unwrap()
    }

    /// In a child's environment: the test does its part there.
    const CHILD: &str = "REIMS_VGPU_TEST_CODE_CHILD";

    /// Runs `test` of this module in a process of its own; whether it passed, and what it wrote on
    /// stderr.
    fn in_a_child(test: &str) -> (bool, String) {
        let module = module_path!().split_once("::").unwrap().1;
        let out = Command::new(std::env::current_exe().unwrap())
            .args([&format!("{module}::{test}"), "--exact", "--nocapture"])
            .envs([(CHILD, "1"), ("RUST_BACKTRACE", "1")])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.success(), stderr)
    }

    static CONSTANT: [usize; 512] = [0x5247_4658; 512];

    #[inline(never)]
    fn a_function_that_panics() {
        panic!("on purpose, {}", black_box(CONSTANT[7]));
    }

    /// The code runs on from the process's own memory, for threads that run it and read a constant
    /// while they are replaced too, and a panic after it names its functions.
    #[test]
    fn the_code_runs_on_from_the_process_s_own_memory() {
        if std::env::var_os(CHILD).is_some() {
            return keeps_the_code_and_panics();
        }
        let (passed, stderr) = in_a_child("the_code_runs_on_from_the_process_s_own_memory");
        assert!(!passed && stderr.contains("kept, now a panic"), "{stderr}");
        for name in ["a_function_that_panics", "keeps_the_code_and_panics"] {
            assert!(stderr.contains(&format!("tests::{name}")), "{stderr}");
        }
    }

    fn keeps_the_code_and_panics() {
        let code = a_function_that_panics as *const () as usize;
        assert!(mapping_of(code).1.is_some());
        let (over, turns) = (AtomicBool::new(false), AtomicUsize::new(0));
        let wait = |more: usize| {
            let from = turns.load(Ordering::Relaxed);
            while turns.load(Ordering::Relaxed) < from + more {
                std::thread::yield_now();
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while !over.load(Ordering::Relaxed) {
                        let at = turns.fetch_add(1, Ordering::Relaxed) % 512;
                        assert_eq!(black_box(&CONSTANT)[at], 0x5247_4658);
                    }
                });
            }
            wait(1000);
            assert!(copy_segments().unwrap() > 0);
            wait(1000);
            over.store(true, Ordering::Relaxed);
        });
        assert_eq!(mapping_of(code), ("r-xp".to_owned(), None));
        eprintln!("kept, now a panic");
        a_function_that_panics();
    }

    /// Where the system lets no memory become code, the code stays the file's and runs on.
    #[test]
    fn a_refused_copy_leaves_the_file_s_pages() {
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("a_refused_copy_leaves_the_file_s_pages");
            return assert!(passed && stderr.contains("refused"), "{stderr}");
        }
        let refuse = libc::c_ulong::from(libc::PR_MDWE_REFUSE_EXEC_GAIN);
        // SAFETY: the call takes no pointer; it holds for this process alone, for good.
        let set = unsafe { libc::prctl(libc::PR_SET_MDWE, refuse, 0, 0, 0) };
        assert_eq!(set, 0, "{}", Error::last_os_error());
        let here = copy as *const () as usize;
        let before = mapping_of(here);
        assert!(before.1.is_some());
        let error = copy_segments().unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EACCES));
        assert_eq!(mapping_of(here), before);
        eprintln!("refused");
    }
}
