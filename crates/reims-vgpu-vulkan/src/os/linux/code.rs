//! The program's code and constants, and the GPU driver's, in memory of the process's own, in place
//! of pages of their files ([`keep_code_in_memory`]).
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
//! With the program's code kept, no thread stood so in it over two plays, and four stood in the
//! driver's code (RADV's), 0.74 s in all, in the play's longest frame.
//!
//! Pages of the process's own (anonymous) are never dropped. A system with swap may write them
//! there, as it may the rest of the process.
//!
//! **How.** A thread copies each segment of the program's that is never written, but the one that
//! starts with the ELF header, gives the copy the segment's protection, and puts it in the
//! segment's place with one `mremap`. The kernel replaces the one with the other under the lock of
//! the process's address space, so no thread finds the place empty: one that runs into it
//! meanwhile, the copying thread among them, waits in its fault and goes on with the same bytes.
//! The segment with the header stays the file's, so a backtrace finds the file and its symbols as
//! before; `perf` gives the copied code no names. On arm64 the kernel makes a page's instructions
//! coherent as the page becomes executable, at the `mprotect`, and the move keeps the page (read in
//! its source; not run on an arm64 Linux host).
//!
//! **The driver.** Its library is the one that holds a function of the device's
//! (`RtDevice::driver_function`). It is copied as the program is, but not where something may write
//! its code while it is copied, as the copy would lose that. Two things tell:
//!
//! - The library imports `mprotect`, so it can make its code writable.
//! - The process has a file's code mapped writable, so something in it writes code, perhaps the
//!   driver's too. NVIDIA's driver does so to two of its OpenGL libraries, one of which imports no
//!   `mprotect`, and so its Vulkan library, which imports none and whose code was unwritten, is
//!   left (**measured** in a process with a Vulkan device, on driver 615.71.09). A process may have
//!   that driver loaded and draw with another, on a machine with two makers' cards: the other is
//!   left too, and the log names the file.
//!
//! Mesa's drivers do neither: RADV, ANV and lavapipe import none, and RADV's and ANV's source has
//! no other way to their code (read of Mesa 26.3.2). A library whose code is written for the first
//! time while it is copied, by another one, is not seen. The copy took 0.3 s and 1.5 s in two boots
//! beside other work, most of it the disk's (**measured**, RADV).
//!
//! The library is held loaded while it is copied. A later unload unmaps the copy, which lies at its
//! addresses. Where a layer between the program and the driver has that function of the device's to
//! itself, as a validation layer has, the layer's library is copied or left by the same rule, and
//! the driver's stays pages of its file.
//!
//! **When.** The process's first graphics device on its own platform starts the thread, so a
//! process that makes none, a test's among them, copies nothing. A second device starts none.
//!
//! **Costs.** The segments' bytes for each VM (42 MiB in a release QEMU, and 20 MiB in RADV or 25
//! to 28 MiB in ANV, as two distributions build them), where the files' pages would be shared, and
//! one read of them from the disk as the device is made, on the thread.
//!
//! Where the system refuses a step (SELinux's `execmem`, a kernel that lets no memory become code,
//! no memory), before anything is replaced, the segment stays the file's and no further one is
//! tried.

use std::ffi::{CStr, c_char, c_void};
use std::io::{Error, Result};
use std::ops::Range;

use crate::core::platform::os::Clock as _;

use super::clock::LinuxClock;
use super::threads::try_spawn_thread;
use super::vm::page_size;

/// The copying thread's stack: it copies and logs a line.
const STACK: usize = 256 * 1024;

/// Why a library that imports `mprotect` is left.
const MAY_WRITE: &str = "it may write its code (mprotect)";

/// A segment that is never written: its whole pages, and their protection.
type Segment = (Range<usize>, libc::c_int);

/// The program or library an address lies in.
#[derive(Default)]
struct Object {
    /// The address, which [`find`] looks for.
    at: usize,
    /// Its segments that are never written, but the one with its ELF header.
    segments: Vec<Segment>,
    /// Whether it imports `mprotect`.
    imports_mprotect: bool,
}

/// Puts the program's code and constants in memory of the process's own, and those of the GPU
/// driver, whose function `driver` is, on a thread of its own, once in the process (the module
/// docs).
pub fn keep_code_in_memory(driver: usize) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let body = move || {
            super::hints::drop_inherited_floor();
            keep("the program", || {
                copy_segments(&object_of(copy as *const () as usize))
            });
            keep("the GPU driver", || copy_library(driver));
        };
        if let Err(error) = try_spawn_thread("reims-vgpu.code", STACK, Box::new(body)) {
            log::warn!("the code stays pages of its files, for want of a thread: {error}");
        }
    });
}

/// Runs `copied`, which copies the code of `whose`, and logs its bytes and its time, or why the
/// code stays the file's.
fn keep(whose: &str, copied: impl FnOnce() -> Result<usize>) {
    let clock = LinuxClock::new();
    let started = clock.now_mono();
    let copied = copied();
    let took = clock.now_mono().saturating_duration_since(started);
    match copied {
        Ok(bytes) => log::info!(
            "{} KiB of {whose}'s code and constants are in memory of the process's own, in {} ms",
            bytes / 1024,
            took.as_millis()
        ),
        Err(error) => log::info!("{whose}'s code stays pages of its file: {error}"),
    }
}

/// [`copy_segments`] of the library that holds the function `at`, held loaded meanwhile; refused
/// where it may write its code (the module docs, "The driver").
fn copy_library(at: usize) -> Result<usize> {
    // SAFETY: `at` is a function's address, which dladdr only looks up. The name it gives lives as
    // long as the library, which the handle then holds.
    let library = unsafe {
        let mut found = std::mem::zeroed::<libc::Dl_info>();
        match libc::dladdr(std::ptr::with_exposed_provenance(at), &raw mut found) {
            0 => std::ptr::null_mut(),
            _ => libc::dlopen(found.dli_fname, libc::RTLD_NOLOAD | libc::RTLD_NOW),
        }
    };
    if library.is_null() {
        return Err(Error::other("no library holds it"));
    }
    let copied = copy_unless_it_may_write(&object_of(at));
    // SAFETY: the handle dlopen gave above.
    unsafe { libc::dlclose(library) };
    copied
}

/// [`copy_segments`], refused where something may write the object's code meanwhile.
fn copy_unless_it_may_write(object: &Object) -> Result<usize> {
    if object.imports_mprotect {
        return Err(Error::other(MAY_WRITE));
    }
    match written_code(&std::fs::read_to_string("/proc/self/maps")?) {
        Some(file) => Err(Error::other(format!("{file}'s code is mapped writable"))),
        None => copy_segments(object),
    }
}

/// The first file in `maps`, which `/proc/self/maps` had, whose code is mapped writable. Memory of
/// no file, as a compiler's own, has no path there.
fn written_code(maps: &str) -> Option<&str> {
    let line = maps
        .lines()
        .find(|m| m.contains(" rwx") && m.contains('/'))?;
    line.find('/').map(|path| &line[path..])
}

/// Copies each segment and puts the copy in its place, up to the first the system refuses; their
/// bytes.
fn copy_segments(object: &Object) -> Result<usize> {
    for segment in &object.segments {
        copy(segment)?;
    }
    Ok(object.segments.iter().map(|(pages, _)| pages.len()).sum())
}

/// The object `at` lies in; one without segments where none does.
fn object_of(at: usize) -> Object {
    let mut object = Object {
        at,
        ..Object::default()
    };
    // SAFETY: `find` takes each object's entry as the call gives it, and `object` outlives it.
    unsafe { libc::dl_iterate_phdr(Some(find), (&raw mut object).cast()) };
    object
}

/// `dl_iterate_phdr`'s callback: fills the [`Object`] at `found` where its address lies in this
/// one, and ends the walk there.
unsafe extern "C" fn find(
    object: *mut libc::dl_phdr_info,
    _size: libc::size_t,
    found: *mut c_void,
) -> libc::c_int {
    // SAFETY: the loader gives a whole entry, whose headers stay while the object is loaded, and
    // `object_of` gave `found`.
    let (object, headers, found) = unsafe {
        let object = &*object;
        let headers = std::slice::from_raw_parts(object.dlpi_phdr, object.dlpi_phnum.into());
        (object, headers, &mut *found.cast::<Object>())
    };
    let page = page_size() as usize;
    let pages = |header: &libc::Elf64_Phdr| {
        let start = (object.dlpi_addr + header.p_vaddr) as usize;
        start & !(page - 1)..(start + header.p_memsz as usize).next_multiple_of(page)
    };
    let loaded = || headers.iter().filter(|h| h.p_type == libc::PT_LOAD);
    if !loaded().any(|h| pages(h).contains(&found.at)) {
        return 0;
    }
    let kept = |h: &&libc::Elf64_Phdr| h.p_flags & libc::PF_W == 0 && h.p_offset != 0;
    found.segments.extend(loaded().filter(kept).map(|h| {
        let runs = h.p_flags & libc::PF_X != 0;
        (
            pages(h),
            libc::PROT_READ | if runs { libc::PROT_EXEC } else { 0 },
        )
    }));
    let dynamic = headers.iter().find(|h| h.p_type == libc::PT_DYNAMIC);
    found.imports_mprotect = dynamic.is_some_and(|dynamic| {
        // SAFETY: the loaded object's own dynamic section.
        unsafe { imports(object.dlpi_addr as usize, dynamic, c"mprotect") }
    });
    1
}

/// Whether the loaded object at `base`, whose dynamic section `dynamic` names, has a relocation
/// against a symbol called `name`, as it has for each function it imports.
///
/// # Safety
/// The object is loaded and its loader has relocated it.
unsafe fn imports(base: usize, dynamic: &libc::Elf64_Phdr, name: &CStr) -> bool {
    /// `DT_STRTAB`, `DT_SYMTAB`, and `DT_RELA` and `DT_JMPREL` with their sizes.
    const TAGS: [usize; 6] = [5, 6, 7, 8, 23, 2];
    // SAFETY: the caller's contract: the section, and the tables it names, are the object's.
    unsafe {
        let section =
            std::ptr::with_exposed_provenance::<[usize; 2]>(base + dynamic.p_vaddr as usize);
        let entries = std::slice::from_raw_parts(section, dynamic.p_memsz as usize / 16);
        let value = |tag| entries.iter().find(|e| e[0] == tag).map_or(0, |e| e[1]);
        let [strings, symbols, rela, rela_size, plt, plt_size] = TAGS.map(value);
        // glibc puts the tables' addresses in place of their offsets as it loads an object.
        let at = |table: usize| if table < base { base + table } else { table };
        [(rela, rela_size), (plt, plt_size)]
            .iter()
            .any(|&(table, bytes)| {
                let relocations = std::ptr::with_exposed_provenance::<[u64; 3]>(at(table));
                (0..bytes / 24).any(|i| {
                    let symbol = ((*relocations.add(i))[1] >> 32) as usize;
                    let symbol =
                        std::ptr::with_exposed_provenance::<u32>(at(symbols) + symbol * 24);
                    let text = at(strings) + *symbol as usize;
                    CStr::from_ptr(std::ptr::with_exposed_provenance::<c_char>(text)) == name
                })
            })
    }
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
    use std::os::fd::AsRawFd as _;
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
            assert!(copy_segments(&object_of(code)).unwrap() > 0);
            wait(1000);
            over.store(true, Ordering::Relaxed);
        });
        assert_eq!(mapping_of(code), ("r-xp".to_owned(), None));
        eprintln!("kept, now a panic");
        a_function_that_panics();
    }

    /// A library's copied code runs, its unload unmaps the copy, and it loads again.
    #[test]
    fn a_copied_library_runs_and_unloads() {
        // SAFETY: a library of glibc's, which nothing else here loads, and one of its functions,
        // which reads two bytes, the high one first.
        let load = || unsafe {
            let library = libc::dlopen(c"libresolv.so.2".as_ptr(), libc::RTLD_NOW);
            let function = libc::dlsym(library, c"ns_get16".as_ptr());
            assert!(!function.is_null());
            let run = std::mem::transmute::<*mut c_void, extern "C" fn(*const u8) -> libc::c_uint>(
                function,
            );
            (library, run)
        };
        let (library, run) = load();
        assert!(copy_library(run as usize).unwrap() > 0);
        assert_eq!(mapping_of(run as usize), ("r-xp".to_owned(), None));
        assert_eq!(run([0x12, 0x34].as_ptr()), 0x1234);
        // SAFETY: the handle dlopen gave.
        assert_eq!(unsafe { libc::dlclose(library) }, 0);
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        assert!(!maps.contains("libresolv"), "{maps}");
        assert_eq!(load().1([0x12, 0x34].as_ptr()), 0x1234);
    }

    /// An object that imports `mprotect` may write its code, as this program may, and is left.
    #[test]
    fn a_library_that_may_write_its_code_is_left() {
        let here = copy as *const () as usize;
        let object = object_of(here);
        assert!(object.imports_mprotect && !object.segments.is_empty());
        let error = copy_unless_it_may_write(&object).unwrap_err();
        assert_eq!(error.to_string(), MAY_WRITE);
        assert!(mapping_of(here).1.is_some());
    }

    /// Of a process's mappings, only a file's whose code is writable counts, on a machine with two
    /// makers' drivers too.
    #[test]
    fn only_a_file_s_writable_code_counts() {
        let one = "7f00a0000000-7f00a0001000 rwxp 00000000 00:00 0 \n\
                   7f00b0011000-7f00b0a02000 r-xp 00011000 00:22 11      /usr/lib/libvulkan_a.so\n\
                   7f00b1410000-7f00b1489000 rw-p 01410000 00:22 11      /usr/lib/libvulkan_a.so\n";
        assert_eq!(written_code(one), None);
        let other = "7f00c00ae000-7f00c00e3000 rwxp 000ae000 00:22 12      /usr/lib/libb.so.1\n";
        assert_eq!(
            written_code(&format!("{one}{other}")),
            Some("/usr/lib/libb.so.1")
        );
    }

    /// Where a file's code is mapped writable, a library is left that imports no `mprotect` itself.
    #[test]
    fn a_library_is_left_where_code_is_written() {
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("a_library_is_left_where_code_is_written");
            return assert!(passed && stderr.contains("left"), "{stderr}");
        }
        let program = std::fs::File::open("/proc/self/exe").unwrap();
        let all = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        // SAFETY: a new private mapping, which nothing names, of the program's first page; then a
        // library of glibc's and a function of its.
        let function = unsafe {
            let fd = program.as_raw_fd();
            let code = libc::mmap(std::ptr::null_mut(), 4096, all, libc::MAP_PRIVATE, fd, 0);
            assert_ne!(code, libc::MAP_FAILED, "{}", Error::last_os_error());
            let library = libc::dlopen(c"libresolv.so.2".as_ptr(), libc::RTLD_NOW);
            libc::dlsym(library, c"ns_get16".as_ptr())
        };
        let function = function.expose_provenance();
        assert!(!object_of(function).imports_mprotect);
        let error = copy_library(function).unwrap_err();
        let program = std::env::current_exe().unwrap();
        let reason = format!("{}'s code is mapped writable", program.display());
        assert_eq!(error.to_string(), reason);
        assert!(mapping_of(function).1.is_some());
        eprintln!("left");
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
        let error = copy_segments(&object_of(here)).unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EACCES));
        assert_eq!(mapping_of(here), before);
        eprintln!("refused");
    }
}
