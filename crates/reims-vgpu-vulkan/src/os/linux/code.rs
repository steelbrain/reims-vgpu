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
//! **How.** A thread copies each segment of the program's that is never written, gives the copy
//! the segment's protection, and puts it in the segment's place with one `mremap`. The kernel
//! replaces the one with the other under the lock of the process's address space, so no thread
//! finds the place empty: one that runs into it meanwhile, the copying thread among them, waits in
//! its fault and goes on with the same bytes.
//!
//! The page with the ELF header stays the file's, so a backtrace finds the file and its symbols as
//! before; `perf` gives the copied code no names. The rest of that page's segment is copied where
//! it holds code: GNU's linker gives an x86-64 program's code a segment of its own, and puts an
//! arm64 one's behind the header with the constants, as in Debian's, Fedora's and Ubuntu's Mesa
//! drivers (**read**, Mesa 26.3).
//!
//! On arm64 the kernel makes a page's instructions coherent as the page becomes executable, at the
//! `mprotect`, and the move keeps the page (read in its source, and run on Cortex-A720 cores under
//! Linux 7.3.11). Where the file's code is guarded (`PROT_BTI`), the copy is not.
//!
//! **The driver.** Its library is the one that holds a function of the device's
//! (`RtDevice::driver_function`). It is copied as the program is, but not where something may write
//! its code while it is copied, as the copy would lose that: it is then written back in place
//! (below). Two things tell:
//!
//! - The library imports `mprotect`, so it can make its code writable.
//! - The process has a file's code mapped writable, so something in it writes code, perhaps the
//!   driver's too. NVIDIA's driver does so to two of its OpenGL libraries, one of which imports no
//!   `mprotect`, and so its Vulkan library, which imports none and whose code was unwritten, is
//!   not copied (**measured** in a process with a Vulkan device, on driver 615.71.09). A process may
//!   have that driver loaded and draw with another, on a machine with two makers' cards: the other
//!   is not copied either.
//!
//! Mesa's drivers do neither: RADV, ANV and lavapipe import none, and RADV's and ANV's source has
//! no other way to their code (read of Mesa 26.3.2). A library whose code is written for the first
//! time while it is copied, by another one, is not seen. The copy took 0.3 s and 1.5 s in two boots
//! beside other work, most of it the disk's (**measured**, RADV).
//!
//! The library is held loaded while it is copied. A later unload unmaps the copy, which lies at its
//! addresses. Where a layer between the program and the driver has that function of the device's to
//! itself, as a validation layer has, the layer's library is kept by the same rule, and the
//! driver's stays pages of its file.
//!
//! **Written back in place.** A library that is not copied keeps its mappings and its addresses. The
//! thread reads one byte of each of its pages and writes it back through `/proc/self/mem`, which
//! writes a page whatever its protection, as a debugger sets a breakpoint. The kernel makes a page
//! of a private mapping the process's own at its first write, so the page then holds the same bytes
//! and is no page of the file any more. No protection changes and nothing moves. Of NVIDIA's driver
//! that is the library Vulkan loads and the one it draws with ([`CORES`]), 33 MiB. **Measured** on
//! driver 620.85.02 in a process that drew: 132 of 33,020 KiB of the second's code were mapped
//! writable and 212 KiB of the first's, and all of those were the process's own already, as the
//! driver had written them.
//!
//! What the driver writes in its code is not lost. A page is written back only where its mapping is
//! not writable as the mappings are read, just before each library's turn, so where the driver
//! writes its code at will, the thread writes nothing. To change another page the driver first has
//! to make it writable. It would lose what it wrote only where it did so after that reading, and
//! wrote the one byte, the page's first, between this thread's read of it and its write a system
//! call later; every other byte of the page is the driver's alone, before the write and after it.
//! NVIDIA's driver writes its code as it is loaded and set up, which the device's make has ended
//! when the thread starts. The mappings are read once more afterwards, and code that became writable
//! or went meanwhile is said in the log, as a driver that did so could have met the thread.
//!
//! **NVIDIA's video.** The code of its CUDA library and of its decoder's is written back in place
//! too, on a thread of its own, once the guest first uses them ([`keep_video_code_in_memory`]).
//! Nothing waits for that thread. In a boot beside builds and image copies one picture's decode took
//! 2,042 ms, and the decode's threads that waited for the disk meanwhile ran the CUDA library's code
//! (**measured**, an RTX 2080, driver 620.85.02). That is 25 MiB there, and 20 MiB of driver
//! 615.71.09. Their constants, 113 MiB of that driver, are left: with a decode running, 14 MiB of
//! them were in memory (**measured**, an RTX 5080 Laptop GPU), and to read the rest from a busy disk
//! would hold up what the decode reads. Those in use as a compile ends are kept with its code
//! (above). Both libraries stay loaded until the process ends, and so
//! does what is kept of them.
//!
//! **What a compile used.** The rest of the code a pipeline's compile runs lies in other libraries,
//! some loaded as the first compile needs them: NVIDIA's two compilers, 129 MiB with their
//! constants, a Mesa driver's LLVM, the C library. After a compile ends ([`compile_ended`]), a
//! thread writes back in place, of each loaded library that something ran since the device was made,
//! the pages of its code and constants that the process has in use and that are still its file's, as
//! its page map gives them (`/proc/self/pagemap`). So the next compile runs in memory Linux does not
//! drop. A library nothing ran is not held, nor is one only its load used: the Vulkan loader loads
//! each driver the host has, a software one with its LLVM among them. Of these a pass reads the
//! pages that hold their names ([`own_names`]). Where Linux had dropped those pages as the device was
//! made, a pass can't tell that read from a compile's: it holds such a library too, and keeps the
//! pages of it that are in memory, and no others. The thread waits [`SETTLE`] first, so the compiles
//! of one burst are followed by few passes, and it leaves a library that was loaded meanwhile, which
//! may still write its code as it sets itself up, to the pass after the next compile. What a pass
//! keeps stays loaded until the process ends.
//!
//! **The loader's lock.** `dlopen` holds one lock of the process's from its first look at a name to
//! its end, the disk's reads among it, and whoever needs the lock waits: a thread being born, and
//! one that first uses a thread-local variable with a destructor (**read**, glibc's
//! `__cxa_thread_atexit_impl`). **Measured** once on a Radeon 780M whose disk was busy: an app's
//! take of memory waited 1,003 ms for a worker's birth, while this thread stood in the loader. So
//! each library is held once in the process, and the loader is never asked again for one that is
//! held; and it is asked by the loader's own name for it ([`loaded`]), for which it opens no file,
//! as it does for a name it does not know, a link's target among them. What it reads of the
//! libraries' own pages as it compares names is read just before, without the lock ([`own_names`]).
//!
//! **Measured** on an NVIDIA card beside other programs' work on the disk: as macOS showed the first
//! alert of a session, WindowServer's frame waited 1,629 ms for one pipeline, and the thread that
//! compiled it slept 1,630 ms of that for the disk. The same pipeline took 29 ms where nothing had
//! been dropped. A frame of the desktop waits for its pipelines, so the guest's whole screen stood.
//! One boot each on that GPU, from an app's download to a minute after its first opening: the
//! longest wait of a WindowServer frame for a pipeline was 1,179 ms with the compilers' code left
//! in their files and 25 ms with it kept, and the compiles slept 17.8 s in all for pages read again
//! and 0.25 s. 60 MiB were kept.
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
//! tried; a driver's is then written back in place. Where the kernel refuses that too, as one does
//! that lets no process write its own protected pages (`proc_mem.force_override`), the page and
//! those after it stay the file's. That is Linux's default from 7.1 on, and so NixOS's; the kernels
//! of Arch, Fedora and Ubuntu are built to allow it (**read**, their configurations, 2026-12-29).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::File;
use std::io::{Error, Result};
use std::ops::Range;
use std::os::unix::fs::FileExt as _;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::core::platform::os::Clock as _;
use crate::core::sync::Mutex;

use super::clock::LinuxClock;
use super::threads::try_spawn_thread;
use super::vm::page_size;

/// The copying thread's stack: it copies and logs a line.
const STACK: usize = 256 * 1024;

/// How long the pass after a compile waits for the others of its burst.
const SETTLE: Duration = Duration::from_secs(2);

/// The pages of the libraries' code and constants that were in use as the process's first graphics
/// device was made, in order; none until then, nor in a process that does not keep its code.
static AT_FIRST: OnceLock<BTreeSet<usize>> = OnceLock::new();

/// The files of the libraries the passes after the compiles hold loaded, each held once and for good
/// (the module docs, "The loader's lock").
static HELD: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Why a library that imports `mprotect` is left.
const MAY_WRITE: &str = "it may write its code (mprotect)";

/// NVIDIA's libraries that hold a function of the device's, each with the one it draws with: by GLX
/// and by EGL, as the driver's manifest names the one or the other.
const CORES: [[&str; 2]; 2] = [
    ["libGLX_nvidia.so", "libnvidia-glcore.so"],
    ["libEGL_nvidia.so", "libnvidia-eglcore.so"],
];

/// A segment that is never written: its whole pages, and their protection.
type Segment = (Range<usize>, libc::c_int);

/// The program or library an address lies in.
#[derive(Default)]
struct Object {
    /// The address, which [`find`] looks for.
    at: usize,
    /// What is copied of its segments ([`copied_of`]).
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
            keep("the program's code and constants", || {
                copy_segments(&object_of(copy as *const () as usize))
            });
            keep("the GPU driver's code and constants", || {
                keep_library(driver)
            });
            // From here on a pass follows a compile ([`compile_ended`]).
            let at_first = in_use().map(|libraries| libraries.into_values().flatten().collect());
            if let Ok(at_first) = at_first {
                let _ = AT_FIRST.set(at_first);
            }
        };
        if let Err(error) = try_spawn_thread("reims-vgpu.code", STACK, Box::new(body)) {
            log::warn!("the code stays pages of its files, for want of a thread: {error}");
        }
    });
}

/// A pipeline's compile ended: what it used of the loaded libraries becomes the process's own, on a
/// thread of its own, once for the compiles that end within [`SETTLE`] (the module docs, "What a
/// compile used"). Returns at once, and does nothing in a process that does not keep its code.
pub(super) fn compile_ended() {
    static ASKED: AtomicBool = AtomicBool::new(false);
    let Some(at_first) = AT_FIRST.get() else {
        return;
    };
    if ASKED.swap(true, Ordering::AcqRel) {
        return;
    }
    let body = move || {
        super::hints::drop_inherited_floor();
        let loaded = std::fs::read_to_string("/proc/self/maps");
        std::thread::sleep(SETTLE);
        // A compile that ends from here on asks for the next pass.
        ASKED.store(false, Ordering::Release);
        match loaded.and_then(|loaded| keep_used(&loaded, at_first)) {
            Ok(0) => {}
            Ok(bytes) => log::info!(
                kind:% = "compilers' code kept";
                "{} KiB of the libraries the compiles used are in memory of the process's own",
                bytes / 1024
            ),
            Err(error) => log::info!(
                kind:% = "compilers' code left";
                "what the compiles use stays pages of the libraries' files: {error}"
            ),
        }
    };
    if let Err(error) = try_spawn_thread("reims-vgpu.code", STACK, Box::new(body)) {
        ASKED.store(false, Ordering::Release);
        log::debug!("what a compile used stays pages of its files, for want of a thread: {error}");
    }
}

/// Writes back in place the pages in use of each library that is loaded now, was in `before`, which
/// `/proc/self/maps` had earlier, and has one in use that was not `at_first`; their bytes.
fn keep_used(before: &str, at_first: &BTreeSet<usize>) -> Result<usize> {
    let before: BTreeSet<&str> = (before.lines().filter_map(mapped))
        .map(|m| m.path)
        .collect();
    let mut libraries = in_use()?;
    libraries.retain(|path, pages| {
        before.contains(path.as_str()) && pages.iter().any(|page| !at_first.contains(page))
    });
    // Each is held loaded, so its pages lie where they did, or it is left.
    let mut held = HELD.lock();
    for path in libraries.into_keys() {
        if !held.contains(&path)
            && let Some(library) = hold(&path)
        {
            std::mem::forget(library);
            held.insert(path);
        }
    }
    let memory = own_memory()?;
    let mut kept = 0;
    for (path, pages) in in_use()? {
        if held.contains(&path) {
            for page in pages {
                write_back_page(page, &memory)?;
                kept += page_size() as usize;
            }
        }
    }
    Ok(kept)
}

/// The pages of each loaded library's code and constants that are never written, in memory and still
/// the file's, by the library's file.
fn in_use() -> Result<BTreeMap<String, Vec<usize>>> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    let page_map = File::open("/proc/self/pagemap")?;
    let mapped = || maps.lines().filter_map(mapped);
    // A file that is mapped and has no code is no library.
    let libraries: BTreeSet<&str> = mapped()
        .filter(|m| m.protection.starts_with(CODE))
        .map(|m| m.path)
        .collect();
    let mut in_use = BTreeMap::<String, Vec<usize>>::new();
    for m in mapped() {
        if m.is_unwritable(CODE_AND_CONSTANTS) && libraries.contains(m.path) {
            let pages = of_the_file(&m.pages, &page_map)?;
            in_use.entry(m.path.to_owned()).or_default().extend(pages);
        }
    }
    Ok(in_use)
}

/// Those of `pages` that are in memory and their file's, by `page_map` (the kernel's `pagemap.rst`:
/// 64 bits a page, the top one set for a page in memory, bit 61 for one of a file).
fn of_the_file(pages: &Range<usize>, page_map: &File) -> Result<Vec<usize>> {
    const ENTRY: usize = size_of::<u64>();
    const IN_MEMORY_OF_THE_FILE: u64 = 1 << 63 | 1 << 61;
    let page = page_size() as usize;
    let mut entries = vec![0; pages.len() / page * ENTRY];
    page_map.read_exact_at(&mut entries, (pages.start / page * ENTRY) as u64)?;
    let entries = entries.as_chunks::<ENTRY>().0;
    let there = |entry: &[u8; ENTRY]| {
        u64::from_ne_bytes(*entry) & IN_MEMORY_OF_THE_FILE == IN_MEMORY_OF_THE_FILE
    };
    let pages = pages.clone().step_by(page).zip(entries);
    Ok(pages.filter(|(_, e)| there(e)).map(|(at, _)| at).collect())
}

/// The process's memory, which a write reaches whatever a page's protection is.
fn own_memory() -> Result<File> {
    let mut options = File::options();
    options.read(true).write(true).open("/proc/self/mem")
}

/// Reads the first byte of the page at `page` and writes it back, through `memory`, the process's.
fn write_back_page(page: usize, memory: &File) -> Result<()> {
    let mut byte = [0];
    memory.read_exact_at(&mut byte, page as u64)?;
    memory.write_all_at(&byte, page as u64)
}

/// Puts the code of the libraries that hold `functions`, those of NVIDIA's video, in memory of the
/// process's own where it lies, on a thread of its own, each library once in the
/// process (the module docs, "NVIDIA's video"). Returns at once.
pub fn keep_video_code_in_memory(functions: &[usize]) {
    static ASKED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let mut asked = ASKED.lock();
    let new = functions.iter().copied().filter(|at| !asked.contains(at));
    let new: Vec<usize> = new.collect();
    if new.is_empty() {
        return;
    }
    asked.extend(&new);
    drop(asked);
    let body = move || {
        super::hints::drop_inherited_floor();
        keep("the video driver's code", || keep_in_place(&new, CODE));
    };
    if let Err(error) = try_spawn_thread("reims-vgpu.code", STACK, Box::new(body)) {
        log::warn!(
            "the video driver's code stays pages of its files, for want of a thread: {error}"
        );
    }
}

/// Runs `copied`, which keeps `what`, and logs its bytes and its time, or why the
/// code stays the file's.
fn keep(what: &str, copied: impl FnOnce() -> Result<usize>) {
    let clock = LinuxClock::new();
    let started = clock.now_mono();
    let copied = copied();
    let took = clock.now_mono().saturating_duration_since(started);
    match copied {
        Ok(bytes) => log::info!(
            "{} KiB of {what} are in memory of the process's own, in {} ms",
            bytes / 1024,
            took.as_millis()
        ),
        Err(error) => log::info!("{what}, left as pages of the file: {error}"),
    }
}

/// Keeps the library that holds the function `at`: [`copy_library`], else [`write_back`]; the bytes
/// kept, or why neither was.
pub(crate) fn keep_library(at: usize) -> Result<usize> {
    copy_library(at).or_else(|uncopied| {
        keep_in_place(&[at], CODE_AND_CONSTANTS)
            .map_err(|error| Error::other(format!("{uncopied}; written back in place: {error}")))
    })
}

/// The protection of a library's code and constants, as `/proc/self/maps` starts it.
const CODE_AND_CONSTANTS: &str = "r-";
/// The protection of its code alone.
const CODE: &str = "r-x";

/// [`write_back`] of what has the protection `kept` in the libraries that hold `functions`; the
/// bytes.
fn keep_in_place(functions: &[usize], kept: &str) -> Result<usize> {
    let memory = own_memory()?;
    functions
        .iter()
        .map(|&at| write_back(at, kept, &memory))
        .sum()
}

/// Writes a byte of each page back that has `protection`, of the library that holds the function
/// `at` and of the one it draws with ([`CORES`]), through `memory`, the process's (the module docs,
/// "Written back in place"); their bytes.
fn write_back(at: usize, protection: &str, memory: &File) -> Result<usize> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    let mut kept = 0;
    for path in libraries(&maps, at) {
        let Some(_held) = hold(path) else {
            return Err(Error::other(format!("{path} is no longer loaded")));
        };
        kept += write_back_file(path, protection, memory)?;
    }
    if kept == 0 {
        return Err(Error::other("no library's file is mapped there"));
    }
    Ok(kept)
}

/// A library that stays loaded while this lives; no handle for the program, which always is. There
/// is none for a library that is not loaded: `dlclose` of a null handle ends the process.
struct Held(Option<NonNull<c_void>>);

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(library) = self.0 {
            // SAFETY: the handle dlopen gave ([`hold`]).
            unsafe { libc::dlclose(library.as_ptr()) };
        }
    }
}

/// Holds the library of the file at `path`, as `/proc/self/maps` names it, loaded; `None` where it
/// is not. The loader opens no file for it (the module docs, "The loader's lock").
fn hold(path: &str) -> Option<Held> {
    let loaded = loaded();
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let name = (maps.lines().filter_map(mapped))
        .filter(|m| m.path == path)
        .find_map(|m| loaded.get(&m.pages.start))?;
    if name.is_empty() {
        return Some(Held(None));
    }
    own_names(loaded.keys());
    // SAFETY: a library's name: the call holds the library where it is loaded, and loads none.
    let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_NOW) };
    NonNull::new(library).map(|library| Held(Some(library)))
}

/// The loader's own name for the program, an empty one, and for each library that is loaded, by the
/// address its file's first page lies at. Takes none of the loader's locks that a `dlopen` holds as
/// it waits for the disk, and reads no page of a file.
fn loaded() -> BTreeMap<usize, CString> {
    /// `dl_iterate_phdr`'s callback: adds the object to the map at `names`.
    unsafe extern "C" fn add(
        object: *mut libc::dl_phdr_info,
        _size: libc::size_t,
        names: *mut c_void,
    ) -> libc::c_int {
        // SAFETY: the loader gives a whole entry with its name, and `loaded` gave `names`.
        let (object, names) = unsafe { (&*object, &mut *names.cast::<BTreeMap<_, _>>()) };
        if !object.dlpi_name.is_null() {
            // SAFETY: the loader's name for the object, which ends in a NUL.
            let name = unsafe { CStr::from_ptr(object.dlpi_name) };
            names.insert(object.dlpi_addr as usize, name.to_owned());
        }
        0
    }
    let mut names = BTreeMap::new();
    // SAFETY: `add` takes each object's entry as the call gives it, and `names` outlives it.
    unsafe { libc::dl_iterate_phdr(Some(add), (&raw mut names).cast()) };
    names
}

/// Reads the name each library whose first page lies at one of `bases` has in its own pages
/// (`DT_SONAME`), which the loader compares as it looks for one by name, so that the pages are in
/// memory then. One that cannot be read is left: the loader may then wait for the disk.
fn own_names<'a>(bases: impl Iterator<Item = &'a usize>) {
    /// `DT_STRTAB` and `DT_SONAME`.
    const TAGS: [u64; 2] = [5, 14];
    let Ok(memory) = own_memory() else {
        return;
    };
    // Through the process's memory file, which answers an error for a library that went meanwhile.
    let read = |at: u64, bytes: usize| {
        let mut read = vec![0; bytes];
        memory.read_exact_at(&mut read, at).ok().map(|()| read)
    };
    let words = |bytes: &[u8]| -> Vec<u64> {
        let words = bytes.as_chunks().0.iter();
        words.map(|word| u64::from_ne_bytes(*word)).collect()
    };
    for base in bases.map(|&base| base as u64) {
        let _ = (|| {
            let header = read(base, size_of::<libc::Elf64_Ehdr>())?;
            // `e_phoff` and `e_phnum`.
            let (at, many) = (*words(&header).get(4)?, *header.get(56)?);
            let headers = read(base + at, usize::from(many) * size_of::<libc::Elf64_Phdr>())?;
            let headers = words(&headers);
            // A program header's words: type and flags, offset, address, physical address, bytes in
            // the file, bytes in memory, alignment.
            let dynamic = (headers.as_chunks::<7>().0.iter())
                .find(|header| header[0] as u32 == libc::PT_DYNAMIC)?;
            let entries = words(&read(base + dynamic[2], dynamic[5] as usize)?);
            let value = |tag| {
                let entry = entries.as_chunks::<2>().0.iter().find(|e| e[0] == tag);
                entry.map(|e| e[1])
            };
            let [strings, name] = TAGS.map(value);
            // glibc puts the table's address in place of its offset as it loads a library.
            let strings = strings.map(|at| if at < base { base + at } else { at })?;
            read(strings + name?, 1)
        })();
    }
}

/// The file mapped at `at`, a function's address, as `/proc/self/maps` names it.
fn file_at(at: usize) -> Option<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let holder = (maps.lines().filter_map(mapped)).find(|m| m.pages.contains(&at))?;
    Some(holder.path.to_owned())
}

/// The files in `maps`, which `/proc/self/maps` had, of the library that holds `at` and, where it is
/// one of a pair of NVIDIA's ([`CORES`]), of the other.
fn libraries(maps: &str, at: usize) -> Vec<&str> {
    let all: Vec<Mapped<'_>> = maps.lines().filter_map(mapped).collect();
    let Some(holder) = all.iter().find(|m| m.pages.contains(&at)) else {
        return Vec::new();
    };
    let of = |path: &str, library: &str| {
        let name = path.rsplit('/').next();
        name.is_some_and(|name| name.starts_with(library))
    };
    let pair = CORES
        .iter()
        .find(|pair| pair.iter().any(|library| of(holder.path, library)));
    let mut files = vec![holder.path];
    for m in &all {
        let paired = pair.is_some_and(|pair| pair.iter().any(|library| of(m.path, library)));
        if paired && !files.contains(&m.path) {
            files.push(m.path);
        }
    }
    files
}

/// [`write_back`] for the file at `path`; says in the log what of its code became writable, or went,
/// meanwhile.
fn write_back_file(path: &str, protection: &str, memory: &File) -> Result<usize> {
    let kept = unwritable(
        &std::fs::read_to_string("/proc/self/maps")?,
        path,
        protection,
    );
    for pages in &kept {
        for page in pages.clone().step_by(page_size() as usize) {
            write_back_page(page, memory)?;
        }
    }
    let now = unwritable(
        &std::fs::read_to_string("/proc/self/maps")?,
        path,
        protection,
    );
    let changed = missing(&kept, &now);
    if changed != 0 {
        log::warn!(
            "{} KiB of {path}'s code became writable or went as it was written back in place",
            changed / 1024
        );
    }
    Ok(kept.iter().map(ExactSizeIterator::len).sum())
}

/// The bytes of `before`'s ranges that lie in none of `after`'s, which do not overlap.
fn missing(before: &[Range<usize>], after: &[Range<usize>]) -> usize {
    let shared = |a: &Range<usize>, b: &Range<usize>| {
        (a.end.min(b.end)).saturating_sub(a.start.max(b.start))
    };
    let still = |range| after.iter().map(|now| shared(range, now)).sum::<usize>();
    before.iter().map(|range| range.len() - still(range)).sum()
}

/// A mapping of a file, as a line of `/proc/self/maps` gives it.
struct Mapped<'a> {
    pages: Range<usize>,
    /// Its protection and whether it is private, as `r-xp`.
    protection: &'a str,
    path: &'a str,
}

impl Mapped<'_> {
    /// Whether it is private and never written, its protection starting with `protection`, that of
    /// a file's code, its constants included or not.
    fn is_unwritable(&self, protection: &str) -> bool {
        self.protection.starts_with(protection) && self.protection.ends_with('p')
    }
}

/// The mapping of a file `line` gives; `None` for memory of no file.
fn mapped(line: &str) -> Option<Mapped<'_>> {
    let (pages, rest) = line.split_once(' ')?;
    let (first, end) = pages.split_once('-')?;
    let address = |hex| usize::from_str_radix(hex, 16).ok();
    Some(Mapped {
        pages: address(first)?..address(end)?,
        protection: rest.split(' ').next()?,
        path: &line[line.find('/')?..],
    })
}

/// The mappings in `maps` of the file at `path` that are never written ([`Mapped::is_unwritable`]).
fn unwritable(maps: &str, path: &str, protection: &str) -> Vec<Range<usize>> {
    let kept = |m: &Mapped<'_>| m.path == path && m.is_unwritable(protection);
    let all = maps.lines().filter_map(mapped).filter(kept);
    all.map(|m| m.pages).collect()
}

/// [`copy_segments`] of the library that holds the function `at`, held loaded meanwhile; refused
/// where it may write its code (the module docs, "The driver").
fn copy_library(at: usize) -> Result<usize> {
    let Some(_held) = file_at(at).and_then(|path| hold(&path)) else {
        return Err(Error::other("no library holds it"));
    };
    copy_unless_it_may_write(&object_of(at))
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
    let base = object.dlpi_addr as usize;
    let loaded = || headers.iter().filter(|h| h.p_type == libc::PT_LOAD);
    if !loaded().any(|h| pages_of(base, h).contains(&found.at)) {
        return 0;
    }
    let copied = loaded().filter_map(|h| copied_of(base, h));
    found.segments.extend(copied);
    let dynamic = headers.iter().find(|h| h.p_type == libc::PT_DYNAMIC);
    found.imports_mprotect = dynamic.is_some_and(|dynamic| {
        // SAFETY: the loaded object's own dynamic section.
        unsafe { imports(base, dynamic, c"mprotect") }
    });
    1
}

/// The pages of the segment `header` of an object loaded at `base`.
fn pages_of(base: usize, header: &libc::Elf64_Phdr) -> Range<usize> {
    let page = page_size() as usize;
    let start = base + header.p_vaddr as usize;
    start & !(page - 1)..(start + header.p_memsz as usize).next_multiple_of(page)
}

/// What is copied of the segment `header` of an object loaded at `base`: all of one that is never
/// written, but the page with the ELF header, and none of that page's segment where it holds no
/// code (the module docs, "How").
fn copied_of(base: usize, header: &libc::Elf64_Phdr) -> Option<Segment> {
    let has = |flag| header.p_flags & flag != 0;
    if has(libc::PF_W) || header.p_offset == 0 && !has(libc::PF_X) {
        return None;
    }
    let mut pages = pages_of(base, header);
    if header.p_offset == 0 {
        pages.start += page_size() as usize;
    }
    let runs = if has(libc::PF_X) { libc::PROT_EXEC } else { 0 };
    (!pages.is_empty()).then_some((pages, libc::PROT_READ | runs))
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
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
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
        // A test that fails shows it itself; one that passes may say what it could not check.
        if out.status.success() {
            eprint!("{stderr}");
        }
        (out.status.success(), stderr)
    }

    /// The code is copied where it has a segment of its own, as in an x86-64 object of GNU's linker,
    /// and where it lies behind the ELF header, as in an arm64 one. The header's page is not, nor
    /// what else its segment holds where that is no code, nor what is written.
    #[test]
    fn code_behind_the_elf_header_is_copied() {
        const BASE: usize = 0x10_0000;
        let page = page_size();
        let copied = |first: u64, pages: u64, p_flags| {
            let header = libc::Elf64_Phdr {
                p_type: libc::PT_LOAD,
                p_flags,
                p_offset: first * page,
                p_vaddr: first * page,
                p_paddr: first * page,
                p_filesz: pages * page,
                p_memsz: pages * page,
                p_align: page,
            };
            copied_of(BASE, &header)
        };
        let of = |pages: Range<usize>, protection| {
            let at = |of: usize| BASE + of * page as usize;
            Some((at(pages.start)..at(pages.end), protection))
        };
        let (read, run) = (libc::PF_R, libc::PF_R | libc::PF_X);
        let code = libc::PROT_READ | libc::PROT_EXEC;
        // An arm64 object's, and one's whose code ends in the header's page.
        assert_eq!(copied(0, 9, run), of(1..9, code));
        assert_eq!(copied(0, 1, run), None);
        // An x86-64 object's: the header, the code and the constants.
        assert_eq!(copied(0, 2, read), None);
        assert_eq!(copied(2, 3, run), of(2..5, code));
        assert_eq!(copied(5, 1, read), of(5..6, libc::PROT_READ));
        assert_eq!(copied(6, 1, read | libc::PF_W), None);
    }

    static CONSTANT: [usize; 512] = [0x5247_4658; 512];

    /// Whether the kernel lets the process write its own protected pages, as keeping a library where
    /// it lies takes (the module docs, "Costs"); says so on stderr where it does not. None of the
    /// machines we test on refuses, GitHub's runners among them, so there every test that asks runs.
    ///
    /// It asks with a write of its own, not the product's, so that a fault of
    /// [`write_back_page`] or [`own_memory`] fails the tests. A kernel that refuses answers `EIO`,
    /// as it does for any address it can't write (`mem_rw` in its `fs/proc/base.c`), so a page the
    /// process may write is written first.
    ///
    /// # Panics
    ///
    /// Where a write fails for any other reason.
    fn can_write_back() -> bool {
        let mut options = File::options();
        let memory = options.write(true).open("/proc/self/mem").unwrap();
        let unprotected = AtomicUsize::new(1);
        let at = (&raw const unprotected).expose_provenance() as u64;
        memory.write_all_at(&2_usize.to_ne_bytes(), at).unwrap();
        assert_eq!(unprotected.load(Ordering::Relaxed), 2);
        let protected = (&raw const CONSTANT).expose_provenance() as u64;
        match memory.write_all_at(&CONSTANT[0].to_ne_bytes(), protected) {
            Ok(()) => true,
            Err(error) if error.raw_os_error() == Some(libc::EIO) => {
                eprintln!("skipped: no process writes its own protected pages here: {error}");
                false
            }
            Err(error) => panic!("a write of the process's own protected page: {error}"),
        }
    }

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

    /// A library that went while the thread was at it is not held, and the process runs on: the GPU's
    /// driver, where the GPU device goes just after it was made.
    #[test]
    fn a_library_that_went_is_not_held() {
        assert!(hold("/lib/went-meanwhile.so").is_none());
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

    /// The KiB of the mappings of the file at `path` whose protection starts with `protection`, those
    /// of them in memory and those that are the process's own. One of its own that Linux wrote to swap
    /// counts as in memory: it is no page of the file.
    fn kib_of(path: &str, protection: &str) -> [usize; 3] {
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let (mut sums, mut here) = ([0; 3], false);
        for line in smaps.lines() {
            let mut words = line.split_ascii_whitespace();
            let field = words.next().unwrap();
            if !field.ends_with(':') {
                let of = |m: Mapped<'_>| m.path == path && m.protection.starts_with(protection);
                here = mapped(line).is_some_and(of);
            } else if here {
                let counted: &[usize] = match field {
                    "Size:" => &[0],
                    "Rss:" => &[1],
                    "Anonymous:" => &[2],
                    "Swap:" => &[1, 2],
                    _ => continue,
                };
                let kib: usize = words.next().unwrap().parse().unwrap();
                for &at in counted {
                    sums[at] += kib;
                }
            }
        }
        sums
    }

    /// The pages of the unwritable mappings of the file at `path` that are the process's own, in
    /// memory or in swap, by the kernel's `pagemap.rst` ([`of_the_file`]; bit 62 is one in swap).
    fn own_pages(path: &str) -> BTreeSet<usize> {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let page_map = File::open("/proc/self/pagemap").unwrap();
        let page = page_size() as usize;
        let is_own = |at: &usize| {
            let mut entry = [0; size_of::<u64>()];
            let place = at / page * entry.len();
            page_map.read_exact_at(&mut entry, place as u64).unwrap();
            let entry = u64::from_ne_bytes(entry);
            entry >> 62 != 0 && entry >> 61 & 1 == 0
        };
        let mapped = unwritable(&maps, path, CODE_AND_CONSTANTS).into_iter();
        mapped
            .flat_map(|pages| pages.step_by(page))
            .filter(is_own)
            .collect()
    }

    /// The pages of the library's code and constants that are in use and the file's.
    fn of_the_file(library: &(String, usize)) -> BTreeSet<usize> {
        let pages = in_use().unwrap().remove(&library.0);
        pages.unwrap_or_default().into_iter().collect()
    }

    /// The pages a pass may keep of a library whose pages `later` were in use since `at_first`: none
    /// where nothing brought one into use, else any of them, as it keeps a library's pages together.
    fn may_be_kept(later: BTreeSet<usize>, at_first: &BTreeSet<usize>) -> BTreeSet<usize> {
        if later.is_subset(at_first) {
            BTreeSet::new()
        } else {
            later
        }
    }

    /// Drops `page` as Linux does: one of a library's, which nothing wrote, so that the next read
    /// brings it back from the file.
    fn drop_page(page: usize) {
        let first = std::ptr::with_exposed_provenance_mut(page);
        // SAFETY: a whole page of the file's, unwritten.
        let dropped = unsafe { libc::madvise(first, page_size() as usize, libc::MADV_DONTNEED) };
        assert_eq!(dropped, 0, "{}", Error::last_os_error());
    }

    /// Brings `pages` into memory and has Linux drop none of them; whether it does. It refuses where
    /// the process may lock too little (`RLIMIT_MEMLOCK`), as in some containers: that is said on
    /// stderr, and the test is then to allow for dropped pages.
    fn lock(pages: &Range<usize>) -> bool {
        let first = std::ptr::with_exposed_provenance(pages.start);
        // SAFETY: a loaded library's pages, whose bytes and protection stay as they are.
        let locked = unsafe { libc::mlock(first, pages.len()) } == 0;
        if !locked {
            let error = Error::last_os_error();
            eprintln!("Linux may drop pages of this test's: it locks none in memory: {error}");
        }
        locked
    }

    /// The files of a pair as NVIDIA names it ([`CORES`]), as [`loaded_as`] makes them.
    fn a_loaded_pair(folder: &std::path::Path) -> [(String, usize); 2] {
        loaded_as(folder, ["libGLX_nvidia.so.1", "libnvidia-glcore.so.1"])
    }

    /// Files of these `names`, each a library of glibc's in a folder of the process's own, and
    /// loaded; and the function `ns_get16` of each.
    fn loaded_as<const N: usize>(
        folder: &std::path::Path,
        names: [&str; N],
    ) -> [(String, usize); N] {
        // SAFETY: a library of glibc's, and a function of its.
        let there = unsafe {
            let library = libc::dlopen(c"libresolv.so.2".as_ptr(), libc::RTLD_NOW);
            libc::dlsym(library, c"ns_get16".as_ptr())
        };
        let from = mapping_of(there.expose_provenance()).1.unwrap();
        std::fs::create_dir_all(folder).unwrap();
        names.map(|name| {
            let path = folder.join(name);
            std::fs::copy(&from, &path).unwrap();
            let path = path.to_str().unwrap().to_owned();
            let name = CString::new(path.as_str()).unwrap();
            // SAFETY: the same library in a file of its own, and its function.
            let function = unsafe {
                let library = libc::dlopen(name.as_ptr(), libc::RTLD_NOW);
                libc::dlsym(library, c"ns_get16".as_ptr())
            };
            let function = function.expose_provenance();
            assert_eq!(mapping_of(function).1.as_ref(), Some(&path));
            (path, function)
        })
    }

    /// What `ns_get16` at `function`, which reads two bytes, the high one first, makes of them.
    fn run(function: usize) -> libc::c_uint {
        let function = std::ptr::with_exposed_provenance::<c_void>(function);
        // SAFETY: that function, whose library stays loaded.
        let function = unsafe {
            std::mem::transmute::<*const c_void, extern "C" fn(*const u8) -> libc::c_uint>(function)
        };
        function([0x12, 0x34].as_ptr())
    }

    /// The bytes of the mapped pages.
    fn bytes_of(pages: &Range<usize>) -> Vec<u8> {
        let first = std::ptr::with_exposed_provenance::<u8>(pages.start);
        // SAFETY: a loaded library's readable pages, which nothing writes meanwhile.
        unsafe { std::slice::from_raw_parts(first, pages.len()) }.to_vec()
    }

    /// A driver that writes its code is kept where it lies, with the library it draws with: every
    /// page of both becomes the process's own, with its bytes and its protection, what the driver
    /// wrote among them; a page it holds writable is not touched; and the code runs on, for threads
    /// that run it meanwhile too.
    #[test]
    fn a_driver_that_writes_its_code_is_kept_in_place() {
        if !can_write_back() {
            return;
        }
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("a_driver_that_writes_its_code_is_kept_in_place");
            return assert!(passed && stderr.contains("in place"), "{stderr}");
        }
        let folder = std::env::temp_dir().join(format!("rvg-code-{}", std::process::id()));
        let pair = a_loaded_pair(&folder);
        let maps = || std::fs::read_to_string("/proc/self/maps").unwrap();
        // Two pages of the second library's code but the function's: the driver has written the
        // first, and has only made the second writable.
        let core = &pair[1];
        let page = page_size() as usize;
        let code = (maps().lines().filter_map(mapped))
            .find(|m| m.pages.contains(&core.1))
            .map(|m| m.pages)
            .unwrap();
        let written = (code.clone().step_by(page))
            .find(|&at| !(at..at + 2 * page).contains(&core.1))
            .unwrap();
        let all = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        let place = std::ptr::with_exposed_provenance_mut::<u8>(written);
        // SAFETY: two pages of the library's code, which nothing runs.
        unsafe {
            assert_eq!(libc::mprotect(place.cast(), 2 * page, all), 0);
            place.write(place.read() ^ 0xff);
        }
        let protections = |maps: &str| -> Vec<(Range<usize>, String)> {
            (maps.lines().filter_map(mapped))
                .filter(|m| pair.iter().any(|(path, _)| path == m.path))
                .map(|m| (m.pages, m.protection.to_owned()))
                .collect()
        };
        let before = protections(&maps());
        let readable = |of: &[(Range<usize>, String)]| -> Vec<Vec<u8>> {
            let kept = of.iter().filter(|(_, p)| p.starts_with('r'));
            kept.map(|(pages, _)| bytes_of(pages)).collect()
        };
        let bytes = readable(&before);

        let over = AtomicBool::new(false);
        let kept = std::thread::scope(|scope| {
            for (_, function) in &pair {
                scope.spawn(|| {
                    while !over.load(Ordering::Relaxed) {
                        assert_eq!(run(*function), 0x1234);
                    }
                });
            }
            let kept = keep_library(pair[0].1);
            over.store(true, Ordering::Relaxed);
            kept.unwrap()
        });

        let after = protections(&maps());
        assert_eq!(after, before);
        assert!(readable(&after) == bytes, "the bytes are the same");
        let mut unwritten = 0;
        for (path, _) in &pair {
            let [size, resident, own] = kib_of(path, "r-");
            assert_eq!((resident, own), (size, size), "{path}");
            unwritten += size * 1024;
        }
        assert_eq!(kept, unwritten);
        // The page the driver wrote is its own, and the one it only made writable the file's still.
        let [size, _, own] = kib_of(&core.0, "rwx");
        assert_eq!((size, own), (2 * page / 1024, page / 1024));
        for (_, function) in &pair {
            assert_eq!(run(*function), 0x1234);
        }
        std::fs::remove_dir_all(&folder).unwrap();
        eprintln!("in place");
    }

    /// The video driver's libraries are kept from their first use on a thread of its own, which the
    /// caller does not wait for, and each once: one named again starts none, and one named later is
    /// kept then. Their constants, and a library that is not named, stay pages of their files.
    #[test]
    fn the_video_driver_s_code_is_kept_from_its_first_use() {
        if !can_write_back() {
            return;
        }
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("the_video_driver_s_code_is_kept_from_its_first_use");
            return assert!(passed && stderr.contains("kept both"), "{stderr}");
        }
        let folder = std::env::temp_dir().join(format!("rvg-code-{}", std::process::id()));
        let names = ["libcuda.so.1", "libnvcuvid.so.1", "libother.so.1"];
        let [cuda, decoder, other] = loaded_as(&folder, names);
        let is_own = |(path, _): &(String, usize)| {
            let [size, _, own] = kib_of(path, "r-x");
            own == size
        };
        let wait_for = |library: &(String, usize)| {
            let is_kept = (0..2000).any(|_| {
                std::thread::sleep(std::time::Duration::from_millis(10));
                is_own(library)
            });
            assert!(is_kept, "{}", library.0);
        };
        keep_video_code_in_memory(&[]);
        keep_video_code_in_memory(&[cuda.1]);
        wait_for(&cuda);
        assert!(!is_own(&decoder));
        keep_video_code_in_memory(&[cuda.1, decoder.1]);
        wait_for(&decoder);
        assert!(!is_own(&other));
        for (path, _) in [&cuda, &decoder] {
            let [size, _, own] = kib_of(path, "r--");
            assert!(own < size, "{own} of {size} KiB of {path}'s constants");
        }
        for (_, function) in [&cuda, &decoder, &other] {
            assert_eq!(run(*function), 0x1234);
        }
        std::fs::remove_dir_all(&folder).unwrap();
        eprintln!("kept both");
    }

    /// Once a compile ended, no page it ran is a file's any more, of a library that was loaded after
    /// the device was made too, as a driver loads its compiler with the first pipeline: so no later
    /// compile waits for the disk where Linux drops the pages of files. What is not in use is not
    /// read, a library nothing ran since the device was made stays its file's, and the code runs on.
    ///
    /// Linux may drop a file's page between two lines here, as it does on a machine at work, so a page
    /// that is not the file's is not yet kept: the test reads each again with every compile that ends,
    /// as a compile does, and follows them by their addresses. The library nothing runs is locked in
    /// memory: a page of it that was dropped as the device was made would count as used once a pass
    /// reads its name (`a_library_whose_dropped_pages_are_read_is_kept`).
    #[test]
    fn what_a_compile_used_is_kept() {
        if !can_write_back() {
            return;
        }
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("what_a_compile_used_is_kept");
            return assert!(passed && stderr.contains("kept what it used"), "{stderr}");
        }
        let folder = std::env::temp_dir().join(format!("rvg-code-{}", std::process::id()));
        let [driver, unused] = loaded_as(&folder, ["libdriver.so.1", "libunused.so.1"]);
        assert_eq!(run(unused.1), 0x1234);
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let stays = (unwritable(&maps, &unused.0, CODE_AND_CONSTANTS).iter()).all(lock);
        let never_kept = own_pages(&unused.0);
        keep_code_in_memory(driver.1);
        let kept_first = (0..2000).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            AT_FIRST.get().is_some()
        });
        assert!(kept_first);
        let at_first = AT_FIRST.get().unwrap();
        assert!(!stays || of_the_file(&unused).is_subset(at_first));

        let [compiler] = loaded_as(&folder, ["libcompiler.so.1"]);
        assert_eq!(run(compiler.1), 0x1234);
        // Its constants go out of use, as pages Linux dropped: those that are the file's, as what the
        // loader wrote there is nowhere else.
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let constants = unwritable(&maps, &compiler.0, "r--");
        for page in of_the_file(&compiler) {
            if constants.iter().any(|pages| pages.contains(&page)) {
                drop_page(page);
            }
        }
        assert_eq!(run(compiler.1), 0x1234);
        let used = of_the_file(&compiler);
        assert!(!used.is_empty());
        let written = own_pages(&compiler.0);
        // What was in use at any time: a page read again can bring its neighbours.
        let mut in_use_once = used.clone();
        let mut unused_later = BTreeSet::new();
        let is_kept = (0..2000).any(|_| {
            for page in &used {
                let first = std::ptr::with_exposed_provenance::<u8>(*page);
                // SAFETY: a readable page of the library, which stays loaded.
                unsafe { first.read_volatile() };
            }
            own_names(loaded().keys()); // As a pass does before it asks the loader.
            in_use_once.extend(of_the_file(&compiler));
            unused_later.extend(of_the_file(&unused));
            crate::os::make_ended(Duration::ZERO);
            std::thread::sleep(Duration::from_millis(10));
            used.is_subset(&own_pages(&compiler.0))
        });
        let own = own_pages(&compiler.0);
        let left = used.difference(&own).count();
        assert!(is_kept, "{left} of {} pages are not kept", used.len());
        let unread = own
            .difference(&written)
            .filter(|page| !in_use_once.contains(page));
        assert_eq!(unread.count(), 0, "pages kept that were not in use");
        let own = own_pages(&unused.0);
        if stays {
            assert_eq!(own, never_kept);
        } else {
            let allowed = &never_kept | &may_be_kept(unused_later, at_first);
            assert!(own.is_subset(&allowed), "{own:x?}, not in {allowed:x?}");
        }
        for (_, function) in [&driver, &unused, &compiler] {
            assert_eq!(run(*function), 0x1234);
        }
        std::fs::remove_dir_all(&folder).unwrap();
        eprintln!("kept what it used");
    }

    /// A library nothing ran is kept too where Linux had dropped its pages as the device was made and
    /// something reads one later, as a pass reads each library's name itself. Then what is in memory
    /// of it is kept and no other page is read; and nothing is as long as nothing reads it.
    #[test]
    fn a_library_whose_dropped_pages_are_read_is_kept() {
        if !can_write_back() {
            return;
        }
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("a_library_whose_dropped_pages_are_read_is_kept");
            return assert!(passed && stderr.contains("kept what was read"), "{stderr}");
        }
        let folder = std::env::temp_dir().join(format!("rvg-code-{}", std::process::id()));
        let [unused] = loaded_as(&folder, ["libunused.so.1"]);
        assert_eq!(run(unused.1), 0x1234);
        let never_kept = own_pages(&unused.0);
        for page in of_the_file(&unused) {
            drop_page(page);
        }
        let at_first: BTreeSet<usize> = in_use().unwrap().into_values().flatten().collect();
        assert!(of_the_file(&unused).is_disjoint(&at_first));
        let pass = || {
            let loaded = std::fs::read_to_string("/proc/self/maps").unwrap();
            keep_used(&loaded, &at_first).unwrap()
        };
        pass();
        assert_eq!(own_pages(&unused.0), never_kept);

        own_names(loaded().keys());
        let read = of_the_file(&unused);
        assert!(!read.is_empty());
        let page = page_size() as usize;
        let stays = read.iter().all(|&at| lock(&(at..at + page)));
        pass();
        let own = own_pages(&unused.0);
        let allowed = &never_kept | &may_be_kept(read, &at_first);
        assert!(own.is_subset(&allowed), "{own:x?}, not in {allowed:x?}");
        assert!(!stays || own == allowed, "{own:x?}, not {allowed:x?}");
        assert_eq!(run(unused.1), 0x1234);
        std::fs::remove_dir_all(&folder).unwrap();
        eprintln!("kept what was read");
    }

    /// What the next compile uses of a library that is held is kept while another thread's `dlopen`
    /// holds the loader's lock, so the thread never asks the loader again for one it holds: a thread
    /// being born meanwhile would wait for both.
    #[test]
    fn a_held_library_is_kept_without_the_loader() {
        if !can_write_back() {
            return;
        }
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("a_held_library_is_kept_without_the_loader");
            return assert!(passed && stderr.contains("without the loader"), "{stderr}");
        }
        let folder = std::env::temp_dir().join(format!("rvg-code-{}", std::process::id()));
        let [compiler] = loaded_as(&folder, ["libcompiler.so.1"]);
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let constants = unwritable(&maps, &compiler.0, "r--");
        // One the loader wrote nothing in, so that it reads as it did once it is dropped.
        let written = own_pages(&compiler.0);
        let page = (constants.iter())
            .flat_map(|pages| pages.clone().step_by(page_size() as usize))
            .find(|page| !written.contains(page))
            .unwrap();
        // The page is the file's and in use, as one a compile reads for the first time is, and Linux
        // does not drop it before the pass.
        let use_it = || {
            let first = std::ptr::with_exposed_provenance::<u8>(page);
            // SAFETY: a whole page of the library's constants, which stays loaded.
            let unlocked = unsafe { libc::munlock(first.cast(), page_size() as usize) };
            assert_eq!(unlocked, 0, "{}", Error::last_os_error());
            drop_page(page);
            if !lock(&(page..page + page_size() as usize)) {
                // SAFETY: that page, which is readable: the read brings it back from the file.
                unsafe { first.read_volatile() };
            }
        };
        let pass = || {
            let loaded = std::fs::read_to_string("/proc/self/maps").unwrap();
            keep_used(&loaded, &BTreeSet::new()).unwrap()
        };
        use_it();
        pass();
        assert!(own_pages(&compiler.0).contains(&page));

        use_it();
        assert!(!own_pages(&compiler.0).contains(&page));
        let passed = AtomicBool::new(false);
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                start.wait();
                pass();
                passed.store(true, Ordering::Relaxed);
            });
            let loader = crate::core::testkit::loader::hold();
            start.wait();
            // Asked of a flag: this thread's first wait on a channel would wait for the loader.
            let without = (0..2000).any(|_| {
                std::thread::sleep(Duration::from_millis(5));
                passed.load(Ordering::Relaxed)
            });
            drop(loader);
            assert!(without, "the pass waits for the loader");
        });
        assert!(own_pages(&compiler.0).contains(&page));
        assert_eq!(run(compiler.1), 0x1234);
        std::fs::remove_dir_all(&folder).unwrap();
        eprintln!("without the loader");
    }

    /// A library that was loaded by a link's name is held with no file opened: the loader would wait
    /// for the disk with its lock held.
    #[test]
    fn a_library_is_held_with_no_file_opened() {
        let folder = std::env::temp_dir().join(format!("rvg-link-{}", std::process::id()));
        let [library] = loaded_as(&folder, ["libreal.so.1"]);
        let (moved, link) = (folder.join("liblink.so.1.0"), folder.join("liblink.so.1"));
        std::fs::copy(&library.0, &moved).unwrap();
        std::os::unix::fs::symlink(&moved, &link).unwrap();
        let name = |path: &std::path::Path| CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: a library of glibc's in a file of its own, by its link's name.
        let handle = unsafe { libc::dlopen(name(&link).as_ptr(), libc::RTLD_NOW) };
        assert!(!handle.is_null());

        // SAFETY: a watch of the file on a queue of its own.
        let opens = unsafe {
            let queue = libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC);
            assert!(queue >= 0);
            let file = name(&moved);
            assert!(libc::inotify_add_watch(queue, file.as_ptr(), libc::IN_OPEN) >= 0);
            std::os::fd::OwnedFd::from_raw_fd(queue)
        };
        let mut opens = File::from(opens);
        let held = hold(moved.to_str().unwrap());
        assert!(held.is_some());
        let opened = std::io::Read::read(&mut opens, &mut [0; 256]).unwrap_err();
        assert_eq!(opened.kind(), std::io::ErrorKind::WouldBlock);
        File::open(&moved).unwrap();
        assert!(std::io::Read::read(&mut opens, &mut [0; 256]).unwrap() > 0);

        // It stays loaded for as long as it is held, and no longer.
        // SAFETY: the handle dlopen gave.
        assert_eq!(unsafe { libc::dlclose(handle) }, 0);
        assert!(hold(moved.to_str().unwrap()).is_some());
        drop(held);
        assert!(hold(moved.to_str().unwrap()).is_none());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Where the kernel refuses the write, the library stays pages of its file and runs on.
    #[test]
    fn a_refused_write_back_leaves_the_file_s_pages() {
        if std::env::var_os(CHILD).is_none() {
            let (passed, stderr) = in_a_child("a_refused_write_back_leaves_the_file_s_pages");
            return assert!(passed && stderr.contains("refused"), "{stderr}");
        }
        let folder = std::env::temp_dir().join(format!("rvg-code-{}", std::process::id()));
        let pair = a_loaded_pair(&folder);
        let own = || pair.each_ref().map(|(path, _)| kib_of(path, "r-")[2]);
        let before = own();
        let unwritable = File::open("/proc/self/mem").unwrap();
        let error = write_back(pair[0].1, CODE_AND_CONSTANTS, &unwritable).unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EBADF));
        assert_eq!(own(), before);
        for (_, function) in &pair {
            assert_eq!(run(*function), 0x1234);
        }
        std::fs::remove_dir_all(&folder).unwrap();
        eprintln!("refused");
    }

    /// The libraries that are kept: the one that holds the function, and with one of NVIDIA's the
    /// other of its pair, however many mappings each has, and no other of NVIDIA's.
    #[test]
    fn a_library_of_nvidia_s_is_kept_with_its_pair() {
        let maps = "1000-2000 r--p 00000000 00:22 1      /usr/lib/libGLX_nvidia.so.620\n\
                    2000-3000 r-xp 00001000 00:22 1      /usr/lib/libGLX_nvidia.so.620\n\
                    3000-4000 rwxp 00000000 00:00 0 \n\
                    4000-5000 r-xp 00000000 00:22 2      /usr/lib/libnvidia-glcore.so.620\n\
                    5000-6000 rwxp 00001000 00:22 2      /usr/lib/libnvidia-glcore.so.620\n\
                    6000-7000 r-xp 00002000 00:22 2      /usr/lib/libnvidia-glcore.so.620\n\
                    7000-8000 r-xp 00000000 00:22 3      /usr/lib/libnvidia-eglcore.so.620\n\
                    8000-9000 r-xp 00000000 00:22 4      /usr/lib/libvulkan_radeon.so\n";
        let pair = [
            "/usr/lib/libGLX_nvidia.so.620",
            "/usr/lib/libnvidia-glcore.so.620",
        ];
        assert_eq!(libraries(maps, 0x2800), pair);
        assert_eq!(libraries(maps, 0x4800), [pair[1], pair[0]]);
        assert_eq!(libraries(maps, 0x8800), ["/usr/lib/libvulkan_radeon.so"]);
        assert!(libraries(maps, 0x3800).is_empty() && libraries(maps, 0x9000).is_empty());
        assert_eq!(
            unwritable(maps, pair[0], CODE_AND_CONSTANTS),
            [0x1000..0x2000, 0x2000..0x3000]
        );
        assert_eq!(
            unwritable(maps, pair[1], CODE_AND_CONSTANTS),
            [0x4000..0x5000, 0x6000..0x7000]
        );
    }

    /// The bytes that became writable, or went, are those no unwritable mapping holds any more.
    #[test]
    fn the_code_that_changed_meanwhile_is_counted() {
        let before = [0x1000..0x5000, 0x8000..0x9000];
        assert_eq!(missing(&before, &before), 0);
        // One mapping split in three, whose middle one became writable.
        let split = [0x1000..0x2000, 0x3000..0x5000, 0x8000..0x9000];
        assert_eq!(missing(&before, &split), 0x1000);
        assert_eq!(missing(&before, &[]), 0x5000);
    }

    /// The driver's library is kept on every card, NVIDIA's too: all of the pages that hold its
    /// function are the process's own, and it draws and ends its device as before.
    #[test]
    fn the_driver_s_code_is_kept_on_vulkan() {
        let platform = crate::rt_platform::RtPlatform::new();
        let device = platform.system_default_device();
        let device = device.expect("an rt device on the GPU it holds");
        let function = device.driver_function();
        let holder = mapping_of(function).1;
        let kept = keep_library(function).unwrap();
        assert!(kept > 1 << 20, "{kept} bytes");
        if let (protection, Some(path)) = mapping_of(function) {
            assert_eq!(
                (protection.as_str(), Some(&path)),
                ("r-xp", holder.as_ref())
            );
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
            for path in libraries(&maps, function) {
                let [size, resident, own] = kib_of(path, "r-");
                assert_eq!((resident, own), (size, size), "{path}");
            }
        }
        drop(device);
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
