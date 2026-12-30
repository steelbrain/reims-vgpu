//! The OS services: core's threads, clocks and host VM, each OS's own behind one facade
//! (`OsClock`, `OsThreads`, `OsVm`).
//!
//! - **macOS** (`os/macos.rs`): the system's threads, clocks, Mach VM and autorelease pool, and
//!   the Objective-C message layer the window's AppKit side sends through (`msg`).
//! - **Linux** (`os/linux.rs`): the clocks (`CLOCK_BOOTTIME`, `CLOCK_REALTIME`), threads, and a
//!   host VM over `mmap` that makes views of the guest's pages by mapping their files (the backing
//!   table).
//!
//! - **Windows** (`os/windows.rs`): the clocks, threads, and a host VM over views of
//!   pagefile-backed sections, whose views of the guest's pages map the sections the backing
//!   table names.
//!
//! A display's window presents through a swapchain over the window system's Vulkan extensions
//! (`wsi.rs`), each OS naming its own surface extensions. The user's cache directory, where the
//! library keeps what later processes reuse, is each OS's own too ([`user_cache_directory`]), and
//! so is how a pipeline compile's helper process is capped and ended (`compile_helper.rs`), and
//! what follows a pipeline make ([`make_ended`]: on Linux, the code it ran kept in memory,
//! `os/linux/code.rs`, and with glibc the heap a heavy one left free handed back,
//! `os/linux/heap_trim.rs`; nothing elsewhere).

/// Pipeline compiles in a helper process, capped and ended with the library's process
/// (`os/compile_helper.rs`).
pub(crate) mod compile_helper;
/// The host's free memory beside the guest's RAM, in bytes, less what of that RAM is not resident
/// yet; `None` where the OS does not say. The compile helpers' processes are admitted by it, and
/// the compile pool's compute creates in the VM's process (`reims-vgpu`'s `graphics::compile`).
pub fn free_memory_beside_guest() -> Option<u64> {
    compile_helper::room_of_host()
}
/// What the host can give now, in bytes, the guest's RAM not resident yet included, so never less
/// than [`free_memory_beside_guest`], and read at once; `None` where the OS does not say.
pub fn free_memory() -> Option<u64> {
    compile_helper::free_memory()
}
/// What the host has available now, in bytes, whatever caps the process (Linux's `MemAvailable`):
/// for a line that says how full the host was; `None` where the OS does not say.
pub(crate) fn available_memory() -> Option<u64> {
    compile_helper::available_memory()
}
/// The host's physical memory, in bytes; `None` where the OS does not say.
pub fn host_memory() -> Option<u64> {
    compile_helper::host_memory()
}
/// What a VM leaves a host of `host` bytes of memory for itself, past the guest's RAM: 2 GiB and a
/// sixteenth, or 2 GiB where the OS does not say. The one figure of what a device whose GPU shares
/// the host's memory may hold (`rt_platform::device`) and of the host's copies of a program's pages
/// (`reims-vgpu`'s `graphics::decode::surface_pages::copy_room`).
pub fn kept_for_host(host: Option<u64>) -> u64 {
    (2 << 30) + (host.unwrap_or(0) >> 4)
}
/// The longest a pipeline compile's helper process may run, its time cap: also the most the
/// device's reset waits for the GPU work committed before it (`reims-vgpu`'s graphics device's
/// settle).
pub use compile_helper::TIME_MOST as COMPILE_HELPER_TIME_MOST;
#[cfg(any(target_os = "linux", windows))]
mod files;
mod helper_work;
#[cfg(unix)]
mod home;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;
mod wsi;

#[cfg(target_os = "linux")]
use linux as host_os;
#[cfg(target_os = "macos")]
use macos as host_os;
#[cfg(windows)]
use windows as host_os;

use std::path::PathBuf;
use std::sync::Arc;

/// Whether the system ended every thread of the process but this one, at its exit, and what one
/// writes on stderr then (`os/windows/exit.rs`).
#[cfg(windows)]
pub(crate) use host_os::{threads_ended, write_stderr};
/// Whether the system ended every thread of the process but this one before the exit handlers run:
/// never here, where they run while the others go on.
#[cfg(not(windows))]
pub(crate) fn threads_ended() -> bool {
    false
}
/// Writes `bytes` on stderr, in one write where the file takes them so. What it does not take is
/// lost: there is nowhere else to say it.
#[cfg(not(windows))]
pub(crate) fn write_stderr(bytes: &[u8]) {
    let _ = std::io::Write::write_all(&mut std::io::stderr(), bytes);
}
/// Work other than a compile in the library's helper program (`os/helper_work.rs`).
pub use helper_work::{HelperProcess, HelperWork, ask_helper};

#[cfg(unix)]
use home::cache_directory as host_cache_directory;
#[cfg(windows)]
use host_os::cache_directory as host_cache_directory;

#[cfg(windows)]
pub(crate) use host_os::bring_in;

/// The guest's RAM named to the room the compile helpers run side by side in
/// (`os/compile_helper.rs`), while a device made over it lives.
pub use compile_helper::{GuestRamHeld, hold_guest_ram};
/// A graphics device's region in a shared mapping of a memfd of the library's, registered in the
/// backing table, so a device that takes no pointer to it imports dma-bufs of its pages, on Linux
/// (`os/linux/vm.rs`).
#[cfg(target_os = "linux")]
pub use host_os::RegionMemory;
#[cfg(all(test, target_os = "linux"))]
pub(crate) use host_os::Scattered;
#[cfg(test)]
pub(crate) use host_os::allocate_aliasable;
/// The calling thread, one on the guest's wake path, asks for the user-initiated QoS class, the
/// walk threads' own, on macOS, which takes no request for a thread's CPU slice
/// (`os/macos/hints.rs`, "The wake path").
#[cfg(target_os = "macos")]
pub use host_os::ask_wake_slice;
/// Maps the pages of a mapping of the GPU's memory before anybody writes there, on Linux, where a
/// first touch beside a make of the driver's can hold every thread of the process that asks for
/// the address space (`os/linux/first_touch.rs`).
#[cfg(target_os = "linux")]
pub(crate) use host_os::fault_in;
/// Asks for the wake slice for the process's threads of a name, on Linux (`os/linux/hints.rs`).
#[cfg(target_os = "linux")]
pub(crate) use host_os::give_wake_slice;
/// The program's code and constants, and those of the GPU driver, whose function is given, put in
/// memory of the process's own, which Linux does not drop as it drops pages of files, on a thread
/// of its own, once in the process (`os/linux/code.rs`); nothing on other hosts.
#[cfg(target_os = "linux")]
pub use host_os::keep_code_in_memory;
/// The code stays pages of its files on this host.
#[cfg(not(target_os = "linux"))]
pub fn keep_code_in_memory(_driver: usize) {}
/// [`keep_code_in_memory`] for the libraries of NVIDIA's video, each named by a function it holds,
/// each once in the process, from the guest's first use of video.
#[cfg(target_os = "linux")]
pub use host_os::keep_video_code_in_memory;
/// The code stays pages of its files on this host.
#[cfg(not(target_os = "linux"))]
pub fn keep_video_code_in_memory(_functions: &[usize]) {}
/// The calling thread keeps its whole name for the pacing line, which Linux cuts at 15 bytes
/// (`os/linux/thread_times.rs`).
#[cfg(target_os = "linux")]
pub(crate) use host_os::keep_thread_name;
/// A compile-pool make ended after `took` of wall time. On Linux the code it ran of the loaded
/// libraries is put in memory of the process's own, on a thread of its own, where the process keeps
/// its code there ([`keep_code_in_memory`], `os/linux/code.rs`); and with glibc, a make of 250 ms or
/// more is followed by a trim of the heap on another, which hands back to Linux the memory the
/// make's translation left free (`os/linux/heap_trim.rs`). Nothing on other hosts.
pub use host_os::make_ended;
/// The calling thread takes a name, for the system's tools and, on Linux, the pacing line, in place
/// of the one it was started with (`os/<os>/threads.rs`, `os/linux/thread_times.rs`).
pub(crate) use host_os::name_this_thread;
/// How many files the process may have open, which a dma-buf's import takes one of for as long as it
/// lives (`os/linux.rs`).
#[cfg(target_os = "linux")]
pub(crate) use host_os::open_file_limit;
/// The calling thread has the destructor of the thread-local variable that gives its whole name back
/// registered now, on Linux (`os/linux/thread_times.rs`; `crate::core::work::thread`).
#[cfg(target_os = "linux")]
pub(crate) use host_os::register_thread_name;
/// The calling thread, one on the guest's wake path, asks the scheduler for the shortest CPU slice
/// it grants, on Linux (`os/linux/hints.rs`, "The wake slice"); and the slice it asks.
#[cfg(target_os = "linux")]
pub use host_os::{WAKE_SLICE_NS, ask_wake_slice};
/// The calling thread's CPU slice, and those of the process's threads of a name, for the tests of
/// the threads that ask for the wake slice, on Linux (`os/linux/hints.rs`).
#[cfg(all(test, target_os = "linux"))]
pub(crate) use host_os::{own_slice, slices_of};
/// The calling thread, one on the guest's wake path, keeps its scheduling: Windows takes no
/// request for a thread's CPU slice.
#[cfg(windows)]
pub fn ask_wake_slice() {}
/// The CPU time of the calling thread, in nanoseconds, by which `rt_platform::overlap` tells a
/// slow make that waited from one that worked: `CLOCK_THREAD_CPUTIME_ID` on Linux and macOS
/// (`os/<os>/clock.rs`), `GetThreadTimes` on Windows (`os/windows/thread_times.rs`).
pub(crate) use host_os::thread_cpu_ns;
/// Each live thread of the process, its OS ID, name and CPU time, read at a host's ask for the
/// pacing line (`crate::pacing`): from `/proc/self/task` on Linux, with the Mach thread info calls
/// on macOS, and from a process thread snapshot and `GetThreadTimes` on Windows
/// (`os/<os>/thread_times.rs`).
pub(crate) use host_os::thread_times;
/// How many milliseconds the host's CPU was throttled for heat since the call before, as Linux counts
/// it for Intel's CPUs (`os/linux/throttle.rs`); 0 where it does not say.
#[cfg(target_os = "linux")]
pub use host_os::throttled_for_heat_ms;
/// This OS is not asked.
#[cfg(not(target_os = "linux"))]
pub fn throttled_for_heat_ms() -> u64 {
    0
}
/// How many milliseconds the guest's CPUs waited for one of the host's since the call before, all
/// together, as Linux counts it for QEMU's threads (`os/linux/vcpu_waits.rs`); `None` where it does
/// not say.
#[cfg(target_os = "linux")]
pub use host_os::vcpus_waited_ms;
/// This OS is not asked.
#[cfg(not(target_os = "linux"))]
pub fn vcpus_waited_ms() -> Option<u64> {
    None
}
/// The clock of the host's CPU that each of QEMU's vCPU threads last ran on, in percent of that
/// CPU's highest, from files the other opens and keeps open (`os/linux/vcpu_clock.rs`).
#[cfg(target_os = "linux")]
pub use host_os::{each_vcpu_clock, open_vcpu_clocks};
/// This OS is not asked.
#[cfg(not(target_os = "linux"))]
pub fn open_vcpu_clocks() {}
/// This OS is not asked.
#[cfg(not(target_os = "linux"))]
pub fn each_vcpu_clock(_take: impl FnMut(u32)) {}
/// The views mapped from their files as more than one dma-buf holds, and the most runs of one, on
/// Linux (`os/linux/import.rs`).
#[cfg(target_os = "linux")]
pub(crate) use host_os::views_past_one_dma_buf;
/// Whether views are mapped from their files for the imports of their pages, and whether those
/// more than one dma-buf holds are, on Linux, and those settings cleared for a test while it
/// holds them (`os/linux/import.rs`).
#[cfg(all(test, target_os = "linux"))]
pub(crate) use host_os::{FreshImports, imports_need_files, several_dma_bufs_refused};
pub use host_os::{
    GuestMemoryLease, OsClock, OsThreads, OsVm, default_driver_sizes, default_registry_id,
    host_version, install_process_services, lease_guest_memory,
};
/// Dma-bufs of host memory lent to a device outside the runtime, and that memory mapped from its
/// files for one that pins a pointer's pages, held so while it does, on Linux
/// (`os/linux/device_lend.rs`).
#[cfg(target_os = "linux")]
pub use host_os::{
    LendRefusal, LentDmaBuf, MappingsHeld, dma_buf_of_host, hold_mappings, map_for_pointer,
    mappings_held,
};
#[cfg(test)]
pub(crate) use host_os::{PAGE, mapped, writable};
/// Whether some of a range's pages lie in a view mapped through a dma-buf, which no kernel pin
/// takes, as the rt platform asks before it hands rt their pointer, and dma-bufs of a range's
/// pages cut for rt to bind behind one buffer where one dma-buf does not hold them, on Linux
/// (`os/linux/device_lend.rs`). And one dma-buf of several imports' pages, and how many runs of
/// file pages a range is.
#[cfg(target_os = "linux")]
pub(crate) use host_os::{dma_buf_of_members, dma_bufs_of_host, runs_behind, through_dma_bufs};
/// The settings, from the rt platform's device as it is made and at rt's first refusal of a
/// view's one dma-buf, of views mapped from their files for the imports of their pages, on Linux
/// (`os/linux/import.rs`).
#[cfg(target_os = "linux")]
pub(crate) use host_os::{learn_dma_buf_granule, views_need_files};
/// The Objective-C runtime's autorelease pool, pushed and popped around each unit of work
/// ([`crate::core::work::Pool`]), on macOS (`os/macos.rs`).
#[cfg(target_os = "macos")]
pub(crate) use macos::{pool_pop, pool_push};
/// An autorelease pool's push: nothing where no Objective-C runs, its token null.
#[cfg(not(target_os = "macos"))]
pub(crate) fn pool_push() -> *mut std::ffi::c_void {
    std::ptr::null_mut()
}
/// An autorelease pool's pop: nothing where no Objective-C runs.
#[cfg(not(target_os = "macos"))]
pub(crate) fn pool_pop(_token: *mut std::ffi::c_void) {}
/// A window that is never shown, which the tests of a window's swapchain present to on Windows
/// (`os/windows/hidden_window.rs`).
#[cfg(all(test, windows))]
pub(crate) use host_os::HiddenWindow;
/// Whether a window waits no longer for its frames than it must on this OS.
pub(crate) use host_os::SHORT_WAITS;
/// The Objective-C message layer the window's AppKit side sends through, on macOS
/// (`os/macos/msg.rs`).
#[cfg(target_os = "macos")]
pub use macos::msg;
/// What the library's choice of device reads of one physical device, from an instance of the
/// caller's (the rt platform's, `crate::rt_platform`).
pub(crate) use wsi::seen;
/// The window system's extensions of the rt platform's instance and device
/// (`crate::rt_platform::device`).
pub(crate) use wsi::{PRESENT_WAIT, rt_instance_extensions, rt_present_fences};

/// The rt platform's instance with `extensions`: on macOS with the Vulkan driver the platform
/// runs there, Mesa's KosmicKrisp, which the process loads (`os/macos/rt_driver.rs`); elsewhere
/// rt's `Instance::new`, over the drivers the host's loader finds.
#[cfg(target_os = "macos")]
pub(crate) use macos::rt_instance;
/// The rt platform's instance with `extensions`: on macOS with the Vulkan driver the platform
/// runs there, Mesa's KosmicKrisp, which the process loads (`os/macos/rt_driver.rs`); elsewhere
/// rt's `Instance::new`, over the drivers the host's loader finds.
#[cfg(not(target_os = "macos"))]
pub(crate) fn rt_instance(
    extensions: &[&std::ffi::CStr],
) -> Result<metal2vulkan_runtime::Instance, metal2vulkan_runtime::Error> {
    metal2vulkan_runtime::Instance::new(extensions)
}

/// The user's cache directory, where the library keeps for the host's later processes what they
/// would otherwise work out again: the shader cache and its device checks ([`cache_directory`]),
/// each in a directory of its own in it. `.cache` under `HOME` on Linux and macOS (`os/home.rs`), and none where `HOME` is not set; on Windows
/// `reims-vgpu` in the user's local application data folder (`os/windows/app_data.rs`), which a
/// process has whatever its environment, as a QEMU started outside MSYS2's shell has no `HOME`.
/// In a test build, the directory `TESTS_CACHE_DIRECTORY` names where it is set, and else, on a
/// local copy of metal2vulkan, one of the test program's own (`local_copy_s_cache`).
pub fn user_cache_directory() -> Option<PathBuf> {
    #[cfg(any(test, feature = "testkit"))]
    if let Some(dir) = std::env::var_os(TESTS_CACHE_DIRECTORY) {
        return Some(PathBuf::from(dir));
    }
    #[cfg(any(test, feature = "testkit"))]
    if let Some(dir) = local_copy_s_cache() {
        return Some(dir);
    }
    host_cache_directory()
}

/// The user cache directory of a test program built on a local copy of metal2vulkan
/// (docs/development.md): beside the program, named for its build. The shader cache's key holds
/// metal2vulkan's version, which a changed copy keeps, so in the directory every test shares the
/// copy would read shaders of other code, and leave its own there. `None` on the pinned commit.
#[cfg(any(test, feature = "testkit"))]
fn local_copy_s_cache() -> Option<PathBuf> {
    let lock = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock");
    if !names_a_local_copy(&std::fs::read_to_string(lock).ok()?) {
        return None;
    }
    let program = std::env::current_exe().ok()?;
    let built = program.metadata().ok()?.modified().ok()?;
    let built = built.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    Some(program.with_extension(format!("{built}.cache")))
}

/// Whether `lock`, a `Cargo.lock` as a build writes it, takes metal2vulkan's runtime from a
/// directory: a package of a git repository has its `source`.
#[cfg(any(test, feature = "testkit"))]
fn names_a_local_copy(lock: &str) -> bool {
    lock.split("[[package]]").any(|package| {
        package.contains("name = \"metal2vulkan-runtime\"") && !package.contains("source = \"git+")
    })
}

/// The library's cache directory, [`CACHE`] in the user's cache directory
/// ([`user_cache_directory`]): the device checks' `device-checks` (the host video's checks of its
/// driver). `None` where the OS names no user cache directory (on Linux and macOS, where `HOME` is
/// not set).
pub fn cache_directory() -> Option<PathBuf> {
    Some(user_cache_directory()?.join(CACHE))
}

/// The library's cache directory's name in the user's cache directory ([`cache_directory`]).
#[cfg(not(any(test, feature = "testkit")))]
const CACHE: &str = "reims-vgpu-vulkan";

/// A test build's cache directory, the tests' own: this crate's unit tests', and every crate's
/// tests', which turn on its `testkit` feature (only dev-dependencies do, `cargo xtask check`).
/// The tests write nothing into the one the library's hosts share, nor read the device checks kept
/// there.
#[cfg(any(test, feature = "testkit"))]
const CACHE: &str = "reims-vgpu-vulkan-tests";

/// The variable that names a test build's user cache directory ([`user_cache_directory`]), for a
/// test's child process that starts with nothing kept, as a user's first boot does: on Windows the
/// directory is not under `HOME`, so a new `HOME` does not move it.
#[cfg(any(test, feature = "testkit"))]
pub const TESTS_CACHE_DIRECTORY: &str = "RVG_TESTS_CACHE_DIRECTORY";

/// A file of the host's that memory is a shared mapping of, as the library holds it: an open
/// descriptor on Linux and macOS.
#[cfg(unix)]
pub type HostFile = std::os::fd::OwnedFd;
/// A file of the host's that memory is a shared mapping of, as the library holds it: a handle of
/// a section on Windows (`CreateFileMappingW`), whose views the memory is.
#[cfg(windows)]
pub type HostFile = std::os::windows::io::OwnedHandle;

/// One range of the guest's RAM as the host maps it, and the file behind it: `length` bytes at
/// `host`, a shared mapping (`MAP_SHARED`; a view on Windows) of `file` from byte `offset`. A device's lease of the
/// guest's RAM ([`lease_guest_memory`]) is made of these.
#[derive(Clone, Debug)]
pub struct GuestRamFile {
    /// The host address of the range's first byte.
    pub host: u64,
    /// The guest physical address of the range's first byte.
    pub guest: u64,
    /// The range's length in bytes.
    pub length: u64,
    /// The file.
    pub file: Arc<HostFile>,
    /// The file offset of the range's first byte.
    pub offset: u64,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::platform::os::vm::HostVm as _;

    /// A lock file with no git source for metal2vulkan's runtime names a local copy of it, whose
    /// tests keep a cache of their own, and one with the pin's source doesn't.
    #[test]
    fn a_local_copy_of_the_runtime_is_told_by_the_lock_file() {
        let lock = |source| {
            format!(
                "[[package]]\nname = \"log\"\n\n[[package]]\nname = \"metal2vulkan-runtime\"\n\
                 version = \"0.2.0\"\n{source}dependencies = [\n \"ash\",\n]\n"
            )
        };
        assert!(names_a_local_copy(&lock("")));
        assert!(!names_a_local_copy(&lock(
            "source = \"git+https://example.com/m?rev=1#1\"\n"
        )));
    }

    /// The tests' page is the host's
    #[test]
    fn the_tests_page_is_the_hosts() {
        assert_eq!(OsVm::new().page_size(), PAGE);
    }

    /// Each call takes whole pages as Mach's does, which this checks on macOS (measured on the M3
    /// Max, macOS 27.0.1): a remap takes its length rounded up to whole pages from the page
    /// of its address, its source from the page of its first byte, though the bytes run into the
    /// next page, and answers the target's page; a
    /// protect and a deallocate take every page the bytes touch; a call of no bytes off a page's
    /// start changes nothing, a remap's refused as an invalid argument
    #[test]
    fn the_vm_spans_its_calls_as_mach_does() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::{HostAddr, KernReturn, VmProt};

        let vm = OsVm::new();
        let page = vm.page_size();
        let at = |base: HostAddr, i: u64| base.wrapping_add(i * page);
        // Four pages that a view can be made of, page `i` filled with `first + i`.
        let pages = |first: u8| {
            let base = allocate_aliasable(4 * page).unwrap();
            for (i, byte) in (0..4).zip(first..) {
                // SAFETY: the page just allocated, readable and writable.
                unsafe {
                    at(base, i)
                        .as_ptr::<u8>()
                        .write_bytes(byte, page.to_usize())
                };
            }
            base
        };
        // The first byte of each page.
        let bytes = |base: HostAddr| -> Vec<u8> {
            // SAFETY: the test's pages, mapped readable.
            (0..4)
                .map(|i| unsafe { at(base, i).as_ptr::<u8>().read_volatile() })
                .collect()
        };
        let near_the_end = page - 0x80;

        let (source, target) = (pages(0x10), pages(0xb0));
        let into_page_1 = at(target, 1).wrapping_add(near_the_end);
        let remapped =
            vm.remap_shared_overwrite(into_page_1, source.wrapping_add(near_the_end), page);
        assert_eq!(remapped, Ok(at(target, 1)));
        assert_eq!(
            bytes(target),
            [0xb0, 0x10, 0xb2, 0xb3],
            "a remap of a page's length"
        );
        let remapped =
            vm.remap_shared_overwrite(target, source.wrapping_add(near_the_end), page + 1);
        assert_eq!(remapped, Ok(target));
        assert_eq!(
            bytes(target),
            [0x10, 0x11, 0xb2, 0xb3],
            "and of a byte more"
        );

        vm.protect_max(target.wrapping_add(near_the_end), 0x100, VmProt::READ)
            .unwrap();
        let writable_pages: Vec<bool> = (0..4).map(|i| writable(at(target, i), page)).collect();
        assert_eq!(writable_pages, [false, false, true, true], "a protect");
        let freed = pages(0xa0);
        assert!(
            vm.deallocate(freed.wrapping_add(near_the_end), 0x100)
                .is_success()
        );
        let mapped_pages: Vec<bool> = (0..4).map(|i| mapped(at(freed, i))).collect();
        assert_eq!(mapped_pages, [false, false, true, true], "a deallocate");

        let off = at(target, 2).wrapping_add(0x80);
        assert_eq!(
            vm.remap_shared_overwrite(off, source, 0),
            Err(KernReturn(4))
        );
        vm.protect_max(off, 0, VmProt::NONE).unwrap();
        assert!(vm.deallocate(off, 0).is_success());
        assert_eq!(bytes(target)[2], 0xb2, "no bytes: the page as it was");
        assert!(mapped(at(target, 2)) && writable(at(target, 2), page));

        for base in [freed, source, target] {
            assert!(vm.deallocate(base, 4 * page).is_success());
        }
    }
}
