//! The OS services on Linux: the clocks ([`LinuxClock`]), threads ([`LinuxThreads`]), Mach VM's
//! calls over `mmap` ([`LinuxVm`]), whose views of the guest's pages map the files the backing
//! table names (`files`), dma-bufs of host memory lent to the device (`device_lend`), what
//! the window system's Vulkan extensions take here (`crate::os`'s `wsi`: the surface
//! extensions), the heap a heavy pipeline make left free handed back to Linux (`heap_trim`),
//! the program's code kept in memory (`code`), the pages of the GPU's memory mapped ahead of
//! their first use (`first_touch`), and whose work the kernel ended as it reset a GPU
//! (`gpu_resets`). No Objective-C runs here, so core's autorelease pools do nothing.

mod budget;
mod clock;
mod code;
mod device_lend;
mod dma_buf;
mod first_touch;
mod gpu_resets;
mod heap_trim;
mod hints;
mod import;
mod lease;
mod thread_times;
mod threads;
mod throttle;
mod vcpu_clock;
mod vcpu_waits;
mod vm;

use std::ffi::CStr;
use std::time::Duration;

pub use clock::LinuxClock;
pub(crate) use clock::thread_cpu_ns;
pub use code::{keep_code_in_memory, keep_video_code_in_memory};
pub use device_lend::{
    LendRefusal, LentDmaBuf, MappingsHeld, dma_buf_of_host, hold_mappings, map_for_pointer,
    mappings_held,
};
pub(crate) use device_lend::{dma_buf_of_members, dma_bufs_of_host, runs_behind, through_dma_bufs};
#[cfg(test)]
pub(crate) use dma_buf::scattered::Scattered;
pub(crate) use first_touch::fault_in;
pub(crate) use hints::give_wake_slice;
pub use hints::{WAKE_SLICE_NS, ask_wake_slice};
#[cfg(test)]
pub(crate) use hints::{own_slice, slices_of};
#[cfg(test)]
pub(crate) use import::{FreshImports, imports_need_files, several_dma_bufs_refused};
pub(crate) use import::{learn_dma_buf_granule, views_need_files, views_past_one_dma_buf};
pub use lease::{GuestMemoryLease, lease_guest_memory};
pub(crate) use thread_times::{
    keep_thread_name, name_this_thread, register_thread_name, thread_times,
};
pub use threads::LinuxThreads;
pub use throttle::throttled_for_heat_ms;
pub use vcpu_clock::{each_vcpu_clock, open_vcpu_clocks};
pub use vcpu_waits::vcpus_waited_ms;
pub use vm::{LinuxVm, RegionMemory};

#[cfg(test)]
pub(crate) use vm::allocate_aliasable;
#[cfg(test)]
pub(crate) use vm::tests::{PAGE, mapped, writable};

/// The instance's surface extensions a display's window may present over, besides
/// `VK_KHR_surface`, each asked for where the loader lists it (`crate::os`'s `wsi`): Wayland's,
/// XCB's and Xlib's, so a window opens over whichever the window library picks.
pub(crate) const WINDOW_SURFACE_EXTENSIONS: [&CStr; 3] = [
    ash::khr::wayland_surface::NAME,
    ash::khr::xcb_surface::NAME,
    ash::khr::xlib_surface::NAME,
];

/// Whether a display's window waits no longer for its frames than it must: with FIFO its queue of
/// frames is kept short (`crate::swapchain`'s module doc, "The queue in FIFO"), and a window of a
/// new size waits for none of the old size's.
pub(crate) const SHORT_WAITS: bool = true;

/// A compile-pool make ended after `took` of wall time: a trim of the heap follows a heavy one
/// (`heap_trim.rs`), and what it ran of the libraries' code stays in memory (`code.rs`).
pub fn make_ended(took: Duration) {
    heap_trim::make_ended(took);
    code::compile_ended();
}

/// The clocks.
pub type OsClock = LinuxClock;
/// The threads.
pub type OsThreads = LinuxThreads;
/// Mach VM's calls.
pub type OsVm = LinuxVm;

/// Installs what the process's platform needs before it runs, once: the soft limit of open files
/// raised to the hard limit, as each range a view can be made of holds a file open
/// (`memfd_create`). A limit left lower is logged. And each reset of a GPU is told from now on
/// (`gpu_resets`).
pub fn install_process_services() {
    static RAISED: std::sync::Once = std::sync::Once::new();
    RAISED.call_once(|| {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `limit` is a valid rlimit to fill and then to set.
        let raised = unsafe {
            libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) == 0
                && (limit.rlim_cur >= limit.rlim_max || {
                    limit.rlim_cur = limit.rlim_max;
                    libc::setrlimit(libc::RLIMIT_NOFILE, &limit) == 0
                })
        };
        if !raised {
            log::warn!(
                "the open-file limit stays where it is ({}): {}",
                limit.rlim_cur,
                std::io::Error::last_os_error()
            );
        }
        gpu_resets::tell();
    });
}

/// How many files the process may have open now (`RLIMIT_NOFILE`'s soft limit); 1,024, Linux's own
/// default, where the kernel does not say.
pub(crate) fn open_file_limit() -> u64 {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid rlimit to fill.
    match unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } {
        0 => limit.rlim_cur,
        _ => 1024,
    }
}

/// The host's system as a lost device's lines name it: Linux with its kernel's release, `Linux
/// 7.3.8-1-cachyos`, and `Linux` alone where /proc tells none. Not the host's name.
pub fn host_version() -> String {
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    format!("Linux {}", release.trim()).trim_end().to_owned()
}

/// The registry ID the platform answers for the runtime's default device in place of its own:
/// none, as there is no Metal here to ask, so the runtime's own stands.
pub fn default_registry_id() -> Option<u64> {
    None
}

/// The FP configs Metal answers for the device [`default_registry_id`]
/// names: none, as there is no Metal here to ask.
pub fn default_driver_sizes() -> [Option<u64>; 3] {
    [None; 3]
}
