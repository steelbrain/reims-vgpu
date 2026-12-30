//! The OS services on Windows: the clocks ([`WindowsClock`]), threads ([`WindowsThreads`]), Mach
//! VM's calls over views of pagefile-backed sections ([`WindowsVm`]), whose views of the guest's
//! pages map the sections the backing table names (`crate::os`'s `files`), what the window
//! system's Vulkan extensions take here (`crate::os`'s `wsi`: the Win32 surface), and the user's
//! cache directory (`app_data`). No Objective-C runs here, so core's autorelease
//! pools do nothing.

mod app_data;
mod clock;
mod exit;
#[cfg(test)]
mod hidden_window;
mod hints;
mod lease;
mod thread_times;
mod threads;
mod vm;

use std::ffi::CStr;

pub use clock::WindowsClock;
pub use lease::{GuestMemoryLease, lease_guest_memory};
pub use threads::WindowsThreads;
pub(crate) use threads::name_this_thread;
pub use vm::WindowsVm;

pub(crate) use app_data::cache_directory;
pub(crate) use exit::{threads_ended, write_stderr};
#[cfg(test)]
pub(crate) use hidden_window::HiddenWindow;
pub(crate) use thread_times::{thread_cpu_ns, thread_times};
#[cfg(test)]
pub(crate) use vm::allocate_aliasable;
pub(crate) use vm::bring_in;
#[cfg(test)]
pub(crate) use vm::section;
#[cfg(test)]
pub(crate) use vm::tests::{PAGE, mapped, writable};

/// The instance's surface extensions a display's window may present over, besides
/// `VK_KHR_surface`, each asked for where the loader lists it (`crate::os`'s `wsi`): Win32's.
pub(crate) const WINDOW_SURFACE_EXTENSIONS: [&CStr; 1] = [ash::khr::win32_surface::NAME];

/// Whether a display's window waits no longer for its frames than it must: with FIFO its queue of
/// frames is kept short (`crate::swapchain`'s module doc, "The queue in FIFO"), and a window of a
/// new size waits for none of the old size's.
pub(crate) const SHORT_WAITS: bool = true;

/// The clocks.
pub type OsClock = WindowsClock;
/// The threads.
pub type OsThreads = WindowsThreads;
/// Mach VM's calls.
pub type OsVm = WindowsVm;

/// Installs what the process's platform needs before it runs, once: nothing on Windows. A view
/// holds its section's handle where Linux's holds a file open, and Windows has no soft limit on a
/// process's handles to raise, as Linux has on its open files.
pub fn install_process_services() {}

/// A compile-pool make ended after `took` of wall time: nothing on Windows. Handing back the heap
/// a heavy make left free is glibc's on Linux (`os/linux/heap_trim.rs`); Windows' allocator
/// differs, and is out of its scope.
pub fn make_ended(_took: std::time::Duration) {}

/// The host's system as a lost device's lines name it: Windows with its version and build,
/// `Windows 10.0.26200`, which Windows 11's is too, from the kernel's own answer: `GetVersionEx`
/// tells a program with no manifest an older one (Microsoft's documentation of both).
pub fn host_version() -> String {
    use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
    use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;
    let mut version = OSVERSIONINFOW {
        dwOSVersionInfoSize: u32::try_from(size_of::<OSVERSIONINFOW>()).unwrap_or_default(),
        ..OSVERSIONINFOW::default()
    };
    // SAFETY: a live out-parameter whose size it names.
    unsafe { RtlGetVersion(&raw mut version) };
    format!(
        "Windows {}.{}.{}",
        version.dwMajorVersion, version.dwMinorVersion, version.dwBuildNumber
    )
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
