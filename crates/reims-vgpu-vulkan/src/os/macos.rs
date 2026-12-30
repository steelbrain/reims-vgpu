//! The OS services on macOS: core's threads ([`threads`]) and the scheduling hint of the graphics
//! device's walk threads and of those on the guest's wake path ([`hints`]), clocks ([`clock`]),
//! Mach VM ([`vm`]) and the Objective-C autorelease pool ([`pool_push`]); and the message layer
//! the Objective-C sends go through ([`msg`]), which the window's AppKit side uses too; and the rt
//! platform's instance on the Vulkan driver the platform runs on here ([`rt_driver`]).

mod clock;
mod hints;
pub mod msg;
mod rt_driver;
mod thread_times;
mod threads;
mod vm;

use std::ffi::{CStr, c_void};

use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol as _, ProtocolObject, Sel};
use objc2::{msg_send, sel};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

use crate::core::platform::os::vm::{HostAddr, HostVm as _, KernReturn};

use self::clock::MacClock;
pub(crate) use self::clock::thread_cpu_ns;
use self::threads::MacThreads;
use self::vm::MacVm;

pub use hints::ask_wake_slice;
pub(crate) use rt_driver::rt_instance;
pub(crate) use thread_times::thread_times;
pub(crate) use threads::name_this_thread;

/// The clocks: [`clock`]'s.
pub type OsClock = MacClock;
/// The threads: [`threads`]'.
pub type OsThreads = MacThreads;
/// Mach VM: [`vm`]'s.
pub type OsVm = MacVm;

/// Installs what the process's platform needs before it runs, once: nothing on macOS.
pub fn install_process_services() {}

/// `objc_autoreleasePoolPush()`: a token for [`pool_pop`].
pub(crate) fn pool_push() -> *mut c_void {
    // SAFETY: no preconditions; the token is popped on this thread by `pool_pop`.
    unsafe { objc2::ffi::objc_autoreleasePoolPush() }
}

/// `objc_autoreleasePoolPop(token)`: releases everything autoreleased since `token`'s push.
pub(crate) fn pool_pop(token: *mut c_void) {
    // SAFETY: `token` came from `pool_push` on this thread and has not been popped (core pops a
    // token once, and never one an outer pop already took).
    unsafe { objc2::ffi::objc_autoreleasePoolPop(token) }
}

/// The instance's surface extension a display's window presents over, besides `VK_KHR_surface`,
/// asked for where the loader lists it (`crate::os`'s `wsi`): `VK_EXT_metal_surface`, over the
/// window's `CAMetalLayer`.
pub(crate) const WINDOW_SURFACE_EXTENSIONS: [&CStr; 1] = [ash::ext::metal_surface::NAME];

/// Whether a display's window waits no longer for its frames than it must: with FIFO its queue of
/// frames is kept short (`crate::swapchain`'s module doc, "The queue in FIFO"), and a window of a
/// new size waits for none of the old size's: not here, where neither
/// has been seen on a screen.
pub(crate) const SHORT_WAITS: bool = false;

/// A compile-pool make ended after `took` of wall time: nothing on macOS. Handing back the heap a
/// heavy make left free is glibc's on Linux (`os/linux/heap_trim.rs`); macOS's allocator differs,
/// and is out of its scope.
pub fn make_ended(_took: std::time::Duration) {}

/// The host's system as a lost device's lines name it: `macOS 26.1`, and `macOS` alone where the
/// kernel tells no version (`kern.osproductversion`).
pub fn host_version() -> String {
    let mut text = [0u8; 32];
    let mut len = text.len();
    // SAFETY: `len` is the buffer's own length, and nothing is set.
    let told = unsafe {
        libc::sysctlbyname(
            c"kern.osproductversion".as_ptr(),
            text.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    let version = match CStr::from_bytes_until_nul(&text) {
        Ok(version) if told == 0 => version.to_string_lossy().into_owned(),
        _ => String::new(),
    };
    format!("macOS {version}").trim_end().to_owned()
}

/// `registryID` of the system default `MTLDevice` (`MTLCreateSystemDefaultDevice()`), asked
/// of Metal once, on the first call that finds a device: `None` where Metal has none. It is
/// the registry ID of the device KosmicKrisp runs the runtime's default device on where the Mac
/// has one GPU, as Metal's default and the runtime's are then the same GPU. (KosmicKrisp names
/// no `MTLDevice`: it lists no `VK_EXT_metal_objects`.)
pub fn default_registry_id() -> Option<u64> {
    static ID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(id) = ID.get() {
        return Some(*id);
    }
    let id = default_device().map(|d| msg::get("registryID", || d.registryID()))?;
    Some(*ID.get_or_init(|| id))
}

/// `MTLCreateSystemDefaultDevice()`: Metal's system default device, `None` where Metal has none.
fn default_device() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    msg::get(
        "MTLCreateSystemDefaultDevice()",
        MTLCreateSystemDefaultDevice,
    )
}

/// The value of `getter`, an `MTLDeviceSPI` getter of `d`, sent only where `d` responds to it,
/// else `None`.
fn device_spi<R>(
    d: &ProtocolObject<dyn MTLDevice>,
    getter: Sel,
    name: &'static str,
    get: impl FnOnce() -> R,
) -> Option<R> {
    msg::get("respondsToSelector:", || d.respondsToSelector(getter)).then(|| msg::get(name, get))
}

/// `halfFPConfig`, `singleFPConfig` and `doubleFPConfig` of the system default
/// `MTLDevice`, asked of Metal once: the answers of the GPU's own driver for the device
/// [`default_registry_id`] names, which no Vulkan query reports. `None` for each where Metal has
/// no device, or its device does not respond to it.
pub fn default_driver_sizes() -> [Option<u64>; 3] {
    static SIZES: std::sync::OnceLock<[Option<u64>; 3]> = std::sync::OnceLock::new();
    *SIZES.get_or_init(|| {
        default_device().map_or([None; 3], |d| {
            // SAFETY: each is a `Q@:` getter of `MTLDeviceSPI`, sent only where `d` responds.
            [
                device_spi(&d, sel!(halfFPConfig), "halfFPConfig", || unsafe {
                    msg_send![&*d, halfFPConfig]
                }),
                device_spi(&d, sel!(singleFPConfig), "singleFPConfig", || unsafe {
                    msg_send![&*d, singleFPConfig]
                }),
                device_spi(&d, sel!(doubleFPConfig), "doubleFPConfig", || unsafe {
                    msg_send![&*d, doubleFPConfig]
                }),
            ]
        })
    })
}

/// What a device holds of the guest's RAM while it lives: nothing, as Mach makes a view of any
/// memory by remapping its addresses (`mach_vm_remap`), with no file behind it.
#[derive(Debug)]
pub struct GuestMemoryLease;

/// The lease of the guest's RAM a device holds: nothing on Mach ([`GuestMemoryLease`]).
pub fn lease_guest_memory(_: impl IntoIterator<Item = super::GuestRamFile>) -> GuestMemoryLease {
    GuestMemoryLease
}

/// A fresh range of `len` bytes that a view can be made of: on Mach, any allocation.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn allocate_aliasable(len: u64) -> Result<HostAddr, KernReturn> {
    MacVm::new().allocate_anywhere(len)
}

/// The host's page, which the tests lay their pages out by: Mach's 16 KiB on arm64, 4 KiB on
/// x86-64.
#[cfg(test)]
pub(crate) const PAGE: u64 = if cfg!(target_arch = "aarch64") {
    0x4000
} else {
    0x1000
};

/// Whether `len` bytes from `at` could be made writable, for tests: Mach refuses to raise a
/// maximum protection lowered to read.
#[cfg(test)]
pub(crate) fn writable(at: HostAddr, len: u64) -> bool {
    use crate::core::platform::os::vm::VmProt;
    let vm = MacVm::new();
    vm.protect_max(at, len, VmProt::READ | VmProt::WRITE)
        .is_ok()
}

/// Whether the page at `at` is mapped, for tests: a maximum protection of all three is refused
/// for an unmapped range with `KERN_INVALID_ADDRESS` (1), and changes nothing of a mapped one,
/// whose maximum is all three already or which refuses the raise.
#[cfg(test)]
pub(crate) fn mapped(at: HostAddr) -> bool {
    let vm = MacVm::new();
    vm.protect_max(at, vm.page_size(), crate::core::platform::os::vm::VmProt(7))
        != Err(KernReturn(1))
}
