//! The Bluetooth controller model (`rvg_bluetooth_device_*`, docs/api.md section 4): the
//! controller of a USB Bluetooth adapter, which the guest's own Bluetooth stack drives. The host
//! models the adapter's USB side and passes on each HCI packet the guest sends, in the H4 form
//! (after one byte naming its kind); the library answers as the controller
//! (`reims-vgpu-wireless`'s `bluetooth`), and the host takes the controller's packets back in the
//! same form.
//!
//! A host that gives `bytes_waiting` lets the device share the host's own adapter where the
//! Bluetooth sharing arbiter runs: the device links to it, and its bytes then also come on their
//! own, from the link's thread, which tells the host, as the inquiries' thread does of the end of
//! an inquiry the device ran itself. The link's first packet says whether the guest uses advertising
//! sets, as `REIMS_VGPU_BLUETOOTH_SETS` does when the device is made ([`sharing::uses_sets`]).

use std::ffi::c_void;
use std::sync::Arc;

use reims_vgpu_wireless::bluetooth::sharing::{self, Host, Sharing};
use reims_vgpu_wireless::bluetooth::{Config, Device};

use crate::status::{RVG_ERR_INVALID_ARGUMENT, RVG_OK, RvgStatus};
use crate::table::Ctx;
use crate::{ffi, handle, null_handle, sized};

/// The arbiter's socket, which a device that may share the host's adapter connects to.
#[cfg(not(test))]
const ARBITER: &str = sharing::SOCKET;
/// A path where nothing listens: where the arbiter is installed, a connect to its own socket
/// starts it, and it takes the host's adapter.
#[cfg(test)]
const ARBITER: &str = "/nonexistent/reims-vgpu-bt-arbiter/guests";

/// The most of the controller's bytes the library keeps waiting for the guest; past it, an
/// answer is dropped whole and counted.
pub const RVG_BLUETOOTH_MAX_PENDING: u32 = 0x1_0000;

const _: () =
    assert!(RVG_BLUETOOTH_MAX_PENDING as usize == reims_vgpu_wireless::bluetooth::MAX_PENDING);

/// `bytes_waiting(ctx)`: bytes for the guest came on their own, from the Bluetooth sharing
/// arbiter or at the end of an inquiry the device ran itself, and wait for
/// rvg_bluetooth_device_read. Thread: the device's link thread, `reims-vgpu.bluetooth-arbiter`,
/// for the first, and its inquiries' thread, `reims-vgpu.bluetooth-inquiry`, for the second;
/// both can call at once. Never inside a call of the host's, and with no lock of the library's
/// held that a function of the device takes. It calls none of the device's functions, and waits
/// for no lock the host holds while it calls them: the write that links again
/// (rvg_bluetooth_device_write) waits for the link's thread, and the device's release for both.
/// QEMU's schedules a bottom half, which reads the bytes on QEMU's main loop, and calls nothing
/// else.
pub type RvgBluetoothBytesWaitingFn = Option<unsafe extern "C-unwind" fn(ctx: *mut c_void)>;

/// The Bluetooth device's callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgBluetoothCallbacks {
    /// sizeof(RvgBluetoothCallbacks) as the host was compiled.
    pub struct_size: u32,
    /// The host's own pointer, which bytes_waiting gets as its `ctx`: no call of it comes once the
    /// device's release has returned.
    pub ctx: *mut c_void,
    /// Tells the host that bytes that came on their own wait (RvgBluetoothBytesWaitingFn); NULL
    /// leaves the device unlinked, answering alone, and the end of its inquiries waiting for the
    /// host's next read.
    pub bytes_waiting: RvgBluetoothBytesWaitingFn,
}

// SAFETY: repr(C), a u32 first, then a pointer and an optional function pointer.
unsafe impl sized::HostStruct for RvgBluetoothCallbacks {}

/// What a Bluetooth device is made with.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgBluetoothDeviceConfig {
    /// sizeof(RvgBluetoothDeviceConfig) as the host was compiled.
    pub struct_size: u32,
    /// The controller's address; not all zero. The guest reads the host adapter's in its place
    /// while the device is linked to the arbiter, and from then on for as long as the device lives.
    /// A host that knows the adapter's address gives that one here, so a guest that starts with no
    /// arbiter running reads the same address as with one: macOS deletes its pairings where its
    /// address is another at its next start. Once the guest has an adapter's address, given here
    /// (one that is not locally administered) or read since, the device links to that adapter
    /// alone: where the arbiter has another, it answers alone, and the guest keeps its pairings.
    pub address: [u8; 6],
    /// The callbacks, or NULL. With bytes_waiting, the device shares the host's own adapter
    /// where the Bluetooth sharing arbiter runs: at the guest's first packet after its create
    /// or a power-on (rvg_bluetooth_device_reset), and at its HCI Reset while not linked, it links
    /// to the arbiter's socket for guests, and the guest's Bluetooth goes to the host's adapter
    /// through it; where none runs, or it takes another guest, the device answers alone, as
    /// without bytes_waiting. While the guest uses its Bluetooth, the device then looks for the
    /// arbiter from time to time, on a thread of its own, and where one serves the guest, tells the
    /// guest that its controller failed (Hardware Error), whose HCI Reset puts it on the new link.
    pub callbacks: *const RvgBluetoothCallbacks,
    /// The guest's LE identity, which the device names to the arbiter at each link: a static
    /// random address (the top two bits of its last byte set, and its other 46 bits neither all
    /// zeros nor all ones), in HCI's byte order, least significant first; or all zeros for none,
    /// where the guest goes on the air only under its random addresses.
    pub identity: [u8; 6],
}

// SAFETY: repr(C), a u32 first, then bytes, a pointer and bytes.
unsafe impl sized::HostStruct for RvgBluetoothDeviceConfig {}

/// The Bluetooth device.
pub struct RvgBluetoothDevice {
    device: Device,
}

/// The host's callbacks, as the device's [`Host`].
struct Callbacks {
    ctx: Ctx,
    bytes_waiting: unsafe extern "C-unwind" fn(ctx: *mut c_void),
}

impl Host for Callbacks {
    fn bytes_waiting(&self) {
        let (f, ctx) = (self.bytes_waiting, self.ctx.get());
        // SAFETY: the host's function over its ctx.
        ffi::host_call("bytes_waiting", || unsafe { f(ctx) });
    }
}

/// The Bluetooth device behind a handle, or the process's end for NULL.
///
/// # Safety
/// `device` is NULL or a live Bluetooth device handle.
unsafe fn live<'a>(device: *const RvgBluetoothDevice, call: &'static str) -> &'a Device {
    // SAFETY: the caller's contract.
    let d = unsafe { handle::get(device) }.unwrap_or_else(|| null_handle(call));
    &d.device
}

/// A new Bluetooth device, as the controller comes out of power-on. Refusals:
/// RVG_ERR_INVALID_ARGUMENT (no config or out-pointer, an address of all zeros, an identity that
/// is neither all zeros nor a static random address). Calls back: never.
///
/// # Safety
/// `config` is NULL or a live config; `device` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_create(
    config: *const RvgBluetoothDeviceConfig,
    device: *mut *mut RvgBluetoothDevice,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let c = match unsafe { sized::read(config) } {
            Ok(Some(c)) => c,
            Ok(None) => return RVG_ERR_INVALID_ARGUMENT,
            Err(s) => return s,
        };
        // SAFETY: the config's contract: NULL or a live table.
        let callbacks = match unsafe { sized::read_or_zero(c.callbacks) } {
            Ok(t) => t,
            Err(s) => return s,
        };
        if device.is_null() || c.address == [0; 6] || !sharing::valid_identity(c.identity) {
            return RVG_ERR_INVALID_ARGUMENT;
        }
        reims_vgpu_vulkan::core::logging::init();
        let config = Config { address: c.address };
        let made = match callbacks.bytes_waiting {
            Some(bytes_waiting) => {
                let host = Callbacks {
                    ctx: Ctx::new(callbacks.ctx),
                    bytes_waiting,
                };
                let sharing = Sharing {
                    identity: c.identity,
                    sets: sharing::uses_sets(std::env::var_os(sharing::SETS_VAR).as_deref()),
                    socket: ARBITER.into(),
                    host: Arc::new(host),
                };
                Device::sharing(config, sharing)
            }
            None => Device::new(config),
        };
        let made = RvgBluetoothDevice { device: made };
        // SAFETY: the caller's contract: `device` is writable.
        unsafe { device.write(handle::new(made)) };
        RVG_OK
    })
}

/// Releases the device: its link to the arbiter goes, and its threads end, before this returns.
/// NULL does nothing. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live Bluetooth device handle, not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_release(device: *mut RvgBluetoothDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { handle::release(device) }
    })
}

/// The `len` bytes at `data`, of the H4 packets the guest's stack sent, in order. The controller's
/// answers to the packets they end wait for rvg_bluetooth_device_read. On any thread; the calls on
/// one device take its lock in turn. Where the host gives bytes_waiting, the guest's first packet
/// after a power-on, and its HCI Reset while not linked, links the device to the arbiter: it waits
/// for the last link's thread, and for the connect to the arbiter's socket, at once, or as long as
/// the arbiter's listen queue is full. While linked, this waits, 1 s at most, for the arbiter to
/// take the guest's packets, past which the link is let go and the device answers alone. A look for
/// the arbiter holds the device's lock over its own connect, as long as this would wait for one.
/// Calls back: never.
///
/// # Safety
/// `device` is a live Bluetooth device handle; `data` is readable for `len` bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_write(
    device: *mut RvgBluetoothDevice,
    data: *const u8,
    len: usize,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_bluetooth_device_write") };
        if len == 0 || data.is_null() {
            return;
        }
        // SAFETY: the caller's contract: `len` readable bytes at `data`.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        d.write(bytes);
    })
}

/// Takes up to `cap` of the controller's bytes for the guest into `buf`, oldest first, and
/// returns how many it took. Calls back: never.
///
/// # Safety
/// `device` is a live Bluetooth device handle; `buf` is writable for `cap` bytes, or `cap` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_read(
    device: *mut RvgBluetoothDevice,
    buf: *mut u8,
    cap: usize,
) -> usize {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_bluetooth_device_read") };
        if cap == 0 || buf.is_null() {
            return 0;
        }
        // SAFETY: the caller's contract: `cap` writable bytes at `buf`.
        let out = unsafe { std::slice::from_raw_parts_mut(buf, cap) };
        d.read(out)
    })
}

/// How many of the controller's bytes wait for the guest. Calls back: never.
///
/// # Safety
/// `device` is a live Bluetooth device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_pending(device: *mut RvgBluetoothDevice) -> usize {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_bluetooth_device_pending") }.pending()
    })
}

/// The adapter's reset: the controller back to its state at power-on, the bytes waiting for the
/// guest dropped, its link to the arbiter let go until the guest's next packet, its counts kept.
/// Calls back: never.
///
/// # Safety
/// `device` is a live Bluetooth device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_reset(device: *mut RvgBluetoothDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_bluetooth_device_reset") }.reset();
    })
}

/// Writes the device's counts to the library's log, where any came since the last time: every
/// command by opcode, the controller's resets, its links to the arbiter, and what the model
/// dropped (`wireless: bluetooth commands: …` and the like). QEMU calls it once a minute. Calls
/// back: never.
///
/// # Safety
/// `device` is a live Bluetooth device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_write_counts(device: *mut RvgBluetoothDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_bluetooth_device_write_counts") }.write_counts();
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn config() -> RvgBluetoothDeviceConfig {
        RvgBluetoothDeviceConfig {
            struct_size: sized::size_u32::<RvgBluetoothDeviceConfig>(),
            address: [2, 0, 0, 0, 0, 1],
            callbacks: std::ptr::null(),
            identity: [0; 6],
        }
    }

    /// A device answers HCI Reset through write and read, and a reset and a release go through
    #[test]
    fn create_answer_release() {
        let c = config();
        let mut d = std::ptr::null_mut();
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(unsafe { rvg_bluetooth_device_create(&c, &mut d) }, RVG_OK);
        // SAFETY: `d` is live until its release; the buffers are as long as their lengths.
        unsafe {
            let reset = [0x01u8, 0x03, 0x0c, 0x00];
            rvg_bluetooth_device_write(d, reset.as_ptr(), reset.len());
            assert_eq!(rvg_bluetooth_device_pending(d), 7);
            let mut buf = [0u8; 16];
            assert_eq!(rvg_bluetooth_device_read(d, buf.as_mut_ptr(), buf.len()), 7);
            assert_eq!(&buf[..7], &[0x04, 0x0e, 0x04, 0x01, 0x03, 0x0c, 0x00]);
            assert_eq!(rvg_bluetooth_device_read(d, buf.as_mut_ptr(), buf.len()), 0);
            rvg_bluetooth_device_write(d, std::ptr::null(), 0);
            rvg_bluetooth_device_reset(d);
            rvg_bluetooth_device_write_counts(d);
            rvg_bluetooth_device_release(d);
            rvg_bluetooth_device_release(std::ptr::null_mut());
        }
    }

    /// A config without an out-pointer, with an all-zero address, or NULL is refused, and so is a
    /// struct size that is not the library's
    #[test]
    fn refusals() {
        let mut d = std::ptr::null_mut();
        let mut c = config();
        c.address = [0; 6];
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(
            unsafe { rvg_bluetooth_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        let c = config();
        // SAFETY: a live config and a NULL out-pointer.
        assert_eq!(
            unsafe { rvg_bluetooth_device_create(&c, std::ptr::null_mut()) },
            RVG_ERR_INVALID_ARGUMENT
        );
        // SAFETY: NULL config.
        assert_eq!(
            unsafe { rvg_bluetooth_device_create(std::ptr::null(), &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        let mut c = config();
        c.struct_size += 8;
        // SAFETY: a config no byte of is read past its size.
        assert_eq!(
            unsafe { rvg_bluetooth_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        assert!(d.is_null());
    }

    static WAITING: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C-unwind" fn bytes_waiting(_ctx: *mut c_void) {
        WAITING.fetch_add(1, Ordering::SeqCst);
    }

    fn callbacks() -> RvgBluetoothCallbacks {
        RvgBluetoothCallbacks {
            struct_size: sized::size_u32::<RvgBluetoothCallbacks>(),
            ctx: std::ptr::null_mut(),
            bytes_waiting: Some(bytes_waiting),
        }
    }

    /// A device that may share the host's adapter, where no arbiter listens, answers alone; an
    /// identity that is not a static random address is refused
    #[test]
    fn sharing_without_an_arbiter_answers_alone() {
        let t = callbacks();
        let mut c = config();
        c.callbacks = &t;
        c.identity = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
        let mut d = std::ptr::null_mut();
        // SAFETY: a live config and table and a writable out-pointer.
        assert_eq!(unsafe { rvg_bluetooth_device_create(&c, &mut d) }, RVG_OK);
        // SAFETY: `d` is live until its release; the buffers are as long as their lengths.
        unsafe {
            let le_read = [0x01u8, 0x02, 0x20, 0x00];
            rvg_bluetooth_device_write(d, le_read.as_ptr(), le_read.len());
            let mut buf = [0u8; 16];
            let n = rvg_bluetooth_device_read(d, buf.as_mut_ptr(), buf.len());
            assert_eq!(n, 10);
            let answer = [0x04, 0x0e, 0x07, 0x01, 0x02, 0x20];
            assert_eq!(buf[..6], answer, "answered alone");
            rvg_bluetooth_device_release(d);
        }
        assert_eq!(WAITING.load(Ordering::SeqCst), 0);
        c.identity = [1, 2, 3, 4, 5, 6];
        // SAFETY: a live config and table and a writable out-pointer.
        assert_eq!(
            unsafe { rvg_bluetooth_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
    }
}
