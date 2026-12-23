//! The Bluetooth controller model (`rvg_bluetooth_device_*`, docs/api.md section 4): a controller
//! on a serial port, which the guest's own Bluetooth stack drives over H4. The host models the
//! port (its registers, interrupt and lines, and its ACPI node) and passes on each byte the
//! guest's driver sends; the library answers as the controller (`reims-vgpu-wireless`'s
//! `bluetooth`), and the host takes the controller's bytes back as the port can hold them.
//!
//! A host that gives `bytes_waiting` lets the device share the host's own adapter where the
//! Bluetooth sharing arbiter runs: the device links to it, and its bytes then also come on their
//! own, from the link's thread, which tells the host.

use std::ffi::c_void;
use std::sync::Arc;

use reims_vgpu_wireless::bluetooth::sharing::{self, Host, Sharing};
use reims_vgpu_wireless::bluetooth::{Config, Device, identity};

use crate::status::{RVG_ERR_INVALID_ARGUMENT, RVG_OK, RvgStatus};
use crate::table::{RvgDestroyFn, Table, WithTable};
use crate::{ffi, handle, null_handle, sized};

/// The PCI vendor ID the controller's serial port presents.
pub const RVG_BLUETOOTH_PCI_VENDOR_ID: u16 = 0x8086;

/// The PCI device ID the port presents, a low-power serial port's: the model's choice, since the
/// guest's serial driver matches the port by the name of its ACPI node.
pub const RVG_BLUETOOTH_PCI_DEVICE_ID: u16 = 0x06a8;

/// The PCI class code the port presents (class, subclass and interface): a communication
/// controller of the "other" kind.
pub const RVG_BLUETOOTH_PCI_CLASS: u32 = 0x07_8000;

/// The PCI config registers through which the host's ACPI tables report each call the guest makes
/// to a method of the port's nodes, which the host passes on (rvg_bluetooth_device_config_write):
/// first the call's argument count, here. The layout is the Wi-Fi device's
/// (RVG_WIRELESS_CONFIG_METHOD_ARGC and on).
pub const RVG_BLUETOOTH_CONFIG_METHOD_ARGC: u32 = 0xe8;

/// Then its arguments, one 32-bit register each from here, at most
/// RVG_BLUETOOTH_CONFIG_METHOD_MAX_ARGS.
pub const RVG_BLUETOOTH_CONFIG_METHOD_ARGS: u32 = 0xec;

/// Then, for a method that returns a value, that value, here.
pub const RVG_BLUETOOTH_CONFIG_METHOD_RET: u32 = 0xf8;

/// Then the method's name, four ASCII bytes with the first lowest, here: its write counts the
/// call, and a call of BTRS resets the controller to its state at power-on.
pub const RVG_BLUETOOTH_CONFIG_METHOD_NAME: u32 = 0xfc;

/// How many arguments a call reports (RVG_BLUETOOTH_CONFIG_METHOD_ARGS).
pub const RVG_BLUETOOTH_CONFIG_METHOD_MAX_ARGS: u32 = 3;

/// The most of the controller's bytes the library keeps waiting for the guest; past it, an
/// answer is dropped whole and counted.
pub const RVG_BLUETOOTH_MAX_PENDING: u32 = 0x1_0000;

const _: () = {
    use reims_vgpu_wireless::backplane;
    assert!(RVG_BLUETOOTH_PCI_VENDOR_ID == identity::PCI_VENDOR_ID);
    assert!(RVG_BLUETOOTH_PCI_DEVICE_ID == identity::PCI_DEVICE_ID);
    assert!(RVG_BLUETOOTH_PCI_CLASS == identity::PCI_CLASS);
    assert!(RVG_BLUETOOTH_CONFIG_METHOD_ARGC == backplane::CONFIG_METHOD_ARGC);
    assert!(RVG_BLUETOOTH_CONFIG_METHOD_ARGS == backplane::CONFIG_METHOD_ARGS);
    assert!(RVG_BLUETOOTH_CONFIG_METHOD_RET == backplane::CONFIG_METHOD_RET);
    assert!(RVG_BLUETOOTH_CONFIG_METHOD_NAME == backplane::CONFIG_METHOD_NAME);
    assert!(RVG_BLUETOOTH_CONFIG_METHOD_MAX_ARGS == backplane::CONFIG_METHOD_MAX_ARGS);
    assert!(RVG_BLUETOOTH_MAX_PENDING as usize == reims_vgpu_wireless::bluetooth::MAX_PENDING);
};

/// `bytes_waiting(ctx)`: bytes for the guest came on their own, from the Bluetooth sharing
/// arbiter, and wait for rvg_bluetooth_device_read. Thread: the device's link thread,
/// `reims-vgpu.bluetooth-arbiter`, never inside a call of the host's, and with no lock of the
/// library's held that a function of the device takes. It calls none of the device's
/// functions, and waits for no lock the host holds while it calls them: the device's power-on
/// (rvg_bluetooth_device_reset, and the BTRS method's rvg_bluetooth_device_config_write) and
/// its release wait for the link's thread. QEMU's schedules a bottom half, which reads the
/// bytes on QEMU's main loop, and calls nothing else.
pub type RvgBluetoothBytesWaitingFn = Option<unsafe extern "C-unwind" fn(ctx: *mut c_void)>;

/// The Bluetooth device's callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgBluetoothCallbacks {
    /// sizeof(RvgBluetoothCallbacks) as the host was compiled.
    pub struct_size: u32,
    /// The host's own pointer, which every callback, destroy's included, gets as its `ctx`.
    pub ctx: *mut c_void,
    /// Runs once, inside the device's release on the releasing thread, after the last
    /// bytes_waiting; or inside a refused create.
    pub destroy: RvgDestroyFn,
    /// Tells the host the arbiter's bytes wait (RvgBluetoothBytesWaitingFn); NULL leaves the
    /// device unlinked, answering alone.
    pub bytes_waiting: RvgBluetoothBytesWaitingFn,
}

// SAFETY: repr(C), a u32 first, then a pointer and optional function pointers.
unsafe impl sized::HostStruct for RvgBluetoothCallbacks {}

/// What a Bluetooth device is made with.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgBluetoothDeviceConfig {
    /// sizeof(RvgBluetoothDeviceConfig) as the host was compiled.
    pub struct_size: u32,
    /// The controller's address, which it answers until the guest writes another, and goes back
    /// to at a restart; not all zero.
    pub address: [u8; 6],
    /// The callbacks, or NULL. With bytes_waiting, the device shares the host's own adapter
    /// where the Bluetooth sharing arbiter runs: at its create and at each power-on (the BTRS
    /// method, rvg_bluetooth_device_reset) it links to the arbiter's socket for guests, and the
    /// guest's LE goes to the host's adapter through it; where none runs, or it takes another
    /// guest, the device answers alone, as without bytes_waiting.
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
    device: WithTable<Device>,
}

/// The host's callbacks, as the device's [`Host`].
struct Callbacks {
    table: Arc<Table>,
    bytes_waiting: unsafe extern "C-unwind" fn(ctx: *mut c_void),
}

impl Host for Callbacks {
    fn bytes_waiting(&self) {
        let (f, ctx) = (self.bytes_waiting, self.table.ctx());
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

/// A new Bluetooth device, as the controller comes out of power-on, linked to the Bluetooth
/// sharing arbiter where the host gives bytes_waiting and the arbiter runs. Its config and
/// callbacks are read before the table is the library's: a struct_size refusal runs no destroy,
/// and a later refusal runs it. Refusals: RVG_ERR_INVALID_ARGUMENT (no config or out-pointer,
/// an address of all zeros, an identity that is neither all zeros nor a static random address).
/// Waits for the connect to the arbiter's socket: at once, or as long as the arbiter's listen queue
/// is full. Calls back: never, but a refusal's destroy.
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
        let table = Table::new(callbacks.ctx, callbacks.destroy);
        if device.is_null() || c.address == [0; 6] || !sharing::valid_identity(c.identity) {
            table.end();
            return RVG_ERR_INVALID_ARGUMENT;
        }
        reims_vgpu_vulkan::core::logging::init();
        let config = Config { address: c.address };
        let made = match callbacks.bytes_waiting {
            Some(bytes_waiting) => {
                let host = Callbacks {
                    table: Arc::clone(&table),
                    bytes_waiting,
                };
                let sharing = Sharing {
                    identity: c.identity,
                    socket: sharing::SOCKET.into(),
                    host: Arc::new(host),
                };
                Device::sharing(config, sharing)
            }
            None => Device::new(config),
        };
        let made = RvgBluetoothDevice {
            device: WithTable::new(made, table),
        };
        // SAFETY: the caller's contract: `device` is writable.
        unsafe { device.write(handle::new(made)) };
        RVG_OK
    })
}

/// Releases the device: its link to the arbiter goes, and its thread ends, before its table's
/// destroy runs, on the calling thread. NULL does nothing. Calls back: destroy alone.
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

/// The `len` bytes at `data` that the guest's driver sent on the line, in order. The
/// controller's answers to the packets they end wait for rvg_bluetooth_device_read. On any thread;
/// the calls on one device take its lock in turn, and while it is linked this one waits, 1 s at
/// most, for the arbiter to take the guest's packets, past which the link is let go and the device
/// answers alone. Calls back: never.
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

/// A write of `size` bytes of `value` at PCI config `offset` the guest made, which the host
/// passes on after taking it: the method registers (RVG_BLUETOOTH_CONFIG_METHOD_ARGC to _NAME)
/// among them. A call of BTRS drops the bytes waiting for the guest, lets the link to the arbiter
/// go, waits for its thread, and links again, as the create does. Calls back: never.
///
/// # Safety
/// `device` is a live Bluetooth device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_config_write(
    device: *mut RvgBluetoothDevice,
    offset: u32,
    value: u32,
    size: u32,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_bluetooth_device_config_write") }
            .config_write(offset, value, size);
    })
}

/// The machine's reset: the controller back to its state at power-on, the bytes waiting for the
/// guest dropped, its counts kept. It lets the link to the arbiter go, waits for its thread, and
/// links again, as the create does. Calls back: never.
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
/// command by opcode, the vendor commands acknowledged without acting by opcode, the patch's
/// blocks and the controller's restarts, the ACPI methods' calls, and what the model dropped
/// (`wireless: bluetooth commands: …` and the like). QEMU calls it once a minute. Calls back:
/// never.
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

    /// A device answers HCI Reset through write and read, and a config write, a reset and a
    /// release go through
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
            rvg_bluetooth_device_config_write(d, RVG_BLUETOOTH_CONFIG_METHOD_NAME, 0x5352_5442, 4);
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
    static DESTROYS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C-unwind" fn bytes_waiting(_ctx: *mut c_void) {
        WAITING.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C-unwind" fn destroy(_ctx: *mut c_void) {
        DESTROYS.fetch_add(1, Ordering::SeqCst);
    }

    fn callbacks() -> RvgBluetoothCallbacks {
        RvgBluetoothCallbacks {
            struct_size: sized::size_u32::<RvgBluetoothCallbacks>(),
            ctx: std::ptr::null_mut(),
            destroy: Some(destroy),
            bytes_waiting: Some(bytes_waiting),
        }
    }

    /// A device that may share the host's adapter, where no arbiter listens, answers alone, and
    /// its table's destroy runs once, in its release; an identity that is not a static random
    /// address is refused, and its destroy runs in the refusal
    #[test]
    fn sharing_without_an_arbiter_answers_alone_and_destroys_once() {
        let t = callbacks();
        let mut c = config();
        c.callbacks = &t;
        c.identity = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
        let mut d = std::ptr::null_mut();
        let before = DESTROYS.load(Ordering::SeqCst);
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
            assert_eq!(DESTROYS.load(Ordering::SeqCst), before);
            rvg_bluetooth_device_release(d);
        }
        assert_eq!(DESTROYS.load(Ordering::SeqCst), before + 1);
        assert_eq!(WAITING.load(Ordering::SeqCst), 0);
        c.identity = [1, 2, 3, 4, 5, 6];
        // SAFETY: a live config and table and a writable out-pointer.
        assert_eq!(
            unsafe { rvg_bluetooth_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(DESTROYS.load(Ordering::SeqCst), before + 2);
    }
}
