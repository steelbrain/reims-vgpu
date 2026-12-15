//! The Bluetooth controller model (`rvg_bluetooth_device_*`, docs/api.md section 4): a controller
//! on a serial port, which the guest's own Bluetooth stack drives over H4. The host models the
//! port (its registers, interrupt and lines, and its ACPI node) and passes on each byte the
//! guest's driver sends; the library answers as the controller (`reims-vgpu-wireless`'s
//! `bluetooth`), and the host takes the controller's bytes back as the port can hold them.

use reims_vgpu_wireless::bluetooth::{Config, Device, commands, identity};

use crate::status::{RVG_ERR_INVALID_ARGUMENT, RVG_OK, RvgStatus};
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

/// How many zero bytes follow the status in the controller's answer to the vendor command 0xfcfe
/// until rvg_bluetooth_device_set_fcfe_returns sets another number.
pub const RVG_BLUETOOTH_FCFE_RETURNS: u32 = 1;

/// The most rvg_bluetooth_device_set_fcfe_returns takes: what a Command Complete event holds
/// after the status.
pub const RVG_BLUETOOTH_MAX_FCFE_RETURNS: u32 = 251;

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
    assert!(RVG_BLUETOOTH_FCFE_RETURNS as usize == commands::FCFE_RETURNS);
    assert!(RVG_BLUETOOTH_MAX_FCFE_RETURNS as usize == commands::MAX_RETURNS_AFTER_STATUS);
};

/// What a Bluetooth device is made with.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgBluetoothDeviceConfig {
    /// sizeof(RvgBluetoothDeviceConfig) as the host was compiled.
    pub struct_size: u32,
    /// The controller's address, which it answers until the guest writes another, and goes back
    /// to at a restart; not all zero.
    pub address: [u8; 6],
}

// SAFETY: repr(C), a u32 first, then bytes.
unsafe impl sized::HostStruct for RvgBluetoothDeviceConfig {}

/// The Bluetooth device.
pub struct RvgBluetoothDevice {
    device: Device,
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
/// RVG_ERR_INVALID_ARGUMENT (no config or out-pointer, an address of all zeros),
/// RVG_ERR_UNSUPPORTED. Calls back: never.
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
        if device.is_null() || c.address == [0; 6] {
            return RVG_ERR_INVALID_ARGUMENT;
        }
        reims_vgpu_vulkan::core::logging::init();
        let made = RvgBluetoothDevice {
            device: Device::new(Config { address: c.address }),
        };
        // SAFETY: the caller's contract: `device` is writable.
        unsafe { device.write(handle::new(made)) };
        RVG_OK
    })
}

/// Releases the device. NULL does nothing. Calls back: never.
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
/// controller's answers to the packets they end wait for rvg_bluetooth_device_read. On any
/// thread; the calls on one device take its lock in turn. Calls back: never.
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
/// among them. A call of BTRS drops the bytes waiting for the guest. Calls back: never.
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
/// guest dropped, its counts kept. Calls back: never.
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

/// Sets how many zero bytes follow the status in the controller's answer to the vendor command
/// 0xfcfe from its next answer on, kept across the controller's resets and restarts;
/// RVG_BLUETOOTH_FCFE_RETURNS until set. 0 makes the answers walk a list of lengths instead, one
/// an answer, in turn, from its first: each the status, the command's parameter byte echoed, then
/// zeros, and each logged. The guest's Bluetooth stack reads that answer past its status, and what
/// the answer holds is not known yet: this is a probe of it, which goes once that is known.
/// Refusals: RVG_ERR_INVALID_ARGUMENT (a count past RVG_BLUETOOTH_MAX_FCFE_RETURNS), with nothing
/// set. Calls back: never.
///
/// # Safety
/// `device` is a live Bluetooth device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_bluetooth_device_set_fcfe_returns(
    device: *mut RvgBluetoothDevice,
    count: u32,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_bluetooth_device_set_fcfe_returns") };
        match usize::try_from(count) {
            Ok(n) if d.set_fcfe_returns(n) => RVG_OK,
            _ => RVG_ERR_INVALID_ARGUMENT,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status::RVG_ERR_UNSUPPORTED;

    fn config() -> RvgBluetoothDeviceConfig {
        RvgBluetoothDeviceConfig {
            struct_size: sized::size_u32::<RvgBluetoothDeviceConfig>(),
            address: [2, 0, 0, 0, 0, 1],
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

    /// The answer to the vendor command 0xfcfe carries one zero byte after its status until the
    /// host sets another number, which it then carries; a number past the most is refused; 0 walks
    #[test]
    fn fcfe_returns_are_set() {
        let c = config();
        let mut d = std::ptr::null_mut();
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(unsafe { rvg_bluetooth_device_create(&c, &mut d) }, RVG_OK);
        let fcfe = [0x01u8, 0xfe, 0xfc, 0x01, 0x01];
        let mut buf = [0u8; 16];
        // SAFETY: `d` is live until its release; the buffers are as long as their lengths.
        unsafe {
            rvg_bluetooth_device_write(d, fcfe.as_ptr(), fcfe.len());
            assert_eq!(rvg_bluetooth_device_read(d, buf.as_mut_ptr(), buf.len()), 8);
            assert_eq!(&buf[..8], &[0x04, 0x0e, 0x05, 0x01, 0xfe, 0xfc, 0x00, 0x00]);
            assert_eq!(rvg_bluetooth_device_set_fcfe_returns(d, 4), RVG_OK);
            assert_eq!(
                rvg_bluetooth_device_set_fcfe_returns(d, RVG_BLUETOOTH_MAX_FCFE_RETURNS + 1),
                RVG_ERR_INVALID_ARGUMENT
            );
            rvg_bluetooth_device_write(d, fcfe.as_ptr(), fcfe.len());
            assert_eq!(
                rvg_bluetooth_device_read(d, buf.as_mut_ptr(), buf.len()),
                11
            );
            assert_eq!(
                &buf[..11],
                &[
                    0x04, 0x0e, 0x08, 0x01, 0xfe, 0xfc, 0x00, 0x00, 0x00, 0x00, 0x00
                ]
            );
            // 0: the walk's first answer, the parameter byte echoed and three zeros.
            assert_eq!(rvg_bluetooth_device_set_fcfe_returns(d, 0), RVG_OK);
            rvg_bluetooth_device_write(d, fcfe.as_ptr(), fcfe.len());
            assert_eq!(
                rvg_bluetooth_device_read(d, buf.as_mut_ptr(), buf.len()),
                11
            );
            assert_eq!(
                &buf[..11],
                &[
                    0x04, 0x0e, 0x08, 0x01, 0xfe, 0xfc, 0x00, 0x01, 0x00, 0x00, 0x00
                ]
            );
            rvg_bluetooth_device_release(d);
        }
    }

    /// A config without an out-pointer, with an all-zero address, or NULL is refused; a struct
    /// size past the library's with non-zero bytes is unsupported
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
        let mut big = [0u8; 64];
        // SAFETY: the config's bytes into a larger buffer, its size set past the library's.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const c).cast::<u8>(),
                big.as_mut_ptr(),
                size_of::<RvgBluetoothDeviceConfig>(),
            );
        }
        big[..4].copy_from_slice(&64u32.to_le_bytes());
        big[40] = 1;
        // SAFETY: 64 readable bytes that start the config.
        assert_eq!(
            unsafe { rvg_bluetooth_device_create(big.as_ptr().cast(), &mut d) },
            RVG_ERR_UNSUPPORTED
        );
        assert!(d.is_null());
    }
}
