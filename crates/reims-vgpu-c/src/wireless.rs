//! The Wi-Fi chip model (`rvg_wireless_device_*`, docs/api.md section 4): a PCIe Wi-Fi chip whose
//! registers (BAR 0) and RAM (BAR 2) the host maps and passes each access of to the library, and
//! whose PCI config writes the host passes on. The library answers the guest's own Wi-Fi driver
//! as the chip's firmware side (`reims-vgpu-wireless`), reading and writing the guest's memory
//! and setting the interrupt through the host's callbacks.

use std::ffi::c_void;

use reims_vgpu_wireless::identity::{self, Identity};
use reims_vgpu_wireless::{Bar, Config, Device, Host};

use crate::status::{RVG_ERR_INVALID_ARGUMENT, RVG_OK, RvgStatus};
use crate::table::{RvgDestroyFn, Table, WithTable};
use crate::{ffi, handle, null_handle, sized};

/// The PCI vendor ID the Wi-Fi device presents; the host gives its device ID
/// (RvgWirelessDeviceConfig).
pub const RVG_WIRELESS_PCI_VENDOR_ID: u16 = 0x14e4;

/// The PCI class code the Wi-Fi device presents (class, subclass and interface): a network
/// controller of the "other" kind.
pub const RVG_WIRELESS_PCI_CLASS: u32 = 0x02_8000;

/// The BAR of the chip's registers.
pub const RVG_WIRELESS_PCI_BAR_REGISTERS: u32 = 0;

/// The size of RVG_WIRELESS_PCI_BAR_REGISTERS, a 64-bit memory BAR.
pub const RVG_WIRELESS_REGISTERS_SIZE: u32 = 0x8000;

/// The BAR of the chip's RAM.
pub const RVG_WIRELESS_PCI_BAR_MEMORY: u32 = 2;

/// The size of RVG_WIRELESS_PCI_BAR_MEMORY, a 64-bit memory BAR.
pub const RVG_WIRELESS_MEMORY_SIZE: u32 = 0x40_0000;

/// The two PCI config registers the chip's driver writes its register windows' bases into: the
/// host makes them writable and passes their writes on (rvg_wireless_device_config_write).
pub const RVG_WIRELESS_CONFIG_WINDOW_A: u32 = 0x80;

/// The second of them (RVG_WIRELESS_CONFIG_WINDOW_A).
pub const RVG_WIRELESS_CONFIG_WINDOW_B: u32 = 0x70;

/// The PCI config registers through which the host's ACPI tables report each call the guest makes
/// to a method of the chip's node, which the host passes on (rvg_wireless_device_config_write):
/// first the call's argument count, here.
pub const RVG_WIRELESS_CONFIG_METHOD_ARGC: u32 = 0xe8;

/// Then its arguments, one 32-bit register each from here, at most
/// RVG_WIRELESS_CONFIG_METHOD_MAX_ARGS.
pub const RVG_WIRELESS_CONFIG_METHOD_ARGS: u32 = 0xec;

/// Then, for a method that returns a value, that value, here; a call that writes none here
/// returned none.
pub const RVG_WIRELESS_CONFIG_METHOD_RET: u32 = 0xf8;

/// Then the method's name, four ASCII bytes with the first lowest, here: its write counts the
/// call by name, arguments and returned value.
pub const RVG_WIRELESS_CONFIG_METHOD_NAME: u32 = 0xfc;

/// How many arguments a call reports (RVG_WIRELESS_CONFIG_METHOD_ARGS).
pub const RVG_WIRELESS_CONFIG_METHOD_MAX_ARGS: u32 = 3;

const _: () = {
    assert!(RVG_WIRELESS_PCI_VENDOR_ID == identity::PCI_VENDOR_ID);
    assert!(RVG_WIRELESS_PCI_CLASS == identity::PCI_CLASS);
    assert!(RVG_WIRELESS_REGISTERS_SIZE as u64 == identity::REGISTERS_SIZE);
    assert!(RVG_WIRELESS_MEMORY_SIZE as u64 == identity::MEMORY_SIZE);
    assert!(RVG_WIRELESS_CONFIG_WINDOW_A == reims_vgpu_wireless::backplane::CONFIG_WINDOW_A);
    assert!(RVG_WIRELESS_CONFIG_WINDOW_B == reims_vgpu_wireless::backplane::CONFIG_WINDOW_B);
    assert!(RVG_WIRELESS_CONFIG_METHOD_ARGC == reims_vgpu_wireless::backplane::CONFIG_METHOD_ARGC);
    assert!(RVG_WIRELESS_CONFIG_METHOD_ARGS == reims_vgpu_wireless::backplane::CONFIG_METHOD_ARGS);
    assert!(RVG_WIRELESS_CONFIG_METHOD_RET == reims_vgpu_wireless::backplane::CONFIG_METHOD_RET);
    assert!(RVG_WIRELESS_CONFIG_METHOD_NAME == reims_vgpu_wireless::backplane::CONFIG_METHOD_NAME);
    assert!(
        RVG_WIRELESS_CONFIG_METHOD_MAX_ARGS
            == reims_vgpu_wireless::backplane::CONFIG_METHOD_MAX_ARGS
    );
};

/// `dma_read(ctx, address, buf, len)`: read `len` bytes of guest memory at guest physical
/// `address` into `buf`, as the device's DMA (QEMU: pci_dma_read, which honours bus mastering).
/// Return false where the guest memory refused; the device then reads zeros there. Called on the
/// thread that called the device, inside rvg_wireless_device_mmio_write, with the device's lock
/// held: it may call no rvg_wireless_device_* function of the same device.
pub type RvgWirelessDmaReadFn = Option<
    unsafe extern "C-unwind" fn(ctx: *mut c_void, address: u64, buf: *mut u8, len: usize) -> bool,
>;

/// `dma_write(ctx, address, data, len)`: write `len` bytes of `data` into guest memory at guest
/// physical `address`, as the device's DMA (QEMU: pci_dma_write). Return false where the guest
/// memory refused. Called as dma_read is.
pub type RvgWirelessDmaWriteFn = Option<
    unsafe extern "C-unwind" fn(
        ctx: *mut c_void,
        address: u64,
        data: *const u8,
        len: usize,
    ) -> bool,
>;

/// `set_interrupt(ctx, asserted)`: the device's interrupt's new level, called only where it
/// changes; true while a status bit the guest's driver unmasked is raised. A host on MSI signals
/// at each rise; one on INTx follows the level. Called as dma_read is, and also inside
/// rvg_wireless_device_reset, on its calling thread with the device's lock held, to lower an
/// asserted interrupt. Without it the guest gets no interrupt.
pub type RvgWirelessSetInterruptFn =
    Option<unsafe extern "C-unwind" fn(ctx: *mut c_void, asserted: bool)>;

/// The Wi-Fi device's callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgWirelessCallbacks {
    /// sizeof(RvgWirelessCallbacks) as the host was compiled.
    pub struct_size: u32,
    /// The host's own pointer, which every callback, destroy's included, gets as its `ctx`.
    pub ctx: *mut c_void,
    /// Runs once at the device's release, after its last callback.
    pub destroy: RvgDestroyFn,
    /// Reads guest memory as the device's DMA (RvgWirelessDmaReadFn); required.
    pub dma_read: RvgWirelessDmaReadFn,
    /// Writes guest memory as the device's DMA (RvgWirelessDmaWriteFn); required.
    pub dma_write: RvgWirelessDmaWriteFn,
    /// Sets the device's interrupt's level (RvgWirelessSetInterruptFn); NULL leaves the guest
    /// without an interrupt.
    pub set_interrupt: RvgWirelessSetInterruptFn,
}

// SAFETY: repr(C), a u32 first, then a pointer and optional function pointers.
unsafe impl sized::HostStruct for RvgWirelessCallbacks {}

/// What a Wi-Fi device is made with.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgWirelessDeviceConfig {
    /// sizeof(RvgWirelessDeviceConfig) as the host was compiled.
    pub struct_size: u32,
    /// The callbacks; dma_read and dma_write are required.
    pub callbacks: *const RvgWirelessCallbacks,
    /// The MAC the chip's firmware answers: a unicast one (bit 0 of its first byte clear), not
    /// all zeros.
    pub mac: [u8; 6],
    /// The PCI device ID the host presents, which the firmware answers too; not 0.
    pub pci_device_id: u16,
    /// The PCI subsystem vendor ID the host presents.
    pub subsystem_vendor_id: u16,
    /// The PCI subsystem ID the host presents.
    pub subsystem_id: u16,
    /// The chip's number, which its registers answer; not 0.
    pub chip_id: u16,
    /// The chip's revision, which its registers answer (0 to 15).
    pub chip_revision: u8,
}

// SAFETY: repr(C), a u32 first, then a pointer and integers.
unsafe impl sized::HostStruct for RvgWirelessDeviceConfig {}

/// The Wi-Fi device.
pub struct RvgWirelessDevice {
    device: WithTable<Device>,
}

/// The host's callbacks, as the device's [`Host`].
struct Callbacks {
    table: std::sync::Arc<Table>,
    dma_read: RvgWirelessDmaReadFn,
    dma_write: RvgWirelessDmaWriteFn,
    set_interrupt: RvgWirelessSetInterruptFn,
}

impl Host for Callbacks {
    fn dma_read(&self, address: u64, buf: &mut [u8]) -> bool {
        let Some(f) = self.dma_read else { return false };
        let (ctx, p, n) = (self.table.ctx(), buf.as_mut_ptr(), buf.len());
        // SAFETY: the host's function over its ctx, given `n` writable bytes at `p`.
        ffi::host_call("dma_read", || unsafe { f(ctx, address, p, n) })
    }

    fn dma_write(&self, address: u64, data: &[u8]) -> bool {
        let Some(f) = self.dma_write else {
            return false;
        };
        let (ctx, p, n) = (self.table.ctx(), data.as_ptr(), data.len());
        // SAFETY: the host's function over its ctx, given `n` readable bytes at `p`.
        ffi::host_call("dma_write", || unsafe { f(ctx, address, p, n) })
    }

    fn set_interrupt(&self, asserted: bool) {
        if let Some(f) = self.set_interrupt {
            let ctx = self.table.ctx();
            // SAFETY: the host's function over its ctx.
            ffi::host_call("set_interrupt", || unsafe { f(ctx, asserted) });
        }
    }
}

/// The Wi-Fi device behind a handle, or the process's end for NULL.
///
/// # Safety
/// `device` is NULL or a live Wi-Fi device handle.
unsafe fn live<'a>(device: *const RvgWirelessDevice, call: &'static str) -> &'a Device {
    // SAFETY: the caller's contract.
    let d = unsafe { handle::get(device) }.unwrap_or_else(|| null_handle(call));
    &d.device
}

/// The BAR `bar` names, or None for any other.
fn bar(bar: u32) -> Option<Bar> {
    match bar {
        RVG_WIRELESS_PCI_BAR_REGISTERS => Some(Bar::Registers),
        RVG_WIRELESS_PCI_BAR_MEMORY => Some(Bar::Memory),
        _ => None,
    }
}

/// A new Wi-Fi device, as the chip comes out of reset. Its config and table are read before the
/// table is the library's: a struct_size refusal runs no destroy, and a later refusal runs it.
/// Refusals: RVG_ERR_INVALID_ARGUMENT (no config or out-pointer, no dma_read or dma_write, a
/// PCI device ID or chip number of 0, a chip revision past 15, a multicast MAC or one of all
/// zeros),
/// RVG_ERR_UNSUPPORTED. Calls back: never, but a refusal's destroy.
///
/// # Safety
/// `config` is NULL or a live config; `device` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_wireless_device_create(
    config: *const RvgWirelessDeviceConfig,
    device: *mut *mut RvgWirelessDevice,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { create(config, device) }
    })
}

/// rvg_wireless_device_create's body.
///
/// # Safety
/// As rvg_wireless_device_create's.
unsafe fn create(
    config: *const RvgWirelessDeviceConfig,
    device: *mut *mut RvgWirelessDevice,
) -> RvgStatus {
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
    if device.is_null()
        || callbacks.dma_read.is_none()
        || callbacks.dma_write.is_none()
        || c.pci_device_id == 0
        || c.chip_id == 0
        || c.chip_revision > 15
        || c.mac == [0; 6]
        || c.mac[0] & 1 != 0
    {
        table.end();
        return RVG_ERR_INVALID_ARGUMENT;
    }
    reims_vgpu_vulkan::core::logging::init();
    let config = Config {
        identity: Identity {
            pci_device_id: c.pci_device_id,
            subsystem_vendor_id: c.subsystem_vendor_id,
            subsystem_id: c.subsystem_id,
            chip_id: c.chip_id,
            chip_revision: c.chip_revision,
        },
        mac: c.mac,
    };
    let host = Callbacks {
        table: table.clone(),
        dma_read: callbacks.dma_read,
        dma_write: callbacks.dma_write,
        set_interrupt: callbacks.set_interrupt,
    };
    let made = RvgWirelessDevice {
        device: WithTable::new(Device::new(config, Box::new(host)), table),
    };
    // SAFETY: the caller's contract: `device` is writable.
    unsafe { device.write(handle::new(made)) };
    RVG_OK
}

/// Releases the device; its table's destroy runs on the calling thread. NULL does nothing.
/// Calls back: destroy alone.
///
/// # Safety
/// `device` is NULL or a live Wi-Fi device handle, not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_wireless_device_release(device: *mut RvgWirelessDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { handle::release(device) }
    })
}

/// A read of `size` bytes (1, 2, 4 or 8) at `offset` of BAR `bar`
/// (RVG_WIRELESS_PCI_BAR_REGISTERS or RVG_WIRELESS_PCI_BAR_MEMORY); any other BAR reads 0. On any
/// thread, the vCPU's included; the calls on one device take its lock in turn. Calls back: never.
///
/// # Safety
/// `device` is a live Wi-Fi device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_wireless_device_mmio_read(
    device: *mut RvgWirelessDevice,
    bar: u32,
    offset: u64,
    size: u32,
) -> u64 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_wireless_device_mmio_read") };
        self::bar(bar).map_or(0, |b| d.read(b, offset, size))
    })
}

/// A write of `size` bytes (1, 2, 4 or 8) of `value` at `offset` of BAR `bar`; any other BAR's
/// writes are dropped. On any thread, the vCPU's included. Calls back: dma_read, dma_write and
/// set_interrupt, on the calling thread, inside the call (a doorbell's ring work runs here).
///
/// # Safety
/// `device` is a live Wi-Fi device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_wireless_device_mmio_write(
    device: *mut RvgWirelessDevice,
    bar: u32,
    offset: u64,
    value: u64,
    size: u32,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_wireless_device_mmio_write") };
        if let Some(b) = self::bar(bar) {
            d.write(b, offset, value, size);
        }
    })
}

/// A write of `size` bytes of `value` at PCI config `offset` the guest made, which the host
/// passes on after taking it: the window registers (RVG_WIRELESS_CONFIG_WINDOW_A and _B) among
/// them. Calls back: never.
///
/// # Safety
/// `device` is a live Wi-Fi device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_wireless_device_config_write(
    device: *mut RvgWirelessDevice,
    offset: u32,
    value: u32,
    size: u32,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_wireless_device_config_write") }
            .config_write(offset, value, size);
    })
}

/// The chip's reset (the machine's): back to how it came out of reset, its request counts kept.
/// Calls back: set_interrupt where the interrupt was asserted.
///
/// # Safety
/// `device` is a live Wi-Fi device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_wireless_device_reset(device: *mut RvgWirelessDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_wireless_device_reset") }.reset();
    })
}

/// Writes the device's counts to the library's log, where any came since the last time: every
/// request the guest's driver made of the chip's firmware side by name and count, and its
/// register accesses (`wireless: requests: …`, `wireless: registers: …`). QEMU calls it once a
/// minute. Calls back: never.
///
/// # Safety
/// `device` is a live Wi-Fi device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_wireless_device_write_counts(device: *mut RvgWirelessDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_wireless_device_write_counts") }.write_counts();
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::status::RVG_ERR_UNSUPPORTED;

    static DESTROYS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C-unwind" fn destroy(_ctx: *mut c_void) {
        DESTROYS.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C-unwind" fn read(_: *mut c_void, _: u64, _: *mut u8, _: usize) -> bool {
        false
    }

    unsafe extern "C-unwind" fn write(_: *mut c_void, _: u64, _: *const u8, _: usize) -> bool {
        false
    }

    fn callbacks() -> RvgWirelessCallbacks {
        RvgWirelessCallbacks {
            struct_size: sized::size_u32::<RvgWirelessCallbacks>(),
            ctx: std::ptr::null_mut(),
            destroy: Some(destroy),
            dma_read: Some(read),
            dma_write: Some(write),
            set_interrupt: None,
        }
    }

    fn config(callbacks: &RvgWirelessCallbacks) -> RvgWirelessDeviceConfig {
        RvgWirelessDeviceConfig {
            struct_size: sized::size_u32::<RvgWirelessDeviceConfig>(),
            callbacks,
            mac: [2, 0, 0, 0, 0, 1],
            pci_device_id: 0x1234,
            subsystem_vendor_id: 0,
            subsystem_id: 0,
            chip_id: 0x5678,
            chip_revision: 4,
        }
    }

    /// A device answers its chip's number through BAR 0, and its release runs the destroy once
    #[test]
    fn create_read_release() {
        let cb = callbacks();
        let c = config(&cb);
        let mut d = std::ptr::null_mut();
        let before = DESTROYS.load(Ordering::SeqCst);
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(unsafe { rvg_wireless_device_create(&c, &mut d) }, RVG_OK);
        // SAFETY: `d` is live until its release.
        unsafe {
            let id = rvg_wireless_device_mmio_read(d, RVG_WIRELESS_PCI_BAR_REGISTERS, 0, 4);
            assert_eq!(id & 0xffff, 0x5678);
            assert_eq!(rvg_wireless_device_mmio_read(d, 1, 0, 4), 0);
            rvg_wireless_device_config_write(d, RVG_WIRELESS_CONFIG_WINDOW_A, 0x1800_0000, 4);
            rvg_wireless_device_mmio_write(d, RVG_WIRELESS_PCI_BAR_MEMORY, 0x16_0000, 1, 4);
            rvg_wireless_device_reset(d);
            rvg_wireless_device_write_counts(d);
            rvg_wireless_device_release(d);
            rvg_wireless_device_release(std::ptr::null_mut());
        }
        assert_eq!(DESTROYS.load(Ordering::SeqCst), before + 1);
    }

    /// A config without DMA, or with an ID of 0, is refused and its table's destroy runs; a
    /// struct size past the library's with non-zero bytes is unsupported
    #[test]
    fn refusals() {
        let mut cb = callbacks();
        cb.dma_write = None;
        let c = config(&cb);
        let mut d = std::ptr::null_mut();
        let before = DESTROYS.load(Ordering::SeqCst);
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(
            unsafe { rvg_wireless_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        assert_eq!(DESTROYS.load(Ordering::SeqCst), before + 1);
        let cb = callbacks();
        let mut c = config(&cb);
        c.chip_id = 0;
        // SAFETY: as above.
        assert_eq!(
            unsafe { rvg_wireless_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        // SAFETY: NULL config.
        assert_eq!(
            unsafe { rvg_wireless_device_create(std::ptr::null(), &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        let mut big = [0u8; 256];
        let c = config(&cb);
        // SAFETY: the config's bytes into a larger buffer, its size set past the library's.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const c).cast::<u8>(),
                big.as_mut_ptr(),
                size_of::<RvgWirelessDeviceConfig>(),
            );
        }
        big[..4].copy_from_slice(&256u32.to_le_bytes());
        big[200] = 1;
        // SAFETY: 256 readable bytes that start the config.
        assert_eq!(
            unsafe { rvg_wireless_device_create(big.as_ptr().cast(), &mut d) },
            RVG_ERR_UNSUPPORTED
        );
        assert!(d.is_null());
    }

    /// A MAC of all zeros is refused, as the Bluetooth device's address of all zeros is
    #[test]
    fn an_all_zero_mac_is_refused() {
        let cb = callbacks();
        let mut c = config(&cb);
        c.mac = [0; 6];
        let mut d = std::ptr::null_mut();
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(
            unsafe { rvg_wireless_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        assert!(d.is_null());
    }

    /// A multicast MAC is refused: a station's address is a unicast one, bit 0 of its first byte
    /// clear
    #[test]
    fn a_multicast_mac_is_refused() {
        let cb = callbacks();
        let mut c = config(&cb);
        c.mac = [0x01, 0x00, 0x5e, 0x00, 0x00, 0x01];
        let mut d = std::ptr::null_mut();
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(
            unsafe { rvg_wireless_device_create(&c, &mut d) },
            RVG_ERR_INVALID_ARGUMENT
        );
        assert!(d.is_null());
        c.mac = [0x02, 0x00, 0x5e, 0x00, 0x00, 0x01];
        // SAFETY: as above.
        assert_eq!(unsafe { rvg_wireless_device_create(&c, &mut d) }, RVG_OK);
        // SAFETY: the device just made.
        unsafe { rvg_wireless_device_release(d) };
    }
}
