//! The host's USB devices on Windows, as QEMU's `usb-host` sees them ([`listing`]): listed
//! through QEMU's own `libusb-1.0.dll`, on UsbDk where libusb takes it, as QEMU asks, and named
//! from Windows' records of its devices (the configuration manager's properties and the
//! registry's `Enum\USB`). Nothing here opens a device: libusb lists them without
//! `libusb_open`, so the listing takes no device from Windows.
//!
//! The listing also says which device holds a disk the host uses, the guard's answer
//! ([`super::pnp::held`], from Windows' device tree and volumes, which `pnp` here reads): such a
//! device is not usable, and a choice or a start that gives it is refused, as on Linux. Under
//! WinUSB a disk on Windows' USB storage driver is also one QEMU can't open; under UsbDk QEMU can
//! open every device, the host's disks among them, and only the guard keeps a guest from the
//! disk Windows runs from (inferred from UsbDk's design: no host of ours has UsbDk installed).

use crate::host::Profile;
use crate::usb::{HostDevice, class_kind, port_order};
use std::ffi::{OsStr, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{ERROR_SUCCESS, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows_sys::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_SZ, RegCloseKey, RegEnumKeyExW, RegOpenKeyExW,
    RegQueryValueExW,
};

mod pnp;

const LIBUSB_OPTION_USE_USBDK: c_int = 1;
const CM_LOCATE_DEVNODE_NORMAL: u32 = 0;
const CM_LOCATE_DEVNODE_PHANTOM: u32 = 1;

#[repr(C)]
struct LibusbDeviceDescriptor {
    b_length: u8,
    b_descriptor_type: u8,
    bcd_usb: u16,
    b_device_class: u8,
    b_device_sub_class: u8,
    b_device_protocol: u8,
    b_max_packet_size0: u8,
    id_vendor: u16,
    id_product: u16,
    bcd_device: u16,
    i_manufacturer: u8,
    i_product: u8,
    i_serial_number: u8,
    b_num_configurations: u8,
}

#[repr(C)]
struct LibusbInterfaceDescriptor {
    b_length: u8,
    b_descriptor_type: u8,
    b_interface_number: u8,
    b_alternate_setting: u8,
    b_num_endpoints: u8,
    b_interface_class: u8,
    b_interface_sub_class: u8,
    b_interface_protocol: u8,
    i_interface: u8,
    endpoint: *const c_void,
    extra: *const u8,
    extra_length: c_int,
}

#[repr(C)]
struct LibusbInterface {
    altsetting: *const LibusbInterfaceDescriptor,
    num_altsetting: c_int,
}

#[repr(C)]
struct LibusbConfigDescriptor {
    b_length: u8,
    b_descriptor_type: u8,
    w_total_length: u16,
    b_num_interfaces: u8,
    b_configuration_value: u8,
    i_configuration: u8,
    bm_attributes: u8,
    max_power: u8,
    interface: *const LibusbInterface,
    extra: *const u8,
    extra_length: c_int,
}

type FnInit = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnExit = unsafe extern "C" fn(*mut c_void);
type FnSetOption = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnGetDeviceList = unsafe extern "C" fn(*mut c_void, *mut *mut *mut c_void) -> isize;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut c_void, c_int);
type FnGetDeviceDescriptor =
    unsafe extern "C" fn(*mut c_void, *mut LibusbDeviceDescriptor) -> c_int;
type FnGetActiveConfigDescriptor =
    unsafe extern "C" fn(*mut c_void, *mut *mut LibusbConfigDescriptor) -> c_int;
type FnFreeConfigDescriptor = unsafe extern "C" fn(*mut LibusbConfigDescriptor);
type FnGetBusNumber = unsafe extern "C" fn(*mut c_void) -> u8;
type FnGetDeviceAddress = unsafe extern "C" fn(*mut c_void) -> u8;
type FnGetPortNumbers = unsafe extern "C" fn(*mut c_void, *mut u8, c_int) -> c_int;

struct Libusb {
    init: FnInit,
    exit: FnExit,
    set_option: Option<FnSetOption>,
    get_device_list: FnGetDeviceList,
    free_device_list: FnFreeDeviceList,
    get_device_descriptor: FnGetDeviceDescriptor,
    get_active_config_descriptor: FnGetActiveConfigDescriptor,
    free_config_descriptor: FnFreeConfigDescriptor,
    get_bus_number: FnGetBusNumber,
    get_device_address: FnGetDeviceAddress,
    get_port_numbers: FnGetPortNumbers,
}

// SAFETY: `Libusb` holds function pointers from a DLL kept loaded for the process's lifetime.
unsafe impl Send for Libusb {}
unsafe impl Sync for Libusb {}

/// `s` as a NUL-terminated UTF-16 string, as Windows' `W` functions take it.
fn wide(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(Some(0)).collect()
}

/// [`wide`] of a `str`.
fn wide_str(s: &str) -> Vec<u16> {
    wide(OsStr::new(s))
}

/// The function `module` exports as `name`, NUL-terminated, as a `T`.
///
/// # Safety
///
/// `module` is loaded, and the function has `T`'s signature.
unsafe fn load_sym<T>(module: HMODULE, name: &[u8]) -> Option<T> {
    // SAFETY: caller passes a loaded module handle and a NUL-terminated ASCII symbol name whose
    // ABI matches `T`.
    let sym = unsafe { GetProcAddress(module, name.as_ptr()) }?;
    // SAFETY: `T` is a function pointer matching the exported C symbol.
    Some(unsafe { std::mem::transmute_copy(&sym) })
}

/// Loads the DLL at `path`, an absolute path, and the DLLs it imports from its own directory or
/// System32 only: never from the search path, where a DLL of the same name in the current
/// directory or on PATH would be loaded into reims-ctl instead.
fn load_libusb_at(path: &Path) -> Option<HMODULE> {
    let w = wide(std::path::absolute(path).ok()?.as_os_str());
    // SAFETY: `w` is NUL-terminated UTF-16 naming an absolute path, as
    // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR requires.
    let h = unsafe {
        LoadLibraryExW(
            w.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    (!h.is_null()).then_some(h)
}

/// QEMU's own `libusb-1.0.dll`, beside its binary, where scripts/install-ctl.sh copies the
/// CLANG64 DLLs QEMU loads: the listing then sees the devices through the libusb QEMU drives
/// them with. Else why it can't, where QEMU or its libusb is missing or that is no libusb
/// ([`crate::usb::libusb_beside`]).
fn libusb() -> Result<&'static Libusb, &'static str> {
    static LIB: OnceLock<Result<Libusb, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        crate::usb::libusb_beside(
            &crate::install::qemu_binary(Profile::Q35X86_64),
            load_libusb,
        )
    })
    .as_ref()
    .map_err(String::as_str)
}

/// Why the host's USB devices can't be listed, where QEMU's libusb can't be loaded
/// ([`libusb`]).
pub fn unlisted() -> Option<String> {
    libusb().err().map(String::from)
}

/// The libusb at `path`, with the functions the listing calls; None where it is no libusb.
fn load_libusb(path: &Path) -> Option<Libusb> {
    let module = load_libusb_at(path)?;
    // SAFETY: `module` is a loaded `libusb-1.0.dll` exporting these C functions.
    unsafe {
        Some(Libusb {
            init: load_sym(module, b"libusb_init\0")?,
            exit: load_sym(module, b"libusb_exit\0")?,
            set_option: load_sym(module, b"libusb_set_option\0"),
            get_device_list: load_sym(module, b"libusb_get_device_list\0")?,
            free_device_list: load_sym(module, b"libusb_free_device_list\0")?,
            get_device_descriptor: load_sym(module, b"libusb_get_device_descriptor\0")?,
            get_active_config_descriptor: load_sym(
                module,
                b"libusb_get_active_config_descriptor\0",
            )?,
            free_config_descriptor: load_sym(module, b"libusb_free_config_descriptor\0")?,
            get_bus_number: load_sym(module, b"libusb_get_bus_number\0")?,
            get_device_address: load_sym(module, b"libusb_get_device_address\0")?,
            get_port_numbers: load_sym(module, b"libusb_get_port_numbers\0")?,
        })
    }
}

/// The driver QEMU's libusb opens a device through: UsbDk where libusb takes
/// `LIBUSB_OPTION_USE_USBDK`, which QEMU asks for at every start on Windows (`usb_host_init`),
/// else libusb's WinUSB backend, which also drives devices bound to libusbK or libusb0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    UsbDk,
    WinUsb,
}

impl Backend {
    /// Its name, as `doctor` shows it.
    pub fn name(self) -> &'static str {
        match self {
            Backend::UsbDk => "UsbDk",
            Backend::WinUsb => "WinUSB",
        }
    }
}

/// A new libusb context, on UsbDk where libusb takes it, as QEMU's `usb_host_init` asks, and the
/// backend it is on.
fn open_ctx(lib: &Libusb) -> Option<(*mut c_void, Backend)> {
    let mut ctx: *mut c_void = std::ptr::null_mut();
    // SAFETY: `ctx` is a valid out-pointer for `libusb_init`.
    if unsafe { (lib.init)(&mut ctx) } != 0 || ctx.is_null() {
        return None;
    }
    let usbdk = match lib.set_option {
        // SAFETY: `ctx` is initialized; `LIBUSB_OPTION_USE_USBDK` takes no extra arguments.
        Some(set_option) => unsafe { set_option(ctx, LIBUSB_OPTION_USE_USBDK) == 0 },
        None => false,
    };
    Some((
        ctx,
        if usbdk {
            Backend::UsbDk
        } else {
            Backend::WinUsb
        },
    ))
}

/// The USB devices plugged into this Windows host, other than hubs, by bus and port, and the
/// backend QEMU's libusb opens them through. One libusb context lists them and decides the
/// backend, and each device's [`HostDevice::openable`] follows from it: every device under
/// UsbDk, else one whose driver is WinUSB, libusbK or libusb0. libusb lists the devices without
/// opening any (no `libusb_open`), so the listing takes none from Windows.
///
/// A device's name and its driver are looked up by its vendor and product IDs, in Windows'
/// records of the devices it has seen: two devices with the same IDs get one name and one answer
/// for both, whichever port each is on. The disk the host uses that a device holds
/// ([`HostDevice::holds`]) is its own, by its ports ([`super::pnp::held`]).
pub fn listing() -> (Vec<HostDevice>, Backend) {
    let Ok(lib) = libusb() else {
        return (Vec::new(), Backend::WinUsb);
    };
    let Some((ctx, backend)) = open_ctx(lib) else {
        return (Vec::new(), Backend::WinUsb);
    };
    let mut out = Vec::new();
    let mut list: *mut *mut c_void = std::ptr::null_mut();
    // SAFETY: `ctx` is valid; `list` receives the heap array freed below.
    let count = unsafe { (lib.get_device_list)(ctx, &mut list) };
    if count > 0 && !list.is_null() {
        // SAFETY: `libusb_get_device_list` guarantees `count` device pointers in `list`.
        let devs = unsafe { std::slice::from_raw_parts(list, count as usize) };
        for &dev in devs {
            if dev.is_null() {
                continue;
            }
            let mut desc = std::mem::MaybeUninit::<LibusbDeviceDescriptor>::zeroed();
            // SAFETY: `dev` is a valid `libusb_device*` and `desc` is writable.
            if unsafe { (lib.get_device_descriptor)(dev, desc.as_mut_ptr()) } != 0 {
                continue;
            }
            // SAFETY: initialized on success above.
            let desc = unsafe { desc.assume_init() };
            // QEMU passes no hub through (usb_host_auto_check).
            if desc.b_device_class == 0x09 {
                continue;
            }
            // SAFETY: `dev` is valid; `ports` holds up to 7 USB tiers.
            let (bus, address, port) = unsafe {
                let bus = u32::from((lib.get_bus_number)(dev));
                let addr = u32::from((lib.get_device_address)(dev));
                let mut ports = [0u8; 7];
                let pn = (lib.get_port_numbers)(dev, ports.as_mut_ptr(), ports.len() as c_int);
                if bus == 0 || pn <= 0 || pn as usize > ports.len() {
                    continue;
                }
                let chain = ports[..pn as usize]
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join(".");
                (bus, addr, format!("{bus}-{chain}"))
            };
            let kinds = read_kinds(lib, dev, desc.id_vendor, desc.id_product);
            let name = device_name(desc.id_vendor, desc.id_product);
            let openable =
                backend == Backend::UsbDk || has_libusb_driver(desc.id_vendor, desc.id_product);
            out.push(HostDevice {
                vendor: desc.id_vendor,
                product: desc.id_product,
                port,
                bus,
                address,
                name,
                kinds,
                openable,
                holds: None,
            });
        }
        // SAFETY: `list` came from `libusb_get_device_list`.
        unsafe { (lib.free_device_list)(list, 1) };
    }
    // SAFETY: `ctx` was initialized by `libusb_init`.
    unsafe { (lib.exit)(ctx) };
    out.sort_by_key(|d| port_order(&d.port));
    let held = super::pnp::held(&out, backend == Backend::UsbDk, &pnp::Live);
    for (d, k) in out.iter_mut().zip(held) {
        d.holds = k;
    }
    (out, backend)
}

/// What `dev`'s interfaces say it is ([`class_kind`]), by the first alternate setting of each
/// interface of its active configuration, and iOS for Apple's devices QEMU never resets
/// ([`crate::usb::never_reset`]).
fn read_kinds(lib: &Libusb, dev: *mut c_void, vendor: u16, product: u16) -> Vec<&'static str> {
    let mut kinds = Vec::new();
    let mut cfg: *mut LibusbConfigDescriptor = std::ptr::null_mut();
    // SAFETY: `dev` is valid; `cfg` is freed below when non-null.
    if unsafe { (lib.get_active_config_descriptor)(dev, &mut cfg) } == 0 && !cfg.is_null() {
        // SAFETY: `cfg` is a valid active config descriptor returned by libusb.
        unsafe {
            let n = usize::from((*cfg).b_num_interfaces);
            if n > 0 && !(*cfg).interface.is_null() {
                let interfaces = std::slice::from_raw_parts((*cfg).interface, n);
                for intf in interfaces {
                    if intf.num_altsetting > 0 && !intf.altsetting.is_null() {
                        let a = &*intf.altsetting;
                        if let Some(k) = class_kind(
                            a.b_interface_class,
                            a.b_interface_sub_class,
                            a.b_interface_protocol,
                        ) && !kinds.contains(&k)
                        {
                            kinds.push(k);
                        }
                    }
                }
            }
            (lib.free_config_descriptor)(cfg);
        }
    }
    if crate::usb::never_reset(vendor, product) && !kinds.contains(&"iOS") {
        kinds.push("iOS");
    }
    kinds
}

/// A `DEVPROPKEY`, a device property's ID: its property set's GUID and its number in the set.
#[repr(C)]
struct DevPropKey {
    fmtid: [u8; 16],
    pid: u32,
}

/// `DEVPKEY_Device_BusReportedDeviceDesc` (`{540b947e-8b40-45bc-a8a2-6a0b894cbda2}`, 4): the
/// USB product string cached by Windows PnP, readable without opening the device.
const DEVPKEY_BUS_REPORTED_DESC: DevPropKey = DevPropKey {
    fmtid: [
        0x7e, 0x94, 0x0b, 0x54, 0x40, 0x8b, 0xbc, 0x45, 0xa8, 0xa2, 0x6a, 0x0b, 0x89, 0x4c, 0xbd,
        0xa2,
    ],
    pid: 4,
};

type FnCmLocateDevNodeW = unsafe extern "system" fn(*mut u32, *const u16, u32) -> u32;
type FnCmGetDevNodePropertyW =
    unsafe extern "system" fn(u32, *const DevPropKey, *mut u32, *mut u8, *mut u32, u32) -> u32;

/// The configuration manager's functions the naming calls, from System32's `cfgmgr32.dll`.
struct CfgMgr32 {
    locate: FnCmLocateDevNodeW,
    get_prop: FnCmGetDevNodePropertyW,
}

// SAFETY: function pointers from `cfgmgr32.dll`, loaded for process lifetime.
unsafe impl Send for CfgMgr32 {}
unsafe impl Sync for CfgMgr32 {}

fn cfgmgr32() -> Option<&'static CfgMgr32> {
    static CM: OnceLock<Option<CfgMgr32>> = OnceLock::new();
    CM.get_or_init(|| {
        let w = wide_str("cfgmgr32.dll");
        // SAFETY: `w` is NUL-terminated UTF-16. Windows' own copy, from System32 alone, never one
        // of the same name on the search path.
        let module = unsafe {
            LoadLibraryExW(
                w.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return None;
        }
        // SAFETY: `module` is `cfgmgr32.dll` exporting these Win32 functions.
        unsafe {
            Some(CfgMgr32 {
                locate: load_sym(module, b"CM_Locate_DevNodeW\0")?,
                get_prop: load_sym(module, b"CM_Get_DevNode_PropertyW\0")?,
            })
        }
    })
    .as_ref()
}

/// The product string the device instance `dev_id` (`USB\VID_vvvv&PID_pppp\<instance>`)
/// reported on its bus, as Windows keeps it, read without opening the device; with `flags`
/// `CM_LOCATE_DEVNODE_PHANTOM`, also of an instance not plugged in.
fn bus_reported_desc(dev_id: &str, flags: u32) -> Option<String> {
    let cm = cfgmgr32()?;
    let id_w = wide_str(dev_id);
    let mut devinst = 0u32;
    // SAFETY: `id_w` is NUL-terminated UTF-16 and `devinst` is a valid out-pointer.
    if unsafe { (cm.locate)(&mut devinst, id_w.as_ptr(), flags) } != 0 {
        return None;
    }
    let mut prop_type = 0u32;
    let mut buf = [0u16; 256];
    let mut bytes = (buf.len() * 2) as u32;
    // SAFETY: `buf` is valid for `bytes` bytes; `DEVPKEY_BUS_REPORTED_DESC` is static.
    let rc = unsafe {
        (cm.get_prop)(
            devinst,
            &DEVPKEY_BUS_REPORTED_DESC,
            &mut prop_type,
            buf.as_mut_ptr().cast::<u8>(),
            &mut bytes,
            0,
        )
    };
    if rc != 0 || bytes < 2 {
        return None;
    }
    let units = ((bytes as usize) / 2).min(buf.len());
    let len = buf[..units].iter().position(|&c| c == 0).unwrap_or(units);
    let s = String::from_utf16_lossy(&buf[..len]).trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// An open registry key, closed when dropped.
struct RegKey(HKEY);

impl Drop for RegKey {
    fn drop(&mut self) {
        // SAFETY: `self.0` was opened by `RegOpenKeyExW`.
        unsafe {
            RegCloseKey(self.0);
        }
    }
}

/// `subkey` of `root`, opened to read.
fn reg_open(root: HKEY, subkey: &str) -> Option<RegKey> {
    let w = wide_str(subkey);
    let mut h: HKEY = std::ptr::null_mut();
    // SAFETY: `w` is NUL-terminated UTF-16; `h` receives the opened handle.
    let rc = unsafe { RegOpenKeyExW(root, w.as_ptr(), 0, KEY_READ, &mut h) };
    (rc == ERROR_SUCCESS && !h.is_null()).then_some(RegKey(h))
}

/// The names of `key`'s subkeys.
fn reg_subkeys(key: &RegKey) -> Vec<String> {
    let mut out = Vec::new();
    let mut idx = 0u32;
    loop {
        let mut buf = [0u16; 256];
        let mut len = buf.len() as u32;
        // SAFETY: `buf` holds `len` UTF-16 code units; `key.0` is valid.
        let rc = unsafe {
            RegEnumKeyExW(
                key.0,
                idx,
                buf.as_mut_ptr(),
                &mut len,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != ERROR_SUCCESS {
            break;
        }
        out.push(String::from_utf16_lossy(&buf[..len as usize]));
        idx += 1;
    }
    out
}

/// `key`'s string value `value`, trimmed; None where it is missing, empty or not a string.
fn reg_string(key: &RegKey, value: &str) -> Option<String> {
    let w = wide_str(value);
    let mut kind = 0u32;
    let mut buf = [0u16; 256];
    let mut bytes = (buf.len() * 2) as u32;
    // SAFETY: `w` is NUL-terminated UTF-16 and `buf` is writable for `bytes` bytes.
    let rc = unsafe {
        RegQueryValueExW(
            key.0,
            w.as_ptr(),
            std::ptr::null_mut(),
            &mut kind,
            buf.as_mut_ptr().cast::<u8>(),
            &mut bytes,
        )
    };
    if rc != ERROR_SUCCESS || kind != REG_SZ || bytes < 2 {
        return None;
    }
    let units = ((bytes as usize) / 2).min(buf.len());
    let len = buf[..units].iter().position(|&c| c == 0).unwrap_or(units);
    let s = String::from_utf16_lossy(&buf[..len]).trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// The text of a device description, which an INF's reference can precede:
/// `@usb.inf,%usb\composite.devicedesc%;USB Composite Device` reads `USB Composite Device`.
fn clean_device_desc(s: &str) -> &str {
    s.rsplit_once(';').map_or(s, |(_, tail)| tail).trim()
}

/// Whether `s` is a name Windows' own drivers give any device of a class, which names no device.
fn is_generic_usb_name(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "usb composite device"
            | "usb input device"
            | "generic usb hub"
            | "usb mass storage device"
            | "usb video device"
    )
}

/// [`is_generic_usb_name`] of a device description, which also holds where its INF reference is
/// one of Windows' own class drivers' (composite, HID, hubs, generic storage and video): a
/// localized Windows names those in its own language.
fn is_generic_device_desc(raw: &str) -> bool {
    if let Some((prefix, _)) = raw.rsplit_once(';') {
        let low = prefix.to_ascii_lowercase();
        if (low.starts_with("@usb.inf,")
            && (low.contains("%usb\\composite.devicedesc%")
                || low.contains("%usb\\generic.devicedesc%")))
            || (low.starts_with("@input.inf,") && low.contains("%hid.devicedesc%"))
            || low.starts_with("@usbhub3.inf,")
            || low.starts_with("@usbhub.inf,")
            || (low.starts_with("@usbstor.inf,") && low.contains("%generic"))
            || (low.starts_with("@usbvideo.inf,") && low.contains("%usbvideo.devicedesc%"))
        {
            return true;
        }
    }
    is_generic_usb_name(clean_device_desc(raw))
}

/// The name of the device with these IDs, the first of: the product string a plugged-in instance
/// reported on its bus, that of one not plugged in, an instance's `FriendlyName`, its
/// `DeviceDesc`, and those of the interfaces of a composite device (`&MI_00` to `&MI_03`); else
/// iOS's or `USB device`. Generic names are passed over. By IDs alone, so two devices alike get
/// one name.
fn device_name(vendor: u16, product: u16) -> String {
    let key_base = format!("VID_{vendor:04X}&PID_{product:04X}");
    let mut fallback_phantom: Option<String> = None;
    let mut fallback_friendly: Option<String> = None;
    let mut fallback_desc: Option<String> = None;

    if let Some(dev_key) = reg_open(
        HKEY_LOCAL_MACHINE,
        &format!(r"SYSTEM\CurrentControlSet\Enum\USB\{key_base}"),
    ) {
        for inst in reg_subkeys(&dev_key) {
            let dev_id = format!(r"USB\{key_base}\{inst}");
            if let Some(desc) = bus_reported_desc(&dev_id, CM_LOCATE_DEVNODE_NORMAL)
                && !is_generic_usb_name(&desc)
            {
                return desc;
            }
            if fallback_phantom.is_none() {
                fallback_phantom = bus_reported_desc(&dev_id, CM_LOCATE_DEVNODE_PHANTOM)
                    .filter(|s| !is_generic_usb_name(s));
            }
            if let Some(ik) = reg_open(dev_key.0, &inst) {
                if fallback_friendly.is_none() {
                    fallback_friendly = reg_string(&ik, "FriendlyName")
                        .filter(|s| !is_generic_device_desc(s))
                        .map(|s| clean_device_desc(&s).to_string())
                        .filter(|s| !s.is_empty());
                }
                if fallback_desc.is_none() {
                    fallback_desc = reg_string(&ik, "DeviceDesc")
                        .filter(|s| !is_generic_device_desc(s))
                        .map(|s| clean_device_desc(&s).to_string())
                        .filter(|s| !s.is_empty());
                }
            }
        }
    }

    if let Some(name) = fallback_phantom.or(fallback_friendly).or(fallback_desc) {
        return name;
    }

    // For composite devices whose parent only says "USB Composite Device", check child MI_00..03.
    for mi in 0..4 {
        let sub = format!(r"SYSTEM\CurrentControlSet\Enum\USB\{key_base}&MI_{mi:02X}");
        let Some(mi_key) = reg_open(HKEY_LOCAL_MACHINE, &sub) else {
            continue;
        };
        for inst in reg_subkeys(&mi_key) {
            let Some(ik) = reg_open(mi_key.0, &inst) else {
                continue;
            };
            for field in ["FriendlyName", "DeviceDesc"] {
                if let Some(raw) = reg_string(&ik, field)
                    && !is_generic_device_desc(&raw)
                {
                    let clean = clean_device_desc(&raw);
                    if !clean.is_empty() {
                        return clean.to_string();
                    }
                }
            }
        }
    }

    if crate::usb::never_reset(vendor, product) {
        return "Apple iOS device".into();
    }
    "USB device".into()
}

/// Whether an instance of the device with these IDs has WinUSB, libusbK or libusb0 as its
/// driver (its `Service`), which libusb's WinUSB backend opens.
fn has_libusb_driver(vendor: u16, product: u16) -> bool {
    let key_base = format!(r"SYSTEM\CurrentControlSet\Enum\USB\VID_{vendor:04X}&PID_{product:04X}");
    let Some(dev_key) = reg_open(HKEY_LOCAL_MACHINE, &key_base) else {
        return false;
    };
    for inst in reg_subkeys(&dev_key) {
        if let Some(ik) = reg_open(dev_key.0, &inst)
            && let Some(svc) = reg_string(&ik, "Service")
        {
            let low = svc.to_ascii_lowercase();
            if matches!(low.as_str(), "winusb" | "libusbk" | "libusb0") {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device description's INF reference is no part of its name.
    #[test]
    fn a_device_description_is_named_without_its_inf_reference() {
        assert_eq!(
            clean_device_desc("@oem40.inf,%generic.devicedesc%;MediaTek Bluetooth Adapter"),
            "MediaTek Bluetooth Adapter"
        );
        assert_eq!(clean_device_desc("  HD Webcam  "), "HD Webcam");
    }

    /// The names Windows' class drivers give, in English or by their INF reference in any
    /// language, name no device; a vendor's INF or a plain name does.
    #[test]
    fn windows_class_driver_names_name_no_device() {
        assert!(is_generic_usb_name("USB Composite Device"));
        assert!(is_generic_usb_name("usb input device"));
        assert!(!is_generic_usb_name("HD Webcam"));

        assert!(is_generic_device_desc(
            "@usb.inf,%usb\\composite.devicedesc%;USB Composite Device"
        ));
        assert!(is_generic_device_desc(
            "@usb.inf,%usb\\composite.devicedesc%;Localized Composite"
        ));
        assert!(is_generic_device_desc(
            "@input.inf,%hid.devicedesc%;Localized Input"
        ));
        assert!(is_generic_device_desc(
            "@usbhub3.inf,%usbhub3.usb30hubdesc%;Generic SuperSpeed USB Hub"
        ));
        assert!(!is_generic_device_desc(
            "@oem40.inf,%generic.devicedesc%;MediaTek Bluetooth Adapter"
        ));
        assert!(!is_generic_device_desc("HD Webcam"));
    }
}
