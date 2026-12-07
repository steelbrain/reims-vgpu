//! Windows' answers to the guard's questions ([`crate::usb::pnp::Query`]): its volumes, where
//! each is mounted and the disks it lies on; its disks, by number, each with its device
//! instance; and its device tree, each node's parent and USB port, from System32's
//! `cfgmgr32.dll`. A volume or a disk is opened for no access, which its questions need
//! (IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, IOCTL_STORAGE_GET_DEVICE_NUMBER and
//! IOCTL_DISK_GET_DRIVE_GEOMETRY_EX are FILE_ANY_ACCESS ioctls): no administrator, and nothing
//! read from a disk.

use super::{load_sym, wide_str};
use crate::usb::pnp::{Disk, Query, Volume};
use std::fs::File;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{DEVPROPKEY, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    FindFirstVolumeW, FindNextVolumeW, FindVolumeClose, GetVolumeNameForVolumeMountPointW,
    GetVolumePathNameW, GetVolumePathNamesForVolumeNameW, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
};
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::{
    DISK_EXTENT, DISK_GEOMETRY_EX, GUID_DEVINTERFACE_DISK, IOCTL_DISK_GET_DRIVE_GEOMETRY_EX,
    IOCTL_STORAGE_GET_DEVICE_NUMBER, STORAGE_DEVICE_NUMBER,
};
use windows_sys::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows_sys::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
use windows_sys::core::GUID;

/// The configuration manager's answers (cfgmgr32.h): done, and a buffer too small for it.
const CR_SUCCESS: u32 = 0;
const CR_BUFFER_SMALL: u32 = 0x1a;
/// A node as the tree has it now, and the interfaces of devices plugged in (cfgmgr32.h).
const CM_LOCATE_DEVNODE_NORMAL: u32 = 0;
const CM_GET_DEVICE_INTERFACE_LIST_PRESENT: u32 = 0;
/// The most UTF-16 units of a device instance ID, its NUL among them (cfgmgr32.h).
const MAX_DEVICE_ID_LEN: usize = 200;
/// A property's types (devpropdef.h): a string, a list of strings, a 32-bit number.
const DEVPROP_TYPE_STRING: u32 = 0x12;
const DEVPROP_TYPE_STRING_LIST: u32 = 0x2012;
const DEVPROP_TYPE_UINT32: u32 = 0x07;

const fn key(fmtid: u128, pid: u32) -> DEVPROPKEY {
    DEVPROPKEY {
        fmtid: GUID::from_u128(fmtid),
        pid,
    }
}

/// The property set of a device node's own properties (devpkey.h).
const DEVICE: u128 = 0xa45c254e_df1c_4efd_8020_67d146a850e0;
/// `DEVPKEY_Device_DeviceDesc`, `_FriendlyName`, `_LocationInfo`, `_Address`, `_LocationPaths`
/// and `_InstanceId` (devpkey.h).
const DEVICE_DESC: DEVPROPKEY = key(DEVICE, 2);
const FRIENDLY_NAME: DEVPROPKEY = key(DEVICE, 14);
const LOCATION_INFO: DEVPROPKEY = key(DEVICE, 15);
const ADDRESS: DEVPROPKEY = key(DEVICE, 30);
const LOCATION_PATHS: DEVPROPKEY = key(DEVICE, 37);
const INSTANCE_ID: DEVPROPKEY = key(0x78c34fc8_104a_4aca_9ea4_524d52996e57, 256);

type FnLocate = unsafe extern "system" fn(*mut u32, *const u16, u32) -> u32;
type FnParent = unsafe extern "system" fn(*mut u32, u32, u32) -> u32;
type FnDeviceId = unsafe extern "system" fn(u32, *mut u16, u32, u32) -> u32;
type FnNodeProperty =
    unsafe extern "system" fn(u32, *const DEVPROPKEY, *mut u32, *mut u8, *mut u32, u32) -> u32;
type FnListSize = unsafe extern "system" fn(*mut u32, *const GUID, *const u16, u32) -> u32;
type FnList = unsafe extern "system" fn(*const GUID, *const u16, *mut u16, u32, u32) -> u32;
type FnInterfaceProperty = unsafe extern "system" fn(
    *const u16,
    *const DEVPROPKEY,
    *mut u32,
    *mut u8,
    *mut u32,
    u32,
) -> u32;

/// The configuration manager's functions the guard's questions call.
struct Cm {
    locate: FnLocate,
    parent: FnParent,
    device_id: FnDeviceId,
    node_property: FnNodeProperty,
    list_size: FnListSize,
    list: FnList,
    interface_property: FnInterfaceProperty,
}

/// [`Cm`], from Windows' own `cfgmgr32.dll`, in System32, never one of its name on the search
/// path; None where it can't be loaded.
fn cm() -> Option<&'static Cm> {
    static CM: OnceLock<Option<Cm>> = OnceLock::new();
    CM.get_or_init(|| {
        let w = wide_str("cfgmgr32.dll");
        // SAFETY: `w` is NUL-terminated UTF-16.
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
        // SAFETY: `module` is cfgmgr32.dll, which exports these functions with these signatures
        // (cfgmgr32.h).
        unsafe {
            Some(Cm {
                locate: load_sym(module, b"CM_Locate_DevNodeW\0")?,
                parent: load_sym(module, b"CM_Get_Parent\0")?,
                device_id: load_sym(module, b"CM_Get_Device_IDW\0")?,
                node_property: load_sym(module, b"CM_Get_DevNode_PropertyW\0")?,
                list_size: load_sym(module, b"CM_Get_Device_Interface_List_SizeW\0")?,
                list: load_sym(module, b"CM_Get_Device_Interface_ListW\0")?,
                interface_property: load_sym(module, b"CM_Get_Device_Interface_PropertyW\0")?,
            })
        }
    })
    .as_ref()
}

/// The UTF-16 string in `units`, up to its first NUL.
fn string(units: &[u16]) -> String {
    let n = units.iter().position(|&c| c == 0).unwrap_or(units.len());
    String::from_utf16_lossy(&units[..n])
}

/// The strings of the list in `units`, each NUL-terminated, the list ended by an empty one.
fn strings(units: &[u16]) -> Vec<String> {
    units
        .split(|&c| c == 0)
        .take_while(|s| !s.is_empty())
        .map(String::from_utf16_lossy)
        .collect()
}

/// A property's bytes as UTF-16 units.
fn units(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// A property, its type and its bytes, as `get` (the type, a buffer, the buffer's size in bytes)
/// reads it: asked first with no buffer, for its size, then into a buffer of that size. None
/// where it has none.
fn property(get: impl Fn(&mut u32, *mut u8, &mut u32) -> u32) -> Option<(u32, Vec<u8>)> {
    let (mut kind, mut size) = (0u32, 0u32);
    get(&mut kind, std::ptr::null_mut(), &mut size);
    if size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    if get(&mut kind, buf.as_mut_ptr(), &mut size) != CR_SUCCESS {
        return None;
    }
    buf.truncate(size as usize);
    Some((kind, buf))
}

/// The node of the device instance `instance`; None where the tree has none now.
fn devinst(cm: &Cm, instance: &str) -> Option<u32> {
    let w = wide_str(instance);
    let mut node = 0u32;
    // SAFETY: `w` is NUL-terminated UTF-16; `node` receives the node.
    let rc = unsafe { (cm.locate)(&mut node, w.as_ptr(), CM_LOCATE_DEVNODE_NORMAL) };
    (rc == CR_SUCCESS).then_some(node)
}

/// The property `key` of the node `node`.
fn node_property(cm: &Cm, node: u32, key: &DEVPROPKEY) -> Option<(u32, Vec<u8>)> {
    // SAFETY: `property` passes a null buffer with a size of 0, or a buffer of `size` bytes.
    property(|kind, buf, size| unsafe { (cm.node_property)(node, key, kind, buf, size, 0) })
}

/// The string property `key` of the node `node`, where it is one and not empty.
fn node_text(cm: &Cm, node: u32, key: &DEVPROPKEY) -> Option<String> {
    match node_property(cm, node, key)? {
        (DEVPROP_TYPE_STRING, b) => Some(string(&units(&b))).filter(|s| !s.is_empty()),
        _ => None,
    }
}

/// The string property `key` of the device interface `path`, NUL-terminated UTF-16.
fn interface_text(cm: &Cm, path: &[u16], key: &DEVPROPKEY) -> Option<String> {
    // SAFETY: `path` is NUL-terminated; `property` passes a null buffer with a size of 0, or a
    // buffer of `size` bytes.
    let got = property(|kind, buf, size| unsafe {
        (cm.interface_property)(path.as_ptr(), key, kind, buf, size, 0)
    })?;
    match got {
        (DEVPROP_TYPE_STRING, b) => Some(string(&units(&b))).filter(|s| !s.is_empty()),
        _ => None,
    }
}

/// The number `s` starts with, as C's `atoi` reads it, which libusb does: 0 where it starts with
/// none.
fn atoi(s: &str) -> u32 {
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    s[..digits].parse().unwrap_or(0)
}

/// The volume or disk at `path`, a `\\?\` name, opened for no access, for questions of the
/// device alone.
fn open(path: &str) -> Option<File> {
    std::fs::OpenOptions::new().access_mode(0).open(path).ok()
}

/// The answer of the ioctl `code`, which takes no input, on `f`; None where it fails.
fn ioctl<O: Copy + Default>(f: &File, code: u32) -> Option<O> {
    let mut out = O::default();
    let mut got = 0u32;
    // SAFETY: `out` is writable for its size, which the call is told; the call is synchronous, on
    // a handle opened without overlapped I/O.
    let ok = unsafe {
        DeviceIoControl(
            f.as_raw_handle(),
            code,
            std::ptr::null(),
            0,
            std::ptr::from_mut(&mut out).cast(),
            size_of::<O>() as u32,
            &mut got,
            std::ptr::null_mut(),
        )
    } != 0;
    ok.then_some(out)
}

/// IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS's answer, `VOLUME_DISK_EXTENTS` with room for 32 extents.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Extents {
    count: u32,
    extents: [DISK_EXTENT; 32],
}

/// IOCTL_DISK_GET_DRIVE_GEOMETRY_EX's answer, with room after it for the partition and detection
/// records a disk's driver adds where they fit.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Geometry {
    geometry: DISK_GEOMETRY_EX,
    more: [u64; 32],
}

/// The disks the volume `volume` (`\\?\Volume{GUID}\`) lies on, by number.
fn extents(volume: &str) -> Vec<u32> {
    let Some(e) = open(volume.trim_end_matches('\\'))
        .and_then(|f| ioctl::<Extents>(&f, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS))
    else {
        return Vec::new();
    };
    let n = (e.count as usize).min(e.extents.len());
    e.extents[..n].iter().map(|x| x.DiskNumber).collect()
}

/// Where the volume `volume` is mounted: its drive letters and folders.
fn path_names(volume: &str) -> Vec<String> {
    let w = wide_str(volume);
    let mut buf = vec![0u16; 1024];
    for _ in 0..4 {
        let mut need = 0u32;
        // SAFETY: `w` is NUL-terminated UTF-16; `buf` holds the units the call is told.
        let ok = unsafe {
            GetVolumePathNamesForVolumeNameW(
                w.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut need,
            )
        } != 0;
        if ok {
            return strings(&buf);
        }
        // ERROR_MORE_DATA: `need` units hold them.
        if need as usize <= buf.len() {
            break;
        }
        buf.resize(need as usize, 0);
    }
    Vec::new()
}

/// The volume Windows runs from, `\\?\Volume{GUID}\`: the one its own directory is on.
fn system_volume() -> Option<String> {
    let mut dir = [0u16; 261];
    // SAFETY: `dir` holds the units the call is told.
    let n = unsafe { GetSystemWindowsDirectoryW(dir.as_mut_ptr(), dir.len() as u32) } as usize;
    if n == 0 || n >= dir.len() {
        return None;
    }
    let mut root = [0u16; 261];
    // SAFETY: `dir` holds a NUL-terminated path (n units below its size and a NUL); `root` holds
    // the units the call is told.
    if unsafe { GetVolumePathNameW(dir.as_ptr(), root.as_mut_ptr(), root.len() as u32) } == 0 {
        return None;
    }
    let mut name = [0u16; 261];
    // SAFETY: `root` holds the NUL-terminated mount point written above; `name` holds the units
    // the call is told.
    let ok = unsafe {
        GetVolumeNameForVolumeMountPointW(root.as_ptr(), name.as_mut_ptr(), name.len() as u32)
    } != 0;
    ok.then(|| string(&name))
}

/// The device interfaces of the disks plugged in, `\\?\` names, as the configuration manager
/// lists them; asked again where a disk comes between the list's size and the list.
fn disk_interfaces(cm: &Cm) -> Vec<String> {
    for _ in 0..4 {
        let mut len = 0u32;
        // SAFETY: `len` receives the list's size in units; the class's GUID is a static.
        let rc = unsafe {
            (cm.list_size)(
                &mut len,
                &GUID_DEVINTERFACE_DISK,
                std::ptr::null(),
                CM_GET_DEVICE_INTERFACE_LIST_PRESENT,
            )
        };
        if rc != CR_SUCCESS || len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u16; len as usize];
        // SAFETY: `buf` holds `len` units, which the call is told.
        let rc = unsafe {
            (cm.list)(
                &GUID_DEVINTERFACE_DISK,
                std::ptr::null(),
                buf.as_mut_ptr(),
                len,
                CM_GET_DEVICE_INTERFACE_LIST_PRESENT,
            )
        };
        match rc {
            CR_SUCCESS => return strings(&buf),
            CR_BUFFER_SMALL => continue,
            _ => return Vec::new(),
        }
    }
    Vec::new()
}

/// Windows' answers, read as they are asked.
pub(super) struct Live;

impl Query for Live {
    fn volumes(&self) -> Vec<Volume> {
        let system = system_volume();
        let mut out = Vec::new();
        let mut name = [0u16; 261];
        // SAFETY: `name` holds the units the call is told.
        let find = unsafe { FindFirstVolumeW(name.as_mut_ptr(), name.len() as u32) };
        if find == INVALID_HANDLE_VALUE {
            return out;
        }
        loop {
            let volume = string(&name);
            out.push(Volume {
                paths: path_names(&volume),
                system: system
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case(&volume)),
                disks: extents(&volume),
            });
            // SAFETY: `find` is the search FindFirstVolumeW began; `name` as above.
            if unsafe { FindNextVolumeW(find, name.as_mut_ptr(), name.len() as u32) } == 0 {
                break;
            }
        }
        // SAFETY: `find` is that search, closed once.
        unsafe { FindVolumeClose(find) };
        out
    }

    fn disks(&self) -> Vec<Disk> {
        let Some(cm) = cm() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for path in disk_interfaces(cm) {
            let Some(f) = open(&path) else {
                continue;
            };
            let Some(n) = ioctl::<STORAGE_DEVICE_NUMBER>(&f, IOCTL_STORAGE_GET_DEVICE_NUMBER)
            else {
                continue;
            };
            let bytes = ioctl::<Geometry>(&f, IOCTL_DISK_GET_DRIVE_GEOMETRY_EX)
                .map_or(0, |g| u64::try_from(g.geometry.DiskSize).unwrap_or(0));
            let Some(instance) = interface_text(cm, &wide_str(&path), &INSTANCE_ID) else {
                continue;
            };
            let name = devinst(cm, &instance)
                .and_then(|d| {
                    node_text(cm, d, &FRIENDLY_NAME).or_else(|| node_text(cm, d, &DEVICE_DESC))
                })
                .unwrap_or_else(|| "disk".into());
            out.push(Disk {
                number: n.DeviceNumber,
                instance,
                name,
                bytes,
            });
        }
        out
    }

    fn parent(&self, instance: &str) -> Option<String> {
        let cm = cm()?;
        let node = devinst(cm, instance)?;
        let mut up = 0u32;
        // SAFETY: `up` receives the parent of `node`, a node located above.
        if unsafe { (cm.parent)(&mut up, node, 0) } != CR_SUCCESS {
            return None;
        }
        let mut id = [0u16; MAX_DEVICE_ID_LEN];
        // SAFETY: `id` holds the units the call is told.
        if unsafe { (cm.device_id)(up, id.as_mut_ptr(), id.len() as u32, 0) } != CR_SUCCESS {
            return None;
        }
        Some(string(&id))
    }

    /// As libusb's `get_dev_port_number` reads it: the number after `Port_#` in the node's
    /// location, else in the last `USB(n)` of its first location path, else its address; cut to
    /// a byte, as libusb keeps it.
    fn port(&self, instance: &str) -> Option<u8> {
        let cm = cm()?;
        let node = devinst(cm, instance)?;
        if let Some(at) = node_text(cm, node, &LOCATION_INFO)
            .as_deref()
            .and_then(|l| l.strip_prefix("Port_#"))
        {
            return Some(atoi(at) as u8);
        }
        if let Some((DEVPROP_TYPE_STRING_LIST, b)) = node_property(cm, node, &LOCATION_PATHS)
            && let Some(first) = strings(&units(&b)).into_iter().next()
            && let Some(n) = first.rsplit('#').find_map(|t| t.strip_prefix("USB("))
        {
            return Some(atoi(n) as u8);
        }
        match node_property(cm, node, &ADDRESS)? {
            (DEVPROP_TYPE_UINT32, b) if b.len() == 4 => {
                Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u8)
            }
            _ => None,
        }
    }
}
