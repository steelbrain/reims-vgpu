//! Windows' answers to the guard's questions ([`crate::usb::pnp::Query`]): its volumes, where
//! each is mounted and the disks it lies on; its disks, by number, each with its device
//! instance; and its device tree, each node's parent and USB port, from System32's
//! `cfgmgr32.dll`. A volume or a disk is opened for no access, which its questions need
//! (IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, IOCTL_STORAGE_GET_DEVICE_NUMBER and
//! IOCTL_DISK_GET_DRIVE_GEOMETRY_EX are FILE_ANY_ACCESS ioctls): no administrator, and nothing
//! read from a disk. A volume's disks are its extents', in as many as it has, else its own
//! device's where that is a partition of a disk; else Windows does not say them ([`extents`]).

use super::{load_sym, wide_str};
use crate::usb::pnp::{Disk, Query, Volume};
use std::fs::File;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{DEVPROPKEY, ERROR_MORE_DATA, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_DEVICE_CD_ROM, FILE_DEVICE_DISK, FILE_DEVICE_DVD, FindFirstVolumeW, FindNextVolumeW,
    FindVolumeClose, GetVolumeNameForVolumeMountPointW, GetVolumePathNameW,
    GetVolumePathNamesForVolumeNameW, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
};
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::{
    DISK_EXTENT, DISK_GEOMETRY_EX, GUID_DEVINTERFACE_DISK, IOCTL_DISK_GET_DRIVE_GEOMETRY_EX,
    IOCTL_STORAGE_GET_DEVICE_NUMBER, STORAGE_DEVICE_NUMBER, VOLUME_DISK_EXTENTS,
};
use windows_sys::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows_sys::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
use windows_sys::core::GUID;

/// The configuration manager's answers (cfgmgr32.h): done, and a buffer too small for it.
const CR_SUCCESS: u32 = 0;
const CR_BUFFER_SMALL: u32 = 0x1a;
/// A node as the tree has it now, or one not plugged in as well, and the interfaces of devices
/// plugged in (cfgmgr32.h).
const CM_LOCATE_DEVNODE_NORMAL: u32 = 0;
const CM_LOCATE_DEVNODE_PHANTOM: u32 = 1;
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
/// `DEVPKEY_Device_BusReportedDeviceDesc` (devpkey.h): a USB device's product string.
const BUS_REPORTED_DESC: DEVPROPKEY = key(0x540b947e_8b40_45bc_a8a2_6a0b894cbda2, 4);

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

/// The configuration manager's functions the names and the guard's questions call.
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
    let (pairs, _) = bytes.as_chunks::<2>();
    pairs.iter().map(|&p| u16::from_le_bytes(p)).collect()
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
    locate(cm, instance, CM_LOCATE_DEVNODE_NORMAL)
}

/// The node of the device instance `instance` among those `flags` ask for.
fn locate(cm: &Cm, instance: &str, flags: u32) -> Option<u32> {
    let w = wide_str(instance);
    let mut node = 0u32;
    // SAFETY: `w` is NUL-terminated UTF-16; `node` receives the node.
    let rc = unsafe { (cm.locate)(&mut node, w.as_ptr(), flags) };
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

/// The product string the device instance `instance` (`USB\VID_vvvv&PID_pppp\<instance>`)
/// reported on its bus, as Windows keeps it, read without opening the device; of one not plugged
/// in too, where not only `plugged`.
pub(super) fn product_string(instance: &str, plugged: bool) -> Option<String> {
    let cm = cm()?;
    let flags = if plugged {
        CM_LOCATE_DEVNODE_NORMAL
    } else {
        CM_LOCATE_DEVNODE_PHANTOM
    };
    let name = node_text(cm, locate(cm, instance, flags)?, &BUS_REPORTED_DESC)?;
    Some(name.trim().to_string()).filter(|s| !s.is_empty())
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

/// Asks the ioctl `code`, which takes no input, on `f`, for its answer into the `len` bytes at
/// `out`; the error Windows gives where it fails.
///
/// # Safety
///
/// `out` is writable for `len` bytes.
unsafe fn ask(f: &File, code: u32, out: *mut u8, len: usize) -> Result<(), i32> {
    let mut got = 0u32;
    // SAFETY: `out` is writable for `len` bytes, which the call is told; the call is synchronous,
    // on a handle opened without overlapped I/O.
    let ok = unsafe {
        DeviceIoControl(
            f.as_raw_handle(),
            code,
            std::ptr::null(),
            0,
            out.cast(),
            len as u32,
            &mut got,
            std::ptr::null_mut(),
        )
    } != 0;
    if ok {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
    }
}

/// The answer of the ioctl `code`, which takes no input, on `f`, into `out`; the error Windows
/// gives where it fails.
fn ioctl_into(f: &File, code: u32, out: &mut [u8]) -> Result<(), i32> {
    // SAFETY: `out` is writable for its length.
    unsafe { ask(f, code, out.as_mut_ptr(), out.len()) }
}

/// The answer of the ioctl `code`, which takes no input, on `f`; None where it fails.
fn ioctl<O: Copy + Default>(f: &File, code: u32) -> Option<O> {
    let mut out = O::default();
    // SAFETY: `out` is writable for its size.
    unsafe { ask(f, code, std::ptr::from_mut(&mut out).cast(), size_of::<O>()) }
        .ok()
        .map(|()| out)
}

/// Where `VOLUME_DISK_EXTENTS`' extents begin, and each one's size.
const EXTENTS_AT: usize = std::mem::offset_of!(VOLUME_DISK_EXTENTS, Extents);
const EXTENT: usize = size_of::<DISK_EXTENT>();
/// The most extents [`extents`] makes room for; a volume said to have more has disks Windows
/// does not say.
const MOST_EXTENTS: usize = 4096;

/// The disks of the extents in `buf`, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS's answer
/// (`VOLUME_DISK_EXTENTS`: its count of extents, then each extent, its disk's number first); the
/// bytes that hold them all where `buf` holds fewer.
fn extent_disks(buf: &[u8]) -> Result<Vec<u32>, usize> {
    let word = |at: usize| Some(u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?));
    let count = word(0).ok_or(EXTENTS_AT + EXTENT)? as usize;
    (0..count)
        .map(|i| word(EXTENTS_AT + i * EXTENT))
        .collect::<Option<_>>()
        .ok_or(EXTENTS_AT + count * EXTENT)
}

/// The disks a volume lies on by its own device's number (IOCTL_STORAGE_GET_DEVICE_NUMBER,
/// `kind` and `number`), where its extents can't be read: the disk it is a partition of; none
/// for an optical disc's volume, whose drive is no disk; None for any other.
fn device_disks(kind: u32, number: u32) -> Option<Vec<u32>> {
    match kind {
        FILE_DEVICE_DISK => Some(vec![number]),
        FILE_DEVICE_CD_ROM | FILE_DEVICE_DVD => Some(Vec::new()),
        _ => None,
    }
}

/// IOCTL_DISK_GET_DRIVE_GEOMETRY_EX's answer, with room after it for the partition and detection
/// records a disk's driver adds where they fit.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Geometry {
    geometry: DISK_GEOMETRY_EX,
    more: [u64; 32],
}

/// The disks the volume `volume` (`\\?\Volume{GUID}\`) lies on, by number: its extents', asked
/// again with room for as many as it has (ERROR_MORE_DATA, up to [`MOST_EXTENTS`]), else its own
/// device's ([`device_disks`]); None where Windows does not say.
fn extents(volume: &str) -> Option<Vec<u32>> {
    let f = open(volume.trim_end_matches('\\'))?;
    let mut buf = vec![0u8; EXTENTS_AT + 32 * EXTENT];
    for _ in 0..4 {
        match (
            ioctl_into(&f, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, &mut buf),
            extent_disks(&buf),
        ) {
            (Ok(()), Ok(disks)) => return Some(disks),
            (Err(e), Err(need))
                if e == ERROR_MORE_DATA as i32
                    && need > buf.len()
                    && need <= EXTENTS_AT + MOST_EXTENTS * EXTENT =>
            {
                buf.resize(need, 0)
            }
            _ => break,
        }
    }
    let n = ioctl::<STORAGE_DEVICE_NUMBER>(&f, IOCTL_STORAGE_GET_DEVICE_NUMBER)?;
    device_disks(n.DeviceType, n.DeviceNumber)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS's answer, as Windows lays it out, holding `room`
    /// extents of which the count says `count`, the `i`th on disk `disks[i]`.
    fn answer(count: u32, disks: &[u32], room: usize) -> Vec<u8> {
        let mut buf = vec![0u8; EXTENTS_AT + room * EXTENT];
        buf[..4].copy_from_slice(&count.to_le_bytes());
        for (i, d) in disks.iter().enumerate() {
            let at = EXTENTS_AT + i * EXTENT;
            buf[at..at + 4].copy_from_slice(&d.to_le_bytes());
            buf[at + 8..at + 16].copy_from_slice(&(1u64 << 20).to_le_bytes());
        }
        buf
    }

    /// A volume's disks are read from each of its extents, a spanned one's on each disk; an
    /// answer with more extents than its buffer holds asks for the bytes that hold them all,
    /// which a volume of 33 extents needs beyond the 32 asked for first.
    #[test]
    fn a_volumes_disks_are_read_from_each_extent_and_more_room_is_asked_for() {
        assert_eq!((EXTENTS_AT, EXTENT), (8, 24));
        assert_eq!(extent_disks(&answer(1, &[3], 1)), Ok(vec![3]));
        assert_eq!(extent_disks(&answer(2, &[0, 5], 32)), Ok(vec![0, 5]));
        assert_eq!(extent_disks(&answer(0, &[], 1)), Ok(vec![]));
        assert_eq!(extent_disks(&answer(33, &[], 32)), Err(8 + 33 * 24));
        assert_eq!(extent_disks(&[]), Err(8 + 24));
        let disks: Vec<u32> = (0..33).collect();
        assert_eq!(extent_disks(&answer(33, &disks, 33)), Ok(disks));
    }

    /// A volume whose extents can't be read is on the disk its device is a partition of; an
    /// optical disc's is on no disk; any other's disks are unknown.
    #[test]
    fn a_volumes_own_device_says_its_disk_where_its_extents_cant() {
        assert_eq!(device_disks(FILE_DEVICE_DISK, 2), Some(vec![2]));
        assert_eq!(device_disks(FILE_DEVICE_CD_ROM, 0), Some(vec![]));
        assert_eq!(device_disks(FILE_DEVICE_DVD, 1), Some(vec![]));
        assert_eq!(device_disks(0x22, 0), None);
    }
}
