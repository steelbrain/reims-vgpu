//! Which of a Windows host's USB devices hold a disk the host uses ([`held`]): the guard that on
//! Linux reads sysfs ([`super::check_start`]), read from Windows' device tree and volumes. What it
//! reads of the host is [`Query`]'s, which the tests stand in for, so the mapping is checked on
//! every host; Windows' own answers are `windows/pnp.rs`'s.
//!
//! - A disk the host uses is one a volume on it is mounted from, at a drive letter or a folder,
//!   or one the volume Windows runs from is on: as on Linux, a disk with a partition mounted. A
//!   volume is on each disk its extents lie on (IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS), so one
//!   that spans disks keeps each of them. A volume whose disks Windows does not say is on every
//!   disk, and the device holding each is told so ([`uses`]).
//! - A disk's USB device is the first of its ancestors in the device tree (`CM_Get_Parent`) that
//!   is a USB device, `USB\VID_vvvv&PID_pppp\<instance>`, and not an interface of a composite
//!   device, `USB\VID_vvvv&PID_pppp&MI_nn\<instance>`: a stick's disk and a UAS enclosure's are
//!   the device's children, and a card reader's is its interface's.
//! - That device is found in libusb's listing by its IDs and its ports, never by its IDs alone,
//!   so two devices alike get their own answers. libusb's WinUSB backend gives a device the port
//!   it and each hub above it is plugged into, from the root hub down, each read from Windows
//!   (`get_dev_port_number`: the `Port_#` of its location, else the last `USB(n)` of its location
//!   path, else its address); its UsbDk backend gives a device its port on its own hub alone, the
//!   address UsbDk reads (read from libusb 1.0.27's windows_winusb.c and windows_usbdk.c, and
//!   UsbDk's DeviceAccess.cpp). Neither bus number is Windows' to read: libusb numbers root hubs
//!   as it finds them, and UsbDk its hub filters. So two devices alike in the same ports of two
//!   buses (under UsbDk, the same port of two hubs) share one answer, and so does every device
//!   with the IDs of one whose ports Windows does not give, or of one at ports no device listed
//!   is at, as where libusb numbers them otherwise than Windows' tree: the guest is kept from a
//!   stick beside a disk the host uses rather than given the disk.

use super::HostDevice;
use crate::disks::HostDisk;
use std::path::PathBuf;

/// A volume of the host's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Volume {
    /// Where it is mounted: its drive letters and folders, `C:\`, `C:\mnt\card\`.
    pub paths: Vec<String>,
    /// Whether Windows runs from it: it holds Windows' own directory.
    pub system: bool,
    /// The disks it lies on, by number (`\\.\PhysicalDriveN`); None where Windows does not say,
    /// which puts it on every disk.
    pub disks: Option<Vec<u32>>,
}

/// A disk of the host's.
#[derive(Clone, Debug, PartialEq)]
pub struct Disk {
    /// Its number, `N` of `\\.\PhysicalDriveN`.
    pub number: u32,
    /// Its device instance ID, its node in the device tree.
    pub instance: String,
    /// What Windows calls it.
    pub name: String,
    pub bytes: u64,
}

/// What [`held`] reads of the host.
pub trait Query {
    /// The host's volumes.
    fn volumes(&self) -> Vec<Volume>;
    /// The host's disks.
    fn disks(&self) -> Vec<Disk>;
    /// The device instance ID of the parent of `instance` in the device tree; None at its root,
    /// or where Windows does not say.
    fn parent(&self, instance: &str) -> Option<String>;
    /// The port the USB device or hub `instance` is plugged into on its hub, as libusb's WinUSB
    /// backend reads it; None where Windows does not give one.
    fn port(&self, instance: &str) -> Option<u8>;
}

/// The most levels [`held`] climbs the device tree, above any real one (USB has at most 7 tiers).
const DEPTH: usize = 64;

/// The disk the host uses that each of `devices`, libusb's listing, holds, in the listing's
/// order, with what the host uses it for ([`HostDisk::uses`]); None for a device holding none.
/// `usbdk`: the listing is UsbDk's, whose port is each device's port on its own hub. A disk's
/// device is the one listed with its IDs at its ports, and where none is, each listed with its
/// IDs.
pub fn held(devices: &[HostDevice], usbdk: bool, q: &impl Query) -> Vec<Option<HostDisk>> {
    let mut out = vec![None; devices.len()];
    if devices.is_empty() {
        return out;
    }
    let volumes = q.volumes();
    for disk in q.disks() {
        let used = uses(&volumes, disk.number);
        if used.is_empty() {
            continue;
        }
        let Some((usb, ids)) = usb_device(q, &disk.instance) else {
            continue;
        };
        let chain = ports(q, &usb);
        let twins: Vec<usize> = (0..devices.len())
            .filter(|&i| (devices[i].vendor, devices[i].product) == ids)
            .collect();
        let at: Vec<usize> = twins
            .iter()
            .copied()
            .filter(|&i| same_ports(&devices[i].port, chain.as_deref(), usbdk))
            .collect();
        let k = HostDisk {
            kernel: format!("PhysicalDrive{}", disk.number),
            path: PathBuf::from(format!(r"\\.\PhysicalDrive{}", disk.number)),
            bytes: disk.bytes,
            name: disk.name,
            loop_file: None,
            devs: Vec::new(),
            uses: used,
        };
        // Where no device is listed at the disk's ports, libusb numbers them otherwise than
        // Windows' tree, and each device with the disk's IDs is kept from the guest.
        let holders = if at.is_empty() { twins } else { at };
        for i in holders {
            if out[i].is_none() {
                out[i] = Some(k.clone());
            }
        }
    }
    out
}

/// What the host uses disk `number` for, a phrase each: each place a volume on it is mounted,
/// and Windows' own volume where that is mounted nowhere; and those of each volume whose disks
/// Windows does not say, each a `maybe` with why.
fn uses(volumes: &[Volume], number: u32) -> Vec<String> {
    let mut out = Vec::new();
    for v in volumes {
        let (maybe, why) = match &v.disks {
            Some(disks) if disks.contains(&number) => ("", ""),
            Some(_) => continue,
            None => (
                "maybe ",
                " (Windows doesn't say which disks the volume is on)",
            ),
        };
        out.extend(
            v.paths
                .iter()
                .map(|p| format!("{maybe}mounted at {p}{why}")),
        );
        if v.system && v.paths.is_empty() {
            out.push(format!("{maybe}Windows runs from it{why}"));
        }
    }
    out
}

/// The USB device the node `instance` (a disk's) is on, with its IDs: the first of its
/// ancestors that is a USB device ([`usb_ids`]); None for a disk on no USB device.
fn usb_device(q: &impl Query, instance: &str) -> Option<(String, (u16, u16))> {
    let mut at = q.parent(instance)?;
    for _ in 0..DEPTH {
        if let Some(ids) = usb_ids(&at) {
            return Some((at, ids));
        }
        at = q.parent(&at)?;
    }
    None
}

/// The vendor and product IDs of the USB device whose instance ID is `instance`,
/// `USB\VID_vvvv&PID_pppp\<instance>`; None for any other node: a composite device's interface
/// (`&MI_nn`), a root hub (`USB\ROOT_HUB30\...`), a disk, a controller.
fn usb_ids(instance: &str) -> Option<(u16, u16)> {
    let up = instance.to_ascii_uppercase();
    let device = up.strip_prefix(r"USB\")?.split('\\').next()?;
    let (mut vendor, mut product) = (None, None);
    for part in device.split('&') {
        if part.starts_with("MI_") {
            return None;
        } else if let Some(v) = part.strip_prefix("VID_") {
            vendor = u16::from_str_radix(v, 16).ok();
        } else if let Some(p) = part.strip_prefix("PID_") {
            product = u16::from_str_radix(p, 16).ok();
        }
    }
    Some((vendor?, product?))
}

/// The ports the USB device `usb` and each hub above it are plugged into, from the root hub
/// down, as libusb's WinUSB backend gives them; None where Windows does not give one of them, or
/// does not say where the device is.
fn ports(q: &impl Query, usb: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = usb.to_string();
    for _ in 0..DEPTH {
        let parent = q.parent(&at)?;
        // `at` is the root hub, whose parent is its controller: no port of libusb's.
        if !parent.to_ascii_uppercase().starts_with(r"USB\") {
            break;
        }
        out.push(q.port(&at)?);
        at = parent;
    }
    out.reverse();
    (!out.is_empty()).then_some(out)
}

/// Whether a device libusb lists at `listed` (`B-p1.p2`, [`HostDevice::port`]) is in the ports
/// `ports` (from [`ports`]): the same chain of ports, or under UsbDk, whose listing gives the
/// last alone, the same last port. Any device is, where either can't be read.
fn same_ports(listed: &str, ports: Option<&[u8]>, usbdk: bool) -> bool {
    let chain: Option<Vec<u8>> = listed
        .split_once('-')
        .and_then(|(_, c)| c.split('.').map(|n| n.parse().ok()).collect());
    match (chain, ports) {
        (Some(chain), Some(ports)) if usbdk => ports.last().is_some_and(|l| chain == [*l]),
        (Some(chain), Some(ports)) => chain == ports,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usb::{choice_of, in_use_why, refuse_listed};

    /// A host's volumes, disks and device tree, as [`Query`] reads them: each node with its
    /// parent ("" at the root) and its port.
    struct Fake {
        volumes: Vec<Volume>,
        disks: Vec<Disk>,
        nodes: Vec<(&'static str, &'static str, Option<u8>)>,
    }

    impl Query for Fake {
        fn volumes(&self) -> Vec<Volume> {
            self.volumes.clone()
        }

        fn disks(&self) -> Vec<Disk> {
            self.disks.clone()
        }

        fn parent(&self, instance: &str) -> Option<String> {
            let (_, parent, _) = self.nodes.iter().find(|n| n.0 == instance)?;
            (!parent.is_empty()).then(|| parent.to_string())
        }

        fn port(&self, instance: &str) -> Option<u8> {
            self.nodes.iter().find(|n| n.0 == instance)?.2
        }
    }

    const XHCI: &str = r"PCI\VEN_8086&DEV_A36D&SUBSYS_00000000&REV_10\3&11583659&0&A0";
    const ROOT: &str = r"USB\ROOT_HUB30\4&2A5A9E3D&0&0";
    const ENCLOSURE: &str = r"USB\VID_0BDA&PID_9210\012345678904";
    const HUB: &str = r"USB\VID_05E3&PID_0610\5&1D9B5E2&0&1";
    const STICK_A: &str = r"USB\VID_0781&PID_5583\4C530001110101101091";
    const STICK_B: &str = r"USB\VID_0781&PID_5583\4C530001220202202092";
    const HEADSET: &str = r"USB\VID_05AC&PID_8103\6&2C1A4D1E&0&5";
    const READER: &str = r"USB\VID_05E3&PID_0749\000000001536";
    const READER_MI: &str = r"USB\VID_05E3&PID_0749&MI_00\7&3B2F1C9&0&0000";

    /// A host like a Windows To Go one: Windows on a disk in a USB enclosure at the root hub's
    /// port 2, its EFI and recovery partitions mounted nowhere; behind a hub at port 1, two
    /// sticks alike, at its ports 3 and 4, the first's volume at `E:\`, the second's at no drive
    /// letter; a headset at port 5, with no disk; a card reader at port 6, its card's disk under
    /// the reader's interface, at `F:\` and at a folder; and an NVMe disk on PCI at `D:\`.
    fn host() -> Fake {
        let disk = |number: u32, instance: &str, name: &str, bytes: u64| Disk {
            number,
            instance: instance.into(),
            name: name.into(),
            bytes,
        };
        let volume = |paths: &[&str], system: bool, disks: &[u32]| Volume {
            paths: paths.iter().map(|p| p.to_string()).collect(),
            system,
            disks: Some(disks.to_vec()),
        };
        Fake {
            volumes: vec![
                volume(&[], false, &[0]),
                volume(&[r"C:\"], true, &[0]),
                volume(&[], false, &[0]),
                volume(&[r"E:\"], false, &[1]),
                volume(&[], false, &[2]),
                volume(&[r"F:\", r"C:\mnt\card\"], false, &[3]),
                volume(&[r"D:\"], false, &[4]),
            ],
            disks: vec![
                disk(
                    0,
                    r"SCSI\DISK&VEN_NVME&PROD_SSD_1TB\8&1A2B3C4D&0&000000",
                    "NVMe SSD",
                    1_000_204_886_016,
                ),
                disk(
                    1,
                    r"USBSTOR\DISK&VEN_SANDISK&PROD_ULTRA_FIT&REV_1.00\4C530001110101101091&0",
                    "SanDisk Ultra Fit USB Device",
                    61_530_439_680,
                ),
                disk(
                    2,
                    r"USBSTOR\DISK&VEN_SANDISK&PROD_ULTRA_FIT&REV_1.00\4C530001220202202092&0",
                    "SanDisk Ultra Fit USB Device",
                    61_530_439_680,
                ),
                disk(
                    3,
                    r"USBSTOR\DISK&VEN_GENERIC&PROD_STORAGE_DEVICE&REV_0817\000000001536&0",
                    "Generic STORAGE DEVICE USB Device",
                    31_914_983_424,
                ),
                disk(
                    4,
                    r"SCSI\DISK&VEN_NVME&PROD_SAMSUNG_SSD_970\5&3A1B2C3D&0&000000",
                    "Samsung SSD 970 EVO Plus 500GB",
                    500_107_862_016,
                ),
            ],
            nodes: vec![
                (r"HTREE\ROOT\0", "", None),
                (XHCI, r"HTREE\ROOT\0", None),
                (ROOT, XHCI, None),
                (ENCLOSURE, ROOT, Some(2)),
                (
                    r"SCSI\DISK&VEN_NVME&PROD_SSD_1TB\8&1A2B3C4D&0&000000",
                    ENCLOSURE,
                    None,
                ),
                (HUB, ROOT, Some(1)),
                (STICK_A, HUB, Some(3)),
                (
                    r"USBSTOR\DISK&VEN_SANDISK&PROD_ULTRA_FIT&REV_1.00\4C530001110101101091&0",
                    STICK_A,
                    None,
                ),
                (STICK_B, HUB, Some(4)),
                (
                    r"USBSTOR\DISK&VEN_SANDISK&PROD_ULTRA_FIT&REV_1.00\4C530001220202202092&0",
                    STICK_B,
                    None,
                ),
                (HEADSET, ROOT, Some(5)),
                (
                    r"USB\VID_05AC&PID_8103&MI_00\7&1F2E3D4C&0&0000",
                    HEADSET,
                    Some(5),
                ),
                (READER, ROOT, Some(6)),
                (READER_MI, READER, Some(6)),
                (
                    r"USBSTOR\DISK&VEN_GENERIC&PROD_STORAGE_DEVICE&REV_0817\000000001536&0",
                    READER_MI,
                    None,
                ),
                (
                    r"PCI\VEN_144D&DEV_A808&SUBSYS_A801144D&REV_00\4&2F1E3D&0&00E8",
                    XHCI,
                    None,
                ),
                (
                    r"SCSI\DISK&VEN_NVME&PROD_SAMSUNG_SSD_970\5&3A1B2C3D&0&000000",
                    r"PCI\VEN_144D&DEV_A808&SUBSYS_A801144D&REV_00\4&2F1E3D&0&00E8",
                    None,
                ),
            ],
        }
    }

    /// A device as libusb lists it, at `port` (`B-p1.p2`).
    fn listed(port: &str, id: &str, name: &str) -> HostDevice {
        let (v, p) = id.split_once(':').unwrap();
        HostDevice {
            vendor: u16::from_str_radix(v, 16).unwrap(),
            product: u16::from_str_radix(p, 16).unwrap(),
            port: port.into(),
            bus: port.split('-').next().unwrap().parse().unwrap(),
            address: 2,
            name: name.into(),
            kinds: vec![],
            #[cfg(not(windows))]
            held: false,
            #[cfg(not(windows))]
            serial: None,
            #[cfg(windows)]
            openable: true,
            #[cfg(windows)]
            holds: None,
        }
    }

    /// The host's devices as libusb's WinUSB backend lists them: each by the ports from the root
    /// hub down.
    fn winusb_listing() -> Vec<HostDevice> {
        vec![
            listed("1-1.3", "0781:5583", "SanDisk Ultra Fit"),
            listed("1-1.4", "0781:5583", "SanDisk Ultra Fit"),
            listed("1-2", "0bda:9210", "Storage Device"),
            listed("1-5", "05ac:8103", "Headset"),
            listed("1-6", "05e3:0749", "USB Storage"),
        ]
    }

    /// What each device holds: the disk, by its kernel-style name, and what the host uses it
    /// for; or nothing.
    fn summary(held: &[Option<HostDisk>]) -> Vec<Option<(&str, Vec<&str>)>> {
        held.iter()
            .map(|k| {
                let k = k.as_ref()?;
                Some((
                    k.kernel.as_str(),
                    k.uses.iter().map(String::as_str).collect(),
                ))
            })
            .collect()
    }

    /// The disk each device holds, by its kernel-style name, as [`held`] answers on `q`.
    fn held_on(devices: &[HostDevice], usbdk: bool, q: &Fake) -> Vec<Option<String>> {
        held(devices, usbdk, q)
            .into_iter()
            .map(|k| k.map(|k| k.kernel))
            .collect()
    }

    /// The refusal of a start that gives the VM `chosen`, as [`refuse_listed`] makes it from
    /// [`held`]'s answers for `devices`.
    fn refusal(chosen: &crate::vm::UsbDevice, devices: &[HostDevice]) -> Option<String> {
        let held = held(devices, false, &host());
        refuse_listed(&[chosen], devices, |d| {
            let i = devices.iter().position(|o| o == d)?;
            held[i].as_ref().map(|k| in_use_why(d, k))
        })
        .err()
        .map(|e| e.to_string())
    }

    /// The enclosure of the disk Windows runs from holds it, mounted at `C:\`, and a start that
    /// gives it is refused with the Linux guard's words; the NVMe disk mounted at `D:\`, on PCI,
    /// is on no USB device.
    #[test]
    fn the_enclosure_of_the_disk_windows_runs_from_is_refused() {
        let devices = winusb_listing();
        let answers = held(&devices, false, &host());
        let k = answers[2].as_ref().unwrap();
        assert_eq!(
            (k.kernel.as_str(), k.path.to_str().unwrap()),
            ("PhysicalDrive0", r"\\.\PhysicalDrive0")
        );
        assert_eq!(k.uses, [r"mounted at C:\"]);
        let why = r"USB device Storage Device (0bda:9210) holds NVMe SSD, 1 TB (\\.\PhysicalDrive0), which is this host's: mounted at C:\. Unmount or eject it on the host first: a guest given a disk the host uses would destroy it";
        assert_eq!(in_use_why(&devices[2], k), why);
        assert_eq!(
            refusal(&choice_of(&devices[2], &devices), &devices).as_deref(),
            Some(why)
        );
        assert!(
            answers
                .iter()
                .flatten()
                .all(|k| k.kernel != "PhysicalDrive4")
        );
        // Where Windows' own volume is mounted nowhere, it still holds it.
        let mut h = host();
        h.volumes[1].paths.clear();
        let answers = held(&devices, false, &h);
        assert_eq!(answers[2].as_ref().unwrap().uses, ["Windows runs from it"]);
    }

    /// Of two sticks alike behind one hub, the one with a volume mounted is refused, and the one
    /// whose volume has no drive letter is not, each told apart by its port; a card reader whose
    /// card is mounted holds its disk through its interface, at each place it is mounted.
    #[test]
    fn a_stick_with_a_volume_mounted_is_refused_and_one_without_is_not() {
        let devices = winusb_listing();
        assert_eq!(
            summary(&held(&devices, false, &host())),
            [
                Some(("PhysicalDrive1", vec![r"mounted at E:\"])),
                None,
                Some(("PhysicalDrive0", vec![r"mounted at C:\"])),
                None,
                Some((
                    "PhysicalDrive3",
                    vec![r"mounted at F:\", r"mounted at C:\mnt\card\"]
                )),
            ]
        );
        // The free one, chosen by its port beside its twin, is given; the other is refused.
        let free = choice_of(&devices[1], &devices);
        assert_eq!(free.port.as_deref(), Some("1-1.4"));
        assert_eq!(refusal(&free, &devices), None);
        assert!(refusal(&choice_of(&devices[0], &devices), &devices).is_some());
    }

    /// A device with no disk, the headset, holds none; nor does any device where no volume is
    /// mounted.
    #[test]
    fn a_device_with_no_disk_is_not_refused() {
        let devices = winusb_listing();
        assert_eq!(held(&devices, false, &host())[3], None);
        let mut h = host();
        for v in &mut h.volumes {
            v.paths.clear();
            v.system = false;
        }
        assert!(held(&devices, false, &h).iter().all(Option::is_none));
        assert!(held(&[], false, &host()).is_empty());
    }

    /// Under UsbDk, whose listing gives each device its port on its own hub and numbers its hub
    /// filters for buses, the sticks alike are still told apart by their ports, 3 and 4; read as
    /// WinUSB's chains, those ports place neither stick, so both are kept from the guest.
    #[test]
    fn under_usbdk_devices_alike_are_told_apart_by_their_port_on_their_hub() {
        let devices = vec![
            listed("3-3", "0781:5583", "SanDisk Ultra Fit"),
            listed("3-4", "0781:5583", "SanDisk Ultra Fit"),
            listed("2-2", "0bda:9210", "Storage Device"),
            listed("2-5", "05ac:8103", "Headset"),
        ];
        let d1 = Some("PhysicalDrive1".to_string());
        let d0 = Some("PhysicalDrive0".to_string());
        assert_eq!(
            held_on(&devices, true, &host()),
            [d1.clone(), None, d0, None]
        );
        assert_eq!(held_on(&devices[..2], false, &host()), [d1.clone(), d1]);
    }

    /// Where libusb lists the device of a disk the host uses at ports Windows' tree does not give
    /// it, each device listed with its IDs holds the disk, and none with other IDs does: the
    /// enclosure listed at a port of its own, beside the headset at the enclosure's port, and the
    /// sticks alike behind a hub at a port of its own.
    #[test]
    fn a_device_listed_at_ports_windows_does_not_give_is_still_refused() {
        let devices = vec![
            listed("1-7", "0bda:9210", "Storage Device"),
            listed("1-2", "05ac:8103", "Headset"),
            listed("1-8.3", "0781:5583", "SanDisk Ultra Fit"),
            listed("1-8.4", "0781:5583", "SanDisk Ultra Fit"),
        ];
        let d0 = Some("PhysicalDrive0".to_string());
        let d1 = Some("PhysicalDrive1".to_string());
        assert_eq!(
            held_on(&devices, false, &host()),
            [d0, None, d1.clone(), d1]
        );
        assert!(refusal(&choice_of(&devices[0], &devices), &devices).is_some());
        assert_eq!(refusal(&choice_of(&devices[1], &devices), &devices), None);
    }

    /// A volume mounted where Windows does not say which disks it lies on is on every disk: each
    /// device holding one is refused, told why, and a disk on PCI is still on no USB device. Such
    /// a volume mounted nowhere puts no disk in use, and Windows' own puts each disk in use where
    /// it is mounted nowhere.
    #[test]
    fn a_mounted_volume_whose_disks_windows_does_not_say_is_on_every_disk() {
        let mut h = host();
        h.volumes[3].disks = None;
        h.volumes[4].disks = None;
        let maybe = r"maybe mounted at E:\ (Windows doesn't say which disks the volume is on)";
        assert_eq!(
            summary(&held(&winusb_listing(), false, &h)),
            [
                Some(("PhysicalDrive1", vec![maybe])),
                Some(("PhysicalDrive2", vec![maybe])),
                Some(("PhysicalDrive0", vec![r"mounted at C:\", maybe])),
                None,
                Some((
                    "PhysicalDrive3",
                    vec![maybe, r"mounted at F:\", r"mounted at C:\mnt\card\"]
                )),
            ]
        );
        let mut h = host();
        for v in &mut h.volumes {
            v.paths.clear();
        }
        h.volumes[1].disks = None;
        let windows =
            "maybe Windows runs from it (Windows doesn't say which disks the volume is on)";
        assert_eq!(
            summary(&held(&winusb_listing(), false, &h)),
            [
                Some(("PhysicalDrive1", vec![windows])),
                Some(("PhysicalDrive2", vec![windows])),
                Some(("PhysicalDrive0", vec![windows])),
                None,
                Some(("PhysicalDrive3", vec![windows])),
            ]
        );
        h.volumes[1].system = false;
        assert!(
            held(&winusb_listing(), false, &h)
                .iter()
                .all(Option::is_none)
        );
    }

    /// Where Windows gives no port for a stick holding a disk the host uses, every device with
    /// its IDs is refused, its twin among them: the guest is kept from a stick rather than given
    /// a disk the host uses.
    #[test]
    fn a_device_whose_ports_windows_does_not_give_refuses_its_twins_too() {
        let mut h = host();
        h.nodes.iter_mut().find(|n| n.0 == STICK_A).unwrap().2 = None;
        let d1 = Some("PhysicalDrive1".to_string());
        assert_eq!(held_on(&winusb_listing(), false, &h)[..2], [d1.clone(), d1]);
        assert_eq!(held_on(&winusb_listing(), false, &h)[3], None);
    }

    /// A USB device's IDs are read from its own instance ID alone; an interface's, a root hub's
    /// and other nodes' name no device.
    #[test]
    fn a_usb_devices_ids_are_read_from_its_instance_id() {
        assert_eq!(usb_ids(ENCLOSURE), Some((0x0bda, 0x9210)));
        assert_eq!(
            usb_ids(r"usb\vid_05e3&pid_0749\0001"),
            Some((0x05e3, 0x0749))
        );
        for not in [
            READER_MI,
            ROOT,
            XHCI,
            r"USBSTOR\DISK&VEN_X\1&0",
            r"USB\VID_ZZZZ&PID_0001\1",
        ] {
            assert_eq!(usb_ids(not), None, "{not}");
        }
    }
}
