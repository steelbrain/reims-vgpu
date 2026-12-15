//! USB passthrough: the host's USB devices a VM's guest is given, through QEMU's `usb-host` on
//! the VM's xHCI controllers ([`start_buses`]), on Linux hosts (x86-64 and arm64 VMs) and Windows
//! hosts (x86-64 VMs via UsbDk or WinUSB).
//!
//! - An x86-64 VM's first controller takes four devices beside the keyboard and the tablet, and
//!   each further one six ([`controllers`]). A start of a VM given any device has the controllers
//!   that hold them with [`FREE_AT_START`] ports to spare, at q35 slots no other device of the
//!   machine's takes ([`MORE_XHCI_SLOTS`]): up to [`devices_max`] devices. An arm64 VM has the
//!   machine's own controller alone, and takes four.
//! - A chosen device is kept in the VM's settings ([`UsbDevice`], a `[[usb]]` table) by its
//!   vendor and product IDs, which follow it from port to port. One chosen while the host has
//!   another device with its IDs is kept by its port too (Linux's name for it, `3-2.1`), which
//!   tells the two apart while each stays in its port. QEMU's `usb-host` matches the same way
//!   (`vendorid` and `productid`, with `hostbus` and `hostport`).
//! - QEMU takes the device from the host's drivers when it opens it, and gives it back when it
//!   closes it: when the VM stops, or the device is taken back. The guest sees it on its xHCI
//!   controller as a Mac sees one plugged into it, and drives it with macOS's own drivers.
//! - A chosen device that is not plugged in when the VM starts joins the guest when it is: QEMU
//!   looks for the match of each `usb-host` device without one every 2 s
//!   (hw/usb/host-libusb.c, `usb_host_auto_check`). One unplugged leaves the guest, and comes
//!   back when it is plugged in again.
//! - While the VM runs, a device chosen or taken back is attached or detached at once, with
//!   QMP's `device_add` and `device_del`, and kept for the next start ([`apply`]): on an x86-64
//!   VM, on its first controller with a free port; with none free, it joins at the next start.
//! - QEMU resets the device itself (`libusb_reset_device`) at a port reset the guest asks for
//!   and as it lets go of the device, except for Apple's iOS devices ([`never_reset`]): a reset
//!   makes an iPhone leave the bus and come back as a new device, and either reset, on top of the
//!   mode switch macOS asks of it, drove it off the bus until it was plugged in again.
//! - QEMU can't take an interface another program holds through usbfs, as the usbmuxd a Linux
//!   host runs for Apple's iOS devices holds an iPhone's: the guest lists the device and can't
//!   use it. `reims-ctl usb --add` and a start say so ([`kept_from_guest`]). On Windows, an iOS
//!   device won't work at all, which they say too: macOS switches it to another configuration,
//!   which QEMU's libusb can't do there.
//! - QEMU opens the device's file, `/dev/bus/usb/BBB/DDD`, which only root may write unless a
//!   udev rule says otherwise: scripts/install-ctl.sh adds one ([`UDEV_RULE`]), which gives USB
//!   devices other than hubs to the kvm group and to the user at the host's screen.

use crate::disks::HostDisk;
use crate::host::{Host, Os, Profile};
#[cfg(not(windows))]
use crate::vm::parse_usb_port;
use crate::vm::{UsbDevice, Vm};
use crate::{qmp, runtime};
use anyhow::{Context, Result, bail};
use serde_json::json;
#[cfg(not(windows))]
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(any(windows, test))]
mod pnp;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::listing;

/// The udev rule scripts/install-ctl.sh writes, and where: USB devices other than hubs to the
/// kvm group (over SSH too) and to the user at the host's screen (`uaccess`, which needs a file
/// that sorts before systemd's 73-seat-late.rules). Group and others keep the read access
/// udev's default gives, 0664.
pub const UDEV_RULE_FILE: &str = "/etc/udev/rules.d/70-reims-ctl-usb.rules";
pub const UDEV_RULE: &str = r#"SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{bDeviceClass}!="09", GROUP="kvm", MODE="0664", TAG+="uaccess""#;

/// Where Linux lists the host's USB devices, and lsusb's names for them.
#[cfg(not(windows))]
const SYSFS: &str = "/sys/bus/usb/devices";
/// Linux's sysfs, where `block/<disk>` leads to the disk's device, below its bus's and, on USB,
/// its USB device's ([`disks_on`]).
#[cfg(not(windows))]
const SYS: &str = "/sys";
#[cfg(not(windows))]
const USB_IDS: &str = "/usr/share/hwdata/usb.ids";
/// Linux's list of processes, each a directory named by its pid holding its name, `comm`.
#[cfg(not(windows))]
const PROC: &str = "/proc";

/// A USB device plugged into the host, other than a hub.
#[derive(Clone, Debug, PartialEq)]
pub struct HostDevice {
    pub vendor: u16,
    pub product: u16,
    /// The port it is plugged into, as Linux names it: `3-2.1` is port 1 of the hub on port 2
    /// of bus 3.
    pub port: String,
    pub bus: u32,
    /// Its address on the bus, which names its file in `/dev/bus/usb`.
    pub address: u32,
    pub name: String,
    /// What its interfaces say it is, where they say: a keyboard, storage, Bluetooth.
    pub kinds: Vec<&'static str>,
    /// On Linux, whether a program on this host holds one of its interfaces through usbfs, as
    /// QEMU holds those of a device it passes through and usbmuxd an iPhone's: the interface's
    /// driver in sysfs is `usbfs`.
    #[cfg(not(windows))]
    pub held: bool,
    /// On Windows, whether QEMU's libusb can open it, decided with the listing
    /// ([`windows::listing`]).
    #[cfg(windows)]
    pub openable: bool,
    /// On Windows, the disk the host uses that it holds, where it holds one ([`pnp::held`]),
    /// decided with the listing.
    #[cfg(windows)]
    pub holds: Option<HostDisk>,
}

impl HostDevice {
    /// Its IDs as lsusb shows them, `vvvv:pppp`.
    pub fn id(&self) -> String {
        format!("{:04x}:{:04x}", self.vendor, self.product)
    }

    /// The file QEMU opens it by.
    #[cfg(not(windows))]
    pub fn file(&self) -> PathBuf {
        PathBuf::from(format!("/dev/bus/usb/{:03}/{:03}", self.bus, self.address))
    }

    /// Whether the guest can have it: on Linux, whether this process may open its file, as
    /// QEMU, which runs as this user, opens it; on Windows, what the listing decided: QEMU's
    /// libusb can open it (`openable`, which two devices with the same IDs share), and it holds
    /// no disk the host uses ([`Self::holds`]).
    pub fn usable(&self) -> bool {
        #[cfg(windows)]
        {
            self.openable && self.holds.is_none()
        }
        #[cfg(not(windows))]
        {
            crate::os::may_read_write(&self.file())
        }
    }

    /// The disk the host uses that it holds, as the listing found it: on Windows (`pnp::held`).
    /// On Linux none here, where a choice and a start read the host's disks
    /// (`refuse_in_use`).
    pub fn holds(&self) -> Option<&HostDisk> {
        #[cfg(windows)]
        {
            self.holds.as_ref()
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Whether `u` names it.
    pub fn is(&self, u: &UsbDevice) -> bool {
        u.ids().is_ok_and(|ids| ids == (self.vendor, self.product))
            && u.port.as_ref().is_none_or(|p| *p == self.port)
    }
}

/// What reims-ctl says where the host has no USB device to list but hubs.
pub const NONE_PLUGGED_IN: &str = "No USB devices are plugged into this host, other than hubs.";

/// Why the host's USB devices can't be listed, where they can't: on Windows, where QEMU's own
/// libusb, which lists them, can't be loaded (`libusb_beside`); never on Linux, which lists
/// them from sysfs.
pub fn unlisted() -> Option<String> {
    #[cfg(windows)]
    {
        windows::unlisted()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// What reims-ctl says where it lists no USB device: why it can't list them, `unlisted`
/// ([`unlisted`]), else that none is plugged in but hubs.
pub fn none_listed(unlisted: Option<String>) -> String {
    unlisted.unwrap_or_else(|| NONE_PLUGGED_IN.to_string())
}

/// QEMU's own libusb, which lists the host's USB devices on Windows (usb/windows.rs): the
/// `libusb-1.0.dll` beside `qemu` (where QEMU is, or why it is not there:
/// [`crate::install::qemu_binary`]), as `load` loads it. Else why the devices can't be listed,
/// in reims-ctl's words for a missing QEMU and for a file missing beside it.
#[cfg(any(windows, test))]
fn libusb_beside<T>(
    qemu: &Result<std::path::PathBuf>,
    load: impl FnOnce(&std::path::Path) -> Option<T>,
) -> Result<T, String> {
    let q = qemu.as_ref().map_err(|e| format!("{e:#}"))?;
    let dll = q.with_file_name("libusb-1.0.dll");
    let reinstall = crate::install::INSTALL_SCRIPT;
    if !dll.is_file() {
        return Err(format!(
            "{} is missing: reinstall with {reinstall}",
            dll.display()
        ));
    }
    load(&dll).ok_or_else(|| {
        format!(
            "{} can't be loaded: reinstall with {reinstall}",
            dll.display()
        )
    })
}

/// The USB devices plugged into the host, other than hubs, by bus and port: on Linux from sysfs,
/// on Windows through QEMU's libusb and from Windows' records of its devices (usb/windows.rs).
pub fn host_devices() -> Vec<HostDevice> {
    #[cfg(windows)]
    {
        listing().0
    }
    #[cfg(not(windows))]
    {
        // Read once, where a device first needs it: the interface's view rescans every second.
        static IDS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        read_devices(Path::new(SYSFS), || {
            IDS.get_or_init(|| {
                String::from_utf8_lossy(&std::fs::read(USB_IDS).unwrap_or_default()).into_owned()
            })
        })
    }
}

/// The devices under `sysfs` (Linux's `/sys/bus/usb/devices`, where every device and interface
/// has an entry), named from lsusb's `usb.ids`, which `usb_ids` gives, where a device gives no
/// name of its own.
#[cfg(not(windows))]
fn read_devices<'a>(sysfs: &Path, usb_ids: impl Fn() -> &'a str) -> Vec<HostDevice> {
    let Ok(dir) = std::fs::read_dir(sysfs) else {
        return Vec::new();
    };
    let names: Vec<String> = dir
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .collect();
    let mut out = Vec::new();
    for port in &names {
        // A device's entry is its port; a root hub's is usbN, an interface's PORT:C.I.
        if parse_usb_port(port).is_none() {
            continue;
        }
        let d = sysfs.join(port);
        let read = |f: &str| {
            std::fs::read_to_string(d.join(f))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let hex = |f: &str| read(f).and_then(|s| u16::from_str_radix(&s, 16).ok());
        let num = |f: &str| read(f).and_then(|s| s.parse::<u32>().ok());
        let (Some(vendor), Some(product), Some(bus), Some(address)) = (
            hex("idVendor"),
            hex("idProduct"),
            num("busnum"),
            num("devnum"),
        ) else {
            continue;
        };
        // QEMU passes no hub through (usb_host_auto_check).
        if hex("bDeviceClass") == Some(0x09) {
            continue;
        }
        let name = name_of(read("manufacturer"), read("product"))
            .or_else(|| usb_ids_name(usb_ids(), vendor, product))
            .unwrap_or_else(|| "USB device".into());
        let prefix = format!("{port}:");
        let mut interfaces: Vec<&String> =
            names.iter().filter(|n| n.starts_with(&prefix)).collect();
        interfaces.sort();
        let mut kinds = Vec::new();
        let mut held = false;
        for i in interfaces {
            for k in interface_kinds(&sysfs.join(i)) {
                if !kinds.contains(&k) {
                    kinds.push(k);
                }
            }
            held |= std::fs::read_link(sysfs.join(i).join("driver"))
                .is_ok_and(|t| t.file_name().is_some_and(|n| n == "usbfs"));
        }
        out.push(HostDevice {
            vendor,
            product,
            port: port.clone(),
            bus,
            address,
            name,
            kinds,
            held,
        });
    }
    out.sort_by_key(|d| port_order(&d.port));
    out
}

/// A port's place among its bus's: by bus, then port by port.
pub(crate) fn port_order(port: &str) -> Vec<u32> {
    port.split(['-', '.'])
        .map(|n| n.parse().unwrap_or(u32::MAX))
        .collect()
}

/// A device's name from its own strings: its product, after its maker where the product does
/// not name it.
#[cfg(not(windows))]
fn name_of(manufacturer: Option<String>, product: Option<String>) -> Option<String> {
    let product = product?;
    let named = |m: &str| {
        let first = m.split([' ', ',']).next().unwrap_or(m).to_ascii_lowercase();
        product.to_ascii_lowercase().contains(&first)
    };
    Some(match manufacturer {
        Some(m) if !named(&m) => format!("{m} {product}"),
        _ => product,
    })
}

/// lsusb's name for a device in `usb.ids`: its vendor's line, `vvvv  Name`, then the product's
/// line under it, a tab before `pppp  Name`.
#[cfg(not(windows))]
fn usb_ids_name(ids: &str, vendor: u16, product: u16) -> Option<String> {
    let v = format!("{vendor:04x}  ");
    let p = format!("\t{product:04x}  ");
    let mut lines = ids.lines().skip_while(|l| !l.starts_with(&v));
    let vendor_name = lines.next()?[v.len()..].trim().to_string();
    let product_name = lines
        .take_while(|l| l.starts_with('\t') || l.starts_with('#'))
        .find_map(|l| l.strip_prefix(&p))
        .map(str::trim);
    Some(match product_name {
        Some(n) => format!("{vendor_name} {n}"),
        None => vendor_name,
    })
}

/// What a USB interface's class, subclass and protocol say it is (USB-IF class codes, plus
/// Android's ADB and Fastboot vendor-specific interfaces).
pub(crate) fn class_kind(class: u8, sub: u8, proto: u8) -> Option<&'static str> {
    match (class, sub, proto) {
        (0x03, 0x01, 0x01) => Some("keyboard"),
        (0x03, 0x01, 0x02) => Some("mouse"),
        (0x01, ..) => Some("audio"),
        (0x02, 0x02, _) => Some("serial"),
        (0x02, 0x06 | 0x0d, _) | (0xe0, 0x01, 0x03) => Some("network"),
        (0x06, 0x01, 0x01) => Some("PTP/MTP"),
        (0x07, ..) => Some("printer"),
        (0x08, ..) => Some("storage"),
        (0x0b, ..) => Some("smart card"),
        (0x0e, ..) => Some("camera"),
        (0xe0, 0x01, 0x01) => Some("Bluetooth"),
        (0xff, 0x42, 0x01) => Some("ADB"),
        (0xff, 0x42, 0x03) => Some("Fastboot"),
        _ => None,
    }
}

/// What an interface says its device is, by its class, subclass and protocol (USB-IF's class
/// codes), or by the network or Bluetooth device Linux made of it.
#[cfg(not(windows))]
fn interface_kinds(dir: &Path) -> Vec<&'static str> {
    let hex = |f: &str| {
        std::fs::read_to_string(dir.join(f))
            .ok()
            .and_then(|s| u8::from_str_radix(s.trim(), 16).ok())
    };
    let mut kinds = Vec::new();
    if let (Some(c), Some(s), Some(p)) = (
        hex("bInterfaceClass"),
        hex("bInterfaceSubClass"),
        hex("bInterfaceProtocol"),
    ) {
        kinds.extend(class_kind(c, s, p));
    }
    if dir.join("net").is_dir() {
        kinds.push("network");
    }
    if dir.join("bluetooth").is_dir() {
        kinds.push("Bluetooth");
    }
    kinds
}

/// One line of a VM's choice: a device plugged in, with the setting that gives it to the VM if
/// one does, or a device the VM is given that is not plugged in.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub device: Option<HostDevice>,
    pub chosen: Option<UsbDevice>,
}

impl Row {
    pub fn name(&self) -> &str {
        match (&self.device, &self.chosen) {
            (Some(d), _) => &d.name,
            (None, Some(u)) if !u.name.is_empty() => &u.name,
            _ => "USB device",
        }
    }

    pub fn id(&self) -> String {
        match (&self.device, &self.chosen) {
            (Some(d), _) => d.id(),
            (None, Some(u)) => u.id.clone(),
            _ => String::new(),
        }
    }

    /// What to say of it beside its name and ID: what it is, its port where another device has
    /// its IDs, and what keeps it from the guest. `devices` are the host's.
    pub fn notes(&self, devices: &[HostDevice]) -> Vec<String> {
        let mut n = Vec::new();
        match &self.device {
            None => {
                n.push(match self.chosen.as_ref().and_then(|u| u.port.as_ref()) {
                    Some(p) => format!("not plugged in at {p}"),
                    None => "not plugged in".into(),
                });
            }
            Some(d) => {
                n.extend(d.kinds.iter().map(|k| k.to_string()));
                let alike = devices.iter().filter(|o| o.id() == d.id()).count();
                if alike > 1 {
                    n.push(format!("port {}", d.port));
                    if self.chosen.as_ref().is_some_and(|u| u.port.is_none()) {
                        n.push(format!("the VM takes one of these {alike}"));
                    }
                }
                if let Some(k) = d.holds() {
                    n.push(holding(k));
                } else if !d.usable() {
                    n.push("you can't open it".into());
                }
            }
        }
        n
    }
}

/// The host's devices, each with the choice in `chosen` that gives it, then the chosen devices
/// that are not plugged in.
pub fn rows(chosen: &[UsbDevice], devices: &[HostDevice]) -> Vec<Row> {
    let mut rows: Vec<Row> = devices
        .iter()
        .map(|d| Row {
            device: Some(d.clone()),
            chosen: chosen.iter().find(|u| d.is(u)).cloned(),
        })
        .collect();
    rows.extend(
        chosen
            .iter()
            .filter(|u| !devices.iter().any(|d| d.is(u)))
            .map(|u| Row {
                device: None,
                chosen: Some(u.clone()),
            }),
    );
    rows
}

/// The choice that gives the VM `d`: by its IDs, and by its port too where another of
/// `devices` has its IDs.
pub fn choice_of(d: &HostDevice, devices: &[HostDevice]) -> UsbDevice {
    let twin = devices
        .iter()
        .any(|o| o.port != d.port && o.vendor == d.vendor && o.product == d.product);
    UsbDevice {
        id: d.id(),
        port: twin.then(|| d.port.clone()),
        name: d.name.clone(),
    }
}

/// `chosen` with `row` turned over: a device given to the VM is taken back, and one not given
/// is given. Taking back one of two devices alike that one choice by their IDs gave keeps the
/// other, by its port.
pub fn toggle(chosen: &[UsbDevice], devices: &[HostDevice], row: &Row) -> Vec<UsbDevice> {
    let Some(d) = &row.device else {
        return chosen
            .iter()
            .filter(|u| Some(*u) != row.chosen.as_ref())
            .cloned()
            .collect();
    };
    let (gone, mut kept): (Vec<UsbDevice>, Vec<UsbDevice>) =
        chosen.iter().cloned().partition(|u| d.is(u));
    if gone.is_empty() {
        kept.push(choice_of(d, devices));
        return kept;
    }
    for u in gone.iter().filter(|u| u.port.is_none()) {
        for o in devices.iter().filter(|o| o.port != d.port && o.is(u)) {
            if !kept.iter().any(|k| o.is(k)) {
                kept.push(UsbDevice {
                    id: o.id(),
                    port: Some(o.port.clone()),
                    name: o.name.clone(),
                });
            }
        }
    }
    kept
}

/// The id of the `usb-host` device that passes `u` through, which `device_del` names: from its
/// IDs and port, in the letters, digits, `-` and `.` QEMU's ids take.
pub fn qemu_id(u: &UsbDevice) -> String {
    let mut id = match u.ids() {
        Ok((v, p)) => format!("usb-{v:04x}-{p:04x}"),
        Err(_) => format!("usb-{}", u.id),
    };
    if let Some(p) = &u.port {
        id.push('-');
        id.push_str(p);
    }
    id
}

/// What reims-ctl says where it gives a VM none of the host's USB devices: an arm64 VM on a host
/// other than Linux ([`available`]).
pub const ONLY: &str = "USB passthrough is for VMs on Linux hosts and x86-64 VMs on Windows hosts";

/// Whether this host's VMs can be given its USB devices: any VM on Linux, and x86-64 VMs on
/// Windows. Else why not.
pub fn available(host: Host) -> Result<(), &'static str> {
    match host.default_profile() {
        None => Err(crate::host::UNSUPPORTED),
        Some(Profile::VmappleArm64) if host.os != Os::Linux => Err(ONLY),
        Some(_) => Ok(()),
    }
}

/// The q35 PCI slots of an x86-64 VM's xHCI controllers after its first (`xhci`, at slot 5), in
/// the order a start adds them, `xhci1` first: the slots no device reims-ctl gives the machine
/// takes (qemu.rs: 0 the host bridge, 1 the root port, 2 AHCI, 3 the network card, 4 the GPU,
/// 5 `xhci`, 6 virtio-blk, 7 and 8 the sound devices, 10 the disk's NVMe controller, 11
/// OpenCore's where AHCI is left out), below the ones ICH9's functions hold or would (27 HDA,
/// 28 its root ports, 29 its USB controllers, 30 its bridge, 31 LPC).
pub const MORE_XHCI_SLOTS: [u8; 16] = [
    0x09, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a,
];

/// The host devices an xHCI controller of reims-ctl's takes, each at its own speed: its seven
/// ports, less the keyboard's and the tablet's on a VM's first, and one left free, where QEMU
/// would chain a full-speed hub (qemu.rs's module doc).
fn takes(controller: usize) -> usize {
    if controller == 0 { 4 } else { 6 }
}

/// The ports an x86-64 VM given any USB device has free at each start, for devices given while
/// it runs: a device given while every port is taken joins the guest at the next start
/// ([`apply`]), which makes room for this many more again.
pub const FREE_AT_START: usize = 4;

/// The xHCI controllers a start of a VM given `n` USB devices has. An arm64 VM has the machine's
/// own alone. An x86-64 VM given none has one, as before, with four ports free; given any, the
/// fewest that hold them and [`FREE_AT_START`] more, so the second is there from the start.
pub fn controllers(profile: Profile, n: usize) -> usize {
    match profile {
        Profile::VmappleArm64 => 1,
        Profile::Q35X86_64 if n == 0 => 1,
        Profile::Q35X86_64 => {
            let mut k = 2;
            while (0..k).map(takes).sum::<usize>() < n + FREE_AT_START {
                k += 1;
            }
            k
        }
    }
}

/// The most USB devices a VM takes. An x86-64 VM, what its controllers at every slot of
/// [`MORE_XHCI_SLOTS`] take, less the ports a start leaves free. An arm64 VM, what the
/// machine's own controller takes: until arm64 passthrough can be checked on an arm64 Linux
/// host, an arm64 VM has no controller of reims-ctl's (docs/qemu.md, "arm64 guests: USB
/// passthrough").
pub fn devices_max(profile: Profile) -> usize {
    match profile {
        Profile::Q35X86_64 => (0..=MORE_XHCI_SLOTS.len()).map(takes).sum::<usize>() - FREE_AT_START,
        Profile::VmappleArm64 => takes(0),
    }
}

/// The USB bus of a VM's xHCI controller `i`: on q35 the controllers reims-ctl adds, `xhci` and
/// then `xhci1`, `xhci2`, ...; on `vmapple` the machine's own, which has no id, so that its bus
/// is named from its type (hw/core/bus.c, `qbus_init_internal`), the only USB bus there.
pub fn controller_bus(profile: Profile, i: usize) -> String {
    match profile {
        Profile::Q35X86_64 if i == 0 => "xhci.0".into(),
        Profile::Q35X86_64 => format!("xhci{i}.0"),
        Profile::VmappleArm64 => "usb-bus.0".into(),
    }
}

/// The `-device` of an x86-64 VM's xHCI controller `i` after its first, at its slot of
/// [`MORE_XHCI_SLOTS`], as the first is (qemu.rs): seven ports, each a USB 2 and a USB 3 one.
pub fn more_controller_arg(i: usize) -> Result<String> {
    let slot = MORE_XHCI_SLOTS
        .get(i.wrapping_sub(1))
        .with_context(|| format!("no PCI slot for USB controller {i}"))?;
    Ok(format!(
        "qemu-xhci,id=xhci{i},addr={slot:#x},conditional-intr-mapping=on,p2=7,p3=7"
    ))
}

/// The bus each of a VM's `n` USB devices goes on at a start, in the settings' order: the first
/// controller's share, then each next controller's ([`controllers`]). The first four are where
/// they were before an x86-64 VM had more than one controller.
pub fn start_buses(profile: Profile, n: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while out.len() < n {
        let room = match profile {
            Profile::VmappleArm64 => n,
            Profile::Q35X86_64 => takes(i),
        };
        let bus = controller_bus(profile, i);
        out.extend(std::iter::repeat_n(bus, room.min(n - out.len())));
        i += 1;
    }
    out
}

/// The bus a device given while an x86-64 VM runs goes on: the first of its controllers, in
/// order, with fewer of the host's devices on it than it takes. `used` is each controller's
/// count, by index, as the running QEMU has them ([`running_usb`]). None where every one is
/// full: the device joins the guest at the VM's next start.
fn live_bus(used: &[usize]) -> Option<String> {
    used.iter()
        .enumerate()
        .find(|&(i, &n)| n < takes(i))
        .map(|(i, _)| controller_bus(Profile::Q35X86_64, i))
}

/// How many `usb-host` devices each of a running x86-64 VM's xHCI controllers has, by index, as
/// its QEMU lists them over QMP: the controllers reims-ctl gave it (`xhci`, `xhciN`) and the
/// host's devices among its devices with ids, each by the bus it is on (`parent_bus`, whose path
/// ends in the bus's name).
fn running_usb(q: &mut qmp::Qmp) -> Result<Vec<usize>> {
    let listed = q.execute("qom-list", Some(json!({ "path": "/machine/peripheral" })))?;
    let entries = listed.as_array().cloned().unwrap_or_default();
    let of = |kind: &str| -> Vec<String> {
        let t = format!("child<{kind}>");
        entries
            .iter()
            .filter(|e| e["type"] == t.as_str())
            .filter_map(|e| e["name"].as_str().map(String::from))
            .collect()
    };
    let index = |name: &str| match name.strip_prefix("xhci")? {
        "" => Some(0),
        n => n.parse::<usize>().ok().filter(|&i| i > 0),
    };
    let n = of("qemu-xhci")
        .iter()
        .filter_map(|c| index(c.as_str()))
        .max()
        .map_or(0, |i| i + 1);
    let mut used = vec![0; n];
    for d in of("usb-host") {
        let at = q.execute(
            "qom-get",
            Some(json!({ "path": format!("/machine/peripheral/{d}"), "property": "parent_bus" })),
        )?;
        let bus = at.as_str().and_then(|p| p.rsplit('/').next()).unwrap_or("");
        if let Some(i) = bus.strip_suffix(".0").and_then(index)
            && i < n
        {
            used[i] += 1;
        }
    }
    Ok(used)
}

/// Whether QEMU never resets the device with IDs `v` and `p`: neither at the guest's port resets
/// (`usb-host`'s `guest-reset=off`) nor as it lets go of it, at a `device_del`, an unplug or
/// QEMU's exit (`reset-on-close=off`, vendor/qemu's own). Apple's iOS devices, the IDs usbmuxd's
/// udev rule names (39-usbmuxd.rules: `5ac/12[9a][0-9a-f]`, `5ac/190[1-5]`, `5ac/8600`). A
/// reset makes an iPhone leave the bus and come back as a new device. macOS asks a new iPhone to
/// switch its USB mode (vendor request 0xc052), which re-enumerates it once. With the guest's
/// resets passed on as well it re-enumerated again at each, and after the second mode switch it
/// left the bus until it was plugged in again; after the reset QEMU made as a VM stopped, the
/// next VM's mode switch did the same. Without the guest's resets, it re-enumerated once at its
/// first boot, and across a guest restart, in which QEMU let go of nothing, the guest found it in
/// the mode it had set, asked no switch, and drove it; a VM stopped and started again unreset is
/// not measured (docs/qemu.md, "arm64 guests: USB passthrough"). Every other device keeps QEMU's
/// defaults, with which a USB stick and an audio device were measured.
pub fn never_reset(v: u16, p: u16) -> bool {
    v == 0x05ac && matches!(p, 0x1290..=0x12af | 0x1901..=0x1905 | 0x8600)
}

/// A device's name and IDs as reims-ctl's lines say them: `iPhone (05ac:12a8)`, or its IDs alone
/// where it has no name.
fn shown(u: &UsbDevice) -> String {
    match u.name.as_str() {
        "" => u.id.clone(),
        n => format!("{n} ({})", u.id),
    }
}

/// The line that says a device the guest is given is held on a Linux host by another program
/// through usbfs (`HostDevice::held`): QEMU detaches the host's drivers from a device it opens
/// (`libusb_detach_kernel_driver`), but libusb takes usbfs for no driver, so an interface another
/// program has claimed stays its, and the guest's SET_CONFIGURATION fails (hw/usb/host-libusb.c,
/// `usb_host_set_config`, `usb_host_claim_interfaces`): the guest lists the device and can't use
/// it. usbmuxd, which a Linux host starts for Apple's iOS devices, claims each one it finds
/// (docs/qemu.md, "arm64 guests: USB passthrough"), and is named where `ios` and `usbmuxd`, that
/// a process of that name runs.
#[cfg(not(windows))]
fn held_line(shown: &str, ios: bool, usbmuxd: bool) -> String {
    let who = if ios && usbmuxd {
        "this host's usbmuxd, which takes Apple's iOS devices"
    } else {
        "another program on this host"
    };
    format!(
        "USB device {shown} is held by {who}: QEMU can't take it over, so the guest sees it but \
         can't use it."
    )
}

/// The line that says an Apple iOS device ([`never_reset`]) won't work in a guest on a Windows
/// host: macOS sets it to a configuration other than its first (5, read from an arm64 guest's
/// boot, docs/qemu.md), and QEMU's libusb sets none on Windows. Read from libusb's source: under
/// UsbDk its `set_configuration` does nothing, and it gives the first configuration as the active
/// one; under WinUSB and libusbK it refuses a SET_CONFIGURATION for any but the active one
/// (`LIBUSB_ERROR_NOT_SUPPORTED`). None for every other device.
#[cfg(any(windows, test))]
fn windows_ios_line(u: &UsbDevice) -> Option<String> {
    let (v, p) = u.ids().ok()?;
    never_reset(v, p).then(|| {
        format!(
            "USB device {} won't work in the guest on a Windows host: macOS switches an iOS \
             device to another USB configuration, which QEMU's libusb can't do on Windows.",
            shown(u)
        )
    })
}

/// Whether a process named `comm` runs, from `proc`, Linux's list of processes.
#[cfg(not(windows))]
fn runs(proc: &Path, comm: &str) -> bool {
    let Ok(dir) = std::fs::read_dir(proc) else {
        return false;
    };
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    for e in dir.flatten() {
        if !e.file_name().to_str().is_some_and(number) {
            continue;
        }
        let name = std::fs::read_to_string(e.path().join("comm")).unwrap_or_default();
        if name.trim() == comm {
            return true;
        }
    }
    false
}

/// What keeps each of `chosen` from the guest though QEMU attaches it, a line each. On Linux, one
/// of `devices`, the host's, that another program holds (`held_lines`); only where QEMU holds
/// none of them itself, which it does through usbfs too: `qemu_holds` where the VM runs and they
/// are its. On Windows, Apple's iOS devices (`windows_ios_line`).
fn kept_from_guest(chosen: &[&UsbDevice], devices: &[HostDevice], qemu_holds: bool) -> Vec<String> {
    #[cfg(windows)]
    {
        let _ = (devices, qemu_holds);
        chosen.iter().filter_map(|u| windows_ios_line(u)).collect()
    }
    #[cfg(not(windows))]
    {
        if qemu_holds {
            return Vec::new();
        }
        held_lines(chosen, devices, || runs(Path::new(PROC), "usbmuxd"))
    }
}

/// [`held_line`] of each of `chosen` that one of `devices` another program holds
/// (`HostDevice::held`), naming usbmuxd where it is one of Apple's iOS devices and `usbmuxd`, asked
/// once and only for such a device, says a usbmuxd runs.
#[cfg(not(windows))]
fn held_lines(
    chosen: &[&UsbDevice],
    devices: &[HostDevice],
    usbmuxd: impl Fn() -> bool,
) -> Vec<String> {
    let mut asked = None;
    let mut out = Vec::new();
    for u in chosen {
        let Some(d) = devices.iter().find(|d| d.is(u) && d.held) else {
            continue;
        };
        let ios = never_reset(d.vendor, d.product);
        let muxd = ios && *asked.get_or_insert_with(&usbmuxd);
        out.push(held_line(&shown(u), ios, muxd));
    }
    out
}

/// The `-device` that passes `u` through, on `bus`, one of the VM's xHCI controllers'
/// ([`start_buses`]).
pub fn device_arg(u: &UsbDevice, bus: &str) -> Result<String> {
    let (v, p) = u.ids()?;
    let mut a = format!(
        "usb-host,id={},bus={bus},vendorid={v:#06x},productid={p:#06x}",
        qemu_id(u)
    );
    if let Some((bus, port)) = u.bus_port()? {
        a.push_str(&format!(",hostbus={bus},hostport={port}"));
    }
    if never_reset(v, p) {
        a.push_str(",guest-reset=off,reset-on-close=off");
    }
    Ok(a)
}

/// QMP's `device_add` arguments for the same device, typed as QMP takes them.
fn device_add(u: &UsbDevice, bus: &str) -> Result<serde_json::Value> {
    let (v, p) = u.ids()?;
    let mut a = json!({
        "driver": "usb-host",
        "id": qemu_id(u),
        "bus": bus,
        "vendorid": v,
        "productid": p,
    });
    if let Some((bus, port)) = u.bus_port()? {
        a["hostbus"] = json!(bus);
        a["hostport"] = json!(port);
    }
    if never_reset(v, p) {
        a["guest-reset"] = json!(false);
        a["reset-on-close"] = json!(false);
    }
    Ok(a)
}

/// Gives the VM the USB devices `change` makes of those it has, in its settings as they are
/// now, and saves them; while it runs, detaches the devices it no longer has and attaches the
/// new ones at once. Returns the VM as saved, and what happened, a sentence a device.
pub fn apply(
    vm: &Vm,
    change: impl FnOnce(&[UsbDevice]) -> Vec<UsbDevice>,
) -> Result<(Vm, Vec<String>)> {
    let mut now = Vm::load(&vm.dir)?;
    let old = now.config.usb.clone();
    now.config.usb = change(&old);
    let name = now.name().to_string();
    if now.config.usb == old {
        return Ok((now, vec![format!("{name}: nothing changed")]));
    }
    let new: Vec<&UsbDevice> = now.config.usb.iter().filter(|u| !old.contains(u)).collect();
    refuse_in_use_here(&new)?;
    now.save()?;
    let gone: Vec<&UsbDevice> = old.iter().filter(|u| !now.config.usb.contains(u)).collect();
    let label = |u: &UsbDevice| match u.name.as_str() {
        "" => u.id.clone(),
        n => n.to_string(),
    };
    let devices = host_devices();
    // Read before QEMU takes the new ones, whether the VM runs or not.
    let kept = kept_from_guest(&new, &devices, false);
    if !runtime::running(&now) {
        let mut said: Vec<String> = gone
            .iter()
            .map(|u| format!("{name}: {} is no longer chosen", label(u)))
            .collect();
        said.extend(
            new.iter()
                .map(|u| format!("{name}: {} is the guest's from its next start", label(u))),
        );
        said.extend(kept.into_iter().map(|k| format!("{name}: {k}")));
        return Ok((now, said));
    }
    let mut q =
        qmp::Qmp::connect(&now.qmp_socket(), Duration::from_secs(5)).with_context(|| {
            format!("{name}: saved for its next start, but its QEMU did not answer")
        })?;
    let mut said = Vec::new();
    // Detached first, to free their ports.
    for u in gone {
        let plugged = devices.iter().any(|d| d.is(u));
        match q.execute("device_del", Some(json!({ "id": qemu_id(u) }))) {
            Ok(_) if plugged => said.push(format!("{name}: {} is back with this host", label(u))),
            Ok(_) => said.push(format!("{name}: {} is no longer chosen", label(u))),
            // Never attached, as when the VM started before it was chosen and QMP failed.
            Err(e) if format!("{e}").contains("not found") => {
                said.push(format!("{name}: {} is no longer chosen", label(u)))
            }
            Err(e) => said.push(format!(
                "{name}: {} stays the guest's until the VM stops: {e:#}",
                label(u)
            )),
        }
    }
    for u in new {
        let plugged = devices.iter().find(|d| d.is(u));
        // On an x86-64 VM, the first controller with a free port; on an arm64 VM, the machine's
        // own, which has room for every device the VM takes.
        let bus = match now.config.profile {
            Profile::VmappleArm64 => controller_bus(Profile::VmappleArm64, 0),
            Profile::Q35X86_64 => match running_usb(&mut q).map(|used| live_bus(&used)) {
                Ok(Some(bus)) => bus,
                Ok(None) => {
                    said.push(format!(
                        "{name}: {} is the guest's from its next start: every USB port the VM \
                         has is taken until then",
                        label(u)
                    ));
                    continue;
                }
                Err(e) => {
                    said.push(format!(
                        "{name}: {} is the guest's from its next start; attaching it now \
                         failed: {e:#}",
                        label(u)
                    ));
                    continue;
                }
            },
        };
        match q.execute("device_add", Some(device_add(u, &bus)?)) {
            Ok(_) => said.push(match plugged {
                Some(d) if !d.usable() => {
                    format!("{name}: {} can't be the guest's: {}", label(u), unusable(d))
                }
                Some(_) => format!("{name}: {} is the guest's", label(u)),
                None => format!(
                    "{name}: {} isn't plugged in; the guest gets it when it is",
                    label(u)
                ),
            }),
            Err(e) => said.push(format!(
                "{name}: {} is the guest's from its next start; attaching it now failed: {e:#}",
                label(u)
            )),
        }
    }
    said.extend(kept.into_iter().map(|k| format!("{name}: {k}")));
    Ok((now, said))
}

/// The host's disks on `d`, a USB stick's or a USB disk's: each of `disks` whose device, where
/// `sys` (Linux's sysfs) leads `block/<disk>`, lies below `d`'s port.
#[cfg(not(windows))]
fn disks_on<'a>(d: &HostDevice, sys: &Path, disks: &'a [HostDisk]) -> Vec<&'a HostDisk> {
    let below = |k: &&HostDisk| {
        std::fs::canonicalize(sys.join("block").join(&k.kernel))
            .is_ok_and(|p| p.components().any(|c| c.as_os_str() == d.port.as_str()))
    };
    disks.iter().filter(below).collect()
}

/// Why `d` can't be the guest's while the host uses a disk on it (mounted, swap, part of another
/// device), a sentence in [`crate::disks::refusal`]'s form; None where it uses none. QEMU takes
/// the device from the host's drivers (`libusb_detach_kernel_driver`), and a file system the
/// host has mounted on it would lose its disk mid-use, with what the host had not written yet.
#[cfg(not(windows))]
fn in_use(d: &HostDevice, sys: &Path, disks: &[HostDisk]) -> Option<String> {
    let k = disks_on(d, sys, disks)
        .into_iter()
        .find(|k| !k.uses.is_empty())?;
    Some(in_use_why(d, k))
}

/// Why a USB device holding `k`, a disk the host uses, is kept from the guest: the disk and what
/// the host uses it for, which the list says beside the device and the refusal after its name.
fn holding(k: &HostDisk) -> String {
    format!(
        "holds {} ({}), which is this host's: {}",
        k.label(),
        k.path.display(),
        k.uses.join(", ")
    )
}

/// The refusal of `d`, a USB device holding `k`, a disk the host uses (`in_use`, on Windows
/// [`HostDevice::holds`]).
fn in_use_why(d: &HostDevice, k: &HostDisk) -> String {
    format!(
        "USB device {} ({}) {}. Unmount or eject it on the host first: a guest given a disk the \
         host uses would destroy it",
        d.name,
        d.id(),
        holding(k)
    )
}

/// Refuses to give a guest any of `chosen` that is plugged in, among `devices`, while the host
/// uses a disk on it: `why` says why of a device, where it does.
fn refuse_listed(
    chosen: &[&UsbDevice],
    devices: &[HostDevice],
    why: impl Fn(&HostDevice) -> Option<String>,
) -> Result<()> {
    let found = chosen
        .iter()
        .flat_map(|u| devices.iter().filter(|d| d.is(u)))
        .find_map(why);
    match found {
        Some(why) => bail!("{why}"),
        None => Ok(()),
    }
}

/// [`refuse_listed`] by [`in_use`], `disks` the host's disks as `sys` leads to them.
#[cfg(not(windows))]
fn refuse_in_use(
    chosen: &[&UsbDevice],
    devices: &[HostDevice],
    sys: &Path,
    disks: &[HostDisk],
) -> Result<()> {
    refuse_listed(chosen, devices, |d| in_use(d, sys, disks))
}

/// The guard on this host's USB devices and disks; none where `chosen` is empty. On Linux
/// `refuse_in_use`, from sysfs; on Windows, by the disk each device holds as the listing found
/// it ([`HostDevice::holds`], from Windows' device tree and volumes: `pnp`).
fn refuse_in_use_here(chosen: &[&UsbDevice]) -> Result<()> {
    if chosen.is_empty() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        refuse_listed(chosen, &host_devices(), |d| {
            d.holds().map(|k| in_use_why(d, k))
        })
    }
    #[cfg(not(windows))]
    {
        let disks = crate::disks::host_disks();
        refuse_in_use(chosen, &host_devices(), Path::new(SYS), &disks)
    }
}

/// Refuses a start that would give the guest a USB device the host uses a disk on
/// ([`refuse_in_use_here`]): one chosen and plugged in. One plugged in while the VM runs is
/// QEMU's to take (`usb_host_auto_check`), unseen here.
pub fn check_start(vm: &Vm) -> Result<()> {
    let chosen: Vec<&UsbDevice> = vm.config.usb.iter().collect();
    refuse_in_use_here(&chosen)
}

/// Why `d` can't be opened, and what lets QEMU open it.
pub fn unusable(d: &HostDevice) -> String {
    #[cfg(windows)]
    {
        format!("{} ({}) can't be opened: {}", d.name, d.id(), fix())
    }
    #[cfg(not(windows))]
    {
        format!("you can't open {}: {}", d.file().display(), fix())
    }
}

/// What lets QEMU, as this user, open USB devices: UsbDk or WinUSB on Windows; on Linux, the udev
/// rule the install adds or the kvm group it gives them to.
pub fn fix() -> String {
    #[cfg(windows)]
    {
        "install UsbDk, or give the device the WinUSB driver with Zadig".into()
    }
    #[cfg(not(windows))]
    {
        if Path::new(UDEV_RULE_FILE).exists() {
            "the udev rule reims-ctl's install added gives USB devices to the kvm group and to \
             whoever is at this host's screen: add yourself to kvm (sudo usermod -aG kvm $USER) and \
             log in again"
                .into()
        } else {
            format!(
                "run reims-ctl update, whose install adds the udev rule {UDEV_RULE_FILE} for USB \
                 devices (reims-ctl usb --help shows it)"
            )
        }
    }
}

/// What keeps the VM's chosen USB devices from its guest, a sentence each: one not plugged in,
/// which joins when it is, one this user can't open, or one QEMU attaches that the guest still
/// can't use ([`kept_from_guest`]).
pub fn problems(vm: &Vm) -> Vec<String> {
    if vm.config.usb.is_empty() {
        return Vec::new();
    }
    let devices = host_devices();
    let mut p = Vec::new();
    for u in &vm.config.usb {
        let name = shown(u);
        match devices.iter().find(|d| d.is(u)) {
            None => p.push(format!(
                "USB device {name} isn't plugged in{}: the guest gets it when it is.",
                u.port
                    .as_ref()
                    .map(|p| format!(" at port {p}"))
                    .unwrap_or_default()
            )),
            Some(d) if !d.usable() => p.push(match d.holds() {
                Some(k) => format!("{}.", in_use_why(d, k)),
                None => format!("USB device {name} can't be the guest's: {}.", unusable(d)),
            }),
            Some(_) => {}
        }
    }
    let chosen: Vec<&UsbDevice> = vm.config.usb.iter().collect();
    p.extend(kept_from_guest(&chosen, &devices, runtime::running(vm)));
    p
}

/// The row a command line's `DEVICE` names: its number in the list, its IDs, its port, or words
/// of its name.
pub fn find(rows: &[Row], arg: &str) -> Result<usize> {
    let a = arg.trim();
    if let Ok(n) = a.parse::<usize>()
        && (1..=rows.len()).contains(&n)
    {
        return Ok(n - 1);
    }
    let low = a.to_ascii_lowercase();
    let by = |f: &dyn Fn(&Row) -> bool| -> Vec<usize> {
        rows.iter()
            .enumerate()
            .filter(|(_, r)| f(r))
            .map(|(i, _)| i)
            .collect()
    };
    for hits in [
        by(&|r| r.device.as_ref().is_some_and(|d| d.port == a)),
        by(&|r| r.id() == low),
        by(&|r| r.name().to_ascii_lowercase().contains(&low)),
    ] {
        match hits.len() {
            0 => continue,
            1 => return Ok(hits[0]),
            _ => bail!("{a:?} names several USB devices: give its number or its port"),
        }
    }
    bail!("no USB device matches {a:?}: reims-ctl usb lists them")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sysfs of USB devices in a temporary directory, as Linux lists them: each a directory
    /// of its attributes, its interfaces beside it.
    #[cfg(unix)]
    struct Sysfs(PathBuf);

    #[cfg(unix)]
    impl Sysfs {
        fn new(tag: &str) -> Sysfs {
            let d =
                std::env::temp_dir().join(format!("reims-ctl-usb-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Sysfs(d)
        }

        fn entry(&self, name: &str, attrs: &[(&str, &str)]) -> &Sysfs {
            let d = self.0.join(name);
            std::fs::create_dir_all(&d).unwrap();
            for (k, v) in attrs {
                std::fs::write(d.join(k), format!("{v}\n")).unwrap();
            }
            self
        }

        fn device(&self, port: &str, id: &str, devnum: u32, strings: &[(&str, &str)]) -> &Sysfs {
            let (v, p) = id.split_once(':').unwrap();
            let bus = port.split('-').next().unwrap();
            let num = devnum.to_string();
            let mut attrs = vec![
                ("idVendor", v),
                ("idProduct", p),
                ("busnum", bus),
                ("devnum", num.as_str()),
                ("bDeviceClass", "00"),
            ];
            attrs.extend_from_slice(strings);
            self.entry(port, &attrs)
        }

        fn interface(&self, name: &str, class: &str) -> &Sysfs {
            let c: Vec<&str> = class.split('/').collect();
            self.entry(
                name,
                &[
                    ("bInterfaceClass", c[0]),
                    ("bInterfaceSubClass", c[1]),
                    ("bInterfaceProtocol", c[2]),
                ],
            )
        }
    }

    #[cfg(unix)]
    impl Drop for Sysfs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A USB device holding a disk the host uses (a stick with a partition it has mounted) is
    /// refused, saying what the host uses it for and to unmount or eject it first; one whose
    /// disk nothing uses goes through, as does one chosen but not plugged in. Each disk's
    /// `block` entry leads to its device below its USB device's port, as Linux's sysfs does; a
    /// disk on another bus is on no USB device, and one behind a hub is on its own device, not
    /// on another device on that hub.
    #[cfg(unix)]
    #[test]
    fn a_usb_device_holding_a_disk_the_host_uses_is_refused() {
        let f = Sysfs::new("in-use");
        let (sys, by_id) = (f.0.join("sys"), f.0.join("by-id"));
        std::fs::create_dir_all(sys.join("block")).unwrap();
        std::fs::create_dir_all(&by_id).unwrap();
        // A disk below `device` in sys/devices, with one partition, `block/<name>` leading to it.
        let disk = |name: &str, device: &str, dev: &str, part: &str| {
            let d = sys.join("devices").join(device).join("block").join(name);
            let write = |rel: &str, v: &str| {
                let p = d.join(rel);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(p, format!("{v}\n")).unwrap();
            };
            write("dev", dev);
            write("size", "62530624");
            write("ro", "0");
            write("device/model", "Ultra Fit");
            write(&format!("{name}1/partition"), "1");
            write(&format!("{name}1/dev"), part);
            std::os::unix::fs::symlink(&d, sys.join("block").join(name)).unwrap();
        };
        let usb = "pci0000:00/0000:00:14.0/usb2";
        disk(
            "sdb",
            &format!("{usb}/2-1/2-1:1.0/host6/6:0:0:0"),
            "8:16",
            "8:17",
        );
        disk(
            "sdc",
            &format!("{usb}/2-2/2-2:1.0/host7/7:0:0:0"),
            "8:32",
            "8:33",
        );
        // Behind a hub at port 2-3: its path passes the hub's port too.
        disk(
            "sdd",
            &format!("{usb}/2-3/2-3.4/2-3.4:1.0/host8/8:0:0:0"),
            "8:48",
            "8:49",
        );
        disk(
            "nvme0n1",
            "pci0000:00/0000:00:1d.0/nvme/nvme0",
            "259:0",
            "259:1",
        );
        let used = crate::disks::HostUse {
            mounts: vec![
                (Some((8, 17)), "/media/u/STICK".into()),
                (Some((259, 1)), "/".into()),
            ],
            swaps: vec![],
        };
        let disks = crate::disks::read_disks(&sys, &by_id, &used);
        assert_eq!(disks.len(), 4, "{disks:?}");
        let device = |port: &str, product: u16| HostDevice {
            vendor: 0x0781,
            product,
            port: port.into(),
            bus: 2,
            address: 3,
            name: "SanDisk Ultra Fit".into(),
            kinds: vec!["storage"],
            held: false,
        };
        let devices = [
            device("2-1", 0x5583),
            device("2-2", 0x5584),
            device("2-3.1", 0x5585),
            device("2-3.4", 0x5586),
        ];
        let mounted = choice_of(&devices[0], &devices);
        let free = choice_of(&devices[1], &devices);
        let sdb = disks.iter().find(|k| k.kernel == "sdb").unwrap();
        let e = refuse_in_use(&[&mounted], &devices, &sys, &disks).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!(
                "USB device SanDisk Ultra Fit (0781:5583) holds {} (/dev/sdb), which is this \
                 host's: sdb1 mounted at /media/u/STICK. Unmount or eject it on the host first: a \
                 guest given a disk the host uses would destroy it",
                sdb.label()
            )
        );
        refuse_in_use(&[&free], &devices, &sys, &disks).unwrap();
        let absent = UsbDevice {
            id: "1234:5678".into(),
            port: None,
            name: String::new(),
        };
        refuse_in_use(&[&absent], &devices, &sys, &disks).unwrap();
        // The host's NVMe disk, mounted at /, is on none. The disk behind the hub is on the
        // device at 2-3.4 alone, not on the one beside it at 2-3.1.
        let want: [&[&str]; 4] = [&["sdb"], &["sdc"], &[], &["sdd"]];
        for (d, want) in devices.iter().zip(want) {
            let on: Vec<&str> = (disks_on(d, &sys, &disks).iter())
                .map(|k| k.kernel.as_str())
                .collect();
            assert_eq!(on, want, "{}", d.port);
        }
    }

    #[cfg(not(windows))]
    const USB_IDS_TEXT: &str = "# usb.ids\n\
        0bda  Realtek Semiconductor Corp.\n\
        \t5458  BillBoard Device\n\
        8087  Intel Corp.\n\
        \t0029  AX200 Bluetooth\n\
        \t\t00  an interface\n\
        C 00  (Defined at Interface level)\n";

    /// The host's devices: hubs and root hubs left out, each named from its own strings or
    /// else lsusb's, and what its interfaces say it is; in port order.
    // sysfs's names hold `:`, which Windows refuses in a file's.
    #[cfg(unix)]
    #[test]
    fn host_devices_are_read_from_sysfs() {
        let s = Sysfs::new("read");
        s.entry(
            "usb1",
            &[
                ("idVendor", "1d6b"),
                ("idProduct", "0002"),
                ("bDeviceClass", "09"),
            ],
        )
        .entry("1-0:1.0", &[("bInterfaceClass", "09")])
        .device("1-5", "1a40:0101", 3, &[("product", "USB 2.0 Hub")])
        .entry("1-5", &[("bDeviceClass", "09")])
        .device("1-5.1", "8087:0029", 4, &[])
        .interface("1-5.1:1.0", "e0/01/01")
        .interface("1-5.1:1.1", "e0/01/01")
        .device(
            "1-10",
            "046d:c52b",
            7,
            &[("manufacturer", "Logitech"), ("product", "USB Receiver")],
        )
        .interface("1-10:1.0", "03/01/01")
        .interface("1-10:1.1", "03/01/02")
        .interface("1-10:1.2", "03/00/00")
        .device(
            "1-3",
            "1050:0407",
            2,
            &[
                ("manufacturer", "Yubico"),
                ("product", "YubiKey OTP+FIDO+CCID"),
            ],
        )
        .device(
            "2-1",
            "0781:5567",
            2,
            &[
                ("manufacturer", "SanDisk"),
                ("product", "SanDisk Cruzer Blade"),
            ],
        )
        .interface("2-1:1.0", "08/06/50");
        std::fs::create_dir_all(s.0.join("2-1:1.0/host0")).unwrap();
        s.device("1-4", "0bda:5458", 5, &[]);
        let d = read_devices(&s.0, || USB_IDS_TEXT);
        let got: Vec<(&str, String, &str, &[&str])> = d
            .iter()
            .map(|d| (d.port.as_str(), d.id(), d.name.as_str(), d.kinds.as_slice()))
            .collect();
        assert_eq!(
            got,
            [
                (
                    "1-3",
                    "1050:0407".into(),
                    "Yubico YubiKey OTP+FIDO+CCID",
                    &[][..]
                ),
                (
                    "1-4",
                    "0bda:5458".into(),
                    "Realtek Semiconductor Corp. BillBoard Device",
                    &[]
                ),
                (
                    "1-5.1",
                    "8087:0029".into(),
                    "Intel Corp. AX200 Bluetooth",
                    &["Bluetooth"]
                ),
                (
                    "1-10",
                    "046d:c52b".into(),
                    "Logitech USB Receiver",
                    &["keyboard", "mouse"]
                ),
                (
                    "2-1",
                    "0781:5567".into(),
                    "SanDisk Cruzer Blade",
                    &["storage"]
                ),
            ]
        );
        assert_eq!(d[2].file(), Path::new("/dev/bus/usb/001/004"));
        assert_eq!((d[2].bus, d[2].address), (1, 4));
        // No sysfs, as on macOS: no devices.
        assert!(read_devices(&s.0.join("none"), || USB_IDS_TEXT).is_empty());
    }

    /// An interface's class, subclass and protocol name what it is by USB-IF's class codes
    /// (usb.org, "Defined Class Codes"), and Android's vendor-specific interfaces (class 0xff,
    /// subclass 0x42) by AOSP's: ADB is protocol 1, Fastboot 3. Others name nothing.
    #[test]
    fn interfaces_name_their_kinds_by_their_class_codes() {
        for (class, sub, proto, kind) in [
            (0x03, 0x01, 0x01, Some("keyboard")),
            (0x03, 0x01, 0x02, Some("mouse")),
            // HID without the boot protocol: a game controller, a security key.
            (0x03, 0x00, 0x00, None),
            (0x01, 0x01, 0x00, Some("audio")),
            (0x01, 0x02, 0x20, Some("audio")),
            // CDC: ACM, then ECM and NCM; and RNDIS, under the wireless controller class.
            (0x02, 0x02, 0x01, Some("serial")),
            (0x02, 0x06, 0x00, Some("network")),
            (0x02, 0x0d, 0x00, Some("network")),
            (0xe0, 0x01, 0x03, Some("network")),
            // Still Imaging, which PTP and MTP both use.
            (0x06, 0x01, 0x01, Some("PTP/MTP")),
            (0x07, 0x01, 0x02, Some("printer")),
            (0x08, 0x06, 0x50, Some("storage")),
            (0x0b, 0x00, 0x00, Some("smart card")),
            (0x0e, 0x01, 0x00, Some("camera")),
            (0xe0, 0x01, 0x01, Some("Bluetooth")),
            (0xff, 0x42, 0x01, Some("ADB")),
            (0xff, 0x42, 0x03, Some("Fastboot")),
            (0xff, 0x42, 0x02, None),
            (0xff, 0x00, 0x00, None),
        ] {
            assert_eq!(
                class_kind(class, sub, proto),
                kind,
                "{class:#04x} {sub:#04x} {proto:#04x}"
            );
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn names_from_usb_ids() {
        assert_eq!(
            usb_ids_name(USB_IDS_TEXT, 0x8087, 0x0029).as_deref(),
            Some("Intel Corp. AX200 Bluetooth")
        );
        // A product it does not list: the vendor's name; a vendor it does not list: none.
        assert_eq!(
            usb_ids_name(USB_IDS_TEXT, 0x8087, 0x1234).as_deref(),
            Some("Intel Corp.")
        );
        assert_eq!(usb_ids_name(USB_IDS_TEXT, 0x1234, 0x0029), None);
        assert_eq!(
            name_of(
                Some("Logitech, Inc.".into()),
                Some("Logitech Unifying".into())
            )
            .as_deref(),
            Some("Logitech Unifying")
        );
        assert_eq!(name_of(Some("FTDI".into()), None), None);
    }

    fn dev(port: &str, id: &str, name: &str) -> HostDevice {
        let (v, p) = id.split_once(':').unwrap();
        HostDevice {
            vendor: u16::from_str_radix(v, 16).unwrap(),
            product: u16::from_str_radix(p, 16).unwrap(),
            port: port.into(),
            bus: port.split('-').next().unwrap().parse().unwrap(),
            address: 9,
            name: name.into(),
            kinds: vec![],
            #[cfg(not(windows))]
            held: false,
            #[cfg(windows)]
            openable: true,
            #[cfg(windows)]
            holds: None,
        }
    }

    fn choice(id: &str, port: Option<&str>, name: &str) -> UsbDevice {
        UsbDevice {
            id: id.into(),
            port: port.map(String::from),
            name: name.into(),
        }
    }

    /// A device is chosen by its IDs, which follow it to any port; where the host has two
    /// alike, by its port too, which tells them apart.
    #[test]
    fn a_device_is_chosen_by_its_ids_and_by_its_port_beside_its_twin() {
        let key = dev("1-3", "1050:0407", "YubiKey");
        let a = dev("1-4", "0403:6001", "FT232R");
        let b = dev("2-1.2", "0403:6001", "FT232R");
        let devices = [key.clone(), a.clone(), b.clone()];
        assert_eq!(
            choice_of(&key, &devices),
            choice("1050:0407", None, "YubiKey")
        );
        assert_eq!(
            choice_of(&b, &devices),
            choice("0403:6001", Some("2-1.2"), "FT232R")
        );
        // In another port, the key is still the one chosen; the adapter at 2-1.2 is only there.
        let moved = dev("3-1", "1050:0407", "YubiKey");
        assert!(moved.is(&choice_of(&key, &devices)));
        assert!(!a.is(&choice_of(&b, &devices)));
        assert!(b.is(&choice_of(&b, &devices)));
    }

    /// Space on a row gives the device or takes it back; a device chosen that is not plugged in
    /// has a row of its own, after those plugged in, which takes it back.
    #[test]
    fn toggling_gives_a_device_and_takes_it_back() {
        let key = dev("1-3", "1050:0407", "YubiKey");
        let stick = dev("2-1", "0781:5567", "Cruzer");
        let devices = [key.clone(), stick.clone()];
        let away = choice("0403:6001", None, "FT232R");
        let mut chosen = vec![away.clone()];
        let r = rows(&chosen, &devices);
        assert_eq!(r.len(), 3);
        assert_eq!((r[0].chosen.as_ref(), r[2].device.as_ref()), (None, None));
        assert_eq!(r[2].chosen.as_ref(), Some(&away));
        assert_eq!(r[2].notes(&devices), ["not plugged in"]);
        chosen = toggle(&chosen, &devices, &r[1]);
        assert_eq!(chosen, [away.clone(), choice("0781:5567", None, "Cruzer")]);
        let r = rows(&chosen, &devices);
        assert!(r[1].chosen.is_some());
        chosen = toggle(&chosen, &devices, &r[1]);
        assert_eq!(chosen, [away]);
        chosen = toggle(&chosen, &devices, &r[2]);
        assert!(chosen.is_empty());
    }

    /// Two devices alike that one choice by their IDs gives (a twin plugged in after it was
    /// chosen) both show chosen, and say the VM takes one; taking one back keeps the other, by
    /// its port.
    #[test]
    fn taking_back_one_of_two_alike_keeps_the_other_by_its_port() {
        let a = dev("1-4", "0403:6001", "FT232R");
        let b = dev("2-1.2", "0403:6001", "FT232R");
        let devices = [a.clone(), b.clone()];
        let chosen = vec![choice("0403:6001", None, "FT232R")];
        let r = rows(&chosen, &devices);
        assert!(r.iter().all(|r| r.chosen.is_some()), "{r:?}");
        let notes = r[0].notes(&devices);
        assert!(notes.contains(&"port 1-4".to_string()), "{notes:?}");
        assert!(
            notes.contains(&"the VM takes one of these 2".to_string()),
            "{notes:?}"
        );
        let kept = toggle(&chosen, &devices, &r[0]);
        assert_eq!(kept, [choice("0403:6001", Some("2-1.2"), "FT232R")]);
        let r = rows(&kept, &devices);
        assert_eq!(
            (r[0].chosen.is_some(), r[1].chosen.is_some()),
            (false, true)
        );
        // Given again, each is its own, by its port.
        let both = toggle(&kept, &devices, &r[0]);
        assert_eq!(
            both,
            [
                choice("0403:6001", Some("2-1.2"), "FT232R"),
                choice("0403:6001", Some("1-4"), "FT232R"),
            ]
        );
    }

    #[test]
    fn qemu_passes_the_device_through_on_the_xhci_controller() {
        let u = choice("1050:0407", None, "YubiKey");
        assert_eq!(qemu_id(&u), "usb-1050-0407");
        assert_eq!(
            device_arg(&u, &controller_bus(Profile::Q35X86_64, 0)).unwrap(),
            "usb-host,id=usb-1050-0407,bus=xhci.0,vendorid=0x1050,productid=0x0407"
        );
        assert_eq!(
            device_arg(&u, &controller_bus(Profile::Q35X86_64, 2)).unwrap(),
            "usb-host,id=usb-1050-0407,bus=xhci2.0,vendorid=0x1050,productid=0x0407"
        );
        // On vmapple, the machine's own controller's bus.
        assert_eq!(
            device_arg(&u, &controller_bus(Profile::VmappleArm64, 0)).unwrap(),
            "usb-host,id=usb-1050-0407,bus=usb-bus.0,vendorid=0x1050,productid=0x0407"
        );
        let u = choice("0403:6001", Some("3-2.1"), "FT232R");
        assert_eq!(qemu_id(&u), "usb-0403-6001-3-2.1");
        assert_eq!(
            device_arg(&u, "xhci.0").unwrap(),
            "usb-host,id=usb-0403-6001-3-2.1,bus=xhci.0,vendorid=0x0403,productid=0x6001,\
             hostbus=3,hostport=2.1"
        );
        // QMP takes the IDs and the bus as numbers, the port as a string.
        assert_eq!(
            device_add(&u, "xhci.0").unwrap(),
            json!({
                "driver": "usb-host",
                "id": "usb-0403-6001-3-2.1",
                "bus": "xhci.0",
                "vendorid": 0x0403,
                "productid": 0x6001,
                "hostbus": 3,
                "hostport": "2.1",
            })
        );
        // An iPhone is never reset, for the guest nor at its close: on the command line and
        // over QMP.
        let u = choice("05ac:12a8", None, "iPhone");
        assert_eq!(
            device_arg(&u, "usb-bus.0").unwrap(),
            "usb-host,id=usb-05ac-12a8,bus=usb-bus.0,vendorid=0x05ac,productid=0x12a8,\
             guest-reset=off,reset-on-close=off"
        );
        let a = device_add(&u, "usb-bus.0").unwrap();
        assert_eq!(a["guest-reset"], json!(false));
        assert_eq!(a["reset-on-close"], json!(false));
        let a = device_add(&choice("1050:0407", None, ""), "xhci.0").unwrap();
        assert!(a["guest-reset"].is_null() && a["reset-on-close"].is_null());
        assert!(device_arg(&choice("1050:04070", None, ""), "xhci.0").is_err());
        assert!(device_arg(&choice("1050:0407", Some("3-2.1,x=y"), ""), "xhci.0").is_err());
    }

    /// An x86-64 VM given no USB device has its first controller alone, as before, with four
    /// ports free; given any, the controllers that hold them with four ports to spare, the second
    /// from the start: its first takes four devices beside the keyboard and the tablet, and each
    /// next one six, in the settings' order, so the first four stay where they were. An arm64
    /// VM has the machine's own controller alone, and takes four.
    #[test]
    fn an_x86_64_vm_given_usb_devices_has_controllers_with_four_ports_to_spare() {
        let q = Profile::Q35X86_64;
        let room = |k: usize| (0..k).map(takes).sum::<usize>();
        for (n, k) in [
            (0, 1),
            (1, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (7, 3),
            (12, 3),
            (13, 4),
            (90, 16),
            (91, 17),
            (96, 17),
        ] {
            assert_eq!(controllers(q, n), k, "{n} devices");
            assert!(room(k) >= n + 4, "{n}");
            let buses = start_buses(q, n);
            assert_eq!(buses.len(), n);
            for (i, b) in buses.iter().enumerate() {
                let want = match i {
                    0..4 => "xhci.0".to_string(),
                    _ => format!("xhci{}.0", 1 + (i - 4) / 6),
                };
                assert_eq!(*b, want, "device {i} of {n}");
            }
        }
        assert_eq!(devices_max(q), 96);
        assert_eq!(devices_max(Profile::VmappleArm64), 4);
        assert_eq!(controllers(Profile::VmappleArm64, 4), 1);
        assert_eq!(start_buses(Profile::VmappleArm64, 4), vec!["usb-bus.0"; 4]);
        assert_eq!(
            more_controller_arg(1).unwrap(),
            "qemu-xhci,id=xhci1,addr=0x9,conditional-intr-mapping=on,p2=7,p3=7"
        );
        assert_eq!(
            more_controller_arg(2).unwrap(),
            "qemu-xhci,id=xhci2,addr=0xc,conditional-intr-mapping=on,p2=7,p3=7"
        );
        assert_eq!(
            more_controller_arg(16).unwrap(),
            "qemu-xhci,id=xhci16,addr=0x1a,conditional-intr-mapping=on,p2=7,p3=7"
        );
        assert!(more_controller_arg(0).is_err());
        assert!(more_controller_arg(17).is_err());
    }

    /// A device given while an x86-64 VM runs goes on its first controller with a free port at
    /// the device's own speed, never on a port where QEMU would chain a hub; with none free, on
    /// none, and it joins at the next start.
    #[test]
    fn a_device_given_while_the_vm_runs_takes_the_first_free_port() {
        assert_eq!(live_bus(&[0]), Some("xhci.0".into()));
        assert_eq!(live_bus(&[3, 0]), Some("xhci.0".into()));
        assert_eq!(live_bus(&[4, 5]), Some("xhci1.0".into()));
        assert_eq!(live_bus(&[4, 6, 2]), Some("xhci2.0".into()));
        // A port freed on the first is used before the next controller's.
        assert_eq!(live_bus(&[2, 6]), Some("xhci.0".into()));
        assert_eq!(live_bus(&[4]), None);
        assert_eq!(live_bus(&[4, 6]), None);
        assert_eq!(live_bus(&[]), None);
    }

    /// The running VM's controllers and the host's devices on each, as its QEMU lists them over
    /// QMP: `qom-list` of its devices with ids, then each `usb-host` device's `parent_bus`; other
    /// devices, and buses that are not a controller of reims-ctl's, are not counted.
    #[test]
    fn a_running_vms_usb_devices_are_counted_by_controller_over_qmp() {
        use std::io::{BufRead, BufReader, Write};
        let dir = crate::testenv::SocketDir::new("usb-qom");
        let sock = dir.0.join("qmp.sock");
        let listener = crate::os::UnixListener::bind(&sock).unwrap();
        let on = |dev: &str| match dev {
            "usb-1050-0407" | "usb-0403-6001" | "usb-046d-c52b" | "usb-05ac-12a8" => {
                "/machine/peripheral/xhci/xhci.0"
            }
            "usb-0e8d-7902" | "usb-1d6b-0104" => "/machine/peripheral/xhci1/xhci1.0",
            _ => "/machine/unattached/device[9]/usb-bus.0",
        };
        std::thread::spawn(move || {
            let Some(Ok(mut conn)) = listener.incoming().next() else {
                return;
            };
            let _ = conn.write_all(b"{\"QMP\": {}}\n");
            let reader = BufReader::new(conn.try_clone().unwrap());
            for line in reader.lines().map_while(Result::ok) {
                let m: serde_json::Value = serde_json::from_str(&line).unwrap();
                let ret = match m["execute"].as_str().unwrap() {
                    "qom-list" => json!([
                        { "name": "type", "type": "string" },
                        { "name": "xhci", "type": "child<qemu-xhci>" },
                        { "name": "xhci1", "type": "child<qemu-xhci>" },
                        { "name": "kbd", "type": "child<usb-kbd>" },
                        { "name": "gfx", "type": "child<reims-graphics-pci>" },
                        { "name": "usb-1050-0407", "type": "child<usb-host>" },
                        { "name": "usb-0403-6001", "type": "child<usb-host>" },
                        { "name": "usb-046d-c52b", "type": "child<usb-host>" },
                        { "name": "usb-05ac-12a8", "type": "child<usb-host>" },
                        { "name": "usb-0e8d-7902", "type": "child<usb-host>" },
                        { "name": "usb-1d6b-0104", "type": "child<usb-host>" },
                        { "name": "usb-ffff-0001", "type": "child<usb-host>" },
                    ]),
                    "qom-get" => {
                        let path = m["arguments"]["path"].as_str().unwrap();
                        json!(on(path.rsplit('/').next().unwrap()))
                    }
                    _ => json!({}),
                };
                let _ = conn.write_all(format!("{}\n", json!({ "return": ret })).as_bytes());
            }
        });
        let mut q = qmp::Qmp::connect(&sock, Duration::from_secs(5)).unwrap();
        let used = running_usb(&mut q).unwrap();
        assert_eq!(used, vec![4, 2]);
        assert_eq!(live_bus(&used), Some("xhci1.0".into()));
    }

    /// Apple's iOS devices, as usbmuxd's udev rule names them, and those alone are never reset:
    /// an iPhone, an iPad, an Apple TV; not a Mac's keyboard, nor another vendor's device with an
    /// iPhone's product ID.
    #[test]
    fn apple_ios_devices_are_never_reset() {
        for p in [0x1290, 0x12a8, 0x12ab, 0x12af, 0x1901, 0x1905, 0x8600] {
            assert!(never_reset(0x05ac, p), "{p:#x}");
        }
        for p in [0x128f, 0x12b0, 0x1900, 0x1906, 0x8601, 0x024f] {
            assert!(!never_reset(0x05ac, p), "{p:#x}");
        }
        assert!(!never_reset(0x1050, 0x12a8));
    }

    /// A device one of whose interfaces a program holds through usbfs, its driver in sysfs, is
    /// held; one bound to a kernel driver alone is not. Given to a VM that is not running, a held
    /// device is said in one line, naming usbmuxd for an iPhone where a usbmuxd runs, which is
    /// asked once and only for an iOS device; a running VM's own devices, which its QEMU holds
    /// through usbfs too, are said of none.
    #[cfg(unix)]
    #[test]
    fn a_device_another_program_holds_is_said_and_usbmuxd_by_name() {
        let s = Sysfs::new("held");
        s.device("1-2", "05ac:12a8", 5, &[("product", "iPhone")])
            .interface("1-2:5.0", "06/01/01")
            .interface("1-2:5.1", "ff/fe/02")
            .interface("1-2:5.2", "02/0d/00")
            .device("1-3", "1050:0407", 6, &[("product", "YubiKey")])
            .interface("1-3:1.0", "03/00/00")
            .device("1-4", "0403:6001", 7, &[("product", "FT232R")])
            .interface("1-4:1.0", "ff/ff/ff");
        let driver = |interface: &str, name: &str| {
            let d = s.0.join("drivers").join(name);
            std::fs::create_dir_all(&d).unwrap();
            std::os::unix::fs::symlink(&d, s.0.join(interface).join("driver")).unwrap();
        };
        driver("1-2:5.1", "usbfs");
        driver("1-2:5.2", "cdc_ncm");
        driver("1-3:1.0", "usbfs");
        driver("1-4:1.0", "ftdi_sio");
        let devices = read_devices(&s.0, || "");
        let ports: Vec<&str> = devices.iter().map(|d| d.port.as_str()).collect();
        assert_eq!(ports, ["1-2", "1-3", "1-4"]);
        let held: Vec<bool> = devices.iter().map(|d| d.held).collect();
        assert_eq!(held, [true, true, false]);

        let iphone = choice("05ac:12a8", None, "iPhone");
        let key = choice("1050:0407", None, "YubiKey");
        let ftdi = choice("0403:6001", None, "FT232R");
        let absent = choice("05ac:12ab", None, "iPad");
        let chosen = [&iphone, &key, &ftdi, &absent];
        let asked = std::cell::Cell::new(0);
        let lines = held_lines(&chosen, &devices, || {
            asked.set(asked.get() + 1);
            true
        });
        assert_eq!(
            lines,
            [
                "USB device iPhone (05ac:12a8) is held by this host's usbmuxd, which takes Apple's \
                 iOS devices: QEMU can't take it over, so the guest sees it but can't use it.",
                "USB device YubiKey (1050:0407) is held by another program on this host: QEMU \
                 can't take it over, so the guest sees it but can't use it.",
            ]
        );
        assert_eq!(asked.get(), 1);
        // No usbmuxd runs: the iPhone's holder is another program.
        let lines = held_lines(&[&iphone], &devices, || false);
        assert!(lines[0].contains("held by another program"), "{lines:?}");
        // No held iOS device: usbmuxd is not asked.
        asked.set(0);
        let lines = held_lines(&[&key, &ftdi], &devices, || {
            asked.set(asked.get() + 1);
            true
        });
        assert_eq!((lines.len(), asked.get()), (1, 0));
        // The VM runs: its QEMU holds them.
        assert!(kept_from_guest(&chosen, &devices, true).is_empty());
    }

    /// A process runs where a numbered directory of `/proc` names it in its `comm`.
    #[cfg(unix)]
    #[test]
    fn a_process_is_found_by_its_name_in_proc() {
        let s = Sysfs::new("proc");
        s.entry("1", &[("comm", "systemd")])
            .entry("self", &[("comm", "usbmuxd")])
            .entry("4242", &[("comm", "qemu-system-x86")]);
        assert!(!runs(&s.0, "usbmuxd"));
        assert!(runs(&s.0, "qemu-system-x86"));
        s.entry("977", &[("comm", "usbmuxd")]);
        assert!(runs(&s.0, "usbmuxd"));
        assert!(!runs(&s.0.join("none"), "usbmuxd"));
    }

    /// On a Windows host, a VM given one of Apple's iOS devices is told in one line that the
    /// guest can't use it, and why; no other device is.
    #[test]
    fn an_ios_device_is_said_not_to_work_on_windows() {
        assert_eq!(
            windows_ios_line(&choice("05ac:12a8", None, "iPhone")).as_deref(),
            Some(
                "USB device iPhone (05ac:12a8) won't work in the guest on a Windows host: macOS \
                 switches an iOS device to another USB configuration, which QEMU's libusb can't \
                 do on Windows."
            )
        );
        // One with no name is said by its IDs.
        let bare = windows_ios_line(&choice("05ac:1901", None, "")).unwrap();
        assert!(
            bare.starts_with("USB device 05ac:1901 won't work"),
            "{bare}"
        );
        for id in ["05ac:024f", "1050:0407", "05ac:12a"] {
            assert_eq!(windows_ios_line(&choice(id, None, "x")), None, "{id}");
        }
    }

    /// A host's VMs take its USB devices where it runs them on Linux: x86-64 VMs there and on
    /// Windows, as before, and arm64 VMs on arm64 Linux and on Linux on x86-64; not on a Mac.
    #[test]
    fn vms_take_usb_devices_on_linux_and_x86_64_ones_on_windows() {
        use crate::host::Arch;
        let on = |os, arch| available(Host { os, arch });
        assert_eq!(on(Os::Linux, Arch::X86_64), Ok(()));
        assert_eq!(on(Os::Linux, Arch::Aarch64), Ok(()));
        assert_eq!(on(Os::Windows, Arch::X86_64), Ok(()));
        assert_eq!(on(Os::Mac, Arch::Aarch64), Err(ONLY));
        assert_eq!(on(Os::Mac, Arch::X86_64), Err(crate::host::UNSUPPORTED));
    }

    /// Where QEMU's libusb, which lists the host's USB devices on Windows, can't be loaded, the
    /// listing says why, in reims-ctl's words for a missing QEMU and for a file missing beside
    /// it, and never that no device is plugged in; where it loads, the listing's own words stand.
    #[test]
    fn a_missing_qemu_or_libusb_is_said_and_not_that_no_device_is_plugged_in() {
        let env = crate::testenv::Env::new("usb-libusb");
        let none = crate::install::qemu_binary(Profile::Q35X86_64);
        let why = libusb_beside(&none, |_| Some(())).unwrap_err();
        assert!(why.starts_with("QEMU is not installed ("), "{why}");
        assert_eq!(why, format!("{:#}", none.as_ref().unwrap_err()));
        assert_eq!(none_listed(Some(why.clone())), why);
        env.set("REIMS_CTL_QEMU", env.root.join("qemu-system-x86_64.exe"));
        let qemu = crate::install::qemu_binary(Profile::Q35X86_64);
        let dll = env.root.join("libusb-1.0.dll");
        let script = crate::install::INSTALL_SCRIPT;
        assert_eq!(
            libusb_beside(&qemu, |_| Some(())).unwrap_err(),
            format!("{} is missing: reinstall with {script}", dll.display())
        );
        std::fs::write(&dll, b"").unwrap();
        assert_eq!(
            libusb_beside(&qemu, |_| None::<()>).unwrap_err(),
            format!("{} can't be loaded: reinstall with {script}", dll.display())
        );
        assert_eq!(libusb_beside(&qemu, |p| Some(p.to_path_buf())), Ok(dll));
        assert_eq!(
            none_listed(None),
            "No USB devices are plugged into this host, other than hubs."
        );
    }

    /// The rule `usb --help` shows and the fix names is the one scripts/install-ctl.sh writes,
    /// where it writes it.
    #[test]
    fn the_install_writes_the_udev_rule_reims_ctl_names() {
        let script = include_str!("../../../scripts/install-ctl.sh");
        assert!(script.contains(&format!("usb_rule='{UDEV_RULE}'\n")));
        assert!(script.contains(&format!("usb_rule_file={UDEV_RULE_FILE}\n")));
    }

    #[test]
    fn a_command_line_names_a_device_by_number_id_port_or_name() {
        let devices = [
            dev("1-3", "1050:0407", "Yubico YubiKey"),
            dev("1-4", "0403:6001", "FTDI FT232R"),
            dev("2-1.2", "0403:6001", "FTDI FT232R"),
        ];
        let r = rows(&[choice("0781:5567", None, "SanDisk Cruzer")], &devices);
        assert_eq!(find(&r, "1").unwrap(), 0);
        assert_eq!(find(&r, "4").unwrap(), 3);
        assert_eq!(find(&r, "1050:0407").unwrap(), 0);
        assert_eq!(find(&r, "2-1.2").unwrap(), 2);
        assert_eq!(find(&r, "yubikey").unwrap(), 0);
        assert_eq!(find(&r, "cruzer").unwrap(), 3);
        let e = format!("{:#}", find(&r, "0403:6001").unwrap_err());
        assert!(e.contains("several"), "{e}");
        assert!(find(&r, "5").is_err());
        assert!(find(&r, "webcam").is_err());
    }
}
