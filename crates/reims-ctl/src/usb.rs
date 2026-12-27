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
//!   Where QEMU ends with no word (a crash, a kill), nothing gives the device back, and Linux
//!   leaves it with no driver until it is plugged in again: reims-ctl has the host's drivers
//!   take it ([`let_go`]).
//! - A chosen device that is not plugged in when the VM starts joins the guest when it is: QEMU
//!   looks for the match of each `usb-host` device without one every 2 s
//!   (hw/usb/host-libusb.c, `usb_host_auto_check`). One unplugged leaves the guest, and comes
//!   back when it is plugged in again, in any port. QEMU takes no other device with its IDs for
//!   it: one with another serial number, or, without any, one that was plugged in already as it
//!   left. A suspend and a resume hand on what QEMU knows of that ([`LAST`]).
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
//! - On Linux, the install's udev rule keeps usbmuxd off an iOS device while a VM given it runs
//!   ([`UDEV_HOLD_RULE`]): reims-ctl marks the device by its serial number in the user's runtime
//!   directory while the VM runs ([`hold_ios`]), and the rule, as the device arrives, finds the
//!   mark and takes back what usbmuxd's own rule asked for it.
//! - QEMU opens the device's file, `/dev/bus/usb/BBB/DDD`, which only root may write unless a
//!   udev rule says otherwise: scripts/install-ctl.sh adds one ([`UDEV_RULE`]), which gives USB
//!   devices other than hubs to the kvm group and to the user at the host's screen.

use crate::disks::HostDisk;
use crate::host::{Host, Os, Profile};
#[cfg(not(windows))]
use crate::install::install_again;
#[cfg(not(windows))]
use crate::update::Source;
#[cfg(not(windows))]
use crate::vm::parse_usb_port;
use crate::vm::{UsbDevice, Vm};
use crate::words::Words;
use crate::{qmp, runtime};
use anyhow::{Context, Result, bail};
use serde_json::json;
use std::collections::BTreeMap;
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

/// The rule file's second line, which keeps a Linux host's usbmuxd off an Apple iOS device while
/// a VM given it runs. usbmuxd's own rule, `39-usbmuxd.rules`, which sorts before this file,
/// marks each such device `USBMUX_SUPPORTED` and asks systemd for usbmuxd.service
/// (`SYSTEMD_WANTS`); this line takes both back where a user's runtime directory, one of
/// `/run/user`'s, holds a marker named by the device's serial number ([`hold_ios`]). udev, as
/// root, puts the device's serial number in place of `$attr{serial}`, then, in place of the `*`,
/// the first entry of `/run/user` for which the whole path exists (systemd's udev-rules.c,
/// `TK_M_TEST` and `attr_subst_subdir`). A device with no serial number, and every remove event,
/// whose device has no attributes left to read, never matches (`ATTR{serial}=="?*"`): an empty
/// serial number would name the markers' directory itself. Measured on a Linux host, an arm64
/// guest given an iPhone: with a rule for its serial number that takes back both, usbmuxd never
/// started, and the guest drove the iPhone (docs/qemu.md, "arm64 guests: USB passthrough").
pub const UDEV_HOLD_RULE: &str = r#"SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ENV{USBMUX_SUPPORTED}=="1", ATTR{serial}=="?*", TEST=="/run/user/*/reims-ctl/usb-hold/$attr{serial}", ENV{SYSTEMD_WANTS}="", ENV{USBMUX_SUPPORTED}="""#;

/// Which of the install's two rules [`UDEV_RULE_FILE`]'s `text` lacks: both where it holds
/// neither, and [`UDEV_HOLD_RULE`] where an older install wrote it.
#[cfg(not(windows))]
fn rules_lacking(text: &str) -> Vec<&'static str> {
    let has = |rule: &str| text.lines().any(|l| l == rule);
    let mut rules = vec![UDEV_RULE, UDEV_HOLD_RULE];
    rules.retain(|r| !has(r));
    rules
}

/// The command that adds what [`UDEV_RULE_FILE`], which holds `text`, lacks of the install's rules
/// ([`rules_lacking`]) below what it holds, and applies them to the devices plugged in, as
/// scripts/install-ctl.sh does; None where it lacks none.
#[cfg(not(windows))]
fn rules_command(text: &str) -> Option<String> {
    let rules = rules_lacking(text);
    if rules.is_empty() {
        return None;
    }
    let mut lines: Vec<_> = rules.iter().map(|r| format!("'{r}'")).collect();
    // A last line that doesn't end would run on into the first rule.
    if !text.is_empty() && !text.ends_with('\n') {
        lines.insert(0, "''".into());
    }
    Some(format!(
        "printf '%s\\n' {} | sudo tee -a {UDEV_RULE_FILE} >/dev/null && sudo udevadm control \
         --reload && sudo udevadm trigger --subsystem-match=usb && sudo udevadm settle",
        lines.join(" ")
    ))
}

/// What [`UDEV_RULE_FILE`] holds on this host; nothing where it isn't there.
#[cfg(not(windows))]
fn rules_here() -> String {
    std::fs::read_to_string(UDEV_RULE_FILE).unwrap_or_default()
}

/// What adds the udev rules this host lacks, in a line, in the way this reims-ctl was installed:
/// the script, which a checkout alone has, or `reims-ctl usb`, which offers to run
/// [`rules_command`].
#[cfg(not(windows))]
fn add_rules(source: &Source) -> String {
    match source {
        Source::Checkout => install_again(source),
        _ => "run reims-ctl usb, which offers to add it".into(),
    }
}

/// `said`, which ends in [`add_rules`], as a whole sentence, or, where no script adds the rules,
/// with the command that does ([`rules_command`]) on a line of its own.
#[cfg(not(windows))]
fn with_command(said: String, source: &Source, text: &str) -> String {
    match rules_command(text) {
        Some(command) if !matches!(source, Source::Checkout) => {
            format!("{said}, or run this:\n  {command}")
        }
        _ => said,
    }
}

/// `said` as a sentence: with a stop, but where a command ends it, which a stop would change.
fn stopped(said: String) -> String {
    match said.contains('\n') {
        true => said,
        false => format!("{said}."),
    }
}

/// The command that adds the udev rules ([`rules_command`]) where one of `devices`, this host's,
/// needs one that is missing: a device this user can't open, but for one that holds a disk the
/// host uses, or an iOS device on a host whose usbmuxd takes those.
#[cfg(not(windows))]
pub fn rules_wanted(devices: &[HostDevice]) -> Option<String> {
    rules_for(devices, &rules_here(), usbmuxd_installed())
}

#[cfg(not(windows))]
fn rules_for(devices: &[HostDevice], text: &str, muxd: bool) -> Option<String> {
    let lacking = rules_lacking(text);
    let closed = |d: &HostDevice| !d.usable() && d.holds().is_none();
    let wanted = lacking.contains(&UDEV_RULE) && devices.iter().any(closed)
        || lacking.contains(&UDEV_HOLD_RULE)
            && muxd
            && devices.iter().any(|d| never_reset(d.vendor, d.product));
    wanted.then(|| rules_command(text)).flatten()
}

/// Where Linux lists the host's USB devices, and lsusb's names for them.
#[cfg(not(windows))]
const SYSFS: &str = "/sys/bus/usb/devices";
/// Linux's sysfs, where `block/<disk>` leads to the disk's device, below its bus's and, on USB,
/// its USB device's ([`disks_on`]).
#[cfg(not(windows))]
const SYS: &str = "/sys";
/// Where lsusb's `usb.ids` is, below the root, by distribution: Arch's and Fedora's hwdata, and
/// Debian's and Ubuntu's usb.ids package, to whose file their hwdata, where it is installed, links.
#[cfg(not(windows))]
const USB_IDS: [&str; 2] = ["usr/share/hwdata/usb.ids", "usr/share/misc/usb.ids"];
/// Linux's list of processes, each a directory named by its pid holding its name, `comm`.
#[cfg(not(windows))]
const PROC: &str = "/proc";
/// Where usbmuxd's udev rule is, by distribution: `/usr/lib` on Arch and Fedora, `/lib` on
/// Debian before its merge of `/usr`, `/etc` where it was put by hand.
#[cfg(not(windows))]
const USBMUXD_RULES: [&str; 3] = [
    "/usr/lib/udev/rules.d/39-usbmuxd.rules",
    "/lib/udev/rules.d/39-usbmuxd.rules",
    "/etc/udev/rules.d/39-usbmuxd.rules",
];
/// The users' runtime directories, `/run/user/<uid>`, which systemd-logind makes as a user logs
/// in and removes as their last session ends, and which [`UDEV_HOLD_RULE`] looks in.
#[cfg(not(windows))]
const RUN_USER: &str = "/run/user";
/// The markers' directory in the user's runtime directory, as [`UDEV_HOLD_RULE`] names it.
#[cfg(not(windows))]
const HOLD_DIR: &str = "reims-ctl/usb-hold";
/// How long a marker no running VM names is kept: a start in another reims-ctl writes its VM's
/// before its QEMU runs ([`hold_ios`]).
#[cfg(not(windows))]
const HOLD_YOUNG: Duration = Duration::from_secs(60);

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
    /// On Linux, its serial number, where it gives one.
    #[cfg(not(windows))]
    pub serial: Option<String>,
    /// On Windows, whether QEMU's libusb can open it, decided with the listing
    /// ([`windows::listing`]).
    #[cfg(windows)]
    pub openable: bool,
    /// The disk the host uses that it holds, where it holds one, as far as the listing asked: on
    /// Windows each does (usb/pnp.rs), elsewhere [`with_disks`].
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

    /// The disk the host uses that it holds, as the listing found it.
    pub fn holds(&self) -> Option<&HostDisk> {
        self.holds.as_ref()
    }

    /// Whether `u` names it.
    pub fn is(&self, u: &UsbDevice) -> bool {
        u.ids().is_ok_and(|ids| ids == (self.vendor, self.product))
            && u.port.as_ref().is_none_or(|p| *p == self.port)
    }
}

/// The program on the host that uses the camera `d`, where the host tells: on Linux, one that has
/// a video device of `d`'s open, by its name, and else "another program" where `d` sends
/// pictures. PipeWire keeps cameras open without using them, and isn't named. A program of
/// another user's isn't seen, nor a camera that sends pictures by bulk transfers. Windows is not
/// asked.
pub fn used_by(d: &HostDevice) -> Option<String> {
    #[cfg(windows)]
    {
        let _ = d;
        None
    }
    #[cfg(not(windows))]
    {
        used_by_in(Path::new(SYSFS), Path::new("/proc"), d)
    }
}

/// [`used_by`], from `sysfs` and `proc`.
#[cfg(not(windows))]
fn used_by_in(sysfs: &Path, proc: &Path, d: &HostDevice) -> Option<String> {
    let entries = |dir: &Path| std::fs::read_dir(dir).into_iter().flatten().flatten();
    let interface = format!("{}:", d.port);
    let mut sends = false;
    let mut nodes = Vec::new();
    for e in entries(sysfs) {
        if !e.file_name().to_string_lossy().starts_with(&interface) {
            continue;
        }
        let dir = e.path();
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap_or_default();
        // A camera of isochronous transfers sends pictures in an alternate setting other than 0.
        sends |= read("bInterfaceClass").trim() == "0e"
            && (read("bAlternateSetting").trim().parse::<u32>()).is_ok_and(|n| n != 0);
        let video = entries(&dir.join("video4linux"));
        nodes.extend(video.map(|n| Path::new("/dev").join(n.file_name())));
    }
    let opens = |process: &Path| {
        entries(&process.join("fd"))
            .filter_map(|f| std::fs::read_link(f.path()).ok())
            .any(|to| nodes.contains(&to))
    };
    let by_name = (!nodes.is_empty()).then(|| {
        entries(proc)
            .map(|e| e.path())
            .filter(|p| p.join("fd").is_dir() && opens(p))
            .filter_map(|p| std::fs::read_to_string(p.join("comm")).ok())
            .map(|name| name.trim().to_string())
            .find(|name| !matches!(name.as_str(), "pipewire" | "wireplumber"))
    });
    (by_name.flatten()).or_else(|| sends.then(|| "another program".into()))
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
    let again = crate::install::run_install_again();
    if !dll.is_file() {
        return Err(format!("{} is missing: {again}", dll.display()));
    }
    load(&dll).ok_or_else(|| format!("{} can't be loaded: {again}", dll.display()))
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
            IDS.get_or_init(|| usb_ids_below(Path::new("/")))
        })
    }
}

/// [`host_devices`], each with the disk the host uses that it holds: for a list a person gives a
/// VM one from, where a choice and a start read the host's disks themselves
/// ([`refuse_in_use_here`]).
pub fn with_disks() -> Vec<HostDevice> {
    #[cfg(windows)]
    {
        host_devices()
    }
    #[cfg(not(windows))]
    {
        let mut devices = host_devices();
        if devices.iter().any(|d| d.kinds.contains(&"storage")) {
            hold(&mut devices, Path::new(SYS), &crate::disks::host_disks());
        }
        devices
    }
}

/// Has each of `devices` say which of the host's `disks`, as `sys` leads to them, it holds that the
/// host uses.
#[cfg(not(windows))]
fn hold(devices: &mut [HostDevice], sys: &Path, disks: &[HostDisk]) {
    for d in devices {
        d.holds = in_use(d, sys, disks).cloned();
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
            serial: read("serial"),
            holds: None,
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

/// The text of the first of [`USB_IDS`] below `root` that can be read; empty where none can.
#[cfg(not(windows))]
fn usb_ids_below(root: &Path) -> String {
    let read = |f: &&str| std::fs::read(root.join(f)).ok();
    let ids = USB_IDS.iter().find_map(read).unwrap_or_default();
    String::from_utf8_lossy(&ids).into_owned()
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
    /// Whether `o`, a row of another read of the devices, is the same device's: the one at its
    /// port with its IDs, plugged in or, where the VM has it, since pulled out.
    pub fn same(&self, o: &Row) -> bool {
        match (&self.device, &o.device) {
            (Some(a), Some(b)) => a.port == b.port && a.id() == b.id(),
            (Some(d), None) => o.chosen.as_ref().is_some_and(|u| d.is(u)),
            (None, Some(d)) => self.chosen.as_ref().is_some_and(|u| d.is(u)),
            (None, None) => self.chosen == o.chosen,
        }
    }

    /// What tells it from every other row, in another read of the devices too; one that was given
    /// or taken back meanwhile is another.
    pub fn key(&self) -> String {
        let given = self.chosen.is_some();
        match &self.device {
            Some(d) => format!("{} {} {given}", d.port, d.id()),
            None => format!("{:?}", self.chosen),
        }
    }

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

/// Why the VM can't be given `row`'s device now: the host uses a disk on it, or the VM has the
/// `most` it takes, `has` of them. None where it can, and for one the VM has.
pub fn not_given(row: &Row, has: usize, most: usize) -> Option<Words> {
    let d = row.device.as_ref().filter(|_| row.chosen.is_none())?;
    if let Some(k) = d.holds() {
        return Some(Words::new(
            "In use by this host. Eject it first.",
            format!("The disk on it is {}.", k.uses.join(", ")),
        ));
    }
    (has >= most).then(|| {
        Words::new(
            format!("The VM has {has} already, as many as it takes."),
            "",
        )
    })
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
        serial: ios_serial(d),
    }
}

/// `d`'s serial number where it is one of Apple's iOS devices ([`UsbDevice::serial`]).
#[cfg(not(windows))]
fn ios_serial(d: &HostDevice) -> Option<String> {
    if never_reset(d.vendor, d.product) {
        d.serial.clone()
    } else {
        None
    }
}

/// None on Windows, which keeps no iOS device off another program (`windows_ios_line`).
#[cfg(windows)]
fn ios_serial(_: &HostDevice) -> Option<String> {
    None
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
                    serial: ios_serial(o),
                });
            }
        }
    }
    kept
}

/// What taking `row`'s device back from the running VM `name` asks first, where it is a drive the
/// guest may have mounted: to macOS it is the drive pulled out. None for any other device, and for
/// one the VM doesn't have or that isn't plugged in.
pub fn eject_first(name: &str, row: &Row) -> Option<String> {
    let d = row.device.as_ref().filter(|_| row.chosen.is_some())?;
    d.kinds.contains(&"storage").then(|| {
        format!(
            "To macOS in {name}, taking {} back now is pulling it out: what macOS has not written \
             to it yet is lost. Eject it in macOS first.",
            row.name()
        )
    })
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

/// The bus with a free port for a drive of files ([`crate::disc`]) on the running x86-64 VM of
/// QMP's `q`, where it has one.
pub fn free_bus(q: &mut qmp::Qmp) -> Result<Option<String>> {
    Ok(live_bus(&running_usb(q)?))
}

/// How many devices beside its keyboard and tablet, the host's and the drive of files
/// ([`crate::disc`]), each of a running x86-64 VM's xHCI controllers has, by index, as
/// its QEMU lists them over QMP: the controllers reims-ctl gave it (`xhci`, `xhciN`) and the
/// host's devices among its devices with ids, each by the bus it is on (`parent_bus`, whose path
/// ends in the bus's name).
fn running_usb(q: &mut qmp::Qmp) -> Result<Vec<usize>> {
    let index = |name: &str| match name.strip_prefix("xhci")? {
        "" => Some(0),
        n => n.parse::<usize>().ok().filter(|&i| i > 0),
    };
    let n = peripherals(q, "qemu-xhci")?
        .iter()
        .filter_map(|c| index(c.as_str()))
        .max()
        .map_or(0, |i| i + 1);
    let mut used = vec![0; n];
    for d in [given(q)?, peripherals(q, "usb-bot")?].concat() {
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

/// The devices of `kind` the VM of QMP's `q` has now, by their ids there.
fn peripherals(q: &mut qmp::Qmp, kind: &str) -> Result<Vec<String>> {
    let listed = q.execute("qom-list", Some(json!({ "path": "/machine/peripheral" })))?;
    let kind = format!("child<{kind}>");
    let of_kind = listed.as_array().into_iter().flatten();
    Ok(of_kind
        .filter(|e| e["type"] == kind.as_str())
        .filter_map(|e| e["name"].as_str().map(String::from))
        .collect())
}

/// The host's USB devices the VM of QMP's `q` has now, by their ids there.
pub(crate) fn given(q: &mut qmp::Qmp) -> Result<Vec<String>> {
    peripherals(q, "usb-host")
}

/// The file in a VM's directory that holds, from a suspend that takes its USB devices out to the
/// moment they are given back, what QEMU knew of each by its id: which of the host's devices it
/// was, and which others with its IDs are not it (vendor/qemu's `usb-host`, `last-device`). It
/// can hold a device's serial number, which no report, log or error line is to show.
pub(crate) const LAST: &str = ".reims-ctl-usb-last";

/// Takes every one of the host's USB devices out of the running VM `vm` of QMP's `q`, as a pull
/// of each does, for a suspend, whose state holds none of the host's hardware, until
/// [`put_back`].
pub fn take_out(vm: &Vm, q: &mut qmp::Qmp) -> Result<()> {
    let all = given(q)?;
    let mut last = BTreeMap::new();
    for id in &all {
        let at = json!({ "path": format!("/machine/peripheral/{id}"), "property": "last-device" });
        // A QEMU from before it had this says nothing.
        if let Ok(serde_json::Value::String(known)) = q.execute("qom-get", Some(at))
            && !known.is_empty()
        {
            last.insert(id.as_str(), known);
        }
    }
    // Where it can't be written, each is found by its IDs again, as at a start.
    let file = vm.dir.join(LAST);
    let _ = match last.is_empty() {
        true => std::fs::remove_file(&file),
        false => std::fs::write(&file, json!(last).to_string()),
    };
    take_out_these(q, &all)
}

/// [`take_out`] of those with the ids `ids` alone.
pub(crate) fn take_out_these(q: &mut qmp::Qmp, ids: &[String]) -> Result<()> {
    for id in ids {
        q.execute("device_del", Some(json!({ "id": id })))?;
    }
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while given(q)?.iter().any(|id| ids.contains(id)) {
        if std::time::Instant::now() > until {
            bail!("its USB devices were not taken out of it within 5 s");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}

/// Gives the running VM of QMP's `q` the USB devices of `vm`'s settings again, those a free port
/// is there for: the guest sees each plugged in, and gets the one [`take_out`] took and no other
/// with its IDs. One it has already stays, and one QEMU does not take is the guest's at the VM's
/// next boot.
pub fn put_back(vm: &Vm, q: &mut qmp::Qmp) {
    let webcam = crate::webcam::take(vm, Host::current());
    let file = vm.dir.join(LAST);
    let last: BTreeMap<String, String> = (std::fs::read(&file).ok())
        .and_then(|text| serde_json::from_slice(&text).ok())
        .unwrap_or_default();
    for u in vm.config.usb.iter().chain(&webcam) {
        let known = last.get(&qemu_id(u)).map(String::as_str);
        let _ = give_as(q, vm.config.profile, u, known);
    }
    let _ = std::fs::remove_file(&file);
}

/// Gives the running VM of QMP's `q` the device `u`, on an x86-64 VM on its first controller with a
/// free port, on an arm64 VM on the machine's own, which has room for every device the VM takes.
/// False where every port is taken.
pub(crate) fn give(q: &mut qmp::Qmp, profile: Profile, u: &UsbDevice) -> Result<bool> {
    give_as(q, profile, u, None)
}

/// [`give`], of the device that QEMU `last` knew it for ([`LAST`]), where it did.
fn give_as(q: &mut qmp::Qmp, profile: Profile, u: &UsbDevice, last: Option<&str>) -> Result<bool> {
    let bus = match profile {
        Profile::VmappleArm64 => controller_bus(profile, 0),
        Profile::Q35X86_64 => match live_bus(&running_usb(q)?) {
            Some(bus) => bus,
            None => return Ok(false),
        },
    };
    let device = device_add(u, &bus)?;
    if let Some(last) = last {
        let mut known = device.clone();
        known["last-device"] = json!(last);
        // A QEMU from before it had this refuses the device with it, and takes it without.
        if q.execute("device_add", Some(known)).is_ok() {
            return Ok(true);
        }
    }
    q.execute("device_add", Some(device))?;
    Ok(true)
}

/// Whether QEMU never resets the device with IDs `v` and `p`: neither at the guest's port resets
/// (`usb-host`'s `guest-reset=off`) nor as it lets go of it, at a `device_del`, an unplug or
/// QEMU's exit (`reset-on-close=off`, vendor/qemu's own). Apple's iOS devices, the IDs usbmuxd's
/// udev rule names (39-usbmuxd.rules: `5ac/12[9ab][0-9a-f]`, `5ac/190[1-5]`, `5ac/8600`; an
/// older usbmuxd's ends at `12af`). A reset makes an iPhone leave the bus and come back as a new device. macOS asks a new iPhone to
/// switch its USB mode (vendor request 0xc052), which re-enumerates it once. With the guest's
/// resets passed on as well it re-enumerated again at each, and after the second mode switch it
/// left the bus until it was plugged in again; after the reset QEMU made as a VM stopped, the
/// next VM's mode switch did the same. Without the guest's resets, it re-enumerated once at its
/// first boot, and across a guest restart, in which QEMU let go of nothing, the guest found it in
/// the mode it had set, asked no switch, and drove it; a VM stopped and started again unreset is
/// not measured (docs/qemu.md, "arm64 guests: USB passthrough"). Every other device keeps QEMU's
/// defaults, with which a USB stick and an audio device were measured.
pub fn never_reset(v: u16, p: u16) -> bool {
    v == 0x05ac && matches!(p, 0x1290..=0x12bf | 0x1901..=0x1905 | 0x8600)
}

/// A device's name and IDs as reims-ctl's lines say them: `iPhone (05ac:12a8)`, or its IDs alone
/// where it has no name.
pub(crate) fn shown(u: &UsbDevice) -> String {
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
/// a process of that name runs. Where `hold` too, that the install's [`UDEV_HOLD_RULE`] is on
/// the host, the line says to plug the device in again while the VM runs: usbmuxd's rule runs
/// `usbmuxd -x` as it leaves, which ends a usbmuxd that has no other device, and the rule then
/// keeps it off the device as it comes back. A usbmuxd that runs on for another device takes it
/// again.
#[cfg(not(windows))]
fn held_line(shown: &str, ios: bool, usbmuxd: bool, hold: bool) -> String {
    let who = if ios && usbmuxd {
        "this host's usbmuxd, which takes Apple's iOS devices"
    } else {
        "another program on this host"
    };
    let again = if ios && usbmuxd && hold {
        " Unplug it and plug it in again while the VM runs: usbmuxd then leaves it to the guest."
    } else {
        ""
    };
    format!(
        "USB device {shown} is held by {who}: QEMU can't take it over, so the guest sees it but \
         can't use it.{again}"
    )
}

/// The line that tells, of an iOS device of `chosen` on a Linux host whose usbmuxd takes such
/// devices (`muxd`), what the VM given it does to this host's own tools for it. With the install's
/// [`UDEV_HOLD_RULE`] in the rule file's `text`, the host's tools lose it while the VM runs, and
/// get it back only as it is plugged in again: its marker goes as the VM stops, but nothing tells
/// udev of the device again until it comes back; not said while another program holds it, which
/// [`held_line`] tells. Without the rule, usbmuxd takes the device and the guest can't use it,
/// until a reims-ctl installed from `source` has the rule added ([`add_rules`]).
#[cfg(not(windows))]
fn host_notes(
    chosen: &[&UsbDevice],
    devices: &[HostDevice],
    muxd: bool,
    source: &Source,
    text: &str,
) -> Vec<String> {
    if !muxd {
        return Vec::new();
    }
    let hold = !rules_lacking(text).contains(&UDEV_HOLD_RULE);
    let told = |u: &UsbDevice| !(hold && devices.iter().any(|d| d.is(u) && d.held));
    let line = |u: &UsbDevice| {
        let shown = shown(u);
        if hold {
            format!(
                "While the VM runs, this host's usbmuxd leaves USB device {shown} to the guest, \
                 so this host's own tools for it don't see it until you plug it in again after \
                 the VM stops."
            )
        } else {
            let said = format!(
                "This host's usbmuxd takes USB device {shown} as it's plugged in, and the guest \
                 then can't use it, as no udev rule keeps usbmuxd off it while the VM runs: {}",
                add_rules(source)
            );
            stopped(with_command(said, source, text))
        }
    };
    let mut out = Vec::new();
    for u in chosen.iter().filter(|u| is_ios(u) && told(u)) {
        out.push(line(u));
    }
    out
}

/// [`host_notes`] on this host: whether it has usbmuxd's rule, and the install's.
#[cfg(not(windows))]
fn host_notes_here(chosen: &[&UsbDevice], devices: &[HostDevice]) -> Vec<String> {
    if !chosen.iter().any(|u| is_ios(u)) {
        return Vec::new();
    }
    let source = crate::install::source();
    host_notes(chosen, devices, usbmuxd_installed(), &source, &rules_here())
}

/// Whether this host has usbmuxd's udev rule, which has it take each iOS device plugged in.
#[cfg(not(windows))]
fn usbmuxd_installed() -> bool {
    USBMUXD_RULES.iter().any(|f| Path::new(f).exists())
}

/// Whether `u` is one of Apple's iOS devices ([`never_reset`]).
fn is_ios(u: &UsbDevice) -> bool {
    u.ids().is_ok_and(|(v, p)| never_reset(v, p))
}

/// Whether `s` can name a marker: letters, digits and `-`, as the serial numbers of Apple's iOS
/// devices are. Any other, as one with a `/`, is left to usbmuxd.
#[cfg(not(windows))]
fn markable(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// The serial numbers of `chosen`'s iOS devices that can name a marker: each one's own, kept with
/// it, or, for one chosen before reims-ctl kept them, those of `devices`, the host's, it names.
#[cfg(not(windows))]
fn ios_serials(chosen: &[UsbDevice], devices: &[HostDevice]) -> Vec<String> {
    let mut out = Vec::new();
    for u in chosen.iter().filter(|u| is_ios(u)) {
        if let Some(s) = &u.serial {
            out.push(s.clone());
            continue;
        }
        for d in devices.iter().filter(|d| d.is(u)) {
            out.extend(d.serial.clone());
        }
    }
    out.retain(|s| markable(s));
    out
}

/// Keeps the user's markers ([`UDEV_HOLD_RULE`]) to the iOS devices of the VMs that run now and
/// of `running`, a VM about to run or one that runs with the devices it was just given: writes
/// those missing, and removes the rest: at once those of `ended`, the devices of a VM that
/// stopped or that a VM was just taken back, and the others once a minute old (`HOLD_YOUNG`). A
/// start marks its VM's devices before QEMU runs, a stop and a taking back remove theirs, and
/// every other run of reims-ctl removes those a VM left as it ended without one, as when its
/// guest shut down. A marker that stays, as after a crash, goes with the runtime directory at
/// reboot, or as the user's last session ends where systemd-logind keeps no lingering user's.
/// Where the user has no runtime directory, nothing is marked, and usbmuxd takes the device as
/// before.
pub fn hold_ios(running: Option<&Vm>, ended: &[UsbDevice]) {
    #[cfg(windows)]
    let _ = (running, ended);
    #[cfg(not(windows))]
    {
        let Some(dir) = hold_dir() else { return };
        let ios = |vm: &Vm| vm.config.usb.iter().any(is_ios);
        // Nothing to write or remove: a host given no iOS device.
        if !dir.exists() && !running.is_some_and(ios) {
            return;
        }
        let mut vms: Vec<Vm> = running.into_iter().cloned().collect();
        for e in crate::vm::Registry::load().unwrap_or_default().vms {
            let Ok(v) = Vm::load(&e.dir) else { continue };
            if running.is_none_or(|r| r.dir != v.dir) && runtime::running(&v) {
                vms.push(v);
            }
        }
        let now = std::time::SystemTime::now();
        hold_in(&dir, &vms, ended, host_devices, now);
    }
}

/// The user's markers' directory, where the user has a runtime directory; none in the tests,
/// which mark in their own ([`hold_in`]).
#[cfg(not(windows))]
fn hold_dir() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    let run = Path::new(RUN_USER).join(crate::os::uid().to_string());
    run.is_dir().then(|| run.join(HOLD_DIR))
}

/// [`hold_ios`]'s markers in `dir` for `vms`, those that run, and `ended`, at `now`. `devices`
/// lists the host's, only for a device chosen before reims-ctl kept serial numbers.
#[cfg(not(windows))]
fn hold_in(
    dir: &Path,
    vms: &[Vm],
    ended: &[UsbDevice],
    devices: impl FnOnce() -> Vec<HostDevice>,
    now: std::time::SystemTime,
) {
    let unkept = |u: &UsbDevice| is_ios(u) && u.serial.is_none();
    let chosen = vms.iter().flat_map(|v| &v.config.usb);
    let need = chosen.chain(ended).any(unkept);
    let devices = if need { devices() } else { Vec::new() };
    let wanted: Vec<String> = vms
        .iter()
        .flat_map(|v| ios_serials(&v.config.usb, &devices))
        .collect();
    let ended = ios_serials(ended, &devices);
    if !wanted.is_empty() {
        let _ = std::fs::create_dir_all(dir);
    }
    for w in &wanted {
        let f = dir.join(w);
        if !f.exists() {
            let _ = std::fs::File::create(f);
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name();
        let named = |list: &[String]| list.iter().any(|s| name == s.as_str());
        if named(&wanted) {
            continue;
        }
        let modified = e.metadata().and_then(|m| m.modified());
        let since = |t| now.duration_since(t).unwrap_or_default();
        let young = modified.map(since).is_ok_and(|a| a <= HOLD_YOUNG);
        if young && !named(&ended) {
            continue;
        }
        let _ = std::fs::remove_file(e.path());
    }
}

/// What a VM that ended owes the host's USB devices, `ended` those it had: the markers that keep
/// usbmuxd off them go ([`hold_ios`]), and the host's drivers take those its QEMU left with none
/// ([`give_back`]). With none named, that of every VM that ended with no reims-ctl watching.
pub fn let_go(ended: &[UsbDevice]) {
    hold_ios(None, ended);
    give_back();
}

/// Has the host's drivers take the USB devices of this user's VMs that no longer run, where
/// their QEMU ended without giving them back, as in a crash or a kill: on a Linux host, a device
/// whose interfaces all have no driver (`undriven`), and which no running VM has. Asked at each
/// run of reims-ctl and as a VM is seen to have ended, it finds nothing to do after a QEMU that
/// ended by itself. A device no driver of the host's wants stays as it is.
fn give_back() {
    #[cfg(not(windows))]
    {
        // The tests' VMs have none of the host's devices.
        if cfg!(test) {
            return;
        }
        let vms = crate::vm::Registry::load().unwrap_or_default().vms;
        let given = |vm: &Vm| !vm.config.usb.is_empty() || crate::webcam::last(vm).is_some();
        let (running, ended): (Vec<Vm>, Vec<Vm>) = (vms.iter())
            .filter_map(|e| Vm::load(&e.dir).ok())
            .filter(given)
            .partition(runtime::running);
        if ended.is_empty() {
            return;
        }
        let devices = host_devices();
        let usb = |vms: Vec<Vm>| {
            let of = |v: Vm| {
                // The camera its QEMU was given, which its guest may not use yet.
                let camera = crate::webcam::last(&v);
                v.config.usb.into_iter().chain(camera)
            };
            vms.into_iter().flat_map(of).collect::<Vec<_>>()
        };
        let (ended, running) = (usb(ended), usb(running));
        for (d, interfaces) in undriven(&ended, &running, &devices, Path::new(SYSFS)) {
            let Ok(file) = std::fs::OpenOptions::new().write(true).open(d.file()) else {
                continue;
            };
            for i in interfaces {
                probe_drivers(&file, i);
            }
        }
    }
}

/// The devices of `ended`, the USB devices of VMs that ended, that `running`'s VMs don't have and
/// whose interfaces, as `sysfs` lists them, all have no driver, usbfs among them, by which a
/// program holds one; each with its interfaces' numbers. QEMU takes every interface of a device
/// from its driver, so one that still has a driver was given back, or never taken.
#[cfg(not(windows))]
fn undriven<'a>(
    ended: &[UsbDevice],
    running: &[UsbDevice],
    devices: &'a [HostDevice],
    sysfs: &Path,
) -> Vec<(&'a HostDevice, Vec<i32>)> {
    let entries = std::fs::read_dir(sysfs).into_iter().flatten().flatten();
    let names: Vec<String> = entries
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    let mut out = Vec::new();
    for d in devices {
        if !ended.iter().any(|u| d.is(u)) || running.iter().any(|u| d.is(u)) {
            continue;
        }
        // PORT:CONFIGURATION.INTERFACE
        let prefix = format!("{}:", d.port);
        let of = || names.iter().filter(|n| n.starts_with(&prefix));
        if of().any(|n| sysfs.join(n).join("driver").exists()) {
            continue;
        }
        let mut interfaces: Vec<i32> = of()
            .filter_map(|n| n.rsplit_once('.')?.1.parse().ok())
            .collect();
        interfaces.sort();
        out.push((d, interfaces));
    }
    out
}

/// Has Linux look for a driver for the interface `number` of the USB device whose file is `file`,
/// as it does when the device is plugged in: usbfs's `USBDEVFS_CONNECT`, which is what libusb's
/// `libusb_attach_kernel_driver` asks. One that a driver took meanwhile, as a camera's second
/// interface goes with its first, is refused, which is as well.
#[cfg(not(windows))]
fn probe_drivers(file: &std::fs::File, number: i32) {
    use std::os::fd::AsRawFd;
    /// linux/usbdevice_fs.h's `struct usbdevfs_ioctl`.
    #[repr(C)]
    struct Ioctl {
        ifno: i32,
        ioctl_code: i32,
        data: *mut libc::c_void,
    }
    /// `_IOWR('U', 18, struct usbdevfs_ioctl)`, whose struct is 16 bytes on a 64-bit host.
    const USBDEVFS_IOCTL: u32 = 0xc010_5512;
    /// `_IO('U', 23)`
    const USBDEVFS_CONNECT: i32 = 0x5517;
    const _: () = assert!(size_of::<Ioctl>() == 16);
    let mut ask = Ioctl {
        ifno: number,
        ioctl_code: USBDEVFS_CONNECT,
        data: std::ptr::null_mut(),
    };
    // SAFETY: the request takes one `struct usbdevfs_ioctl`, which `ask` is and which outlives the
    // call; USBDEVFS_CONNECT reads no `data`.
    unsafe { libc::ioctl(file.as_raw_fd(), USBDEVFS_IOCTL as _, &mut ask) };
}

/// The line that says an Apple iOS device ([`never_reset`]) won't work in a guest on a Windows
/// host: macOS sets it to a configuration other than its first (5, read from an arm64 guest's
/// boot, docs/qemu.md), and QEMU's libusb sets none on Windows. Read from libusb's source: under
/// UsbDk its `set_configuration` does nothing, and it gives the first configuration as the active
/// one; under WinUSB and libusbK it refuses a SET_CONFIGURATION for any but the active one
/// (`LIBUSB_ERROR_NOT_SUPPORTED`). None for every other device.
#[cfg(any(windows, test))]
fn windows_ios_line(u: &UsbDevice) -> Option<String> {
    is_ios(u).then(|| {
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

/// The line that says that this host has no USB keyboard left while the VM runs, where one of
/// `new`, just given, is a keyboard and `given`, all the VM has, are all the keyboards among
/// `devices`, the host's. None while another stays, which a laptop's own does unseen where it is
/// no USB device.
fn last_keyboard(
    new: &[&UsbDevice],
    given: &[UsbDevice],
    devices: &[HostDevice],
) -> Option<String> {
    let boards = || devices.iter().filter(|d| d.kinds.contains(&"keyboard"));
    let u = new.iter().find(|u| boards().any(|d| d.is(u)))?;
    let all = boards().all(|d| given.iter().any(|g| d.is(g)));
    all.then(|| {
        format!(
            "{} is the last USB keyboard this host has: unless it has a built-in one, you can't \
             type on this host until macOS shuts down.",
            shown(u)
        )
    })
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
        held_lines(
            chosen,
            devices,
            || runs(Path::new(PROC), "usbmuxd"),
            || !rules_lacking(&rules_here()).contains(&UDEV_HOLD_RULE),
        )
    }
}

/// [`held_line`] of each of `chosen` that one of `devices` another program holds
/// (`HostDevice::held`), naming usbmuxd where it is one of Apple's iOS devices and `usbmuxd`, asked
/// once and only for such a device, says a usbmuxd runs, and saying to plug it in again where
/// `hold`, asked once and only then, says the host has the install's [`UDEV_HOLD_RULE`].
#[cfg(not(windows))]
fn held_lines(
    chosen: &[&UsbDevice],
    devices: &[HostDevice],
    usbmuxd: impl Fn() -> bool,
    hold: impl Fn() -> bool,
) -> Vec<String> {
    let mut asked = None;
    let mut held_by_rule = None;
    let mut out = Vec::new();
    for u in chosen {
        let Some(d) = devices.iter().find(|d| d.is(u) && d.held) else {
            continue;
        };
        let ios = never_reset(d.vendor, d.product);
        let muxd = ios && *asked.get_or_insert_with(&usbmuxd);
        let rule = muxd && *held_by_rule.get_or_insert_with(&hold);
        out.push(held_line(&shown(u), ios, muxd, rule));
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

/// Those of `now` that are not among `old`.
fn added<'a>(now: &'a [UsbDevice], old: &[UsbDevice]) -> Vec<&'a UsbDevice> {
    now.iter().filter(|u| !old.contains(u)).collect()
}

/// Gives the VM the USB devices `change` makes of those it has, in its settings as they are
/// now, and saves them; while it runs, detaches the devices it no longer has and attaches the
/// new ones at once. Returns the VM as saved, and what happened, a sentence a device.
pub fn apply(
    vm: &Vm,
    change: impl FnOnce(&[UsbDevice]) -> Vec<UsbDevice>,
) -> Result<(Vm, Vec<String>)> {
    let (now, old) = Vm::change(&vm.dir, |now| {
        let new = change(&now.config.usb);
        let old = std::mem::replace(&mut now.config.usb, new);
        refuse_in_use_here(&added(&now.config.usb, &old))?;
        Ok(old)
    })?;
    let name = now.name().to_string();
    if now.config.usb == old {
        return Ok((now, vec![format!("{name}: nothing changed")]));
    }
    let new = added(&now.config.usb, &old);
    let gone: Vec<&UsbDevice> = old.iter().filter(|u| !now.config.usb.contains(u)).collect();
    let label = |u: &UsbDevice| match u.name.as_str() {
        "" => u.id.clone(),
        n => n.to_string(),
    };
    let devices = host_devices();
    // Read before QEMU takes the new ones, whether the VM runs or not.
    let kept = kept_from_guest(&new, &devices, false);
    #[cfg(not(windows))]
    let kept = [kept, host_notes_here(&new, &devices)].concat();
    let kept: Vec<String> = (kept.into_iter())
        .chain(last_keyboard(&new, &now.config.usb, &devices))
        .collect();
    let running = runtime::running(&now);
    // Marked before QEMU takes the new ones, and the markers of those taken back removed.
    let taken_back: Vec<UsbDevice> = gone.iter().map(|u| (*u).clone()).collect();
    hold_ios(running.then_some(&now), &taken_back);
    if !running {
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
    let has = given(&mut q).unwrap_or_default();
    for u in new {
        let plugged = devices.iter().find(|d| d.is(u));
        // The guest's already, as its webcam followed by default.
        let as_webcam = plugged.map(|d| qemu_id(&crate::webcam::at_its_port(d)));
        if has.contains(&qemu_id(u)) || as_webcam.is_some_and(|id| has.contains(&id)) {
            said.push(format!("{name}: {} is the guest's", label(u)));
            continue;
        }
        let later = |e: &anyhow::Error| {
            format!(
                "{name}: {} is the guest's from its next start; attaching it now failed: {e:#}",
                label(u)
            )
        };
        match give(&mut q, now.config.profile, u) {
            Ok(false) => said.push(format!(
                "{name}: {} is the guest's from its next start: every USB port the VM has is \
                 taken until then",
                label(u)
            )),
            Ok(true) => said.push(match plugged {
                Some(d) if !d.usable() => {
                    format!("{name}: {} can't be the guest's: {}", label(u), unusable(d))
                }
                Some(_) => format!("{name}: {} is the guest's", label(u)),
                None => format!(
                    "{name}: {} isn't plugged in; the guest gets it when it is",
                    label(u)
                ),
            }),
            Err(e) => said.push(later(&e)),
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

/// The disk on `d` that the host uses (mounted, swap, part of another device), for which `d` can't
/// be the guest's; None where it uses none. QEMU takes
/// the device from the host's drivers (`libusb_detach_kernel_driver`), and a file system the
/// host has mounted on it would lose its disk mid-use, with what the host had not written yet.
#[cfg(not(windows))]
fn in_use<'a>(d: &HostDevice, sys: &Path, disks: &'a [HostDisk]) -> Option<&'a HostDisk> {
    disks_on(d, sys, disks)
        .into_iter()
        .find(|k| !k.uses.is_empty())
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
    refuse_listed(chosen, devices, |d| {
        in_use(d, sys, disks).map(|k| in_use_why(d, k))
    })
}

/// The guard on this host's USB devices and disks; none where `chosen` is empty. On Linux
/// `refuse_in_use`, from sysfs; on Windows, by the disk each device holds as the listing found
/// it ([`HostDevice::holds`], from Windows' device tree and volumes: `pnp`).
pub(crate) fn refuse_in_use_here(chosen: &[&UsbDevice]) -> Result<()> {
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
    let pinned = vm.config.webcam.pinned();
    let chosen: Vec<&UsbDevice> = vm.config.usb.iter().chain(pinned).collect();
    refuse_in_use_here(&chosen)
}

/// Why `d` can't be opened, and what lets QEMU open it, in a line ([`fix_in_a_line`]).
pub fn unusable(d: &HostDevice) -> String {
    closed(d, &fix_in_a_line())
}

/// Why `d` can't be opened, and the `fix` that lets QEMU open it.
fn closed(d: &HostDevice, fix: &str) -> String {
    #[cfg(windows)]
    {
        format!("{} ({}) can't be opened: {fix}", d.name, d.id())
    }
    #[cfg(not(windows))]
    {
        format!("you can't open {}: {fix}", d.file().display())
    }
}

/// What lets QEMU, as this user, open USB devices: UsbDk or WinUSB on Windows; on Linux, the udev
/// rule the install adds, with the command that adds it on a line of its own where no checkout's
/// script does, or the kvm group the rule gives them to.
pub fn fix() -> String {
    #[cfg(windows)]
    {
        fix_in_a_line()
    }
    #[cfg(not(windows))]
    {
        fix_with(&crate::install::source(), &rules_here())
    }
}

/// Why a VM can't have those of `devices` that this user can't open, and the [`fix`]; None where
/// they can open each, but for one that holds a disk the host uses, which the guard refuses
/// whatever its driver.
pub fn closed_note<'a>(devices: impl IntoIterator<Item = &'a HostDevice>) -> Option<String> {
    closed_with(devices, fix)
}

fn closed_with<'a>(
    devices: impl IntoIterator<Item = &'a HostDevice>,
    fix: impl FnOnce() -> String,
) -> Option<String> {
    let mut devices = devices.into_iter();
    (devices.any(|d| !d.usable() && d.holds().is_none()))
        .then(|| stopped(format!("A VM can't use what you can't open: {}", fix())))
}

/// What `reims-ctl usb` says below its list of `devices`, this host's: [`closed_note`], but where
/// the udev rule is missing, as it has just offered to add that.
pub fn below_list(devices: &[HostDevice]) -> Option<String> {
    #[cfg(windows)]
    {
        closed_note(devices)
    }
    #[cfg(not(windows))]
    {
        below_list_of(devices, &crate::install::source(), &rules_here())
    }
}

#[cfg(not(windows))]
fn below_list_of(devices: &[HostDevice], source: &Source, text: &str) -> Option<String> {
    match rules_lacking(text).contains(&UDEV_RULE) {
        true => None,
        false => closed_with(devices, || fix_with(source, text)),
    }
}

/// [`fix`] in a line, without the command, for a sentence that goes on.
pub fn fix_in_a_line() -> String {
    #[cfg(windows)]
    {
        "install UsbDk, or give the device the WinUSB driver with Zadig".into()
    }
    #[cfg(not(windows))]
    {
        fix_line(&crate::install::source(), &rules_here())
    }
}

/// [`fix`] on a Unix host whose rule file holds `text`, for a reims-ctl installed from `source`.
#[cfg(not(windows))]
pub(crate) fn fix_with(source: &Source, text: &str) -> String {
    let said = fix_line(source, text);
    match rules_lacking(text).contains(&UDEV_RULE) {
        true => with_command(said, source, text),
        false => said,
    }
}

/// [`fix_with`], in a line.
#[cfg(not(windows))]
fn fix_line(source: &Source, text: &str) -> String {
    if rules_lacking(text).contains(&UDEV_RULE) {
        let help = match source {
            Source::Checkout => " (reims-ctl usb --help shows it)",
            _ => "",
        };
        format!(
            "no udev rule gives you this host's USB devices{help}: {}",
            add_rules(source)
        )
    } else {
        "reims-ctl's udev rule gives USB devices to the kvm group and to whoever is at this host's \
         screen: add yourself to kvm (sudo usermod -aG kvm $USER) and log in again"
            .into()
    }
}

/// What keeps the VM's chosen USB devices from its guest, a sentence each: one not plugged in,
/// which joins when it is, one this user can't open, or one QEMU attaches that the guest still
/// can't use ([`kept_from_guest`]); and on Linux, what a VM given an iOS device does to the
/// host's own tools for it (`host_notes`).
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
                None => stopped(format!(
                    "USB device {name} can't be the guest's: {}",
                    closed(d, &fix())
                )),
            }),
            Some(_) => {}
        }
    }
    let chosen: Vec<&UsbDevice> = vm.config.usb.iter().collect();
    p.extend(kept_from_guest(&chosen, &devices, runtime::running(vm)));
    #[cfg(not(windows))]
    p.extend(host_notes_here(&chosen, &devices));
    p
}

/// The Bluetooth adapter among `chosen`, a VM's USB devices, as far as those plugged in, `devices`,
/// say what they are.
pub fn bluetooth_adapter(chosen: &[UsbDevice], devices: &[HostDevice]) -> Option<UsbDevice> {
    let adapter = |u: &&UsbDevice| {
        let is = |d: &HostDevice| d.is(u) && d.kinds.contains(&"Bluetooth");
        devices.iter().any(is)
    };
    chosen.iter().find(adapter).cloned()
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
    let at_port = |r: &Row| r.device.as_ref().is_some_and(|d| d.port == a);
    let of_name = |r: &Row| r.name().to_ascii_lowercase().contains(&low);
    let found = crate::disks::pick(rows, &[&at_port, &|r| r.id() == low, &of_name])
        .with_context(|| format!("{a:?} names several USB devices: give its number or its port"))?;
    found.with_context(|| format!("no USB device matches {a:?}: reims-ctl usb lists them"))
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
            serial: None,
            holds: None,
        };
        let mut devices = [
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

        // A list says so beside the device before it is given, and so of one too many; not of one
        // the VM has, which it can give back.
        hold(&mut devices, &sys, &disks);
        let why = |has: usize| -> Vec<Option<String>> {
            let rows = rows(std::slice::from_ref(&free), &devices[..3]);
            let why = |r| not_given(r, has, 4).map(|w| w.joined(" "));
            rows.iter().map(why).collect()
        };
        let used = "In use by this host. Eject it first. The disk on it is sdb1 mounted at \
                    /media/u/STICK.";
        assert_eq!(why(1), [Some(used.into()), None, None]);
        let full = "The VM has 4 already, as many as it takes.";
        assert_eq!(why(4), [Some(used.into()), None, Some(full.into())]);
        let absent = UsbDevice {
            id: "1234:5678".into(),
            port: None,
            name: String::new(),
            serial: None,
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
                ("serial", "0012345678"),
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
        assert_eq!(d[0].serial.as_deref(), Some("0012345678"));
        assert_eq!(d[1].serial, None);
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

    /// Each distribution's `usb.ids` is found: Debian 13's GNOME and KDE have no hwdata.
    #[cfg(not(windows))]
    #[test]
    fn usb_ids_are_found_on_each_distribution() {
        for file in ["usr/share/hwdata/usb.ids", "usr/share/misc/usb.ids"] {
            let env = crate::testenv::Env::new("usb-ids");
            assert_eq!(usb_ids_below(&env.root), "");
            let file = env.root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(&file, USB_IDS_TEXT).unwrap();
            assert_eq!(usb_ids_below(&env.root), USB_IDS_TEXT, "{}", file.display());
        }
    }

    #[test]
    fn a_chosen_bluetooth_adapter_is_named() {
        let mut adapter = dev("3-10", "8087:0032", "Intel Corp. AX210 Bluetooth");
        adapter.kinds = vec!["Bluetooth"];
        let mut stick = dev("3-2", "0951:1666", "Kingston DataTraveler");
        stick.kinds = vec!["storage"];
        let devices = [stick, adapter];
        let chosen = |at: usize| [choice_of(&devices[at], &devices)];
        let named = bluetooth_adapter(&chosen(1), &devices);
        assert_eq!(named, Some(chosen(1)[0].clone()));
        assert_eq!(bluetooth_adapter(&chosen(0), &devices), None);
        assert_eq!(bluetooth_adapter(&chosen(1), &devices[..1]), None);
        assert_eq!(bluetooth_adapter(&[], &devices), None);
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
            #[cfg(not(windows))]
            serial: None,
            #[cfg(windows)]
            openable: true,
            holds: None,
        }
    }

    fn choice(id: &str, port: Option<&str>, name: &str) -> UsbDevice {
        UsbDevice {
            id: id.into(),
            port: port.map(String::from),
            name: name.into(),
            serial: None,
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
        let dir = crate::testenv::SocketDir::new("usb-qom");
        let sock = dir.0.join("qmp.sock");
        let on = |dev: &str| match dev {
            "usb-1050-0407" | "usb-0403-6001" | "usb-046d-c52b" | "usb-05ac-12a8" => {
                "/machine/peripheral/xhci/xhci.0"
            }
            "usb-0e8d-7902" | "usb-1d6b-0104" => "/machine/peripheral/xhci1/xhci1.0",
            _ => "/machine/unattached/device[9]/usb-bus.0",
        };
        crate::testenv::fake_qmp(&sock, move |asked| {
            let ret = match asked["execute"].as_str().unwrap() {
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
                    let path = asked["arguments"]["path"].as_str().unwrap();
                    json!(on(path.rsplit('/').next().unwrap()))
                }
                _ => json!({}),
            };
            json!({ "return": ret })
        });
        let mut q = qmp::Qmp::connect(&sock, Duration::from_secs(5)).unwrap();
        let used = running_usb(&mut q).unwrap();
        assert_eq!(used, vec![4, 2]);
        assert_eq!(live_bus(&used), Some("xhci1.0".into()));
    }

    /// A suspend takes a VM's devices out with what QEMU knows each for, and whoever brings the
    /// VM back, another reims-ctl among them, gives QEMU each with that, once. A QEMU that
    /// doesn't know that is given the device without it.
    #[test]
    fn a_suspend_hands_on_which_device_a_vm_had() {
        let dir = crate::testenv::SocketDir::new("usb-last");
        let sock = dir.0.join("qmp.sock");
        let had = std::sync::Mutex::new(vec!["usb-1050-0407", "usb-0403-6001"]);
        let (tell, added) = std::sync::mpsc::channel();
        crate::testenv::fake_qmp(&sock, move |asked| {
            let a = &asked["arguments"];
            let mut had = had.lock().unwrap();
            let ret = match asked["execute"].as_str().unwrap() {
                "qom-list" => {
                    let child = |d: &&str| json!({ "name": d, "type": "child<usb-host>" });
                    let mut all: Vec<_> = had.iter().map(child).collect();
                    all.push(json!({ "name": "xhci", "type": "child<qemu-xhci>" }));
                    json!(all)
                }
                "qom-get" if a["property"] == "last-device" => {
                    match a["path"].as_str().unwrap().ends_with("usb-1050-0407") {
                        true => json!("in;3-2;3-4;=A;\"1"),
                        false => json!(""),
                    }
                }
                "device_del" => {
                    had.retain(|d| a["id"] != *d);
                    json!({})
                }
                "device_add" => {
                    let told = (a["id"].clone(), a["last-device"].clone());
                    tell.send(told).unwrap();
                    if a["last-device"] == "in;1-1;;=B" {
                        return json!({ "error": { "class": "GenericError",
                            "desc": "Property 'usb-host.last-device' not found" } });
                    }
                    json!({})
                }
                _ => json!({}),
            };
            json!({ "return": ret })
        });
        let mut vm = crate::qemu::tests::q35_vm();
        vm.dir = dir.0.clone();
        vm.config.usb = ["1050:0407", "0403:6001"]
            .map(|id| choice(id, None, ""))
            .into();
        let mut q = qmp::Qmp::connect(&sock, Duration::from_secs(5)).unwrap();
        take_out(&vm, &mut q).unwrap();
        assert!(given(&mut q).unwrap().is_empty());
        put_back(&vm, &mut q);
        let none = serde_json::Value::Null;
        let known = (json!("usb-1050-0407"), json!("in;3-2;3-4;=A;\"1"));
        assert_eq!(added.try_recv().unwrap(), known);
        let unknown = (json!("usb-0403-6001"), none.clone());
        assert_eq!(added.try_recv().unwrap(), unknown);
        put_back(&vm, &mut q);
        let without = (json!("usb-1050-0407"), none);
        assert_eq!(added.try_recv().unwrap(), without);
        added.try_recv().unwrap();
        let refused = json!({ "usb-1050-0407": "in;1-1;;=B" });
        std::fs::write(vm.dir.join(LAST), refused.to_string()).unwrap();
        put_back(&vm, &mut q);
        let with = (json!("usb-1050-0407"), json!("in;1-1;;=B"));
        assert_eq!(added.try_recv().unwrap(), with);
        assert_eq!(added.try_recv().unwrap(), without);
    }

    /// Apple's iOS devices, as usbmuxd's udev rule names them, and those alone are never reset:
    /// an iPhone, an iPad, an Apple TV; not a Mac's keyboard, nor another vendor's device with an
    /// iPhone's product ID.
    #[test]
    fn apple_ios_devices_are_never_reset() {
        for p in [
            0x1290, 0x12a8, 0x12ab, 0x12b0, 0x12bf, 0x1901, 0x1905, 0x8600,
        ] {
            assert!(never_reset(0x05ac, p), "{p:#x}");
        }
        for p in [0x128f, 0x12c0, 0x1900, 0x1906, 0x8601, 0x024f] {
            assert!(!never_reset(0x05ac, p), "{p:#x}");
        }
        assert!(!never_reset(0x1050, 0x12a8));
    }

    /// A drive a VM has is ejected in macOS before it is taken back; another device, or a drive the
    /// VM doesn't have, is taken or given with no question.
    #[cfg(unix)]
    #[test]
    fn a_drive_is_ejected_in_macos_before_it_is_taken_back() {
        let s = Sysfs::new("eject");
        s.device("1-1", "0781:5583", 5, &[("product", "Ultra Fit")])
            .interface("1-1:1.0", "08/06/50")
            .device("1-2", "1050:0407", 6, &[("product", "YubiKey")])
            .interface("1-2:1.0", "0b/00/00");
        let devices = read_devices(&s.0, || "");
        let given = [
            choice("0781:5583", None, "Ultra Fit"),
            choice("1050:0407", None, "YubiKey"),
        ];
        let had = rows(&given, &devices);
        let said = eject_first("mac", &had[0]).unwrap();
        assert!(
            said.contains("taking Ultra Fit back now is pulling it out")
                && said.contains("Eject it in macOS first."),
            "{said}"
        );
        assert_eq!(eject_first("mac", &had[1]), None);
        assert_eq!(eject_first("mac", &rows(&[], &devices)[0]), None);
        assert_eq!(eject_first("mac", &rows(&given, &[])[0]), None);
    }

    /// Giving a VM the host's last USB keyboard says so, with the way back; not while another
    /// stays, nor for a device that is no keyboard.
    #[cfg(unix)]
    #[test]
    fn the_hosts_last_keyboard_is_given_with_a_word() {
        let s = Sysfs::new("keyboard");
        s.device("1-1", "046d:c31c", 5, &[])
            .interface("1-1:1.0", "03/01/01")
            .device("1-2", "046d:c52b", 6, &[])
            .interface("1-2:1.0", "03/01/01")
            .device("1-3", "0781:5583", 7, &[])
            .interface("1-3:1.0", "08/06/50");
        let devices = read_devices(&s.0, || "");
        let k120 = choice("046d:c31c", None, "K120");
        let unifying = choice("046d:c52b", None, "Unifying");
        let stick = choice("0781:5583", None, "Stick");
        let one = std::slice::from_ref(&k120);
        assert_eq!(last_keyboard(&[&k120], one, &devices), None);
        let both = [k120.clone(), unifying.clone(), stick.clone()];
        let said = last_keyboard(&[&unifying], &both, &devices).unwrap();
        assert!(
            said.starts_with("Unifying (046d:c52b) is the last USB keyboard this host has: ")
                && said.ends_with("type on this host until macOS shuts down."),
            "{said}"
        );
        assert_eq!(last_keyboard(&[&stick], &both, &devices), None);
    }

    /// The host's drivers are asked for the devices of a VM that ended whose interfaces have none
    /// left, each interface by its number: not one that still has a driver on any of them, or that
    /// a program holds through usbfs, nor one a running VM has, nor one no VM was given.
    #[cfg(unix)]
    #[test]
    fn a_dead_vms_devices_get_their_drivers_back() {
        let s = Sysfs::new("back");
        s.device("1-1", "046d:c31c", 5, &[])
            .interface("1-1:1.0", "03/01/01")
            .interface("1-1:1.1", "03/00/00")
            .interface("1-1:1.10", "ff/00/00")
            .device("1-1.1", "0781:5583", 6, &[])
            .interface("1-1.1:1.0", "08/06/50")
            .device("1-2", "0c45:6366", 7, &[])
            .interface("1-2:1.0", "0e/01/00")
            .interface("1-2:1.1", "0e/02/00")
            .device("1-3", "1050:0407", 8, &[])
            .interface("1-3:1.0", "03/00/00")
            .device("1-4", "0403:6001", 9, &[])
            .interface("1-4:1.0", "ff/ff/ff")
            .device("1-5", "0bda:8153", 10, &[])
            .interface("1-5:1.0", "02/06/00");
        let driver = |interface: &str, name: &str| {
            let d = s.0.join("drivers").join(name);
            std::fs::create_dir_all(&d).unwrap();
            std::os::unix::fs::symlink(&d, s.0.join(interface).join("driver")).unwrap();
        };
        driver("1-2:1.1", "uvcvideo");
        driver("1-3:1.0", "usbfs");
        let devices = read_devices(&s.0, || "");
        let ended = [
            choice("046d:c31c", None, "Keyboard"),
            choice("0781:5583", None, "Stick"),
            choice("0c45:6366", None, "Camera"),
            choice("1050:0407", None, "YubiKey"),
            choice("0403:6001", None, "FT232R"),
            choice("05ac:12ab", None, "iPad"),
        ];
        let running = [choice("0403:6001", Some("1-4"), "FT232R")];
        let left: Vec<(&str, Vec<i32>)> = undriven(&ended, &running, &devices, &s.0)
            .into_iter()
            .map(|(d, i)| (d.port.as_str(), i))
            .collect();
        assert_eq!(left, [("1-1", vec![0, 1, 10]), ("1-1.1", vec![0])]);
    }

    /// A camera is used by the program that has a video device of its open, but for PipeWire, and
    /// by one that isn't named where it sends pictures. A program that has another camera open
    /// doesn't use it.
    #[cfg(unix)]
    #[test]
    fn a_camera_is_used_by_the_program_that_has_it_open() {
        let s = Sysfs::new("used");
        s.device("1-4", "5986:1193", 3, &[("product", "FHD Camera")])
            .interface("1-4:1.0", "0e/01/00")
            .interface("1-4:1.1", "0e/02/00");
        std::fs::create_dir_all(s.0.join("1-4:1.0/video4linux/video2")).unwrap();
        let d = &read_devices(&s.0, || "")[0];
        let proc = Sysfs::new("used-proc");
        let opens = |pid: &str, name: &str, node: &str| {
            let fd = proc.0.join(pid).join("fd");
            std::fs::create_dir_all(&fd).unwrap();
            std::fs::write(proc.0.join(pid).join("comm"), format!("{name}\n")).unwrap();
            std::os::unix::fs::symlink(node, fd.join("7")).unwrap();
        };
        let used = || used_by_in(&s.0, &proc.0, d);
        assert_eq!(used(), None);
        opens("100", "wireplumber", "/dev/video2");
        opens("101", "firefox", "/dev/video0");
        assert_eq!(used(), None);
        std::fs::write(s.0.join("1-4:1.1/bAlternateSetting"), " 7\n").unwrap();
        assert_eq!(used().as_deref(), Some("another program"));
        opens("102", "zoom", "/dev/video2");
        assert_eq!(used().as_deref(), Some("zoom"));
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
        let ruled = std::cell::Cell::new(0);
        let hold = |answer: bool| {
            let ruled = &ruled;
            move || {
                ruled.set(ruled.get() + 1);
                answer
            }
        };
        let lines = held_lines(
            &chosen,
            &devices,
            || {
                asked.set(asked.get() + 1);
                true
            },
            hold(false),
        );
        assert_eq!(
            lines,
            [
                "USB device iPhone (05ac:12a8) is held by this host's usbmuxd, which takes Apple's \
                 iOS devices: QEMU can't take it over, so the guest sees it but can't use it.",
                "USB device YubiKey (1050:0407) is held by another program on this host: QEMU \
                 can't take it over, so the guest sees it but can't use it.",
            ]
        );
        assert_eq!((asked.get(), ruled.get()), (1, 1));
        // With the install's line, the iPhone's says to plug it in again.
        let lines = held_lines(&[&iphone], &devices, || true, hold(true));
        assert_eq!(
            lines,
            [
                "USB device iPhone (05ac:12a8) is held by this host's usbmuxd, which takes Apple's \
                 iOS devices: QEMU can't take it over, so the guest sees it but can't use it. \
                 Unplug it and plug it in again while the VM runs: usbmuxd then leaves it to the \
                 guest."
            ]
        );
        // No usbmuxd runs: the iPhone's holder is another program, and the rule is not asked.
        ruled.set(0);
        let lines = held_lines(&[&iphone], &devices, || false, hold(true));
        assert!(lines[0].contains("held by another program"), "{lines:?}");
        assert!(!lines[0].contains("plug it in again"), "{lines:?}");
        assert_eq!(ruled.get(), 0);
        // No held iOS device: usbmuxd is not asked.
        asked.set(0);
        let lines = held_lines(
            &[&key, &ftdi],
            &devices,
            || {
                asked.set(asked.get() + 1);
                true
            },
            hold(true),
        );
        assert_eq!((lines.len(), asked.get(), ruled.get()), (1, 0, 0));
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
        let again = crate::install::run_install_again();
        assert_eq!(
            libusb_beside(&qemu, |_| Some(())).unwrap_err(),
            format!("{} is missing: {again}", dll.display())
        );
        std::fs::write(&dll, b"").unwrap();
        assert_eq!(
            libusb_beside(&qemu, |_| None::<()>).unwrap_err(),
            format!("{} can't be loaded: {again}", dll.display())
        );
        assert_eq!(libusb_beside(&qemu, |p| Some(p.to_path_buf())), Ok(dll));
        assert_eq!(
            none_listed(None),
            "No USB devices are plugged into this host, other than hubs."
        );
    }

    /// The rule `usb --help` shows and the fix names is the one scripts/install-ctl.sh writes,
    /// where it writes it, with the line that keeps usbmuxd off an iOS device; and the markers'
    /// directory its `--remove-usb-rule` removes is the one that line looks in.
    #[test]
    fn the_install_writes_the_udev_rule_reims_ctl_names() {
        let script = include_str!("../../../scripts/install-ctl.sh");
        assert!(script.contains(&format!("usb_rule='{UDEV_RULE}'\n")));
        assert!(script.contains(&format!("usb_hold_rule='{UDEV_HOLD_RULE}'\n")));
        assert!(script.contains(&format!("usb_rule_file={UDEV_RULE_FILE}\n")));
        #[cfg(not(windows))]
        {
            let test = format!("TEST==\"{RUN_USER}/*/{HOLD_DIR}/$attr{{serial}}\"");
            assert!(UDEV_HOLD_RULE.contains(&test), "{UDEV_HOLD_RULE}");
            let hold_dir = format!("hold_dir=\"{RUN_USER}/$(id -u)/{HOLD_DIR}\"\n");
            assert!(script.contains(&hold_dir), "{hold_dir}");
        }
    }

    /// `--remove-usb-rule` removes the rule file only where it holds an install's lines alone, an
    /// older install's or this one's: one the user added lines to stays as it is.
    /// scripts/install-ctl.sh's `usb_rule_foreign`, which tells them, run by bash with the
    /// script's own rule lines.
    #[cfg(unix)]
    #[test]
    fn the_rule_file_is_removed_only_where_it_holds_an_installs_lines_alone() {
        let script = include_str!("../../../scripts/install-ctl.sh");
        let defined = script_part(script, "usb_rule_file=", "}");
        assert!(defined.contains("usb_rule_foreign() {"), "{defined}");
        let s = Sysfs::new("rule-file");
        let file = s.0.join("70-reims-ctl-usb.rules");
        let header = "# reims-ctl: USB devices for VMs (reims-ctl usb --help)";
        let foreign = |lines: &[&str]| {
            std::fs::write(&file, lines.join("\n") + "\n").unwrap();
            let out = std::process::Command::new("bash")
                .arg("-c")
                .arg(format!("{defined}\nusb_rule_foreign \"$1\""))
                .arg("bash")
                .arg(&file)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        assert_eq!(foreign(&[header, UDEV_RULE, UDEV_HOLD_RULE]), "");
        assert_eq!(foreign(&[header, UDEV_RULE]), "");
        let mine = r#"KERNEL=="udmabuf", GROUP="kvm", MODE="0660""#;
        let edited = foreign(&[header, UDEV_RULE, mine, UDEV_HOLD_RULE]);
        assert_eq!(edited, format!("{mine}\n"));
    }

    /// The text of scripts/install-ctl.sh from `from` to the end of the first line after it that
    /// is `to` alone.
    #[cfg(unix)]
    fn script_part<'a>(script: &'a str, from: &str, to: &str) -> &'a str {
        let start = script.find(from).unwrap();
        let end = script[start..].find(&format!("\n{to}\n")).unwrap();
        &script[start..start + end + 1 + to.len()]
    }

    /// `--remove-usb-rule` as scripts/install-ctl.sh runs it: its option parsing, its helpers, its
    /// rule lines and its step, run by bash as the script runs them (`set -euo pipefail`), with
    /// `sudo` and `id` standing in and no terminal. Off Linux, on macOS and in Windows' MSYS2, it
    /// says there is nothing to remove and exits 0, running nothing after it, `--yes` or not. On
    /// Linux it removes an install's rule file through sudo only with `--yes` (or a yes at a
    /// terminal), and then reloads udev's rules and applies them to the USB devices plugged in, as
    /// the install's trigger applied the rule; where the reload fails it triggers nothing and says
    /// so. It keeps a file the user added lines to, naming them and exiting 1, and says where there
    /// is none.
    #[cfg(unix)]
    #[test]
    fn remove_usb_rule_removes_an_installs_rule_file_on_linux_alone() {
        let script = include_str!("../../../scripts/install-ctl.sh");
        let parts = [
            "set -euo pipefail",
            script_part(script, "YES=0 UPDATE=0", "done"),
            "echo \"parsed: $REMOVE_USB_RULE $YES $UPDATE $SKIP_QEMU\"",
            "bold= red= yellow= green= off=",
            script_part(script, "say() {", "}"),
            script_part(script, "ask() {", "}"),
            script_part(script, "usb_rule_file=", "}"),
            "usb_rule_file=$RULE_FILE",
            "sudo() { echo \"sudo $*\"; [[ \"$*\" != \"$SUDO_FAILS\" ]]; }",
            "id() { echo test; }",
            "OS=$TEST_OS",
            script_part(script, "if [[ $REMOVE_USB_RULE == 1 ]]", "fi"),
            "echo ran-on-after-the-step",
        ];
        let s = Sysfs::new("remove-rule");
        let file = s.0.join("70-reims-ctl-usb.rules");
        let run_failing = |os: &str, args: &[&str], fails: &str| {
            let out = std::process::Command::new("bash")
                .arg("-c")
                .arg(parts.join("\n"))
                .arg("bash")
                .args(args)
                .env("RULE_FILE", &file)
                .env("TEST_OS", os)
                .env("SUDO_FAILS", fails)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            (out.status.code(), format!("{stdout}{stderr}"))
        };
        let run = |os: &str, args: &[&str]| run_failing(os, args, "");
        let header = "# reims-ctl: USB devices for VMs (reims-ctl usb --help)";
        let installed = format!("{header}\n{UDEV_RULE}\n{UDEV_HOLD_RULE}\n");
        std::fs::write(&file, &installed).unwrap();
        let off = "==> There's no udev rule to remove: an install writes one on Linux alone\n";
        let asks: [&[&str]; 2] = [&["--remove-usb-rule"], &["--remove-usb-rule", "--yes"]];
        for os in ["Darwin", "MINGW64_NT-10.0-26100"] {
            for args in asks {
                let (code, text) = run(os, args);
                assert_eq!(code, Some(0), "{text}");
                let parsed = format!("parsed: 1 {} 0 0\n", args.len() - 1);
                assert_eq!(text, parsed + off);
            }
        }
        assert_eq!(std::fs::read_to_string(&file).unwrap(), installed);
        // Not asked to remove it: kept.
        let (code, text) = run("Linux", &["--remove-usb-rule"]);
        assert_eq!(code, Some(0), "{text}");
        assert!(text.contains("==> Kept "), "{text}");
        assert!(!text.contains("sudo"), "{text}");
        // Asked to.
        let (code, text) = run("Linux", &["--remove-usb-rule", "--yes"]);
        assert_eq!(code, Some(0), "{text}");
        let shown = file.display();
        let removed = format!(
            "sudo rm -f -- {shown}\nsudo udevadm control --reload\n\
             sudo udevadm trigger --subsystem-match=usb --action=change\n==> Removed {shown}\n"
        );
        assert!(text.contains(&removed), "{text}");
        assert!(!text.contains("ran-on-after-the-step"), "{text}");
        // udev's rules not reloaded: nothing triggered, and said.
        let reload = "udevadm control --reload";
        let (code, text) = run_failing("Linux", &["--remove-usb-rule", "--yes"], reload);
        assert_eq!(code, Some(0), "{text}");
        let reloaded = format!("sudo rm -f -- {shown}\nsudo {reload}\n");
        assert!(text.contains(&reloaded), "{text}");
        assert!(!text.contains("udevadm trigger"), "{text}");
        assert!(
            text.contains("udev did not apply its rules again"),
            "{text}"
        );
        // A line of the user's in it.
        let mine = r#"KERNEL=="udmabuf", GROUP="kvm", MODE="0660""#;
        std::fs::write(&file, format!("{installed}{mine}\n")).unwrap();
        let (code, text) = run("Linux", &["--remove-usb-rule", "--yes"]);
        assert_eq!(code, Some(1), "{text}");
        assert!(text.contains(mine), "{text}");
        assert!(!text.contains("sudo"), "{text}");
        // None there.
        std::fs::remove_file(&file).unwrap();
        let (code, text) = run("Linux", &["--remove-usb-rule"]);
        assert_eq!(code, Some(0), "{text}");
        let none = format!("==> There's no {shown} to remove\n");
        assert!(text.ends_with(&none), "{text}");
    }

    /// The line that keeps usbmuxd off a device, read as udev reads it (`rule_matches`): it
    /// matches a device usbmuxd's rule marked (`USBMUX_SUPPORTED`) whose serial number names a
    /// marker in any user's runtime directory, and takes back what usbmuxd's rule set. It matches
    /// nothing else: not a device with no serial number or an empty one, which would name the
    /// markers' directory itself, nor a remove event, whose device has no attributes left to
    /// read, nor an interface, nor a device no marker names or usbmuxd's rule did not mark.
    #[cfg(unix)]
    #[test]
    fn the_hold_rule_matches_a_marked_ios_device_and_nothing_else() {
        let run = Sysfs::new("hold-rule");
        // User 1001's runtime directory holds no markers, and user 1000's one.
        std::fs::create_dir_all(run.0.join("1001")).unwrap();
        let markers = run.0.join("1000").join(HOLD_DIR);
        std::fs::create_dir_all(&markers).unwrap();
        let serial = "00008030-0011223344556677";
        std::fs::write(markers.join(serial), "").unwrap();
        let set: Vec<&str> = UDEV_HOLD_RULE
            .split(", ")
            .filter(|t| !t.contains("=="))
            .collect();
        let takes_back = [r#"ENV{SYSTEMD_WANTS}="""#, r#"ENV{USBMUX_SUPPORTED}="""#];
        assert_eq!(set, takes_back);
        let marked = [("DEVTYPE", "usb_device"), ("USBMUX_SUPPORTED", "1")];
        let phone = [("idVendor", "05ac"), ("serial", serial)];
        let matches = |env: &[(&str, &str)], attrs: Option<&[(&str, &str)]>| {
            rule_matches(UDEV_HOLD_RULE, env, attrs, &run.0)
        };
        assert!(matches(&marked, Some(&phone)));
        // Not marked by usbmuxd's rule, or an interface.
        assert!(!matches(&[("DEVTYPE", "usb_device")], Some(&phone)));
        let interface = [("DEVTYPE", "usb_interface"), ("USBMUX_SUPPORTED", "1")];
        assert!(!matches(&interface, Some(&phone)));
        // No marker names it.
        assert!(!matches(&marked, Some(&[("serial", "00008030-AAAA")])));
        // No serial number, or an empty one: TEST alone would find the markers' directory.
        assert!(test_path(&format!("{RUN_USER}/*/{HOLD_DIR}/"), &run.0));
        assert!(!matches(&marked, Some(&[("idVendor", "05ac")])));
        assert!(!matches(&marked, Some(&[("serial", "")])));
        // A remove event.
        assert!(!matches(&marked, None));
        // Its marker gone.
        std::fs::remove_file(markers.join(serial)).unwrap();
        assert!(!matches(&marked, Some(&phone)));
    }

    /// Whether `rule`'s match keys match an event's device, read as udev reads them: `env`, its
    /// properties, and `attrs`, its sysfs attributes, none on a remove event, whose device is
    /// gone; an attribute or property it lacks reads as empty, and `?*` matches any but an empty
    /// value. `run_user` stands for `/run/user` ([`test_path`]). A key this reader does not know
    /// fails the test.
    #[cfg(unix)]
    fn rule_matches(
        rule: &str,
        env: &[(&str, &str)],
        attrs: Option<&[(&str, &str)]>,
        run_user: &Path,
    ) -> bool {
        let read = |list: Option<&[(&str, &str)]>, key: &str| {
            let found = list.unwrap_or_default().iter().find(|(k, _)| *k == key);
            found.map_or("", |(_, v)| *v).to_string()
        };
        let is = |pattern: &str, value: &str| match pattern {
            "?*" => !value.is_empty(),
            p => {
                let plain = !p.contains(['*', '?', '[']);
                assert!(plain, "this reader takes no pattern {p}");
                p == value
            }
        };
        for token in rule.split(", ") {
            // Assignments, which match nothing.
            let Some((key, value)) = token.split_once("==") else {
                continue;
            };
            let value = value.trim_matches('"');
            let braced = |prefix: &str| key.strip_prefix(prefix)?.strip_suffix('}');
            let ok = if key == "SUBSYSTEM" {
                // Every device's event this reader sees is a USB one.
                value == "usb"
            } else if key == "TEST" {
                let serial = read(attrs, "serial");
                test_path(&value.replace("$attr{serial}", &serial), run_user)
            } else if let Some(k) = braced("ENV{") {
                is(value, &read(Some(env), k))
            } else if let Some(k) = braced("ATTR{") {
                is(value, &read(attrs, k))
            } else {
                panic!("this reader does not know {key}");
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// Whether TEST's `path`, its substitutions made, exists as udev finds it, with `run_user`
    /// in place of `/run/user`: the first entry there, but a dot's, for which the rest exists in
    /// place of `/*/` (systemd's udev-rules.c, `attr_subst_subdir`).
    #[cfg(unix)]
    fn test_path(path: &str, run_user: &Path) -> bool {
        let rest = path.strip_prefix(RUN_USER).unwrap();
        let rest = rest.strip_prefix("/*/").unwrap();
        let entries = std::fs::read_dir(run_user).unwrap().flatten();
        let shown = |e: &std::fs::DirEntry| !e.file_name().to_string_lossy().starts_with('.');
        let found = |e: std::fs::DirEntry| e.path().join(rest).exists();
        entries.filter(shown).any(found)
    }

    /// The markers in `dir`, by name.
    #[cfg(unix)]
    fn markers(dir: &Path) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut names: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// The markers follow the running VMs' iOS devices ([`hold_ios`]): a start marks its VM's by
    /// their serial numbers, and no other device; a stop and a taking back remove theirs at once,
    /// young as they are, but for one another running VM has. One no running VM names, left as a
    /// VM ended without reims-ctl, as at a crash, stays while no older than [`HOLD_YOUNG`], as a
    /// start's in another reims-ctl is before its QEMU runs, and goes after. A device chosen
    /// before reims-ctl kept serial numbers is marked by the plugged-in one's, and the host's
    /// devices are read for it alone; a serial number that would name a file outside the
    /// directory marks nothing.
    #[cfg(unix)]
    #[test]
    fn markers_follow_the_running_vms_ios_devices() {
        let s = Sysfs::new("holds");
        let dir = s.0.join(HOLD_DIR);
        let now = std::time::SystemTime::now();
        let later = now + HOLD_YOUNG + Duration::from_secs(1);
        let serial = "00008030-0011223344556677";
        let phone = UsbDevice {
            serial: Some(serial.into()),
            ..choice("05ac:12a8", None, "iPhone")
        };
        let key = UsbDevice {
            serial: Some("0012345678".into()),
            ..choice("1050:0407", None, "YubiKey")
        };
        let vm = |name: &str, usb: &[&UsbDevice]| {
            let mut config = crate::vm::tests::x86_64_config();
            config.usb = usb.iter().map(|u| (*u).clone()).collect();
            Vm {
                dir: s.0.join(name),
                config,
            }
        };
        let unread = || -> Vec<HostDevice> { panic!("the host's devices are read") };
        let a = vm("a", &[&phone, &key]);
        hold_in(&dir, std::slice::from_ref(&a), &[], unread, now);
        assert_eq!(markers(&dir), [serial]);
        // a stops.
        hold_in(&dir, &[], &a.config.usb, unread, now);
        assert!(markers(&dir).is_empty());
        // a and b run with it, and a stops: b keeps it.
        let b = vm("b", &[&phone]);
        hold_in(&dir, &[a.clone(), b.clone()], &[], unread, now);
        hold_in(&dir, std::slice::from_ref(&b), &a.config.usb, unread, now);
        assert_eq!(markers(&dir), [serial]);
        // It is taken back from b, which runs on.
        let b = vm("b", &[&key]);
        hold_in(&dir, &[b], std::slice::from_ref(&phone), unread, now);
        assert!(markers(&dir).is_empty());
        // a ends without reims-ctl.
        hold_in(&dir, &[a], &[], unread, now);
        hold_in(&dir, &[], &[], unread, now);
        assert_eq!(markers(&dir), [serial]);
        hold_in(&dir, &[], &[], unread, later);
        assert!(markers(&dir).is_empty());
        // Chosen before reims-ctl kept serial numbers.
        let old = choice("05ac:12a8", None, "iPhone");
        let mut plugged = dev("1-2", "05ac:12a8", "iPhone");
        plugged.serial = Some("00008110-000A".into());
        let host = || vec![plugged.clone()];
        hold_in(&dir, &[vm("c", &[&old])], &[], host, now);
        assert_eq!(markers(&dir), ["00008110-000A"]);
        hold_in(&dir, &[], std::slice::from_ref(&old), host, now);
        assert!(markers(&dir).is_empty());
        // A serial number that leaves the directory.
        let odd = UsbDevice {
            serial: Some("../../escaped".into()),
            ..choice("05ac:12a8", None, "iPhone")
        };
        hold_in(&dir, &[vm("d", &[&odd])], &[], unread, now);
        assert!(markers(&dir).is_empty());
        assert!(!s.0.join("escaped").exists());
    }

    /// An iOS device chosen on Linux keeps its serial number with it, in its `[[usb]]` table, and
    /// any other device none.
    #[cfg(unix)]
    #[test]
    fn an_ios_device_is_chosen_with_its_serial_number() {
        let serial = "00008030-0011223344556677";
        let mut phone = dev("1-2", "05ac:12a8", "iPhone");
        phone.serial = Some(serial.into());
        let mut key = dev("1-3", "1050:0407", "YubiKey");
        key.serial = Some("0012345678".into());
        let devices = [phone.clone(), key.clone()];
        let chosen = choice_of(&phone, &devices);
        assert_eq!(chosen.serial.as_deref(), Some(serial));
        assert_eq!(choice_of(&key, &devices).serial, None);
        let mut c = crate::vm::tests::x86_64_config();
        c.usb = vec![chosen];
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(
            text.ends_with(
                "\n[[usb]]\nid = \"05ac:12a8\"\nname = \"iPhone\"\n\
                 serial = \"00008030-0011223344556677\"\n"
            ),
            "{text}"
        );
    }

    /// On a host whose usbmuxd takes Apple's iOS devices, a VM given one is told what that does
    /// to the host's own tools for it, where nothing holds it now: with the install's line, that
    /// they lose it while the VM runs, but of a held device, which `held_line` speaks for; without
    /// it, that usbmuxd takes it, held already or not, and what adds the rule. A host without
    /// usbmuxd and every other device get nothing.
    #[cfg(unix)]
    #[test]
    fn a_vm_given_an_ios_device_is_told_what_the_host_keeps_of_it() {
        let iphone = choice("05ac:12a8", None, "iPhone");
        let key = choice("1050:0407", None, "YubiKey");
        let chosen = [&iphone, &key];
        let mut devices = [
            dev("1-2", "05ac:12a8", "iPhone"),
            dev("1-3", "1050:0407", "YubiKey"),
        ];
        let (from, both) = (
            &Source::Checkout,
            format!("{UDEV_RULE}\n{UDEV_HOLD_RULE}\n"),
        );
        assert_eq!(
            host_notes(&chosen, &devices, true, from, &both),
            [
                "While the VM runs, this host's usbmuxd leaves USB device iPhone (05ac:12a8) to \
                 the guest, so this host's own tools for it don't see it until you plug it in \
                 again after the VM stops."
            ]
        );
        assert_eq!(
            host_notes(&chosen, &devices, true, from, UDEV_RULE),
            [
                "This host's usbmuxd takes USB device iPhone (05ac:12a8) as it's plugged in, and \
                 the guest then can't use it, as no udev rule keeps usbmuxd off it while the VM \
                 runs: run scripts/install-ctl.sh in your reims-vgpu checkout."
            ]
        );
        // An older file, with the first rule alone, gets the second.
        let old = format!("{UDEV_RULE}\n");
        let command = rules_command(&old).unwrap();
        assert!(command.starts_with(&format!("printf '%s\\n' '{UDEV_HOLD_RULE}' | sudo tee -a ")));
        for source in crate::install::tests::prebuilt_sources() {
            let said = host_notes(&chosen, &devices, true, &source, &old);
            assert_eq!(
                said,
                [format!(
                    "This host's usbmuxd takes USB device iPhone (05ac:12a8) as it's plugged in, \
                     and the guest then can't use it, as no udev rule keeps usbmuxd off it while \
                     the VM runs: run reims-ctl usb, which offers to add it, or run this:\n  \
                     {command}"
                )]
            );
            assert_eq!(crate::commands::of(&said[0]), [command.as_str()]);
        }
        assert!(host_notes(&chosen, &devices, false, from, &both).is_empty());
        devices[0].held = true;
        assert!(host_notes(&chosen, &devices, true, from, &both).is_empty());
        assert_eq!(
            host_notes(&chosen, &devices, true, from, UDEV_RULE).len(),
            1
        );
    }

    /// A user the udev rule is missing for is told what adds it where their reims-ctl came from:
    /// in a checkout the script that writes it, not `reims-ctl update`, which builds nothing and
    /// writes no rule where the install is current; with an archive or a system's package, which
    /// have no script, `reims-ctl usb`, which offers to, and the whole command, to copy.
    #[cfg(not(windows))]
    #[test]
    fn a_missing_udev_rule_names_what_adds_it_for_each_install() {
        let script = "no udev rule gives you this host's USB devices (reims-ctl usb --help shows \
                      it): run scripts/install-ctl.sh in your reims-vgpu checkout";
        assert_eq!(fix_with(&Source::Checkout, ""), script);
        assert_eq!(fix_line(&Source::Checkout, ""), script);
        let command = rules_command("").unwrap();
        for source in crate::install::tests::prebuilt_sources() {
            let line = fix_line(&source, "");
            assert_eq!(
                line,
                "no udev rule gives you this host's USB devices: run reims-ctl usb, which offers to \
                 add it"
            );
            let said = fix_with(&source, "");
            assert_eq!(said, format!("{line}, or run this:\n  {command}"));
            assert_eq!(crate::commands::of(&said), [command.as_str()]);
            // The rule is there, and the user is neither at the screen nor in its group.
            let join = fix_with(&source, UDEV_RULE);
            assert_eq!(
                crate::commands::of(&join),
                ["sudo usermod -aG kvm $USER"],
                "{join}"
            );
        }
        let one = "a device".to_string();
        assert_eq!(stopped(one.clone()), "a device.");
        assert_eq!(stopped(format!("{one}\n  sudo x")), "a device\n  sudo x");
    }

    /// With the udev rule there, someone who still can't open a device, as over SSH and not in the
    /// rule's group, reads below `reims-ctl usb`'s list why, with the command, in doctor's words;
    /// and nothing there where the rule is missing, which it has just offered to add, or where
    /// they can open each.
    #[cfg(unix)]
    #[test]
    fn the_usb_list_says_why_a_device_stays_closed_with_the_udev_rule_there() {
        // Its file isn't there, so this user can't open it.
        let closed = [dev("9-3", "1050:0407", "YubiKey")];
        for source in crate::install::tests::prebuilt_sources() {
            let said = below_list_of(&closed, &source, UDEV_RULE).unwrap();
            let doctors = fix_with(&source, UDEV_RULE);
            assert_eq!(
                said,
                format!("A VM can't use what you can't open: {doctors}.")
            );
            assert!(
                said.ends_with(
                    "add yourself to kvm (sudo usermod -aG kvm $USER) and log in again."
                ),
                "{said}"
            );
            assert_eq!(below_list_of(&closed, &source, ""), None);
            assert_eq!(below_list_of(&[], &source, UDEV_RULE), None);
        }
    }

    /// The command that adds the udev rules, run by the shell with a file in place of the host's
    /// and no root, leaves the file with both rules, each once and whole, and what else it held;
    /// then there is none to run.
    #[cfg(unix)]
    #[test]
    fn the_command_adds_the_udev_rules_a_file_lacks() {
        let own = "# mine\nSUBSYSTEM==\"tty\", MODE=\"0666\"";
        for (at, before) in [
            String::new(),
            format!("{UDEV_RULE}\n"),
            format!("{own}\n"),
            own.to_string(),
        ]
        .into_iter()
        .enumerate()
        {
            let s = Sysfs::new(&format!("rules-command-{at}"));
            let file = s.0.join("rules");
            std::fs::write(&file, &before).unwrap();
            let command = rules_command(&before).unwrap();
            let (writes, applies) = command.split_once(" && ").unwrap();
            assert_eq!(
                applies,
                "sudo udevadm control --reload && sudo udevadm trigger --subsystem-match=usb && \
                 sudo udevadm settle"
            );
            let quoted = format!("'{}'", file.display());
            let run = writes
                .replace("sudo tee", "tee")
                .replace(UDEV_RULE_FILE, &quoted);
            let ran = std::process::Command::new("sh").args(["-c", &run]).status();
            assert!(ran.unwrap().success(), "{run}");
            let after = std::fs::read_to_string(&file).unwrap();
            assert!(after.starts_with(&before), "{after}");
            for rule in [UDEV_RULE, UDEV_HOLD_RULE] {
                assert_eq!(after.lines().filter(|l| *l == rule).count(), 1, "{after}");
            }
            for line in before.lines() {
                assert!(after.lines().any(|l| l == line), "{after}");
            }
            assert_eq!(rules_command(&after), None);
        }
    }

    /// `reims-ctl usb` offers to add the rules where a device needs one the file lacks: one this
    /// user can't open, or an iOS device usbmuxd takes. No other host is asked.
    #[cfg(unix)]
    #[test]
    fn the_udev_rules_are_offered_where_a_device_needs_one() {
        let both = format!("{UDEV_RULE}\n{UDEV_HOLD_RULE}\n");
        // Neither's file is there, so this user can't open it.
        let key = [dev("9-3", "1050:0407", "YubiKey")];
        let phone = [dev("9-2", "05ac:12a8", "iPhone")];
        assert_eq!(rules_for(&key, "", false), rules_command(""));
        assert!(rules_for(&key, "", false).is_some());
        assert_eq!(rules_for(&key, UDEV_RULE, true), None);
        assert!(rules_for(&phone, UDEV_RULE, true).is_some());
        assert_eq!(rules_for(&phone, UDEV_RULE, false), None);
        assert_eq!(rules_for(&phone, &both, true), None);
        assert_eq!(rules_for(&[], "", true), None);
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
