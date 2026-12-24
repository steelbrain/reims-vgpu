//! A VM's webcam ([`Webcam`]): the host's USB camera its guest is given while the VM runs, as
//! [`crate::usb`] gives it any USB device. macOS drives a USB Video Class camera with its own
//! driver (docs/qemu.md, "x86-64 macOS guests: USB passthrough").
//!
//! - Off unless the user turns it on. While the VM runs, the camera is the guest's alone, and
//!   so is every other part of the device, a microphone among them, whatever the VM's audio
//!   settings say.
//! - A host has no default camera as it has a default microphone. [`Webcam::Default`] is the
//!   first camera, by the host's bus and port, that this user may open and nothing else has
//!   ([`first`]), looked for at each start ([`given`]). Where there is none, the VM starts
//!   without one and says why ([`problems`]).
//! - A camera pinned by its IDs that is not plugged in joins the guest when it is, as any of the
//!   VM's USB devices does. No other takes its place: QEMU is told the port of the camera it is
//!   given ([`at_its_port`]), so one of the same model at another port is not taken when it is
//!   pulled out, and where two alike are plugged in and the settings don't say which, the guest
//!   is given neither.
//! - While the VM runs, a change of the setting changes the guest's camera at once ([`follow`]).
//! - Only a USB camera is one here. A Mac's own camera is not, and no VM on a Mac is given a USB
//!   device ([`available`]).

use crate::host::{Host, Os, Profile};
use crate::usb::{self, HostDevice, Row};
use crate::vm::{UsbDevice, Vm, VmConfig};
use crate::{qmp, runtime};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::time::Duration;

/// Which camera of the host's a VM's guest has. In the VM's settings a word: `off`, `default`, or
/// the camera's vendor and product IDs (`046d:0825`), with its port where the host had another
/// with its IDs as it was chosen (`046d:0825@3-2.1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Webcam {
    #[default]
    Off,
    /// The first camera the VM can be given, looked for at each start ([`first`]).
    Default,
    /// This one, and no other.
    Device(UsbDevice),
}

impl Webcam {
    pub fn is_off(&self) -> bool {
        *self == Webcam::Off
    }

    /// The camera it is pinned to, where it is pinned to one.
    pub fn pinned(&self) -> Option<&UsbDevice> {
        match self {
            Webcam::Device(u) => Some(u),
            _ => None,
        }
    }

    /// Reads what its [`std::fmt::Display`] writes.
    pub fn parse(s: &str) -> Result<Webcam> {
        let word = s.trim().to_ascii_lowercase();
        match word.as_str() {
            "off" => return Ok(Webcam::Off),
            "default" => return Ok(Webcam::Default),
            _ => {}
        }
        let (id, port) = match word.split_once('@') {
            Some((id, port)) => (id, Some(port.to_string())),
            None => (word.as_str(), None),
        };
        let u = UsbDevice {
            id: id.into(),
            port,
            name: String::new(),
            serial: None,
        };
        u.check()
            .with_context(|| format!("webcam {s:?}: off, default or a USB camera's IDs"))?;
        Ok(Webcam::Device(u))
    }
}

impl std::fmt::Display for Webcam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Webcam::Off => f.write_str("off"),
            Webcam::Default => f.write_str("default"),
            Webcam::Device(u) => match &u.port {
                Some(p) => write!(f, "{}@{p}", u.id),
                None => f.write_str(&u.id),
            },
        }
    }
}

impl Serialize for Webcam {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Webcam {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Webcam, D::Error> {
        let s = String::deserialize(d)?;
        Webcam::parse(&s).map_err(|e| serde::de::Error::custom(format!("{e:#}")))
    }
}

/// What a VM on a Mac is told ([`available`]).
const MAC: &str = "a VM on a Mac can't be given a webcam yet: reims-ctl gives a VM a USB webcam on \
                   Linux hosts and, for x86-64 VMs, on Windows hosts";

/// Whether a VM of `profile` on `host` can be given one of the host's cameras: where it can be
/// given its USB devices ([`usb::available`]). Else why not.
pub fn available(profile: Profile, host: Host) -> Result<(), &'static str> {
    match (host.os, profile) {
        (Os::Linux, _) | (Os::Windows, Profile::Q35X86_64) => Ok(()),
        (Os::Mac, _) => Err(MAC),
        (Os::Other, _) => Err(crate::host::UNSUPPORTED),
        (Os::Windows, Profile::VmappleArm64) => {
            Err("on a Windows host, only an x86-64 VM can be given a webcam")
        }
    }
}

/// Whether `d` says it is a camera: one of its interfaces is of USB's video class.
pub fn is_camera(d: &HostDevice) -> bool {
    d.kinds.contains(&"camera")
}

/// The host's cameras among `devices`, in their order.
pub fn cameras(devices: &[HostDevice]) -> Vec<HostDevice> {
    devices.iter().filter(|d| is_camera(d)).cloned().collect()
}

/// Whether another program has `d`: on Linux, through usbfs, as another VM's QEMU does.
fn held(d: &HostDevice) -> bool {
    #[cfg(windows)]
    {
        let _ = d;
        false
    }
    #[cfg(not(windows))]
    {
        d.held
    }
}

/// The camera [`Webcam::Default`] is: the first of `devices`, which are in the order of their
/// buses and ports, that this user may open (`usable`), that no program has but the VM itself,
/// whose devices QEMU knows by the ids `mine`, and that is not among `usb`, the USB devices the
/// VM is given by name.
fn first<'a>(
    devices: &'a [HostDevice],
    usb: &[UsbDevice],
    mine: &[String],
    usable: impl Fn(&HostDevice) -> bool,
) -> Option<&'a HostDevice> {
    let ours = |d: &HostDevice| mine.contains(&usb::qemu_id(&at_its_port(d)));
    devices
        .iter()
        .filter(|d| is_camera(d) && !usb.iter().any(|u| d.is(u)))
        .find(|d| usable(d) && (!held(d) || ours(d)))
}

/// The device QEMU is given for `d`: by its port as well as its IDs. By its IDs alone, QEMU takes
/// any device that has them, now or as `d` is pulled out.
pub(crate) fn at_its_port(d: &HostDevice) -> UsbDevice {
    UsbDevice {
        port: Some(d.port.clone()),
        ..usb::choice_of(d, std::slice::from_ref(d))
    }
}

/// The one of `devices` a webcam pinned to `u` is: of several alike, where `u` has no port, the
/// one the VM has already, among `mine`, and else none. Nothing where none is plugged in.
fn pinned_to<'a>(
    u: &UsbDevice,
    devices: &'a [HostDevice],
    mine: &[String],
) -> Option<Result<&'a HostDevice, usize>> {
    let alike: Vec<&HostDevice> = devices.iter().filter(|d| d.is(u)).collect();
    let has = |d: &&&HostDevice| mine.contains(&usb::qemu_id(&at_its_port(d)));
    match alike[..] {
        [] => None,
        [d] => Some(Ok(d)),
        _ => Some(alike.iter().find(has).copied().ok_or(alike.len())),
    }
}

/// The camera a VM of the settings `c` on `host` is given now, among `devices`, where its QEMU,
/// if it runs, has the host's devices of the ids `mine`.
fn chosen(c: &VmConfig, host: Host, devices: &[HostDevice], mine: &[String]) -> Option<UsbDevice> {
    available(c.profile, host).ok()?;
    match &c.webcam {
        Webcam::Off => None,
        Webcam::Device(u) => match pinned_to(u, devices, mine) {
            Some(d) => d.ok().map(at_its_port),
            // QEMU gives it to the guest when it is plugged in.
            None => Some(u.clone()),
        },
        Webcam::Default => first(devices, &c.usb, mine, HostDevice::usable).map(at_its_port),
    }
}

/// The camera a start of `vm` on `host` gives its guest.
pub fn given(vm: &Vm, host: Host) -> Option<UsbDevice> {
    // Asks nothing of the host for a VM without one.
    if vm.config.webcam.is_off() {
        return None;
    }
    chosen(&vm.config, host, &usb::host_devices(), &[])
}

/// The choice `--webcam ARG` makes among the host's `devices`: `off`, `default`, or the camera
/// `ARG` names, by its number in `reims-ctl webcams`, its IDs, its port or a word of its name. The
/// IDs of a camera that is not plugged in are taken too.
pub fn choose(arg: &str, devices: &[HostDevice]) -> Result<Webcam> {
    let arg = arg.trim();
    let written = Webcam::parse(arg);
    let cams = cameras(devices);
    // As the settings hold it, without the device's name: a save reads back what it wrote, and is
    // refused where that is not what it was given.
    let choice = |d: &HostDevice| {
        Webcam::parse(&Webcam::Device(usb::choice_of(d, devices)).to_string())
    };
    if let Ok(w @ (Webcam::Off | Webcam::Default)) = written {
        return Ok(w);
    }
    if let Ok(n) = arg.parse::<usize>()
        && let Some(d) = n.checked_sub(1).and_then(|i| cams.get(i))
    {
        return choice(d);
    }
    let low = arg.to_lowercase();
    let at_port = |d: &HostDevice| d.port == arg;
    let of_id = |d: &HostDevice| d.id() == low;
    let of_name = |d: &HostDevice| !low.is_empty() && d.name.to_lowercase().contains(&low);
    let found = crate::disks::pick(&cams, &[&at_port, &of_id, &of_name]).with_context(|| {
        format!("{arg:?} names several webcams: give its number or its port (reims-ctl webcams)")
    })?;
    if let Some(i) = found {
        return choice(&cams[i]);
    }
    let Ok(Webcam::Device(u)) = &written else {
        bail!("no webcam matches {arg:?}: give off, default, or one that reims-ctl webcams lists");
    };
    match devices.iter().find(|d| d.is(u)) {
        Some(d) if !is_camera(d) => bail!(
            "{} ({}) isn't a webcam: reims-ctl usb gives a VM any USB device",
            d.name,
            d.id()
        ),
        _ => written,
    }
}

/// What keeps the VM's guest from the camera its settings name, a sentence each: nothing of one
/// that is off.
pub fn problems(vm: &Vm, host: Host) -> Vec<String> {
    let c = &vm.config;
    if c.webcam.is_off() {
        return Vec::new();
    }
    if let Err(why) = available(c.profile, host) {
        return vec![format!("The VM has no webcam: {why}.")];
    }
    let devices = usb::host_devices();
    let running = runtime::running(vm);
    let usable = HostDevice::usable;
    said(c, &devices, running, usable, usb::unusable, usb::hosts_own)
        .into_iter()
        .collect()
}

/// [`problems`] among `devices`, which `usable` says this user may open, and `why` why not, of a
/// VM that is `running` or not. A driver of the host's own has those `hosts_own` says, which no
/// VM has then.
fn said(
    c: &VmConfig,
    devices: &[HostDevice],
    running: bool,
    usable: impl Fn(&HostDevice) -> bool,
    why: impl Fn(&HostDevice) -> String,
    hosts_own: impl Fn(&HostDevice) -> bool,
) -> Option<String> {
    let cams = cameras(devices);
    let later = format!(
        "from the VM's next start, or once you run reims-ctl set {} --webcam {}",
        c.name, c.webcam
    );
    // Whether a running VM has none of `of`, though it could.
    let without = |of: &[&HostDevice]| running && !of.is_empty() && of.iter().all(|d| hosts_own(d));
    let moved = |d: &HostDevice| {
        format!(
            "The guest doesn't have the webcam {}, which was plugged in, or moved to another port, \
             while the VM ran: it is the guest's {later}.",
            d.name
        )
    };
    match &c.webcam {
        Webcam::Off => None,
        Webcam::Device(u) => match pinned_to(u, devices, &[]) {
            None if running => Some(format!(
                "The VM's webcam ({}) isn't plugged in. At the port it was at, it is the guest's \
                 again as you plug it in. At another, it is the guest's {later}.",
                c.webcam
            )),
            None => Some(format!(
                "The VM's webcam ({}) isn't plugged in: the guest gets it when it is.",
                c.webcam
            )),
            Some(Ok(d)) if !usable(d) => Some(format!("The guest has no webcam: {}.", why(d))),
            Some(Ok(d)) => without(&[d]).then(|| moved(d)),
            Some(Err(n)) => {
                let alike: Vec<&HostDevice> = devices.iter().filter(|d| d.is(u)).collect();
                // A running VM keeps the one it has.
                (!running || without(&alike)).then(|| {
                    format!(
                        "The guest has no webcam: {n} webcams like its own ({}) are plugged in. \
                         Choose one by its number (reims-ctl webcams).",
                        c.webcam
                    )
                })
            }
        },
        Webcam::Default if cams.iter().any(|d| c.usb.iter().any(|u| d.is(u))) => None,
        Webcam::Default => match cams.first() {
            None if running => Some(format!(
                "The guest has no webcam: no USB camera is plugged into this host. The one it had \
                 is the guest's again as you plug it in at the same port. Any other is {later}."
            )),
            None => Some(
                "The guest has no webcam: no USB camera is plugged into this host. One plugged in \
                 now is the guest's from the VM's next start."
                    .into(),
            ),
            Some(first) => {
                let usable: Vec<&HostDevice> = cams.iter().filter(|d| usable(d)).collect();
                match usable.first() {
                    None => Some(format!("The guest has no webcam: {}.", why(first))),
                    // A running VM's own QEMU is one that has a camera.
                    Some(d) if running => without(&usable).then(|| moved(d)),
                    Some(d) => usable.iter().all(|d| held(d)).then(|| {
                        format!(
                            "The guest has no webcam: another VM or program has {}.",
                            d.name
                        )
                    }),
                }
            }
        },
    }
}

/// Refuses a start or a choice that pins the VM's webcam to a device it is given by name too, which
/// QEMU would be told to take twice.
pub fn check(c: &VmConfig) -> Result<()> {
    if let Some(w) = c.webcam.pinned() {
        w.check().with_context(|| c.name.clone())?;
        if c.usb.iter().any(|u| usb::qemu_id(u) == usb::qemu_id(w)) {
            bail!(
                "{0}: its webcam {1} is among its USB devices already: take it back first \
                 (reims-ctl usb {0} --remove {2}), or leave the webcam off",
                c.name,
                c.webcam,
                w.id
            );
        }
    }
    Ok(())
}

/// Makes the running `vm`'s camera the one its settings name now, as they were just saved: takes
/// out the one it had, where that is another, and gives the guest the new one. Says what
/// happened, where anything did. The host's devices it has beside those it is given by name are
/// its webcam.
pub fn follow(vm: &Vm, host: Host) -> Result<Vec<String>> {
    if !runtime::running(vm) || available(vm.config.profile, host).is_err() {
        return Ok(Vec::new());
    }
    let name = vm.name();
    let mut q = qmp::Qmp::connect(&vm.qmp_socket(), Duration::from_secs(5)).with_context(|| {
        format!("{name}: saved for its next start, but its QEMU did not answer")
    })?;
    let devices = usb::host_devices();
    // By name, a camera may be here as the webcam it was before it was given by name.
    let of_name = |u: &UsbDevice| devices.iter().find(|d| d.is(u)).map(at_its_port);
    let named: Vec<String> = (vm.config.usb.iter())
        .flat_map(|u| [Some(u.clone()), of_name(u)])
        .flatten()
        .map(|u| usb::qemu_id(&u))
        .collect();
    let mut had = usb::given(&mut q)?;
    had.retain(|id| !named.contains(id));
    let new = chosen(&vm.config, host, &devices, &had);
    let new_id = new.as_ref().map(usb::qemu_id);
    if new_id.as_ref().is_some_and(|id| had.contains(id)) {
        return Ok(Vec::new());
    }
    let mut said = Vec::new();
    if !had.is_empty() {
        usb::take_out_these(&mut q, &had)
            .with_context(|| format!("{name}: its webcam stays the guest's until the VM stops"))?;
        said.push(format!("{name}: its webcam is back with this host"));
    }
    let Some(new) = new else {
        return Ok(said);
    };
    let shown = devices.iter().find(|d| d.is(&new));
    let label = shown.map_or(new.id.as_str(), |d| d.name.as_str());
    said.push(match usb::give(&mut q, vm.config.profile, &new) {
        Ok(true) if shown.is_none() => {
            format!("{name}: webcam {label} isn't plugged in; the guest gets it when it is")
        }
        Ok(true) => format!("{name}: webcam {label} is the guest's"),
        Ok(false) => format!(
            "{name}: webcam {label} is the guest's from its next start: every USB port the VM has \
             is taken until then"
        ),
        Err(e) => format!(
            "{name}: webcam {label} is the guest's from its next start; attaching it now failed: \
             {e:#}"
        ),
    });
    Ok(said)
}

/// The rows of `reims-ctl webcams` among the host's `devices`, and which of them is `default` now.
pub fn listed(devices: &[HostDevice]) -> (Vec<Row>, Option<usize>) {
    let rows = usb::rows(&[], &cameras(devices));
    let at = first(devices, &[], &[], HostDevice::usable)
        .and_then(|d| rows.iter().position(|r| r.device.as_ref() == Some(d)));
    (rows, at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qemu::tests::q35_vm;

    const LINUX: Host = Host {
        os: Os::Linux,
        arch: crate::host::Arch::X86_64,
    };

    fn device(id: &str, port: &str, name: &str, kinds: &[&'static str]) -> HostDevice {
        let (v, p) = id.split_once(':').unwrap();
        HostDevice {
            vendor: u16::from_str_radix(v, 16).unwrap(),
            product: u16::from_str_radix(p, 16).unwrap(),
            port: port.into(),
            bus: 1,
            address: 2,
            name: name.into(),
            kinds: kinds.to_vec(),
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

    fn devices() -> Vec<HostDevice> {
        vec![
            device("1050:0407", "1-2", "YubiKey", &["keyboard"]),
            device("5986:1193", "1-4", "FHD Camera", &["camera"]),
            device("046d:0825", "3-1", "Desk Webcam", &["camera", "audio"]),
        ]
    }

    /// The settings keep a webcam as one word, which reads back as it was, and no word at all for
    /// one that is off, as a VM saved before the setting has it.
    #[test]
    fn a_webcam_is_one_word_in_the_settings() {
        for w in ["off", "default", "046d:0825", "046d:0825@3-2.1"] {
            assert_eq!(Webcam::parse(w).unwrap().to_string(), w);
        }
        assert_eq!(Webcam::parse(" Default ").unwrap(), Webcam::Default);
        for bad in ["", "on", "046d", "046d:0825@", "046d:0825@usb1", "webcam"] {
            assert!(Webcam::parse(bad).is_err(), "{bad:?}");
        }
        let mut c = q35_vm().config;
        assert!(!toml::to_string(&c).unwrap().contains("webcam"));
        c.webcam = Webcam::parse("046d:0825@3-2.1").unwrap();
        let text = toml::to_string(&c).unwrap();
        assert!(text.contains("webcam = \"046d:0825@3-2.1\""), "{text}");
        assert_eq!(toml::from_str::<VmConfig>(&text).unwrap().webcam, c.webcam);
    }

    /// `default` is the first camera in the host's order that the user may open, that is not the
    /// VM's by name, and that no other program has.
    #[test]
    fn default_is_the_first_camera_that_is_free() {
        let all = |_: &HostDevice| true;
        #[cfg_attr(windows, allow(unused_mut))]
        let mut ds = devices();
        assert_eq!(first(&ds, &[], &[], all).unwrap().id(), "5986:1193");
        let named = [usb::choice_of(&ds[1], &ds)];
        assert_eq!(first(&ds, &named, &[], all).unwrap().id(), "046d:0825");
        let desk = |d: &HostDevice| d.port == "3-1";
        assert_eq!(first(&ds, &[], &[], desk).unwrap().id(), "046d:0825");
        assert_eq!(first(&ds, &[], &[], |_| false), None);
        assert_eq!(first(&ds[..1], &[], &[], all), None);
        #[cfg(not(windows))]
        {
            ds[1].held = true;
            assert_eq!(first(&ds, &[], &[], all).unwrap().id(), "046d:0825");
            // The one its own QEMU has stays its own.
            let mine = ["usb-5986-1193-1-4".to_string()];
            assert_eq!(first(&ds, &[], &mine, all).unwrap().id(), "5986:1193");
        }
    }

    /// A webcam is named by its number among the webcams, not among all USB devices, by its IDs,
    /// its port or its name; one of two alike keeps its port; one not plugged in is taken by its
    /// IDs; and a device that is no camera is refused.
    #[test]
    fn a_webcam_is_chosen_as_the_list_names_it() {
        let ds = devices();
        let chosen = |a: &str| choose(a, &ds).map(|w| w.to_string());
        assert_eq!(chosen("off").unwrap(), "off");
        assert_eq!(chosen("DEFAULT").unwrap(), "default");
        for a in ["2", "046d:0825", "046D:0825", "3-1", "desk", " webcam "] {
            assert_eq!(chosen(a).unwrap(), "046d:0825", "{a}");
        }
        assert_eq!(chosen("0c45:6366").unwrap(), "0c45:6366");
        for (a, why) in [
            ("1050:0407", "isn't a webcam"),
            ("yubikey", "no webcam matches"),
            ("3", "no webcam matches"),
            ("", "no webcam matches"),
        ] {
            let e = format!("{:#}", choose(a, &ds).unwrap_err());
            assert!(e.contains(why), "{a}: {e}");
        }
        let mut two = ds.clone();
        two.push(device("046d:0825", "3-2", "Desk Webcam", &["camera"]));
        assert_eq!(choose("3", &two).unwrap().to_string(), "046d:0825@3-2");
        let e = format!("{:#}", choose("desk", &two).unwrap_err());
        assert!(e.contains("names several webcams"), "{e}");
    }

    /// A VM's settings, saved before it had a webcam, are saved over with each choice of one.
    #[test]
    fn a_chosen_webcam_is_saved_over_the_settings() {
        let ds = devices();
        let file = std::path::Path::new("vm.toml");
        let mut c = q35_vm().config;
        let mut old = toml::to_string_pretty(&c).unwrap();
        for a in ["default", "desk", "1", "0c45:6366", "3-1", "off"] {
            c.webcam = choose(a, &ds).unwrap();
            old = crate::record::text_over(&c, file, Some(&old), &[]).unwrap();
            assert_eq!(toml::from_str::<VmConfig>(&old).unwrap().webcam, c.webcam);
        }
    }

    /// Linux hosts give any VM a webcam and Windows hosts an x86-64 one; elsewhere a VM whose
    /// settings name one, as one copied from a Linux host may, is given none.
    #[test]
    fn a_webcam_is_given_where_usb_devices_are() {
        let host = |os| Host { os, ..LINUX };
        let mut c = q35_vm().config;
        c.webcam = Webcam::parse("046d:0825").unwrap();
        for (os, profile, gives) in [
            (Os::Linux, Profile::Q35X86_64, true),
            (Os::Linux, Profile::VmappleArm64, true),
            (Os::Windows, Profile::Q35X86_64, true),
            (Os::Windows, Profile::VmappleArm64, false),
            (Os::Mac, Profile::VmappleArm64, false),
        ] {
            c.profile = profile;
            assert_eq!(available(profile, host(os)).is_ok(), gives, "{os:?}");
            assert_eq!(chosen(&c, host(os), &[], &[]).is_some(), gives, "{os:?}");
        }
        c.webcam = Webcam::Off;
        assert_eq!(chosen(&c, LINUX, &devices(), &[]), None);
    }

    /// The guest's webcam is one camera: QEMU is told its port, so another of its model is not
    /// taken in its place. Of two alike, one pinned by its IDs alone is the one the VM has, and
    /// at a start neither.
    #[test]
    fn a_webcam_never_becomes_another_one_like_it() {
        let mut ds = devices();
        let mut c = q35_vm().config;
        let id = |c: &VmConfig, ds: &[HostDevice], mine: &[String]| {
            chosen(c, LINUX, ds, mine).map(|u| usb::qemu_id(&u))
        };
        c.webcam = choose("desk", &ds).unwrap();
        assert_eq!(c.webcam.to_string(), "046d:0825");
        let given = id(&c, &ds, &[]).unwrap();
        assert_eq!(given, "usb-046d-0825-3-1");
        let arg = usb::device_arg(&chosen(&c, LINUX, &ds, &[]).unwrap(), "xhci.0").unwrap();
        assert!(arg.ends_with("hostbus=3,hostport=1"), "{arg}");
        // Not plugged in, it is waited for.
        assert_eq!(id(&c, &ds[..2], &[]).unwrap(), "usb-046d-0825");
        ds.push(device("046d:0825", "3-2", "Desk Webcam", &["camera"]));
        assert_eq!(id(&c, &ds, &[]), None);
        assert_eq!(id(&c, &ds, std::slice::from_ref(&given)), Some(given));
        let say = |c: &VmConfig, ds: &[HostDevice], running: bool| {
            let its_own = |d: &HostDevice| d.port != "3-1";
            said(c, ds, running, |_| true, |_| String::new(), its_own).unwrap_or_default()
        };
        assert!(say(&c, &ds, false).contains("2 webcams like its own (046d:0825)"));
        assert_eq!(say(&c, &ds, true), "");
        c.webcam = choose("3-2", &ds).unwrap();
        assert_eq!(id(&c, &ds, &[]).unwrap(), "usb-046d-0825-3-2");
        assert_eq!(say(&c, &ds, false), "");
    }

    /// Each reason the guest has no webcam is said, and nothing where it has one.
    #[test]
    fn a_missing_webcam_is_explained() {
        let ds = devices();
        let mut c = q35_vm().config;
        let why = |_: &HostDevice| "you can't open it".to_string();
        let say = |c: &VmConfig, ds: &[HostDevice], usable: bool| {
            said(c, ds, false, |_| usable, why, |_| false).unwrap_or_default()
        };
        assert_eq!(say(&c, &[], true), "");
        c.webcam = Webcam::Default;
        assert_eq!(say(&c, &ds, true), "");
        assert!(say(&c, &ds[..1], true).contains("no USB camera is plugged into this host"));
        assert!(say(&c, &ds, false).contains("you can't open it"));
        #[cfg(not(windows))]
        {
            let mut held = ds.clone();
            held.iter_mut().for_each(|d| d.held = true);
            assert!(say(&c, &held, true).contains("another VM or program has FHD Camera"));
            // A running VM has one of them, or waits for its own.
            assert_eq!(said(&c, &held, true, |_| true, why, |_| false), None);
        }
        c.webcam = Webcam::parse("046d:0825").unwrap();
        assert_eq!(say(&c, &ds, true), "");
        assert!(say(&c, &ds[..2], true).contains("(046d:0825) isn't plugged in"));
        assert!(say(&c, &ds, false).contains("you can't open it"));
    }

    /// A running VM whose webcam was pulled out, or is plugged in where its QEMU doesn't look for
    /// it, says how the guest gets it back.
    #[test]
    fn a_running_vm_says_how_it_gets_a_moved_webcam_back() {
        let ds = devices();
        let mut c = q35_vm().config;
        let say = |c: &VmConfig, ds: &[HostDevice], taken: bool| {
            let hosts_own = |d: &HostDevice| !(taken && d.port == "3-1");
            said(c, ds, true, |_| true, |_| String::new(), hosts_own).unwrap_or_default()
        };
        for w in ["046d:0825", "default"] {
            c.webcam = Webcam::parse(w).unwrap();
            let again = format!("once you run reims-ctl set {} --webcam {w}", c.name);
            let gone = say(&c, &ds[..1], false);
            assert!(gone.contains("again as you plug it in"), "{gone}");
            assert!(gone.contains(&again), "{gone}");
            let moved = say(&c, &ds, false);
            assert!(moved.contains("moved to another port"), "{moved}");
            assert!(moved.contains(&again), "{moved}");
            assert_eq!(say(&c, &ds, true), "");
        }
    }

    /// A VM can't be given one camera twice, and its webcam counts among the USB devices its
    /// machine takes.
    #[test]
    fn a_webcam_is_one_of_the_vms_usb_devices() {
        let mut c = q35_vm().config;
        let ds = devices();
        c.webcam = choose("desk", &ds).unwrap();
        c.usb = vec![usb::choice_of(&ds[1], &ds)];
        c.check().unwrap();
        c.usb.push(usb::choice_of(&ds[2], &ds));
        let e = format!("{:#}", c.check().unwrap_err());
        assert!(e.contains("take it back first"), "{e}");
        c.usb = (1..=usb::devices_max(c.profile))
            .map(|i| UsbDevice {
                id: format!("1050:{i:04x}"),
                port: None,
                name: String::new(),
                serial: None,
            })
            .collect();
        assert!(c.check().is_err());
        c.webcam = Webcam::Off;
        c.check().unwrap();
    }
}
