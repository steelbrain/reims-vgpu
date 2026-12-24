//! A VM's webcam ([`Webcam`]): the host's USB camera its guest is given while the VM runs, as
//! [`crate::usb`] gives it any USB device. macOS drives a USB Video Class camera with its own
//! driver (docs/qemu.md, "x86-64 macOS guests: USB passthrough").
//!
//! - Off unless the user turns it on. While the VM runs, the camera is the guest's alone, and
//!   so is every other part of the device, a microphone among them, whatever the VM's audio
//!   settings say.
//! - A host has no default camera as it has a default microphone. [`Webcam::Default`] is the
//!   first camera, by the host's bus and port, that nothing keeps from the VM ([`Kept`]), looked
//!   for at each start ([`take`]). Where there is none, the VM starts without one and says why
//!   ([`problems`]).
//! - Two VMs never have one camera: each claims the one it is given before its QEMU runs
//!   ([`claimed`]), and one VM at a time chooses ([`choosing`]). A start whose camera another VM
//!   has goes on without it.
//! - A program on the host that uses a camera loses it to a VM. `default` passes over such a
//!   camera where the host tells ([`usb::used_by`]); one the user chose is taken.
//! - No camera takes another's place. QEMU is told the port of the one it is given
//!   ([`at_its_port`]), so one of the same model at another port is not taken when it is pulled
//!   out. A pinned one that is not plugged in as the VM starts is not waited for, and where two
//!   alike are plugged in and the settings don't say which, the guest is given neither.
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
    /// The first camera the VM can be given, looked for at each start ([`pick`]). A VM that runs
    /// keeps the one it has.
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

/// Whether another program has `d`: on Linux, through usbfs, as another user's VM does.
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

/// What keeps one of the host's cameras from a VM.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Kept {
    /// This VM of the user's has it ([`claimed`]).
    Vm(String),
    /// A program has it through usbfs ([`held`]).
    Held,
    /// This user can't open it, and why.
    Shut(String),
    /// This program on the host uses it ([`usb::used_by`]).
    Used(String),
    /// It is a disk as well, which the host may have mounted.
    Disk,
}

/// One of the host's cameras, and what keeps it from the VM it is looked at for.
#[derive(Clone, Debug)]
struct Camera {
    device: HostDevice,
    kept: Option<Kept>,
}

impl Camera {
    /// What keeps it from the VM, in words.
    fn why(&self) -> Option<String> {
        let name = &self.device.name;
        Some(match self.kept.as_ref()? {
            Kept::Vm(vm) => format!("{vm} has {name}"),
            Kept::Held => format!("another VM or program has {name}"),
            Kept::Shut(why) => why.clone(),
            Kept::Used(program) => format!("{program} is using {name}"),
            Kept::Disk => format!("{name} is a disk as well, which this host may be using"),
        })
    }
}

/// The cameras among `devices` for a VM that has `mine`, where the other VMs have `others`, each
/// by its VM's name. `shut` says why this user can't open one, where that is so, and `used_by`
/// which program uses one.
fn look(
    devices: &[HostDevice],
    mine: Option<&UsbDevice>,
    others: &[(String, UsbDevice)],
    shut: impl Fn(&HostDevice) -> Option<String>,
    used_by: impl Fn(&HostDevice) -> Option<String>,
) -> Vec<Camera> {
    let kept = |d: &HostDevice| {
        if mine.is_some_and(|u| d.is(u)) {
            return None;
        }
        if let Some((vm, _)) = others.iter().find(|(_, u)| d.is(u)) {
            return Some(Kept::Vm(vm.clone()));
        }
        if held(d) {
            return Some(Kept::Held);
        }
        if let Some(why) = shut(d) {
            return Some(Kept::Shut(why));
        }
        if let Some(program) = used_by(d) {
            return Some(Kept::Used(program));
        }
        d.kinds.contains(&"storage").then_some(Kept::Disk)
    };
    cameras(devices)
        .into_iter()
        .map(|device| Camera {
            kept: kept(&device),
            device,
        })
        .collect()
}

/// [`look`] at this host's, for `vm`, which has `mine`.
fn look_here(vm: Option<&Vm>, mine: Option<&UsbDevice>) -> Vec<Camera> {
    let shut = |d: &HostDevice| (!d.usable()).then(|| usb::unusable(d));
    let devices = usb::host_devices();
    look(&devices, mine, &others(vm), shut, usb::used_by)
}

/// The device QEMU is given for `d`: by its port as well as its IDs. By its IDs alone, QEMU takes
/// any device that has them, now or as `d` is pulled out.
pub(crate) fn at_its_port(d: &HostDevice) -> UsbDevice {
    UsbDevice {
        port: Some(d.port.clone()),
        ..usb::choice_of(d, std::slice::from_ref(d))
    }
}

/// The one of `cameras` a VM of the settings `c` is given, which has `mine` now, or why it is
/// given none. Nothing for a VM whose webcam is off. By `default`, `mine` stays the VM's for as
/// long as it is plugged in, whichever other camera is free.
fn pick(
    c: &VmConfig,
    cameras: &[Camera],
    mine: Option<&UsbDevice>,
) -> Option<Result<UsbDevice, String>> {
    let all = || cameras.iter().map(|k| k.device.clone()).collect::<Vec<_>>();
    Some(match &c.webcam {
        Webcam::Off => return None,
        Webcam::Device(u) => {
            let alike: Vec<&Camera> = cameras.iter().filter(|k| k.device.is(u)).collect();
            let has = |k: &&&Camera| mine.is_some_and(|m| k.device.is(m));
            let one = match alike[..] {
                [] => Err(format!("its own ({}) isn't plugged in", c.webcam)),
                [k] => Ok(k),
                _ => alike.iter().find(has).copied().ok_or_else(|| {
                    format!(
                        "{} webcams like its own ({}) are plugged in: choose one by its number \
                         (reims-ctl webcams)",
                        alike.len(),
                        c.webcam
                    )
                }),
            };
            one.and_then(|k| match (&k.kept, k.why()) {
                // The user's choice, which is taken from a program that uses it.
                (None | Some(Kept::Used(_) | Kept::Disk), _) | (_, None) => {
                    Ok(at_its_port(&k.device))
                }
                (_, Some(why)) => Err(why),
            })
        }
        Webcam::Default => {
            let mut rest = (cameras.iter()).filter(|k| !c.usb.iter().any(|u| k.device.is(u)));
            let first = rest.clone().next();
            let has = |k: &&Camera| mine.is_some_and(|m| k.device.is(m));
            let own = rest.clone().find(has);
            match (own.or_else(|| rest.find(|k| k.kept.is_none())), first) {
                (Some(k), _) => Ok(at_its_port(&k.device)),
                (None, None) => Err("no USB camera is plugged into this host".into()),
                (None, Some(k)) => {
                    let why = k.why().unwrap_or_default();
                    Err(match k.kept {
                        Some(Kept::Used(_) | Kept::Disk) => format!(
                            "{why}. To give it to the VM all the same, run reims-ctl set {} \
                             --webcam {}",
                            c.name,
                            Webcam::Device(usb::choice_of(&k.device, &all()))
                        ),
                        _ => why,
                    })
                }
            }
        }
    })
}

/// The file in a VM's directory that says which camera its QEMU was given last, as the settings
/// name one, and the process that starts the VM with it, 0 once that has ended ([`Starting`]). It
/// is the VM's claim on the camera ([`claimed`]).
const CLAIM: &str = ".reims-ctl-webcam";

/// The camera `vm`'s QEMU was given last, whether it runs or not. Only Linux is asked to give a
/// camera back to its driver (`usb::give_back`).
#[cfg(not(windows))]
pub fn last(vm: &Vm) -> Option<UsbDevice> {
    read_claim(&vm.dir).map(|(u, _)| u)
}

fn read_claim(dir: &std::path::Path) -> Option<(UsbDevice, i32)> {
    let text = std::fs::read_to_string(dir.join(CLAIM)).ok()?;
    let (camera, by) = text.trim().split_once(' ')?;
    let camera = Webcam::parse(camera).ok()?.pinned().cloned()?;
    Some((camera, by.parse().ok()?))
}

/// Writes a VM's claim on `camera`, for this process where it is `starting` the VM, or takes the
/// one it had away.
fn write_claim(dir: &std::path::Path, camera: Option<&UsbDevice>, starting: bool) {
    let file = dir.join(CLAIM);
    // Where it can't be written, the VM goes on without one, as another user's does.
    let _ = match camera {
        Some(u) => {
            let by = if starting { std::process::id() } else { 0 };
            std::fs::write(file, format!("{} {by}\n", Webcam::Device(u.clone())))
        }
        None => std::fs::remove_file(file),
    };
}

/// A start of the VM in this directory, until it drops: from then on the VM has the camera it
/// claimed ([`claimed`]) for as long as it runs, and not for as long as this process does, which
/// in the interface goes on after the VM has stopped.
pub struct Starting(pub std::path::PathBuf);

impl Drop for Starting {
    fn drop(&mut self) {
        if let Some((camera, by)) = read_claim(&self.0)
            && by == std::process::id() as i32
        {
            write_claim(&self.0, Some(&camera), false);
        }
    }
}

/// The camera `vm` has: the one its QEMU was given, while it runs, and from before QEMU runs,
/// while the command that starts it does. QEMU itself holds a camera only once the guest uses it,
/// and Windows doesn't say who has one.
pub fn claimed(vm: &Vm) -> Option<UsbDevice> {
    let (camera, by) = read_claim(&vm.dir)?;
    let starting = || by > 0 && crate::os::alive(by) && crate::hold::held(vm);
    (runtime::running(vm) || starting()).then_some(camera)
}

/// What each of this user's VMs but `vm` has that may be a camera: its webcam ([`claimed`]), and
/// the USB devices it was given by name, while it runs.
fn others(vm: Option<&Vm>) -> Vec<(String, UsbDevice)> {
    let vms = crate::vm::Registry::load().unwrap_or_default().vms;
    vms.iter()
        .filter(|e| vm.is_none_or(|v| v.dir != e.dir))
        .filter_map(|e| Vm::load(&e.dir).ok())
        .flat_map(|v| {
            let mut has = v.config.usb.clone();
            if !has.is_empty() && !runtime::running(&v) {
                has.clear();
            }
            has.extend(claimed(&v));
            let name = v.name().to_string();
            has.into_iter().map(move |u| (name.clone(), u))
        })
        .collect()
}

/// Held by one command at a time from its look at who has which camera to its own VM's claim, so
/// that two VMs started together don't both take the first. Nothing where the file can't be made
/// or locked.
fn choosing() -> Option<std::fs::File> {
    let dir = crate::paths::data_dir();
    std::fs::create_dir_all(&dir).ok()?;
    let file = std::fs::File::create(dir.join("webcam-lock")).ok()?;
    // A choice takes milliseconds. One that hangs doesn't keep the others from starting.
    for _ in 0..5 {
        if reims_restore::download::try_lock_let_go(&file).ok()? {
            return Some(file);
        }
    }
    None
}

/// The camera a start of `vm` on `host` would give its guest.
pub fn given(vm: &Vm, host: Host) -> Option<UsbDevice> {
    // Asks nothing of the host for a VM without one.
    if vm.config.webcam.is_off() || available(vm.config.profile, host).is_err() {
        return None;
    }
    pick(&vm.config, &look_here(Some(vm), None), None)?.ok()
}

/// The camera `vm` on `host` gets as its QEMU starts, or as it is given its devices again after a
/// suspend: the one it has, where it runs, else the one [`given`] says. The VM has it from now
/// ([`claimed`]).
pub fn take(vm: &Vm, host: Host) -> Option<UsbDevice> {
    if vm.config.webcam.is_off() || available(vm.config.profile, host).is_err() {
        write_claim(&vm.dir, None, false);
        return None;
    }
    let _choosing = choosing();
    let running = runtime::running(vm);
    let mine = running.then(|| claimed(vm)).flatten();
    let cameras = look_here(Some(vm), mine.as_ref());
    let camera = pick(&vm.config, &cameras, mine.as_ref()).and_then(Result::ok);
    write_claim(&vm.dir, camera.as_ref(), !running);
    camera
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
    let choice =
        |d: &HostDevice| Webcam::parse(&Webcam::Device(usb::choice_of(d, devices)).to_string());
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
    let running = runtime::running(vm);
    let mine = running.then(|| claimed(vm)).flatten();
    let cameras = look_here(Some(vm), mine.as_ref());
    said(c, &cameras, running, mine.as_ref())
        .into_iter()
        .collect()
}

/// [`problems`] among `cameras`, of a VM that is `running` or not, and has `mine`.
fn said(
    c: &VmConfig,
    cameras: &[Camera],
    running: bool,
    mine: Option<&UsbDevice>,
) -> Option<String> {
    let set = format!("reims-ctl set {} --webcam {}", c.name, c.webcam);
    let by_name = |k: &Camera| c.usb.iter().any(|u| k.device.is(u));
    if c.webcam == Webcam::Default && cameras.iter().any(by_name) {
        return None;
    }
    let picked = pick(c, cameras, mine)?;
    if let Some(u) = mine {
        if cameras.iter().any(|k| k.device.is(u)) {
            return None;
        }
        return Some(format!(
            "The VM's webcam ({}) isn't plugged in at port {}. Plugged in there, it is the \
             guest's again. At another port, it is from the VM's next start, or once you run \
             {set}.",
            u.id,
            u.port.as_deref().unwrap_or("it was at")
        ));
    }
    match picked {
        Ok(_) if !running => None,
        Ok(_) => Some(format!(
            "The guest has no webcam, as there was none for it when the VM started. There is one \
             now: {set} gives it to the guest."
        )),
        Err(why) => Some(format!(
            "The guest has no webcam: {why}. Once that has changed, the guest gets it at the VM's \
             next start, or in a running VM once you run {set}."
        )),
    }
}

/// Refuses to give the running `vm` the camera its settings pin, where another VM has it.
pub fn refuse_taken(vm: &Vm) -> Result<()> {
    let Some(u) = vm.config.webcam.pinned() else {
        return Ok(());
    };
    if !runtime::running(vm) {
        return Ok(());
    }
    let mine = claimed(vm);
    let cameras = look_here(Some(vm), mine.as_ref());
    let kept = (cameras.iter().filter(|k| k.device.is(u))).map(|k| (&k.device, &k.kept));
    if let [(d, Some(Kept::Vm(other)))] = kept.collect::<Vec<_>>()[..] {
        bail!(
            "{other} has the webcam {}: stop {other}, or turn its webcam off (reims-ctl set \
             {other} --webcam off), then try again",
            d.name
        );
    }
    Ok(())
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
/// happened, where anything did. No other USB device of the VM's is touched, one given by
/// extra arguments among them.
pub fn follow(vm: &Vm, host: Host) -> Result<Vec<String>> {
    if !runtime::running(vm) || available(vm.config.profile, host).is_err() {
        return Ok(Vec::new());
    }
    let name = vm.name();
    let mut q = qmp::Qmp::connect(&vm.qmp_socket(), Duration::from_secs(5)).with_context(|| {
        format!("{name}: saved for its next start, but its QEMU did not answer")
    })?;
    let _choosing = choosing();
    let mine = claimed(vm);
    let cameras = look_here(Some(vm), mine.as_ref());
    let shown = |u: &UsbDevice| cameras.iter().map(|k| &k.device).find(|d| d.is(u));
    // The one it had, where QEMU has it still. One given by name since stays.
    let had = mine.as_ref().map(usb::qemu_id);
    let by_name =
        (mine.as_ref().and_then(shown)).is_some_and(|d| vm.config.usb.iter().any(|u| d.is(u)));
    let has = usb::given(&mut q)?;
    let had: Vec<String> = had
        .filter(|id| has.contains(id) && !by_name)
        .into_iter()
        .collect();
    let new = pick(&vm.config, &cameras, mine.as_ref()).and_then(Result::ok);
    if new.as_ref().is_some_and(|u| had.contains(&usb::qemu_id(u))) {
        return Ok(Vec::new());
    }
    let mut said = Vec::new();
    if !had.is_empty() {
        usb::take_out_these(&mut q, &had)
            .with_context(|| format!("{name}: its webcam stays the guest's until the VM stops"))?;
        said.push(format!("{name}: its webcam is back with this host"));
    }
    write_claim(&vm.dir, new.as_ref(), false);
    let Some(new) = new else {
        return Ok(said);
    };
    let label = shown(&new).map_or(new.id.as_str(), |d| d.name.as_str());
    let gave = usb::give(&mut q, vm.config.profile, &new);
    if !matches!(gave, Ok(true)) {
        write_claim(&vm.dir, None, false);
    }
    said.push(match gave {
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

/// The rows of `reims-ctl webcams` among the host's `devices`, each with what keeps it from a VM
/// now, and which of them is `default`.
pub fn listed(devices: &[HostDevice]) -> (Vec<(Row, Option<String>)>, Option<usize>) {
    let shut = |d: &HostDevice| (!d.usable()).then(|| usb::unusable(d));
    let cameras = look(devices, None, &others(None), shut, usb::used_by);
    let first = cameras.iter().position(|k| k.kept.is_none());
    let rows = usb::rows(&[], &self::cameras(devices));
    let whys = cameras.iter().map(Camera::why);
    (rows.into_iter().zip(whys).collect(), first)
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

    /// `ds`'s cameras as a VM that has `mine` sees them, where the other VM `sonoma` has `other`.
    fn seen(ds: &[HostDevice], mine: Option<&str>, other: Option<&str>) -> Vec<Camera> {
        let device = |s: &str| Webcam::parse(s).unwrap().pinned().unwrap().clone();
        let others: Vec<_> = (other.map(|o| ("sonoma".to_string(), device(o))))
            .into_iter()
            .collect();
        look(ds, mine.map(device).as_ref(), &others, |_| None, |_| None)
    }

    /// The id QEMU gives the camera a VM of `webcam` that has `mine` gets of `cameras`, or why it
    /// gets none.
    fn picked(webcam: &str, cameras: &[Camera], mine: Option<&str>) -> Result<String, String> {
        let mut c = q35_vm().config;
        c.webcam = Webcam::parse(webcam).unwrap();
        let mine = mine.map(|m| Webcam::parse(m).unwrap().pinned().unwrap().clone());
        (pick(&c, cameras, mine.as_ref()).unwrap()).map(|u| usb::qemu_id(&u))
    }

    const FHD: &str = "usb-5986-1193-1-4";
    const DESK: &str = "usb-046d-0825-3-1";

    /// `default` is the first camera in the host's order that nothing keeps from the VM: not
    /// another VM of the user's, another program, the user's own right to it, or that it is a
    /// disk too.
    #[test]
    fn default_is_the_first_camera_that_is_free() {
        let ds = devices();
        let get = |k: &[Camera]| picked("default", k, None);
        assert_eq!(get(&seen(&ds, None, None)).unwrap(), FHD);
        assert_eq!(get(&seen(&ds, None, Some("5986:1193@1-4"))).unwrap(), DESK);
        let fhd = |d: &HostDevice| d.port == "1-4";
        let shut = |d: &HostDevice| fhd(d).then(|| "you can't open it".to_string());
        let used = |d: &HostDevice| fhd(d).then(|| "zoom".to_string());
        assert_eq!(get(&look(&ds, None, &[], shut, |_| None)).unwrap(), DESK);
        assert_eq!(get(&look(&ds, None, &[], |_| None, used)).unwrap(), DESK);
        let mut disk = ds.clone();
        disk[1].kinds.push("storage");
        assert_eq!(get(&seen(&disk, None, None)).unwrap(), DESK);
        #[cfg(not(windows))]
        {
            let mut held = ds.clone();
            held[1].held = true;
            assert_eq!(get(&seen(&held, None, None)).unwrap(), DESK);
            // The one its own QEMU has stays its own.
            let mine = Some("5986:1193@1-4");
            let own = picked("default", &seen(&held, mine, None), mine);
            assert_eq!(own.unwrap(), FHD);
        }
        // One the VM is given by name is not its webcam.
        let mut c = q35_vm().config;
        c.webcam = Webcam::Default;
        c.usb = vec![usb::choice_of(&ds[1], &ds)];
        let u = pick(&c, &seen(&ds, None, None), None).unwrap().unwrap();
        assert_eq!(usb::qemu_id(&u), DESK);
        // Where none is free, why the first isn't, and how to have one a program uses.
        let e = get(&look(&ds[..2], None, &[], |_| None, used)).unwrap_err();
        assert!(e.starts_with("zoom is using FHD Camera. "), "{e}");
        assert!(e.ends_with("--webcam 5986:1193"), "{e}");
        let e = get(&seen(&ds[..2], None, Some("5986:1193"))).unwrap_err();
        assert_eq!(e, "sonoma has FHD Camera");
        let e = get(&seen(&ds[..1], None, None)).unwrap_err();
        assert_eq!(e, "no USB camera is plugged into this host");
    }

    /// A VM that runs with one camera and is set to `default` keeps it, though another comes
    /// first and is free, and gets that one once its own is unplugged.
    #[test]
    fn default_stays_with_the_camera_the_vm_has() {
        let ds = devices();
        let mine = Some("046d:0825@3-1");
        let get = |ds: &[HostDevice]| picked("default", &seen(ds, mine, None), mine);
        assert_eq!(get(&ds).unwrap(), DESK);
        assert_eq!(get(&ds[..2]).unwrap(), FHD);
    }

    /// A webcam chosen by the user is given though a program uses it, and not where another VM
    /// has it.
    #[test]
    fn a_pinned_webcam_is_taken_from_a_program_and_not_from_a_vm() {
        let ds = devices();
        let used = |_: &HostDevice| Some("zoom".to_string());
        let k = look(&ds, None, &[], |_| None, used);
        assert_eq!(picked("046d:0825", &k, None).unwrap(), DESK);
        let k = seen(&ds, None, Some("046d:0825@3-1"));
        let e = picked("046d:0825", &k, None).unwrap_err();
        assert_eq!(e, "sonoma has Desk Webcam");
    }

    /// Two VMs started one after the other, or at once, don't get one camera: the first's claim
    /// is written before its QEMU runs, reads back as it was, and goes with its webcam.
    #[test]
    fn a_vm_claims_its_webcam() {
        let dir = std::env::temp_dir().join(format!("reims-ctl-camclaim-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_claim(&dir), None);
        let camera = at_its_port(&devices()[2]);
        write_claim(&dir, Some(&camera), true);
        let (claimed, by) = read_claim(&dir).unwrap();
        assert_eq!(usb::qemu_id(&claimed), DESK);
        assert_eq!(by, std::process::id() as i32);
        // The start has ended, and this process goes on.
        drop(Starting(dir.clone()));
        let (claimed, by) = read_claim(&dir).unwrap();
        assert_eq!((usb::qemu_id(&claimed).as_str(), by), (DESK, 0));
        write_claim(&dir, None, false);
        drop(Starting(dir.clone()));
        assert_eq!(read_claim(&dir), None);
        std::fs::write(dir.join(CLAIM), "default 1\n").unwrap();
        assert_eq!(read_claim(&dir), None);
        std::fs::remove_dir_all(&dir).unwrap();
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
        for (os, profile, gives) in [
            (Os::Linux, Profile::Q35X86_64, true),
            (Os::Linux, Profile::VmappleArm64, true),
            (Os::Windows, Profile::Q35X86_64, true),
            (Os::Windows, Profile::VmappleArm64, false),
            (Os::Mac, Profile::VmappleArm64, false),
        ] {
            assert_eq!(available(profile, host(os)).is_ok(), gives, "{os:?}");
        }
        assert!(pick(&q35_vm().config, &seen(&devices(), None, None), None).is_none());
    }

    /// The guest's webcam is one camera. QEMU is told its port, so another of its model is not
    /// taken in its place; one that isn't plugged in is not waited for, as QEMU would take any of
    /// its model for it; and of two alike, one pinned by its IDs alone is the one the VM has, and
    /// at a start neither.
    #[test]
    fn a_webcam_never_becomes_another_one_like_it() {
        let mut ds = devices();
        assert_eq!(choose("desk", &ds).unwrap().to_string(), "046d:0825");
        let u = at_its_port(&ds[2]);
        let arg = usb::device_arg(&u, "xhci.0").unwrap();
        assert!(arg.ends_with("hostbus=3,hostport=1"), "{arg}");
        let e = picked("046d:0825", &seen(&ds[..2], None, None), None).unwrap_err();
        assert_eq!(e, "its own (046d:0825) isn't plugged in");
        ds.push(device("046d:0825", "3-2", "Desk Webcam", &["camera"]));
        let k = seen(&ds, None, None);
        let e = picked("046d:0825", &k, None).unwrap_err();
        assert!(e.starts_with("2 webcams like its own (046d:0825)"), "{e}");
        let own = picked("046d:0825", &k, Some("046d:0825@3-1"));
        assert_eq!(own.unwrap(), DESK);
        assert_eq!(choose("3-2", &ds).unwrap().to_string(), "046d:0825@3-2");
        let other = picked("046d:0825@3-2", &k, None);
        assert_eq!(other.unwrap(), "usb-046d-0825-3-2");
    }

    /// What a guest without its webcam is told, before a start and while it runs, and nothing
    /// where it has one: why it has none, and how it gets it.
    #[test]
    fn a_missing_webcam_is_explained() {
        let ds = devices();
        let mut c = q35_vm().config;
        assert_eq!(said(&c, &seen(&[], None, None), false, None), None);
        for w in ["046d:0825", "default"] {
            c.webcam = Webcam::parse(w).unwrap();
            let set = format!("once you run reims-ctl set {} --webcam {w}.", c.name);
            let all = seen(&ds, None, None);
            assert_eq!(said(&c, &all, false, None), None);
            for running in [false, true] {
                let none = said(&c, &seen(&ds[..1], None, None), running, None).unwrap();
                assert!(none.contains("plugged in"), "{none}");
                assert!(none.ends_with(&set), "{none}");
            }
            // Plugged in while the VM ran.
            let late = said(&c, &all, true, None).unwrap();
            assert!(late.contains("There is one now"), "{late}");
            // The one it has, there and pulled out, with another of its model at another port.
            let desk = at_its_port(&ds[2]);
            let mine = Some("046d:0825@3-1");
            assert_eq!(said(&c, &seen(&ds, mine, None), true, Some(&desk)), None);
            let moved = [
                ds[0].clone(),
                device("046d:0825", "3-2", "Desk", &["camera"]),
            ];
            let gone = said(&c, &seen(&moved, mine, None), true, Some(&desk)).unwrap();
            assert!(gone.contains("isn't plugged in at port 3-1"), "{gone}");
            assert!(gone.ends_with(&set), "{gone}");
        }
        // A camera given by name is the guest's all the same.
        c.usb = vec![usb::choice_of(&ds[1], &ds)];
        assert_eq!(said(&c, &seen(&ds[..2], None, None), false, None), None);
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
