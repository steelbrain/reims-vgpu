//! Wireless, `create|set --wireless`, off unless given: a VM on a Linux host gets the host's Wi-Fi
//! and, an x86-64 one, its Bluetooth, which the host goes on using.
//!
//! - **Wi-Fi** is QEMU's `reims-wlan`, the guest's Wi-Fi card, which scans and joins with the
//!   host's radio through NetworkManager. The VM's network card stays, in its slot and with its
//!   MAC, on the same user networking, which both cards share ([`crate::qemu`]): QEMU takes the
//!   network card's link down while the guest is joined to a Wi-Fi network and gives it back 5 s
//!   after that ends, so a guest on no Wi-Fi network has its wired one.
//! - **Bluetooth** is QEMU's `usb-reims-bt`, a USB adapter whose radio is the host's, through the
//!   host's sharing service ([`crate::bluetooth_sharing`]). macOS takes it for the Mac's own by
//!   three names of its NVRAM, which each start writes ([`crate::opencore::match_bluetooth`]). Its
//!   address is the host adapter's, kept from one start to the next ([`bluetooth_address`]).
//!
//! A VM gets each half where the host has it ([`Halves`]). `create` and `set` refuse the toggle
//! only where neither can be had ([`Refusal`]); a start never does: it leaves out what is
//! missing and says so ([`left_out`]), as the host's radios, NetworkManager, the session that
//! starts the VM and the sharing service can all change after the toggle was set.
//!
//! NetworkManager is asked through `nmcli` in its terse form (`-t`), whose values are its own
//! names, in the C locale ([`nmcli`]), and by what QEMU's card needs of it
//! (`reims_vgpu_wireless::station::network_manager`): a radio it manages, and polkit's plain yes
//! for this session ([`NETWORK_CONTROL`], [`SCAN`]), which an active session at the host's seat
//! has and one over SSH does not.

use crate::bluetooth_address::{self, Address};
use crate::bluetooth_sharing::{self, State};
use crate::host::{Host, Os, Profile};
use crate::vm::{Graphics, Vm};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// NetworkManager's polkit action for activating and deactivating its connections.
const NETWORK_CONTROL: &str = "org.freedesktop.NetworkManager.network-control";
/// Its polkit action for a scan. An older NetworkManager has none, and lets every session scan.
const SCAN: &str = "org.freedesktop.NetworkManager.wifi.scan";

/// QEMU's Wi-Fi card.
pub const WIFI_DEVICE: &str = "reims-wlan";
/// QEMU's Bluetooth adapter.
pub const BLUETOOTH_DEVICE: &str = "usb-reims-bt";

/// Why a VM has no Wi-Fi of the host's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoWifi {
    /// The VM's network is off.
    NetworkOff,
    /// `nmcli` is not installed.
    NoNetworkManager,
    /// NetworkManager does not run.
    NotRunning,
    /// It did not answer within [`NMCLI_WAIT`].
    NoAnswer,
    /// NetworkManager manages no Wi-Fi radio.
    NoRadio,
    /// polkit does not give this session [`NETWORK_CONTROL`] and [`SCAN`] without a password.
    NotPermitted,
    /// QEMU has no [`WIFI_DEVICE`] on the host's radio.
    OldQemu,
}

impl std::fmt::Display for NoWifi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let old;
        f.write_str(match self {
            NoWifi::NetworkOff => "the VM's network is off, which its Wi-Fi uses too",
            NoWifi::NoNetworkManager => {
                "it goes through NetworkManager, which this host doesn't have"
            }
            NoWifi::NotRunning => "NetworkManager doesn't run on this host",
            NoWifi::NoAnswer => "NetworkManager doesn't answer on this host",
            NoWifi::NoRadio => "NetworkManager manages no Wi-Fi radio on this host",
            NoWifi::NotPermitted => {
                "NetworkManager doesn't let this session change the host's networks without a \
                 password, as over SSH: start the VM from the host's own desktop"
            }
            NoWifi::OldQemu => {
                old = old_qemu();
                &old
            }
        })
    }
}

/// Why a VM has no Bluetooth of the host's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoBluetooth {
    /// The VM is an arm64 one: the names by which macOS takes the adapter for the Mac's own are
    /// written to an OpenCore image, which it has none of, and no arm64 guest has used one.
    Arm64,
    /// The host has no Bluetooth adapter.
    NoAdapter,
    /// The host's sharing service is not installed.
    NotInstalled,
    /// It is another user's.
    AnotherUsers,
    /// It is installed, and nothing listens for a VM.
    NotListening,
    /// QEMU has no [`BLUETOOTH_DEVICE`].
    OldQemu,
}

impl NoBluetooth {
    /// Whether the user can still have it, by the sharing service's one installation.
    pub fn is_the_services(self) -> bool {
        matches!(
            self,
            NoBluetooth::NotInstalled | NoBluetooth::AnotherUsers | NoBluetooth::NotListening
        )
    }
}

impl std::fmt::Display for NoBluetooth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let install = bluetooth_sharing::INSTALL;
        match self {
            NoBluetooth::Arm64 => f.write_str("arm64 VMs don't have it yet"),
            NoBluetooth::NoAdapter => f.write_str("this host has no Bluetooth adapter"),
            NoBluetooth::NotInstalled => write!(
                f,
                "this host's Bluetooth sharing service isn't installed: {install} installs it"
            ),
            NoBluetooth::AnotherUsers => write!(
                f,
                "this host's Bluetooth sharing service is another user's: {install} makes it yours instead"
            ),
            NoBluetooth::NotListening => write!(
                f,
                "this host's Bluetooth sharing service is installed, but {}",
                bluetooth_sharing::NOT_LISTENING
            ),
            NoBluetooth::OldQemu => f.write_str(&old_qemu()),
        }
    }
}

/// What to do about a QEMU from before wireless.
fn old_qemu() -> String {
    let again = crate::install::run_install_again();
    format!("this QEMU is from before reims-vgpu had it: {again}")
}

/// Why a VM can't have wireless at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The host is not Linux.
    NotLinux,
    /// The VM is on VMware SVGA, whose OpenCore image has none of reims-vgpu's macOS drivers: the
    /// Wi-Fi card's is one of them, and RgfxGate, another, is what has macOS take the Bluetooth
    /// adapter as it is.
    VmwareSvga,
    /// Neither half can be had.
    Neither(NoWifi, NoBluetooth),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const GIVES: &str = "wireless gives a VM this host's Wi-Fi and Bluetooth";
        match self {
            Refusal::NotLinux => write!(
                f,
                "{GIVES}, and only Linux hosts have it yet, as it goes through Linux's \
                 NetworkManager and Bluetooth"
            ),
            Refusal::VmwareSvga => write!(
                f,
                "{GIVES} through reims-vgpu's macOS drivers, which a VM on VMware SVGA doesn't \
                 have: --graphics reims-vgpu gives it those"
            ),
            Refusal::Neither(wifi, bluetooth) => write!(
                f,
                "{GIVES}, and neither can be had here. Wi-Fi: {wifi}. Bluetooth: {bluetooth}"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

/// What of the host's a VM with wireless on gets, and why not the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Halves {
    pub wifi: Result<(), NoWifi>,
    pub bluetooth: Result<(), NoBluetooth>,
}

/// The devices of a VM's QEMU command that give it the host's ([`crate::qemu::Ctx`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Given {
    pub wifi: bool,
    pub bluetooth: bool,
}

/// What one `nmcli` run answered ([`nmcli`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Answer {
    /// `nmcli` is not on the PATH.
    NotInstalled,
    /// It ran and failed, as it does where NetworkManager does not run, or could not be run.
    Failed,
    /// It did not end within [`NMCLI_WAIT`].
    Late,
    /// It ran and said this on its standard output.
    Said(String),
}

/// How long NetworkManager may take to answer: it does in some milliseconds, and one that hangs
/// would hold a VM's start.
const NMCLI_WAIT: Duration = Duration::from_secs(2);

/// Runs `nmcli` with `args` in the C locale, and what it answered. It only reads.
fn nmcli(args: &[&str]) -> Answer {
    let mut nmcli = Command::new("nmcli");
    answer(nmcli.args(args).env("LC_ALL", "C"), NMCLI_WAIT)
}

/// Runs `command`, which says less than a pipe holds, for as long as `wait`, and what it answered.
fn answer(command: &mut Command, wait: Duration) -> Answer {
    let spawned = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();
    let mut child = match spawned {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Answer::NotInstalled,
        Err(_) => return Answer::Failed,
        Ok(child) => child,
    };
    let until = Instant::now() + wait;
    while matches!(child.try_wait(), Ok(None)) {
        if Instant::now() > until {
            let _ = child.kill();
            let _ = child.wait();
            return Answer::Late;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    match child.wait_with_output() {
        Ok(o) if o.status.success() => Answer::Said(String::from_utf8_lossy(&o.stdout).into()),
        _ => Answer::Failed,
    }
}

/// How the host answers what [`halves_with`] asks of it.
struct Asks<'a> {
    nmcli: &'a dyn Fn(&[&str]) -> Answer,
    /// Whether it has a Bluetooth adapter.
    adapter: &'a dyn Fn() -> bool,
    /// How its sharing service stands.
    sharing: &'a dyn Fn() -> State,
    /// Whether the VM's QEMU has a device with a property of these names.
    qemu_has: &'a dyn Fn(&str, &str) -> bool,
}

/// What a VM of `profile` on `graphics` on `host`, whose network is on where `network_on`, would
/// get of the host's, or why wireless is not for it. The host is asked nothing in the second case.
fn halves(
    profile: Profile,
    graphics: Graphics,
    network_on: bool,
    host: Host,
) -> Result<Halves, Refusal> {
    let files = bluetooth_sharing::Files::host();
    let qemu = crate::install::qemu_binary(profile).ok();
    let asks = Asks {
        nmcli: &nmcli,
        adapter: &|| files.has_adapter(),
        sharing: &|| files.state(),
        // Without a QEMU the start fails on that.
        qemu_has: &|device, property| {
            qemu.as_ref().is_none_or(|q| {
                crate::install::device_has_property(q, device, property) == Some(true)
            })
        },
    };
    halves_with(profile, graphics, network_on, host, &asks)
}

/// [`halves`], the host answering through `asks`.
fn halves_with(
    profile: Profile,
    graphics: Graphics,
    network_on: bool,
    host: Host,
    asks: &Asks,
) -> Result<Halves, Refusal> {
    if host.os != Os::Linux {
        return Err(Refusal::NotLinux);
    }
    if graphics != Graphics::ReimsVgpu {
        return Err(Refusal::VmwareSvga);
    }
    let wifi = || {
        if !network_on {
            return Err(NoWifi::NetworkOff);
        }
        if !(asks.qemu_has)(WIFI_DEVICE, "wired") {
            return Err(NoWifi::OldQemu);
        }
        radio(asks.nmcli)
    };
    let bluetooth = || {
        if profile == Profile::VmappleArm64 {
            return Err(NoBluetooth::Arm64);
        }
        if !(asks.adapter)() {
            return Err(NoBluetooth::NoAdapter);
        }
        if !(asks.qemu_has)(BLUETOOTH_DEVICE, "address") {
            return Err(NoBluetooth::OldQemu);
        }
        match (asks.sharing)() {
            State::Ready => Ok(()),
            State::NotInstalled => Err(NoBluetooth::NotInstalled),
            State::AnotherUsers => Err(NoBluetooth::AnotherUsers),
            State::NotListening => Err(NoBluetooth::NotListening),
        }
    };
    Ok(Halves {
        wifi: wifi(),
        bluetooth: bluetooth(),
    })
}

/// Whether the host's NetworkManager gives this session a radio: whether it runs, then whether it
/// manages one, then whether polkit lets the session use it.
fn radio(nmcli: &dyn Fn(&[&str]) -> Answer) -> Result<(), NoWifi> {
    match nmcli(&["-t", "-f", "RUNNING", "general"]) {
        Answer::NotInstalled => return Err(NoWifi::NoNetworkManager),
        Answer::Late => return Err(NoWifi::NoAnswer),
        Answer::Said(s) if s.trim() == "running" => {}
        _ => return Err(NoWifi::NotRunning),
    }
    match nmcli(&["-t", "-f", "TYPE,STATE", "device"]) {
        Answer::Said(s) if has_managed_radio(&s) => {}
        Answer::Late => return Err(NoWifi::NoAnswer),
        _ => return Err(NoWifi::NoRadio),
    }
    let asked = ["-t", "-f", "PERMISSION,VALUE", "general", "permissions"];
    let Answer::Said(permissions) = nmcli(&asked) else {
        return Err(NoWifi::NotPermitted);
    };
    let control = permission(&permissions, NETWORK_CONTROL) == Some("yes");
    let scan = matches!(
        permission(&permissions, SCAN),
        None | Some("yes" | "unknown")
    );
    if control && scan {
        Ok(())
    } else {
        Err(NoWifi::NotPermitted)
    }
}

/// Whether `nmcli -t -f TYPE,STATE device`'s output `out` lists a Wi-Fi device NetworkManager
/// manages: one of type `wifi` in any state but `unmanaged`, a radio switched off among them,
/// whose state is `unavailable`.
fn has_managed_radio(out: &str) -> bool {
    out.lines().any(|l| {
        l.split_once(':')
            .is_some_and(|(kind, state)| kind == "wifi" && state.trim() != "unmanaged")
    })
}

/// The value `nmcli -t -f PERMISSION,VALUE general permissions`'s output `out` gives polkit's
/// `action`: `yes`, `no`, `auth` or `unknown`.
fn permission<'a>(out: &'a str, action: &str) -> Option<&'a str> {
    out.lines().find_map(|l| {
        let (name, value) = l.split_once(':')?;
        (name == action).then(|| value.trim())
    })
}

/// Refuses wireless for a VM of `profile` on `graphics` on `host`, whose network is on where
/// `network_on`, where it can have neither half: at its create, or as it is turned on
/// ([`check_vm`]). A Bluetooth adapter whose sharing service is not there yet is one the VM can
/// have.
pub fn check(
    profile: Profile,
    graphics: Graphics,
    network_on: bool,
    host: Host,
) -> Result<(), Refusal> {
    refused(halves(profile, graphics, network_on, host)?)
}

/// [`check`] of `vm`, as wireless is turned on in its settings.
pub fn check_vm(vm: &Vm, host: Host) -> Result<(), Refusal> {
    refused(halves_of(vm, host)?)
}

/// [`check`]'s refusal of what the host answered.
fn refused(halves: Halves) -> Result<(), Refusal> {
    match (halves.wifi, halves.bluetooth) {
        (Err(wifi), Err(bluetooth)) if !bluetooth.is_the_services() => {
            Err(Refusal::Neither(wifi, bluetooth))
        }
        _ => Ok(()),
    }
}

/// What `vm` would get of `host`'s with wireless on.
fn halves_of(vm: &Vm, host: Host) -> Result<Halves, Refusal> {
    let c = &vm.config;
    halves(c.profile, c.graphics(), c.network.enabled, host)
}

/// [`halves_of`]; None with wireless off.
fn of(vm: &Vm, host: Host) -> Option<Result<Halves, Refusal>> {
    vm.config.wireless.then(|| halves_of(vm, host))
}

/// The devices a start of `vm` on `host` gives it.
pub fn given(vm: &Vm, host: Host) -> Given {
    match of(vm, host) {
        Some(Ok(halves)) => Given {
            wifi: halves.wifi.is_ok(),
            bluetooth: halves.bluetooth.is_ok(),
        },
        _ => Given::default(),
    }
}

/// The address of the host's adapter that a VM's Bluetooth adapter is linked to, where the host
/// says it.
pub fn host_address() -> Option<Address> {
    bluetooth_sharing::Files::host().shared_address(&bluetooth_address::of_controller)
}

/// Whether `qemu`'s Bluetooth adapter takes the address it has from a file
/// ([`bluetooth_address`]): an older one does not, and has the host adapter's only while linked.
pub fn takes_address(qemu: &Path) -> bool {
    let property = bluetooth_address::PROPERTY;
    crate::install::device_has_property(qemu, BLUETOOTH_DEVICE, property) == Some(true)
}

/// The file QEMU's Bluetooth adapter has its address from at a start of `vm` on `qemu`, which gives
/// it one where `bluetooth`: None where `qemu`'s takes none, or none is kept and the host says
/// none, which the start would keep ([`crate::runtime::prepare`]).
pub fn address_file(vm: &Vm, bluetooth: bool, qemu: &Path) -> Option<PathBuf> {
    let has = bluetooth
        && takes_address(qemu)
        && (bluetooth_address::kept_text(vm).is_some() || host_address().is_some());
    has.then(|| bluetooth_address::file(vm))
}

/// Whether `vm` would have Bluetooth but for the host's sharing service.
pub fn lacks_the_service(vm: &Vm, host: Host) -> bool {
    let bluetooth = of(vm, host).and_then(|halves| halves.ok()?.bluetooth.err());
    bluetooth.is_some_and(NoBluetooth::is_the_services)
}

/// Whether `vm` would have Bluetooth but for that service, which the user can install.
pub fn can_install_the_service(vm: &Vm, host: Host) -> bool {
    lacks_the_service(vm, host) && bluetooth_sharing::installable(host).is_ok()
}

/// What `vm`, with wireless on, does without on `host`, a sentence each; and that the host's
/// sharing service is an older install's. An answer is kept for a few seconds: the interface asks
/// each second of the VM it shows, and it takes three runs of `nmcli`.
pub fn left_out(vm: &Vm, host: Host) -> Vec<String> {
    const KEPT_FOR: Duration = Duration::from_secs(5);
    type Kept = (Instant, String, (bool, Graphics), Vec<String>);
    static KEPT: Mutex<Option<Kept>> = Mutex::new(None);
    if !vm.config.wireless {
        return Vec::new();
    }
    let settings = (vm.config.network.enabled, vm.config.graphics());
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((at, name, of_settings, said)) = &*kept
        && at.elapsed() < KEPT_FOR
        && name == vm.name()
        && *of_settings == settings
    {
        return said.clone();
    }
    let said = match of(vm, host) {
        Some(Ok(halves)) => {
            let renewal = halves.bluetooth.is_ok().then(bluetooth_sharing::renewal);
            let mut said = missing(halves);
            said.extend(arm64_macos(vm.config.profile, halves));
            said.extend(renewal.flatten());
            said
        }
        Some(Err(refusal)) => vec![format!("No Wi-Fi or Bluetooth of this host's: {refusal}")],
        None => Vec::new(),
    };
    *kept = Some((Instant::now(), vm.name().into(), settings, said.clone()));
    said
}

/// What an arm64 VM with the Wi-Fi card is told of the macOS it needs, as reims-ctl does not know
/// which one the VM has now: the one its driver starts on (guest/wlan/src/RwlnBuild.hpp).
const ARM64_MACOS: &str = "Its Wi-Fi card works in macOS 26.6.2 only. macOS 27 and the others have \
                           no driver for it yet: they show no Wi-Fi and stay on the wired network";

/// The halves a VM does without, a sentence each.
fn missing(halves: Halves) -> Vec<String> {
    let wifi = halves.wifi.err().map(|no| format!("No Wi-Fi: {no}"));
    let bluetooth = (halves.bluetooth.err()).map(|no| format!("No Bluetooth: {no}"));
    wifi.into_iter().chain(bluetooth).collect()
}

/// [`ARM64_MACOS`], for a VM of `profile` that has the card.
fn arm64_macos(profile: Profile, halves: Halves) -> Option<String> {
    (profile == Profile::VmappleArm64 && halves.wifi.is_ok()).then(|| ARM64_MACOS.into())
}

/// The address `n` after the VM's network card's `mac`, in its last byte alone, as a Mac's Wi-Fi
/// and Bluetooth have addresses beside each other: 1 for its Wi-Fi card, 2 for its Bluetooth
/// adapter. So they stay the VM's own from one start to the next, and nothing more is saved.
pub fn address(mac: &str, n: u8) -> String {
    let split = mac.len().saturating_sub(2);
    let last = mac
        .get(split..)
        .and_then(|h| u8::from_str_radix(h, 16).ok());
    let first = mac.get(..split).unwrap_or_default().replace('-', ":");
    format!("{first}{:02x}", last.unwrap_or(0).wrapping_add(n))
}

#[cfg(test)]
mod tests;
