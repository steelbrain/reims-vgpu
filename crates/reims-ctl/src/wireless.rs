//! Wireless, `create|set --wireless`, off unless given: a VM on a Linux host gets the host's Wi-Fi
//! and, an x86-64 one, its Bluetooth, which the host goes on using. An x86-64 VM on a Windows host
//! gets its Wi-Fi.
//!
//! - **Wi-Fi** is QEMU's `reims-wlan`, the guest's Wi-Fi card, which scans and joins with the
//!   host's radio, on Linux through NetworkManager and on Windows through its own Wi-Fi service
//!   ([`radio_of`]). The VM's network card stays, in its slot and with its MAC, on the same user
//!   networking, which both cards share ([`crate::qemu`]): QEMU takes the network card's link down
//!   while the guest is joined to a Wi-Fi network and gives it back 5 s after that ends, so a guest
//!   on no Wi-Fi network has its wired one.
//! - **Bluetooth** is QEMU's `usb-reims-bt`, a USB adapter whose radio is the host's, through the
//!   host's sharing service ([`crate::bluetooth_sharing`]). macOS takes it for the Mac's own by
//!   three names of its NVRAM, which each start writes ([`crate::opencore::match_bluetooth`]). Its
//!   address is the host adapter's, kept from one start to the next ([`bluetooth_address`]), and
//!   macOS 15.7, 15.8 and 26 use its advertising sets where it has some
//!   ([`crate::bluetooth_advertising`]).
//! - **AirDrop** comes with the two where the host's Wi-Fi card can do it ([`crate::airdrop`]).
//!
//! A VM gets each half where the host has it ([`Halves`]). `create` and `set` refuse the toggle
//! only where neither can be had ([`Refusal`]); a start never does: it leaves out what is
//! missing and says so ([`left_out`]), as the host's radios, NetworkManager, the session that
//! starts the VM and the sharing service can all change after the toggle was set.
//!
//! NetworkManager is asked through `nmcli` in its terse form (`-t`), whose values are its own
//! names, in the C locale ([`nmcli`]), and by what QEMU's card needs of it
//! (`reims_vgpu_wireless::station::network_manager`): a radio it manages, and polkit's plain yes
//! for QEMU ([`NETWORK_CONTROL`], [`SCAN`]). polkit judges a program by the login session it is in,
//! and by NetworkManager's defaults says yes to one at the host's seat and asks one over SSH for a
//! password. A program in no session, as one under the user's systemd manager is, it judges by the
//! user's main session: the desktop's where there is one. QEMU may run there while reims-ctl runs
//! in an SSH session ([`crate::runtime::launch`]), so polkit is asked of the place QEMU will run in
//! ([`as_qemu`]).
//!
//! Windows is asked whether its Wi-Fi service runs and lists an adapter
//! ([`crate::os::wifi_adapters`]). From Windows 11 24H2 on it shows a program the networks near the
//! PC only with the user's yes to its location, which it asks once for each program. So reims-ctl
//! never looks for networks itself, which would have Windows ask about reims-ctl and not QEMU: it
//! says beforehand that Windows may ask ([`told_once`]), and a VM without the yes keeps its card,
//! whose every scan asks Windows again, with a sentence on where the switch is ([`no_networks`]).

use crate::airdrop::{self, AirDrop};
use crate::bluetooth_address::{self, Address};
use crate::bluetooth_sharing::{self, State};
use crate::host::{Host, Os, Profile};
use crate::macos::Macos;
use crate::prebuilt::WifiDrivers;
use crate::qemu::Invocation;
use crate::runtime::UserManager;
use crate::vm::{Graphics, UsbDevice, Vm};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// NetworkManager's polkit action for activating and deactivating its connections.
pub(crate) const NETWORK_CONTROL: &str = "org.freedesktop.NetworkManager.network-control";
/// Its polkit action for a scan. An older NetworkManager has none, and lets every session scan.
pub(crate) const SCAN: &str = "org.freedesktop.NetworkManager.wifi.scan";
/// Its polkit action for saving a connection every user of the host may use.
pub(crate) const SAVE_FOR_ALL: &str = "org.freedesktop.NetworkManager.settings.modify.system";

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
    /// polkit does not give this session, in which QEMU would run, [`NETWORK_CONTROL`] and
    /// [`SCAN`] without a password.
    NotPermitted,
    /// It does not give them to the user's systemd manager, under which QEMU would run: the user
    /// is not logged in at the host.
    NobodyAtTheComputer,
    /// Windows has no Wi-Fi service, as a Windows Server without its feature.
    NoService,
    /// Windows' Wi-Fi service does not run, or does not answer.
    ServiceOff,
    /// Windows' Wi-Fi service lists no adapter.
    NoAdapter,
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
            NoWifi::NobodyAtTheComputer => {
                "NetworkManager lets a VM change the host's networks only while you are logged in \
                 at the computer itself: log in there, then start the VM again"
            }
            NoWifi::NoService => {
                "this Windows has no Wi-Fi service: a Windows Server has it once its Wireless LAN \
                 Service feature is added"
            }
            NoWifi::ServiceOff => {
                "Windows' Wi-Fi service, WLAN AutoConfig, doesn't run: start it in Windows' Services"
            }
            NoWifi::NoAdapter => {
                "Windows lists no Wi-Fi adapter on this PC: plug one in, or turn it on in Windows' \
                 Device Manager"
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
    /// The host is Windows, which gives no program its adapter.
    Windows,
    /// The host has no Bluetooth adapter.
    NoAdapter,
    /// The host's sharing service is not installed.
    NotInstalled,
    /// It is another user's.
    AnotherUsers,
    /// It is installed, and nothing listens for a VM.
    NotListening,
    /// The host has no systemd to install it for, and the user does not run it by hand.
    NoSystemd,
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
            NoBluetooth::Windows => {
                f.write_str("on a Windows host, wireless gives a VM Wi-Fi only")
            }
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
            NoBluetooth::NoSystemd => write!(
                f,
                "this host's Bluetooth sharing service isn't running: {}",
                bluetooth_sharing::BY_HAND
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
    /// The host is neither Linux nor Windows.
    OtherHost,
    /// The VM is an arm64 one on a Windows host, where none has run with it.
    Arm64,
    /// The VM is on VMware SVGA, whose OpenCore image has none of reims-vgpu's macOS drivers: the
    /// Wi-Fi card's is one of them, and RgfxGate, another, is what has macOS take the Bluetooth
    /// adapter as it is.
    VmwareSvga,
    /// Neither half can be had.
    Neither(NoWifi, NoBluetooth),
    /// The host is Windows, and its Wi-Fi, the one half it gives, can't be had.
    NoWifi(NoWifi),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const GIVES: &str = "wireless gives a VM this host's Wi-Fi and Bluetooth";
        match self {
            Refusal::OtherHost => {
                write!(f, "{GIVES}, and only Linux and Windows hosts have it yet")
            }
            Refusal::Arm64 => {
                write!(
                    f,
                    "{GIVES}, and on a Windows host only x86-64 VMs have it yet"
                )
            }
            Refusal::VmwareSvga => write!(
                f,
                "{GIVES} through reims-vgpu's macOS drivers, which a VM on VMware SVGA doesn't \
                 have: --graphics reims-vgpu gives it those"
            ),
            Refusal::Neither(wifi, bluetooth) => write!(
                f,
                "{GIVES}, and neither can be had here. Wi-Fi: {wifi}. Bluetooth: {bluetooth}"
            ),
            Refusal::NoWifi(wifi) => write!(
                f,
                "wireless gives a VM this host's Wi-Fi, which can't be had here: {wifi}"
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
    /// AWDL on the Wi-Fi card, which is AirDrop's way ([`crate::airdrop`]).
    pub airdrop: bool,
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

/// What `nmcli` is asked for polkit's answers. It lists them, and never has polkit ask the user.
const PERMISSIONS: [&str; 5] = ["-t", "-f", "PERMISSION,VALUE", "general", "permissions"];

/// How long NetworkManager may take to answer: it does in some milliseconds, and one that hangs
/// would hold a VM's start.
const NMCLI_WAIT: Duration = Duration::from_secs(2);

/// Runs `nmcli` with `args` in the C locale, and what it answered. It only reads.
fn nmcli(args: &[&str]) -> Answer {
    let mut nmcli = Command::new("nmcli");
    answer(nmcli.args(args).env("LC_ALL", "C"), NMCLI_WAIT)
}

/// [`nmcli`], asked for [`PERMISSIONS`] from where a start now would run QEMU ([`as_qemu`]), or
/// from here where that can't be. An answer from a scope is kept for some seconds: the interface
/// asks again and again, and each scope is a line in the user's journal.
fn nmcli_as_qemu(args: &[&str]) -> Answer {
    const KEPT_FOR: Duration = Duration::from_secs(30);
    static KEPT: Mutex<Option<(Instant, String)>> = Mutex::new(None);
    if args != PERMISSIONS {
        return nmcli(args);
    }
    let manager = UserManager::current();
    if !manager.takes_in() {
        return nmcli(args);
    }
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((at, said)) = &*kept
        && at.elapsed() < KEPT_FOR
    {
        return Answer::Said(said.clone());
    }
    match answer(&mut as_qemu(args, manager), NMCLI_WAIT) {
        Answer::Said(said) => {
            *kept = Some((Instant::now(), said.clone()));
            Answer::Said(said)
        }
        _ => nmcli(args),
    }
}

/// `nmcli` with `args`, run where a start would run QEMU on a host whose user manager is `manager`:
/// in a systemd user scope where reims-ctl is outside that manager and QEMU would not be, and as
/// reims-ctl's own child elsewhere, where polkit judges the two alike.
fn as_qemu(args: &[&str], manager: UserManager) -> Command {
    let nmcli = Invocation {
        program: "nmcli".into(),
        args: args.iter().map(|&a| a.to_owned()).collect(),
        env: vec![("LC_ALL".into(), "C".into())],
        unset: Vec::new(),
        dirs: Vec::new(),
    };
    match manager.takes_in() {
        true => crate::runtime::in_scope(nmcli, Vec::new(), manager.systemd_run),
        false => nmcli,
    }
    .command()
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
            crate::ask::end_within(&mut child, Duration::ZERO);
            return Answer::Late;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    #[expect(clippy::disallowed_methods, reason = "it has ended")]
    match child.wait_with_output() {
        Ok(o) if o.status.success() => Answer::Said(String::from_utf8_lossy(&o.stdout).into()),
        _ => Answer::Failed,
    }
}

/// How the host answers what [`halves_with`] asks of it.
struct Asks<'a> {
    nmcli: &'a dyn Fn(&[&str]) -> Answer,
    /// Whether QEMU would run under the user's systemd manager ([`UserManager::has_qemu`]).
    under_manager: &'a dyn Fn() -> bool,
    /// How many Wi-Fi adapters Windows lists, or its error ([`crate::os::wifi_adapters`]).
    adapters: &'a dyn Fn() -> Result<u32, u32>,
    /// Whether it has a Bluetooth adapter.
    adapter: &'a dyn Fn() -> bool,
    /// How its sharing service stands.
    sharing: &'a dyn Fn() -> State,
    /// Whether the VM's QEMU has a device with a property of these names.
    qemu_has: &'a dyn Fn(&str, &str) -> bool,
    /// Whether the VM's QEMU has a [`WIFI_DEVICE`] that takes this radio.
    takes_radio: &'a dyn Fn(&str) -> bool,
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
        nmcli: &nmcli_as_qemu,
        under_manager: &|| UserManager::current().has_qemu(),
        adapters: &crate::os::wifi_adapters,
        adapter: &|| files.has_adapter(),
        sharing: &|| files.state(),
        // Without a QEMU the start fails on that.
        qemu_has: &|device, property| {
            qemu.as_ref().is_none_or(|q| {
                crate::install::device_has_property(q, device, property) == Some(true)
            })
        },
        takes_radio: &|radio| {
            qemu.as_ref().is_none_or(|q| {
                crate::install::device_property_says(q, WIFI_DEVICE, "radio", radio) == Some(true)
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
    let windows = host.os == Os::Windows;
    if !gives_wireless(profile, host.os) {
        return Err(match windows {
            true => Refusal::Arm64,
            false => Refusal::OtherHost,
        });
    }
    if graphics != Graphics::ReimsVgpu {
        return Err(Refusal::VmwareSvga);
    }
    let wifi = || {
        if !network_on {
            return Err(NoWifi::NetworkOff);
        }
        if windows {
            if !(asks.takes_radio)(radio_of(host.os)) {
                return Err(NoWifi::OldQemu);
            }
            return windows_radio((asks.adapters)());
        }
        if !(asks.qemu_has)(WIFI_DEVICE, "wired") {
            return Err(NoWifi::OldQemu);
        }
        radio(asks.nmcli, asks.under_manager)
    };
    let bluetooth = || {
        if profile == Profile::VmappleArm64 {
            return Err(NoBluetooth::Arm64);
        }
        if windows {
            return Err(NoBluetooth::Windows);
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
            State::NoSystemd => Err(NoBluetooth::NoSystemd),
        }
    };
    Ok(Halves {
        wifi: wifi(),
        bluetooth: bluetooth(),
    })
}

/// Whether a host of `os` gives a VM of `profile` any of its wireless.
pub fn gives_wireless(profile: Profile, os: Os) -> bool {
    match os {
        Os::Linux => true,
        Os::Windows => profile == Profile::Q35X86_64,
        Os::Mac | Os::Other => false,
    }
}

/// What a VM of `profile` with wireless on has of a host of `os`, as its summary says it.
pub fn gives(profile: Profile, os: Os) -> &'static str {
    match (profile, os) {
        (Profile::VmappleArm64, _) | (_, Os::Windows) => "this host's Wi-Fi",
        _ => "this host's Wi-Fi and Bluetooth",
    }
}

/// The `radio` that has QEMU's [`WIFI_DEVICE`] use the Wi-Fi of a host of `os`.
pub fn radio_of(os: Os) -> &'static str {
    match os {
        Os::Windows => "native-wifi",
        _ => "network-manager",
    }
}

/// Whether Windows has a radio for a VM, by how many adapters its Wi-Fi service lists or the error
/// it gave ([`crate::os::wifi_adapters`]). One that is switched off is listed too: the guest has
/// networks once it is on again.
fn windows_radio(adapters: Result<u32, u32>) -> Result<(), NoWifi> {
    /// ERROR_MOD_NOT_FOUND.
    const NO_SERVICE: u32 = 126;
    match adapters {
        Ok(0) => Err(NoWifi::NoAdapter),
        Ok(_) => Ok(()),
        Err(NO_SERVICE) => Err(NoWifi::NoService),
        Err(_) => Err(NoWifi::ServiceOff),
    }
}

/// Whether the host's NetworkManager gives a VM a radio: whether it runs, then whether it manages
/// one, then whether polkit lets QEMU use it, which would run `under_manager` or in this session.
fn radio(
    nmcli: &dyn Fn(&[&str]) -> Answer,
    under_manager: &dyn Fn() -> bool,
) -> Result<(), NoWifi> {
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
    let refused = || match under_manager() {
        true => NoWifi::NobodyAtTheComputer,
        false => NoWifi::NotPermitted,
    };
    let Answer::Said(permissions) = nmcli(&PERMISSIONS) else {
        return Err(refused());
    };
    let control = permission(&permissions, NETWORK_CONTROL) == Some("yes");
    let scan = matches!(
        permission(&permissions, SCAN),
        None | Some("yes" | "unknown")
    );
    if control && scan {
        Ok(())
    } else {
        Err(refused())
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
pub(crate) fn permission<'a>(out: &'a str, action: &str) -> Option<&'a str> {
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
        (Err(wifi), Err(NoBluetooth::Windows)) => Err(Refusal::NoWifi(wifi)),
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

/// `halves`, asked from this session, for a VM that may run already: one whose QEMU `has_the_card`
/// was let have the host's Wi-Fi as it started, whatever this session may.
fn as_it_runs(halves: Halves, has_the_card: impl Fn() -> bool) -> Halves {
    let wifi = match halves.wifi {
        Err(NoWifi::NotPermitted | NoWifi::NobodyAtTheComputer) if has_the_card() => Ok(()),
        wifi => wifi,
    };
    Halves { wifi, ..halves }
}

/// Whether `vm` runs with the Wi-Fi card, by its QEMU's command.
fn runs_with_the_card(vm: &Vm) -> bool {
    command(vm).is_some_and(|c| c.contains(WIFI_DEVICE))
}

/// The command of the QEMU `vm` runs on, while it runs.
fn command(vm: &Vm) -> Option<String> {
    let command = crate::runtime::pid(vm).and_then(crate::os::cmdline)?;
    Some(String::from_utf8_lossy(&command).into_owned())
}

/// What a VM that runs has of the host's sharing services.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Uses {
    pub bluetooth: bool,
    pub airdrop: bool,
}

/// What `vm` has of them now: nothing where it doesn't run.
pub fn uses(vm: &Vm) -> Uses {
    command(vm).map_or_else(Uses::default, |c| used(&c))
}

/// What the QEMU of this `command` has of them.
fn used(command: &str) -> Uses {
    Uses {
        bluetooth: command.contains(BLUETOOTH_DEVICE),
        airdrop: command.contains(bluetooth_sharing::AIRDROP_SOCKET),
    }
}

/// The devices a start of `vm` on `host` gives it.
pub fn given(vm: &Vm, host: Host) -> Given {
    match of(vm, host) {
        Some(Ok(halves)) => Given {
            wifi: halves.wifi.is_ok(),
            bluetooth: halves.bluetooth.is_ok(),
            airdrop: airdrop_with(vm.config.profile, halves, host).is_some_and(|a| a.given.is_ok()),
        },
        _ => Given::default(),
    }
}

/// How AirDrop stands on `host` for a VM of `profile` that gets `halves`; None where this install
/// has none ([`airdrop::here`]).
fn airdrop_with(profile: Profile, halves: Halves, host: Host) -> Option<AirDrop> {
    let qemu = crate::install::qemu_binary(profile).ok()?;
    airdrop::here(profile, host, &qemu, halves)
}

/// What keeps AirDrop from `vm`, which gets `halves`, where that is its service
/// ([`airdrop::lacks_the_service`]).
fn airdrop_lacks(vm: &Vm, halves: Halves, host: Host) -> Option<airdrop::No> {
    let profile = vm.config.profile;
    let qemu = crate::install::qemu_binary(profile).ok()?;
    airdrop::lacks_the_service(profile, host, &qemu, halves)
}

/// Whether `vm`, with wireless on, has AirDrop on `host`, and why not, and the same of AirPlay but
/// for an arm64 VM ([`AirDrop::airplay_says`]); None where nothing is to be said of either.
pub fn airdrop_says(vm: &Vm, host: Host) -> Option<(String, Option<String>)> {
    let halves = as_it_runs(of(vm, host)?.ok()?, || runs_with_the_card(vm));
    let airdrop = airdrop_with(vm.config.profile, halves, host)?;
    let held = crate::macos::lately_on(vm);
    Some((airdrop.says(), airdrop.airplay_says(held.as_deref())))
}

/// The drivers of its Wi-Fi card `vm`'s OpenCore image is to have for a start on `host`.
pub fn drivers(vm: &Vm, host: Host) -> WifiDrivers {
    let c = &vm.config;
    let on = c.wireless;
    drivers_of(c.profile, c.graphics(), c.network.enabled, on, host)
}

/// [`drivers`] of a VM of `profile` on `graphics` that is being made, with its network on as
/// `network_on` says and its wireless as `wireless`. The host is asked only where this install has
/// AirDrop.
pub fn drivers_of(
    profile: Profile,
    graphics: Graphics,
    network_on: bool,
    wireless: bool,
    host: Host,
) -> WifiDrivers {
    if !wireless {
        return WifiDrivers::None;
    }
    let qemu = crate::install::qemu_binary(profile);
    let has = qemu.is_ok_and(|qemu| airdrop::program(host, &qemu).is_some())
        && halves(profile, graphics, network_on, host).is_ok_and(|halves| {
            airdrop_with(profile, halves, host).is_some_and(|a| a.given.is_ok())
        });
    if has {
        WifiDrivers::WithAwdl
    } else {
        WifiDrivers::Plain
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

/// Whether `vm` would have Bluetooth but for the host's sharing service, or AirDrop but for its
/// own.
pub fn lacks_the_service(vm: &Vm, host: Host) -> bool {
    let Some(Ok(halves)) = of(vm, host) else {
        return false;
    };
    match halves.bluetooth {
        Err(no) => no.is_the_services(),
        Ok(()) => airdrop_lacks(vm, halves, host).is_some(),
    }
}

/// [`lacks_the_service`], where the user can install it.
pub fn can_install_the_service(vm: &Vm, host: Host) -> bool {
    lacks_the_service(vm, host) && bluetooth_sharing::installable(host).is_ok()
}

/// What `vm`, with wireless on, does without on `host`, a sentence each; and that the host's
/// sharing service is an older install's. An answer is kept for a few seconds: the interface asks
/// each second of the VM it shows, and it takes three runs of `nmcli`.
pub fn left_out(vm: &Vm, host: Host) -> Vec<String> {
    const KEPT_FOR: Duration = Duration::from_secs(5);
    type Settings = (bool, Graphics, Vec<UsbDevice>);
    type Kept = (Instant, String, Settings, Vec<String>);
    static KEPT: Mutex<Option<Kept>> = Mutex::new(None);
    if !vm.config.wireless {
        return Vec::new();
    }
    let c = &vm.config;
    let settings = (c.network.enabled, c.graphics(), c.usb.clone());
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
            let halves = as_it_runs(halves, || runs_with_the_card(vm));
            let renewal = halves.bluetooth.is_ok().then(bluetooth_sharing::renewal);
            let mut said = missing(halves);
            if halves.wifi.is_ok() {
                let held = crate::macos::lately_on(vm);
                said.extend(no_driver(vm.config.profile, held.as_deref()));
                said.extend(unknown_build(
                    vm.config.profile,
                    held.as_deref(),
                    || crate::logs::driver_refused(vm),
                    halves.bluetooth.is_ok(),
                ));
                if host.os == Os::Linux && crate::logs::on_iwd() {
                    said.extend(no_new_networks(held.as_deref(), &nmcli_as_qemu));
                }
            }
            let given =
                || crate::usb::bluetooth_adapter(&vm.config.usb, &crate::usb::host_devices());
            let given = || given().filter(|_| !vm.config.usb.is_empty());
            said.extend(two_adapters(vm.config.profile, host.os, vm.name(), given));
            // The one install that renews the service puts AirDrop's there too.
            let airdrop = airdrop_lacks(vm, halves, host);
            let older = airdrop == Some(airdrop::No::Older);
            let airdrop = airdrop.map(|no| format!("No AirDrop: {no}"));
            said.extend(renewal.flatten().filter(|_| !older).or(airdrop));
            if halves.wifi.is_ok() && host.os == Os::Windows {
                said.extend(no_networks_of(vm, crate::os::wifi_location()));
            }
            said
        }
        Some(Err(refusal)) => vec![format!("No Wi-Fi or Bluetooth of this host's: {refusal}")],
        None => Vec::new(),
    };
    *kept = Some((Instant::now(), vm.name().into(), settings, said.clone()));
    said
}

// What the drivers of the VM's Wi-Fi card start on, as their own list has it
// (guest/wlan/src/RwlnBuild.hpp, `wlan_builds.rs`).
include!(concat!(env!("OUT_DIR"), "/wlan_builds.rs"));

/// For a VM of `profile`, the releases and builds a driver has run in, and those it starts on too.
fn driver_builds(profile: Profile) -> [&'static [(&'static str, &'static str)]; 2] {
    match profile {
        Profile::VmappleArm64 => [ARM64_RUN, ARM64_TOO],
        _ => [X86_64_RUN, X86_64_TOO],
    }
}

/// Whether a driver of the Wi-Fi card starts in `macos` on a VM of `profile`: by its build, and by
/// its version where that isn't known.
pub fn has_wifi_driver(profile: Profile, macos: &Macos) -> bool {
    let is = |(version, build): &(&str, &str)| match &macos.build {
        Some(own) => build == own,
        None => *version == macos.version,
    };
    driver_builds(profile).into_iter().flatten().any(is)
}

/// The releases of macOS in which a VM of `profile` has had Wi-Fi, the oldest first, as
/// docs/wireless.md has them.
pub fn macos_with_wifi(profile: Profile) -> Vec<&'static str> {
    let [run, _] = driver_builds(profile);
    run.iter().map(|(version, _)| *version).collect()
}

/// What a VM of `profile` that has the Wi-Fi card is told of each macOS its disk holds, `held`,
/// that is newer than those we have a driver for, or where the disk doesn't tell, of the one in
/// which the driver said so (`refused`). It is the same whatever the driver found there: nobody
/// knows how long an update of reims-ctl takes. `bluetooth` where the VM has this computer's, which
/// works.
fn unknown_build(
    profile: Profile,
    held: Option<&[Macos]>,
    refused: impl FnOnce() -> bool,
    bluetooth: bool,
) -> Option<String> {
    let newer: Vec<&str> = (held.unwrap_or_default().iter())
        .filter(|m| !has_wifi_driver(profile, m) && newer_than_known(profile, m))
        .map(|m| m.version.as_str())
        .collect();
    let which = match newer.is_empty() {
        false => format!("macOS {}", newer.join(" and ")),
        true if held.is_none() && refused() => "this VM's macOS build".into(),
        true => return None,
    };
    let bluetooth = if bluetooth { "; Bluetooth works" } else { "" };
    Some(format!(
        "This reims-ctl doesn't know {which} yet, so the VM has no Wi-Fi there and stays online \
         over its wired network{bluetooth}. Look for an update of reims-ctl"
    ))
}

/// The newest release of `m`'s major version that a driver is for on a VM of `profile`; None on
/// arm64, whose drivers don't follow Apple's updates.
fn newest_known(profile: Profile, m: &Macos) -> Option<&'static str> {
    let of_it = |v: &&str| numbers(v).first() == numbers(&m.version).first();
    (profile == Profile::Q35X86_64).then_some(())?;
    (driver_builds(profile).into_iter().flatten())
        .map(|(version, _)| *version)
        .filter(of_it)
        .max_by_key(|v| numbers(v))
}

/// The numbers of a release's version.
fn numbers(version: &str) -> Vec<u32> {
    let parts = version.split('.');
    parts.map_while(|n| n.parse().ok()).collect()
}

/// Whether `m` is newer than every macOS of its major version that a driver is for: Apple's updates
/// of those get one, in an update of reims-ctl.
fn newer_than_known(profile: Profile, m: &Macos) -> bool {
    newest_known(profile, m).is_some_and(|newest| numbers(newest) <= numbers(&m.version))
}

/// What a VM of `profile` that has the Wi-Fi card is told of the macOS its disk holds, `held`: that
/// no driver starts in one of another release than [`macos_with_wifi`]'s, but for those
/// [`unknown_build`] tells of. Where its disk doesn't say which it holds, an x86-64 VM is told
/// nothing, and an arm64 one, whose newest macOS has no driver, which ones have.
fn no_driver(profile: Profile, held: Option<&[Macos]>) -> Option<String> {
    let releases = macos_with_wifi(profile);
    let (last, before) = releases.split_last()?;
    let mut works = format!("Wi-Fi works in macOS {} and {last}", before.join(", "));
    let without: Vec<&Macos> = (held.unwrap_or_default().iter())
        .filter(|m| !has_wifi_driver(profile, m) && !newer_than_known(profile, m))
        .collect();
    // An update of their own release is all they need.
    let updates: Option<Vec<&str>> = (without.iter()).map(|m| newest_known(profile, m)).collect();
    if let Some(updates) = updates.filter(|u| !u.is_empty()) {
        works = format!(
            "Wi-Fi works in macOS {}: update macOS in the VM",
            updates.join(" and ")
        );
    }
    let without: Vec<String> = (without.iter())
        .map(|m| match releases.contains(&m.version.as_str()) {
            // Another build of a release that has one.
            true => m.describe(),
            false => m.version.clone(),
        })
        .collect();
    if !without.is_empty() {
        return Some(format!(
            "No Wi-Fi in macOS {}: we have no driver for its Wi-Fi card yet, so the VM stays online \
             over its wired network. {works}",
            without.join(" and ")
        ));
    }
    (held.is_none() && profile == Profile::VmappleArm64).then(|| {
        format!("{works}. Any other macOS, 27 too, shows no Wi-Fi and stays on the wired network")
    })
}

/// What a VM is told whose host's Wi-Fi runs on iwd, by the macOS its disk holds, `held`. macOS 15
/// and earlier give a network's key and not its password. iwd takes a key alone from a network
/// saved for every user, which NetworkManager may not let this session save, and never where the
/// network offers WPA3. macOS 26 gives the password.
fn no_new_networks(held: Option<&[Macos]>, nmcli: &dyn Fn(&[&str]) -> Answer) -> Option<String> {
    let new = |m: &Macos| crate::reims_util::major(&m.version) >= 26;
    if held.is_some_and(|held| !held.is_empty() && held.iter().all(new)) {
        return None;
    }
    let Answer::Said(permissions) = nmcli(&PERMISSIONS) else {
        return None;
    };
    let which = match permission(&permissions, SAVE_FOR_ALL) {
        Some("yes") => "that offers WPA3",
        _ => "with a password",
    };
    Some(format!(
        "macOS 15 and earlier can't join a new Wi-Fi network {which}: this computer's Wi-Fi runs on \
         iwd, which needs the password itself, and they give only a key made of it. Join the \
         network on this computer first, and the VM uses it too"
    ))
}

/// What the VM `name` of `profile` with wireless on is told on a host of `os` that shares its
/// Bluetooth, where the VM also has an adapter of the host's as a USB device, which `given`
/// says: QEMU takes that one from the host's own drivers, so there is none left to share.
fn two_adapters(
    profile: Profile,
    os: Os,
    name: &str,
    given: impl Fn() -> Option<UsbDevice>,
) -> Option<String> {
    if os != Os::Linux || profile != Profile::Q35X86_64 {
        return None;
    }
    let adapter = given()?;
    Some(format!(
        "It also has this host's Bluetooth adapter, {}, as a USB device. While the VM runs, this \
         host can't use that adapter, and wireless can't share it. To share it instead, run \
         reims-ctl usb {name} --remove {}",
        crate::usb::shown(&adapter),
        adapter.id
    ))
}

/// The halves a VM does without, a sentence each, but for the Bluetooth no VM has on Windows, which
/// is told as wireless is turned on ([`told_once`]).
fn missing(halves: Halves) -> Vec<String> {
    let wifi = halves.wifi.err().map(|no| format!("No Wi-Fi: {no}"));
    let bluetooth = halves
        .bluetooth
        .err()
        .filter(|&no| no != NoBluetooth::Windows);
    let bluetooth = bluetooth.map(|no| format!("No Bluetooth: {no}"));
    wifi.into_iter().chain(bluetooth).collect()
}

/// What QEMU's log has, from the library, once Windows has refused it the networks, and once it
/// shows them after all, as after the user's yes.
const REFUSED: &str = "Windows doesn't let this process see Wi-Fi networks";
const SHOWN: &str = "Windows lets this process see Wi-Fi networks now";

/// The same of a Wi-Fi adapter whose every scan fails, as after its driver has failed, and of one
/// that is well again.
const DEAF: &str = "this computer's Wi-Fi can't look for networks";
const HEARS: &str = "this computer's Wi-Fi looks for networks again";

/// Where the user looks for Windows' location switches.
const LOCATION: &str = "in Windows' Settings, under Privacy & security > Location";

/// [`no_networks`] of `vm`, by the log of its last run.
fn no_networks_of(vm: &Vm, location: Option<bool>) -> Option<String> {
    let log = std::fs::File::open(vm.qemu_log());
    let (refused, deaf) = log.map_or((false, false), |log| last_said(BufReader::new(log)));
    no_networks(location, refused, deaf)
}

/// Whether the later of [`REFUSED`] and [`SHOWN`] in the last run of `log`, a VM's QEMU log, is the
/// refusal, and whether that of [`DEAF`] and [`HEARS`] is the failure. The whole log is read, as
/// either may end at any time of a run.
fn last_said(log: impl BufRead) -> (bool, bool) {
    let lines = log.split(b'\n').map_while(Result::ok);
    lines.fold((false, false), |(refused, deaf), line| {
        let line = String::from_utf8_lossy(&line);
        // The command's end: what follows is of a later run.
        let begins = line.trim() == "----";
        let now =
            |was, starts, ends| line.contains(starts) || (was && !begins && !line.contains(ends));
        (now(refused, REFUSED, SHOWN), now(deaf, DEAF, HEARS))
    })
}

/// Why macOS may find no networks with a Windows host's Wi-Fi there, and what to look at: Windows
/// `refused` them to the VM's last run and has not shown them since, its `location` is off
/// ([`crate::os::wifi_location`]), or the PC's own Wi-Fi is `deaf`.
fn no_networks(location: Option<bool>, refused: bool, deaf: bool) -> Option<String> {
    if location == Some(false) {
        return Some(format!(
            "Windows' location is off, and without it Windows may show macOS no Wi-Fi networks: \
             turn it on {LOCATION}, for desktop apps too"
        ));
    }
    if refused {
        return Some(format!(
            "Windows showed the VM no Wi-Fi networks in its last run: check {LOCATION}, that \
             location is on, for desktop apps and for QEMU"
        ));
    }
    deaf.then(|| {
        "This PC's own Wi-Fi couldn't look for networks in the VM's last run, so macOS found none: \
         see whether Windows itself finds networks, and if not, disable the Wi-Fi adapter in \
         Windows' Device Manager and enable it again, or restart the PC"
            .into()
    })
}

/// What to tell once, as wireless is turned on for `vm`, of a host's own ways with it: on Windows,
/// that it is Wi-Fi alone, and that Windows may ask for the user's location.
pub fn told_once(host: Host) -> Vec<String> {
    told_once_with(host, crate::os::wifi_location())
}

/// [`told_once`], where Windows' location is `location`.
fn told_once_with(host: Host, location: Option<bool>) -> Vec<String> {
    if host.os != Os::Windows {
        return Vec::new();
    }
    let mut said = vec![format!("No Bluetooth: {}", NoBluetooth::Windows)];
    if location == Some(true) {
        said.push(
            "Windows may ask whether QEMU, which runs the VM, may use your location, as Wi-Fi \
             networks tell where a PC is: without a yes, macOS finds no networks"
                .into(),
        );
    }
    said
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
