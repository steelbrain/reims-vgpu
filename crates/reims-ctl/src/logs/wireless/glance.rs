//! The first section of wireless.txt: what decides whether a VM has Wi-Fi, Bluetooth and AirDrop,
//! each on a line or two, for someone who reads the file to find out why it has not. The sections
//! below it have the rest. Where the VM has not been started with this reims-ctl, it says which
//! lines the file can't have for that.

use super::{Host, JOURNAL_LIMIT, LIMIT, abilities, device, guest, number, version, yes};
use crate::bluetooth_sharing::{Files, Installed};
use crate::host::{Os, Profile};
use crate::vm::Vm;

/// The section for `vm` on `os`, `running` where its QEMU runs.
pub(super) fn glance(vm: &Vm, os: Os, host: &Host, running: bool) -> String {
    let c = &vm.config;
    let macos = crate::macos::on_disk(&vm.disk(), c.disk_format).ok();
    let mut says = vec![match c.wireless {
        true => "wireless: on",
        false => {
            "wireless: off, so the VM has no Wi-Fi: reims-ctl set VM --wireless turns it on, for \
             its next start"
        }
    }
    .to_owned()];
    says.extend(usb_bluetooth(vm));
    says.push(guest(c.profile, macos));
    says.extend(image(vm));
    let log = vm.qemu_log();
    let last = log_of(&log);
    says.push(format!(
        "the guest's Wi-Fi driver used the card in the last start: {}",
        used(last.as_deref())
    ));
    if let Some(word) = last.as_deref().and_then(driver_word) {
        says.push(format!("  the driver says: {}", word.told()));
    }
    says.push(system(os, host));
    says.push(format!(
        "this reims-ctl: {}",
        build(env!("REIMS_CTL_VERSION"))
    ));
    says.extend(installed_qemu(c.profile));
    let head = crate::runtime::run_log(&log);
    says.push(last_start(
        log.is_file().then_some(&head),
        c.wireless,
        running,
    ));
    match os {
        Os::Linux => {
            let installed = Files::host().installed();
            says.extend(installed.iter().map(service));
            says.extend(linux(host));
            says.push(airdrop(vm, os));
        }
        Os::Windows => says.extend(windows()),
        Os::Mac | Os::Other => {
            says.push("Wi-Fi card: not looked for, as a VM on this system gets none".into());
        }
    }
    says.join("\n")
}

/// What a VM is told of the Bluetooth adapters its settings give it as USB devices: macOS 11 uses
/// one, and 13, 15 and 26 don't (docs/known-issues.md).
fn usb_bluetooth(vm: &Vm) -> Vec<String> {
    let chosen = &vm.config.usb;
    if chosen.is_empty() {
        return Vec::new();
    }
    let here = crate::usb::host_devices();
    let is = |u: &crate::vm::UsbDevice| {
        u.name.to_lowercase().contains("bluetooth")
            || (here.iter()).any(|d| d.is(u) && d.kinds.contains(&"Bluetooth"))
    };
    let ids = chosen.iter().filter(|u| is(u)).filter_map(|u| u.ids().ok());
    ids.map(|(vendor, product)| {
        format!(
            "the VM is given the Bluetooth adapter {vendor:04x}:{product:04x} as a USB device: \
             macOS 11 uses it, newer macOS doesn't, and this computer can't share it while the VM \
             runs. The VM has Wi-Fi and Bluetooth of this computer's only with wireless on"
        )
    })
    .collect()
}

/// Whether an x86-64 VM's OpenCore image has our driver of its Wi-Fi card, whether a start keeps it
/// so, and when it was made.
fn image(vm: &Vm) -> Vec<String> {
    let Some(q) = &vm.config.q35 else {
        return Vec::new();
    };
    let written = |path: &std::path::Path| {
        let at = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        let at = at.and_then(super::run::micros).map(super::run::utc);
        at.unwrap_or_else(|| "at an unknown time".into())
    };
    let Some(drivers) = crate::opencore::wifi_drivers(vm) else {
        return vec![
            "the VM's OpenCore image has our Wi-Fi driver: not known, as it can't be read".into(),
        ];
    };
    let whose = if crate::opencore::missing_guest_kexts(vm).is_some() {
        "it has none of our drivers, as an image of the user's own, so no start adds them: \
         reims-ctl update-opencore does"
    } else if crate::opencore::older_guest_kexts(vm).is_some() {
        "the VM's next start puts our newest drivers in it"
    } else {
        "a start changes nothing in it"
    };
    vec![
        format!(
            "the VM's OpenCore image has our Wi-Fi driver: {}; {whose}",
            yes(!drivers.is_empty())
        ),
        format!(
            "  the image was last written {}, the VM's settings {}",
            written(&vm.path(&q.opencore)),
            written(&vm.path(std::path::Path::new(crate::vm::CONFIG_FILE)))
        ),
    ]
}

/// The text of the VM's log at `path`, its first part where it is a long one; None where there is
/// none.
fn log_of(path: &std::path::Path) -> Option<String> {
    use std::io::Read;
    let mut bytes = Vec::new();
    let log = std::fs::File::open(path).ok()?;
    log.take(crate::logs::LOG_CAP)
        .read_to_end(&mut bytes)
        .ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// Whether the guest's Wi-Fi driver used the card, by the VM's `log`: the library says so at its
/// first request, and an older one's log shows it by what a request brings about alone.
fn used(log: Option<&str>) -> &'static str {
    let Some(log) = log else {
        return "not known, as there is no log of one";
    };
    if !super::devices(log).contains("the Wi-Fi card") {
        return "no, as the VM had no Wi-Fi card";
    }
    let of_a_request = [
        "station: the guest",
        "station: a malformed request",
        "scans for the guest",
        "station: the host's connection for a join",
        "awdl: ",
    ];
    let mut lines = log.lines().filter_map(super::wireless_line);
    if lines.any(|l| of_a_request.iter().any(|said| l.contains(said))) {
        return "yes";
    }
    match started_by(log) {
        Some(env!("REIMS_CTL_VERSION")) => {
            "no, so macOS has no driver running for it, or never got so far"
        }
        _ => "not known, as another version started the VM, whose log may not say",
    }
}

/// What the guest's Wi-Fi driver told the card, once a boot, of the macOS it is in
/// (`RWL_REG_DRIVER`, which the library writes to the VM's log).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DriverWord {
    Started,
    /// It is not for the macOS build and did not start: Apple's Wi-Fi is built of the types of a
    /// build it is for.
    SameTypes,
    /// The same, but for a type that is another.
    OtherTypes,
    /// The same, and the types could not be compared.
    NoTypes,
    /// A word of a later driver's.
    Unknown,
}

/// The library's line for each word, after what all of them start with.
const DRIVER_SAYS: &str = "station: the driver of the card says: ";
const DRIVER_RESET: &str = "nothing yet, as the VM starts again";
const DRIVER_WORDS: [(&str, DriverWord); 4] = [
    ("it knows this macOS, and has started", DriverWord::Started),
    (
        "it does not know this macOS, whose Wi-Fi types it knows, and does not start",
        DriverWord::SameTypes,
    ),
    (
        "it does not know this macOS, which has other Wi-Fi types, and does not start",
        DriverWord::OtherTypes,
    ),
    (
        "it does not know this macOS, could not compare its Wi-Fi types, and does not start",
        DriverWord::NoTypes,
    ),
];

impl DriverWord {
    fn told(self) -> String {
        let types = match self {
            DriverWord::Started => return "it is for this macOS, and started".into(),
            DriverWord::Unknown => return "unknown".into(),
            DriverWord::SameTypes => "its Wi-Fi types are the ones of a build it is for",
            DriverWord::OtherTypes => "its Wi-Fi types are others",
            DriverWord::NoTypes => "its Wi-Fi types could not be compared",
        };
        format!(
            "it isn't for this macOS build yet, so it didn't start; {types}. The VM is online over \
             its wired network. Look for an update of reims-ctl"
        )
    }
}

/// The driver's word in the VM's `log`, of the guest's last boot there. None where that has none,
/// as with a driver or a QEMU from before there was one: a reset takes back the word of the boot
/// before.
fn driver_word(log: &str) -> Option<DriverWord> {
    let lines = log.lines().rev().filter_map(super::wireless_line);
    let said = lines.filter_map(|l| l.strip_prefix(DRIVER_SAYS)).next()?;
    if said == DRIVER_RESET {
        return None;
    }
    let known = DRIVER_WORDS.iter().find(|(line, _)| *line == said);
    Some(known.map_or(DriverWord::Unknown, |(_, word)| *word))
}

/// Whether the driver in `vm`'s guest said, in its last start, that it is not for its macOS build.
pub(crate) fn driver_refused(vm: &Vm) -> bool {
    let word = log_of(&vm.qemu_log()).as_deref().and_then(driver_word);
    matches!(
        word,
        Some(DriverWord::SameTypes | DriverWord::OtherTypes | DriverWord::NoTypes)
    )
}

/// The version of the reims-ctl that wrote the last start's line in `log`.
fn started_by(log: &str) -> Option<&str> {
    log.lines().rev().find_map(|line| {
        let (version, _) = line.strip_prefix("reims-ctl ")?.split_once(" started ")?;
        Some(build(version))
    })
}

/// Where a program runs, `over_ssh` or in a session of the `kind` systemd names: NetworkManager lets
/// one at the computer's seat do more.
fn session(over_ssh: bool, kind: Option<&str>) -> &'static str {
    match (over_ssh, kind) {
        (true, _) => "over SSH, where NetworkManager may allow less than at the computer itself",
        (_, Some("wayland" | "x11" | "mir")) => "in a desktop session",
        (_, Some("tty")) => "in a console session",
        _ => "in no session it knows",
    }
}

/// Whether iwd has this computer's Wi-Fi, by NetworkManager's settings.
pub(crate) fn on_iwd() -> bool {
    set_to_iwd(&Host::this()) == Some(true)
}

/// Whether NetworkManager's settings give its Wi-Fi to iwd, where they name a program at all. Of its
/// files, the last of the folder that counts most decides.
fn set_to_iwd(host: &Host) -> Option<bool> {
    let of = |path: &str| {
        let text = host.file(path)?;
        text.lines().rev().find_map(|l| {
            let (key, value) = l.split_once('=')?;
            (key.trim() == "wifi.backend").then(|| value.trim() == "iwd")
        })
    };
    let within = |folder: &str| {
        let names = host.dir(folder);
        let conf = names.iter().rev().filter(|n| n.ends_with(".conf"));
        conf.filter_map(|n| of(&format!("{folder}/{n}"))).next()
    };
    within("etc/NetworkManager/conf.d")
        .or_else(|| of("etc/NetworkManager/NetworkManager.conf"))
        .or_else(|| within("run/NetworkManager/conf.d"))
        .or_else(|| within("usr/lib/NetworkManager/conf.d"))
}

/// The program that has NetworkManager's Wi-Fi: iwd where its settings say so, and else
/// wpa_supplicant.
fn backend(host: &Host) -> String {
    let (program, why) = match set_to_iwd(host) {
        Some(true) => ("iwd", "by its settings"),
        Some(false) => ("wpa_supplicant", "by its settings"),
        None => ("wpa_supplicant", "its usual one"),
    };
    format!(
        "{program}, {why}; wpa_supplicant runs: {}, iwd runs: {}",
        yes(host.runs("wpa_supplicant")),
        yes(host.runs("iwd"))
    )
}

/// The system the computer runs.
fn system(os: Os, host: &Host) -> String {
    let release = host.file("proc/sys/kernel/osrelease").unwrap_or_default();
    format!(
        "this computer runs: {}",
        match os {
            Os::Linux => format!(
                "{}, Linux {}",
                distribution(&host.file("etc/os-release").unwrap_or_default()),
                version(&release)
            ),
            Os::Windows => match crate::os::windows_build() {
                Some(build) => format!("Windows, build {build}"),
                None => "Windows, of an unknown build".into(),
            },
            Os::Mac => "macOS".into(),
            Os::Other => "another system".into(),
        }
    )
}

/// The Linux distribution `os_release` names, an /etc/os-release, and its version where it has
/// one.
fn distribution(os_release: &str) -> String {
    let field = |name| crate::runtime::os_release_field(os_release, name);
    let plain = |text: &String| {
        (1..=40).contains(&text.len())
            && (text.bytes()).all(|b| b.is_ascii_alphanumeric() || b" ._-/()".contains(&b))
    };
    let name = field("NAME").filter(plain);
    let name = name.or_else(|| field("ID").filter(plain));
    let name = name.unwrap_or_else(|| "a Linux with no known name".into());
    match field("VERSION_ID").filter(plain) {
        Some(version) => format!("{name} {version}"),
        None => name,
    }
}

/// `version` where it has the form of a build's of reims-ctl, `2026-12-05.c5bc54c`.
fn build(version: &str) -> &str {
    let is = (1..=40).contains(&version.len())
        && (version.bytes()).all(|b| b.is_ascii_alphanumeric() || b".-".contains(&b));
    if is { version } else { "an unknown version" }
}

/// The version of the QEMU installed for a VM of `profile`, and the build it is of.
fn installed_qemu(profile: Profile) -> Vec<String> {
    let Ok(qemu) = crate::install::qemu_binary(profile) else {
        return vec!["the installed QEMU: there is none".into()];
    };
    let said = crate::install::qemu_version(&qemu).unwrap_or_default();
    let real = std::fs::canonicalize(&qemu).unwrap_or(qemu);
    let recorded = || {
        let install = crate::install::Install::load().ok()??;
        Some(install.commit).filter(|c| !c.is_empty())
    };
    let commit = super::run::install_commit(&real).or_else(recorded);
    vec![format!(
        "the installed QEMU: {}, reims-vgpu's build {}",
        version(&said),
        commit.as_deref().map_or("not known", build)
    )]
}

/// Which reims-ctl started the VM last, by the `head` of its last start's log, None where there is
/// no log, and which lines this file can't have for that; `wireless` as its setting is now.
fn last_start(head: Option<&str>, wireless: bool, running: bool) -> String {
    let again = "Start the VM, try once more what failed, and make a new report.";
    let Some(head) = head else {
        return format!(
            "the VM's last start: none, or its logs are gone. So missing here: every line of its \
             Wi-Fi card, of what came of a join, and of its Bluetooth and AirDrop. {again}"
        );
    };
    let mut says = match started_by(head) {
        Some(env!("REIMS_CTL_VERSION")) => "the VM's last start: by this reims-ctl".to_owned(),
        by => format!(
            "the VM's last start: by another reims-ctl, {}. So its logs may lack lines this one's \
             have: what came of a join and why, why a connection ended, and what AirDrop refused. {}{again}",
            by.unwrap_or("an unknown version"),
            if running { "Shut it down first. " } else { "" },
        ),
    };
    if wireless && super::devices(head) == "no wireless device" {
        says.push_str(
            "\nthe VM's last start gave it no wireless device, so its log has no line of one",
        );
    }
    says
}

/// How one of the services is installed, and of which version.
fn service(service: &Installed) -> String {
    let what = match service.name == crate::airdrop::NAME {
        true => "the AirDrop service",
        false => "the Bluetooth sharing service",
    };
    let of = match service.program {
        Some(true) => ", in this reims-ctl's version",
        Some(false) => ", in another version than this reims-ctl's",
        None => "",
    };
    format!("{what}: {}{of}", super::stands(service.state))
}

/// AirDrop's verdict on the card, in its program's own sentence.
fn airdrop(vm: &Vm, os: Os) -> String {
    let host = crate::host::Host {
        os,
        ..crate::host::Host::current()
    };
    let qemu = crate::install::qemu_binary(vm.config.profile);
    let card = qemu.ok().and_then(|q| crate::airdrop::card(host, &q));
    match card {
        Some(card) => format!(
            "AirDrop on the Wi-Fi card, by its driver alone: {}: {}",
            if card.can { "it can" } else { "it can't" },
            card.says
        ),
        None => "AirDrop: this install has none".into(),
    }
}

/// What NetworkManager says of a Wi-Fi device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Device {
    /// Its interface's name, which can hold an address: only compared.
    name: String,
    /// NetworkManager's numbers for its state and the state's reason.
    state: String,
    reason: String,
    driver_version: String,
    firmware: String,
    managed: String,
}

/// The fields of one asked for: of its connection nothing.
const FIELDS: &str = "GENERAL.TYPE,GENERAL.DEVICE,GENERAL.STATE,GENERAL.REASON,\
                      GENERAL.DRIVER-VERSION,GENERAL.FIRMWARE-VERSION,GENERAL.NM-MANAGED";

/// The Wi-Fi devices in `out`, `nmcli -t -f FIELDS device show`'s, which has a line for each field
/// and an empty one after each device.
fn devices(out: &str) -> Vec<Device> {
    let mut all = Vec::new();
    for block in out.split("\n\n") {
        let field = |name: &str| {
            let value = |l: &str| Some(l.strip_prefix(name)?.strip_prefix(':')?.to_owned());
            block.lines().find_map(value).unwrap_or_default()
        };
        // `30 (disconnected)`.
        let first = |text: String| text.split(' ').next().unwrap_or_default().to_owned();
        if field("GENERAL.TYPE") == "wifi" {
            all.push(Device {
                name: field("GENERAL.DEVICE"),
                state: first(field("GENERAL.STATE")),
                reason: first(field("GENERAL.REASON")),
                driver_version: field("GENERAL.DRIVER-VERSION"),
                firmware: field("GENERAL.FIRMWARE-VERSION"),
                managed: field("GENERAL.NM-MANAGED"),
            });
        }
    }
    all
}

/// NetworkManager's reasons (NMDeviceStateReason) that a Wi-Fi connection ends or fails with: its
/// number, its word in the log, and what it means.
const REASONS: [(&str, &str, &str); 25] = [
    (
        "3",
        "unmanaged",
        "NetworkManager was told to leave the card",
    ),
    ("4", "config-failed", "the card could not be set up for it"),
    (
        "5",
        "ip-config-unavailable",
        "the network gave no IP address",
    ),
    ("6", "ip-config-expired", "the IP address ran out"),
    ("7", "no-secrets", "there was no key, or it was wrong"),
    (
        "8",
        "supplicant-disconnect",
        "the network or the card ended it",
    ),
    (
        "9",
        "supplicant-config-failed",
        "the Wi-Fi program didn't take its settings",
    ),
    ("10", "supplicant-failed", "the Wi-Fi program failed"),
    (
        "11",
        "supplicant-timeout",
        "the network took too long to let it in",
    ),
    ("15", "dhcp-start-failed", "DHCP didn't start"),
    ("16", "dhcp-error", "DHCP failed"),
    ("17", "dhcp-failed", "DHCP failed"),
    ("35", "firmware-missing", "the card's firmware is missing"),
    ("36", "removed", "the card was taken out"),
    ("37", "sleeping", "the computer slept, or networking is off"),
    ("38", "connection-removed", "its connection was deleted"),
    ("39", "user-requested", "the user asked for it"),
    ("40", "carrier-changed", "the link went"),
    ("42", "supplicant-available", "the Wi-Fi program came back"),
    ("53", "ssid-not-found", "the network was not found"),
    (
        "54",
        "secondary-connection-failed",
        "a connection that belongs to it, as a VPN's, failed",
    ),
    ("60", "new-activation", "another connection was started"),
    ("2", "managed", "NetworkManager took the card"),
    ("1", "unknown", "NetworkManager knows no reason"),
    ("0", "none", "no reason given"),
];

/// How a device stands, in words: its `state` and the `reason`, by their numbers.
fn stands(state: &str, reason: &str) -> String {
    let stands = match state {
        "10" => "not connected: NetworkManager doesn't manage the card",
        "20" => "not connected: the card is off or not ready",
        "30" => "not connected",
        "40" | "50" | "60" | "70" | "80" | "90" => "connecting",
        "100" => "connected",
        "110" => "disconnecting",
        "120" => "the last try failed",
        _ => "not known",
    };
    let why = REASONS.iter().find(|(number, ..)| *number == reason);
    match (why, number(reason, 3)) {
        (Some(("0", ..)), _) | (None, None) => stands.into(),
        (Some((.., why)), _) => format!("{stands} ({why})"),
        (None, Some(number)) => format!("{stands} (NetworkManager's reason {number})"),
    }
}

/// The last failure of a connection of one of the interfaces `names` in NetworkManager's journal
/// `out`: its time and its reason.
fn last_failure(out: &str, names: &[String]) -> Option<String> {
    out.lines().rev().find_map(|entry| {
        let entry: serde_json::Value = serde_json::from_str(entry).ok()?;
        let text = |key: &str| entry.get(key).and_then(serde_json::Value::as_str);
        let (_, said) = text("MESSAGE")?.split_once(" device (")?;
        let (name, said) = said.split_once("): state change: ")?;
        let (_, reason) = said.split_once(" -> failed (reason '")?;
        let (word, _) = reason.split_once('\'')?;
        names.iter().any(|n| n == name).then_some(())?;
        let at = text("__REALTIME_TIMESTAMP").and_then(|t| t.parse().ok());
        let why = REASONS.iter().find(|(_, known, _)| *known == word);
        Some(format!(
            "{}: {}",
            at.map_or_else(|| "at an unknown time".into(), super::run::utc),
            why.map_or("a reason reims-ctl doesn't know", |(.., why)| why)
        ))
    })
}

/// A firmware's version, `text`: its words of plain characters, but one that could be an address.
fn firmware(text: &str) -> String {
    let plain = |word: &&str| {
        let mut hex = word.split(|c: char| !c.is_ascii_hexdigit());
        word.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-+()/".contains(&b))
            && !hex.any(|run| run.len() == 12)
            && !crate::logs::private::has_address(word)
    };
    let words = text.split_whitespace();
    let (known, all) = (words.clone().filter(plain), words.count());
    let known: Vec<&str> = known.take(8).collect();
    match (known.is_empty(), known.len() < all) {
        (true, _) => "not known".into(),
        (false, true) => format!("{} (and more)", known.join(" ")),
        (false, false) => known.join(" "),
    }
}

/// A Linux host's NetworkManager, its Wi-Fi cards and its own Wi-Fi.
fn linux(host: &Host) -> Vec<String> {
    let mut says = Vec::new();
    let nm = host.runs("NetworkManager");
    let shown = host.tool("nmcli", &["-t", "-f", FIELDS, "device", "show"], LIMIT);
    let known = match &shown {
        Ok(said) if nm => devices(&said.out),
        _ => Vec::new(),
    };
    let runs = match nm {
        false => "doesn't run, and a VM's Wi-Fi needs it".to_owned(),
        true => {
            let said = host.ask("nmcli", &["-t", "-f", "VERSION", "general"]);
            format!("runs, {}", version(&said.unwrap_or_default()))
        }
    };
    says.push(format!("NetworkManager: {runs}"));
    if nm {
        let managed = match (&shown, known.is_empty()) {
            (Err(why), _) => why.clone(),
            (Ok(_), true) => "there is none it knows".into(),
            (Ok(_), false) => yes(known.iter().any(|d| d.managed == "yes")).into(),
        };
        let asked = ["-t", "-f", "PERMISSION,VALUE", "general", "permissions"];
        let lets = host.ask("nmcli", &asked).unwrap_or_default();
        let of = |action| match crate::wireless::permission(&lets, action) {
            Some("yes") => "yes",
            Some("no") => "no",
            Some("auth") => "only with a password",
            _ => "not known",
        };
        says.push(format!("  its Wi-Fi backend: {}", backend(host)));
        says.push(format!("  it manages the Wi-Fi card: {managed}"));
        says.push(format!(
            "  it lets this session join networks: {}; look for networks: {}",
            of(crate::wireless::NETWORK_CONTROL),
            of(crate::wireless::SCAN)
        ));
        let own = "org.freedesktop.NetworkManager.settings.modify.own";
        says.push(format!(
            "  it lets this session save networks for its user: {}; for everyone: {}",
            of(own),
            of(crate::wireless::SAVE_FOR_ALL)
        ));
    }
    says.push(format!(
        "this reims-ctl runs {}",
        session(
            std::env::var_os("SSH_CONNECTION").is_some(),
            std::env::var("XDG_SESSION_TYPE").ok().as_deref()
        )
    ));
    let phy = host.ask("iw", &["phy"]);
    let cards = host.dir("sys/class/ieee80211");
    if cards.is_empty() {
        says.push("Wi-Fi card: this computer has none".into());
    }
    let mut own = Vec::new();
    for (n, card) in cards.iter().enumerate() {
        let at = format!("sys/class/ieee80211/{card}");
        let nets = host.dir(&format!("{at}/device/net"));
        let device_of = known.iter().find(|d| nets.contains(&d.name));
        says.push(format!("Wi-Fi card {}: {}", n + 1, device(host, &at)));
        says.push(match device_of {
            Some(d) => format!(
                "  driver version {}, firmware version {}",
                version(&d.driver_version),
                firmware(&d.firmware)
            ),
            None => "  driver and firmware version: NetworkManager doesn't say".into(),
        });
        let index = host.file(&format!("{at}/index"));
        let index = index.as_deref().and_then(|i| number(i, 4));
        says.push(match &phy {
            Some(out) => format!("  {}", kinds(out, card, index)),
            None => "  what its driver offers: not known without iw".into(),
        });
        own.extend(nets);
    }
    for (n, d) in known.iter().enumerate() {
        says.push(format!(
            "this computer's own Wi-Fi{}: {}",
            if known.len() > 1 {
                format!(" {}", n + 1)
            } else {
                String::new()
            },
            stands(&d.state, &d.reason)
        ));
    }
    if nm && !own.is_empty() {
        let asked = [
            "--no-pager",
            "--output=json",
            "--output-fields=MESSAGE",
            "--lines",
            "2000",
            "--unit",
            "NetworkManager.service",
        ];
        says.push(match host.tool("journalctl", &asked, JOURNAL_LIMIT) {
            Err(why) => format!("  its last failure: {why}"),
            Ok(said) if said.out.trim().is_empty() => {
                "  its last failure: not known, as this user may not read the journal, or it is \
                 empty"
                    .into()
            }
            Ok(said) => match last_failure(&said.out, &own) {
                Some(failure) => format!("  its last failure: {failure}"),
                None => "  its last failure: none in NetworkManager's last 2000 lines".into(),
            },
        });
    }
    says
}

/// Which kinds of interface the driver of the card the kernel names `card`, numbered `index`,
/// offers by `iw phy`'s `out`, and of them the one that hears everything, which AirDrop's link
/// needs.
fn kinds(out: &str, card: &str, index: Option<&str>) -> String {
    let Some(own) = abilities(out, card, index) else {
        return "what its driver offers: iw doesn't say".into();
    };
    let under = |title: &str| -> Vec<&str> {
        let mut lines = own.lines().map(str::trim);
        let found = lines.any(|l| l == title);
        let kinds = lines.map_while(|l| l.strip_prefix("* "));
        let known = |kind: &str| super::MODES.iter().find(|m| **m == kind).copied();
        match found {
            true => kinds.map(|k| known(k).unwrap_or("another kind")).collect(),
            false => Vec::new(),
        }
    };
    let kinds = under("Supported interface modes:");
    let beside = under("software interface modes (can always be added):");
    format!(
        "its driver offers: {}; monitor: {}, beside others at any time: {}",
        match kinds.is_empty() {
            true => "not known".into(),
            false => kinds.join(", "),
        },
        yes(kinds.contains(&"monitor")),
        yes(beside.contains(&"monitor"))
    )
}

/// What Windows is asked for its Wi-Fi cards: for each, on a line, its Plug and Play ID, its
/// driver's version and file, and whether it is connected; then for the last join that failed its
/// time and its reason's number.
const WINDOWS: &str = "\
    Get-NetAdapter -Physical | Where-Object NdisPhysicalMedium -eq 9 | ForEach-Object { \
    $v = $_.DriverVersion; if (-not $v) { $v = $_.DriverVersionString }; \
    'card|{0}|{1}|{2}|{3}' -f $_.PnPDeviceID, $v, $_.DriverFileName, $_.MediaConnectState }; \
    Get-WinEvent -MaxEvents 1 -ErrorAction SilentlyContinue -FilterHashtable \
    @{LogName='Microsoft-Windows-WLAN-AutoConfig/Operational';Id=8002} | ForEach-Object { \
    $r = ([xml]$_.ToXml()).Event.EventData.Data | Where-Object Name -eq 'ReasonCode'; \
    'failure|{0}|{1}' -f $_.TimeCreated.ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss'), \
    $r.'#text' }";

/// A Windows host's Wi-Fi.
fn windows() -> Vec<String> {
    let mut says = vec![match crate::os::wifi_states() {
        Ok(states) if states.contains(&1) => "this computer's own Wi-Fi: connected".into(),
        Ok(states) if states.is_empty() => "this computer's own Wi-Fi: Windows has no card".into(),
        Ok(_) => "this computer's own Wi-Fi: not connected".into(),
        Err(code) => format!("this computer's own Wi-Fi: Windows' service gives error {code}"),
    }];
    says.extend(windows_cards(&crate::logs::powershell(WINDOWS)));
    says.push("NetworkManager: Windows has none, and its own service joins networks".into());
    says.push(match crate::os::wifi_location() {
        Some(false) => "Windows shows programs no networks, as its location is off".into(),
        Some(true) => "Windows' location is on, so it shows programs the networks".into(),
        None => "this Windows shows programs the networks without location".to_owned(),
    });
    says.push("AirDrop and Bluetooth: a VM on Windows has neither of the PC's".into());
    says
}

/// What Windows answered to [`WINDOWS`], `out`, of which a Plug and Play ID has a serial number or
/// an address after the maker's and the card's numbers.
fn windows_cards(out: &str) -> Vec<String> {
    let mut says = Vec::new();
    let mut failure =
        "  the last join that failed: none in Windows' log, or it can't be read".into();
    for line in out.lines() {
        let fields: Vec<&str> = line.trim().split('|').collect();
        match fields[..] {
            ["card", id, driver, file, _] => {
                let id = id.to_ascii_uppercase();
                let after = |name: &str| {
                    let four = id.split_once(name)?.1.get(..4)?;
                    let is = four.bytes().all(|b| b.is_ascii_hexdigit());
                    is.then(|| four.to_ascii_lowercase())
                };
                let of = |bus, vendor, device| {
                    Some(format!("{bus} {}:{}", after(vendor)?, after(device)?))
                };
                let ids = of("PCI", "VEN_", "DEV_").or_else(|| of("USB", "VID_", "PID_"));
                let named = (1..32).contains(&file.len())
                    && (file.bytes()).all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
                says.push(format!(
                    "Wi-Fi card {}: {}, driver {}, driver version {}",
                    says.len() + 1,
                    ids.as_deref().unwrap_or("on another bus"),
                    if named { file } else { "not known" },
                    version(driver)
                ));
            }
            ["failure", at, reason] => {
                let time = at.len() == 19
                    && (at.bytes()).all(|b| b.is_ascii_digit() || b" -:".contains(&b));
                let digits = reason.strip_prefix("0x").unwrap_or(reason);
                let code = (1..=8).contains(&digits.len())
                    && digits.bytes().all(|b| b.is_ascii_hexdigit());
                failure = format!(
                    "  the last join that failed: {} +0000, Windows' reason {}",
                    if time { at } else { "at an unknown time," },
                    if code { reason } else { "not known" }
                );
            }
            _ => {}
        }
    }
    if says.is_empty() {
        says.push("Wi-Fi card: Windows names none".into());
    }
    says.push(failure);
    says
}

#[cfg(test)]
mod tests;
