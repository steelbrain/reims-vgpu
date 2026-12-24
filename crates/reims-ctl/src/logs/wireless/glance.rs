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
    let mut says = vec![guest(c.profile, macos), system(os, host)];
    says.push(format!(
        "this reims-ctl: {}",
        build(env!("REIMS_CTL_VERSION"))
    ));
    says.extend(installed_qemu(c.profile));
    let head = crate::runtime::run_log(&vm.qemu_log());
    let there = vm.qemu_log().is_file();
    says.push(last_start(there.then_some(&head), c.wireless, running));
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
    let by = head.lines().rev().find_map(|line| {
        let (version, _) = line.strip_prefix("reims-ctl ")?.split_once(" started ")?;
        Some(build(version))
    });
    let mut says = match by {
        Some(by) if by == env!("REIMS_CTL_VERSION") => {
            "the VM's last start: by this reims-ctl".to_owned()
        }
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
            Some("auth") => "only with a password, so not a VM",
            _ => "not known",
        };
        says.push(format!("  it manages the Wi-Fi card: {managed}"));
        says.push(format!(
            "  it lets this session join networks: {}; look for networks: {}",
            of(crate::wireless::NETWORK_CONTROL),
            of(crate::wireless::SCAN)
        ));
    }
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
