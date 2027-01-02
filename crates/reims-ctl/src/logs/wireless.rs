//! wireless.txt, what a report says of a VM's Wi-Fi, Bluetooth and AirDrop, so that the zip alone
//! tells why a VM has none of one, or why a join or a file failed: the VM's side, the host's
//! radios, the two services that share them, and what those, the VM's Wi-Fi card and its Bluetooth
//! adapter logged. It is there with wireless off too, and says so.
//!
//! A report is posted for everyone to read, so each value here is one this module picks: a number, a
//! word of a list it has, or a line of a known shape ([`lines`]). No tool's output is copied, nor an
//! error's text. The host is asked for no network's name, no key and no address; its adapters, its
//! interfaces, whose names can hold an address, and its networks are numbered.
//!
//! The report leaves the host as it is: it has nothing scanned, switches nothing, and asks neither
//! service, as a question has AirDrop's try the card ([`crate::airdrop::by_the_driver`]). Each
//! program it asks has a few seconds ([`LIMIT`]), and one that fails is a line. What only root can
//! read is left out, and the file says what that is.

mod card;
mod glance;
pub(crate) use glance::{driver_refused, on_iwd};
pub(super) mod lines;

use super::{End, LOG_CAP, read_tail, run, run_limited};
use crate::bluetooth_sharing::{Files, Installed, State};
use crate::host::{Os, Profile};
use crate::macos::Macos;
use crate::vm::Vm;
use lines::Lines;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// How long one program may take to answer.
const LIMIT: Duration = Duration::from_secs(4);
/// How long the journal may: it reads files, which a disk has to bring first.
const JOURNAL_LIMIT: Duration = Duration::from_secs(10);
/// How many of a service's last lines are read.
const JOURNAL_LINES: &str = "500";

/// The computer the report is of, as this module and [`super::private`] read it: this one, or a
/// test's.
pub(super) struct Host {
    /// Where its files are.
    root: PathBuf,
    /// The user that makes the report.
    pub(super) user: u32,
}

impl Host {
    /// This computer.
    pub(super) fn this() -> Host {
        Host {
            root: "/".into(),
            #[cfg(unix)]
            user: crate::os::uid(),
            #[cfg(windows)]
            user: 0,
        }
    }

    /// A made-up one, whose files are in `root`.
    #[cfg(test)]
    pub(super) fn at(root: &Path) -> Host {
        Host {
            root: root.into(),
            user: 1000,
        }
    }

    /// The text of its file `path`, which is given without the first `/`.
    pub(super) fn file(&self, path: &str) -> Option<String> {
        let bytes = std::fs::read(self.root.join(path)).ok()?;
        Some(String::from_utf8_lossy(&bytes).trim_end().to_owned())
    }

    /// The names in its directory `path`, in order.
    fn dir(&self, path: &str) -> Vec<String> {
        let entries = std::fs::read_dir(self.root.join(path));
        let mut names: Vec<String> = (entries.into_iter().flatten().flatten())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        names
    }

    /// Whether a program of the name `name` runs, by the first 15 bytes Linux keeps of one.
    pub(super) fn runs(&self, name: &str) -> bool {
        let kept = &name[..name.len().min(15)];
        self.dir("proc").iter().any(|pid| {
            pid.starts_with(|c: char| c.is_ascii_digit())
                && self.file(&format!("proc/{pid}/comm")).as_deref() == Some(kept)
        })
    }

    /// What `program` wrote with `args`, in English; or why there is nothing.
    fn tool(&self, program: &str, args: &[&str], limit: Duration) -> Result<Said, String> {
        let mut command = Command::new(program);
        let run = run_limited(command.args(args).env("LC_ALL", "C"), limit);
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        let said = Said {
            out: text(&run.stdout),
            err: text(&run.stderr),
        };
        match run.end {
            End::Exited(status) if status.success() => Ok(said),
            // It has its own reason in English, which says what it was refused.
            End::Exited(status) if program == "journalctl" && status.code() == Some(1) => Ok(said),
            End::Exited(status) => Err(match status.code() {
                Some(code) => format!("{program} failed, with {code}"),
                None => format!("{program} was ended by a signal"),
            }),
            End::TimedOut(limit) => Err(format!(
                "{program} did not answer in {} s and was stopped",
                limit.as_secs()
            )),
            End::Failed(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Err(format!("{program} isn't installed"))
            }
            End::Failed(_) => Err(format!("{program} could not be run")),
        }
    }

    /// What `program` wrote with `args`, where it ended well.
    pub(super) fn ask(&self, program: &str, args: &[&str]) -> Option<String> {
        self.tool(program, args, LIMIT).ok().map(|said| said.out)
    }
}

/// What a program wrote.
struct Said {
    out: String,
    err: String,
}

/// The whole file for `vm` on `os`, `running` being its QEMU's process.
pub(super) fn report(vm: &Vm, os: Os, host: &Host, running: Option<i32>) -> String {
    let mut s = String::from(
        "What this computer and its services say of the VM's Wi-Fi, Bluetooth and AirDrop. It has no \
         names of networks, devices or people, no addresses, keys or serial numbers, and not which \
         country is set. Nothing was scanned or switched for it. Log lines are copied only where \
         reims-ctl knows their form.\n\n",
    );
    let mut section = |title: &str, body: String| {
        s.push_str(&format!("== {title}\n{}\n\n", body.trim_end()));
    };
    section(
        "at a glance",
        glance::glance(vm, os, host, running.is_some()),
    );
    section("the VM", the_vm(vm, os, running));
    match os {
        Os::Linux => {
            section("the host's Wi-Fi", wifi(host));
            section("the host's Bluetooth", bluetooth(host, &Files::host()));
            section("the services", services(host, &Files::host().installed()));
            section("the Bluetooth sharing service's log", {
                journal(host, crate::bluetooth_sharing::NAME, "bluetooth")
            });
            section("the AirDrop service's log", {
                journal(host, crate::airdrop::NAME, "airdrop")
            });
            section("left out", LEFT_OUT.into());
        }
        Os::Windows => section(
            "the host's Wi-Fi",
            windows_wifi(crate::os::wifi_states(), crate::os::wifi_location()),
        ),
        Os::Mac | Os::Other => section(
            "the host's radios",
            "A VM on this host has none of them: only Linux and Windows hosts share theirs.".into(),
        ),
    }
    for (title, body) in vm_logs(vm) {
        section(&title, body);
    }
    s
}

/// What a report can't have on Linux.
const LEFT_OUT: &str = "Only root can read these, and reims-ctl report asks for no password: which \
     Wi-Fi cards AirDrop's service has tried and turned off, and in which start of the computer \
     (its log above has the tries of late), and whose key each paired Bluetooth device's is.";

/// The VM's side: its settings, its macOS and drivers, the devices of its QEMU, and what a start
/// gives it now, in the sentences of `reims-ctl show`.
fn the_vm(vm: &Vm, os: Os, running: Option<i32>) -> String {
    let c = &vm.config;
    let host = crate::host::Host {
        os,
        ..crate::host::Host::current()
    };
    let mut says = vec![format!(
        "wireless: {}",
        if c.wireless {
            "on"
        } else {
            "off, so the VM has no Wi-Fi, Bluetooth or AirDrop of this computer's"
        }
    )];
    says.push(match c.profile {
        Profile::VmappleArm64 => "kind: arm64".into(),
        _ => "kind: x86-64".into(),
    });
    says.push(guest(
        c.profile,
        crate::macos::on_disk(&vm.disk(), c.disk_format).ok(),
    ));
    if c.profile != Profile::VmappleArm64 {
        says.push(match crate::opencore::wifi_drivers(vm) {
            None => "Wi-Fi drivers in its OpenCore image: not known, as it can't be read".into(),
            Some(drivers) if drivers.is_empty() => {
                "Wi-Fi drivers in its OpenCore image: none".into()
            }
            Some(drivers) => {
                format!(
                    "Wi-Fi drivers in its OpenCore image: {}",
                    drivers.join(", ")
                )
            }
        });
        if crate::opencore::older_guest_kexts(vm).is_some() {
            says.push("its next start puts other drivers in the image than it has now".into());
        }
        says.push(format!(
            "macOS is set to advertise through Bluetooth advertising sets: {}",
            yes(crate::opencore::uses_bluetooth_sets(vm))
        ));
    }
    if let Ok(qemu) = crate::install::qemu_binary(c.profile) {
        let has =
            |device, property| match crate::install::device_has_property(&qemu, device, property) {
                Some(has) => yes(has),
                None => "not known",
            };
        says.push(format!(
            "the installed QEMU has the Wi-Fi card: {}, with AirDrop's link: {}, and the Bluetooth \
             adapter: {}",
            has(crate::wireless::WIFI_DEVICE, "mac"),
            has(crate::wireless::WIFI_DEVICE, crate::airdrop::PROPERTY),
            has(crate::wireless::BLUETOOTH_DEVICE, "address"),
        ));
    }
    says.push(match running {
        None => "the VM doesn't run now".into(),
        Some(pid) => match crate::os::cmdline(pid) {
            Some(line) => format!(
                "the running QEMU has {}",
                devices(&String::from_utf8_lossy(&line))
            ),
            None => "the VM runs, and this computer doesn't tell its QEMU's command".into(),
        },
    });
    if c.wireless {
        let given = crate::wireless::given(vm, host);
        let of = |has, what| if has { Some(what) } else { None };
        let gets: Vec<_> = [
            of(given.wifi, "Wi-Fi"),
            of(given.bluetooth, "Bluetooth"),
            of(given.airdrop, "AirDrop"),
        ]
        .into_iter()
        .flatten()
        .collect();
        says.push(match gets.is_empty() {
            true => "a start now gives it none of the three".into(),
            false => format!("a start now gives it {}", gets.join(", ")),
        });
        if host.os == crate::host::Os::Linux && crate::runtime::UserManager::current().takes_in() {
            says.push(
                "a start now runs its QEMU outside this login, under the user's systemd manager, so \
                 NetworkManager judges it by the user's main login"
                    .into(),
            );
        }
        says.extend(crate::wireless::left_out(vm, host));
        if let Some((airdrop, airplay)) = crate::wireless::airdrop_says(vm, host) {
            // The card's sentence comes first in what is said of a VM that has AirDrop.
            says.push(format!("AirDrop, by the card's driver alone: {airdrop}"));
            says.extend(airplay.map(|says| format!("AirPlay, by the same: {says}")));
        }
    }
    says.join("\n")
}

/// Which macOS the VM's disk holds, `found`, and whether a driver of its Wi-Fi card starts on it.
fn guest(profile: Profile, found: Option<Vec<Macos>>) -> String {
    let plain = |b: &&str| b.len() < 12 && b.bytes().all(|b| b.is_ascii_alphanumeric());
    let releases: Vec<String> = (found.unwrap_or_default().iter())
        .map(|m| {
            let has = crate::wireless::has_wifi_driver(profile, m);
            let build = match m.build.as_deref().filter(plain) {
                Some(b) => format!("build {b} {} in its list", if has { "is" } else { "isn't" }),
                None => "its build isn't known".into(),
            };
            format!(
                "{}, which {} driver of the Wi-Fi card is for ({build})",
                version(&m.version),
                if has { "a" } else { "no" }
            )
        })
        .collect();
    match releases.is_empty() {
        true => "macOS: not known from its disk".into(),
        false => format!("macOS: {}", releases.join(" and ")),
    }
}

/// The wireless devices of a QEMU's `command`.
fn devices(command: &str) -> String {
    let has = |device: &str| command.contains(&format!("{device},"));
    let wifi = crate::wireless::WIFI_DEVICE;
    let link = command.lines().flat_map(|l| l.split('\0')).any(|word| {
        word.contains(&format!("{wifi},"))
            && word.contains(&format!(",{}=", crate::airdrop::PROPERTY))
    });
    let of = [
        (has(wifi), "the Wi-Fi card"),
        (link, "AirDrop's link"),
        (
            has(crate::wireless::BLUETOOTH_DEVICE),
            "the Bluetooth adapter",
        ),
    ];
    let there: Vec<_> = of.iter().filter(|(has, _)| *has).map(|(_, d)| *d).collect();
    match there.is_empty() {
        true => "no wireless device".into(),
        false => there.join(", "),
    }
}

fn yes(yes: bool) -> &'static str {
    if yes { "yes" } else { "no" }
}

/// The first version number in `text`, of numbers and dots, and `-rc` with its number.
fn version(text: &str) -> String {
    let words = text.split(|c: char| c.is_whitespace() || c == '-' || c == 'v');
    let number = |w: &&str| {
        w.contains('.')
            && w.len() < 24
            && w.starts_with(|c: char| c.is_ascii_digit())
            && w.chars().all(|c| c.is_ascii_digit() || c == '.')
    };
    let Some(version) = words.clone().find(number) else {
        return "an unknown version".into();
    };
    let candidate = words
        .filter_map(|w| w.strip_prefix("rc"))
        .find(|n| (1..4).contains(&n.len()) && n.chars().all(|c| c.is_ascii_digit()));
    match candidate {
        Some(n) => format!("{version}-rc{n}"),
        None => version.into(),
    }
}

/// `text` where it is a number of up to `most` digits.
fn number(text: &str, most: usize) -> Option<&str> {
    let text = text.trim();
    let is = (1..=most).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_digit());
    is.then_some(text)
}

/// The programs that can run a Linux host's Wi-Fi, by their processes' names.
const WIFI_PROGRAMS: [(&str, &str); 6] = [
    ("NetworkManager", "NetworkManager"),
    ("iwd", "iwd"),
    ("wpa_supplicant", "wpa_supplicant"),
    ("systemd-networkd", "systemd-networkd"),
    ("connmand", "ConnMan"),
    ("dhcpcd", "dhcpcd"),
];

/// A Linux host's Wi-Fi: the kernel, what the computer is, what runs its Wi-Fi, each card, the
/// connection and the country's rules.
fn wifi(host: &Host) -> String {
    let release = host.file("proc/sys/kernel/osrelease").unwrap_or_default();
    let mut says = vec![format!("kernel: {}", version(&release))];
    says.extend(card::computer(host));
    let runs: Vec<&str> = (WIFI_PROGRAMS.iter())
        .filter(|(process, _)| host.runs(process))
        .map(|(_, name)| *name)
        .collect();
    says.push(match runs.is_empty() {
        true => "runs its Wi-Fi: none of the programs reims-ctl knows".into(),
        false => format!("runs its Wi-Fi: {}", runs.join(", ")),
    });
    let asks_nm = runs.contains(&"NetworkManager");
    if asks_nm {
        let version_of = host.tool("nmcli", &["-t", "-f", "VERSION", "general"], LIMIT);
        says.push(match version_of {
            Ok(said) => format!("NetworkManager: {}", version(&said.out)),
            Err(why) => format!("NetworkManager: {why}"),
        });
    }
    let abilities = host.tool("iw", &["phy"], LIMIT);
    let interfaces = host.tool("iw", &["dev"], LIMIT);
    let cards = host.dir("sys/class/ieee80211");
    if cards.is_empty() {
        says.push("Wi-Fi cards: none".into());
    }
    let mut nodes = Vec::new();
    for (n, card) in cards.iter().enumerate() {
        let at = format!("sys/class/ieee80211/{card}");
        says.push(format!("card {}: {}", n + 1, device(host, &at)));
        if let Some(node) = node(host, &at) {
            says.extend(card::place(&node).map(|place| format!("  {place}")));
            nodes.push(node);
        }
        says.push(format!("  {}", switches(host, &at)));
        let index = host.file(&format!("{at}/index"));
        let index = index.as_deref().and_then(|i| number(i, 4));
        if let (Ok(said), Some(index)) = (&interfaces, index) {
            says.extend(
                on_channels(&said.out, index)
                    .iter()
                    .map(|l| format!("  {l}")),
            );
        }
        if let Ok(said) = &abilities {
            says.extend(
                abilities_of(&said.out, card, index)
                    .iter()
                    .map(|l| format!("  {l}")),
            );
        }
    }
    says.extend(card::without_radio(host, &nodes));
    for why in [abilities.err(), interfaces.err()]
        .into_iter()
        .flatten()
        .take(1)
    {
        says.push(format!(
            "what the cards can do and the channels in use: {why}"
        ));
    }
    if asks_nm {
        let fields = "ACTIVE,FREQ,CHAN,SIGNAL,SECURITY";
        let asked = [
            "-t", "-f", fields, "device", "wifi", "list", "--rescan", "no",
        ];
        says.push(match host.tool("nmcli", &asked, LIMIT) {
            Ok(said) => connection(&said.out),
            Err(why) => format!("the connection: {why}"),
        });
    }
    says.push(match host.tool("iw", &["reg", "get"], LIMIT) {
        Ok(said) => country(&said.out),
        Err(why) => format!("country's rules: {why}"),
    });
    says.join("\n")
}

/// A device's bus, its maker's and its own numbers and its driver, by the kernel's folder `at` of
/// the radio on it.
fn device(host: &Host, at: &str) -> String {
    node(host, at).map_or("a virtual one".into(), |node| what_is(&node))
}

/// The kernel's folder of the device that the radio at its folder `at` is on; None for a virtual
/// one.
fn node(host: &Host, at: &str) -> Option<PathBuf> {
    std::fs::canonicalize(host.root.join(at).join("device")).ok()
}

/// The two numbers of four hexadecimal digits in the files `names` of the kernel's folder `at`.
fn ids(at: &Path, names: [&str; 2]) -> Option<String> {
    let [vendor, product] = names.map(|name| {
        let text = std::fs::read_to_string(at.join(name)).ok()?;
        let text = text.trim().trim_start_matches("0x").to_owned();
        let is = text.len() == 4 && text.bytes().all(|b| b.is_ascii_hexdigit());
        is.then_some(text)
    });
    Some(format!("{}:{}", vendor?, product?))
}

/// The same as [`device`] of the device whose folder is `node`.
fn what_is(node: &Path) -> String {
    // A USB device's numbers are at the device its interface is a part of.
    let usb = || {
        let names = ["idVendor", "idProduct"];
        ids(node, names).or_else(|| ids(node.parent()?, names))
    };
    let known = ids(node, ["vendor", "device"])
        .map(|ids| format!("PCI {ids}"))
        .or_else(|| usb().map(|ids| format!("USB {ids}")));
    let driver = std::fs::canonicalize(node.join("driver")).ok();
    let driver = driver.and_then(|d| d.file_name()?.to_str().map(str::to_owned));
    let named = |d: &String| {
        d.len() < 32
            && d.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
    };
    format!(
        "{}, driver {}",
        known.unwrap_or_else(|| "on another bus".into()),
        driver.filter(named).unwrap_or_else(|| "not known".into())
    )
}

/// How the switches (rfkill) of the radio at the kernel's folder `at` stand.
fn switches(host: &Host, at: &str) -> &'static str {
    let parts = host.dir(at);
    let of = |kind: &str| {
        let mut own = parts.iter().filter(|p| p.starts_with("rfkill"));
        own.any(|p| {
            host.file(&format!("{at}/{p}/{kind}"))
                .is_some_and(|w| w != "0")
        })
    };
    match (of("soft"), of("hard")) {
        _ if !parts.iter().any(|p| p.starts_with("rfkill")) => "it has no switch",
        (false, false) => "switched on",
        (true, false) => "switched off in software (rfkill)",
        (_, true) => "switched off by a switch or key of the computer's (rfkill)",
    }
}

/// What `iw dev` says in `out` of the interfaces of the card numbered `index`: what each is, and its
/// channel.
fn on_channels(out: &str, index: &str) -> Vec<String> {
    let mut says: Vec<String> = Vec::new();
    let mut own = false;
    for line in out.lines() {
        if let Some(card) = line.strip_prefix("phy#") {
            own = card.trim() == index;
            continue;
        }
        let line = line.trim();
        if !own {
            continue;
        }
        if line.starts_with("Interface ") || line.starts_with("Unnamed/non-netdev interface") {
            says.push(format!("interface {}", says.len() + 1));
        }
        let Some(last) = says.last_mut() else {
            continue;
        };
        if let Some(kind) = line.strip_prefix("type ") {
            let kind = MODES.iter().find(|m| **m == kind);
            last.push_str(&format!(": {}", kind.unwrap_or(&"another kind")));
        } else if let Some(channel) = line.strip_prefix("channel ") {
            last.push_str(&format!(", on {}", channel_of(channel)));
        }
    }
    says
}

/// The channel `iw` writes as `36 (5180 MHz), width: 80 MHz, center1: 5210 MHz`.
fn channel_of(text: &str) -> String {
    let words: Vec<&str> = text.split([' ', '(', ')', ',']).collect();
    let after = |word: &str| {
        let at = words.iter().position(|w| *w == word)?;
        number(words[at + 1..].first()?, 5)
    };
    let mhz = words
        .iter()
        .position(|w| *w == "MHz")
        .and_then(|at| number(words.get(at.checked_sub(1)?)?, 5));
    let channel = words.first().and_then(|c| number(c, 3));
    let mut said = format!("channel {}", channel.unwrap_or("not known"));
    if let Some(mhz) = mhz {
        said.push_str(&format!(", {mhz} MHz{}", band(mhz)));
    }
    if let Some(width) = after("width:") {
        said.push_str(&format!(", {width} MHz wide"));
    }
    said
}

/// The band of `mhz`, in words.
fn band(mhz: &str) -> &'static str {
    match mhz.parse() {
        Ok(2400..=2500) => " (2.4 GHz)",
        Ok(4900..=5924) => " (5 GHz)",
        Ok(5925..=7125) => " (6 GHz)",
        _ => "",
    }
}

/// What a card's interface can be, as `iw` has it.
const MODES: [&str; 11] = [
    "managed",
    "AP",
    "AP/VLAN",
    "P2P-client",
    "P2P-GO",
    "P2P-device",
    "IBSS",
    "monitor",
    "mesh point",
    "NAN",
    "outside context of a BSS",
];

/// The channels a direct link meets on.
const MEETING: [&str; 3] = ["6", "44", "149"];

/// The part of `iw phy`'s `out` that is of the card the kernel names `card`, whose number is
/// `index`.
fn abilities<'a>(out: &'a str, card: &str, index: Option<&str>) -> Option<&'a str> {
    let mut parts = out.split("Wiphy ").skip(1);
    parts.find(|part| {
        let numbered = part
            .lines()
            .find_map(|l| l.trim().strip_prefix("wiphy index:"));
        match (numbered, index) {
            (Some(numbered), Some(index)) => numbered.trim() == index,
            _ => part.lines().next().map(str::trim) == Some(card),
        }
    })
}

/// What `iw phy` says in `out` of the card the kernel names `card`, whose number is `index`: the
/// interfaces it can have at once, and whether it may start a link on the channels AirDrop's meets
/// on.
fn abilities_of(out: &str, card: &str, index: Option<&str>) -> Vec<String> {
    let Some(own) = abilities(out, card, index) else {
        return vec!["what it can do: iw doesn't say".into()];
    };
    let mut says = Vec::new();
    for channel in MEETING {
        let mark = format!("[{channel}]");
        let line = own
            .lines()
            .find(|l| l.contains(" MHz") && l.contains(&mark));
        let may = match line {
            None => "not one of its channels",
            Some(l) if l.contains("(disabled)") => "not allowed here",
            Some(l) if l.contains("no IR") || l.contains("passive") => {
                "only to listen to, or to use beside a network that is there"
            }
            Some(l) if l.contains("radar detection") => "only after a look for radar",
            Some(_) => "allowed",
        };
        says.push(format!("channel {channel}, for AirDrop's link: {may}"));
    }
    let mut lines = own.lines();
    let there = lines.any(|l| l.trim() == "valid interface combinations:");
    if !there {
        says.push("interfaces at once: one kind only".into());
        return says;
    }
    let block: Vec<&str> = lines
        .take_while(|l| l.trim_start().starts_with(['*', '#']) || l.contains("<="))
        .map(str::trim)
        .collect();
    for one in block.join(" ").split("* ").filter(|c| !c.is_empty()) {
        says.push(format!("interfaces at once: {}", combination(one)));
    }
    says
}

/// The number `after` a `<=`.
fn most(after: &str) -> Option<&str> {
    let text = after.trim_start().strip_prefix("<=")?.trim_start();
    let end = text.find(|c: char| !c.is_ascii_digit());
    number(&text[..end.unwrap_or(text.len())], 4)
}

/// One of `iw`'s combinations of interfaces, `#{ managed } <= 1, #{ AP, P2P-GO } <= 1, total <= 2,
/// #channels <= 2`, in the words reims-ctl knows.
fn combination(text: &str) -> String {
    let mut says = Vec::new();
    for part in text.split("#{").skip(1) {
        let Some((modes, after)) = part.split_once('}') else {
            continue;
        };
        let modes: Vec<&str> = (modes.split(','))
            .map(|m| {
                MODES
                    .iter()
                    .find(|k| **k == m.trim())
                    .unwrap_or(&"another kind")
            })
            .copied()
            .collect();
        says.push(format!(
            "{} {}",
            most(after).unwrap_or("?"),
            modes.join(" or ")
        ));
    }
    let of = |word: &str| text.split_once(word).and_then(|(_, after)| most(after));
    format!(
        "{}; {} in all, on {} channels",
        says.join(", "),
        of("total").unwrap_or("?"),
        of("#channels").unwrap_or("?")
    )
}

/// The host's own Wi-Fi connection, by what `nmcli` lists in `out`: whether each network heard is
/// the one in use, its frequency, channel, signal and security.
fn connection(out: &str) -> String {
    const SECURITIES: [&str; 7] = ["WPA1", "WPA2", "WPA3", "WEP", "802.1X", "OWE", "OWE-TM"];
    let heard = out.lines().count();
    let Some(on) = out.lines().find_map(|l| l.strip_prefix("yes:")) else {
        return format!("on Wi-Fi now: no ({heard} access points heard)");
    };
    let mut fields = on.split(':');
    let mut next = || fields.next().unwrap_or_default();
    let (mhz, channel, signal, security) = (next(), next(), next(), next());
    let mhz = number(mhz.trim_end_matches(" MHz"), 5).unwrap_or("?");
    let security: Vec<&str> = (security.split_whitespace())
        .map(|s| {
            *SECURITIES
                .iter()
                .find(|k| **k == s)
                .unwrap_or(&"another kind")
        })
        .collect();
    format!(
        "on Wi-Fi now: yes, channel {}, {mhz} MHz{}, signal {} %, security {} ({heard} access points \
         heard)",
        number(channel, 3).unwrap_or("?"),
        band(mhz),
        number(signal, 3).unwrap_or("?"),
        match security.is_empty() {
            true => "none".into(),
            false => security.join(" and "),
        }
    )
}

/// Whether `iw reg get`'s `out` has a country set, and not which.
fn country(out: &str) -> String {
    let mut says = Vec::new();
    let mut whose = "this computer".to_owned();
    let mut cards = 0;
    for line in out.lines() {
        if line.starts_with("phy#") {
            cards += 1;
            whose = match line.contains("self-managed") {
                true => format!("a card's own rules ({cards})"),
                false => format!("a card ({cards})"),
            };
        } else if let Some(country) = line.strip_prefix("country ") {
            // 00 is the world's rules, and 98 and 99 are none of a country's.
            let set = !["00", "98", "99"]
                .iter()
                .any(|none| country.starts_with(none));
            says.push(format!("{whose}: {}", if set { "set" } else { "not set" }));
        }
    }
    match says.is_empty() {
        true => "country's rules: iw doesn't say".into(),
        false => format!("country's rules, {}", says.join("; ")),
    }
}

/// A Linux host's Bluetooth: what runs it, and each adapter, the service's own among them.
fn bluetooth(host: &Host, files: &Files) -> String {
    let runs = host.runs("bluetoothd");
    let mut says = vec![format!("BlueZ runs: {}", yes(runs))];
    says.push(match host.tool("bluetoothctl", &["--version"], LIMIT) {
        Ok(said) => format!("BlueZ: {}", version(&said.out)),
        Err(why) => format!("BlueZ: {why}"),
    });
    // Links have a name of another form, `hci0:12`.
    let all = host.dir("sys/class/bluetooth");
    let adapters = all
        .iter()
        .filter_map(|name| number(name.strip_prefix("hci")?, 5));
    let adapters: Vec<&str> = adapters.collect();
    if adapters.is_empty() {
        says.push("Bluetooth adapters: none".into());
    }
    for index in adapters {
        let at = format!("sys/class/bluetooth/hci{index}");
        let node = std::fs::canonicalize(host.root.join(&at)).unwrap_or_default();
        let whose = match node.components().any(|c| c.as_os_str() == "virtual") {
            true => "virtual, as the one the sharing service gives this computer".into(),
            false => device(host, &at),
        };
        says.push(format!("adapter {index}: {whose}"));
        says.push(format!("  {}", switches(host, &at)));
        if runs {
            let of = |interface: &str, property: &str| {
                let path = format!("/org/bluez/hci{index}");
                let interface = format!("org.bluez.{interface}1");
                let asked = [
                    "--system",
                    "--auto-start=no",
                    "get-property",
                    "org.bluez",
                    &path,
                    &interface,
                    property,
                ];
                let said = host.ask("busctl", &asked)?;
                let value = said.trim().split_once(' ')?.1.to_owned();
                let is = value == "true" || value == "false" || number(&value, 5).is_some();
                is.then_some(value)
            };
            let known = |value: Option<String>| value.unwrap_or_else(|| "not known".into());
            says.push(format!(
                "  on for this computer: {}; Bluetooth version: {}; advertisements at once: {} in \
                 use, {} more",
                known(of("Adapter", "Powered")),
                known(of("Adapter", "Version").map(|v| bluetooth_version(&v).to_owned())),
                known(of("LEAdvertisingManager", "ActiveInstances")),
                known(of("LEAdvertisingManager", "SupportedInstances")),
            ));
        }
    }
    let sets = files.sets_left(&crate::bluetooth_address::of_controller);
    says.push(match sets {
        Some(0) => "extended advertising for a VM: no, the shared adapter leaves it no set".into(),
        Some(n) => format!("extended advertising for a VM: yes, {n} sets"),
        None => {
            "extended advertising for a VM: not known, as the sharing service has yet to write \
                 it down, which it does as it takes the adapter"
                .into()
        }
    });
    says.join("\n")
}

/// The version of Bluetooth an adapter's controller says it has, by its number.
fn bluetooth_version(number: &str) -> &'static str {
    const VERSIONS: [&str; 17] = [
        "1.0b", "1.1", "1.2", "2.0", "2.1", "3.0", "4.0", "4.1", "4.2", "5.0", "5.1", "5.2", "5.3",
        "5.4", "6.0", "6.1", "6.2",
    ];
    let known = number.parse().ok().and_then(|n: usize| VERSIONS.get(n));
    known.unwrap_or(&"a newer one")
}

/// How a service of the `state` stands.
fn stands(state: State) -> &'static str {
    match state {
        State::NotInstalled => "not installed",
        State::AnotherUsers => "installed for another user of this computer",
        State::NotListening => "installed, and stopped: nothing waits for a VM",
        State::Ready => "installed, and waits for a VM",
        State::NoSystemd => "not running, and not installed, as this computer has no systemd",
    }
}

/// How the two services are installed, and how systemd says they stand.
fn services(host: &Host, installed: &[Installed]) -> String {
    let mut says = Vec::new();
    for service in installed {
        let name = service.name;
        says.push(format!("{name}: {}", stands(service.state)));
        if matches!(service.state, State::NotInstalled | State::NoSystemd) {
            continue;
        }
        let same = |same: Option<bool>| match same {
            Some(true) => "this reims-ctl's",
            Some(false) => "another version's",
            None => "missing, or not for this user to read",
        };
        says.push(format!(
            "  its program: {}; its socket unit: {}; its service unit: {}",
            same(service.program),
            same(service.socket_unit),
            same(service.service_unit)
        ));
        for kind in ["socket", "service"] {
            let unit = format!("{name}.{kind}");
            let fields = "--property=ActiveState,SubState,Result,UnitFileState,NRestarts,\
                          ExecMainCode,ExecMainStatus";
            let said = match host.tool("systemctl", &["show", fields, &unit], LIMIT) {
                Ok(said) => unit_state(&said.out),
                Err(why) => why,
            };
            says.push(format!("  {kind}: {said}"));
        }
    }
    says.join("\n")
}

/// What `systemctl show` says in `out` of a unit, of the properties asked for.
fn unit_state(out: &str) -> String {
    const KNOWN: [(&str, &str); 7] = [
        ("ActiveState", "state"),
        ("SubState", "in detail"),
        ("Result", "last result"),
        ("UnitFileState", "at the computer's start"),
        ("NRestarts", "restarts"),
        ("ExecMainCode", "last exit's kind"),
        ("ExecMainStatus", "last exit's number"),
    ];
    /// systemd's words for them.
    const WORDS: [&str; 34] = [
        "active",
        "inactive",
        "activating",
        "deactivating",
        "failed",
        "reloading",
        "listening",
        "running",
        "dead",
        "start",
        "start-pre",
        "start-post",
        "stop",
        "stop-post",
        "stop-sigterm",
        "auto-restart",
        "exited",
        "success",
        "resources",
        "protocol",
        "timeout",
        "exit-code",
        "signal",
        "core-dump",
        "watchdog",
        "start-limit-hit",
        "oom-kill",
        "trigger-limit-hit",
        "service-start-limit-hit",
        "enabled",
        "disabled",
        "static",
        "masked",
        "linked",
    ];
    let said: Vec<String> = (KNOWN.iter())
        .filter_map(|(key, name)| {
            let mut values = out.lines().filter_map(|l| l.split_once('='));
            let value = values.find(|(k, _)| k == key)?.1;
            let known = WORDS.contains(&value) || number(value, 6).is_some();
            Some(format!(
                "{name} {}",
                if known { value } else { "not known" }
            ))
        })
        .collect();
    match said.is_empty() {
        true => "systemd doesn't know it".into(),
        false => said.join(", "),
    }
}

/// The last lines of the service `name` in this computer's journal, of the shapes in `section`.
fn journal(host: &Host, name: &'static str, section: &'static str) -> String {
    let unit = format!("{name}.service");
    let asked = [
        "--no-pager",
        "--output=json",
        "--output-fields=MESSAGE,SYSLOG_IDENTIFIER",
        "--lines",
        JOURNAL_LINES,
        "--unit",
        &unit,
    ];
    let said = match host.tool("journalctl", &asked, JOURNAL_LIMIT) {
        Ok(said) => said,
        Err(why) => return why,
    };
    let mut lines = Lines::of(section);
    let mut any = false;
    for entry in said.out.lines() {
        let Ok(entry) = serde_json::from_str::<serde_json::Value>(entry) else {
            continue;
        };
        any = true;
        let text = |key: &str| entry.get(key).and_then(serde_json::Value::as_str);
        let at = text("__REALTIME_TIMESTAMP").and_then(|t| t.parse().ok());
        let at = at.map(run::utc);
        // One that is not text is none of the services'.
        let line = text("MESSAGE").unwrap_or_default();
        if text("SYSLOG_IDENTIFIER") == Some("systemd") {
            if let Some(line) = line.strip_prefix(&format!("{unit}: ")) {
                lines.take_known(at, "systemd", line);
            }
            continue;
        }
        let own = line.strip_prefix(&format!("{name}: ")).unwrap_or(line);
        lines.take(at, own);
    }
    let refused = [
        "insufficient permissions",
        "not seeing messages from other users",
    ];
    if !any && refused.iter().any(|why| said.err.contains(why)) {
        return format!(
            "This user may not read the journal. This shows the lines, and asks for a password: \
             sudo journalctl --unit {name}"
        );
    }
    lines.text("No lines: it has not run, or its lines are gone.")
}

/// The wireless lines of each QEMU log there is of the VM, the last start's first, each with the
/// wireless devices its command gave the VM.
fn vm_logs(vm: &Vm) -> Vec<(String, String)> {
    let last = vm.qemu_log();
    let earlier = (1..=4).map(|n| last.with_extension(format!("{n}.log")));
    let logs: Vec<PathBuf> = std::iter::once(last.clone()).chain(earlier).collect();
    let mut sections = Vec::new();
    for log in logs.iter().filter(|log| log.is_file()) {
        let name = log.file_name().unwrap_or_default().to_string_lossy();
        let Ok(bytes) = read_tail(log, LOG_CAP) else {
            continue;
        };
        let head = crate::runtime::run_log(log);
        let started = run::last_start(&head).map(|s| run::utc(s.at));
        let started = started.unwrap_or_else(|| "a time it doesn't name".into());
        let had = devices(&head);
        let mut lines = Lines::of("qemu");
        for line in String::from_utf8_lossy(&bytes).lines() {
            if let Some(said) = wireless_line(line) {
                lines.take(line_time(line), said);
            }
        }
        sections.push((
            format!("logs/{name}, the start of {started}"),
            format!(
                "its QEMU had {had}\n{}",
                lines.text("No line of the Wi-Fi card's or the Bluetooth adapter's.")
            ),
        ));
    }
    if sections.is_empty() {
        sections.push(("the VM's log".into(), "The VM has not been started.".into()));
    }
    sections
}

/// The targets of the library's lines of them, which a start has the library keep with the VM's logs
/// off too ([`crate::qemu`]'s `LOGS_OFF`).
pub(crate) const TARGETS: [&str; 3] = [
    "reims_vgpu::station",
    "reims_vgpu::awdl",
    "reims_vgpu_wireless",
];

/// What a line of a VM's QEMU log says, where it is of its Wi-Fi card or Bluetooth adapter: the
/// library's, `… reims-vgpu WARN reims_vgpu::station: station: …`, or QEMU's own device's,
/// `qemu-system-x86_64: warning: reims-wlan: …`.
fn wireless_line(line: &str) -> Option<&str> {
    if let Some((_, said)) = line.split_once("reims-vgpu ") {
        let (_level, said) = said.split_once(' ')?;
        let target = TARGETS.iter().find(|t| said.starts_with(**t))?;
        return said[target.len()..].split_once(": ").map(|(_, said)| said);
    }
    let (_, said) = line.split_once(": warning: ")?;
    let of = [
        crate::wireless::WIFI_DEVICE,
        crate::wireless::BLUETOOTH_DEVICE,
    ];
    of.iter()
        .any(|d| said.starts_with(&format!("{d}: ")))
        .then_some(said)
}

/// A VM's QEMU log, `log`, for the zip: as it is, but for the lines of the VM's Wi-Fi card and
/// Bluetooth adapter, of which it has what [`report`] copies. The bytes a guest sends with a command
/// the adapter doesn't know can hold an address, and so can an error's text.
pub(super) fn without_private(log: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(log.len());
    for line in log.split_inclusive(|&b| b == b'\n') {
        let text = String::from_utf8_lossy(line);
        let text = text.trim_end_matches(['\r', '\n']);
        let Some(said) = wireless_line(text) else {
            out.extend_from_slice(line);
            continue;
        };
        let copied = lines::copied("qemu", said);
        let copied = copied.as_deref().unwrap_or(NOT_KNOWN);
        out.extend_from_slice(&text.as_bytes()[..text.len() - said.len()]);
        out.extend_from_slice(copied.as_bytes());
        out.push(b'\n');
    }
    out
}

/// What stands for a line of no known shape.
const NOT_KNOWN: &str = "(a line this reims-ctl doesn't know, which is not shown)";

/// The time a log's line starts with, `2026-12-24T10:11:12.345678Z`, to the second.
fn line_time(line: &str) -> Option<String> {
    let word = line.split(' ').take(2).find(|w| w.contains('T'))?;
    let time = word.get(..19)?;
    let is = |(at, c): (usize, char)| match at {
        4 | 7 => c == '-',
        10 => c == 'T',
        13 | 16 => c == ':',
        _ => c.is_ascii_digit(),
    };
    time.char_indices()
        .all(is)
        .then(|| time.replace('T', " ") + " +0000")
}

/// What Windows says of its Wi-Fi: how each adapter its service lists stands, or its error, and
/// whether its location is on.
fn windows_wifi(states: Result<Vec<i32>, u32>, location: Option<bool>) -> String {
    let mut says = Vec::new();
    match states {
        Ok(states) => {
            says.push("Windows' Wi-Fi service (WLAN AutoConfig): runs".to_owned());
            if states.is_empty() {
                says.push("Wi-Fi adapters: none".into());
            }
            for (n, state) in states.iter().enumerate() {
                let state = match state {
                    0 => "off, or not ready",
                    1 => "on a network",
                    2 => "in a network of computers alone",
                    3 => "leaving a network",
                    4 => "on no network",
                    5 => "joining a network",
                    6 => "looking for the network's settings",
                    7 => "proving itself to a network",
                    _ => "in a state reims-ctl doesn't know",
                };
                says.push(format!("adapter {}: {state}", n + 1));
            }
        }
        Err(126) => says.push("Windows' Wi-Fi service: this Windows has none".into()),
        Err(1062) => says.push("Windows' Wi-Fi service (WLAN AutoConfig): doesn't run".into()),
        Err(code) => says.push(format!(
            "Windows' Wi-Fi service: doesn't answer, error {code}"
        )),
    }
    says.push(match location {
        Some(true) => "location: on, for desktop apps too".into(),
        Some(false) => {
            "location: off, or off for desktop apps, so Windows may show no networks".into()
        }
        None => "location: this Windows asks for none to show networks".into(),
    });
    says.push("Bluetooth: a VM on Windows has none of the PC's".into());
    says.join("\n")
}

#[cfg(test)]
mod tests;
