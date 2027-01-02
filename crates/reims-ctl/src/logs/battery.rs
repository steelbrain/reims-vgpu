//! system.txt's section on the battery: why macOS shows none, for a report of a VM whose menu bar
//! has no battery. What the host has reaches macOS in steps, and the section tells where it ended:
//!
//! - **the host's battery** ([`this_computer`]), as the host itself gives it, each power supply with
//!   what it says and what it leaves out: the library takes no battery of scope `Device`, as a
//!   mouse's, none that is not `present`, and none that says nothing of its charge
//!   (crates/reims-vgpu/src/battery.rs);
//! - **macOS's driver** ([`driver`]), as the VM's OpenCore image holds it: one from before the
//!   battery shows none;
//! - **the last two starts' logs** ([`of_run`]): what the library read, whether macOS's driver took
//!   the battery and what it was told, with the lines that say so. A start keeps them with the VM's
//!   logs off too ([`crate::qemu`]'s `LOGS_OFF`).
//!
//! No supply is named: a mouse's has its Bluetooth address or serial number in its name. Nor is
//! the maker, model or serial number of any read.

use crate::host::{Host, Os};
use crate::runtime;
use crate::vm::{Graphics, Vm};
use sha2::{Digest, Sha256};
use std::io;
use std::path::Path;

#[cfg(windows)]
mod windows;

/// How the library's lines of the battery start, past their target: what it read of the host's
/// (`reims_vgpu::battery`), then what it told macOS's driver (`reims_vgpu_graphics::battery`).
const HAS: &str = "the host has a battery";
const HAS_NONE: &str = "the host has no battery";
const NOT_READ: &str = "the host's battery is not read";
const TAKES: &str = "the guest's driver takes the host's battery";
const TAKES_NOT: &str = "the guest's driver doesn't take the host's battery";
const TOLD: &str = "the guest's driver was told the host's battery: ";
const TOLD_NONE: &str = "the guest's driver was told that the host has no battery";

/// The targets of those lines, as a line of the log has them.
const TARGETS: [&str; 2] = [" reims_vgpu::battery: ", " reims_vgpu_graphics::battery: "];

/// The most of a start's lines that the section quotes: its last. The log has them all.
const QUOTED: usize = 8;

/// The section for `vm` on `host`.
pub(super) fn report(vm: &Vm, host: Host) -> String {
    let mut told = format!("this computer:\n{}", this_computer(host.os));
    if vm.config.graphics() != Graphics::ReimsVgpu {
        return told + "\nthe VM's graphics are VMware's, whose macOS driver shows no battery";
    }
    told += &format!("\nmacOS's driver: {}", driver(vm));
    let log = vm.qemu_log();
    for (file, whose) in [
        (log.clone(), "the last start"),
        (log.with_file_name("qemu.1.log"), "the start before it"),
    ] {
        if let Ok(log) = super::read_tail(&file, super::LOG_CAP) {
            let name = file.file_name().unwrap_or_default().to_string_lossy();
            let of = of_run(&String::from_utf8_lossy(&log));
            told += &format!("\n{whose} (logs/{name}): {of}");
        }
    }
    told
}

/// What the host says of its power supplies, a line each.
fn this_computer(os: Os) -> String {
    match os {
        Os::Linux => supplies(Path::new("/")),
        Os::Mac => power_sources(&super::run("pmset", &["-g", "batt"])),
        #[cfg(windows)]
        Os::Windows => windows_says(windows::status()),
        _ => "  not read on this system".to_owned(),
    }
}

/// What a battery's directory may hold that the library reads, and whether the kernel says it is a
/// battery's at all.
const OF_A_SUPPLY: [&str; 14] = [
    "scope",
    "present",
    "status",
    "online",
    "capacity",
    "energy_now",
    "energy_full",
    "charge_now",
    "charge_full",
    "voltage_min_design",
    "voltage_now",
    "power_now",
    "current_now",
    "capacity_level",
];

/// How a read failed, in words: the kind, and the system's number, as some of the kernel's have no
/// kind. Never the error's text, which may have the path.
fn failed(e: &io::Error) -> String {
    match e.raw_os_error() {
        Some(number) => format!("{} (error {number})", e.kind()),
        None => e.kind().to_string(),
    }
}

/// The power supplies the kernel under `root` names, each by its type and a number.
fn supplies(root: &Path) -> String {
    let entries = match std::fs::read_dir(root.join("sys/class/power_supply")) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return "  none: the kernel names no power supplies".to_owned();
        }
        Err(e) => return format!("  its power supplies can't be listed: {}", failed(&e)),
    };
    let read = |file: &Path| {
        let text = std::fs::read_to_string(file)?;
        Ok::<_, io::Error>(text.lines().next().unwrap_or_default().trim().to_owned())
    };
    let mut found: Vec<(String, std::path::PathBuf)> = (entries.flatten())
        .map(|entry| {
            let kind = read(&entry.path().join("type"));
            let kind =
                kind.unwrap_or_else(|e| format!("supply whose type is not read, {}", failed(&e)));
            (kind, entry.path())
        })
        .collect();
    if found.is_empty() {
        return "  none".to_owned();
    }
    found.sort();
    let mut lines = Vec::new();
    let (mut last, mut number) = (None, 0);
    for (kind, dir) in &found {
        number = if last == Some(kind) { number + 1 } else { 1 };
        last = Some(kind);
        let (mut said, mut without) = (Vec::new(), Vec::new());
        for file in OF_A_SUPPLY {
            match read(&dir.join(file)) {
                Ok(value) => said.push(format!("{file} {value}")),
                Err(e) if e.kind() == io::ErrorKind::NotFound => without.push(file),
                Err(e) => said.push(format!("{file} not read: {}", failed(&e))),
            }
        }
        if said.is_empty() {
            said.push("says nothing".to_owned());
        }
        let mut line = format!("  {kind} {number}: {}", said.join(", "));
        // What a charger has not is no news.
        if kind == "Battery" && !without.is_empty() {
            line += &format!("; it has no {}", without.join(", "));
        }
        lines.push(line);
    }
    lines.join("\n")
}

/// The power sources `said`, what `pmset -g batt` wrote, names, without their ids, nor the name of
/// any but the Mac's own battery, as a UPS's is its model.
fn power_sources(said: &str) -> String {
    let mut lines = Vec::new();
    let mut sources = 0;
    for line in said.lines().map(str::trim) {
        if let Some(source) = line.strip_prefix('-') {
            let (name, rest) = source.split_once('\t').unwrap_or((source, "says nothing"));
            let name = match name.starts_with("InternalBattery") {
                true => "internal battery",
                false => "a source that is not the Mac's own battery",
            };
            lines.push(format!("  {name}: {rest}"));
            sources += 1;
        } else if let Some(from) = line.strip_prefix("Now drawing from ") {
            lines.push(format!("  runs on {from}"));
        }
    }
    if lines.is_empty() {
        return "  not known: pmset named no power source".to_owned();
    }
    if sources == 0 {
        lines.push("  no battery".to_owned());
    }
    lines.join("\n")
}

/// What Windows says of the computer's power: `GetSystemPowerStatus`'s fields, as it gives them, and
/// whether it says that the batteries are a UPS's (`GetPwrCapabilities`).
#[cfg(any(windows, test))]
#[derive(Debug)]
struct PowerStatus {
    line: u8,
    flag: u8,
    percent: u8,
    seconds: u32,
    ups: bool,
}

/// `status`, in words beside Windows' own numbers.
#[cfg(any(windows, test))]
fn windows_says(status: io::Result<PowerStatus>) -> String {
    let status = match status {
        Ok(status) => status,
        Err(e) => return format!("  GetSystemPowerStatus failed: {}", failed(&e)),
    };
    let flag = match status.flag {
        255 => "not known",
        flag if flag & 128 != 0 => "no battery",
        flag if flag & 8 != 0 => "a battery that charges",
        _ => "a battery",
    };
    let line = match status.line {
        0 => "on battery",
        1 => "on power",
        _ => "not known",
    };
    let ups = match status.ups {
        true => "; Windows says that it is a UPS's",
        false => "",
    };
    format!(
        "  BatteryFlag {} ({flag}), ACLineStatus {} ({line}), BatteryLifePercent {}, \
         BatteryLifeTime {}{ups}",
        status.flag,
        status.line,
        status.percent,
        status.seconds.cast_signed()
    )
}

/// The bundle of macOS's driver of the device, and its executable in it.
const DRIVER: [&str; 2] = ["ReimsGraphics.kext", "Contents/MacOS/ReimsGraphics"];

/// Which driver of the device's macOS has in `vm`, and whether it shows a battery: as the VM's
/// OpenCore image holds it now.
fn driver(vm: &Vm) -> String {
    let Some(q35) = &vm.config.q35 else {
        return "this reims-ctl's, as each start gives it to an arm64 VM".to_owned();
    };
    let [bundle, executable] = DRIVER;
    let file = format!("EFI/OC/Kexts/{bundle}/{executable}");
    let image = vm.path(&q35.opencore);
    match crate::opencore::read_file(&image, q35.opencore_format, &file) {
        Ok(Some(held)) => {
            let carried = crate::prebuilt::set().ok().and_then(|set| {
                let kext = set.iter().find(|kext| kext.bundle == bundle)?;
                kext.executable_bytes()
            });
            driver_held(&held, carried)
        }
        Ok(None) => "none in the VM's OpenCore image".to_owned(),
        Err(_) => "not known, as the VM's OpenCore image can't be read".to_owned(),
    }
}

/// What the driver says in macOS's log of the host's battery, which one from before it has nowhere.
const SAYS_BATTERY: &[u8] = b"the host's battery";

/// The driver `held`, its executable in the VM's OpenCore image, beside the one this reims-ctl
/// carries.
fn driver_held(held: &[u8], carried: Option<&[u8]>) -> String {
    let whose = match carried == Some(held) {
        true => "this reims-ctl's",
        false => "another build than this reims-ctl's",
    };
    let shows = match held
        .windows(SAYS_BATTERY.len())
        .any(|at| at == SAYS_BATTERY)
    {
        true => "it can show a battery",
        false => "it is from before reims-vgpu showed a battery",
    };
    let sum: String = (Sha256::digest(held).iter())
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("in the VM's OpenCore image, {whose}, and {shows} (SHA-256 {sum})")
}

/// Whether a start whose command in its log is `command` had the library keep its lines of the
/// battery: the filter it gave the library in `REIMS_VGPU_LOG`.
fn kept(command: &[&str]) -> bool {
    let filter = command.iter().rev().find_map(|line| {
        let (_, filter) = line.split_once("REIMS_VGPU_LOG=")?;
        Some(filter.trim_matches(|c| matches!(c, '\'' | '"' | ' ' | '\\')))
    });
    filter.is_some_and(|filter| {
        filter.split(',').any(|part| {
            let level = part.strip_prefix("reims_vgpu::battery=").unwrap_or(part);
            ["info", "debug", "trace"].contains(&level)
        })
    })
}

/// Where the battery's way to macOS ended in the run whose QEMU log is `log`, in a sentence, and
/// under it the lines it goes by.
fn of_run(log: &str) -> String {
    let (command, run) = runtime::last_run(log);
    let lines: Vec<(&str, &str)> = (run.iter())
        .filter_map(|line| {
            let said = |target: &str| Some((*line, line.split_once(target)?.1));
            TARGETS.into_iter().find_map(said)
        })
        .collect();
    // What the host's battery was last, and of the last start of macOS's driver whether it takes
    // one, and what it was told.
    let (mut host, mut takes, mut told) = (None, None, None);
    for (_, said) in &lines {
        if said.starts_with(TAKES) {
            (takes, told) = (Some(true), None);
        } else if said.starts_with(TAKES_NOT) {
            (takes, told) = (Some(false), None);
        } else if said.starts_with(TOLD) || said.starts_with(TOLD_NONE) {
            told = Some(*said);
        } else {
            host = ([HAS, HAS_NONE, NOT_READ].into_iter())
                .find(|what| said.starts_with(what))
                .or(host);
        }
    }
    let ended = match (host, takes, told) {
        _ if lines.is_empty() && !kept(&command) => {
            "not known: it was started by a reims-ctl from before this section, or with a log level \
             that leaves the battery out. Shut macOS down and start the VM again"
                .to_owned()
        }
        _ if lines.is_empty() => {
            "its reims-vgpu is from before it showed a battery, or the run ended before one was \
             read. Once reims-vgpu is updated, macOS has to be shut down and the VM started again"
                .to_owned()
        }
        (Some(NOT_READ), ..) => "reims-vgpu couldn't read this computer's battery".to_owned(),
        (Some(HAS_NONE), ..) => {
            "reims-vgpu found no battery that runs this computer, so macOS shows none".to_owned()
        }
        (_, Some(false), _) => {
            "macOS's driver is from before reims-vgpu showed a battery, so macOS shows none"
                .to_owned()
        }
        (_, _, Some(told)) => match told.strip_prefix(TOLD) {
            Some(battery) => format!(
                "macOS's driver was told of the battery ({battery}): where macOS shows none, its \
                 power source or the menu bar's settings are why"
            ),
            None => "macOS's driver was told that this computer has no battery".to_owned(),
        },
        (None, ..) => "reims-vgpu's read of this computer's battery did not end".to_owned(),
        (_, Some(true), None) => "macOS's driver takes the battery, and was not told of it: the \
             VM's first display did not refresh since"
            .to_owned(),
        (_, None, None) => "reims-vgpu found the battery, and macOS's driver did not start, or \
             this build of reims-vgpu doesn't say what it told the driver"
            .to_owned(),
    };
    let quoted = lines.iter().skip(lines.len().saturating_sub(QUOTED));
    let quoted: String = quoted.map(|(line, _)| format!("\n  {line}")).collect();
    ended + &quoted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::ImageFormat;

    /// The made-up supplies under a root of their own, each its directory's name and its files, and
    /// what the section says of them.
    fn said_of(tag: &str, made: &[(&str, &[(&str, &str)])]) -> String {
        let env = crate::testenv::Env::new(tag);
        let all = env.root.join("sys/class/power_supply");
        std::fs::create_dir_all(&all).unwrap();
        for (name, files) in made {
            std::fs::create_dir_all(all.join(name)).unwrap();
            for (file, text) in *files {
                std::fs::write(all.join(name).join(file), format!("{text}\n")).unwrap();
            }
        }
        supplies(&env.root)
    }

    #[test]
    fn a_laptop_s_two_batteries_are_told_with_what_they_leave_out() {
        let first = [
            ("type", "Battery"),
            ("present", "1"),
            ("status", "Discharging"),
            ("capacity", "57"),
            ("energy_now", "28500000"),
            ("energy_full", "50000000"),
            ("serial_number", "SN-4711"),
            ("manufacturer", "ACME"),
            ("model_name", "Cell 9"),
        ];
        let second = [("type", "Battery"), ("present", "0")];
        let charger = [("type", "Mains"), ("online", "0")];
        let said = said_of(
            "battery-two",
            &[("BAT1", &second), ("BAT0", &first), ("AC", &charger)],
        );
        assert_eq!(
            said,
            "  Battery 1: present 1, status Discharging, capacity 57, energy_now 28500000, \
             energy_full 50000000; it has no scope, online, charge_now, charge_full, \
             voltage_min_design, voltage_now, power_now, current_now, capacity_level\n  \
             Battery 2: present 0; it has no scope, status, online, capacity, energy_now, \
             energy_full, charge_now, charge_full, voltage_min_design, voltage_now, power_now, \
             current_now, capacity_level\n  \
             Mains 1: online 0"
        );
    }

    /// A mouse's battery is told as another device's, and its address and serial number, which its
    /// directory is named by, are not in the report.
    #[test]
    fn a_mouse_s_battery_is_told_without_its_address() {
        let mouse = [
            ("type", "Battery"),
            ("scope", "Device"),
            ("status", "Discharging"),
            ("capacity", "80"),
            ("serial_number", "a0:b1:c2:d3:e4:f5"),
            ("model_name", "Somebody's Mouse"),
        ];
        let name = if cfg!(windows) {
            "hid-a0-b1-c2-d3-e4-f5-battery"
        } else {
            "hid-a0:b1:c2:d3:e4:f5-battery"
        };
        let said = said_of("battery-mouse", &[(name, &mouse)]);
        let begins =
            "  Battery 1: scope Device, status Discharging, capacity 80; it has no present,";
        assert!(said.starts_with(begins), "{said}");
        for private in ["a0", "f5", "hid", "Mouse", "serial", "model"] {
            assert!(!said.contains(private), "{private}: {said}");
        }
    }

    #[test]
    fn a_desktop_has_none() {
        assert_eq!(said_of("battery-desktop", &[]), "  none");
        let env = crate::testenv::Env::new("battery-no-class");
        let none = "  none: the kernel names no power supplies";
        assert_eq!(supplies(&env.root), none);
    }

    /// A value the host refuses is told by the error's kind, without its path.
    #[test]
    fn a_value_that_can_t_be_read_says_why() {
        let env = crate::testenv::Env::new("battery-unread");
        let battery = env.root.join("sys/class/power_supply/secret-name");
        // A directory in a file's place can't be read by anyone, root among them.
        std::fs::create_dir_all(battery.join("capacity")).unwrap();
        std::fs::write(battery.join("type"), "Battery\n").unwrap();
        let said = supplies(&env.root);
        assert!(
            said.starts_with("  Battery 1: capacity not read: "),
            "{said}"
        );
        assert!(!said.contains("secret-name"), "{said}");
    }

    #[test]
    fn a_mac_s_sources_are_told_without_ids_or_a_ups_s_name() {
        let said = "Now drawing from 'Battery Power'\n \
             -InternalBattery-0 (id=4587619)\t80%; discharging; 5:31 remaining present: true\n \
             -Back-UPS ES 700 (id=1234)\t100%; charged; 0:00 remaining present: true\n";
        assert_eq!(
            power_sources(said),
            "  runs on 'Battery Power'\n  \
             internal battery: 80%; discharging; 5:31 remaining present: true\n  \
             a source that is not the Mac's own battery: 100%; charged; 0:00 remaining present: \
             true"
        );
        let desktop = "  runs on 'AC Power'\n  no battery";
        assert_eq!(power_sources("Now drawing from 'AC Power'\n"), desktop);
        let unknown = "  not known: pmset named no power source";
        assert_eq!(power_sources("(pmset: not found)"), unknown);
    }

    #[test]
    fn windows_status_is_told_in_its_numbers_and_in_words() {
        let status = |line, flag, percent, seconds, ups| {
            windows_says(Ok(PowerStatus {
                line,
                flag,
                percent,
                seconds,
                ups,
            }))
        };
        assert_eq!(
            status(0, 0, 57, 11520, false),
            "  BatteryFlag 0 (a battery), ACLineStatus 0 (on battery), BatteryLifePercent 57, \
             BatteryLifeTime 11520"
        );
        let charges = status(1, 8, 57, u32::MAX, true);
        assert!(
            charges.contains("BatteryFlag 8 (a battery that charges), ACLineStatus 1 (on power)")
        );
        assert!(charges.ends_with("BatteryLifeTime -1; Windows says that it is a UPS's"));
        let desktop = status(1, 128, 255, u32::MAX, false);
        assert!(
            desktop.contains("BatteryFlag 128 (no battery)"),
            "{desktop}"
        );
        let unknown = status(255, 255, 255, u32::MAX, false);
        assert!(unknown.contains("BatteryFlag 255 (not known), ACLineStatus 255 (not known)"));
        let refused = windows_says(Err(io::Error::from_raw_os_error(5)));
        assert!(
            refused.starts_with("  GetSystemPowerStatus failed: "),
            "{refused}"
        );
    }

    #[test]
    fn a_driver_from_before_the_battery_is_told_from_one_that_shows_it() {
        let (new, old) = (
            &b"\0no thread call to show the host's battery\n\0"[..],
            &b"old"[..],
        );
        let said = driver_held(new, Some(new));
        let begins =
            "in the VM's OpenCore image, this reims-ctl's, and it can show a battery (SHA-256 ";
        assert!(said.starts_with(begins), "{said}");
        let said = driver_held(old, Some(new));
        let begins = "in the VM's OpenCore image, another build than this reims-ctl's, and it is from \
                      before reims-vgpu showed a battery (SHA-256 ";
        assert!(said.starts_with(begins), "{said}");
    }

    /// The words the section finds the battery by are in both drivers this checkout has.
    #[test]
    fn the_prebuilt_drivers_show_a_battery() {
        let guest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../guest");
        let [bundle, executable] = DRIVER;
        for set in ["prebuilt", "prebuilt-arm64e"] {
            let driver = std::fs::read(guest.join(set).join(bundle).join(executable)).unwrap();
            assert!(
                driver_held(&driver, None).contains("it can show a battery"),
                "{set}"
            );
        }
    }

    /// The library's own sources have the words its lines are found by, in the modules their
    /// targets name.
    #[test]
    fn the_library_writes_the_lines_the_section_reads() {
        let reads = include_str!("../../../reims-vgpu/src/battery.rs");
        for words in [HAS, HAS_NONE, NOT_READ] {
            assert!(reads.contains(&format!("\"{words}")), "{words}");
        }
        let tells = include_str!("../../../reims-vgpu-graphics/src/battery.rs");
        for words in [TAKES, TAKES_NOT, TOLD, TOLD_NONE] {
            assert!(tells.contains(&format!("\"{words}")), "{words}");
        }
    }

    /// The driver is read from the image of the VM itself, and the logs of its last two starts.
    #[test]
    fn a_report_reads_the_vm_s_own_driver_and_its_last_two_logs() {
        let env = crate::testenv::Env::new("battery-report");
        crate::testenv::no_host_tools(&env);
        let old = [(
            "EFI/OC/Kexts/ReimsGraphics.kext/Contents/MacOS/ReimsGraphics",
            &b"old"[..],
        )];
        let image = crate::opencore::tests::image_of(&old);
        let vm = crate::opencore::tests::on_reims_vgpu(&env.root, &image, ImageFormat::Raw);
        std::fs::create_dir_all(vm.logs_dir()).unwrap();
        std::fs::write(
            vm.qemu_log(),
            log(KEEPS, &["reims_vgpu::battery: the host has no battery"]),
        )
        .unwrap();
        std::fs::write(vm.logs_dir().join("qemu.1.log"), log(KEEPS, &[])).unwrap();
        let said = report(&vm, Host::current());
        for part in [
            "this computer:\n  ",
            "\nmacOS's driver: in the VM's OpenCore image, another build than this reims-ctl's, and it \
             is from before reims-vgpu showed a battery",
            "\nthe last start (logs/qemu.log): reims-vgpu found no battery",
            "\nthe start before it (logs/qemu.1.log): its reims-vgpu is from before",
        ] {
            assert!(said.contains(part), "{part}: {said}");
        }
    }

    /// A start's filter that keeps the battery's lines.
    const KEEPS: &str = "warn,reims_vgpu_graphics::size_log=info,reims_vgpu::battery=info";

    /// A VM's QEMU log: a start's head with the library's `filter`, and its run's `lines`.
    fn log(filter: &str, lines: &[&str]) -> String {
        let mut log = format!(
            "reims-ctl 0.1.0 started t at now\n#!/bin/sh\nexport REIMS_VGPU_LOG={filter}\n\
             exec qemu-system-x86_64\n----\n"
        );
        for line in lines {
            log += &format!("2027-01-02T10:00:00.000000Z reims-vgpu INFO {line}\n");
        }
        log
    }

    /// Each place the battery's way to macOS can end is told from the others.
    #[test]
    fn a_log_tells_where_the_battery_s_way_to_macos_ended() {
        let has = "reims_vgpu::battery: the host has a battery: 57 %, in use";
        let takes = "reims_vgpu_graphics::battery: the guest's driver takes the host's battery";
        let takes_not = "reims_vgpu_graphics::battery: the guest's driver doesn't take the host's \
                         battery: it is from before reims-vgpu told one";
        let told = "reims_vgpu_graphics::battery: the guest's driver was told the host's battery: \
                    57 %, in use";
        let told_none = "reims_vgpu_graphics::battery: the guest's driver was told that the host \
                         has no battery";
        let none = "reims_vgpu::battery: the host has no battery";
        let unread = "reims_vgpu::battery: the host's battery is not read, and the guest shows \
                      none: Too many open files";
        let other = "reims_vgpu::graphics: the host has a battery in another line";
        for (filter, lines, want) in [
            (
                "warn,reims_vgpu_window::game=info",
                &[other][..],
                "not known: it was started by",
            ),
            (
                KEEPS,
                &[other],
                "its reims-vgpu is from before it showed a battery, or the run",
            ),
            (
                "info",
                &[],
                "its reims-vgpu is from before it showed a battery, or the run",
            ),
            (
                KEEPS,
                &[unread],
                "reims-vgpu couldn't read this computer's battery",
            ),
            (
                KEEPS,
                &[none, takes],
                "reims-vgpu found no battery that runs this computer",
            ),
            (
                KEEPS,
                &[has, takes_not],
                "macOS's driver is from before reims-vgpu showed a battery",
            ),
            (
                KEEPS,
                &[takes],
                "reims-vgpu's read of this computer's battery did not end",
            ),
            (
                KEEPS,
                &[has, takes],
                "macOS's driver takes the battery, and was not told of it",
            ),
            (
                KEEPS,
                &[has],
                "reims-vgpu found the battery, and macOS's driver did not start",
            ),
            (
                KEEPS,
                &[takes, has, told],
                "macOS's driver was told of the battery (57 %, in use)",
            ),
            // macOS started again, and its driver has been told nothing since.
            (
                KEEPS,
                &[has, takes, told, takes],
                "macOS's driver takes the battery, and was not",
            ),
            // The battery was taken out.
            (
                KEEPS,
                &[has, takes, told, none, told_none],
                "reims-vgpu found no battery that runs",
            ),
        ] {
            let said = of_run(&log(filter, lines));
            assert!(said.starts_with(want), "{want}: {said}");
            let quoted = lines.iter().filter(|line| **line != other).count();
            assert_eq!(said.lines().count(), 1 + quoted, "{said}");
        }
    }

    /// A log of many lines has its last quoted alone.
    #[test]
    fn a_log_s_last_lines_are_quoted() {
        let has = "reims_vgpu::battery: the host has a battery: 57 %, in use";
        let none = "reims_vgpu::battery: the host has no battery";
        let many: Vec<&str> = [has, none].into_iter().cycle().take(40).collect();
        let said = of_run(&log("info", &many));
        assert_eq!(said.lines().count(), 1 + QUOTED, "{said}");
    }
}
