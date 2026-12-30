//! What reims-ctl doctor finds of this computer, for the window: what works, what doesn't and what
//! to do about it, in words that name none of reims-ctl's own parts. `reims-ctl doctor` and a bug
//! report keep the lines as they are.

use super::{Check, Host, Mend, Os, Profile, macos_of, plain};
use crate::commands::{of as commands, sentence as without};
use crate::form::sentence;
use crate::runtime;
use crate::words::Words;

/// What doctor calls the line of the Windows Hypervisor Platform.
const PLATFORM: &str = "hypervisor platform";

/// A line of doctor's.
#[derive(Clone, Debug)]
pub(super) struct Line {
    pub ok: bool,
    pub what: String,
    pub detail: String,
    /// See [`Check::can_turn_on`].
    can_turn_on: bool,
    mend: Option<Mend>,
}

/// What the window says of doctor's `lines` on `host`: first what doesn't work.
pub(super) fn checks_of(host: Host, lines: &[String]) -> Vec<Check> {
    let mut found = lines_of(lines);
    let lacks = |c: &&mut Line| !c.ok && c.detail.contains("brew install ");
    if let Some(c) = found.iter_mut().find(lacks) {
        c.mend = match c.detail.contains(crate::install::HOMEBREW_PAGE) {
            true => Some(Mend::GetHomebrew),
            false => (commands(&c.detail).into_iter())
                .find(|c| c.starts_with("brew install "))
                .map(Mend::Install),
        };
    }
    let mut said: Vec<Check> = Vec::new();
    for c in found {
        let Some((what, words)) = in_words(host, &c) else {
            continue;
        };
        // A computer has a line for each of its two QEMUs.
        if !said.iter().any(|s| s.what == what && s.ok == c.ok) {
            let words = words.map(plain);
            let run = commands(&words.said);
            // What an earlier one's command mends too needs no more of the person.
            if !c.ok && !run.is_empty() && said.iter().any(|s| !s.ok && s.run == run) {
                continue;
            }
            said.push(Check {
                ok: c.ok,
                what: what.to_string(),
                said: without(&words.said),
                more: words.more,
                run,
                can_turn_on: c.can_turn_on,
                mend: c.mend,
            });
        }
    }
    said.sort_by_key(|c| c.ok);
    said
}

/// `lines` as they are: "ok   qemu: …" and "FAIL qemu: …"; a line that is neither belongs to the
/// one before it.
pub(super) fn lines_of(lines: &[String]) -> Vec<Line> {
    let off = crate::host::whpx_problem(None);
    let mut checks: Vec<Line> = Vec::new();
    for line in lines {
        let (ok, rest) = match (line.strip_prefix("ok  "), line.strip_prefix("FAIL")) {
            (Some(rest), _) => (true, rest),
            (_, Some(rest)) => (false, rest),
            _ => {
                if let Some(last) = checks.last_mut() {
                    last.detail.push('\n');
                    last.detail.push_str(line.trim());
                }
                continue;
            }
        };
        let (what, detail) = rest.trim_start().split_once(": ").unwrap_or((rest, ""));
        checks.push(Line {
            ok,
            what: what.trim().to_string(),
            detail: detail.to_string(),
            can_turn_on: !ok && what.trim() == PLATFORM && off == Some(detail),
            mend: None,
        });
    }
    checks
}

/// What comes after `lead` in `s`, up to `end`.
fn between<'a>(s: &'a str, lead: &str, end: &str) -> Option<&'a str> {
    let (_, rest) = s.split_once(lead)?;
    rest.split_once(end).map(|(said, _)| said)
}

/// What comes after `lead` in `s`; all of `s` where it has no `lead`.
fn after<'a>(s: &'a str, lead: &str) -> &'a str {
    s.split_once(lead).map_or(s, |(_, rest)| rest)
}

/// The macOS for whose VMs `host` needs its virtualization.
fn needs_virtualization(host: Host) -> &'static str {
    host.default_profile().map_or("macOS", macos_of)
}

/// What `host` runs, and how fast.
fn runs(host: Host) -> Words {
    let of = Profile::supported_on(host);
    let slow = |p: &Profile| crate::engine::known(*p, host).emulates(*p, host);
    let named = of.iter().map(|p| {
        let name = macos_of(*p).trim_end_matches(" macOS");
        match slow(p) {
            true => format!("{name} (emulated)"),
            false => name.to_string(),
        }
    });
    let named = named.collect::<Vec<_>>().join(", ");
    let more = match of.iter().any(slow) {
        true => "Emulated, macOS runs several times slower.",
        false => "",
    };
    Words::new(named, more)
}

/// `c` in a person's words: what it is about, and what is so, by a name or a number alone where it
/// works. None for what is nobody's question, and for what the window says elsewhere.
fn in_words(host: Host, c: &Line) -> Option<(&'static str, Words)> {
    let d = c.detail.as_str();
    let only = |said: String| Words::new(said, "");
    Some(match (c.what.as_str(), c.ok) {
        ("host", true) => ("macOS", runs(host)),
        ("host", false) => (
            "macOS",
            only(
                "No VM runs on this computer. reims-ctl needs a PC with Linux or Windows, a Mac with \
                 Apple silicon, or an arm64 computer with Linux."
                    .into(),
            ),
        ),
        ("files", _) => (
            "Files",
            match between(d, "settings in ", ", VMs and QEMU in ") {
                Some(settings) => Words::new(
                    after(d, ", VMs and QEMU in "),
                    format!("Your VMs are there. reims-ctl's settings are in {settings}."),
                ),
                None => only(sentence(d)),
            },
        ),
        ("cpu", ok) => ("Processor", processor(d, ok)),
        ("qemu", true) => (
            "QEMU",
            only(match d.rsplit_once(" (").map(|(_, v)| v.trim_end_matches(')')) {
                Some(version) => after(version, "version ").to_string(),
                None => sentence(d),
            }),
        ),
        ("qemu", false) => (
            "QEMU",
            Words::new(sentence(d), "QEMU is the program that runs the VMs."),
        ),
        (what, false) if what.starts_with("qemu for ") => (
            "QEMU",
            Words::new(
                sentence(d),
                format!(
                    "This QEMU is the program that runs VMs with {}.",
                    macos_of(Profile::VmappleArm64)
                ),
            ),
        ),
        // Windows has a line of its own for its sound devices.
        ("audio backends", _) if host.os != Os::Windows => (
            "Sound",
            only(match d.contains("(default none)") {
                true => "VMs are silent, as no sound system runs on this computer. Start PipeWire or \
                         PulseAudio, then check again."
                    .into(),
                false => "Ready".into(),
            }),
        ),
        ("sound", _) if d == "an output device and a recording device" => {
            ("Sound", only("Ready".into()))
        }
        ("sound", _) => ("Sound", only(sentence(d))),
        ("arm64 bundle", false) => (
            "Apple silicon",
            Words::new(
                sentence(after(d, "which clang builds: ")),
                format!(
                    "This reims-ctl was built without a part that {} needs.",
                    macos_of(Profile::VmappleArm64)
                ),
            ),
        ),
        ("release", true) => ("reims-ctl", only(release(d))),
        ("checkout", true) => (
            "reims-ctl",
            only(match d.split_once(" at ") {
                Some((folder, _)) => format!("Built from {folder}"),
                None => d.to_string(),
            }),
        ),
        ("release" | "checkout", false) => (
            "reims-ctl",
            only(format!(
                "It can't update itself: {}.",
                d.trim_end_matches('.')
            )),
        ),
        ("kernel", true) => ("Linux", only(after(d, "Linux ").to_string())),
        ("kernel", false) => ("Linux", kernel(d)),
        ("/dev/kvm" | PLATFORM, ok) => ("Virtualization", virtualization(host, c, ok)),
        ("/dev/udmabuf", false) => {
            let way = after(d, "even at its desktop. ")
                .replace(
                    "Load it with sudo modprobe udmabuf, and put udmabuf in a file in \
                     /etc/modules-load.d to keep it",
                    "Run sudo modprobe udmabuf, and put the word udmabuf in a file in \
                     /etc/modules-load.d to keep it so after a restart",
                )
                .replace("Give it to", "Give /dev/udmabuf to")
                .replace(" that owns it", "");
            (
                "Graphics memory",
                Words::new(
                    format!("macOS can crash at high resolutions. {}", sentence(&way)),
                    "The GPU can't reach a VM's memory by itself. At 4K, macOS can crash even at its \
                     desktop.",
                ),
            )
        }
        ("vm.max_map_count", _) => {
            let raised = between(d, "sudo sysctl -w vm.max_map_count=", ",")?;
            let said = format!(
                "Large VMs are slower on the NVIDIA GPU. Run sudo sysctl -w \
                 vm.max_map_count={raised} to mend that."
            );
            let more = format!(
                "Without it the GPU works on copies of a large VM's memory. It lasts until a \
                 restart. To keep it, put vm.max_map_count={raised} in a file in /etc/sysctl.d."
            );
            ("Speed", Words::new(said, more))
        }
        ("lru_gen min_ttl_ms", _) if d != "0" => {
            let said = format!(
                "Linux can end a VM while there is still free memory. Run echo 0 | sudo tee {} to \
                 turn that off.",
                runtime::MIN_TTL_FILE,
            );
            let more = format!(
                "It lasts until a restart. To keep it, put the line {} in a file in \
                 /etc/tmpfiles.d, such as /etc/tmpfiles.d/reims-ctl-min-ttl.conf.",
                runtime::MIN_TTL_TMPFILES
            );
            ("Memory", Words::new(said, more))
        }
        ("vulkan", ok) => ("Graphics", graphics(host, d, ok)),
        ("usb", ok) => ("USB devices", usb(d, ok)),
        ("reims-util", false) => (
            "New VMs",
            Words::new(sentence(d), "reims-util is the tool that makes new VMs."),
        ),
        ("window", false) => ("Window", only(sentence(d))),
        ("desktop session" | "desktop", false) => ("Desktop", only(sentence(d))),
        // What works, and what the page has a notice of its own for.
        ("Bluetooth sharing" | "ambrosia", _) | (_, true) => return None,
        (_, false) => (
            "Something else",
            only(sentence(&format!("{}: {d}", c.what))),
        ),
    })
}

fn processor(d: &str, ok: bool) -> Words {
    if ok {
        return Words::new(d.strip_suffix(", with AVX2").unwrap_or("Ready"), "");
    }
    if d.starts_with("arm64 macOS needs") {
        return Words::new(
            "This computer's processor can't run macOS.",
            "It lacks pointer authentication or LSE atomics, which macOS needs. A Mac with Apple \
             silicon runs it, and so does a newer arm64 computer with Linux.",
        );
    }
    let first = crate::host::AVX2_FROM_MACOS;
    Words::new(
        format!(
            "This computer's processor lacks AVX2, which macOS {first} and later need. Pick an \
             earlier macOS for a new VM."
        ),
        "",
    )
}

fn release(d: &str) -> String {
    if let Some((_, kind)) = d.split_once(", following the ") {
        let kind = sentence(kind);
        return kind.trim_end_matches('.').to_string();
    }
    match d.contains(", updated by ") {
        true => "A package of this system".into(),
        false => d.to_string(),
    }
}

fn kernel(d: &str) -> Words {
    let has = between(d, "this host runs ", ", and a VM");
    let needs = between(d, "GPU needs Linux ", " or later");
    let (Some(has), Some(needs)) = (has, needs) else {
        return Words::new(sentence(d), "");
    };
    let way = after(d, "then start the VM again");
    let way = if way == d { "" } else { way };
    // Where a distribution's own way has a page, that is no part of what to do first.
    let backports = "https://backports.debian.org/Instructions/";
    let page = format!("trixie-backports to apt's sources ({backports})");
    let more = match way.contains(&page) {
        true => format!("{backports} says how to add them."),
        false => String::new(),
    };
    let way = way.replace(&page, "them to apt's sources").replacen(
        " has one ",
        " has a newer kernel ",
        1,
    );
    let way = match way.strip_prefix(". ") {
        Some(way) => sentence(way),
        None => "Install a newer kernel, and restart.".into(),
    };
    Words::new(
        format!("This computer has {has}, and VMs need {needs} or later. {way}"),
        more,
    )
}

/// What a VM needs to run on the computer's processor itself: KVM on Linux, the Windows Hypervisor
/// Platform on Windows.
fn virtualization(host: Host, c: &Line, ok: bool) -> Words {
    let d = c.detail.as_str();
    let of = needs_virtualization(host);
    let unneeded = format!("No VM here needs it, but one with {of} does.");
    let off = |how: String| Words::new("Off", format!("{unneeded} {how}"));
    if c.what == PLATFORM {
        // Where Rootstock could run them on it (`crate::cli::hypervisor_line`).
        let rootstock = |how: &str| {
            Words::new(
                "Off",
                format!(
                    "Without it, a VM with {} runs on QEMU's own emulator, and with it on \
                     Rootstock. {how}",
                    macos_of(Profile::VmappleArm64)
                ),
            )
        };
        return match ok {
            true if d == "on, with a hypervisor running" => Words::new("On", ""),
            true if d.starts_with("off") && d.contains("Rootstock") => rootstock(
                "Turn Windows Hypervisor Platform on in Windows Features, and restart Windows.",
            ),
            true if d.contains("Rootstock") => rootstock(
                "If you have just turned Windows Hypervisor Platform on, restart Windows. \
                 Otherwise turn virtualization (VT-x or AMD-V) on in the PC's firmware settings.",
            ),
            true if d.starts_with("off") => off(
                "Turn Windows Hypervisor Platform on in Windows Features for one, and restart \
                 Windows."
                    .into(),
            ),
            true => off(
                "Turn virtualization (VT-x or AMD-V) on in the PC's firmware settings for one."
                    .into(),
            ),
            false if c.can_turn_on => Words::new(
                "Windows Hypervisor Platform is off. Turn it on, then restart Windows.",
                "It is the part of Windows that VMs run on. Windows asks for an administrator, and \
                 can take a few minutes. If you have just turned it on, it works after the restart.",
            ),
            false => Words::new(sentence(d), ""),
        };
    }
    if d == "usable" {
        return Words::new("On", "");
    }
    // Rootstock runs on it, and QEMU's own emulator without (`crate::cli::kvm_line`).
    if let Some((_, fix)) = d.split_once("run on Rootstock: ") {
        let arm = macos_of(Profile::VmappleArm64);
        let fix = sentence(fix);
        let why = match fix.starts_with("Add yourself") {
            true => "This account may not use KVM",
            false => "KVM is off",
        };
        return Words::new(
            format!("{why}, so {arm} runs several times slower. {fix}"),
            "KVM is Linux's virtualization. With it, the VM runs on Rootstock.",
        );
    }
    if ok {
        return off(format!(
            "For one, {}.",
            after(d, "would, so for one, ").trim_end_matches('.')
        ));
    }
    let fix = sentence(after(d, ": "));
    let said = match fix.starts_with("Add yourself") {
        true => format!("This account may not use KVM, which VMs run on. {fix}"),
        false => format!("KVM, which VMs run on, is off. {fix}"),
    };
    Words::new(said, "KVM is Linux's virtualization.")
}

fn graphics(host: Host, d: &str, ok: bool) -> Words {
    if host.os == Os::Mac {
        if ok {
            return Words::new("Ready", "");
        }
        let page = format!(" ({})", crate::install::HOMEBREW_PAGE);
        let from = d
            .find("install Homebrew (")
            .or_else(|| d.find("run brew install"));
        let how = from.map(|i| &d[i..]).unwrap_or(d);
        let how = how.split_once(" (VMs run on").map_or(how, |(how, _)| how);
        let more = match how.contains(&page) {
            true => "Its page has the one line that installs it. Come back here when it is done.",
            false => "Homebrew lists them in a Terminal window and asks first.",
        };
        return Words::new(
            format!(
                "VMs need Mesa and the Vulkan loader, which this Mac lacks. {}",
                sentence(&how.replace(&page, ""))
            ),
            format!("They need macOS 26 or later. {more}"),
        );
    }
    if !ok {
        let said = match d.strip_prefix("no GPU found: ") {
            Some(why) => format!("No GPU was found. {}", sentence(why)),
            None => sentence(d),
        };
        return Words::new(said, "");
    }
    // Each by its name alone, without its kind and its driver's file, and its driver's own name for
    // it; and not the CPU, which draws where there is no GPU.
    let names = d.split("; ").filter(|g| !g.contains(" (cpu"));
    let bare = |g: &str| g.split(" (").next().unwrap_or(g).to_string();
    let names: Vec<String> = names.map(bare).collect();
    let said = match names.is_empty() {
        true => d.to_string(),
        false => names.join(", "),
    };
    Words::new(said, "")
}

fn usb(d: &str, ok: bool) -> Words {
    let only = |said: &str| Words::new(said, "");
    if let Some((n, _)) = d.split_once(" to pass through") {
        return only(n);
    }
    if d.starts_with("no devices plugged in") {
        return only("None plugged in");
    }
    if let Some((which, fix)) = d
        .strip_prefix("you can't open ")
        .and_then(|d| d.split_once("): "))
    {
        let n = which.split_once(" (").map_or(which, |(n, _)| n);
        // The command that adds the udev rule.
        if let Some((_, command)) = fix.split_once('\n') {
            return only(&format!(
                "This account may not open {n}, so a VM can't have them. To allow it, run this:\n\
                 {command}"
            ));
        }
        let fix = sentence(fix);
        if commands(&fix).is_empty() {
            let more = format!("This account may not open them. {fix}");
            return Words::new(format!("A VM can't have {n}."), more);
        }
        let said = format!("This account may not open {n}, so a VM can't have them. {fix}");
        return only(&said);
    }
    match d.strip_prefix("this QEMU has no usb-host, which passes USB devices through: ") {
        Some(fix) => only(&format!(
            "The QEMU here can't give a VM a USB device. {}",
            sentence(fix)
        )),
        None if ok => only(&sentence(d)),
        None => only(&format!("A VM can't have any. {}", sentence(d))),
    }
}
