//! What reims-ctl doctor finds of this computer, for the window: what works, what doesn't and what
//! to do about it, in words that name none of reims-ctl's own parts. `reims-ctl doctor` and a bug
//! report keep the lines as they are.

use super::{Check, Host, Mend, Os, Profile, plain};
use crate::commands::of as commands;
use crate::form::sentence;
use crate::runtime;

/// What doctor calls the line of the Windows Hypervisor Platform.
const PLATFORM: &str = "hypervisor platform";

/// What the window says of doctor's `lines` on `host`: first what doesn't work.
pub(super) fn checks_of(host: Host, lines: &[String]) -> Vec<Check> {
    let mut found = lines_of(lines);
    let lacks = |c: &&mut Check| !c.ok && c.detail.contains("brew install ");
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
        let Some((what, detail)) = in_words(host, &c) else {
            continue;
        };
        // A computer has a line for each of its two QEMUs.
        if !said.iter().any(|s| s.what == what && s.ok == c.ok) {
            let (what, detail) = (what.to_string(), plain(&detail));
            said.push(Check { what, detail, ..c });
        }
    }
    said.sort_by_key(|c| c.ok);
    said
}

/// `lines` as they are: "ok   qemu: …" and "FAIL qemu: …"; a line that is neither belongs to the
/// one before it.
pub(super) fn lines_of(lines: &[String]) -> Vec<Check> {
    let off = crate::host::whpx_problem(None);
    let mut checks: Vec<Check> = Vec::new();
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
        checks.push(Check {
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

/// The macOS that a VM of `p` runs, as a person knows it.
fn macos_of(p: Profile) -> &'static str {
    match p {
        Profile::Q35X86_64 => "macOS for Intel Macs",
        Profile::VmappleArm64 => "macOS for Macs with Apple silicon",
    }
}

/// The macOS for whose VMs `host` needs its virtualization.
fn needs_virtualization(host: Host) -> &'static str {
    host.default_profile().map_or("macOS", macos_of)
}

/// What `host` runs, and how fast.
fn runs(host: Host) -> String {
    let of = Profile::supported_on(host).iter();
    let said = of.map(|p| match p.accel(host) {
        "tcg" => format!("{}, several times slower", macos_of(*p)),
        _ => macos_of(*p).to_string(),
    });
    format!("It runs {}.", said.collect::<Vec<_>>().join(", and "))
}

/// `c` in a person's words: what it is about, and what is so. None for what works and is nobody's
/// question, and for what the window says elsewhere.
fn in_words(host: Host, c: &Check) -> Option<(&'static str, String)> {
    let d = c.detail.as_str();
    Some(match (c.what.as_str(), c.ok) {
        ("host", true) => ("macOS", runs(host)),
        ("host", false) => (
            "macOS",
            "No VM runs on this computer. reims-ctl needs a PC with Linux or Windows, a Mac with \
             Apple silicon, or an arm64 computer with Linux."
                .into(),
        ),
        ("files", _) => (
            "Files",
            match between(d, "settings in ", ", VMs and QEMU in ") {
                Some(settings) => format!(
                    "Your VMs are in {}, and reims-ctl's settings in {settings}.",
                    after(d, ", VMs and QEMU in ")
                ),
                None => sentence(d),
            },
        ),
        ("cpu", ok) => ("Processor", processor(d, ok)),
        ("qemu", true) => (
            "QEMU",
            match d.rsplit_once(" (").map(|(_, v)| v.trim_end_matches(')')) {
                Some(version) => format!("Version {version}, the program that runs the VMs."),
                None => sentence(d),
            },
        ),
        ("qemu", false) => (
            "QEMU",
            format!(
                "The program that runs the VMs is missing or can't start. {}",
                sentence(d)
            ),
        ),
        (what, false) if what.starts_with("qemu for ") => (
            "QEMU",
            format!(
                "The program that runs VMs with {} is missing or can't start. {}",
                macos_of(Profile::VmappleArm64),
                sentence(d)
            ),
        ),
        // Windows has a line of its own for its sound devices.
        ("audio backends", _) if host.os != Os::Windows => (
            "Sound",
            match d.contains("(default none)") {
                true => {
                    "VMs are silent, as no sound system runs on this computer. On Linux, start \
                         PipeWire or PulseAudio, then check again."
                        .into()
                }
                false => "VMs play and record on this computer's sound devices.".into(),
            },
        ),
        ("sound", _) if d == "an output device and a recording device" => (
            "Sound",
            "VMs play and record on this computer's sound devices.".into(),
        ),
        ("sound", _) => ("Sound", sentence(d)),
        ("arm64 bundle", false) => (
            "Apple silicon",
            format!(
                "This reims-ctl was built without a part that {} needs. {}",
                macos_of(Profile::VmappleArm64),
                sentence(after(d, "which clang builds: "))
            ),
        ),
        ("release", true) => ("reims-ctl", release(d)),
        ("checkout", true) => (
            "reims-ctl",
            match d.split_once(" at ") {
                Some((folder, _)) => format!("Built from the source in {folder}."),
                None => sentence(d),
            },
        ),
        ("release" | "checkout", false) => (
            "reims-ctl",
            format!("It can't update itself: {}.", d.trim_end_matches('.')),
        ),
        ("kernel", true) => ("Linux", sentence(d)),
        ("kernel", false) => ("Linux", kernel(d)),
        ("/dev/kvm" | PLATFORM, ok) => ("Virtualization", virtualization(host, c, ok)),
        ("/dev/udmabuf", false) => (
            "Graphics memory",
            format!(
                "At high resolutions macOS can crash, at 4K even at its desktop, as the GPU can't \
                 reach a VM's memory by itself. {}",
                sentence(
                    &after(d, "even at its desktop. ")
                        .replace(
                            "Load it with sudo modprobe udmabuf, and put udmabuf in a file in \
                             /etc/modules-load.d to keep it",
                            "Run sudo modprobe udmabuf, and put the word udmabuf in a file in \
                             /etc/modules-load.d to keep it so after a restart",
                        )
                        .replace("Give it to", "Give /dev/udmabuf to")
                        .replace(" that owns it", "")
                )
            ),
        ),
        ("vm.max_map_count", _) => {
            let raised = between(d, "sudo sysctl -w vm.max_map_count=", ",")?;
            let said = format!(
                "The NVIDIA GPU works on copies of a large VM's memory, which is slower. To avoid \
                 them, run sudo sysctl -w vm.max_map_count={raised}, and put \
                 vm.max_map_count={raised} in a file in /etc/sysctl.d to keep it so after a \
                 restart."
            );
            ("Speed", said)
        }
        ("lru_gen min_ttl_ms", _) if d != "0" => (
            "Memory",
            format!(
                "Linux can end a VM while there is still free memory, as it is set up here. To turn \
                 that off, run echo 0 | sudo tee {}, and put the line {} in a file in \
                 /etc/tmpfiles.d, such as /etc/tmpfiles.d/reims-ctl-min-ttl.conf, to keep it off \
                 after a restart.",
                runtime::MIN_TTL_FILE,
                runtime::MIN_TTL_TMPFILES
            ),
        ),
        ("vulkan", ok) => ("Graphics", graphics(host, d, ok)),
        ("usb", ok) => ("USB devices", usb(d, ok)),
        ("reims-util", false) => (
            "New VMs",
            format!(
                "The tool that makes new VMs is missing or out of date. {}",
                sentence(d)
            ),
        ),
        ("window", false) => ("Window", sentence(d)),
        ("desktop session" | "desktop", false) => ("Desktop", sentence(d)),
        // What works, and what the page has a notice of its own for.
        ("Bluetooth sharing" | "ambrosia", _) | (_, true) => return None,
        (_, false) => ("Something else", sentence(&format!("{}: {d}", c.what))),
    })
}

fn processor(d: &str, ok: bool) -> String {
    if ok {
        return match d.strip_suffix(", with AVX2") {
            Some(name) => format!("{name}."),
            None => "It runs macOS.".into(),
        };
    }
    if d.starts_with("arm64 macOS needs") {
        return "This computer's processor can't run macOS: it lacks pointer authentication or LSE \
                atomics, which macOS needs. A Mac with Apple silicon runs it, and so does a newer \
                arm64 computer with Linux."
            .into();
    }
    let name = between(d, "this host's CPU, ", ", has none");
    let name = name.map_or(String::new(), |n| format!(", {n},"));
    let first = crate::host::AVX2_FROM_MACOS;
    format!(
        "This computer's processor{name} lacks AVX2, which macOS {first} and later need. Pick an \
         earlier macOS for a new VM."
    )
}

fn release(d: &str) -> String {
    if let Some((version, kind)) = d.split_once(", following the ") {
        return format!("Version {version}. Its updates are the {kind}.");
    }
    match d.split_once(", updated by ") {
        Some((version, _)) => format!("Version {version}, a package of this system."),
        None => sentence(d),
    }
}

fn kernel(d: &str) -> String {
    let has = between(d, "this host runs ", ", and a VM");
    let needs = between(d, "GPU needs ", " or later");
    let (Some(has), Some(needs)) = (has, needs) else {
        return sentence(d);
    };
    let way = after(d, "then start the VM again");
    let way = if way == d { "" } else { way };
    sentence(&format!(
        "This computer has {has}, and VMs need {needs} or later to use the GPU. Install a newer \
         kernel, and restart this computer{way}"
    ))
}

/// What a VM needs to run on the computer's processor itself: KVM on Linux, the Windows Hypervisor
/// Platform on Windows.
fn virtualization(host: Host, c: &Check, ok: bool) -> String {
    let d = c.detail.as_str();
    let of = needs_virtualization(host);
    let unneeded = format!("Off. No VM here needs it, but one with {of} does.");
    if c.what == PLATFORM {
        return match ok {
            true if d == "on, with a hypervisor running" => "On.".into(),
            true if d.starts_with("off") => format!(
                "{unneeded} Turn Windows Hypervisor Platform on in Windows Features for one, and \
                 restart Windows."
            ),
            true => format!(
                "{unneeded} Turn virtualization (VT-x or AMD-V) on in the PC's firmware settings \
                 for one."
            ),
            false if c.can_turn_on => {
                "Windows Hypervisor Platform, the part of Windows that VMs run on, is off. Turn it \
                 on, then restart Windows. If you have just turned it on, it works after the \
                 restart."
                    .into()
            }
            false => sentence(d),
        };
    }
    if d == "usable" {
        return "On.".into();
    }
    if ok {
        return format!(
            "{unneeded} For one, {}.",
            after(d, "would, so for one, ").trim_end_matches('.')
        );
    }
    let fix = sentence(after(d, ": "));
    match fix.starts_with("Add yourself") {
        true => format!(
            "This account may not use this computer's virtualization, KVM, which VMs run on. {fix}"
        ),
        false => format!("This computer's virtualization, KVM, which VMs run on, is off. {fix}"),
    }
}

fn graphics(host: Host, d: &str, ok: bool) -> String {
    if host.os == Os::Mac {
        if ok {
            return "Ready.".into();
        }
        let from = d
            .find("install Homebrew (")
            .or_else(|| d.find("run brew install"));
        let how = from.map(|i| &d[i..]).unwrap_or(d);
        let how = how.split_once(" (VMs run on").map_or(how, |(how, _)| how);
        return format!(
            "VMs draw with Mesa and the Vulkan loader, which this Mac lacks, and which need macOS \
             26 or later. {}",
            sentence(how)
        );
    }
    if !ok {
        return match d.strip_prefix("no GPU found: ") {
            Some(why) => format!("No GPU was found. {}", sentence(why)),
            None => sentence(d),
        };
    }
    // Each by its name alone, without its kind and its driver's file; and not the CPU, which draws
    // where there is no GPU.
    let names = d.split("; ").filter(|g| !g.contains(" (cpu"));
    let names: Vec<&str> = names
        .map(|g| g.rsplit_once(" (").map_or(g, |(name, _)| name))
        .collect();
    match names.is_empty() {
        true => d.to_string(),
        false => format!("{}.", names.join(", ")),
    }
}

fn usb(d: &str, ok: bool) -> String {
    if let Some((n, _)) = d.split_once(" to pass through") {
        return format!("{n} plugged in that a VM can have.");
    }
    if d.starts_with("no devices plugged in") {
        return "None is plugged in.".into();
    }
    if let Some((which, fix)) = d
        .strip_prefix("you can't open ")
        .and_then(|d| d.split_once("): "))
    {
        let n = which.split_once(" (").map_or(which, |(n, _)| n);
        return format!(
            "This account may not open {n}, so a VM can't have them. {}",
            sentence(fix)
        );
    }
    match d.strip_prefix("this QEMU has no usb-host, which passes USB devices through: ") {
        Some(fix) => format!(
            "The QEMU here can't give a VM a USB device. {}",
            sentence(fix)
        ),
        None if ok => sentence(d),
        None => format!("A VM can't have any. {}", sentence(d)),
    }
}
