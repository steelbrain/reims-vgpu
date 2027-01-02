//! What a Linux host's kernel said of its GPUs around a VM's last run, and of KVM since the
//! computer started ([`kvm`], a section of system.txt). The GPUs' lines are a report's
//! `display-resets.txt`, which is Windows' own record on a Windows host ([`super::resets`]): a driver
//! that reset a hung GPU, a fault it reported, a GPU that left its bus. A lost Vulkan device says only
//! that it is lost; the kernel's driver says why.
//!
//! The kernel's lines come from the journal, or from `dmesg` where this computer has none, as the
//! user may read them: many distributions let the first user, and some no one but root. reims-ctl
//! asks for no other rights, and where the user may not, it gives the command that reads them
//! ([`not_read`]). Whose work a reset ended is in logs/qemu.log all the same, from Linux 6.17 and
//! not for NVIDIA's cards: the library hears it from the kernel (reims-vgpu-vulkan's
//! `os/linux/gpu_resets.rs`).
//!
//! A report is attached to public bug reports, so only a line that is KVM's, or one that names a GPU's driver or an
//! IOMMU, with a word of a fault or the program a driver blames, goes in ([`of_a_gpu`]), without
//! the computer's name, which the journal's own text has, and with every program's name left out
//! but QEMU's ([`without_programs`]).

use super::resets::{Window, line_time, utc};
use super::run_limited;
use std::process::Command;
use std::time::Duration;

/// How long the journal, and dmesg, may take each.
const LIMIT: Duration = Duration::from_secs(5);

/// How many of the kernel's newest lines in the window are looked through.
const LOOKED: usize = 20_000;

/// How many lines the file holds at most: the first ones, which have the cause, and the newest.
const KEPT: [usize; 2] = [100, 100];

/// How often a line goes in that differs from another by its numbers alone: the NVIDIA driver writes
/// some of its own checks' failures hundreds of times a day, around the one line of a lost GPU.
const REPEATS: usize = 3;

/// Microseconds in a second.
const MICROS: i64 = super::resets::MICROS;

/// What a line of a GPU's driver, or of an IOMMU, has.
const DRIVERS: [&str; 14] = [
    "amdgpu", "amdkfd", "radeon", "i915", " xe ", "xe 0000:", "nouveau", "nvrm", "nvidia", "[drm",
    "amd-vi", "dmar", "iommu", "vfio",
];

/// A word of a line that tells a fault.
const FAULTS: [&str; 14] = [
    "hang",
    "hung",
    "reset",
    "timeout",
    "timed out",
    "timedout",
    "fault",
    "xid",
    "lost",
    "fail",
    "error",
    "fallen",
    "wedged",
    "blocked",
];

/// Whether the kernel's `line` tells a fault of a GPU's or of an IOMMU, or which program's work a
/// GPU's driver blames, which amdgpu says on a line of its own: whether it was QEMU's decides most
/// reports. Never a line of the audit's, nor another that names a program by `comm`: neither is a
/// driver's, and either may have a path or a program's name anywhere.
fn of_a_gpu(line: &str) -> bool {
    let line = line.to_ascii_lowercase();
    if line.starts_with("audit") || line.contains("comm=") || line.contains("comm:") {
        return false;
    }
    let has = |line: &str, words: &[&str]| words.iter().any(|word| line.contains(word));
    let blames = (line.split_once("process ")).is_some_and(|(_, name)| name.contains(" pid "));
    // "default" is no fault.
    has(&line, &DRIVERS) && (blames || has(&line.replace("default", ""), &FAULTS))
}

/// Whether the kernel's `line` is KVM's, or tells of a VM's processor, whose thread is `CPU 0/KVM`.
fn of_kvm(line: &str) -> bool {
    !line.starts_with("audit") && line.to_ascii_lowercase().contains("kvm")
}

/// The forms in which a driver names the program whose work failed, in small letters: what stands
/// before its name and after it. amdgpu's `process NAME pid 12` and `thread NAME pid 12`, with a
/// capital in newer kernels, the NVIDIA driver's `name=NAME,`, i915's `in NAME [12]` and xe's
/// `Process: NAME [12]`.
const PROGRAMS: [(&str, &str); 5] = [
    ("process ", " pid "),
    ("thread ", " pid "),
    ("name=", ","),
    (" in ", " ["),
    ("process: ", " ["),
];

/// What a report has in the place of a program's name.
const PROGRAM: &str = "<program>";

/// Whether a name the kernel gives a program, its first 15 bytes, is QEMU's or one of its threads'.
fn ours(name: &str) -> bool {
    let ours = ["qemu", "reims", "m2v-"];
    name.is_empty() || name == PROGRAM || ours.iter().any(|of| name.starts_with(of))
}

/// `line` with [`PROGRAM`] for the name of each program but QEMU: in each driver's own form
/// ([`PROGRAMS`]), and then wherever a name stands before its number in brackets, `NAME[12]`, as
/// i915's `NAME[12] context reset`, nouveau's `channel 7 [00ff85d000 NAME[12]]`, and forms not
/// known here.
fn without_programs(line: &str) -> String {
    let mut line = line.to_owned();
    for (before, after) in PROGRAMS {
        let mut from = 0;
        while let Some(at) = line[from..].to_ascii_lowercase().find(before) {
            let start = from + at + before.len();
            // amdgpu's `Process information: process NAME pid 12`.
            if line[start..].starts_with("information: process ") {
                from = start;
                continue;
            }
            // A line that ends in the name has it all the same.
            let end = line[start..].find(after).map(|len| start + len);
            let Some(end) = end.or((before == "name=").then_some(line.len())) else {
                break;
            };
            from = hide(&mut line, start, end);
        }
    }
    let mut from = 0;
    while let Some(at) = line[from..].find('[') {
        let bracket = from + at;
        from = bracket + 1;
        let number = line[from..].split(']').next().unwrap_or_default();
        if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        // [`PROGRAMS`] has seen to the forms with a space before the bracket.
        let before = &line[..bracket];
        if before.ends_with(' ') || before.rsplit(' ').next().is_some_and(ours) {
            continue;
        }
        // A name may have spaces, so it goes back to what no name has, but a channel's address.
        let mut start = before
            .rfind(['[', ']', '(', ')', ','])
            .map_or(0, |at| at + 1);
        start = start.max(before.rfind(": ").map_or(0, |at| at + 2));
        let name = &before[start..];
        start += name.len() - name.trim_start().len();
        if let Some((address, name)) = before[start..].split_once(' ')
            && address.len() >= 8
            && address.bytes().all(|b| b.is_ascii_hexdigit())
        {
            start = bracket - name.len();
        }
        from = hide(&mut line, start, bracket) + 1;
    }
    line
}

/// Puts [`PROGRAM`] into `line` from `start` to `end`, where that is no name of [`ours`]; answers
/// where it, or the name, ends.
fn hide(line: &mut String, start: usize, end: usize) -> usize {
    if ours(&line[start..end]) {
        return end;
    }
    line.replace_range(start..end, PROGRAM);
    start + PROGRAM.len()
}

/// The kernel's lines in `json`, the journal's entries as `journalctl --output=json` writes them,
/// each with its time.
fn entries(json: &str) -> Vec<(i64, String)> {
    let entry = |line: &str| {
        let entry: serde_json::Value = serde_json::from_str(line).ok()?;
        let at = entry.get("__REALTIME_TIMESTAMP")?.as_str()?.parse().ok()?;
        // Bytes, where the text is not UTF-8 or holds a control character.
        let text = match entry.get("MESSAGE")? {
            serde_json::Value::String(text) => text.clone(),
            serde_json::Value::Array(bytes) => {
                let bytes = bytes.iter().filter_map(|b| u8::try_from(b.as_u64()?).ok());
                String::from_utf8_lossy(&bytes.collect::<Vec<u8>>()).into_owned()
            }
            _ => return None,
        };
        Some((at, text))
    };
    json.lines().filter_map(entry).collect()
}

/// The kernel's lines in `text`, as `dmesg --time-format iso` writes them (`2026-12-12T07:31:34,
/// 026882+00:00 text`, asked in UTC), each with its time.
fn ring(text: &str) -> Vec<(i64, String)> {
    let line = |line: &str| {
        let (stamp, text) = line.split_once(' ')?;
        let stamp = stamp.strip_suffix("+00:00")?.replace(',', ".");
        Some((line_time(&format!("{stamp}Z x"))?, text.to_owned()))
    };
    text.lines().filter_map(line).collect()
}

/// The lines of `lines` in `w` that are `of` what is told, as a report has them; `none` where there
/// is none.
fn told(mut lines: Vec<(i64, String)>, w: &Window, of: fn(&str) -> bool) -> String {
    lines.retain(|(at, line)| (w.from..=w.to).contains(at) && of(line));
    lines.sort_by_key(|(at, _)| *at);
    let mut seen = std::collections::HashMap::<String, usize>::new();
    let all = lines.len();
    lines.retain(|(_, line)| {
        let same = line.chars().filter(|c| !c.is_ascii_digit()).collect();
        let times = seen.entry(same).or_default();
        *times += 1;
        *times <= REPEATS
    });
    let again = all - lines.len();
    let mut said: Vec<String> = (lines.iter())
        .map(|(at, line)| format!("{} {}", utc(*at), without_programs(line.trim())))
        .collect();
    let [first, newest] = KEPT;
    if said.len() > first + newest {
        let out = said.len() - first - newest;
        let left = format!("… {out} more …");
        said.splice(first..first + out, [left]);
    }
    if said.is_empty() {
        return "none".to_owned();
    }
    if again > 0 {
        said.push(format!(
            "({again} more differ from a line above by their numbers alone)"
        ));
    }
    said.join("\n")
}

/// What the kernel said in `w` that is `of` what is told, from the journal, or dmesg where that
/// answers nothing; `None` where the user may read neither. The journal is asked with `more` too.
fn said(w: &Window, of: fn(&str) -> bool, more: &[&str]) -> Option<String> {
    let secs = |t: i64, up: i64| format!("@{}", t.div_euclid(MICROS) + up);
    let journal = run_limited(
        Command::new("journalctl")
            .args(["--no-pager", "--output=json", "--output-fields=MESSAGE"])
            .arg(format!("--since={}", secs(w.from, 0)))
            .arg(format!("--until={}", secs(w.to, 1)))
            .arg(format!("--lines={LOOKED}"))
            .args(more)
            .arg("_TRANSPORT=kernel"),
        LIMIT,
    );
    let lines = entries(&String::from_utf8_lossy(&journal.stdout));
    if !lines.is_empty() {
        return Some(told(lines, w, of));
    }
    // Nobody but root may read the ring on most distributions, and it has this boot's lines alone.
    let ring_of = run_limited(
        Command::new("dmesg")
            .env("TZ", "UTC")
            .args(["--time-format", "iso", "--color=never"]),
        LIMIT,
    );
    let lines = ring(&String::from_utf8_lossy(&ring_of.stdout));
    if !lines.is_empty() {
        let told = told(lines, w, of);
        return Some(format!("{told}\n(from dmesg: this boot's alone)"));
    }
    None
}

/// What stands for the kernel's lines where the user may read none. What the tools wrote why names
/// files after this computer's own ID, so it is not in the report.
const NOT_READ: &str = "not read: this computer gives this user none of its kernel's lines";

/// [`NOT_READ`] for the GPUs' lines in `w`, with the command that reads them, without the
/// computer's name.
fn not_read(w: &Window) -> String {
    format!(
        "{NOT_READ}. This command reads them:\n  sudo journalctl _TRANSPORT=kernel --no-hostname \
         --since=@{} --until=@{} | grep -iE 'amdgpu|radeon|i915|xe 0000:|nouveau|nvrm'",
        w.from.div_euclid(MICROS),
        w.to.div_euclid(MICROS) + 1
    )
}

/// `display-resets.txt` on a Linux host, over `w`.
pub(super) fn report(w: &Window) -> String {
    text(w, &said(w, of_a_gpu, &[]).unwrap_or_else(|| not_read(w)))
}

/// system.txt's section on what KVM said since the computer started: a module that found the
/// processor's virtualisation off, an instruction it could not carry out for a VM, whether it uses
/// AMD's AVIC.
pub(super) fn kvm() -> String {
    // To the year 2100, as journalctl takes no time without end.
    let always = Window {
        from: 0,
        to: 4_102_444_800 * MICROS,
        rule: String::new(),
    };
    said(&always, of_kvm, &["--boot"]).unwrap_or_else(|| NOT_READ.to_owned())
}

/// The file, with `said`, the kernel's lines.
fn text(w: &Window, said: &str) -> String {
    format!(
        "What this computer's kernel said of GPU faults around the VM's last run, to compare with \
         the times of logs/qemu.log's lines (UTC). Other programs' names are left out.\n\
         window: {} to {}, {}\n\n{said}\n",
        utc(w.from),
        utc(w.to),
        w.rule
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-12-12T07:31:34.026882Z.
    const AT: i64 = 1_797_060_694_026_882;

    fn window() -> Window {
        Window {
            from: AT,
            to: AT + 600 * MICROS,
            rule: "from a, to b".into(),
        }
    }

    /// KVM's own lines are told, and those of a VM's processor; no line of the audit's.
    #[test]
    fn kvm_s_lines_are_told() {
        for line in [
            "kvm: support for 'kvm_amd' disabled by bios",
            "kvm_intel: L1TF CPU bug present and SMT on, data leak possible.",
            "kvm_amd: AVIC enabled",
            "kvm_amd: [Firmware Bug]: Cannot enable x2AVIC, AVIC is unsupported",
            "kvm [4321]: vcpu0, guest rIP: 0xffff8000 unhandled WRMSR(0x1a0) = 0x850089",
            "x86/split lock detection: #AC: CPU 3/KVM/4321 took a split_lock trap at address: 0x1",
        ] {
            assert!(of_kvm(line), "{line}");
            assert_eq!(without_programs(line), line);
        }
        for line in [
            "audit: type=1400 comm=\"CPU 0/KVM\" name=\"/home/someone\"",
            "usb 1-1: new high-speed USB device number 3 using xhci_hcd",
        ] {
            assert!(!of_kvm(line), "{line}");
        }
    }

    #[test]
    fn a_gpu_s_fault_is_told_and_nothing_else() {
        for line in [
            "amdgpu 0000:c4:00.0: amdgpu: ring gfx_0.0.0 timeout, signaled seq=12, emitted seq=14",
            "amdgpu 0000:c4:00.0: amdgpu: [gfxhub] page fault (src_id:0 ring:40 vmid:5 pasid:32770)",
            "NVRM: Xid (PCI:0000:01:00): 109, pid=2031, name=qemu-system-x86, Ch 00000008",
            "NVRM: GPU 0000:01:00.0: GPU has fallen off the bus.",
            "i915 0000:00:02.0: [drm] GPU HANG: ecode 12:1:85dffffb, in qemu-system-x86 [1234]",
            "xe 0000:00:02.0: [drm] Tile0: GT0: Timedout job: seqno=4294967169",
            "vfio-pci 0000:0b:00.3: vfio_bar_restore: reset recovery - restoring BARs",
            "AMD-Vi: Event logged [IO_PAGE_FAULT device=0b:00.3 domain=0x0010]",
            // Which program's work it was, on a line with no word of a fault.
            "amdgpu 0000:c4:00.0: amdgpu:  Process qemu-system-x86 pid 9 thread m2v-submit pid 12",
            "amdgpu 0000:c4:00.0: amdgpu: Process information: process qemu-system-x86 pid 9",
        ] {
            assert!(of_a_gpu(line), "{line}");
        }
        for line in [
            "usb 1-2: SerialNumber: 00008110001234567890001E",
            "wlan0: deauthenticated from 02:11:22:33:44:55 (Reason: 3=DEAUTH_LEAVING)",
            "Bluetooth: hci0: command 0x0c03 tx timeout",
            "[drm] Initialized amdgpu 3.64.0 for 0000:c4:00.0 on minor 1",
            "EXT4-fs error (device dm-0): ext4_lookup: comm alices-tool",
            "amdgpu 0000:c4:00.0: [drm] Using the default mode",
            "nvidia: loading out-of-tree module taints kernel by default",
            "audit: type=1400 audit(1.2:3): apparmor=\"DENIED\" operation=\"open\" \
             name=\"/home/alice/nvidia/fault\" pid=9 comm=\"alices-game\"",
            "CPU: 3 UID: 1000 PID: 9 Comm: alices-game Tainted: nvidia fault",
        ] {
            assert!(!of_a_gpu(line), "{line}");
        }
    }

    #[test]
    fn a_driver_s_line_keeps_qemu_s_name_and_no_other_program_s() {
        for (line, kept) in [
            (
                "amdgpu: Process information: process Isolated Web Co pid 9 thread firefox:cs0 pid 12",
                "amdgpu: Process information: process <program> pid 9 thread <program> pid 12",
            ),
            (
                "amdgpu:  Process qemu-system-x86 pid 9 thread m2v-submit pid 12",
                "amdgpu:  Process qemu-system-x86 pid 9 thread m2v-submit pid 12",
            ),
            (
                "amdgpu 0000:c4:00.0: amdgpu:  Process Alices Game pid 9 thread alice:cs0 pid 12",
                "amdgpu 0000:c4:00.0: amdgpu:  Process <program> pid 9 thread <program> pid 12",
            ),
            (
                "nouveau 0000:01:00.0: fifo: fault 00 [READ] at 0 on channel 7 [00ff85d000 Xorg[12]]",
                "nouveau 0000:01:00.0: fifo: fault 00 [READ] at 0 on channel 7 \
                 [00ff85d000 <program>[12]]",
            ),
            (
                "nouveau 0000:01:00.0: gr: channel 7 [00ff85d000 qemu-system-x86[12]] fault",
                "nouveau 0000:01:00.0: gr: channel 7 [00ff85d000 qemu-system-x86[12]] fault",
            ),
            (
                "amdgpu 0000:c4:00.0: amdgpu: page fault of qemu-system-x86[9] on ring gfx",
                "amdgpu 0000:c4:00.0: amdgpu: page fault of qemu-system-x86[9] on ring gfx",
            ),
            (
                "Alices Game[9]: segfault at 0 ip 0 sp 0 error 4 in libnvidia-glcore.so",
                "<program>[9]: segfault at 0 ip 0 sp 0 error 4 in libnvidia-glcore.so",
            ),
            (
                "NVRM: Xid (PCI:0000:01:00): 31, pid=9, name=alices-game, Ch 08, intr 0",
                "NVRM: Xid (PCI:0000:01:00): 31, pid=9, name=<program>, Ch 08, intr 0",
            ),
            (
                "NVRM: Xid (PCI:0000:01:00): 31, pid=9, name=alices-game",
                "NVRM: Xid (PCI:0000:01:00): 31, pid=9, name=<program>",
            ),
            (
                "i915 0000:00:02.0: [drm] GPU HANG: ecode 12:1:85dffffb, in alices-game [9]",
                "i915 0000:00:02.0: [drm] GPU HANG: ecode 12:1:85dffffb, in <program> [9]",
            ),
            (
                "i915 0000:00:02.0: [drm] alices-game[9] context reset due to GPU hang",
                "i915 0000:00:02.0: [drm] <program>[9] context reset due to GPU hang",
            ),
        ] {
            assert_eq!(without_programs(line), kept);
        }
    }

    #[test]
    fn the_journal_s_entries_are_told_with_their_times_and_no_host_s_name() {
        let entry = |at: i64, message: &str| {
            format!(
                "{{\"__REALTIME_TIMESTAMP\":\"{at}\",\"_HOSTNAME\":\"alices-laptop\",\"MESSAGE\":{message}}}\n"
            )
        };
        let json = [
            entry(AT + 2, "\"amdgpu 0000:c4:00.0: GPU reset begin!\""),
            entry(AT - 1, "\"amdgpu 0000:c4:00.0: GPU reset(1) succeeded!\""),
            entry(AT + 1, "\"usb 1-2: reset high-speed USB device number 3\""),
            // `NVRM: Xid` as bytes.
            entry(AT + 3, "[78,86,82,77,58,32,88,105,100]"),
            "not json\n".to_owned(),
        ]
        .concat();
        let said = told(entries(&json), &window(), of_a_gpu);
        assert_eq!(
            said,
            "2026-12-12T07:31:34.026884Z amdgpu 0000:c4:00.0: GPU reset begin!\n\
             2026-12-12T07:31:34.026885Z NVRM: Xid"
        );
        assert_eq!(told(Vec::new(), &window(), of_a_gpu), "none");
        let file = text(&window(), &said);
        assert!(
            file.contains("window: 2026-12-12T07:31:34.026882Z to "),
            "{file}"
        );
        assert!(file.ends_with("NVRM: Xid\n"), "{file}");
    }

    /// Where the user may read none of the kernel's lines, the file has the command that does, over
    /// the run's own window.
    #[test]
    fn a_record_not_read_says_how_to_read_it() {
        let said = not_read(&window());
        let command = "sudo journalctl _TRANSPORT=kernel --no-hostname --since=@1797060694 \
                       --until=@1797061295 | grep -iE ";
        assert!(
            said.starts_with("not read: ") && said.contains(command),
            "{said}"
        );
    }

    #[test]
    fn a_long_record_keeps_its_first_and_its_newest_lines() {
        // Told apart by a letter each, as numbers alone make a line another's repeat.
        let word = |n: i64| {
            let letter = |of: i64| char::from(b'a' + u8::try_from(of % 26).unwrap());
            String::from_iter([letter(n / 676), letter(n / 26), letter(n)])
        };
        let line = |n: i64| (AT + n, format!("amdgpu: ring {} timeout {n}", word(n)));
        let said = told((0..1000).map(line).collect(), &window(), of_a_gpu);
        let lines: Vec<&str> = said.lines().collect();
        assert_eq!(lines.len(), 201);
        assert!(
            lines[99].ends_with(" 99") && lines[101].ends_with(" 900"),
            "{said}"
        );
        assert_eq!(lines[100], "… 800 more …");
        let same = |n: i64| (AT + n, format!("NVRM: GPU0 Check failed: at {n}"));
        let xid = (AT + 500, "NVRM: Xid 109".to_owned());
        let said = told(
            (0..999).map(same).chain([xid]).collect(),
            &window(),
            of_a_gpu,
        );
        let lines: Vec<&str> = said.lines().collect();
        assert_eq!(lines.len(), 5, "{said}");
        assert!(lines[3].ends_with("NVRM: Xid 109"), "{said}");
        assert_eq!(
            lines[4],
            "(996 more differ from a line above by their numbers alone)"
        );
    }

    #[test]
    fn dmesg_s_lines_are_read_with_their_times() {
        let text = "2026-12-12T07:31:34,026882+00:00 NVRM: Xid 79\n\
            2026-12-12T08:31:34,026882+01:00 NVRM: Xid 80\nno time\n";
        assert_eq!(ring(text), [(AT, "NVRM: Xid 79".to_owned())]);
    }
}
