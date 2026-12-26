//! What a Linux host's kernel said of its GPUs around a VM's last run, for a report's
//! `display-resets.txt`, which is Windows' own record on a Windows host ([`super::resets`]): a
//! driver that reset a hung GPU, a fault it reported, a GPU that left its bus. A lost Vulkan device
//! says only that it is lost; the kernel's driver says why.
//!
//! The kernel's lines come from the journal, or from `dmesg` where this computer has none, as the
//! user may read them: many distributions let the first user, and some no one but root. reims-ctl
//! asks for no other rights, and says so where the user may not.
//!
//! A report is attached to public bug reports, so only a line that names a GPU's driver or an
//! IOMMU's fault, with a word of a fault, goes in ([`of_a_gpu`]), without the computer's name,
//! which the journal's own text has, and with the names of the programs a driver blames left out,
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

/// Whether the kernel's `line` tells a fault of a GPU's or of an IOMMU.
fn of_a_gpu(line: &str) -> bool {
    let line = line.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|word| line.contains(word));
    has(&DRIVERS) && has(&FAULTS)
}

/// The forms in which a driver names the program whose work failed: what stands before its name and
/// after it. amdgpu's `process NAME pid 12` and `thread NAME pid 12`, the NVIDIA driver's
/// `name=NAME,`, and i915's and xe's `in NAME [12]`.
const PROGRAMS: [(&str, &str); 5] = [
    ("process ", " pid "),
    ("thread ", " pid "),
    ("name=", ","),
    (" in ", " ["),
    ("Process: ", " ["),
];

/// Whether a name of [`PROGRAMS`] is QEMU's, or one of its threads', which start with a letter's
/// case of ours; the kernel cuts it at 15 bytes.
fn ours(name: &str) -> bool {
    ["qemu", "reims", "m2v-"]
        .iter()
        .any(|of| name.starts_with(of))
        || name.is_empty()
}

/// `line` with `<program>` for the name of each program but QEMU.
fn without_programs(line: &str) -> String {
    let mut line = line.to_owned();
    for (before, after) in PROGRAMS {
        let mut from = 0;
        while let Some(at) = line[from..].find(before) {
            let start = from + at + before.len();
            // A line that ends in the name has it all the same.
            let end = line[start..].find(after).map(|len| start + len);
            let Some(end) = end.or((before == "name=").then_some(line.len())) else {
                break;
            };
            if ours(&line[start..end]) {
                from = end;
            } else {
                line.replace_range(start..end, "<program>");
                from = start + "<program>".len();
            }
        }
    }
    // i915's `NAME[12] context reset due to GPU hang`, after the device's own name.
    if let Some(bracket) = line
        .find("] context reset")
        .and_then(|end| line[..end].rfind('['))
    {
        let start = line[..bracket].rfind(": ").map_or(0, |at| at + 2);
        if !ours(&line[start..bracket]) {
            line.replace_range(start..bracket, "<program>");
        }
    }
    line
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

/// The GPUs' lines of `lines` in `w`, as the file has them; `none` where there is none.
fn told(mut lines: Vec<(i64, String)>, w: &Window) -> String {
    lines.retain(|(at, line)| (w.from..=w.to).contains(at) && of_a_gpu(line));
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

/// What the kernel said in `w`, from the journal, or dmesg where that answers nothing.
fn said(w: &Window) -> String {
    let secs = |t: i64, up: i64| format!("@{}", t.div_euclid(MICROS) + up);
    let journal = run_limited(
        Command::new("journalctl")
            .args(["--no-pager", "--output=json", "--output-fields=MESSAGE"])
            .arg(format!("--since={}", secs(w.from, 0)))
            .arg(format!("--until={}", secs(w.to, 1)))
            .arg(format!("--lines={LOOKED}"))
            .arg("_TRANSPORT=kernel"),
        LIMIT,
    );
    let lines = entries(&String::from_utf8_lossy(&journal.stdout));
    if !lines.is_empty() {
        return told(lines, w);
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
        return format!("{}\n(from dmesg: this boot's alone)", told(lines, w));
    }
    // What the tools wrote why names files after this computer's own ID, so it is not here.
    "not read: this computer gives this user none of its kernel's lines".to_owned()
}

/// `display-resets.txt` on a Linux host, over `w`.
pub(super) fn report(w: &Window) -> String {
    text(w, &said(w))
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
        ] {
            assert!(of_a_gpu(line), "{line}");
        }
        for line in [
            "usb 1-2: SerialNumber: 00008110001234567890001E",
            "wlan0: deauthenticated from 02:11:22:33:44:55 (Reason: 3=DEAUTH_LEAVING)",
            "Bluetooth: hci0: command 0x0c03 tx timeout",
            "[drm] Initialized amdgpu 3.64.0 for 0000:c4:00.0 on minor 1",
            "EXT4-fs error (device dm-0): ext4_lookup: comm alices-tool",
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
                "i915 0000:00:02.0: <program>[9] context reset due to GPU hang",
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
        let said = told(entries(&json), &window());
        assert_eq!(
            said,
            "2026-12-12T07:31:34.026884Z amdgpu 0000:c4:00.0: GPU reset begin!\n\
             2026-12-12T07:31:34.026885Z NVRM: Xid"
        );
        assert_eq!(told(Vec::new(), &window()), "none");
        let file = text(&window(), &said);
        assert!(
            file.contains("window: 2026-12-12T07:31:34.026882Z to "),
            "{file}"
        );
        assert!(file.ends_with("NVRM: Xid\n"), "{file}");
    }

    #[test]
    fn a_long_record_keeps_its_first_and_its_newest_lines() {
        // Told apart by a letter each, as numbers alone make a line another's repeat.
        let word = |n: i64| {
            let letter = |of: i64| char::from(b'a' + u8::try_from(of % 26).unwrap());
            String::from_iter([letter(n / 676), letter(n / 26), letter(n)])
        };
        let line = |n: i64| (AT + n, format!("amdgpu: ring {} timeout {n}", word(n)));
        let said = told((0..1000).map(line).collect(), &window());
        let lines: Vec<&str> = said.lines().collect();
        assert_eq!(lines.len(), 201);
        assert!(
            lines[99].ends_with(" 99") && lines[101].ends_with(" 900"),
            "{said}"
        );
        assert_eq!(lines[100], "… 800 more …");
        let same = |n: i64| (AT + n, format!("NVRM: GPU0 Check failed: at {n}"));
        let xid = (AT + 500, "NVRM: Xid 109".to_owned());
        let said = told((0..999).map(same).chain([xid]).collect(), &window());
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
