//! gpu-check.txt: whether the host's GPU and its driver compute, draw, sample, decode and read
//! back right. A driver that answers wrongly says nothing, so nothing else in a report tells a
//! fault of its from one of reims-vgpu's.
//!
//! The VM's own QEMU makes the check, in a process of its own with the variables the VM's QEMU
//! gets, so on the GPU and the driver the VM has: `-object reims-gpu-check` has reims-vgpu's
//! library run it before any machine is made, and QEMU then ends (vendor/qemu
//! hw/display/reims-gpu-check.c, `rvg_check_gpu` in docs/api.md). It takes some seconds, of which
//! the GPU works a few milliseconds at a time, so the VM may run meanwhile. The library writes a
//! check's name before it runs it, and [`LIMIT`] bounds the whole, so a check that crashes or hangs
//! is the last name in the file and costs the report no more than that.
//!
//! The file's first line says how it went, or names the first check that is wrong
//! ([`conclusion`]); then come what the library wrote, which video decoder the VM takes and why not
//! another ([`video`]), the GPU each earlier start in the VM's logs ran on ([`earlier`]), and the
//! library's log of the check.

use super::{End, Limited, run_limited};
use crate::host::Host;
use crate::vm::Vm;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

/// How long the check may take: the report goes on where a GPU's driver hangs in one. The library
/// starts no check after 60 s, and says of each one left that it did not run ([`LATE`]): the 30 s
/// past them are for QEMU's start, for opening the GPU and for the last check, so that a driver
/// that is only slow, as one with none of its shaders cached, is not taken for one that hangs.
pub const LIMIT: Duration = Duration::from_secs(90);

/// The object of QEMU's that makes the check (vendor/qemu hw/display/reims-gpu-check.c).
const OBJECT: &str = "reims-gpu-check";

/// How a check's name starts that hands the driver work of its own as it is: reims-vgpu's own
/// shaders may be kept from the fault it shows.
const DRIVER: &str = "driver-";

/// How the library's last line starts, once every check ran.
const DONE: &str = "every check is done";

/// How the library says of a check that it did not start, as the time for them all was over.
const LATE: &str = "not run: the checks before it took ";

/// How the line starts that names the check a lost device ended the run in.
const LOST: &str = "GPU lost in: ";

/// gpu-check.txt of `vm`.
pub(super) fn report(vm: &Vm, host: Host) -> String {
    let earlier = earlier(&vm.logs_dir());
    if !vm.config.graphics().library() {
        return format!("Not checked: the VM's display is not reims-vgpu's.\n{earlier}");
    }
    match command(vm, host) {
        Ok(mut qemu) => text(&run_limited(&mut qemu, LIMIT), &earlier),
        Err(e) => format!("Not checked: reims-ctl can't make the VM's command: {e:#}\n{earlier}"),
    }
}

/// The QEMU `program` as it makes the check: no machine, no window.
fn check_of(program: &Path) -> Command {
    let mut qemu = Command::new(program);
    qemu.args(["-nodefaults", "-display", "none", "-M", "none"])
        .args(["-object", &format!("{OBJECT},id=check")]);
    qemu
}

/// `vm`'s own QEMU, with its variables, as it makes the check.
fn command(vm: &Vm, host: Host) -> anyhow::Result<Command> {
    let vms = crate::runtime::invocation_for_print(vm, host, true)?;
    let mut qemu = check_of(&vms.program);
    for name in &vms.unset {
        qemu.env_remove(name);
    }
    // The library says at info which video decoder it takes, and why not another.
    qemu.envs(vms.env).env("REIMS_VGPU_LOG", "info");
    Ok(qemu)
}

/// The file, from the check's `run` and [`earlier`]'s lines.
fn text(run: &Limited, earlier: &str) -> String {
    let (out, log) = (
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
    let mut text = format!("{}\n", conclusion(run));
    if !out.is_empty() {
        text += &format!("\n{}\n", out.trim_end());
    }
    text += &video(&log);
    text += earlier;
    if !log.is_empty() {
        text += &format!("\nThe log of the check:\n{}\n", log.trim_end());
    }
    text
}

/// A line of the library's that says what a check found: its name, and the words after it.
fn found(line: &str) -> Option<(&str, &str)> {
    let (name, said) = line.split_once(": ")?;
    let one_word = !name.is_empty() && !name.contains(' ');
    let says = ["right", "wrong", "not run"]
        .iter()
        .any(|s| said.starts_with(s));
    (one_word && says).then_some((name, said))
}

/// The file's first line: the first check that is wrong, the one the run ended in, or that all is
/// right; or why there was no check.
fn conclusion(run: &Limited) -> String {
    let out = String::from_utf8_lossy(&run.stdout);
    let wrong = (out.lines())
        .filter_map(found)
        .find(|(_, said)| said.starts_with("wrong"));
    let first = wrong.map(|(name, said)| format!("{name} is {said}"));
    let and = |then: String| match &first {
        Some(first) => format!("The first wrong check: {first}. {then}"),
        None => then,
    };
    if let Some(name) = out.lines().find_map(|l| l.strip_prefix(LOST)) {
        return and(format!("The GPU was lost in the check {name}."));
    }
    if out.lines().any(|line| line.starts_with(DONE)) {
        let ours = (out.lines().filter_map(found))
            .any(|(name, said)| said.starts_with("wrong") && !name.starts_with(DRIVER));
        let said = match &first {
            Some(first) if !ours => format!(
                "Every check of reims-vgpu's own work is right. The driver has a fault that \
                 reims-vgpu keeps clear of: {first}."
            ),
            Some(first) => format!("The first wrong check: {first}."),
            None if out
                .lines()
                .filter_map(found)
                .any(|(_, s)| s.starts_with("right")) =>
            {
                "This GPU and its driver are right in every check that ran.".to_owned()
            }
            None => "No check could run on this GPU.".to_owned(),
        };
        return said + &late(&out);
    }
    // The check under way, whose line the library had only begun.
    let last = out.lines().last().unwrap_or_default();
    let under_way = last.strip_suffix(": ").or(last.strip_suffix(':'));
    let ended = match &run.end {
        End::Exited(_) if out.lines().any(|line| line.starts_with("no check ran")) => {
            return "Not checked: reims-vgpu has no GPU it can use here.".to_owned();
        }
        End::Exited(_) if out.is_empty() && refused(&String::from_utf8_lossy(&run.stderr)) => {
            return "Not checked: the VM's QEMU is older than this check. Update reims-vgpu and \
                    make the report again."
                .to_owned();
        }
        End::Failed(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return "Not checked: the VM's QEMU is not installed.".to_owned();
        }
        end => end.says("QEMU"),
    };
    match under_way {
        Some(name) => and(format!("The check {name} did not end: {ended}.")),
        None => and(format!("The check did not end: {ended}.")),
    }
}

/// What the first line adds where the library's `out` has checks that did not start in time.
fn late(out: &str) -> String {
    let names: Vec<&str> = (out.lines().filter_map(found))
        .filter(|(_, said)| said.starts_with(LATE))
        .map(|(name, _)| name)
        .collect();
    match names[..] {
        [] => String::new(),
        _ => format!(
            " Not run, because the checks before them took too long: {}.",
            names.join(", ")
        ),
    }
}

/// Whether QEMU's `log` says that it has no such object: a build from before the check.
fn refused(log: &str) -> bool {
    log.lines()
        .any(|l| l.contains(&format!("'{OBJECT}'")) || l.contains(&format!("type: {OBJECT}")))
}

/// What the library's log of the check says of the host's video decoders: the one the VM takes, and
/// why each before it was not taken.
fn video(log: &str) -> String {
    const VIDEO: &str = "hardware video: ";
    let said: Vec<&str> = (log.lines())
        .filter_map(|line| line.split_once(VIDEO))
        // Not the log's count of its repeated lines, which has the first of each in parentheses.
        .filter(|(before, _)| !before.contains('('))
        .map(|(_, said)| said)
        .filter(|said| !said.contains("session"))
        .collect();
    if said.is_empty() {
        return String::new();
    }
    let mut text =
        "\nThe host's video decoders and encoders, in the order they were tried:\n".to_owned();
    for (n, line) in said.iter().enumerate() {
        if !said[..n].contains(line) {
            text += &format!("{line}\n");
        }
    }
    text
}

/// The GPU each start in the VM's kept logs, `dir`'s, ran on, the last first, each with its time:
/// a GPU or a driver that changed since the last good start is a cause to look at.
fn earlier(dir: &Path) -> String {
    // With its driver, and what a VM with its logs off has instead.
    const DEVICE: [&str; 2] = ["the rt platform's device: ", "the library's GPU is "];
    let mut text = String::new();
    let names = (std::iter::once("qemu.log".to_owned()))
        .chain((1..5).map(|n| format!("qemu.{n}.log")))
        .chain(["qemu.first.log".to_owned()]);
    for name in names {
        let Ok(log) = std::fs::File::open(dir.join(&name)) else {
            continue;
        };
        // The library names it as the guest's first display comes up, near the log's start.
        let mut head = Vec::new();
        let _ = std::io::Read::read_to_end(&mut std::io::Read::take(log, 1 << 20), &mut head);
        let head = String::from_utf8_lossy(&head);
        let said = DEVICE.iter().find_map(|says| {
            let (before, device) = head.lines().find_map(|line| line.split_once(says))?;
            let at = before
                .split_whitespace()
                .next()
                .unwrap_or("at no known time");
            let device = device.split("; ").next().unwrap_or(device);
            Some(format!("{at} {device}"))
        });
        text += &format!(
            "logs/{name}: {}\n",
            said.as_deref().unwrap_or("names no GPU")
        );
    }
    match text.is_empty() {
        true => text,
        false => format!("\nThe GPU of each start in the VM's logs, the last first:\n{text}"),
    }
}

#[cfg(test)]
mod tests;
