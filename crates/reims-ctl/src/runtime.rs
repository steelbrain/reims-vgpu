//! Starting, finding and stopping a VM's QEMU.
//!
//! QEMU runs detached: in a session of its own (so closing the terminal does not end it), and
//! reparented away from reims-ctl by a double fork (so a TUI that stays open never holds an
//! exited QEMU as a zombie). Its pid is the one QEMU writes to the VM's `qemu.pid`, counted only
//! while that process runs and its command line names the pid file, so a stale file or a reused
//! pid is never taken for the VM. A VM started from a printed script is found the same way.
//!
//! On Windows, QEMU runs with no console, in a process group of its own, and out of reims-ctl's
//! job where the job lets it go ([`crate::os::spawn_detached`]); its pid counts only while its
//! program is a QEMU's too ([`crate::os::may_be_qemu`]), as Windows soon gives a freed pid to a
//! new process. A stop that QMP's `quit` does not end terminates it, with no signal before.
//!
//! On Linux, QEMU runs in a systemd user scope of its own, `reims-ctl-NAME.scope`, where the
//! user's manager answers and outlasts the start ([`launch`]); elsewhere, and where none does, in
//! the cgroup of the process that starts it, with a warning on Linux.
//!
//! **Measured** (2026-12-10, systemd 262): `systemd-run --user --scope -- sleep 3` ran `sleep` in
//! its own process, keeping its pid, which the start watches ([`came_up`]); and, told nothing of
//! `--expand-environment=`, it replaced an argument `$X` or `${X}` with X's value, dropped one
//! naming a variable that is not set, put X's value in `x${X}y` and made `$$` one `$`, leaving a
//! `$X` inside a word as it was. So a scope's systemd-run is told `no` where it takes the switch
//! ([`launched`]).
//!
//! QEMU's stdout and stderr go to `logs/qemu.log`, kept for the last five starts
//! (`qemu.1.log`, ..., and the first start's as `qemu.first.log`), the serial console's likewise.
//!
//! A start whose VM shows its screen in reims-vgpu's own window waits, once QMP answers, for the
//! library's line saying whether the window shows ([`start_window`]): its first frame presented,
//! or why none shows (docs/api.md, "The window's lines"). So the start says the window is open
//! only once it is, never for a window that opened and stays empty: on Wayland such a window
//! never appears, its entry in the task bar alone showing.

use crate::host::{Host, Os, Profile};
use crate::opencore::Named;
use crate::paths::{real, same_dir};
use crate::prebuilt::WifiDrivers;
use crate::qemu::{self, Ctx, Invocation};
use crate::qmp;
use crate::vm::{DEFAULT_STOP_TIMEOUT, DiskController, Graphics, ImageFormat, Q35, Vm};
use crate::work::until;
use aho_corasick::AhoCorasick;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

/// QEMU's pid, while it runs.
pub fn pid(vm: &Vm) -> Option<i32> {
    pid_at(&vm.pidfile())
}

/// The pid of the QEMU that writes `pidfile`, while it runs: what [`pid`] reads, for a VM whose
/// settings may not read. QEMU is known by `pidfile` on its command line. On Windows a `/` there
/// is the same as a `\`: a QEMU an earlier reims-ctl started from a VM directory it recorded with
/// `/` inside its path (`vm::Registry::load`) names its pid file so. The pid is the file's first
/// line: there QEMU writes its own over what a QEMU that was killed left, whose last digits stay
/// after it where that pid was longer.
pub fn pid_at(pidfile: &Path) -> Option<i32> {
    let written = std::fs::read_to_string(pidfile).ok()?;
    let pid: i32 = written.lines().next()?.trim().parse().ok()?;
    (pid > 0 && alive(pid) && runs(pid, pidfile)?).then_some(pid)
}

/// Whether process `pid` is the QEMU that writes `pidfile` ([`pid_at`]); None where its command
/// line can't be read, as while it ends.
fn runs(pid: i32, pidfile: &Path) -> Option<bool> {
    if !crate::os::may_be_qemu(pid) {
        return crate::os::cmdline(pid).map(|_| false);
    }
    let sep = |b: &u8| {
        if cfg!(windows) && *b == b'/' {
            b'\\'
        } else {
            *b
        }
    };
    let needle: Vec<u8> = pidfile
        .as_os_str()
        .as_encoded_bytes()
        .iter()
        .map(sep)
        .collect();
    let cmd: Vec<u8> = crate::os::cmdline(pid)?.iter().map(sep).collect();
    Some(cmd.windows(needle.len()).any(|w| w == needle))
}

/// A VM's QEMU from the look that found it until the work on it is done, so that nothing meant for
/// it reaches another process: QEMU can end between two looks, and its pid go to another program.
struct Qemu {
    pid: i32,
    pidfile: PathBuf,
    process: crate::os::Held,
    /// It was this VM's QEMU once it was held, and stays the process it was ([`crate::os::Held`]).
    kept: bool,
}

impl Qemu {
    /// The process that has the pid `pid`, which a look found to be `vm`'s QEMU.
    fn of(vm: &Vm, pid: i32) -> Qemu {
        let (pidfile, process) = (vm.pidfile(), crate::os::Held::of(pid));
        // Read once it is held: what is read is then the held one's.
        let kept = process.keeps() && runs(pid, &pidfile) == Some(true);
        Qemu {
            pid,
            pidfile,
            process,
            kept,
        }
    }

    /// Whether it has ended, its pid another process's now or none's.
    fn ended(&self) -> bool {
        !self.process.alive() || (!self.kept && runs(self.pid, &self.pidfile) == Some(false))
    }

    /// Whether it ended within `t`, of the time the computer was awake.
    fn ends_in(&self, t: Duration) -> bool {
        until(t, || self.ended())
    }

    /// Sends it `end`, one of [`crate::os::ENDS`], where the pid is still its own: looked at again
    /// now, unless it is held.
    fn end(&self, end: &crate::os::End) {
        if self.kept || runs(self.pid, &self.pidfile) == Some(true) {
            (end.send)(&self.process);
        }
    }
}

fn alive(pid: i32) -> bool {
    crate::os::alive(pid)
}

pub fn running(vm: &Vm) -> bool {
    pid(vm).is_some()
}

/// A running VM that QEMU has paused because the host's disk is full. Each disk of a VM is
/// QEMU's `-drive` (or `-blockdev`) on its AHCI, NVMe or virtio device, whose write errors take
/// QEMU's default, `werror=enospc`: a write that fails with ENOSPC stops the VM, and any other
/// failure goes to the guest (`blk_error_action`; vendor/qemu's NVMe device follows it for its
/// reads, writes, write zeroes, flushes and deallocations). QEMU's file driver reports a full
/// file system as ENOSPC on every host: file-posix on Linux and macOS, and on Windows
/// vendor/qemu's file-win32 and its native AIO, which map `ERROR_DISK_FULL` and
/// `ERROR_HANDLE_DISK_FULL` to it. While the VM is paused, QMP's
/// `query-status` answers `io-error`, and `query-block` gives the disk with `io-status`
/// `nospace` and the file QEMU writes for it. QMP's `cont` resumes the VM, and QEMU runs the
/// failed writes again, which the guest never saw fail. Read from QEMU's code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskFull {
    /// The file QEMU could not write, as `query-block` names it (a qcow2 disk's own image).
    pub file: Option<String>,
}

impl DiskFull {
    /// The file QEMU could not write, as a user names it, and where to free space for it.
    fn what(&self) -> (String, &'static str) {
        match &self.file {
            Some(f) => (
                crate::paths::tilde(Path::new(f)),
                "free space on the disk that holds it",
            ),
            None => ("one of its disks".into(), "free space on the host's disk"),
        }
    }

    /// What the VM's state says of it: why it is paused, and what to do.
    pub fn explain(&self, vm: &Vm) -> String {
        let (what, free) = self.what();
        format!(
            "the host's disk is full, and QEMU could not write {what}. To go on, {free}, then \
             resume the VM (reims-ctl resume {}, or R in the interface): its guest carries on \
             from where it stopped",
            vm.name()
        )
    }

    /// What a stop says as it powers the VM off ([`stop`]): what that loses, and the other way
    /// out.
    fn lost(&self, vm: &Vm) -> String {
        let (what, free) = self.what();
        format!(
            "paused because the host's disk is full (QEMU could not write {what}): powering it \
             off loses the writes QEMU holds for its guest. The other way out: {free}, then \
             reims-ctl resume {}. Powering off",
            vm.name()
        )
    }

    /// [`Paused::unstopped`] of a VM QEMU paused so, with what a forced stop loses.
    fn unstopped(&self, vm: &Vm) -> String {
        let (what, free) = self.what();
        format!(
            "{} is paused because the host's disk is full (QEMU could not write {what}): its \
             guest cannot shut down while it is paused, and a stop with no timeout powers \
             nothing off. To go on, {free}, then reims-ctl resume {} and stop it again; or a \
             forced stop powers it off, which loses the writes QEMU holds for its guest",
            vm.name(),
            vm.name()
        )
    }

    /// What a resume says where the VM paused again at once ([`resume`]).
    fn again(&self, vm: &Vm) -> String {
        let (what, free) = self.what();
        format!(
            "{} paused again: the host's disk is still full, and QEMU could not write {what}. \
             First {free}, then resume it again",
            vm.name()
        )
    }
}

/// Why a running VM's guest stands still ([`paused`]), which a resume ends ([`resume`]) but where
/// the hypervisor failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Paused {
    DiskFull(DiskFull),
    /// The host's disk has not answered a request of the VM's for so long that macOS would soon
    /// panic, so QEMU has it stand still, its clocks too, until the disk answers (vendor/qemu's
    /// `nvme_stall_check`): `query-status` answers `io-error`, and `query-block` names no disk
    /// that failed.
    DiskWaits,
    /// A suspend of it, or a start that brought it back from one, was cut off
    /// ([`crate::suspend::cut_off`]).
    CutOff,
    /// The host's hypervisor could not go on with it ([`hypervisor_failed`]): no resume does.
    Failed,
    /// Something else paused it, over QMP.
    Asked,
}

/// The start of QEMU's line of an exit of a vCPU that WHPX has no handler for, on which a QEMU up
/// to the fork's first build on 11.2.0, whose VM may still run, only pauses the VM.
const WHPX_FAILED: &str = "WHPX: Unexpected VP exit code";

/// Whether the hypervisor stopped the running `vm`, whose QEMU's state is `status`, for good: as
/// QEMU says (`internal-error`), or, under WHPX in an older QEMU, by a line in the log of a VM it
/// then only paused (`WHPX_FAILED`).
pub fn hypervisor_failed(vm: &Vm, status: &str) -> bool {
    status == "internal-error"
        || (status == "paused" && last_run_has(&run_log(&vm.qemu_log()), WHPX_FAILED))
}

impl Paused {
    /// Whether a resume ends it.
    pub fn resumes(&self) -> bool {
        !matches!(self, Paused::Failed | Paused::DiskWaits)
    }

    /// The VM's state in the interface's list.
    pub fn short(&self) -> &'static str {
        match self {
            Paused::DiskFull(_) => "paused: disk full",
            Paused::DiskWaits => "waits for the disk",
            Paused::Failed => "failed",
            Paused::CutOff | Paused::Asked => "paused",
        }
    }

    /// What a stop with no timeout says as it ends with an error on a VM that stands still so
    /// ([`stop`]): its guest cannot shut down, and such a stop powers nothing off; then the ways on.
    fn unstopped(&self, vm: &Vm) -> String {
        match self {
            Paused::DiskFull(full) => full.unstopped(vm),
            _ => format!(
                "{}'s guest stands still, so it cannot shut down, and a stop with no timeout \
                 powers nothing off: {}",
                vm.name(),
                self.explain(vm)
            ),
        }
    }

    /// What the VM's state says of it: why it is paused, and what to do.
    pub fn explain(&self, vm: &Vm) -> String {
        let why = match self {
            Paused::DiskFull(full) => return full.explain(vm),
            Paused::DiskWaits => {
                return format!(
                    "this computer's disk does not answer it. It goes on by itself once the disk \
                     answers, and nothing in it is lost. To turn it off without waiting, which \
                     loses unsaved work: reims-ctl stop {} --force",
                    vm.name()
                );
            }
            Paused::Failed => {
                let name = vm.name();
                return format!(
                    "this computer's hypervisor could not go on with it. Turn it off (reims-ctl \
                     stop {name} --force). {}",
                    after_a_crash(name)
                );
            }
            Paused::CutOff => "a suspend of it, or its start after one, was cut off part way",
            Paused::Asked => "something paused it through QEMU's control socket",
        };
        format!(
            "{why}. To go on, resume the VM (reims-ctl resume {}, or R in the interface): its \
             guest carries on from where it stopped",
            vm.name()
        )
    }
}

/// How long reims-ctl waits for a running VM's QMP socket to say whether QEMU paused it
/// ([`paused`]).
pub const PAUSE_WAIT: Duration = Duration::from_secs(2);

/// How often a stop with no timeout asks whether QEMU paused the VM while it waits for the
/// guest to shut down ([`stop`]).
const PAUSE_LOOK: Duration = Duration::from_secs(2);

/// Why the guest of the running `vm` stands still, None where it runs, as its QMP socket answers
/// within `wait`: an error where it does not answer, as while another program's client is
/// connected to it (qmp.rs), a suspend's or a start's among them. QEMU's own state is `paused` for
/// a VM stopped over QMP, as a suspend stops it, `postmigrate` once a suspend's state is written,
/// and `inmigrate` until a start that brings the VM back has given it all of that state, which is no
/// pause while that start goes on: it holds the VM ([`crate::hold`]), and lets go of QEMU's socket
/// once, between its QEMU's first answer and the load. A Mac that sleeps, and one still starting,
/// are in others, and not paused. Nor is a VM that is being suspended, whose QEMU answers the
/// suspend alone.
pub fn paused(vm: &Vm, wait: Duration) -> Result<Option<Paused>> {
    if crate::suspend::under_way(vm) {
        return Ok(None);
    }
    let mut q = qmp::Qmp::connect(&vm.qmp_socket(), wait)?;
    let status = q.execute("query-status", None)?;
    Ok(match status["status"].as_str() {
        Some("inmigrate") if crate::hold::held(vm) => None,
        Some("io-error") => {
            let blocks = q.execute("query-block", None)?;
            match full_disk(&blocks) {
                Some(full) => Some(Paused::DiskFull(full)),
                None if no_disk_failed(&blocks) => Some(Paused::DiskWaits),
                None => None,
            }
        }
        Some("paused" | "inmigrate" | "finish-migrate" | "postmigrate")
            if crate::suspend::cut_off(vm) =>
        {
            Some(Paused::CutOff)
        }
        Some(status) if hypervisor_failed(vm, status) => Some(Paused::Failed),
        Some("paused" | "postmigrate") => Some(Paused::Asked),
        _ => None,
    })
}

/// The refusal of a start of `vm`, which runs already as pid `p`, with the way on where its guest
/// stands still ([`paused`]).
fn already_runs(vm: &Vm, p: i32) -> String {
    let name = vm.name();
    match paused(vm, PAUSE_WAIT) {
        Ok(Some(why)) => format!("{name} already runs (pid {p}), paused: {}", why.explain(vm)),
        _ => format!("{name} already runs (pid {p})"),
    }
}

/// The disk `query-block`'s answer, `blocks`, says found the host's disk full, if any.
fn full_disk(blocks: &serde_json::Value) -> Option<DiskFull> {
    let full = blocks
        .as_array()?
        .iter()
        .find(|b| b["io-status"] == "nospace")?;
    Some(DiskFull {
        file: full["inserted"]["file"].as_str().map(str::to_string),
    })
}

/// Whether `query-block`'s answer, `blocks`, names no disk that failed.
fn no_disk_failed(blocks: &serde_json::Value) -> bool {
    let failed = |b: &serde_json::Value| b["io-status"] == "failed";
    blocks.as_array().is_some_and(|b| !b.iter().any(failed))
}

/// How long a resume watches the VM after QMP's `cont` for QEMU to pause it again: QEMU runs
/// the writes that failed again as the VM resumes (virtio-blk's, IDE's and NVMe's restart of
/// their failed requests on the VM's state change), and pauses it again where the disk is still
/// full.
const RESUME_WATCH: Duration = Duration::from_secs(2);

/// Resumes `vm`, whatever paused it, with QMP's `cont`: where the host's disk was full
/// ([`DiskFull`]), QEMU runs the writes that failed again, and the guest carries on from where it
/// stopped. A VM that is not running, or runs, is refused, saying so, and a state QEMU's `cont`
/// does not resume from gives QEMU's refusal. A VM that QEMU pauses again within
/// [`RESUME_WATCH`], as it does at once where the host's disk is still full, is an error naming
/// the disk, never a success.
///
/// A suspended VM whose start was cut off as it brought it back stands still in its QEMU, its
/// state there still. Its guest runs on from that state only once it is out of the next start's
/// reach ([`crate::suspend::Saved::finish_load`]). Where that start went before QEMU had it all,
/// that QEMU, which takes a state once, is ended and the VM started again. One whose suspend was
/// cut off first has what is left of it ended, and then has the host's USB devices the suspend took
/// out of it back. The VM is held meanwhile ([`crate::hold`]), so one whose start still brings it
/// back is refused.
pub fn resume(vm: &Vm) -> Result<String> {
    resume_by(vm, &|headless| {
        let extras = StartExtras::default();
        start(vm, Host::current(), headless, &extras, &mut |_| {}).map(drop)
    })
}

/// How long a resume of `vm` waits for each answer of its QEMU: as long as a suspend does where it
/// first finishes a load, or ends a save, that was cut off.
fn resume_wait(vm: &Vm) -> Duration {
    if crate::suspend::saved(vm) || crate::suspend::cut_off(vm) {
        crate::suspend::QMP_WAIT
    } else {
        qmp::ANSWER
    }
}

/// Refuses a VM whose QEMU answers nobody: one that is not running, and one that is being
/// suspended, whose QEMU answers the suspend alone until it ends, so that a command to it would
/// wait and then blame a program connected to its socket.
pub fn refuse_silent(vm: &Vm) -> Result<()> {
    let name = vm.name();
    if !running(vm) {
        bail!("{name} is not running: reims-ctl start {name}");
    }
    if crate::suspend::under_way(vm) {
        bail!("{name} is being suspended, and turns off by itself once it is saved");
    }
    Ok(())
}

/// [`resume`], where `start` starts the VM, headless where told.
fn resume_by(vm: &Vm, start: &dyn Fn(bool) -> Result<()>) -> Result<String> {
    let name = vm.name();
    if !running(vm) {
        if crate::suspend::saved(vm) {
            bail!("{name} is suspended: reims-ctl start {name} brings it back where it was");
        }
        bail!("{name} is not running");
    }
    if crate::suspend::under_way(vm) {
        bail!("{name} is being suspended, and turns off by itself once it is saved");
    }
    let held = crate::hold::of(vm, "resuming it")?;
    let mut q = qmp::Qmp::connect(&vm.qmp_socket(), resume_wait(vm))?;
    let status = q.execute("query-status", None)?;
    if status["running"] == true {
        bail!("{name} is not paused: it runs");
    }
    if hypervisor_failed(vm, status["status"].as_str().unwrap_or_default()) {
        bail!("{name} cannot be resumed: {}", Paused::Failed.explain(vm));
    }
    if status["status"] == "io-error" {
        let blocks = q.execute("query-block", None)?;
        if full_disk(&blocks).is_none() && no_disk_failed(&blocks) {
            bail!(
                "{name} cannot be resumed: {}",
                Paused::DiskWaits.explain(vm)
            );
        }
    }
    if crate::suspend::saved(vm) {
        let cut = |e: anyhow::Error| {
            anyhow!(
                "the start that was bringing {name} back was cut off, and could not be finished: \
                 {e:#}. Turn it off first, reims-ctl stop {name} --force: its suspended state is \
                 kept"
            )
        };
        let saved = crate::suspend::open(vm).map_err(cut)?;
        if let Err(e) = saved.finish_load(vm, &mut q) {
            // With the whole state in QEMU the guest may have run on, and its disk with it.
            let whole = |s: serde_json::Value| s["status"] == "completed";
            if q.execute("query-migrate", None).map_or(true, whole) {
                return Err(cut(e));
            }
            drop(q);
            if let Some(p) = pid(vm) {
                power_off(vm, p, &mut |_: &str| {}).map_err(cut)?;
            }
            // The start holds the VM itself.
            drop(held);
            start(saved.headless())?;
        }
        return Ok(format!("{name}: back where it was when it was suspended"));
    }
    let cut_off = crate::suspend::cut_off(vm);
    if cut_off {
        crate::suspend::end_cut_off(&mut q)?;
    }
    q.cont()?;
    if cut_off {
        crate::suspend::clear_cut_off(vm, &mut q);
    }
    let until = Instant::now() + RESUME_WATCH;
    while Instant::now() < until {
        std::thread::sleep(Duration::from_millis(200));
        if q.execute("query-status", None)?["status"] == "io-error" {
            let full = full_disk(&q.execute("query-block", None)?);
            bail!("{}", full.unwrap_or(DiskFull { file: None }).again(vm));
        }
    }
    Ok(format!(
        "{name}: resumed; its guest carries on from where it stopped"
    ))
}

/// Which of a running VM's displays are plugged in, after plugging in those of `connect` and
/// unplugging those of `disconnect` (reims-graphics-pci's `connected`, over QMP), one line a
/// display. Only an x86-64 VM on reims-vgpu started by a reims-ctl that gives its device a
/// connected state has one.
pub fn displays(vm: &Vm, connect: &[u32], disconnect: &[u32]) -> Result<String> {
    let name = vm.name();
    refuse_silent(vm)?;
    let mut q = qmp::Qmp::connect(&vm.qmp_socket(), qmp::ANSWER)?;
    let now = q
        .display("connected")
        .ok()
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v != 0)
        .with_context(|| {
            format!(
                "{name}'s displays cannot be plugged in or out: only an x86-64 VM on reims-vgpu \
                 started by this version of reims-ctl has displays to plug"
            )
        })?;
    let wanted = plugged(now, connect, disconnect)?;
    if wanted & !now != 0 {
        // A plug reaches the guest only once its driver took display changes: before that, or
        // with drivers that predate them, the device refuses it and opens no window.
        if q.display("display-changes")?.as_bool() != Some(true) {
            bail!("{}", no_display_changes(name));
        }
    }
    if wanted != now {
        q.set_display("connected", json!(wanted))?;
    }
    Ok(displays_line(name, wanted))
}

/// Why a VM's display was not plugged in: its macOS has not taken display changes, as while it
/// starts up, or with drivers from before them, which `update-opencore` renews. The device
/// cannot tell the two apart.
fn no_display_changes(name: &str) -> String {
    format!(
        "{name}'s macOS does not take display changes, so no display was plugged in: if it is \
         still starting up, try again once it is up; if not, its OpenCore image holds drivers \
         from before display changes, and reims-ctl update-opencore {name} (with the VM \
         stopped) renews it"
    )
}

/// The displays plugged in once those of `connect` are plugged in and those of `disconnect`
/// unplugged, from `now`, display i at bit i: an error for display 0 unplugged, a display past
/// the device's, or one named in both.
pub fn plugged(now: u32, connect: &[u32], disconnect: &[u32]) -> Result<u32> {
    let mut mask = now;
    for &d in connect.iter().chain(disconnect) {
        if d >= crate::vm::DISPLAYS_MAX {
            bail!(
                "no display {d}: the displays are 0 to {}",
                crate::vm::DISPLAYS_MAX - 1
            );
        }
    }
    if let Some(d) = connect.iter().find(|d| disconnect.contains(d)) {
        bail!("display {d} is both plugged in and unplugged: name it once");
    }
    if disconnect.contains(&0) {
        bail!("display 0 stays plugged in");
    }
    for &d in connect {
        mask |= 1 << d;
    }
    for &d in disconnect {
        mask &= !(1 << d);
    }
    Ok(mask)
}

/// `name`'s displays, one line each, plugged in where bit i of `mask` is set.
fn displays_line(name: &str, mask: u32) -> String {
    (0..crate::vm::DISPLAYS_MAX)
        .map(|d| {
            let state = if mask & (1 << d) != 0 {
                "plugged in"
            } else {
                "unplugged"
            };
            format!("{name}: display {d} {state}")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// What a VM is doing, as `reims-ctl list` and the interface's list say it; its summary says more
/// of it ([`state_line`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// It is being suspended ([`crate::suspend::under_way`]); its QEMU still runs.
    Suspending,
    /// Its guest stands still ([`paused`]).
    Paused,
    Running,
    /// Off, and saved to go on where it was ([`crate::suspend::saved`]).
    Suspended,
    Stopped,
}

impl State {
    /// `vm`'s state, whose QEMU runs or not and stands paused or not.
    pub fn of(vm: &Vm, running: bool, paused: bool) -> State {
        match running {
            true if crate::suspend::under_way(vm) => State::Suspending,
            true if paused => State::Paused,
            true => State::Running,
            false if crate::suspend::saved(vm) => State::Suspended,
            false => State::Stopped,
        }
    }

    /// Its word in the lists.
    pub fn word(self) -> &'static str {
        match self {
            State::Suspending => "suspending",
            State::Paused => "paused",
            State::Running => "running",
            State::Suspended => "suspended",
            State::Stopped => "stopped",
        }
    }
}

/// A VM's state, as its summary states it: running, with QEMU's pid `pid`, headless where its
/// start was ([`started_headless`]), with the command that shows its screen; or being suspended;
/// or paused, and why (`paused`); or stopped, with why where its QEMU log tells
/// ([`stopped_why`]), or, for an arm64 VM whose first boot is left, that its start finishes it
/// ([`first_boot_left`]); or suspended ([`crate::suspend`]).
pub fn state_line(vm: &Vm, pid: Option<i32>, paused: Option<&Paused>) -> String {
    match (pid, paused) {
        (Some(p), _) if crate::suspend::under_way(vm) => {
            format!("being suspended (pid {p}): it turns off by itself once it is saved")
        }
        (Some(p), Some(why)) => format!("paused (pid {p}): {}", why.explain(vm)),
        (Some(p), None) if started_headless(vm) => format!(
            "running headless (pid {p}), with no window: reims-ctl view {} shows its screen",
            vm.name()
        ),
        (Some(p), None) => format!("running (pid {p})"),
        (None, _) if crate::suspend::saved(vm) => format!(
            "suspended{}: reims-ctl start {} brings it back where it was. {}",
            crate::suspend::since(vm).map_or(String::new(), |s| format!(" since {s}")),
            vm.name(),
            crate::suspend::before_an_update(vm)
        ),
        (None, _) if crate::first_boot::left(vm) => {
            format!("stopped, its first boot {}", first_boot_left(vm))
        }
        (None, _) => match ended(vm, &run_log(&vm.qemu_log())) {
            Some(end) => match end.next(vm.name()) {
                Some(next) => format!("stopped: {}. {next}", end.why),
                None => format!("stopped: {}", end.why),
            },
            None => "stopped".into(),
        },
    }
}

/// The line a headless start ([`qemu::headless`]) writes into its QEMU log's head, before the
/// command ([`started_headless`]).
const HEADLESS_START: &str = "headless: no window opens; reims-ctl view shows the screen";

/// Whether the QEMU log `log`, read from its start, is a headless start's: its head, before the
/// first `----`, has the line such a start writes ([`HEADLESS_START`]).
fn headless_in(log: impl std::io::BufRead) -> bool {
    log.lines()
        .map_while(std::result::Result::ok)
        .take_while(|l| l.trim() != "----")
        .any(|l| l == HEADLESS_START)
}

/// Whether `vm`'s last start was headless, as the head of its QEMU log says ([`headless_in`]):
/// each start begins a log of its own. False where the log cannot be read.
pub fn started_headless(vm: &Vm) -> bool {
    std::fs::File::open(vm.qemu_log())
        .is_ok_and(|f| headless_in(std::io::BufReader::new(f).take(1 << 20)))
}

/// How reims-vgpu's fatal line starts: the line the library writes to QEMU's stderr, in one
/// write, as it ends the process (`abort`), and at no other time.
pub const FATAL: &str = "reims-vgpu: fatal: ";

/// The lines of the last run in `log`, a VM's QEMU log: after the `----` that ends the command a
/// start writes to the log ([`start`]), each start's log a new file; and the lines before it.
pub(crate) fn last_run(log: &str) -> (Vec<&str>, Vec<&str>) {
    let lines: Vec<&str> = log.lines().collect();
    match lines.iter().rposition(|l| l.trim() == "----") {
        Some(i) => (lines[..i].to_vec(), lines[i + 1..].to_vec()),
        None => (Vec::new(), lines),
    }
}

/// Whether a line of the last run in `log`, a VM's QEMU log ([`last_run`]), holds `text`.
pub fn last_run_has(log: &str, text: &str) -> bool {
    last_run(log).1.iter().any(|l| l.contains(text))
}

/// reims-vgpu's fatal line in `log`, a VM's QEMU log, since the VM's start ([`last_run`]).
pub fn fatal_line(log: &str) -> Option<String> {
    last_run(log)
        .1
        .iter()
        .rev()
        .find_map(|l| l.find(FATAL).map(|i| l[i..].trim_end().to_string()))
}

/// How reims-vgpu's line starts that the device's reset still waits, 2 s on, for the GPU work the
/// guest committed before it, and how its line starts that it waited that work out
/// (reims-vgpu's docs/api.md, "The reset's lines"). QEMU holds the guest while the reset waits.
const RESET_WAITING: &str = "reims-vgpu: reset waiting: ";
const RESET_WAITED: &str = "reims-vgpu: reset waited: ";

/// What to say of the running `vm` while its device's reset waits: what it waits for, as
/// reims-vgpu's last line in its QEMU log since its start ([`last_run`]) that says it waits, where
/// no line after it says the reset waited that work out ([`RESET_WAITED`]).
pub fn reset_waiting(vm: &Vm) -> Option<String> {
    let log = tail(&vm.qemu_log(), usize::MAX);
    let said = |l: &&str| l.contains(RESET_WAITING) || l.contains(RESET_WAITED);
    let last = last_run(&log).1.into_iter().rfind(said)?;
    let (_, waits) = last.split_once(RESET_WAITING)?;
    Some(format!(
        "Its device's reset waits {}: the VM is frozen until that work ends",
        waits.trim_end()
    ))
}

/// How the last run of the stopped `vm` ended ([`ended`]).
pub fn last_end(vm: &Vm) -> Option<Stopped> {
    ended(vm, &run_log(&vm.qemu_log()))
}

/// Why the stopped `vm` stopped ([`ended`]).
pub fn stopped_why(vm: &Vm) -> Option<String> {
    last_end(vm).map(|s| s.why)
}

/// What the lists say of the first boot of the stopped `vm`, which is left
/// ([`crate::first_boot::left`]): that a start finishes it, and what ended its last run where that
/// was reims-vgpu's fatal error, want of memory or macOS's own panic. That boot ends at the guest's reset, which QEMU
/// does not trace, so a log that tells no end is no sign of a crash there.
pub fn first_boot_left(vm: &Vm) -> String {
    let finishes = format!("unfinished: reims-ctl start {} finishes it", vm.name());
    match ended(vm, &run_log(&vm.qemu_log())) {
        Some(end) if matches!(end.end, End::Fault | End::OutOfMemory) => {
            format!("{finishes}. Its last run: {}", end.why)
        }
        _ => match crate::first_boot::panic(vm) {
            Some(said) => {
                format!("{finishes}. At its last run macOS stopped with an error: {said}")
            }
            None => finishes,
        },
    }
}

/// What to do after the VM `name` ended by a fault ([`End::Fault`]).
pub fn after_a_crash(name: &str) -> String {
    format!(
        "Start it again; if it happens again, reims-ctl report {name} zips what a bug report needs"
    )
}

/// How a VM's last run ended, as its QEMU log tells ([`stopped`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Stopped {
    /// Why it stopped, as a stopped VM's state says it.
    pub why: String,
    pub end: End,
}

/// How a run ended ([`Stopped`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// QEMU exited, as it does on an ask to shut the VM down (a signal's among them), with the
    /// library's exit and the lines it writes there: its degradation counts.
    Exited,
    /// reims-vgpu's fatal error ended it.
    Fault,
    /// QEMU ended with no word of it in its log, as it does when it is killed or crashes.
    Untold,
    /// The host ran short of memory, and the system killed QEMU for it ([`ended`]).
    OutOfMemory,
}

impl Stopped {
    /// Whether QEMU exited by itself ([`End::Exited`]).
    pub fn exited(&self) -> bool {
        self.end == End::Exited
    }

    /// What the list of VMs says below its table of the VM `name` that the system ended as memory ran
    /// short, which nobody asked for and QEMU's log doesn't tell; None for every other end.
    pub fn listed(&self, name: &str) -> Option<String> {
        let next = self.next(name).filter(|_| self.end == End::OutOfMemory)?;
        Some(format!("{name} is stopped: {}. {next}", self.why))
    }

    /// What to do next with the VM `name`; None where its end was asked for.
    pub fn next(&self, name: &str) -> Option<String> {
        match self.end {
            End::Exited => None,
            End::Fault | End::Untold => Some(after_a_crash(name)),
            End::OutOfMemory => Some(format!(
                "Close programs, or give it less with reims-ctl set {name} --memory SIZE, and \
                 start it again"
            )),
        }
    }
}

/// How `vm`'s last run ended: as its QEMU log `log` tells ([`stopped`]), and where that knows no
/// cause, as the user's journal does of the VM's scope. Under memory pressure the kernel's OOM
/// killer, or systemd-oomd, kills QEMU with nothing in its log, and the user's systemd manager
/// writes which into its journal. That is the one place that tells it: the scope is gone from
/// systemd by then, and its result with it (measured on a VM that systemd-oomd ended).
pub fn ended(vm: &Vm, log: &str) -> Option<Stopped> {
    ended_by(log, &|| scope_journal(vm))
}

/// [`ended`], with the journal's lines on the VM's scope read by `journal`.
fn ended_by(log: &str, journal: &dyn Fn() -> Option<String>) -> Option<Stopped> {
    let run = stopped(log)?;
    if run.end == End::Untold && journal().is_some_and(|j| killed_for_memory(&j)) {
        return Some(Stopped {
            why: "this computer ran short of memory, and the system ended the VM".into(),
            end: End::OutOfMemory,
        });
    }
    Some(run)
}

/// The `MESSAGE_ID`s of what a systemd manager writes of a unit whose process was killed for want
/// of memory: by the kernel's OOM killer and by systemd-oomd (sd-messages.h's
/// `SD_MESSAGE_UNIT_OUT_OF_MEMORY` and `SD_MESSAGE_UNIT_OOMD_KILL`). The words beside them are not
/// the same in every systemd.
const KILLED_FOR_MEMORY: [&str; 2] = [
    "fe6faa94e7774663a0da52717891d8ef",
    "d989611b15e44c9dbf31e3c81256e4ed",
];

/// Whether `journal`, the messages a systemd manager wrote of a unit ([`scope_journal`]), tells
/// that a process of it was killed for want of memory.
fn killed_for_memory(journal: &str) -> bool {
    KILLED_FOR_MEMORY.iter().any(|id| journal.contains(id))
}

/// What the user's systemd manager wrote into its journal of `vm`'s scope since the VM's last
/// start, which made its QEMU log, each message's `MESSAGE_ID` in a line of JSON; None where there
/// is no journal to read or no such log.
#[cfg(target_os = "linux")]
fn scope_journal(vm: &Vm) -> Option<String> {
    let log = std::fs::metadata(vm.qemu_log()).ok()?;
    let start = log.created().or_else(|_| log.modified()).ok()?;
    let start = start.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    let mut journalctl = std::process::Command::new("journalctl");
    journalctl
        .args(["--user", "--quiet", "--no-pager"])
        .args(["--output=json", "--output-fields=MESSAGE_ID"])
        .arg(format!("--unit={}", scope_unit(vm.name())))
        .arg(format!("--since=@{start}"))
        .arg("--lines=50");
    let out = crate::ask::ask(&mut journalctl).ok()?;
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// None: a start takes a scope on Linux alone.
#[cfg(not(target_os = "linux"))]
fn scope_journal(_vm: &Vm) -> Option<String> {
    None
}

/// Why a VM whose QEMU log ends with `log` stopped ([`stopped`]).
#[cfg(test)]
fn stop_reason(log: &str) -> Option<String> {
    stopped(log).map(|s| s.why)
}

/// How a VM whose QEMU log ends with `log` stopped, as its last run tells ([`last_run`]):
/// reims-vgpu's fatal line where the library wrote one; else the cause of the last ask to shut
/// it down that QEMU traced ([`qemu::SHUTDOWN_TRACE`]), by QAPI's ShutdownCause
/// (qapi/run-state.json): its guest's shutdown (`guest-shutdown`, 6, as a stop's keys or power
/// button ask for), its window's close (`host-ui`, 5), a QMP `quit` (`host-qmp-quit`, 2, a
/// stop's power off), a signal (`host-signal`, 4, with the line QEMU writes of it), its guest's
/// panic (8) or an error of the host's (1); and where the run's command asked for the trace and
/// QEMU traced no ask, that QEMU ended without one, as it does when it is killed or crashes.
/// Such an end names the last panic of the library's code or, on Windows, exception that the run's
/// log holds: likely what ended it, though the library and drivers take some and run on.
/// None where the run's command did not ask for the trace (a start of an earlier reims-ctl),
/// where the log holds no run, and where its start runs QEMU once more ([`AGAIN`]): that start
/// goes on.
pub fn stopped(log: &str) -> Option<Stopped> {
    if let Some(fatal) = fatal_line(log) {
        return Some(Stopped {
            why: fatal,
            end: End::Fault,
        });
    }
    let (command, run) = last_run(log);
    let again = |l: &&str| l.starts_with("reims-ctl: ") && l.contains(AGAIN);
    if run.last().is_some_and(again) {
        return None;
    }
    let traced = command
        .iter()
        .rev()
        .take_while(|l| !l.starts_with("reims-ctl "))
        .any(|l| l.contains(qemu::SHUTDOWN_TRACE));
    let asked = format!("{} reason=", qemu::SHUTDOWN_TRACE);
    let cause = run.iter().rev().find_map(|l| {
        let (_, n) = l.split_once(&asked)?;
        n.trim().parse::<u32>().ok()
    });
    let signal = run.iter().rev().find_map(|l| {
        l.find("terminating on signal")
            .map(|i| l[i..].trim_end().to_string())
    });
    let why = match (cause, &signal) {
        (Some(6), _) => "its guest shut down".into(),
        (Some(5), _) => "its window was closed".into(),
        (Some(2), _) => {
            "QEMU was told to quit (reims-ctl stop's power off, or another QMP client)".into()
        }
        (Some(4) | None, Some(signal)) if by_systemd(signal) => {
            "this computer shut down, or its user logged out, which cut the VM's power".into()
        }
        (Some(4) | None, Some(signal)) => format!("QEMU ended on a signal ({signal})"),
        (Some(4), None) => "QEMU ended on a signal".into(),
        (Some(8), _) => "its guest panicked".into(),
        (Some(1), _) => "QEMU ended it on an error of the host's".into(),
        (Some(n), _) => format!("QEMU shut it down (shutdown cause {n})"),
        (None, None) if traced => {
            let fault = run.iter().rev().find_map(|l| {
                let starts = ["reims-vgpu: panic: ", "reims-vgpu: exception "];
                starts.iter().find_map(|s| Some(l[l.find(s)?..].trim_end()))
            });
            let fault = fault.map_or(String::new(), |l| format!("; its log's last fault: {l}"));
            format!(
                "QEMU ended without shutting it down, as it does when killed or when it \
                 crashes{fault}"
            )
        }
        (None, None) => return None,
    };
    let end = match cause.is_some() || signal.is_some() {
        true => End::Exited,
        false => End::Untold,
    };
    Some(Stopped { why, end })
}

/// Whether `signal`, QEMU's line of the signal that ended it ("terminating on signal 15 from pid
/// 1234 (/usr/lib/systemd/systemd)"), says that systemd sent it, the system's or the user's: it
/// ends what still runs as the computer shuts down and as its user's last session ends.
fn by_systemd(signal: &str) -> bool {
    signal.contains(" from pid 1 (") || signal.ends_with("/systemd)")
}

/// What is wrong with the host or the VM's files for a start, if anything.
pub fn preflight(vm: &Vm, host: Host) -> Result<()> {
    preflight_on(vm, host, &host_kernel, &crate::os::whpx_present)
}

/// [`preflight`], with the running kernel's version read by `kernel`, and the Windows Hypervisor
/// Platform asked by `whpx`.
fn preflight_on(
    vm: &Vm,
    host: Host,
    kernel: &dyn Fn() -> Option<(u32, u32)>,
    whpx: &dyn Fn() -> Option<bool>,
) -> Result<()> {
    let c = &vm.config;
    c.check()?;
    c.check_cpus_started(crate::create::host_cpus())?;
    if !crate::host::Profile::supported_on(host).contains(&c.profile) {
        bail!("{}", crate::host::UNSUPPORTED);
    }
    let need = |p: &Path, what: &str| -> Result<()> {
        if !p.exists() {
            bail!("{what} {} is missing", p.display());
        }
        Ok(())
    };
    need(&vm.disk(), "the disk")?;
    crate::create::check_disk_format(&vm.disk(), c.profile, crate::create::MAKE_A_VM_OF_THE_COPY)?;
    crate::create::check_image_fits(&vm.disk(), c.disk_format)?;
    match c.profile {
        Profile::Q35X86_64 => {
            let q = c.q35.as_ref().unwrap();
            need(&vm.path(&q.opencore), "the OpenCore image")?;
            need(&vm.path(&q.firmware_code), "the firmware")?;
            need(&vm.path(&q.firmware_vars), "the firmware variables")?;
            if let Some(i) = q.installer.as_ref().map(|i| vm.path(i))
                && !i.exists()
            {
                bail!(
                    "the installer {} is missing: reims-ctl eject {} takes it out (in the \
                     interface, clear Installer image in its edit form, e)",
                    i.display(),
                    c.name
                );
            }
        }
        Profile::VmappleArm64 => {
            let a = c.vmapple.as_ref().unwrap();
            if !vm.aux_trimmed().exists() {
                need(&vm.path(&a.aux), "the auxiliary storage")?;
            }
            if c.graphics() != Graphics::ReimsVgpu {
                bail!(
                    "an arm64 VM runs on reims-vgpu's own device, not {}: reims-ctl set {} \
                     --graphics reims-vgpu",
                    c.graphics().name(),
                    c.name
                );
            }
            if !c.usb.is_empty() && host.os != Os::Linux {
                bail!("{}", crate::usb::ONLY);
            }
        }
    }
    // The host's disks the VM is given: refused where the host uses one, as it may have since
    // it was given; so are its USB devices that hold one.
    crate::disks::check_start(vm, host)?;
    crate::usb::check_start(vm)?;
    crate::bridge::preflight(vm, host)?;
    if c.profile == Profile::VmappleArm64
        && let Some(why) = crate::host::arm64_cpu_problem(host)
    {
        bail!("{why}");
    }
    if let Some(problem) = c.profile.kvm_problem(host) {
        bail!("{problem}");
    }
    if let Some(problem) = c.profile.whpx_problem(host, whpx) {
        bail!("{problem}");
    }
    if host.os == Os::Linux
        && c.graphics() == Graphics::ReimsVgpu
        && let Some(problem) = kernel().and_then(kernel_problem)
    {
        bail!("{problem}");
    }
    crate::engine::check_memory(vm, host)
}

/// The oldest Linux that runs a VM on reims-vgpu's GPU, under any accelerator; QEMU's device
/// refuses an older one at its realize too. The guest's pages reach the host's GPU as udmabuf
/// dma-bufs of its RAM's memfd, which QEMU puts on huge pages, and before 7.2 a udmabuf over large
/// folios has a malformed table, which an AMD GPU's import binds to the wrong pages (issue 185;
/// read from Linux 7.1's and 7.2's `drivers/dma-buf/udmabuf.c`, upstream 5bf888673e0d). It holds
/// KVM's own floor too: before 6.13 KVM can't map the pages TTM's drivers (amdgpu among them)
/// allocate in higher orders, which back the guest's Shared memory (Linux 6.12's
/// `hva_to_pfn_remapped`).
pub const MIN_LINUX: (u32, u32) = (7, 2);

/// The running kernel's version, major and minor (Linux). The tests see [`MIN_LINUX`] whatever
/// theirs is: a create and a VM's problems name an older one, which a test of those would then
/// find on some hosts alone.
pub fn host_kernel() -> Option<(u32, u32)> {
    if cfg!(test) {
        return Some(MIN_LINUX);
    }
    kernel_version(&std::fs::read_to_string("/proc/sys/kernel/osrelease").ok()?)
}

/// The major and minor version a kernel's release names: 7.1 for `7.1.9-arch1-1`.
fn kernel_version(release: &str) -> Option<(u32, u32)> {
    let mut v = release.trim().split(|c: char| !c.is_ascii_digit());
    Some((v.next()?.parse().ok()?, v.next()?.parse().ok()?))
}

/// The value of `name` in `os_release`, an /etc/os-release.
pub fn os_release_field(os_release: &str, name: &str) -> Option<String> {
    let value = |l: &str| Some(l.strip_prefix(name)?.strip_prefix('=')?.to_owned());
    let value = os_release.lines().find_map(value)?;
    Some(value.trim_matches(['"', '\'']).to_owned())
}

/// How the distribution that `os_release` names, an /etc/os-release, gives a kernel of
/// [`MIN_LINUX`] or later, for one whose release doesn't have it by an ordinary update. Read from
/// their package lists on 2026-12-23: Debian 13 has 6.12, and 7.3 in its backports; Ubuntu 24.04
/// and 26.04 have 7.0 at the most, and 26.10 has 7.3. scripts/install-ctl.sh's `newer_kernel` says
/// the same.
pub fn newer_kernel(os_release: &str) -> Option<String> {
    let field = |name| os_release_field(os_release, name);
    let arch = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "amd64"
    };
    match (field("ID")?.as_str(), field("VERSION_ID")?.as_str()) {
        ("debian", "13") => Some(format!(
            "Debian 13 has one in its backports: add trixie-backports to apt's sources \
             (https://backports.debian.org/Instructions/), then sudo apt install -t \
             trixie-backports linux-image-{arch}, and restart"
        )),
        ("ubuntu", _) => Some(
            "Ubuntu has one from 26.10 on: upgrade to that release (sudo do-release-upgrade; on \
             an LTS, first set Prompt=normal in /etc/update-manager/release-upgrades)"
                .to_owned(),
        ),
        _ => None,
    }
}

/// [`newer_kernel`] of this host, after a space, for the end of a line that asks for one; empty
/// where there is nothing to add, as in a test, which must not hang on the machine's.
pub fn newer_kernel_here() -> String {
    if cfg!(test) {
        return String::new();
    }
    let release = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    newer_kernel(&release).map_or(String::new(), |way| format!(". {way}"))
}

/// Why a kernel of version `v` runs no VM on reims-vgpu's GPU, if it does not ([`MIN_LINUX`]).
pub fn kernel_problem(v: (u32, u32)) -> Option<String> {
    (v < MIN_LINUX).then(|| {
        let min = format!("{}.{}", MIN_LINUX.0, MIN_LINUX.1);
        format!(
            "this host runs Linux {}.{}, and a VM on reims-vgpu's GPU needs Linux {min} or later: \
             before {min} a udmabuf over large pages is malformed, and an AMD GPU is bound to the \
             wrong pages of the guest's memory. Install a newer kernel, then start the VM again{}",
            v.0,
            v.1,
            newer_kernel_here()
        )
    })
}

/// The host's `vm.max_map_count` (Linux).
pub fn host_max_map_count() -> Option<u64> {
    std::fs::read_to_string("/proc/sys/vm/max_map_count")
        .ok()
        .and_then(|s| s.trim().parse().ok())
}

/// The clock the host's kernel keeps time by (Linux's `current_clocksource`).
pub fn host_clock_source() -> Option<String> {
    let at = "/sys/devices/system/clocksource/clocksource0/current_clocksource";
    let source = std::fs::read_to_string(at).ok()?;
    Some(source.trim().to_string()).filter(|s| !s.is_empty())
}

/// What `reims-ctl doctor` says of a host's clock `source` ([`host_clock_source`]). Linux keeps
/// time by another clock than the CPUs' own time counter, the TSC, where it has found that it can't
/// trust it. KVM then sets each vCPU's counter by itself, so a guest's part by microseconds, and
/// RgfxGate keeps macOS's time in step (guest/rgfxgate/src/rgfx_clock.h).
pub fn clock_note(source: &str) -> String {
    match source {
        "tsc" | "kvm-clock" | "hyperv_clocksource_tsc_page" => source.to_string(),
        _ => format!(
            "{source}, as Linux doesn't trust this CPU's own clock, the TSC. The usual cause is the \
             PC's firmware, and an update of it (BIOS or UEFI) can mend that. Until then reims-vgpu's \
             drivers in the VM keep macOS's time in step; a macOS release they don't know yet can \
             panic and restart"
        ),
    }
}

/// The file of MGLRU's thrashing guard (Linux; the kernel's
/// Documentation/admin-guide/mm/multigen_lru.rst, "Thrashing prevention"): the pages used in the
/// last that many milliseconds are kept from eviction, and where they can't be kept in memory the
/// kernel's OOM killer runs. Measured on this project's CachyOS hosts, whose kernel defaults it to
/// 100: kswapd invoked the global OOM killer with most RAM free, killing a compiler with 19 GiB
/// free on one, and making 19 of a day's 22 OOM kills on another. A VM's QEMU can be the one
/// killed; scripts/install-ctl.sh and `reims-ctl doctor` offer to set 0, which turns the guard
/// off, while memory that does run out still ends in the OOM killer.
pub const MIN_TTL_FILE: &str = "/sys/kernel/mm/lru_gen/min_ttl_ms";

/// The systemd-tmpfiles line that writes 0 to [`MIN_TTL_FILE`] at each boot, which
/// scripts/install-ctl.sh shows too.
pub const MIN_TTL_TMPFILES: &str = "w /sys/kernel/mm/lru_gen/min_ttl_ms - - - - 0";

/// The thrashing guard's milliseconds in `file` ([`MIN_TTL_FILE`]); None where it isn't there.
pub fn min_ttl_ms(file: &Path) -> Option<u64> {
    std::fs::read_to_string(file)
        .ok()
        .and_then(|s| s.trim().parse().ok())
}

/// What the thrashing guard at `ms` does to VMs, for a value above 0; None at 0.
pub fn min_ttl_note(ms: u64) -> Option<String> {
    (ms > 0).then(|| {
        format!(
            "{ms}: where the kernel can't keep the pages used in the last {ms} ms in memory, it \
             kills a process, which can be a VM's QEMU, even while RAM is free (measured on hosts \
             at 100, killing builds with most RAM free); 0 turns this off"
        )
    })
}

/// How to keep the thrashing guard off after a restart, and, where it is not `off` yet, how to
/// turn it off now, as scripts/install-ctl.sh says it.
pub fn min_ttl_fix(off: bool) -> String {
    let keep = format!(
        "the line {MIN_TTL_TMPFILES} in a file in /etc/tmpfiles.d, such as \
         /etc/tmpfiles.d/reims-ctl-min-ttl.conf"
    );
    if off {
        format!("it's 0 now; {keep}, keeps it at 0 after a restart")
    } else {
        format!(
            "echo 0 | sudo tee {MIN_TTL_FILE} turns it off now, and {keep}, keeps it at 0 after \
             a restart"
        )
    }
}

/// The `vm.max_map_count` at which an NVIDIA GPU takes all of a `guest` of `memory_mib` without
/// copies on a host of pages of `host_page` bytes, and the value to suggest raising it to;
/// scripts/install-ctl.sh's `map_count_note` keeps the same rule for a new VM.
/// docs/qemu.md, "Linux hosts: vm.max_map_count": a view of a guest's memory mapped from its files
/// takes a mapping per page at most ([`mappings_a_mib`]), which a GPU that pins a
/// pointer's pages (NVIDIA's) needs; past the library's budget, the limit less 16,384 kept for the
/// rest of the process and 8,192 more, its buffers are copied instead, which works and is slower.
/// Other GPUs take the views through udmabuf, a mapping per 4 MiB, so the limit is only a speed-up,
/// and only there.
pub fn max_map_count(memory_mib: u64, guest: Profile, host_page: u64) -> (u64, u64) {
    let want = memory_mib * mappings_a_mib(guest, host_page) + 16_384 + 8_192;
    (want, want.next_power_of_two().max(1 << 20))
}

/// The most mappings a view of a MiB of a `guest`'s memory takes on a host of pages of `host_page`
/// bytes, one for each page of the larger of the two: an x86-64 macOS's pages are 4 KiB, an arm64
/// macOS's 16 KiB, and an arm64 Linux host's 4, 16 (Asahi's) or 64 KiB.
fn mappings_a_mib(guest: Profile, host_page: u64) -> u64 {
    let page = match guest {
        Profile::Q35X86_64 => 4 << 10,
        Profile::VmappleArm64 => 16 << 10,
    };
    (1 << 20) / host_page.max(page)
}

/// The guest of `vms`, each its RAM in MiB and its kind, that asks the highest `vm.max_map_count`
/// ([`max_map_count`]); `new`, a new VM's, where there are none.
fn most_mapped(
    vms: impl IntoIterator<Item = (u64, Profile)>,
    new: (u64, Profile),
    host_page: u64,
) -> (u64, Profile) {
    (vms.into_iter())
        .max_by_key(|&(memory_mib, guest)| max_map_count(memory_mib, guest, host_page))
        .unwrap_or(new)
}

/// The groups an account can join to open `/dev/udmabuf` or a render node: those that distributions
/// have for such devices. Another that owns one, as a container's own group of the host's number,
/// can open far more (disk, kmem), so nothing here says to join it.
const DEVICE_GROUPS: [&str; 3] = ["kvm", "render", "video"];

/// What keeps the library from opening `/dev/udmabuf`, which every Linux host needs: the guest's
/// memory reaches the GPU through it, and without it the library's views of that memory take a
/// kernel mapping per page of it, past `vm.max_map_count` at 3840 x 2160 even at the guest's
/// desktop (docs/qemu.md, "Linux hosts: vm.max_map_count"). None where it opens.
pub fn udmabuf_problem() -> Option<String> {
    const NODE: &str = "/dev/udmabuf";
    let e = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(NODE)
        .err()?;
    let group = std::fs::metadata(NODE)
        .ok()
        .and_then(|m| crate::os::gid(&m));
    let over_ssh = std::env::var_os("SSH_CONNECTION").is_some();
    Some(udmabuf_message(
        &e,
        group.map(|gid| (gid, group_name(gid))),
        over_ssh,
    ))
}

/// The name of group `gid`, from /etc/group, else its number.
fn group_name(gid: u32) -> String {
    std::fs::read_to_string("/etc/group")
        .ok()
        .and_then(|groups| group_in(&groups, gid))
        .unwrap_or_else(|| gid.to_string())
}

/// The name `groups`, in /etc/group's form, gives group `gid`.
fn group_in(groups: &str, gid: u32) -> Option<String> {
    groups.lines().find_map(|l| {
        let mut f = l.split(':');
        let name = f.next()?;
        (f.nth(1)?.parse() == Ok(gid)).then(|| name.to_owned())
    })
}

/// [`udmabuf_problem`]'s message for `e`, the node's group (its id and name) where it exists, and
/// whether reims-ctl runs over ssh.
pub fn udmabuf_message(e: &std::io::Error, group: Option<(u32, String)>, over_ssh: bool) -> String {
    const WHY: &str = "the guest's memory reaches the GPU through it, and without it the guest \
                       can crash at higher resolutions, at 4K even at its desktop";
    let load = "Load it with sudo modprobe udmabuf, and put udmabuf in a file in \
                /etc/modules-load.d to keep it";
    let Some((gid, name)) = group else {
        return format!("There's no /dev/udmabuf: {WHY}. {load}");
    };
    if e.kind() != std::io::ErrorKind::PermissionDenied {
        return format!("/dev/udmabuf doesn't open ({e}): {WHY}. {load}");
    }
    if !DEVICE_GROUPS.contains(&name.as_str()) {
        let whose = match gid {
            0 => format!("Only root can open /dev/udmabuf ({e})"),
            _ => format!(
                "You can't open /dev/udmabuf ({e}), and its group, {name}, is not one to join for it"
            ),
        };
        return format!(
            "{whose}: {WHY}. Give it to the kvm group with a udev \
             rule, a file in /etc/udev/rules.d holding KERNEL==\"udmabuf\", GROUP=\"kvm\", \
             MODE=\"0660\", add yourself to kvm (sudo usermod -aG kvm $USER), and restart"
        );
    }
    format!(
        "You can't open /dev/udmabuf ({e}): {WHY}. {}",
        join_group(&name, over_ssh)
    )
}

/// What lets an account open a device node that group `name` owns; `over_ssh`, whether reims-ctl
/// runs over ssh.
fn join_group(name: &str, over_ssh: bool) -> String {
    let ssh = if over_ssh {
        ". Over ssh, the access a desktop session gets to it doesn't apply, so you need the \
         group there"
    } else {
        ""
    };
    format!(
        "Add yourself to the {name} group that owns it (sudo usermod -aG {name} $USER) and log \
         in again{ssh}"
    )
}

/// Why a GPU's driver finds no GPU for this account though it is there and has one: a render node
/// of Linux's, which every open source driver draws through, that the account may not open, and
/// what lets it. None where each opens, or fails otherwise.
pub fn closed_render_node() -> Option<String> {
    // The tests open none of their host's GPUs, whichever of them another job holds.
    if !cfg!(target_os = "linux") || cfg!(test) {
        return None;
    }
    let closed = |node: &PathBuf| {
        let opened = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(node);
        opened.is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied)
    };
    let nodes = std::fs::read_dir("/dev/dri").ok()?.flatten();
    let node = nodes
        .filter(|n| n.file_name().to_string_lossy().starts_with("renderD"))
        .map(|n| n.path())
        .filter(closed)
        .min()?;
    let gid = std::fs::metadata(&node)
        .ok()
        .and_then(|m| crate::os::gid(&m))?;
    let over_ssh = std::env::var_os("SSH_CONNECTION").is_some();
    Some(render_node_message(&node, gid, &group_name(gid), over_ssh))
}

/// [`closed_render_node`]'s message for `node`, which the group `gid`, named `group`, owns, and
/// whether reims-ctl runs over ssh.
pub fn render_node_message(node: &Path, gid: u32, group: &str, over_ssh: bool) -> String {
    let node = node.display();
    if !DEVICE_GROUPS.contains(&group) {
        let whose = match gid {
            0 => format!("only root can open {node}, which your GPU's driver needs"),
            _ => format!(
                "you can't open {node}, which your GPU's driver needs, and its group, {group}, is \
                 not one to join for it"
            ),
        };
        return format!(
            "{whose}. Give it to the render group \
             with a udev rule, a file in /etc/udev/rules.d holding SUBSYSTEM==\"drm\", \
             KERNEL==\"renderD*\", GROUP=\"render\", MODE=\"0660\", add yourself to render (sudo \
             usermod -aG render $USER), and restart"
        );
    }
    format!(
        "you can't open {node}, which your GPU's driver needs. {}",
        join_group(group, over_ssh)
    )
}

/// Whether the host has an NVIDIA GPU (Linux): a card of its PCI vendor id.
pub fn host_has_nvidia() -> bool {
    std::fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|card| std::fs::read_to_string(card.path().join("device/vendor")).ok())
        .any(|v| v.trim() == "0x10de")
}

/// What `vm.max_map_count` costs a host whose GPU is NVIDIA's, for `reims-ctl doctor`: where
/// `/dev/udmabuf` opens (else [`udmabuf_problem`] says what to do) and the limit falls short of
/// [`max_map_count`] for a `guest` of `memory_mib`, how much of it stays uncopied and the value
/// that keeps all of it so. A speed-up only: the guest works either way.
pub fn map_count_note(n: u64, memory_mib: u64, guest: Profile, host_page: u64) -> Option<String> {
    let (want, raise) = max_map_count(memory_mib, guest, host_page);
    if n >= want {
        return None;
    }
    let uncopied = n.saturating_sub(16_384 + 8_192) / mappings_a_mib(guest, host_page);
    Some(format!(
        "on an NVIDIA GPU, past about {uncopied} MB of a {} GB guest's memory the GPU gets \
         copies of it, which is slower; sudo sysctl -w vm.max_map_count={raise}, and a file in \
         /etc/sysctl.d to keep it, avoids them",
        memory_mib / 1024
    ))
}

/// `reims-ctl doctor`'s line on the host's `vm.max_map_count` of `n`, for the VM of `vms` that needs
/// the most, or a `new` one ([`most_mapped`]): with [`map_count_note`] where `copies`, on a host
/// whose GPU is NVIDIA's and whose `/dev/udmabuf` opens.
pub fn map_count_line(
    n: u64,
    vms: impl IntoIterator<Item = (u64, Profile)>,
    new: (u64, Profile),
    host_page: u64,
    copies: bool,
) -> String {
    let (memory_mib, guest) = most_mapped(vms, new, host_page);
    match map_count_note(n, memory_mib, guest, host_page).filter(|_| copies) {
        Some(note) => format!("{n}: {note}"),
        None => n.to_string(),
    }
}

/// How macOS gets into an x86-64 VM that has an installer (`install_guide`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InstallGuide {
    /// The installer is an offline one, whose script installs its release, where any other boots
    /// Recovery, whose Reinstall macOS does.
    pub offline: bool,
    /// The disk to erase first, as Disk Utility names it: none where it is formatted already, as
    /// reims-ctl makes a new VM's.
    pub erase: Option<String>,
    /// The VM's network is on.
    pub network: bool,
}

/// Whether `installer` is an offline installer, by the name reims-util gives one.
pub fn is_offline_installer(installer: &Path) -> bool {
    installer
        .file_name()
        .is_some_and(|n| n.to_string_lossy().ends_with("-offline-installer.img"))
}

/// What installing macOS takes in an x86-64 VM that has an installer; None for other VMs. An
/// offline installer is one reims-util names `…-offline-installer.img`. A disk with no APFS
/// partition yet, such as an empty image of the user's, is erased first. It is named as Disk
/// Utility names it on the disk's controller ([`DiskController`]), and on SATA, where OpenCore's
/// image and the installer have the same name, by its size too ([`sata_disk`]).
pub fn install_guide(vm: &Vm) -> Option<InstallGuide> {
    let q = vm.config.q35.as_ref()?;
    let installer = q.installer.as_ref()?;
    Some(InstallGuide {
        offline: is_offline_installer(installer),
        // Disk Utility names a disk by its model and "Media": ide-hd's model is QEMU HARDDISK,
        // QEMU's NVMe controller's QEMU NVMe Ctrl, and on virtio-blk, which has no model, macOS's
        // AppleVirtIO names the disk Apple Inc. VirtIO Block. Only the system disk is on NVMe or
        // virtio.
        erase: (!crate::macos::is_formatted(&vm.disk(), vm.config.disk_format)).then(|| {
            match q.controller() {
                DiskController::Ahci => sata_disk(vm, q, installer),
                DiskController::Nvme => "QEMU NVMe Ctrl Media".to_string(),
                DiskController::Virtio => "Apple Inc. VirtIO Block Media".to_string(),
            }
        }),
        network: vm.config.network.enabled,
    })
}

/// How to install macOS in an x86-64 VM that has an installer ([`install_guide`]), for the CLI and
/// the interface's details; None for other VMs. An offline installer holds its release whole, so
/// its steps say to install with the VM's network off, which keeps macOS's installer from
/// downloading an update as it installs, and that ejecting it turns the network back on.
pub fn install_steps(vm: &Vm) -> Option<String> {
    let InstallGuide {
        offline,
        erase,
        network,
    } = install_guide(vm)?;
    let erase = erase.map_or(String::new(), |media| {
        format!("Open Disk Utility, erase the VM's disk ({media}) as APFS and quit Disk Utility. ")
    });
    let last = if offline {
        "Open Utilities > Terminal and run: sh /Volumes/Installer/install-macos.sh"
    } else {
        "Pick Reinstall macOS"
    };
    let name = vm.name();
    let network_off = if offline && network {
        format!(
            "Its installer holds the whole release, so install with the VM's network off \
             (reims-ctl set {name} --network false, or Network in its edit form; its next start \
             has it off): with a network, macOS's installer can download an update as it \
             installs, a second download of the release. "
        )
    } else {
        String::new()
    };
    // Both take effect at the VM's next start, so the VM need not stop for them.
    let eject = if offline {
        format!(
            "eject the installer (reims-ctl eject {name}), which turns its network back on. The \
             VM can keep running: the installer goes, and the network comes back, at its next start"
        )
    } else {
        format!(
            "eject the installer (reims-ctl eject {name}). The VM can keep running: the installer \
             goes at its next start"
        )
    };
    Some(format!(
        "{network_off}To install macOS, start {name}: OpenCore boots its installer into macOS \
         Recovery. {erase}{last}. Once macOS is installed, {eject}."
    ))
}

/// The system disk on SATA as the install steps name it: one of the disks Disk Utility names QEMU
/// HARDDISK Media alike, ide-hd's all, with OpenCore's image and the installer beside it and the
/// host's disks the VM is given ([`crate::disks`]). It is named by its size in whole decimal GB,
/// about what Disk Utility shows (a 128 GiB disk is 137.44 GB there: docs/qemu.md, "x86-64
/// macOS guests: the disk on NVMe"), and as the largest where it is larger than OpenCore's image
/// and the installer and the VM is given no disk of the host's, whose sizes are not read here.
fn sata_disk(vm: &Vm, q: &Q35, installer: &Path) -> String {
    let bytes = |path: &Path, format: ImageFormat| format.guest_bytes(&vm.path(path)).ok();
    let others = if vm.config.host_disks.is_empty() {
        "the installer and OpenCore's"
    } else {
        "the installer, OpenCore's and the host's disks the VM is given"
    };
    let Some(disk) = bytes(&vm.config.disk, vm.config.disk_format) else {
        return format!("one of the QEMU HARDDISK Media; the others are {others}");
    };
    let largest = vm.config.host_disks.is_empty()
        && [
            bytes(&q.opencore, q.opencore_format),
            bytes(installer, ImageFormat::Raw),
        ]
        .iter()
        .all(|other| other.is_some_and(|b| b < disk));
    let gb = disk.saturating_add(500_000_000) / 1_000_000_000;
    if largest {
        format!("the largest QEMU HARDDISK Media, about {gb} GB; the others are {others}")
    } else {
        format!("the QEMU HARDDISK Media of about {gb} GB; the others are {others}")
    }
}

/// What is known to be wrong with `vm` on this host, as the interface's view of it and
/// `reims-ctl show` list it: the host's kernel, which keeps it from starting, that it is still on
/// an older build of reims-vgpu or an older Rootstock, what in its settings its guest does not work
/// with, then what starting it warns of.
pub fn problems(vm: &Vm, host: Host) -> Vec<String> {
    let graphics = vm.config.graphics();
    crate::create::old_kernel_note(vm.name(), host, graphics, host_kernel())
        .into_iter()
        .chain(crate::suspend::old_build(vm).or_else(|| crate::engine::old_monitor(vm, host)))
        .chain(vm.config.incompatibilities())
        .chain(warnings(vm, host))
        .chain(crate::usb::problems(vm))
        .chain(crate::webcam::problems(vm, host))
        .chain(crate::disks::problems(vm))
        .collect()
}

/// Warnings about the host, or the guest's last boot, for a start that would still work, which a
/// start prints before it runs QEMU, the interface shows in the VM's view and a report lists
/// (`reims-ctl report` prints the AES one in the terminal too):
/// that this host gives VMs no AES instructions ([`aes_note`]), why TCG runs it where its QEMU
/// lists an accelerator that could ([`crate::engine::note`]), the sound's, what of the host's
/// Wi-Fi and Bluetooth a VM with wireless on does without ([`crate::wireless::left_out`]), and the
/// rest, which are about the library, which a VM on VMware SVGA does not run.
pub fn warnings(vm: &Vm, host: Host) -> Vec<String> {
    let mut w = warnings_on(vm, host, crate::host::host_aes());
    w.extend(crate::wireless::left_out(vm, host));
    w.extend(crate::bridge::notes(vm, host));
    w
}

/// What an x86-64 VM is told where this host gives VMs no AES instructions ([`aes_note`]):
/// three sentences on one line, as the warnings list them.
pub const AES_NOTE: &str = "This host's CPU does not give VMs its AES instructions (AES-NI). \
                            macOS in the VM then does its encryption in software, so web pages \
                            and disk encryption use more CPU. To fix it, turn on AES or AES-NI \
                            in this host's firmware (BIOS/UEFI) settings; if this host is itself \
                            a VM, turn it on in the machine it runs on.";

/// [`AES_NOTE`] for an x86-64 VM on a host that gives VMs no AES instructions, as `aes` says
/// ([`crate::host::host_aes`]): the guest then does its encryption in software. A notice, which
/// never keeps the VM from starting. None where the host gives them, where that can't be told,
/// and for an arm64 VM; and on a host that is not x86-64, a Mac or an arm64 Linux host, where it
/// doesn't apply and `aes` is None.
pub fn aes_note(vm: &Vm, aes: Option<bool>) -> Option<String> {
    let x86 = vm.config.profile == Profile::Q35X86_64;
    (x86 && aes == Some(false)).then(|| AES_NOTE.to_string())
}

/// [`warnings`], where whether this host gives VMs its CPU's AES instructions is `aes`.
fn warnings_on(vm: &Vm, host: Host, aes: Option<bool>) -> Vec<String> {
    let mut w = Vec::new();
    w.extend(aes_note(vm, aes));
    w.extend(crate::engine::note(vm, host));
    w.extend(counter_warning(vm));
    let engine = crate::engine::installed_for(vm, host).name;
    if crate::qemu::has_sound(vm, host, engine.as_deref())
        && let Ok(qemu) = crate::install::qemu_binary(vm.config.profile)
    {
        let backends = crate::install::audio_backends(&qemu);
        let backend = match &vm.config.audio.backend {
            Some(b) => b.clone(),
            None => {
                let b = default_audio_backend(vm, &backends);
                w.extend(crate::qemu::silent_note(&b, &backends));
                b
            }
        };
        w.extend(crate::qemu::refused_note(&run_log(&vm.qemu_log())));
        w.extend(crate::qemu::sound_note(
            &backend,
            crate::os::sound_devices(),
        ));
        w.extend(crate::qemu::stream_notes(&backend, &vm.config.audio));
        // A pinned microphone or speaker the host no longer has: say the start can't honour it
        // (the microphone records silence, the speaker uses the default). Only where a stream is
        // pinned, so the host's devices are listed only when it matters.
        if vm.config.audio.input.pinned().is_some() || vm.config.audio.output.pinned().is_some() {
            let pinnable = crate::os::pinnable_devices(&backend);
            for (which, s) in [
                ("microphone", &vm.config.audio.input),
                ("speaker", &vm.config.audio.output),
            ] {
                w.extend(crate::qemu::absent_pin_note(which, &backend, s, &pinnable));
            }
        }
    }
    let graphics = vm.config.graphics();
    if !graphics.library() {
        return w;
    }
    if graphics == Graphics::ReimsVgpu {
        w.extend(crate::opencore::missing_guest_kexts(vm));
        w.extend(guest_drivers_warning(vm));
    }
    if host.os == Os::Linux
        && let Some(problem) = udmabuf_problem()
    {
        w.push(problem);
    }
    w
}

/// How the library's lines start that say the guest's graphics drivers are of another build than
/// the host, so its desktop runs without Metal (docs/api.md, "The guest drivers' lines"): its
/// graphics driver left the device; its Metal bundle was not used; it was used again on a later
/// boot.
const DRIVERS_LEFT: &str = "reims-vgpu: guest drivers left: ";
const BUNDLE_NOT_USED: &str = "reims-vgpu: guest bundle not used: ";
const BUNDLE_USED: &str = "reims-vgpu: guest bundle used: ";

/// How the library's lines start that say whether the guest's graphics driver set macOS's clock as
/// the VM came back from a suspend or a stop, or the host from its sleep (docs/api.md, "The guest
/// drivers' lines").
const CLOCK_SET: &str = "reims-vgpu: guest clock set: ";
const CLOCK_NOT_SET: &str = "reims-vgpu: guest clock not set: ";

/// How long a start that brought a VM back waits for one of those lines. The guest answers within
/// milliseconds of running on, one whose CPU is emulated in more of them; one whose macOS had not
/// loaded the driver yet doesn't.
const CLOCK_WAIT: Duration = Duration::from_secs(3);

/// How the library's line starts that a display's window draws no more, its GPU lost, while the VM
/// runs on (docs/api.md, "The window's lines").
const WINDOW_STOPPED: &str = "reims-vgpu: window stopped: ";

/// How the library's line starts that Windows or another program moved a display's window off every
/// screen, where it is drawn and nobody sees it (docs/api.md, "The window's lines").
const WINDOW_OFF_SCREEN: &str = "reims-vgpu: window off screen: ";

/// What to tell of the VM `name` whose window was moved off every screen ([`WINDOW_OFF_SCREEN`]).
/// It names the one program known to do it: WSM 0.3.0 moves each window of every process named
/// `qemu-system-x86_64.exe` to -32000,-32000, every 400 ms (read from its source, 2027-01-02).
pub fn off_screen_advice(name: &str) -> String {
    format!(
        "Another program, or Windows, moved {name}'s window off the screen. WSM (Windows Subsystem \
         for macOS) does that to every VM's window while it runs. If you have it, quit it with its \
         background service, wsmd.exe, then shut {name} down and start it again."
    )
}

/// What the library's line says where the GPU's device was lost, with a window or without one: the
/// VM runs on, and nothing it draws is done (docs/api.md, "The window's lines").
const GPU_LOST: &str = "every command buffer fails from here on";

/// How the library's line starts that the Wayland compositor ended under the VM's windows, while
/// the VM runs on without them.
const DESKTOP_ENDED: &str = "reims-vgpu: no window: the desktop this VM's window was on has ended";

/// How the library's warning starts that the GPU the VM asks for was not found (docs/api.md, "The
/// GPU's line"), and what stands between that GPU's IDs or address and the one the VM runs on.
const NOT_ASKED_FOR: &str = "not the GPU asked for: ";
const RUNS_ON: &str = " was not found, so the VM runs on ";

/// How the library's warning starts that the VM is drawn on the CPU, no GPU it can use being there
/// (docs/api.md, "The GPU's line"), and what follows it, before the CPU implementation's name.
const DRAWS_ON_CPU: &str = "drawing on the CPU, which is very slow: ";
const CPU_RUNS_ON: &str = "the VM runs on ";

/// How the library's line starts that names the GPU it picked, before that GPU's number (docs/api.md,
/// "The GPU's line"), and what its reason holds where a variable named the GPU, as the settings of
/// a VM whose GPU is picked do.
const GPU_IS: &str = "the library's GPU is Vulkan device ";
const NAMED: &str = " names it (";

/// How the library's warning starts that the host's graphics driver was updated under the VM, so its
/// compile helper finds another than QEMU's (docs/api.md, "The GPU's line").
const DRIVER_UPDATED: &str = "the graphics driver on this computer seems ";

/// What the library's guest drivers' lines in QEMU's log say of a run, whether a window of its
/// stopped, whether the host's graphics driver was updated under it, and whether it runs on another GPU than it asks for, or on none ([`guest_drivers_in`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GuestDrivers {
    /// The guest's graphics driver left the device: its kexts are of another build.
    pub left: bool,
    /// The library's words where its last bundle line said the guest's bundle was not used.
    pub bundle: Option<String>,
    /// A display's window draws no more, or went with its desktop, and the VM runs on.
    pub window_stopped: bool,
    /// A display's window was moved off every screen, and is drawn there.
    pub window_off_screen: bool,
    /// The GPU's device was lost, and the VM runs on.
    pub gpu_lost: bool,
    /// The GPU asked for, by its IDs or address, that was not found, and the one the VM runs on.
    pub other_gpu: Option<(String, String)>,
    /// The CPU implementation the VM is drawn by.
    pub on_cpu: Option<String>,
    /// The GPU the library picked by itself.
    pub picked: Option<String>,
    /// The host's graphics driver was updated while the VM ran, and its heavy GPU work fails.
    pub driver_updated: bool,
    /// Whether the guest's clock was set the last time the VM came back, where it did.
    pub clock: Option<bool>,
}

/// The line a start writes before QEMU's own.
const RUN: &str = "----";

/// Sets what a line says, from what follows its mark.
type Set = fn(&mut GuestDrivers, &str);

/// What marks a line in QEMU's log, and what [`GuestDrivers`] takes from the rest of that line. A
/// line that holds several is the first's here. [`LogRead::scan`] searches the log for these and
/// for [`RUN`], and [`GuestDrivers::take`] knows no others, so none is read that is not searched
/// for.
const MARKS: [(&str, Set); 13] = [
    (DRIVERS_LEFT, |d, _| d.left = true),
    (WINDOW_STOPPED, |d, _| d.window_stopped = true),
    (WINDOW_OFF_SCREEN, |d, _| d.window_off_screen = true),
    (DESKTOP_ENDED, |d, _| d.window_stopped = true),
    (GPU_LOST, |d, _| d.gpu_lost = true),
    (DRIVER_UPDATED, |d, _| d.driver_updated = true),
    (NOT_ASKED_FOR, |d, said| {
        let gpus = said.split_once(RUNS_ON);
        d.other_gpu = gpus.map(|(asked, on)| (asked.into(), on.into()));
    }),
    (DRAWS_ON_CPU, |d, said| {
        d.on_cpu = said.strip_prefix(CPU_RUNS_ON).map(Into::into);
    }),
    (GPU_IS, |d, said| {
        let gpu = said.split_once(", ").and_then(|(_, g)| g.split_once(": "));
        let gpu = gpu.filter(|(_, why)| !why.contains(NAMED));
        d.picked = gpu.map(|(name, _)| name.into());
    }),
    (BUNDLE_NOT_USED, |d, said| d.bundle = Some(said.into())),
    (BUNDLE_USED, |d, _| d.bundle = None),
    (CLOCK_SET, |d, _| d.clock = Some(true)),
    (CLOCK_NOT_SET, |d, _| d.clock = Some(false)),
];

impl GuestDrivers {
    /// Takes one line of QEMU's log: a start's [`RUN`] begins a new run.
    fn take(&mut self, line: &str) {
        if line.trim() == RUN {
            *self = GuestDrivers::default();
            return;
        }
        for (mark, set) in MARKS {
            if let Some((_, said)) = line.split_once(mark) {
                return set(self, said.trim_end());
            }
        }
    }
}

/// What a read of a QEMU log has found so far ([`guest_drivers_in`]).
struct LogRead {
    /// The log's first line, which names its start's time: another means the log was rotated.
    head: Vec<u8>,
    /// How far it has been read: to the end of its last whole line.
    at: u64,
    said: GuestDrivers,
}

impl LogRead {
    /// Reads on in `log`, which starts at `self.at`, to the end of its last whole line. Only a
    /// line with a mark is decoded: a log grows long of the others.
    fn scan(&mut self, mut log: impl BufRead) {
        static SEARCH: LazyLock<AhoCorasick> = LazyLock::new(|| {
            let marks = MARKS.iter().map(|(mark, _)| *mark);
            AhoCorasick::new(marks.chain([RUN])).expect("a dozen short marks")
        });
        let mut line = Vec::new();
        while log.read_until(b'\n', &mut line).is_ok() && line.ends_with(b"\n") {
            self.at += line.len() as u64;
            if SEARCH.is_match(&line) {
                self.said.take(&String::from_utf8_lossy(&line));
            }
            line.clear();
        }
    }
}

static LOG_READS: std::sync::Mutex<std::collections::BTreeMap<std::path::PathBuf, LogRead>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// What the library's guest drivers' lines in the QEMU log at `path` say since its start's `----`,
/// read whole once and then from where the last read ended, as QEMU writes on: the lines come early
/// in a boot, and the log may grow long after them. A log rotated since (another first line, or
/// shorter) is read again from its start.
fn guest_drivers_in(path: &Path) -> GuestDrivers {
    let Ok(mut f) = std::fs::File::open(path) else {
        return GuestDrivers::default();
    };
    let mut head = vec![0u8; 256];
    let n = f.read(&mut head).unwrap_or(0);
    head.truncate(head[..n].iter().position(|&b| b == b'\n').unwrap_or(n));
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut reads = LOG_READS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let read = reads.entry(path.to_path_buf()).or_insert_with(|| LogRead {
        head: head.clone(),
        at: 0,
        said: GuestDrivers::default(),
    });
    if read.head != head || read.at > len {
        *read = LogRead {
            head,
            at: 0,
            said: GuestDrivers::default(),
        };
    }
    if read.at < len && f.seek(SeekFrom::Start(read.at)).is_ok() {
        let rest = f.take(len - read.at);
        read.scan(BufReader::with_capacity(64 * 1024, rest));
    }
    read.said.clone()
}

/// The GPU `vm` asks for that was not found as it started, by its name where its settings pick it,
/// and the one it runs on instead: none where it runs on its own, or does not run.
pub fn other_gpu(vm: &Vm) -> Option<(String, String)> {
    pid(vm)?;
    let (asked, on) = guest_drivers_in(&vm.qemu_log()).other_gpu?;
    Some((gpu_named(&vm.config.gpu, asked), on))
}

/// The name of the GPU `asked` for by its IDs or address, where it is the one the settings `gpu`
/// pick, else `asked`.
fn gpu_named(gpu: &crate::vm::Gpu, asked: String) -> String {
    let ids = gpu.select.as_deref().map(str::to_ascii_lowercase);
    let address = gpu.dri_prime().ok().flatten();
    let picked = [ids, address].into_iter().flatten().any(|p| p == asked);
    gpu.name.clone().filter(|_| picked).unwrap_or(asked)
}

/// What to tell of the VM `name` that runs `on` another GPU than `asked` ([`other_gpu`]).
pub fn other_gpu_warning(name: &str, (asked, on): &(String, String)) -> String {
    format!(
        "{name}'s GPU, {asked}, was not found, so it runs on {on}. To use {asked}, stop {name}, make \
         the GPU available and start {name} again; to pick another, use reims-ctl set {name} --gpu \
         (reims-ctl gpus lists them)."
    )
}

/// The CPU implementation `vm` is drawn by, as no GPU could be used as it started: none where it
/// runs on a GPU, where its settings pick that implementation, or where it does not run.
pub fn on_cpu(vm: &Vm) -> Option<String> {
    pid(vm)?;
    let on = guest_drivers_in(&vm.qemu_log()).on_cpu?;
    (vm.config.gpu.name.as_ref() != Some(&on)).then_some(on)
}

/// The GPU the library picked by itself for `vm`, and whether `vm` runs on it now, or did at its last
/// start. None where its log names none: it never started, its GPU was picked in its settings then,
/// or the library was an older one or logged less.
pub fn picked_gpu(vm: &Vm) -> Option<(String, bool)> {
    let gpu = guest_drivers_in(&vm.qemu_log()).picked?;
    Some((gpu, pid(vm).is_some()))
}

/// What to tell of an arm64 VM whose counter is faster than a Mac's, and whose macOS Ambrosia could
/// not have count at 24 MHz at its last boot (docs/qemu.md, "arm64 guests: the clock"): a macOS
/// newer than Ambrosia knows, whose kernel is built another way, which then starts with the counter
/// as it is.
pub fn counter_warning(vm: &Vm) -> Option<String> {
    if vm.config.profile != Profile::VmappleArm64 {
        return None;
    }
    let log = crate::logs::read_tail(&vm.serial_log(), 1 << 20).ok()?;
    let mhz = unscaled_counter(&String::from_utf8_lossy(&log))? / 1_000_000;
    Some(format!(
        "macOS can be slow in {}, and its apps can't play sound: this computer's processor counts \
         time at {mhz} MHz, and this version of reims-vgpu can't have this version of macOS count \
         at the 24 MHz of a Mac. A newer reims-vgpu may be able to.",
        vm.name()
    ))
}

/// The rate in Hz of the counter that Ambrosia's last word on it in `log`, a VM's serial log, says
/// the kernel can't be made to scale.
fn unscaled_counter(log: &str) -> Option<u64> {
    let said = log
        .lines()
        .filter_map(|l| l.split_once("ambrosia: the counter runs at ").map(|x| x.1))
        .next_back()?;
    let hz = said.split(' ').next()?.parse().ok()?;
    said.contains("can't be made to count").then_some(hz)
}

/// What to tell of the VM `name` that is drawn on the CPU, by `cpu` ([`on_cpu`]).
pub fn on_cpu_warning(name: &str, cpu: &str) -> String {
    format!(
        "{name} is drawn on the CPU, by {cpu}, which is very slow, as it found no GPU it can use. \
         reims-ctl doctor says why; once that is put right, stop {name} and start it again."
    )
}

/// What to tell of a VM on reims-vgpu's own device whose QEMU log says its guest's graphics
/// drivers are of another build, or that its window stopped ([`guest_drivers_in`]): of the run
/// going on, or, for the drivers, of the last one.
pub fn guest_drivers_warning(vm: &Vm) -> Vec<String> {
    let mut said = guest_drivers_in(&vm.qemu_log());
    // Nothing to warn of.
    said.picked = None;
    said.clock = said.clock.filter(|set| !set);
    if said == GuestDrivers::default() {
        return Vec::new();
    }
    let running = pid(vm).is_some();
    let mut w = guest_drivers_advice(
        vm.name(),
        &said,
        running,
        running || crate::opencore::guest_kexts_differ(vm),
    );
    w.extend(other_gpu(vm).map(|gpus| other_gpu_warning(vm.name(), &gpus)));
    w.extend(on_cpu(vm).map(|cpu| on_cpu_warning(vm.name(), &cpu)));
    w
}

/// What to tell of a VM that came back, or whose host slept, with its macOS clock left behind.
fn clock_behind(name: &str) -> String {
    format!(
        "{name}'s clock may be behind by the time it stood still, as this version of macOS gives \
         reims-vgpu's driver no way to set it. To put it right, restart macOS in it."
    )
}

/// What to tell where `said` is what the library said of `name`'s current run (`running`) or its
/// last: its kexts of another build, where its OpenCore image still holds them (`kexts_old`, as
/// it does until reims-ctl makes it again), and how to give it this reims-ctl's; or its Metal
/// bundle not used, and what lets RgfxGate replace it. And a GPU lost, or a window that stopped or
/// was moved off every screen, while the VM runs on, with what brings its picture back.
fn guest_drivers_advice(
    name: &str,
    said: &GuestDrivers,
    running: bool,
    kexts_old: bool,
) -> Vec<String> {
    let mut w = Vec::new();
    if said.gpu_lost && running {
        w.push(format!(
            "The GPU has stopped working for {name}, so its picture stands still while macOS runs \
             on. To get the picture back, run reims-ctl stop {name}, then start it again."
        ));
    } else if said.window_stopped && running {
        w.push(format!(
            "{name}'s window no longer shows macOS, which runs on. To get the picture back, run \
             reims-ctl stop {name}, then start it again."
        ));
    } else if said.window_off_screen && running {
        w.push(off_screen_advice(name));
    }
    if said.driver_updated && running {
        w.push(format!(
            "The graphics driver on this computer seems to have been updated while {name} ran, so \
             heavy GPU work in its apps fails. Shut {name} down and start it again."
        ));
    }
    if said.clock == Some(false) && running {
        w.push(clock_behind(name));
    }
    if said.left && kexts_old {
        let (ran, stop) = if running {
            ("macOS runs reims-vgpu's drivers", "stop it, then ")
        } else {
            ("last boot ran reims-vgpu's macOS drivers", "")
        };
        let drew = if running { "draws" } else { "drew" };
        w.push(format!(
            "{name}'s {ran} of another build than this reims-ctl's, so macOS {drew} its desktop in \
             software, without Metal. To give it this reims-ctl's, {stop}press U in reims-ctl or \
             run reims-ctl update-opencore {name}."
        ));
    }
    if let Some(words) = &said.bundle {
        let boot = if running { "macOS" } else { "last boot" };
        let fix = if words.contains("older than the graphics driver") {
            format!(
                "To give it this reims-ctl's drivers, {}press U in reims-ctl or run reims-ctl \
                 update-opencore {name}.",
                if running { "stop it, then " } else { "" }
            )
        } else {
            let room = if words.contains("ENOSPC") {
                "Free some space on macOS's disk, then "
            } else {
                ""
            };
            let again = if running {
                "restart macOS in it"
            } else {
                "start it"
            };
            if room.is_empty() {
                format!("To let RgfxGate replace the bundle, {again}.")
            } else {
                format!("{room}{again}, to let RgfxGate replace the bundle.")
            }
        };
        w.push(format!("{name}'s {boot}: {words}. {fix}"));
    }
    w
}

/// Keeps the last five of a log: `x.log` becomes `x.1.log`, and so on; and the first of all,
/// `x.first.log`, as a later start would else take what the VM's first boot said: people report a
/// boot that went wrong after they have tried again.
#[expect(clippy::disallowed_methods, reason = "logs, at each start")]
fn rotate(path: &Path) {
    let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
    let dir = path.parent().unwrap();
    let nth = |n: u32| dir.join(format!("{stem}.{n}.log"));
    let first = dir.join(format!("{stem}.first.log"));
    if !first.exists() {
        let _ = std::fs::rename(nth(4), &first);
    }
    let _ = std::fs::remove_file(nth(4));
    for n in (1..4).rev() {
        let _ = std::fs::rename(nth(n), nth(n + 1));
    }
    let _ = std::fs::rename(path, nth(1));
}

/// The audio backend for `vm` where it names none, decided now from what answers on the host
/// ([`crate::install::default_audio_backend`]), among `backends`, its QEMU's; `none` where it names
/// one or has audio off, which nothing then reads ([`Ctx::audio_backend`]), so that no sound
/// server is connected to, or started, for a VM that takes none.
fn default_audio_backend(vm: &Vm, backends: &[String]) -> String {
    if vm.config.audio.enabled && vm.config.audio.backend.is_none() {
        crate::install::default_audio_backend(backends, &crate::os::SoundHost::current())
    } else {
        "none".into()
    }
}

/// Where a stream is pinned, list the devices of the backend the VM will actually use.
/// Asking the host for a default again could find a different sound server.
fn backend_for_pins<'a>(audio: &'a crate::vm::Audio, default: &'a str) -> Option<&'a str> {
    let pinned = audio.input.pinned().is_some() || audio.output.pinned().is_some();
    let backend = audio.backend.as_deref().unwrap_or(default);
    (audio.enabled && pinned && qemu::backend_pins(backend)).then_some(backend)
}

/// Refuses the audio backend `vm` names where its QEMU, which has `backends`, has none of that name;
/// no `backends` where that can't be told.
pub fn refuse_no_backend(vm: &Vm, backends: &[String]) -> Result<()> {
    match &vm.config.audio.backend {
        Some(b) if !backends.is_empty() && !backends.contains(b) => bail!(
            "this QEMU has no {b} audio backend; it has {}",
            backends.join(", ")
        ),
        _ => Ok(()),
    }
}

/// What finds the Vulkan driver of a VM's GPU: [`crate::gpu::driver_at_start`].
type AskDriver = dyn Fn(&Vm, Host) -> Option<PathBuf> + Send + Sync;

/// The Vulkan driver of a VM's GPU ([`AskDriver`]), asked for at a start's first moment on a
/// thread of its own: a driver can take longer to answer than the rest of the start takes to be
/// ready for QEMU. A start refused meanwhile does not wait for the answer.
struct AskedDriver {
    /// The VM it was asked for: its settings then.
    vm: Vm,
    host: Host,
    ask: Arc<AskDriver>,
    answer: std::thread::JoinHandle<Option<PathBuf>>,
}

impl AskedDriver {
    /// Asks for `vm`'s, as it starts with `extras`.
    fn new(vm: &Vm, host: Host, extras: &StartExtras) -> Self {
        Self::by(vm, host, extras, Arc::new(crate::gpu::driver_at_start))
    }

    /// [`AskedDriver::new`], by `ask`.
    fn by(vm: &Vm, host: Host, extras: &StartExtras, ask: Arc<AskDriver>) -> Self {
        let mut vm = vm.clone();
        extras.apply(&mut vm.config);
        let (asked, by) = (vm.clone(), Arc::clone(&ask));
        Self {
            vm,
            host,
            ask,
            answer: std::thread::spawn(move || by(&asked, host)),
        }
    }

    /// The answer for `vm`, the VM as it starts: asked again where its GPU's settings changed since
    /// ([`refind_gpu`]).
    fn answer(self, vm: &Vm) -> Option<PathBuf> {
        if vm.config.gpu != self.vm.config.gpu {
            return (self.ask)(vm, self.host);
        }
        self.answer.join().unwrap_or_default()
    }
}

/// What the QEMU command of `vm` is for.
#[derive(Clone, Copy, PartialEq)]
enum Purpose {
    /// A boot.
    Boot,
    /// A suspended VM's way back, on the arguments it ran on: what a boot alone reads, an arm64 VM's
    /// [`Vm::ambrosia_config`], is not looked at, so nothing wrong with it keeps the state from
    /// coming back.
    WayBack,
}

/// What QEMU's command, `to` boot or bring back `vm`, reads of the host, with its GPU's driver as
/// `asked` answers.
fn context(vm: &Vm, host: Host, to: Purpose, asked: AskedDriver) -> Result<Ctx> {
    let ctx = context_but_gpu(vm, host, to)?;
    Ok(Ctx {
        webcam: crate::webcam::take(vm, host),
        gpu_driver: asked.answer(vm),
        without_nvidia: crate::gpu::without_nvidia(vm, host),
        ..ctx
    })
}

/// [`context`] with every GPU driver loaded ([`Ctx::gpu_driver`], [`Ctx::without_nvidia`]).
fn context_but_gpu(vm: &Vm, host: Host, to: Purpose) -> Result<Ctx> {
    let qemu = crate::install::qemu_binary(vm.config.profile)?;
    let backends = crate::install::audio_backends(&qemu);
    if vm.config.audio.enabled {
        refuse_no_backend(vm, &backends)?;
    }
    let vmware = vm.config.graphics() == Graphics::VmwareSvga;
    if vmware && crate::host::has_screen(&vm.config.extra_env) {
        let displays = crate::install::display_backends(&qemu);
        if !displays.is_empty() && !displays.iter().any(|d| d == "gtk") {
            bail!(
                "this QEMU has no window of its own, which VMware SVGA shows the display in: {}, \
                 which gives you one with GTK",
                crate::install::run_install_again()
            );
        }
    }
    // QEMU's configure leaves usb-host out where it finds no libusb, as an install before
    // scripts/install-ctl.sh named it did.
    let webcam =
        !vm.config.webcam.is_off() && crate::webcam::available(vm.config.profile, host).is_ok();
    if (!vm.config.usb.is_empty() || webcam)
        && crate::install::has_device(&qemu, "usb-host") == Some(false)
    {
        bail!(
            "this QEMU has no usb-host, which passes USB devices through: {}, which gives you \
             one with it",
            crate::install::run_install_again()
        );
    }
    let accel = vm.config.profile.accel(host);
    let wireless = crate::wireless::given(vm, host);
    let bundle = match vm.config.profile {
        Profile::VmappleArm64 if to == Purpose::Boot => {
            let drivers = WifiDrivers::of(vm.config.wireless, wireless.airdrop);
            crate::prebuilt::ambrosia_bundle(vm, accel, drivers)?
        }
        _ => PathBuf::new(),
    };
    let rom = graphics_rom(vm)?;
    Ok(context_of(vm, host, qemu, &backends, wireless, bundle, rom))
}

/// [`context_but_gpu`] of a VM on `qemu`, built with the audio `backends`, that is given `wireless`
/// of the host's, with its arm64 `bundle`, empty for an x86-64 VM and a [`Purpose::WayBack`], and its
/// option `rom`.
fn context_of(
    vm: &Vm,
    host: Host,
    qemu: PathBuf,
    backends: &[String],
    wireless: crate::wireless::Given,
    bundle: PathBuf,
    rom: PathBuf,
) -> Ctx {
    // Asked beside the other questions to QEMU, which take longer, so that it makes no start wait.
    let starts = {
        let (vm, qemu) = (vm.clone(), qemu.clone());
        std::thread::spawn(move || starts(&vm, &qemu))
    };
    let engine = {
        let (vm, qemu) = (vm.clone(), qemu.clone());
        std::thread::spawn(move || {
            let engine = crate::engine::for_vm(&vm, host, &qemu).name;
            let holds = tablet_holds(vm.config.profile, host, engine.as_deref(), &qemu);
            let store = (engine.as_ref()).and_then(|e| crate::engine::store(&vm, host, e, &qemu));
            (engine, store, holds)
        })
    };
    let (smbios_error_correction, smbios_memory_slots) = smbios_of_the_model(vm, &qemu);
    let (engine, engine_store, tablet_holds) = engine.join().unwrap_or_default();
    let audio_backend = default_audio_backend(vm, backends);
    Ctx {
        host,
        host_cpus: crate::create::host_cpus(),
        host_cores: crate::create::host_cores(),
        sound: crate::os::sound_devices(),
        pinnable: backend_for_pins(&vm.config.audio, &audio_backend)
            .map(crate::os::pinnable_devices)
            .unwrap_or_default(),
        audio_backend,
        nested_vmx: crate::host::kvm_nested_vmx(),
        whpx_nested_virt_off: whpx_nested_virt_off(vm, host, &qemu),
        model_without_avx2: crate::host::host_model_without_avx2(),
        avx512_xstate: avx512_xstate(vm, host, &qemu),
        cpu_extra_features: cpu_extra_features(vm),
        smbios_memory_type: smbios_memory_type(vm, &qemu),
        smbios_error_correction,
        smbios_memory_slots,
        engine,
        engine_store,
        tablet_holds,
        cpu_brand: crate::host::cpu_brand(),
        keyboard: keyboard(&qemu),
        screen: crate::host::has_screen(&vm.config.extra_env),
        headless: false,
        graphics_rom: rom,
        gpu_driver: None,
        without_nvidia: false,
        arm64: (vm.config.profile == Profile::VmappleArm64).then(|| qemu::Arm64Boot {
            ambrosia: crate::ambrosia::path(),
            bundle,
            fast_counter: crate::host::fast_counter(
                vm.config.profile.accel(host),
                crate::host::counter_hz(),
            ),
        }),
        disk_qcow2_version: crate::vm::qcow2_version(&vm.disk()),
        disk_counts_lazily: crate::snapshot::counts_lazily(&vm.disk()),
        bluetooth_address: crate::wireless::address_file(vm, wireless.bluetooth, &qemu),
        webcam: crate::webcam::given(vm, host),
        bridge: crate::bridge::named(),
        bluetooth_sets: wireless.bluetooth && crate::bluetooth_advertising::told(vm),
        wireless,
        starts: starts.join().unwrap_or_default(),
        qemu,
    }
}

/// The file `disk.starts` in `vm`'s directory, where `qemu` keeps what the guest read of its
/// system disk in the minute after a start's first read (`read-ahead`). At the next start it reads
/// that into the host's page cache ahead of the guest, which so waits less for a disk the host has
/// none of in memory. None for a disk on SATA and with a QEMU that can't. The file is a hint that
/// QEMU makes, checks and replaces by itself: one that is lost or another disk's costs a start
/// nothing but the gain.
pub(crate) fn starts(vm: &Vm, qemu: &Path) -> Option<PathBuf> {
    let device = match (&vm.config.q35, vm.config.profile) {
        (_, Profile::VmappleArm64) => "vmapple-virtio-blk-pci",
        (Some(q), _) => match q.controller() {
            DiskController::Nvme => "nvme",
            DiskController::Virtio => "virtio-blk-pci",
            DiskController::Ahci => return None,
        },
        (None, _) => return None,
    };
    (crate::install::device_has_property(qemu, device, "read-ahead") == Some(true))
        .then(|| vm.dir.join("disk.starts"))
}

/// Whether `vm` has an installer attached.
fn has_installer(vm: &Vm) -> bool {
    (vm.config.q35.as_ref()).is_some_and(|q| q.installer.is_some())
}

/// What a start tells of an installer left attached to a VM whose disk holds macOS.
fn left_installer(vm: &Vm) -> Option<String> {
    let macos = has_installer(vm)
        && crate::macos::on_disk(&vm.disk(), vm.config.disk_format).is_ok_and(|m| !m.is_empty());
    macos.then(|| {
        let name = vm.name();
        format!(
            "{name} holds macOS, and its installer is still attached: once the install is done, \
             reims-ctl eject {name} takes it out at the next start"
        )
    })
}

/// Whether the tablet of a VM of `profile`, run by QEMU's own accelerator `engine` or by none, holds
/// moves of the pointer: where the VM's CPU is emulated ([`crate::engine::emulated`]) and `qemu`'s
/// tablet has the property. One without it, an older QEMU or one of the user's, would end at its
/// start on the setting, so it runs as it always did.
fn tablet_holds(profile: Profile, host: Host, engine: Option<&str>, qemu: &Path) -> bool {
    crate::engine::emulated(profile, host, engine)
        && crate::install::device_has_property(qemu, qemu::TABLET, qemu::TABLET_HOLD) == Some(true)
}

/// The kind the VM's keyboard says it is, the host's ([`crate::keyboard::host`]), where `qemu`'s
/// `usb-kbd` has a `layout`: a QEMU without it warns of the setting at its start.
fn keyboard(qemu: &Path) -> Option<crate::keyboard::Kind> {
    (crate::install::device_has_property(qemu, "usb-kbd", "layout") == Some(true))
        .then(crate::keyboard::host)
}

/// Whether an x86-64 VM on WHPX asks for a partition without nested virtualization
/// (`-accel whpx,nested-virt=off`): where `qemu`'s `whpx-accel` has the property
/// ([`crate::install::object_has_property`]), which an older QEMU, ending at its start on it, has
/// not.
fn whpx_nested_virt_off(vm: &Vm, host: Host, qemu: &Path) -> bool {
    vm.config.profile == Profile::Q35X86_64
        && vm.config.profile.accel(host) == "whpx"
        && crate::install::object_has_property(qemu, "whpx-accel", "nested-virt") == Some(true)
}

/// Whether an x86-64 VM's CPU lists the AVX-512 state components in CPUID leaf 0xD
/// ([`qemu::avx512_xstate`]), from this host's facts, the VM's OpenCore image and `qemu`.
fn avx512_xstate(vm: &Vm, host: Host, qemu: &Path) -> bool {
    avx512_xstate_with(vm, host, qemu, || crate::opencore::holds_guest_kexts(vm))
}

/// [`avx512_xstate`], where whether the VM's OpenCore image holds the guest's kexts this
/// reims-ctl carries is `kexts_held`'s answer.
fn avx512_xstate_with(vm: &Vm, host: Host, qemu: &Path, kexts_held: impl FnOnce() -> bool) -> bool {
    vm.config.profile == Profile::Q35X86_64
        && qemu::avx512_xstate(
            matches!(vm.config.profile.accel(host), "kvm" | "whpx"),
            crate::host::avx512_xstate_offsets(),
            kexts_held,
            || crate::install::cpu_has_property(qemu, "x-avx512-xstate") == Some(true),
        )
}

/// The host's cryptographic CPU features ([`crate::host::host_crypto_features`]) for an x86-64 VM,
/// none for an arm64 one; `qemu::q35` passes them only to a VM on the default model.
fn cpu_extra_features(vm: &Vm) -> Vec<&'static str> {
    if vm.config.profile == Profile::Q35X86_64 {
        crate::host::host_crypto_features()
    } else {
        Vec::new()
    }
}

/// Whether an x86-64 VM's memory devices get SMBIOS's Memory Type: where `qemu` takes the option
/// ([`crate::install::smbios_takes_memory_type`]). An arm64 VM's command has no `-smbios`.
fn smbios_memory_type(vm: &Vm, qemu: &Path) -> bool {
    vm.config.profile == Profile::Q35X86_64 && crate::install::smbios_takes_memory_type(qemu)
}

/// The SMBIOS Memory Error Correction and the memory slots an x86-64 VM's memory gets: those of
/// the Mac its OpenCore image presents ([`crate::reims_util::model_memory_error_correction`],
/// [`crate::reims_util::model_memory_slots`]), each where `qemu` takes its options
/// ([`crate::install::smbios_takes_error_correction`],
/// [`crate::install::smbios_takes_memory_slots`]). None for an arm64 VM, whose command has no
/// `-smbios`, and where the image cannot be read or presents a Mac whose RAM or slots reims-ctl
/// does not know: QEMU then keeps its own, multi-bit ECC and one DIMM.
fn smbios_of_the_model(vm: &Vm, qemu: &Path) -> (Option<u8>, Option<u16>) {
    let q35 = vm.config.q35.as_ref();
    let Some(q) = q35.filter(|_| vm.config.profile == Profile::Q35X86_64) else {
        return (None, None);
    };
    let correction = crate::install::smbios_takes_error_correction(qemu);
    let slots = crate::install::smbios_takes_memory_slots(qemu);
    if !correction && !slots {
        return (None, None);
    }
    let config = crate::opencore::Config::read(&vm.path(&q.opencore), q.opencore_format);
    let Ok(identity) = config.and_then(|c| c.identity()) else {
        return (None, None);
    };
    let model = &identity.model;
    let correction = correction.then(|| crate::reims_util::model_memory_error_correction(model));
    let slots = slots.then(|| crate::reims_util::model_memory_slots(model));
    (correction.flatten(), slots.flatten())
}

/// The option ROM of reims-vgpu's own device, written into the data directory for an x86-64 VM
/// on it ([`crate::prebuilt::graphics_rom`]); an empty path, which no command names, for another
/// VM. An arm64 VM's device has no option ROM: Ambrosia drives it with its module.
fn graphics_rom(vm: &Vm) -> Result<std::path::PathBuf> {
    if vm.config.profile == Profile::Q35X86_64 && vm.config.graphics() == Graphics::ReimsVgpu {
        crate::prebuilt::graphics_rom()
    } else {
        Ok(std::path::PathBuf::new())
    }
}

/// The header of Virtualization.framework's auxiliary storage, which a restore leaves at the
/// start of an arm64 VM's `aux.img`, and which QEMU's vmapple takes without.
const AUX_HEADER: usize = 16 << 10;

/// Makes an arm64 VM's `aux.img.trimmed`, its auxiliary storage as QEMU attaches it, from its
/// `aux.img` where it has none: the same bytes without [`AUX_HEADER`]. From its first start on,
/// the guest keeps its NVRAM in the trimmed copy, which is never made again.
pub fn trim_aux(vm: &Vm) -> Result<()> {
    let Some(a) = &vm.config.vmapple else {
        return Ok(());
    };
    let trimmed = vm.aux_trimmed();
    if trimmed.exists() {
        return Ok(());
    }
    let aux = vm.path(&a.aux);
    let bytes = std::fs::read(&aux).with_context(|| format!("read {}", aux.display()))?;
    if bytes.len() <= AUX_HEADER {
        bail!(
            "{} is not an auxiliary storage: it is {} bytes",
            aux.display(),
            bytes.len()
        );
    }
    crate::record::replace(&trimmed, &bytes[AUX_HEADER..])
        .with_context(|| format!("write {}", trimmed.display()))
}

/// Makes an arm64 VM's own kernel patches ([`Vm::ambrosia_config`]) again from its disk where the
/// file is gone and its macOS needs them, as one that reims-ctl restored does
/// ([`reims_restore::own_patches`]): without them that macOS panics before it mounts its disk, and
/// restarts without end behind a black screen. The disk itself says so, by who signed its
/// LocalPolicy, so a VM whose macOS never needed the file starts without it, and so does one whose
/// disk doesn't tell.
///
/// # Errors
///
/// The macOS needs them, and its disk doesn't give them.
fn own_patches(vm: &Vm, progress: &mut dyn FnMut(&str)) -> Result<()> {
    use reims_restore::own_patches as patches;
    let (file, disk) = (vm.ambrosia_config(), vm.disk());
    if vm.config.vmapple.is_none() || file.exists() {
        return Ok(());
    }
    let read = || crate::opencore::Disk::open(&disk, vm.config.disk_format).map(Arc::new);
    if !read().and_then(|d| patches::needed(d)).unwrap_or(false) {
        return Ok(());
    }
    let shown = file.display();
    let made = read().and_then(|d| patches::again(d)).with_context(|| {
        format!(
            "{shown} is missing, without which this macOS restarts without end, and it could not \
             be made again from the VM's disk: copy it back from where the VM was copied from, or \
             from a backup of the VM"
        )
    })?;
    crate::record::replace(&file, &made).with_context(|| format!("write {shown}"))?;
    progress(&format!(
        "made {shown} again from the VM's disk: it was missing, and this macOS does not start \
         without it"
    ));
    Ok(())
}

/// The invocation `start` would run, with QEMU's real path where it is installed, of the VM as the
/// start runs it ([`as_started`]), after its [`prepare`] has renewed the guest's kexts in its
/// OpenCore image ([`crate::opencore::holds_guest_kexts_once_prepared`]); with `headless`, as
/// `start --headless` runs it ([`Ctx::headless`]). Refused, as `start` is, where this reims-ctl was
/// updated since it started: the command would give the installed QEMU this build's option ROM
/// ([`crate::update::refuse_replaced`]).
///
/// The files of reims-ctl's own that the command names are made as a start makes them, so it runs
/// before a first start: the option ROM and an arm64 VM's configuration bundle ([`context`]),
/// and an arm64 VM's trimmed auxiliary storage where it has none ([`trim_aux`]). A VM whose
/// `aux.img` can't be trimmed still has its command, as one whose QEMU isn't installed does; its
/// start says why.
pub fn invocation_for_print(vm: &Vm, host: Host, headless: bool) -> Result<Invocation> {
    started_for_print(vm, host, headless).map(|(inv, _)| inv)
}

/// [`invocation_for_print`], with `vm` as the start runs it ([`as_started`]), which a script of
/// `reims-ctl command` is written from with the command ([`script_inputs`]). Its QEMU loads every
/// Vulkan driver, as a script has no second try of a start's ([`every_driver_after`]).
pub fn started_for_print(vm: &Vm, host: Host, headless: bool) -> Result<(Invocation, Vm)> {
    crate::update::refuse_replaced()?;
    let _ = trim_aux(vm);
    let started = as_started(vm, host, &|| {
        crate::gpu::probes_with(vm.config.gpu.driver_file.as_deref())
    });
    let vm = &started;
    let ctx = context_but_gpu(vm, host, Purpose::Boot).unwrap_or_else(|_| {
        let qemu = crate::install::qemu_binary_or_default(vm.config.profile);
        let accel = vm.config.profile.accel(host);
        let wireless = crate::wireless::given(vm, host);
        let bundle = match vm.config.profile {
            Profile::VmappleArm64 => {
                let drivers = WifiDrivers::of(vm.config.wireless, wireless.airdrop);
                crate::prebuilt::ambrosia_bundle_path(vm, accel, drivers)
            }
            Profile::Q35X86_64 => None,
        };
        let rom = graphics_rom(vm).unwrap_or_else(|_| crate::prebuilt::graphics_rom_path());
        context_of(
            vm,
            host,
            qemu,
            &[],
            wireless,
            bundle.unwrap_or_default(),
            rom,
        )
    });
    // With the guest's kexts its OpenCore image holds once the start's prepare has renewed it.
    let held = || crate::opencore::holds_guest_kexts_once_prepared(vm);
    let avx512_xstate = avx512_xstate_with(vm, host, &ctx.qemu, held);
    let ctx = Ctx {
        headless,
        avx512_xstate,
        ..ctx
    };
    let inv = qemu::invocation(vm, &ctx)?;
    Ok((inv, started))
}

/// `vm` as its start runs it, with what the start changes first, which only the start saves in
/// its settings: its system disk on NVMe where the start moves it there ([`Q35::moves_to_nvme`],
/// [`prepare`]), and its GPU's driver manifest where the host's `probes` find it now, where it
/// moved ([`refind_gpu`]). Where the start would end on its GPU, the manifest is the one its
/// settings name, and the start says why.
fn as_started(vm: &Vm, host: Host, probes: &dyn Fn() -> Vec<Vec<crate::gpu::GpuInfo>>) -> Vm {
    let mut started = vm.clone();
    if let Some(q) = started.config.q35.as_mut() {
        q.move_to_nvme();
    }
    if let Ok(Some(now)) = driver_now(&started, host, probes) {
        started.config.gpu.driver_file = Some(now);
    }
    started
}

/// The local time now in `fmt`, strftime(3)'s form.
pub fn now_stamp(fmt: &str) -> String {
    crate::os::now_stamp(fmt)
}

/// Another VM that runs on `vm`'s disk, which both use in place. QEMU on Linux would refuse the
/// second's start on its lock of the image; on macOS QEMU locks no image, and both would write
/// the disk. An error where that can't be told ([`other_using`]).
fn running_on_disk(vm: &Vm) -> Result<Option<String>> {
    let whether = format!("another VM runs on {}'s disk", vm.name());
    let disk = real(&vm.disk());
    other_using(Some(&vm.dir), &whether, |other| {
        real(&other.disk()) == disk && pid(other).is_some()
    })
}

/// Refuses a start of `vm` where another VM runs on its disk, or is suspended on its disk, its
/// OpenCore image or its firmware's variables, each of which QEMU opens for writing: a suspended
/// VM comes back only on its files as they were ([`crate::suspend`]).
fn refuse_shared_files(vm: &Vm) -> Result<()> {
    let (name, disk) = (vm.name(), crate::paths::tilde(&vm.disk()));
    if let Some(other) = running_on_disk(vm)? {
        bail!(
            "{other} is running on {name}'s disk, {disk}: stop it first. Two VMs on one disk \
             corrupt it"
        );
    }
    let whether = format!("another VM is suspended on {name}'s disk");
    let ours = real(&vm.disk());
    if let Some(other) = other_suspended(vm, &whether, |f| real(f) == ours)? {
        bail!(
            "{} is suspended on {name}'s disk, {disk}, and can't be brought back once it changes: \
             {}",
            other.name,
            other.ways
        );
    }
    refuse_suspended_image(vm)?;
    refuse_suspended_file(vm, "firmware's variables", |q| &q.firmware_vars)
}

/// Refuses what would write or replace `vm`'s OpenCore image where another VM, whose settings
/// name the same file, runs on it.
pub fn refuse_running_image(vm: &Vm) -> Result<()> {
    if let Some(other) = running_on_image(vm)? {
        bail!(
            "{other} is running on {}'s OpenCore image: stop it first",
            vm.name()
        );
    }
    Ok(())
}

/// Refuses what would write or replace `vm`'s OpenCore image where another VM is suspended on it.
pub fn refuse_suspended_image(vm: &Vm) -> Result<()> {
    refuse_suspended_file(vm, "OpenCore image", |q| &q.opencore)
}

/// Refuses what would write or replace `vm`'s `file`, which a refusal calls its `what`, where
/// another VM is suspended on it, which comes back only on the file as it was.
fn refuse_suspended_file(vm: &Vm, what: &str, file: fn(&Q35) -> &std::path::PathBuf) -> Result<()> {
    let Some(ours) = vm.config.q35.as_ref().map(|q| real(&vm.path(file(q)))) else {
        return Ok(());
    };
    let name = vm.name();
    let whether = format!("another VM is suspended on {name}'s {what}");
    if let Some(other) = other_suspended(vm, &whether, |f| real(f) == ours)? {
        bail!(
            "{} is suspended on {name}'s {what}, and can't be brought back once it changes: {}",
            other.name,
            other.ways
        );
    }
    Ok(())
}

/// Another VM that runs on `vm`'s OpenCore image. An error where that can't be told
/// ([`other_using`]).
fn running_on_image(vm: &Vm) -> Result<Option<String>> {
    let whether = format!("another VM runs on {}'s OpenCore image", vm.name());
    let at = |v: &Vm| v.config.q35.as_ref().map(|q| real(&v.path(&q.opencore)));
    let Some(ours) = at(vm) else {
        return Ok(None);
    };
    other_using(Some(&vm.dir), &whether, |other| {
        at(other).as_ref() == Some(&ours) && pid(other).is_some()
    })
}

/// The first VM in the list of VMs, but the one in the directory `except`, for which `uses` holds, by
/// the list's name: what a guard over a VM's files asks, which refuses where it can't tell. By its
/// directory, however the list names it ([`same_dir`]), as a rename cut off leaves the list and the
/// VM's settings with two names ([`crate::rename`]). An error saying it can't tell `whether` where
/// the list can't be read (a list that isn't there names none), or where no VM it reads is one and
/// a VM whose settings don't read runs, its pid file naming a running QEMU: what that VM uses can't
/// be known.
pub fn other_using(
    except: Option<&Path>,
    whether: &str,
    uses: impl Fn(&Vm) -> bool,
) -> Result<Option<String>> {
    let reg = listed(whether)?;
    let mut unread = None;
    let others = (reg.vms.iter()).filter(|e| !except.is_some_and(|d| same_dir(d, &e.dir)));
    for e in others {
        match Vm::load(&e.dir) {
            Ok(other) if uses(&other) => return Ok(Some(e.name.clone())),
            Ok(_) => {}
            Err(err) => {
                if unread.is_none()
                    && let Some(p) = pid_at(&crate::vm::pidfile_in(&e.dir))
                {
                    unread = Some(format!(
                        "{} runs (pid {p}), and its settings can't be read ({err:#})",
                        e.name
                    ));
                }
            }
        }
    }
    match unread {
        Some(why) => bail!("can't tell whether {whether}: {why}"),
        None => Ok(None),
    }
}

/// The list of VMs, for a guard that asks it `whether` something holds of one of them.
fn listed(whether: &str) -> Result<crate::vm::Registry> {
    crate::vm::Registry::load()
        .map_err(|e| anyhow!("can't tell whether {whether}: the list of VMs can't be read ({e:#})"))
}

/// A VM that is suspended on a file of another's ([`other_suspended`]).
pub struct Suspended {
    pub name: String,
    /// What to do first, for the end of a refusal.
    pub ways: String,
}

/// The first VM in the list of VMs other than `vm` that is suspended ([`crate::suspend`]) on a
/// file for which `ours` holds, by its record, or by its settings where that doesn't read: one
/// whose settings don't read holds back only what would change its own files. An error saying it
/// can't tell `whether` where the list can't be read, or where no VM is one and neither the record
/// nor the settings of a suspended one read.
pub fn other_suspended(
    vm: &Vm,
    whether: &str,
    ours: impl Fn(&Path) -> bool,
) -> Result<Option<Suspended>> {
    let reg = listed(whether)?;
    let others = (reg.vms.iter()).filter(|e| !same_dir(&e.dir, &vm.dir));
    let mut unknown = None;
    for e in others.filter(|e| crate::suspend::saved_in(&e.dir)) {
        let settings = Vm::load(&e.dir);
        let ways = match &settings {
            Ok(_) => crate::suspend::ways_on(&e.name),
            Err(err) => crate::suspend::ways_on_unread(&e.name, err),
        };
        let files = match (crate::suspend::files_in(&e.dir), settings) {
            (Ok(files), _) => files,
            (Err(_), Ok(other)) => other.files(),
            (Err(_), Err(_)) => {
                unknown.get_or_insert_with(|| {
                    format!(
                        "{} is suspended, and neither its settings nor its record say on which \
                         files: {ways}",
                        e.name
                    )
                });
                continue;
            }
        };
        if files.iter().any(|f| ours(f)) {
            let name = e.name.clone();
            return Ok(Some(Suspended { name, ways }));
        }
    }
    match unknown {
        Some(why) => bail!("can't tell whether {whether}: {why}"),
        None => Ok(None),
    }
}

/// Readies the VM's directory for a run of QEMU: its logs rotated, and the QMP socket's
/// directory made, its path refused where it is too long for a socket
/// ([`crate::vm::check_socket_path`]). Returns the socket.
///
/// The pid file and the socket an earlier run left stay where they are. On Linux and macOS QEMU
/// locks its pid file before it opens anything else, so a second QEMU of a VM that already runs,
/// from a start racing this one, ends there, before it opens the VM's disks or replaces the first
/// one's socket; and QEMU replaces a stale socket itself, at its own path alone, which is this
/// VM's (`vm::qmp_socket_outside`), so another VM's socket in the runtime directory stays. Deleted
/// here, the second QEMU would lock a new file and run on the disks the first one writes, which
/// on macOS, where QEMU locks no image, nothing else stops. On Windows QEMU locks neither.
fn prepare_run(vm: &Vm) -> Result<std::path::PathBuf> {
    let sock = vm.qmp_socket_made();
    crate::vm::check_socket_path(&sock)?;
    if crate::first_boot::left(vm) {
        crate::vm::check_socket_path(&crate::first_boot::socket(vm))?;
    }
    std::fs::create_dir_all(vm.logs_dir())?;
    rotate(&vm.qemu_log());
    // With logs off a report writes an arm64 VM's there ([`crate::logs`]).
    if vm.config.logs.enabled || vm.config.profile == Profile::VmappleArm64 {
        rotate(&vm.serial_log());
    }
    if let Some(d) = sock.parent().filter(|d| *d != vm.dir) {
        private_dir(d)?;
    }
    Ok(sock)
}

/// Makes `d`, a directory for QMP sockets outside the VMs' own, and refuses one others could put
/// a socket in ([`crate::os::private_dir`]).
fn private_dir(d: &Path) -> Result<()> {
    crate::os::private_dir(d)
}

/// What a start of a stopped VM does to its settings and OpenCore image first, before [`start`]:
/// an update's change that waited for it ([`crate::migrate::at_start`]); the move of its
/// disk from SATA to NVMe, for a VM whose settings name no controller ([`move_to_nvme`]); then a
/// renewal of its image ([`crate::opencore::renew_keeping`]): for one on another device whose
/// image loads reims-vgpu's guest kexts, as an image made for reims-vgpu does after a change of
/// graphics, a new one without them; and for one on reims-vgpu whose image holds other builds of
/// them, or an older set of reims-vgpu's own kexts, as one an older reims-ctl made does after an
/// update (one made before 11-08 lacks Graft), this reims-ctl's
/// ([`crate::opencore::older_guest_kexts`]), as does one without the driver of the Wi-Fi card of a
/// VM with wireless on, whose image is made new: a raw image of the user's own that loads them in
/// order keeps everything else, and any other is made new, the old one kept: one in the VM's
/// directory there as [`crate::opencore::OLD_IMAGE`] or [`crate::opencore::OLD_QCOW2`], by its
/// format, and one elsewhere where it is. An image that lists none of
/// reims-vgpu's kexts is warned of instead (`warnings`): the image may be one the user gave, whose
/// own kexts, patches and settings a new one would not carry over. Notes go to `progress`, the
/// new image's with what the kexts left in the guest; warnings are returned, for a start that
/// still runs. A renewal refused where it would lose the old image
/// ([`crate::opencore::KeepsImage`]) is warned of with what to move, and no word of
/// update-opencore, which makes the image new keeping no old one; one that needs a download on a
/// computer with no network ([`crate::reims_util::NoNetwork`]) waits for nothing, and the VM starts
/// on the image it has. Nothing is done to a VM another
/// command holds ([`crate::hold`]), which a start's own hold ([`hold_to_start`]) says first.
pub fn prepare(vm: &mut Vm, progress: &mut dyn FnMut(&str)) -> Vec<String> {
    let mut w = Vec::new();
    let Ok(_held) = crate::hold::of(vm, STARTING) else {
        return w;
    };
    // A reims-ctl updated since it started would make the image again with its own build's
    // kexts, which don't match the installed QEMU: it leaves the VM as it is, and the start
    // after this refuses (start). So does a restore cut off part way, which changes nothing more
    // until it is finished, and so does a suspended VM, which comes back as it was, and one that
    // shares its files with another that runs or is suspended on them.
    if running(vm)
        || crate::update::binary_replaced().is_some()
        || crate::snapshot::cut_off(vm).is_some()
        || crate::suspend::saved(vm)
        || refuse_shared_files(vm).is_err()
    {
        return w;
    }
    // An update's change that waited for this start (crate::migrate).
    crate::migrate::at_start(vm, progress);
    w.extend(move_to_nvme(vm, progress));
    let name = vm.name().to_string();
    // What the image holds that it should not, what the renewal does, and the image it wants.
    let renewal = if crate::opencore::holds_unused_guest_kexts(vm) {
        let graphics = vm.config.graphics().name();
        let holds = format!("loads reims-vgpu's macOS drivers, which {graphics} has no use for");
        let new = "a new one without them";
        Some((holds, "making it a new one without them".to_string(), new))
    } else {
        crate::opencore::older_guest_kexts(vm).map(|older| {
            let new = "one with this reims-ctl's";
            let does = "replacing them with this reims-ctl's".to_string();
            let holds = match older {
                crate::opencore::OlderKexts::NoWifi | crate::opencore::OlderKexts::NoAwdl => {
                    let what = match older {
                        crate::opencore::OlderKexts::NoAwdl => "AirDrop",
                        _ => "the VM's Wi-Fi card",
                    };
                    let holds = format!("has no driver for {what}");
                    let at = crate::opencore::kept_at(vm).unwrap_or_default();
                    let does = format!(
                        "keeping it as {} and making it a new one that has it",
                        crate::paths::tilde(&at)
                    );
                    return (holds, does, "a new one with it");
                }
                crate::opencore::OlderKexts::Builds => "holds other builds of reims-vgpu's macOS \
                                                        drivers than this reims-ctl carries"
                    .to_string(),
                crate::opencore::OlderKexts::Set(lacks) => format!(
                    "holds an older set of reims-vgpu's macOS drivers, without {}",
                    lacks.join(", ")
                ),
            };
            (holds, does, new)
        })
    };
    if let Some((holds, does, new)) = renewal {
        progress(&format!(
            "its OpenCore image {holds}: {does}, presenting the same Mac"
        ));
        match crate::opencore::renew_keeping(vm, None, progress) {
            Ok(s) => progress(s.strip_prefix(&format!("{name}: ")).unwrap_or(&s)),
            Err(e) if e.is::<crate::opencore::KeepsImage>() => w.push(format!(
                "{name}'s OpenCore image {holds}, and {new} isn't made: {e:#}; its next start \
                 then makes it"
            )),
            // What reims-util has downloaded before needs no network: this one needs a file it
            // lacks. The next start asks again.
            Err(e) if e.is::<crate::reims_util::NoNetwork>() => w.push(format!(
                "{name}'s OpenCore image {holds}, and {new} needs a download ({e:#}): {name} starts \
                 on the image it has, and its next start with a network makes the new one"
            )),
            Err(e) => {
                let first = crate::reims_util::before_update_opencore(
                    crate::reims_util::stale_note().as_deref(),
                );
                w.push(format!(
                    "{name}'s OpenCore image {holds}, and {new} couldn't be made ({e:#}): \
                     {first}reims-ctl update-opencore {name} makes it"
                ))
            }
        }
    }
    w.extend(left_installer(vm));
    // The processor About This Mac names, from this host's CPU (processor.rs) and the cores the
    // VM gets on this host (crate::create::cpu_layout): after any new image, which reims-util makes
    // with OpenCore's own pick.
    if vm.config.profile == Profile::Q35X86_64 {
        let brand = crate::host::cpu_brand();
        let logical = crate::create::host_cpus();
        let cpus = crate::create::vm_cpus(vm.config.cpus, logical);
        let asked = vm.config.threads_per_core;
        let host = crate::create::host_cores();
        let cores = crate::create::cpu_layout(cpus, asked, logical, host).cores;
        let value = crate::processor::processor_type(brand.as_deref(), cores);
        match crate::opencore::match_processor_type(vm, value) {
            Ok(crate::opencore::ProcessorTypeChange::Written { .. }) => {
                let own = crate::processor::names_the_hosts_family(brand.as_deref(), cores);
                progress(&match crate::processor::family_name(value) {
                    Some(family) if own => format!(
                        "its OpenCore image now names the processor {family}, this host's \
                         family, in About This Mac"
                    ),
                    Some(family) => format!(
                        "its OpenCore image now names the processor {family} in About This \
                         Mac, the one family Apple names at {cores} cores"
                    ),
                    None => "its OpenCore image now leaves the processor's name in About This \
                             Mac to OpenCore, as this host's CPU states no family Apple names"
                        .to_string(),
                })
            }
            Ok(crate::opencore::ProcessorTypeChange::Kept) => {}
            Err(e) => w.push(format!(
                "{name}'s OpenCore image couldn't be given this host's processor family ({e:#}): \
                 About This Mac names the processor as before"
            )),
        }
        // The names by which macOS takes the VM's Bluetooth adapter for its own, where this start
        // gives it one.
        let given = crate::wireless::given(vm, Host::current()).bluetooth;
        // And the address it has, which QEMU reads as it starts.
        let qemu = crate::install::qemu_binary(vm.config.profile);
        if given && qemu.is_ok_and(|q| crate::wireless::takes_address(&q)) {
            let now = crate::wireless::host_address();
            w.extend(crate::bluetooth_address::keep(vm, now, progress));
        }
        let named = match given {
            false => Named::Nothing,
            true => crate::bluetooth_advertising::named(vm),
        };
        match crate::opencore::match_bluetooth(vm, named) {
            Ok(true) if given => {
                progress("its OpenCore image now has macOS use the VM's Bluetooth adapter")
            }
            Ok(true) => progress("its OpenCore image no longer names a Bluetooth adapter"),
            Ok(false) => {}
            Err(e) if given => w.push(format!(
                "{name}'s OpenCore image couldn't be given the names of the VM's Bluetooth adapter \
                 ({e:#}): macOS may not use it"
            )),
            Err(e) => w.push(format!(
                "{name}'s OpenCore image still names a Bluetooth adapter the VM doesn't have ({e:#})"
            )),
        }
        // macOS's TRIM of its free space, where the host gets it.
        let version = crate::vm::qcow2_version(&vm.disk());
        if crate::qemu::passes_trims(&vm.config, version, Host::current().os) {
            match crate::opencore::trim_at_start(vm) {
                Ok(true) => progress(
                    "its OpenCore image now has macOS give the space it has free back to this \
                     computer at each start",
                ),
                Ok(false) => {}
                Err(e) => w.push(format!(
                    "{name}'s OpenCore image couldn't be changed to have macOS give back the space \
                     it has free ({e:#}): what macOS freed before stays in the disk's file"
                )),
            }
        }
    }
    w
}

/// Moves the system disk of `vm` from SATA to NVMe, the controller of every VM reims-ctl makes,
/// where its settings name no controller and no installer is attached ([`Q35::moves_to_nvme`]),
/// as those of a VM made before NVMe was the default do: its settings are saved naming NVMe
/// before QEMU starts, so the move happens once, and stays where the start then fails. One line
/// to `progress` tells it, and how to move the disk back. Where the save is refused, the disk
/// stays on SATA for this start, and a warning says why: QEMU never runs the disk on a
/// controller its settings don't name.
fn move_to_nvme(vm: &mut Vm, progress: &mut dyn FnMut(&str)) -> Option<String> {
    if !vm.config.q35.as_mut()?.move_to_nvme() {
        return None;
    }
    let name = vm.name().to_string();
    match vm.save() {
        Ok(()) => {
            progress(&format!(
                "its disk moves from SATA to NVMe, as a new VM's is, and its settings now name \
                 NVMe: reims-ctl set {name} --disk-controller ahci moves it back"
            ));
            None
        }
        Err(e) => {
            if let Some(q) = vm.config.q35.as_mut() {
                q.disk_controller = None;
            }
            Some(format!(
                "{name}'s disk stays on SATA for this start: its settings couldn't be saved \
                 naming NVMe ({e:#})"
            ))
        }
    }
}

/// The systemd user unit a start runs a VM's QEMU in ([`launch`]): one per VM, so a start of a
/// VM whose QEMU still runs in it finds the name taken.
pub fn scope_unit(name: &str) -> String {
    format!("reims-ctl-{name}.scope")
}

/// What a start reads of the user's systemd service manager ([`launch`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UserManager {
    /// `systemd-run` is on the PATH and the user's manager answers on its bus.
    pub answers: bool,
    /// The caller runs under that manager (its cgroup is below `user@UID.service`), as a
    /// desktop's terminal does: a scope there lasts as long as the caller's own processes.
    pub caller_inside: bool,
    /// The manager stays after the user's last session ends (`loginctl enable-linger`).
    pub lingers: bool,
    /// The systemd `systemd-run` is from, by its version's number (`systemd_version`); 0 where
    /// it says none.
    pub systemd_run: u32,
}

impl UserManager {
    /// Whether a start would run QEMU under it ([`launch`]).
    pub fn has_qemu(self) -> bool {
        self.caller_inside || matches!(launch("", self), Launch::Scope(_))
    }

    /// Whether a start would, and the caller itself runs outside it, in a login session.
    pub fn takes_in(self) -> bool {
        self.has_qemu() && !self.caller_inside
    }

    /// This host's, read now: on Linux by `systemctl --user` and `loginctl`, and none
    /// elsewhere.
    #[cfg(not(target_os = "linux"))]
    pub fn current() -> UserManager {
        UserManager::default()
    }

    /// This host's, read now: on Linux by `systemctl --user` and `loginctl`, and none
    /// elsewhere.
    #[cfg(target_os = "linux")]
    pub fn current() -> UserManager {
        let ok = |program: &str, args: &[&str]| {
            crate::ask::ask(std::process::Command::new(program).args(args))
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        };
        let version = ok("systemd-run", &["--version"]);
        let answers = version.is_some()
            && ok(
                "systemctl",
                &["--user", "show", "--property=Version", "--value"],
            )
            .is_some_and(|v| !v.is_empty());
        let uid = crate::os::uid();
        let caller_inside = std::fs::read_to_string("/proc/self/cgroup")
            .is_ok_and(|c| c.contains(&format!("/user@{uid}.service/")));
        let lingers = ok(
            "loginctl",
            &[
                "show-user",
                &uid.to_string(),
                "--property=Linger",
                "--value",
            ],
        )
        .is_some_and(|v| v == "yes");
        UserManager {
            answers,
            caller_inside,
            lingers,
            systemd_run: version.as_deref().map_or(0, systemd_version),
        }
    }
}

/// The version of systemd that a `systemd-run --version` output is from: the number after
/// `systemd ` on its first line, as in `systemd 262 (262.1-1-arch)`; 0 where there is none.
#[cfg(any(target_os = "linux", test))]
fn systemd_version(out: &str) -> u32 {
    out.lines()
        .next()
        .and_then(|l| l.strip_prefix("systemd "))
        .and_then(|v| v.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

/// The first systemd whose `systemd-run` takes `--expand-environment=` (systemd's NEWS for 254),
/// which has it expand `$` in its command's arguments as a unit's `ExecStart=` does: for a
/// `--scope`, off by default in 254 to 257, and on from 258. Before 254 it expands nothing.
const EXPAND_ENVIRONMENT_FROM: u32 = 254;

/// How a start runs a VM's QEMU ([`launch`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Launch {
    /// In a systemd user scope of its own, the unit named.
    Scope(String),
    /// In the cgroup of the process that starts it, as its descendant; on Linux with why no
    /// scope of its own was taken.
    Plain(Option<&'static str>),
}

/// How a start runs `name`'s QEMU on a host whose user manager is `m`. On Linux, in a systemd
/// user scope of its own ([`scope_unit`]), so the cgroup v2 CPU controller weighs the VM against
/// other cgroups, not against the processes of the cgroup that started it: there, a build at
/// nice 0 beside a QEMU that ananicy-cpp gives nice 9 (its `Heavy_CPU` type, as CachyOS has it)
/// takes about seven and a half shares of the CPU for each of QEMU's (the kernel weighs nice 0
/// at 1024 and nice 9 at 137), and starved an x86-64 macOS guest until it could not answer an
/// SSH login (docs/qemu.md, "Beside a build"). The scope asks the weight
/// [`SCOPE_CPU_WEIGHT`], and QEMU keeps its nice and policy, so no host policy changes.
///
/// No scope where no user manager answers, nor where the caller runs outside it (an SSH or
/// console login) and the manager does not linger: that manager stops its units when the user's
/// last session ends, which would end a VM the login started.
pub fn launch(name: &str, m: UserManager) -> Launch {
    if !cfg!(target_os = "linux") {
        Launch::Plain(None)
    } else if !m.answers {
        Launch::Plain(Some("no systemd user manager answers"))
    } else if !m.caller_inside && !m.lingers {
        Launch::Plain(Some(
            "this login runs outside the user's systemd manager, which stops a scope at the \
             user's last logout unless it lingers (loginctl enable-linger)",
        ))
    } else {
        Launch::Scope(scope_unit(name))
    }
}

/// The warning a start under `launch` gives, where QEMU runs in the cgroup that started it on
/// Linux.
pub fn launch_note(name: &str, launch: &Launch) -> Option<String> {
    match launch {
        Launch::Plain(Some(why)) => Some(format!(
            "{name}'s QEMU runs in the cgroup of the process that started it, not in a systemd \
             user scope of its own ({why}): CPU-heavy work in that cgroup, a build among it, \
             takes the guest's share of the CPU, and a shutdown of this computer cuts the VM's \
             power, where in a scope macOS would be shut down first"
        )),
        _ => None,
    }
}

/// The CPU weight of the systemd user scope a VM's QEMU runs in ([`launched`]): 100, the
/// default that the user's other units, a terminal's among them, have. Asking a weight is what
/// counts: systemd then turns the CPU controller on in the scope's slice (below), so the VM's
/// scope and a build's scope share the CPU equally while both want more than all of it, and
/// the VM gets all of it that the build leaves; with none asked, the kernel weighed QEMU's
/// threads against the build's one by one, by their nices. A higher weight takes the user's
/// own work's time for the guest's.
///
/// **Measured** (2026-12-14, a Ryzen 7 8745H with 16 threads, root on iSCSI over a shared
/// 1 GbE link, x86-64 macOS 26.7.2 on KVM with 8 vCPUs and the Radeon 780M, the boot
/// harness's walk of the desktop and Safari's pages; QEMU at nice 13 and a cold
/// `cargo xtask dist` at nice 0 beside it, each in a scope of its own in one slice, the
/// weights of the kernel's nices that ananicy-cpp gives them on CachyOS; jobs `101106`
/// and `101175`): alone, Safari scrolled at 60.1 frames a second with a largest frame
/// gap of 21 to 24 ms. Beside the build with no weight asked it scrolled at 7.2 and 3.4 with
/// gaps of 15.6 to 20.8 s, and at weight 100 at 49.9 and 47.5 with gaps of 633 and 697 ms,
/// and its autoscroll had gaps of 124 and 192 ms. Higher weights closed more of the gaps: at
/// 300 the scroll ran at 57.4 twice with gaps of 184 and 419 ms, and its autoscroll had gaps
/// of 98 and 103 ms; at 1000 at 60.0 and 59.2 with gaps of 64 and 70 ms, and at 46.0 with
/// 2435 ms while QEMU waited on the disk 31% of the time, and its autoscroll had gaps of 87 to
/// 377 ms. They cost the user's build, which is why the scope asks no more than 100: the build
/// took 136.8 to 138.0 s alone, 163.9 and 165.9 s beside the VM with no weight asked, 166.1 and
/// 166.7 s at 100, 163.8 and 176.8 s at 300, and 170.6 to 208.1 s at 1000.
///
/// The weight takes effect where the user's manager has the CPU controller: systemd turns it on
/// in a slice once a unit in it asks a weight. Measured on the host above, whose user manager
/// had `cpu memory pids` in its `cgroup.subtree_control`: a slice of units asking none had
/// `memory pids` in its own, and `cpu memory pids` from the moment a scope asking 100 or 1000
/// started, whose `cpu.weight` then read that weight. Where the manager has no CPU controller
/// the scope has no `cpu.weight`, and QEMU shares the CPU by nice as before (inferred: no host
/// without it was read). A start logs which (`scope_weight_line`).
pub const SCOPE_CPU_WEIGHT: u32 = 100;

/// The first systemd that knows `ManagedOOMPreference=` (systemd.resource-control(5)); an older
/// `systemd-run` refuses it, and the start with it.
const OOM_PREFERENCE_FROM: u32 = 248;

/// `inv` run as `launch` says: in a scope, through `systemd-run --user --scope`, which moves
/// itself into the new unit and then executes QEMU in its own process, with the environment it
/// was given, so QEMU keeps its pid, its environment and its detachment. The scope asks the
/// CPU weight [`SCOPE_CPU_WEIGHT`], and that systemd-oomd choose it last (`ManagedOOMPreference=`,
/// from [`OOM_PREFERENCE_FROM`]), as some distributions have it end a whole cgroup of the user's
/// when memory gets short, and the one that holds a guest's RAM is the likely one, with what is
/// unsaved in it. And it has systemd wait for QEMU's end as long as a stop does
/// ([`crate::os::QUIT_WAIT`]) before it kills it, whatever the host's default is
/// (shutdown_lock.rs's module doc): QEMU writes the guest's disk out as it ends.
///
/// systemd-oomd does not always heed that preference (read in its source,
/// `oomd_fetch_cgroup_oom_preference`, and systemd.resource-control(5)):
/// - It does as it relieves memory pressure, from systemd 252 on, where the cgroup it watches is the
///   user's too: `user@.service`, as Ubuntu and Debian have it watch, and a slice of the user's own
///   manager, as Fedora and CachyOS do. With `avoid` it then ends the VM only where nothing else
///   there can be ended.
/// - It does not where it watches a cgroup of root's, such as `user-1000.slice` or `user.slice`, nor
///   as it relieves swap, nor before systemd 252. On a host that watched `user-1000.slice`, a VM was
///   the first it ended (measured).
///
/// Nothing else that a user's own scope may ask changes that: a watch of root's cgroup is root's to
/// change, and so is the protection of memory from reclaim there (`MemoryLow=`, `MemoryMin=`), as a
/// scope's holds only as far as the cgroups above it grant it. The user is told of such an end
/// ([`ended`]).
///
/// QEMU's program and arguments reach it as written, a path holding `$` among them, as a VM's
/// directory may: a `systemd-run` of systemd `systemd_run` that takes `--expand-environment=`
/// ([`EXPAND_ENVIRONMENT_FROM`]) is given `no`, as from 258 it expands them unless told not to
/// (the module doc).
pub fn launched(inv: Invocation, name: &str, launch: &Launch, systemd_run: u32) -> Invocation {
    let Launch::Scope(unit) = launch else {
        return inv;
    };
    let mut options = vec![
        format!("--unit={unit}"),
        format!("--description=reims-ctl: {name}'s QEMU"),
        format!("--property=CPUWeight={SCOPE_CPU_WEIGHT}"),
        stop_limit(crate::os::QUIT_WAIT),
    ];
    if systemd_run >= OOM_PREFERENCE_FROM {
        options.push("--property=ManagedOOMPreference=avoid".to_owned());
    }
    in_scope(inv, options, systemd_run)
}

/// The option of a scope that has systemd wait `limit`, in whole seconds, for its processes to end
/// before it kills them.
pub fn stop_limit(limit: Duration) -> String {
    format!("--property=TimeoutStopSec={}", limit.as_secs())
}

/// `inv` in a systemd user scope of its own that `options` describe, its program and arguments
/// reaching it as written ([`launched`]).
pub fn in_scope(inv: Invocation, options: Vec<String>, systemd_run: u32) -> Invocation {
    let mut args = ["--user", "--scope", "--quiet", "--collect"]
        .map(str::to_owned)
        .to_vec();
    args.extend(options);
    if systemd_run >= EXPAND_ENVIRONMENT_FROM {
        args.push("--expand-environment=no".to_owned());
    }
    args.push("--".to_owned());
    args.push(inv.program.to_string_lossy().into_owned());
    args.extend(inv.args);
    Invocation {
        program: "systemd-run".into(),
        args,
        env: inv.env,
        unset: inv.unset,
        dirs: inv.dirs,
    }
}

/// The line a start logs of its scope's CPU weight once QEMU runs: the `cpu.weight` of QEMU's
/// cgroup, from `cgroup`, QEMU's `/proc/PID/cgroup`, whose `0::` line names its cgroup v2 path,
/// and `weight`, which reads `cpu.weight` of a cgroup by that path. A cgroup with none, where
/// the user's manager has no CPU controller, gets a warning ([`SCOPE_CPU_WEIGHT`]).
#[cfg(any(target_os = "linux", test))]
fn scope_weight_line(cgroup: Option<&str>, weight: impl Fn(&str) -> Option<String>) -> String {
    let Some(path) = cgroup.and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::"))) else {
        return "reims-ctl: QEMU's cgroup v2 path was not read, so its scope's CPU weight is not \
                known"
            .to_owned();
    };
    match weight(path) {
        Some(w) => format!("reims-ctl: the scope's CPU weight is {}", w.trim()),
        None => format!(
            "warning: QEMU's cgroup {path} has no CPU weight: the user's systemd manager has no \
             CPU controller to give its scope, so QEMU shares the CPU with the user's other \
             processes by nice alone"
        ),
    }
}

/// Whether the user's systemd unit `unit` is active.
fn unit_active(unit: &str) -> bool {
    let asked = ["--user", "is-active", "--quiet", unit];
    crate::ask::ask(std::process::Command::new("systemctl").args(asked))
        .is_ok_and(|o| o.status.success())
}

/// How long a start waits for a VM's systemd scope to end where its pid file names no running
/// QEMU ([`scope_ended`]): as long as a stop waits for QEMU to end after QMP's `quit`
/// ([`crate::os::QUIT_WAIT`], 19 s on Linux, the one OS a start takes a scope on). QEMU removes
/// its pid file in an exit notifier (`qemu_unlink_pidfile`, its system/vl.c), which runs once its
/// cleanup is done, as its exit ends, and the scope ends only once QEMU's last process has ended
/// and the user's manager has seen the scope empty: a start 0 s after a guest shut down found the
/// scope still active, and refused.
const SCOPE_END_WAIT: Duration = crate::os::QUIT_WAIT;

/// How often a start looks again at a scope that has not ended ([`scope_ended`]).
const SCOPE_LOOK: Duration = Duration::from_millis(100);

/// Returns once `name`'s systemd user scope `unit` has ended, as `active` says, looking every
/// [`SCOPE_LOOK`] for up to `wait` while `pid` names no running QEMU of the VM: the scope of a
/// QEMU that has just ended outlives it for a moment. An error where a QEMU of the VM runs again
/// meanwhile, which a start racing this one ran, and where the scope still runs at `wait`, where a
/// QEMU with no pid file of its own may run on in it.
fn scope_ended(
    name: &str,
    unit: &str,
    wait: Duration,
    active: impl Fn() -> bool,
    pid: impl Fn() -> Option<i32>,
) -> Result<()> {
    let deadline = Instant::now() + wait;
    while active() {
        if let Some(p) = pid() {
            bail!("{name} already runs (pid {p})");
        }
        if Instant::now() >= deadline {
            bail!(
                "{name}'s QEMU still runs in its systemd user scope {unit}, though its pid file \
                 names no running QEMU: systemctl --user stop {unit} ends it"
            );
        }
        std::thread::sleep(SCOPE_LOOK);
    }
    Ok(())
}

/// What a start's window did ([`Started::window`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartWindow {
    /// It shows the VM's screen: QEMU's own window opened, or the library's presented its first
    /// frame.
    Open,
    /// The library's presented its first frame, but Windows or another program had moved it off
    /// every screen ([`off_screen_advice`]).
    OffScreen,
    /// None shows the screen: the start opens none here (`None`: no window system), or the
    /// library said why (`Some`, its words).
    None(Option<String>),
    /// None opens: the start is headless ([`qemu::headless`]), and `reims-ctl view` shows the
    /// screen.
    Headless,
    /// The library's window had not shown within [`WINDOW_WAIT`].
    NotShown,
}

/// How long a start waits for the library to say whether its window shows ([`start_window`]):
/// the window opens as the device starts, and presents its first frame within about a second.
const WINDOW_WAIT: Duration = Duration::from_secs(20);

/// How the library's line starts that a display's window presented its first frame (docs/api.md,
/// "The window's lines").
const WINDOW_SHOWN: &str = "reims-vgpu: window shown: ";

/// How the library's line starts that no window shows, or that a display's window stays empty,
/// before its reason.
const NO_WINDOW: &str = "reims-vgpu: no window: ";

/// How the library's no-window line ends where it knows the GPU the desktop is drawn on, before
/// that GPU's DRM node, `<major>:<minor>` (docs/api.md, "The window's lines").
const DESKTOP: &str = "; the desktop is drawn on DRM node ";

/// How the library's line says a display's window has not opened yet, after the display and
/// before its readings: it opens once a screen is on, or the GPU may not show a window on this
/// desktop (docs/api.md, "The window's lines").
const NOT_OPENED: &str = "'s window has not opened yet: ";

/// What [`start`] started.
#[derive(Debug)]
pub struct Started {
    /// QEMU's pid.
    pub pid: i32,
    /// The warning of how QEMU runs ([`launch_note`]), for the start's output.
    pub launch_note: Option<String>,
    /// Those about the memory its VM leaves the host ([`short_host_note`], else
    /// [`crate::create::memory_note`]) and sound nobody hears ([`qemu::unheard_note`]), which
    /// follow it.
    pub notes: Vec<String>,
    /// Whether a window shows the VM's screen on the host ([`start_window`]).
    pub window: StartWindow,
    /// Whether QEMU runs an arm64 VM's first boot, which ends at the guest's reset and which
    /// [`crate::first_boot::wait`] waits on.
    pub first_boot: bool,
}

/// Where `vm`'s GPU is named by its driver's manifest alone, and QEMU's loader is limited to it
/// ([`crate::qemu`]'s `VK_DRIVER_FILES`), that manifest found again in what the host's manifests'
/// `probes` find now ([`crate::gpu::refind`], the module doc's "A VM's driver at its start"): the
/// one that offers the GPU now, where the saved one moved; none where the saved one still does,
/// or the VM's GPU is not named so. A GPU no manifest offers now, or a manifest given by its path
/// alone that is gone, is an error that names it and how to pick another GPU.
fn driver_now(
    vm: &Vm,
    host: Host,
    probes: &dyn Fn() -> Vec<Vec<crate::gpu::GpuInfo>>,
) -> Result<Option<std::path::PathBuf>> {
    let c = &vm.config;
    let Some(file) = c.gpu.driver_file.clone() else {
        return Ok(None);
    };
    if !c.graphics().library() || !c.profile.gpu_choice(host) || c.gpu.select.is_some() {
        return Ok(None);
    }
    let pick = format!(
        "reims-ctl gpus lists this host's GPUs, and reims-ctl set {} --gpu NUMBER gives the VM \
         one (auto: the library's own pick)",
        c.name
    );
    let Some(name) = c.gpu.name.clone() else {
        if file.is_file() {
            return Ok(None);
        }
        bail!(
            "{}'s GPU driver, {}, is no longer there: {pick}",
            c.name,
            file.display()
        );
    };
    match crate::gpu::refind(&c.gpu, &probes()) {
        crate::gpu::Driver::Kept => Ok(None),
        crate::gpu::Driver::Moved(now) => Ok(Some(now)),
        crate::gpu::Driver::Gone => bail!(
            "{}'s GPU, {name}, has no driver installed now: {} {}, and no other Vulkan driver \
             on this host offers it. {pick}",
            c.name,
            file.display(),
            if file.exists() {
                "no longer offers it"
            } else {
                "is gone"
            }
        ),
    }
}

/// `vm`'s GPU's driver where the host has it now ([`driver_now`]), at its start: one that moved
/// is saved in its settings, and said to `progress`; a GPU no manifest offers now, or a manifest
/// given by its path alone that is gone, ends the start with [`driver_now`]'s error, before
/// QEMU's loader can fail on it.
fn refind_gpu(
    vm: &mut Vm,
    host: Host,
    probes: &dyn Fn() -> Vec<Vec<crate::gpu::GpuInfo>>,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    let Some(now) = driver_now(vm, host, probes)? else {
        return Ok(());
    };
    let gpu = &vm.config.gpu;
    let (name, file) = (
        gpu.name.clone().unwrap_or_default(),
        gpu.driver_file.clone().unwrap_or_default(),
    );
    let was = if file.exists() {
        "offers it no more"
    } else {
        "is gone"
    };
    progress(&format!(
        "the driver of its GPU, {name}, is {} now ({} {was}): saved in its settings",
        now.display(),
        file.display()
    ));
    // In the settings as they are now, where they name that GPU still.
    Vm::change(&vm.dir, |saved| {
        if saved.config.gpu == vm.config.gpu {
            saved.config.gpu.driver_file = Some(now.clone());
        }
        Ok(())
    })?;
    vm.config.gpu.driver_file = Some(now);
    Ok(())
}

/// What a frontend gives one start alone: QEMU arguments and environment that add to the VM's
/// own in memory and are never saved. [`start`] applies them after its GPU's driver is found,
/// where [`refind_gpu`] may save the settings; `command` applies them before printing.
#[derive(Debug, Default)]
pub struct StartExtras {
    args: Vec<String>,
    /// KEY=VALUE sets one for the run; KEY= drops the VM's own KEY for the run and unsets
    /// nothing: QEMU still gets a KEY reims-ctl sets or inherits
    env: Vec<(String, Option<String>)>,
    /// Set by a stop of the VM while it starts: the start ends before the guest runs, or as soon
    /// as its QEMU is up, with [`CalledOff`]. A suspended VM's guest that runs on by then does.
    pub called_off: Arc<AtomicBool>,
}

/// The error of a start that ended because the VM was stopped meanwhile
/// ([`StartExtras::called_off`]).
#[derive(Debug)]
pub struct CalledOff;

impl std::fmt::Display for CalledOff {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("it was stopped while it started")
    }
}

impl std::error::Error for CalledOff {}

impl StartExtras {
    /// Ends the start here where it is called off.
    fn go(&self) -> Result<()> {
        match self.called_off.load(Ordering::SeqCst) {
            true => Err(CalledOff.into()),
            false => Ok(()),
        }
    }

    /// Reads `--extra-args` (one shell-quoted string) and `--env` before `prepare` runs, so a
    /// typo is refused before the start's side effects.
    pub fn parse(extra_args: Option<&str>, env: &[String]) -> Result<Self> {
        let args = match extra_args {
            Some(x) => crate::vm::split_args(x, "--extra-args")?,
            None => Vec::new(),
        };
        let mut entries = Vec::new();
        for kv in env {
            let (k, v) = crate::vm::key_value(kv, "--env")?;
            crate::vm::check_env_name(k)?;
            entries.push((k.to_string(), (!v.is_empty()).then(|| v.to_string())));
        }
        Ok(Self {
            args,
            env: entries,
            ..Self::default()
        })
    }

    /// Whether there is nothing to add.
    fn is_none(&self) -> bool {
        self.args.is_empty() && self.env.is_empty()
    }

    /// Adds the arguments and environment to `c` in memory.
    pub fn apply(&self, c: &mut crate::vm::VmConfig) {
        c.extra_args.extend(self.args.iter().cloned());
        for (k, v) in &self.env {
            match v {
                Some(v) => {
                    c.extra_env.insert(k.clone(), v.clone());
                }
                None => {
                    c.extra_env.remove(k);
                }
            }
        }
    }
}

/// What a start is doing to a VM it holds ([`crate::hold`]).
const STARTING: &str = "starting it";

/// Holds `vm` and its disk for its start ([`crate::hold::with_disk`]), refused at once where
/// another command holds either, as the start of another VM on the same disk does. A
/// start of an arm64 VM whose first boot is left waits for it instead ([`crate::hold::waiting`]).
pub fn hold_to_start(vm: &Vm, progress: &mut dyn FnMut(&str)) -> Result<crate::hold::Hold> {
    if crate::first_boot::left(vm) {
        let mut held = crate::hold::waiting(vm, STARTING, progress)?;
        held.add_disk(vm)?;
        return Ok(held);
    }
    crate::hold::with_disk(vm, STARTING)
}

/// Starts the VM, and returns QEMU's pid once QMP answers; headless, with no window, where
/// `headless` ([`Ctx::headless`]). A start Windows refused the VM's RAM runs once more after a
/// wait ([`retry_after`]), telling `progress`. An arm64 VM whose first boot is left is finished
/// first, before QEMU runs ([`crate::first_boot::finish`]), and its QEMU then runs that boot,
/// which ends at the guest's reset ([`Started::first_boot`]).
pub fn start(
    vm: &Vm,
    host: Host,
    headless: bool,
    extras: &StartExtras,
    progress: &mut dyn FnMut(&str),
) -> Result<Started> {
    start_after(vm, host, headless, extras, &mut |_, _| Ok(()), progress)
}

/// [`start`], whose finish of an arm64 VM's first boot tells `go` how it went; an error of `go`
/// ends the start there, before QEMU runs. The VM is held ([`hold_to_start`]) until its QEMU
/// answers, or a suspended one's state is loaded, and is free before the wait for its window.
pub fn start_after(
    vm: &Vm,
    host: Host,
    headless: bool,
    extras: &StartExtras,
    go: &mut crate::first_boot::Go,
    progress: &mut dyn FnMut(&str),
) -> Result<Started> {
    let held = hold_to_start(vm, progress)?;
    extras.go()?;
    let _starting = crate::webcam::Starting(vm.dir.clone());
    let asked = AskedDriver::new(vm, host, extras);
    if crate::suspend::saved(vm) {
        return bring_back(vm, host, headless, extras, asked, held, progress);
    }
    let ready = ready_to_run(vm, host, extras, go, progress)?;
    let (vm, left_copy) = (&ready.vm, ready.left_copy);
    let first_boot = vm.config.profile == Profile::VmappleArm64 && crate::first_boot::left(vm);
    let ctx = Ctx {
        headless,
        ..context(vm, host, Purpose::Boot, asked)?
    };
    // A VM asking for more vCPUs than this host has gets the host's count, said once; its
    // settings keep what it asks for.
    let threads = crate::engine::threads(host, ctx.engine.as_deref(), ctx.host_cpus);
    if let Some(note) = crate::create::cpus_note(vm.config.cpus, threads) {
        progress(&format!("the VM {note}"));
    }
    let inv = qemu::invocation(vm, &ctx)?;
    let boot = Runs::Boot { left_copy };
    let (pid, launch_note, notes) = run_qemu(vm, host, &ctx, &inv, boot, extras, progress)?;
    drop(held);
    let window = start_window(vm, &ctx, progress);
    // Powered off meanwhile, or stopped as its QEMU was coming up.
    if let Err(e) = extras.go() {
        let _ = power_off(vm, pid, &mut |_: &str| {});
        return Err(e);
    }
    Ok(Started {
        pid,
        launch_note,
        notes,
        window,
        first_boot,
    })
}

/// [`start_after`] of a suspended VM ([`crate::suspend`]): its QEMU runs again on the command it ran
/// on, loads the VM's state and lets the guest run on, with the installed monitor where it can
/// ([`crate::suspend::come_back`]). A state that does not load is kept, and the QEMU, which never
/// ran the guest, is ended. `headless` and `extras`, which are for a boot, are not taken: the VM
/// comes back on the command it ran on, in the environment its settings give. `asked` is its GPU's
/// driver. `held` is let go of once the state is loaded.
fn bring_back(
    vm: &Vm,
    host: Host,
    headless: bool,
    extras: &StartExtras,
    asked: AskedDriver,
    held: crate::hold::Hold,
    progress: &mut dyn FnMut(&str),
) -> Result<Started> {
    let name = vm.name();
    if let Some(p) = pid(vm) {
        // No other start holds it.
        bail!(
            "{name} already runs (pid {p}), but the start that was bringing it back where it was \
             was cut off: reims-ctl resume {name} finishes that"
        );
    }
    let saved = crate::suspend::open(vm)?;
    crate::bridge::goes_back(vm, host, &saved.args())?;
    if !extras.is_none() || (headless && !saved.headless()) {
        bail!(
            "{name} is suspended and comes back as it ran, so --headless, --extra-args and --env \
             can't be given: start it without them, or add --discard-suspended to boot it fresh, \
             which loses what was unsaved in its open apps"
        );
    }
    refuse_shared_files(vm)?;
    preflight(vm, host)?;
    let ctx = Ctx {
        headless: saved.headless(),
        ..context(vm, host, Purpose::WayBack, asked)?
    };
    let inv = Invocation {
        program: saved.script().unwrap_or_else(|| saved.program()),
        args: saved.args(),
        ..qemu::invocation(vm, &ctx)?
    };
    let loading = crate::suspend::LOADING.one();
    let back = Runs::Back(&saved);
    let cancel = [crate::suspend::cancel_flag(), &*extras.called_off];
    let may = || !cancel.iter().any(|c| c.load(Ordering::SeqCst));
    let mut come = |progress: &mut dyn FnMut(&str)| -> Result<_> {
        let ran =
            run_qemu(vm, host, &ctx, &inv, back, extras, progress).map_err(|e| match e
                .is::<CalledOff>()
            {
                true => e,
                false => anyhow!("{}", crate::suspend::kept(vm, &e)),
            })?;
        if let Err(e) = saved.load(vm, progress, &cancel) {
            let _ = power_off(vm, ran.0, &mut |_: &str| {});
            extras.go()?;
            bail!("{}", crate::suspend::kept(vm, &e));
        }
        Ok(ran)
    };
    let (pid, launch_note, mut notes) =
        crate::suspend::come_back(vm, &saved, &may, progress, &mut come)?;
    notes.extend(crate::engine::old_monitor(vm, host));
    drop(loading);
    drop(held);
    let window = start_window(vm, &ctx, progress);
    if vm.config.graphics() == Graphics::ReimsVgpu {
        let mut set = None;
        crate::work::until(CLOCK_WAIT, || {
            set = guest_drivers_in(&vm.qemu_log()).clock;
            set.is_some()
        });
        if set == Some(false) {
            notes.push(clock_behind(vm.name()));
        }
    }
    Ok(Started {
        pid,
        launch_note,
        notes,
        window,
        first_boot: false,
    })
}

/// What [`run_qemu`] runs a VM's QEMU for.
#[derive(Clone, Copy)]
enum Runs<'a> {
    /// A boot, with [`Ready::left_copy`].
    Boot { left_copy: bool },
    /// The way back from a suspend.
    Back(&'a crate::suspend::Saved),
}

/// Whether `came`, what came of a start of the suspended VM `saved` by its script, is not the QEMU
/// the VM ran on, as it ran.
fn script_failed(saved: &crate::suspend::Saved, came: &CameUp) -> bool {
    match came {
        CameUp::Running(p) => !saved.runs(*p),
        CameUp::Exited | CameUp::NotStarted => true,
        CameUp::Another(_) => false,
    }
}

/// Runs `inv`, a QEMU command of `vm`'s, and waits until it answers QMP: its pid, and what the
/// start says of how it was launched ([`launch_note`]), of the memory it leaves the host
/// ([`short_host_note`], [`commit_note`]) and of sound nobody hears ([`qemu::unheard_note`]). A start Windows refused the VM's RAM runs once more after a wait
/// ([`retry_after`]), and one that did not load every Vulkan driver, on which the library opened no
/// GPU, once more with every driver ([`every_driver_after`]). A VM brought back whose script did not
/// run its QEMU as it ran ([`script_failed`]) is started once more by QEMU itself. Where another
/// QEMU runs the VM first
/// ([`CameUp::Another`]), as one a script of `reims-ctl command` runs, which holds the VM from no
/// start ([`crate::hold`]), the start is refused and names it: the pid returned is one this start
/// launched, which its caller may end. Of `extras` it takes only whether the start was called off,
/// which it looks at before each try, and once QEMU is up or has ended.
fn run_qemu(
    vm: &Vm,
    host: Host,
    ctx: &Ctx,
    inv: &Invocation,
    runs: Runs<'_>,
    extras: &StartExtras,
    progress: &mut dyn FnMut(&str),
) -> Result<(i32, Option<String>, Vec<String>)> {
    let manager = UserManager::current();
    let launch = launch(vm.name(), manager);
    let last_ended = || match &launch {
        Launch::Scope(unit) => scope_ended(
            vm.name(),
            unit,
            SCOPE_END_WAIT,
            || unit_active(unit),
            || pid(vm),
        ),
        _ => Ok(()),
    };
    last_ended()?;
    let note = launch_note(vm.name(), &launch);
    // Read before QEMU takes the VM's RAM.
    let free = crate::os::memory_free_mib();
    let saved = crate::suspend::saved(vm);
    let ram = vm.config.memory_mib;
    let engine = crate::engine::of_args(&inv.args);
    let beside = crate::engine::beside_ram_mib(vm.config.profile, host, engine.as_deref());
    let commits = crate::engine::commits_mib(ram, vm.config.profile, host, engine.as_deref());
    let short = commits
        .zip(crate::os::memory_room_mib())
        .and_then(|(takes, room)| commit_note(vm.name(), takes, room, saved))
        .or_else(|| short_host_of(vm, host, beside, free?, saved, &crate::gpu::list))
        .or_else(|| {
            // A suspended VM's RAM can't change, and its start before the suspend said so.
            let note = crate::create::memory_note(ram, vm.config.profile).filter(|_| !saved)?;
            Some(format!("{}: {note}", vm.name()))
        });
    let sock = prepare_run(vm)?;
    // The markers that keep the host's usbmuxd off the VM's iOS devices, before QEMU takes them.
    crate::usb::hold_ios(Some(vm), &[]);

    let mut inv = inv.clone();
    let mut tries = 0;
    let (left_copy, mut by_script) = match runs {
        Runs::Boot { left_copy } => (left_copy, None),
        Runs::Back(saved) => (false, saved.script().map(|_| saved)),
    };
    'start: loop {
        extras.go()?;
        let mut log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(vm.qemu_log())?;
        writeln!(log, "{}", start_line(vm))?;
        if qemu::headless(vm, ctx) {
            writeln!(log, "{HEADLESS_START}")?;
        }
        match (&launch, &note) {
            (Launch::Scope(unit), _) => {
                writeln!(log, "in the systemd user scope {unit}")?;
                if manager.systemd_run == 0 {
                    writeln!(
                        log,
                        "reims-ctl: systemd-run's --version names no systemd version, so it is not \
                         told to keep a $ in QEMU's arguments as written"
                    )?;
                }
            }
            (_, Some(n)) => writeln!(log, "warning: {n}")?,
            _ => {}
        }
        if let Some(n) = &short {
            writeln!(log, "warning: {n}")?;
        }
        if let Some(monitor) = crate::engine::monitor_line(&inv.program, &inv.args) {
            writeln!(log, "{monitor}")?;
        }
        log.write_all(inv.shell_script("the command").as_bytes())?;
        writeln!(log, "----")?;

        let run = launched(inv.clone(), vm.name(), &launch, manager.systemd_run);
        run.no_nul()?;
        let mut cmd = run.command();
        cmd.current_dir(&vm.dir);
        crate::suspend::note_program(&mut cmd, &inv.program);
        let detached = crate::os::spawn_detached(cmd, log)
            .with_context(|| format!("run {}", run.program.display()))?;

        let answers = || qmp::Qmp::connect(&sock, Duration::from_secs(2)).is_ok();
        let came = came_up(&|| pid(vm), &answers, &detached, PID_FILE_WAIT);
        if let Some(saved) = by_script.take_if(|saved| script_failed(saved, &came)) {
            if let CameUp::Running(p) = came {
                power_off(vm, p, &mut |_: &str| {})?;
            }
            detached.end_all();
            let line = format!(
                "{} did not run {}'s QEMU as it ran before the suspend: {AGAIN} without it",
                crate::paths::tilde(&inv.program),
                vm.name()
            );
            progress(&line);
            log_again(vm, &line);
            inv.program = saved.program();
            last_ended()?;
            continue 'start;
        }
        match came {
            CameUp::Another(p) => bail!("{} already runs (pid {p})", vm.name()),
            CameUp::Running(p) => {
                if let Err(e) = extras.go() {
                    let _ = power_off(vm, p, &mut |_: &str| {});
                    crate::usb::let_go(&vm.config.usb);
                    return Err(e);
                }
                #[cfg(target_os = "linux")]
                if matches!(launch, Launch::Scope(_)) {
                    let cgroup = std::fs::read_to_string(format!("/proc/{p}/cgroup")).ok();
                    let line = scope_weight_line(cgroup.as_deref(), |path| {
                        std::fs::read_to_string(format!("/sys/fs/cgroup{path}/cpu.weight")).ok()
                    });
                    if let Ok(mut log) =
                        std::fs::OpenOptions::new().append(true).open(vm.qemu_log())
                    {
                        let _ = writeln!(log, "{line}");
                    }
                }
                #[cfg(target_os = "linux")]
                crate::shutdown_lock::beside(vm, p, &launch, manager);
                let unheard = qemu::unheard_note(&run_log(&vm.qemu_log()));
                return Ok((p, note, short.into_iter().chain(unheard).collect()));
            }
            CameUp::NotStarted => bail!(
                "QEMU has been loading for {} s and has not started {} yet, which may still come \
                 up. Its log so far:\n{}",
                START_WAIT.as_secs(),
                vm.name(),
                said_last(&vm.qemu_log(), 15)
            ),
            CameUp::Exited => {
                if let Err(e) = extras.go() {
                    crate::usb::let_go(&vm.config.usb);
                    return Err(e);
                }
                let log = said_last(&vm.qemu_log(), 15);
                if let Some(every) = every_driver_after(&log, ctx, &inv) {
                    let line = format!(
                        "the graphics library found no GPU it can use: {AGAIN} with every Vulkan \
                         driver loaded, so that it can take another GPU"
                    );
                    progress(&line);
                    log_again(vm, &line);
                    inv = every;
                    last_ended()?;
                    continue 'start;
                }
                tries += 1;
                let how = ram_refused(&log, vm.config.profile, host);
                if let Some(wait) = retry_after(how, tries) {
                    let line = format!(
                        "Windows did not give the VM its RAM: {AGAIN} in {} s",
                        wait.as_secs()
                    );
                    progress(&line);
                    log_again(vm, &line);
                    std::thread::sleep(wait);
                    continue 'start;
                }
                crate::usb::let_go(&vm.config.usb);
                bail!("{}", exited_message(vm, &log, how, left_copy));
            }
        }
    }
}

/// What a start does with `vm` before it runs QEMU ([`start_after`]), and a script of
/// `reims-ctl command` too ([`prepare_start`]): it refuses where this reims-ctl was updated since
/// it started, where the VM runs, where a restore of it was cut off part way, where another VM
/// runs or is suspended on its files ([`refuse_shared_files`]), and where [`preflight`] refuses;
/// it puts right firmware variables that a kill cut off ([`crate::firmware_vars::put_right`]);
/// it gives back the space its disk's image no longer uses ([`crate::compact::at_start`]); it
/// finds its GPU's driver where the host has it now ([`refind_gpu`]), and adds `extras` for this
/// start alone; and it trims an arm64 VM's auxiliary storage, finishes a first boot left, telling
/// `go` how it went ([`crate::first_boot::finish`]), and makes its kernel patches again where they
/// are gone ([`own_patches`]).
fn ready_to_run(
    vm: &Vm,
    host: Host,
    extras: &StartExtras,
    go: &mut crate::first_boot::Go,
    progress: &mut dyn FnMut(&str),
) -> Result<Ready> {
    // An interface left open across an update would give the VM its own build's kexts and ROM,
    // and start the update's QEMU.
    crate::update::refuse_replaced()?;
    if let Some(p) = pid(vm) {
        if crate::first_boot::left(vm) {
            bail!("{}", first_boot_runs(vm, p));
        }
        bail!("{}", already_runs(vm, p));
    }
    crate::snapshot::refuse_waiting(vm)?;
    refuse_shared_files(vm)?;
    preflight(vm, host)?;
    // What a suspend cut off, or one it came back from, left.
    if crate::suspend::tidy(vm) {
        progress(
            "its last suspend was cut off before its state was whole, so macOS boots: what was \
             unsaved in its open apps is lost",
        );
    }
    crate::snapshot::finish_deletes(vm, progress);
    // What an upgrade and an installer's conversion that were killed left.
    crate::upgrade::tidy(vm);
    crate::create::tidy_installer_part(&vm.dir);
    // Before the firmware reads them: its variables, where a kill cut off their rewriting.
    crate::firmware_vars::put_right(vm, progress)?;
    // Before QEMU opens the disk: give back the space its image holds that the guest no longer
    // uses, where that frees at least what the copy writes.
    let left_copy = crate::compact::at_start(vm, &extras.called_off, progress)
        .map_err(|e| extras.go().err().unwrap_or(e))?;
    // Its GPU's driver where the host has it now, saved where it moved.
    let mut found = vm.clone();
    let kept = found.config.gpu.driver_file.clone();
    let probes = || crate::gpu::probes_with(kept.as_deref());
    refind_gpu(&mut found, host, &probes, progress)?;
    // The frontend's own arguments and environment, for this start alone: after the GPU's
    // move above is saved, so no save a start makes can carry them into vm.toml.
    extras.apply(&mut found.config);
    let vm = &found;
    if vm.config.profile == Profile::VmappleArm64 {
        trim_aux(vm)?;
        crate::first_boot::finish(vm, go, progress)?;
        own_patches(vm, progress)?;
        crate::ambrosia::image()?;
    }
    Ok(Ready {
        vm: found,
        left_copy,
    })
}

/// What [`ready_to_run`] gives a start: the VM as it starts, and whether it found a compacted copy
/// of its disk that an earlier start left ([`crate::compact::at_start`]).
struct Ready {
    vm: Vm,
    left_copy: bool,
}

/// What a script of `reims-ctl command` runs before its QEMU, through `reims-ctl
/// __prepare-start`, after the [`prepare`] a start runs first: what a start does before it runs
/// QEMU ([`ready_to_run`]), with `extras`, the `--extra-args` and `--env` the script was written
/// with; the stop where the command the start would run now is not the one the script was
/// written from, `written_from` ([`script_is_current`]); and its QEMU log begun as a start begins
/// it, with `command`, the script's QEMU command and its environment ([`begin_script_log`]). The
/// script then runs QEMU in its own process, its output going to that log: so QEMU runs in no
/// systemd user scope of its own, which a start gives it ([`launch`]), and nothing waits on an
/// arm64 VM's first boot. The VM is held ([`hold_to_start`]) until this returns.
pub fn prepare_start(
    vm: &Vm,
    host: Host,
    headless: bool,
    extras: &StartExtras,
    written_from: &str,
    command: &Invocation,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    let _held = hold_to_start(vm, progress)?;
    let asked = AskedDriver::new(vm, host, extras);
    let ready = ready_to_run(vm, host, extras, &mut |_, _| Ok(()), progress)?;
    let vm = &ready.vm;
    let ctx = Ctx {
        headless,
        ..context(vm, host, Purpose::Boot, asked)?
    };
    script_is_current(vm, &qemu::invocation(vm, &ctx)?, written_from, headless)?;
    // A VM asking for more vCPUs than this host has gets the host's count, said as a start says
    // it.
    let threads = crate::engine::threads(host, ctx.engine.as_deref(), ctx.host_cpus);
    if let Some(note) = crate::create::cpus_note(vm.config.cpus, threads) {
        progress(&format!("the VM {note}"));
    }
    // The markers that keep the host's usbmuxd off the VM's iOS devices, before QEMU takes them.
    crate::usb::hold_ios(Some(vm), &[]);
    begin_script_log(vm, qemu::headless(vm, &ctx), command)
}

/// What a script of `reims-ctl command` is written from, which its `__prepare-start` sets against
/// the same taken then ([`script_is_current`]): the form of `command`, the command a start of `vm`
/// runs ([`command_form`]); then each of `vm`'s settings by its key in vm.toml, a table's as
/// `table.key`, with the first 8 hex digits of its value's SHA-256. KEY=VALUE, comma-separated.
pub fn script_inputs(vm: &Vm, command: &Invocation) -> String {
    let mut inputs = vec![format!("command={}", command_form(command))];
    let table = toml::to_string(&vm.config)
        .ok()
        .and_then(|t| t.parse::<toml::Table>().ok())
        .unwrap_or_default();
    for (key, value) in &table {
        match value {
            toml::Value::Table(t) => {
                for (k, v) in t {
                    inputs.push(format!("{key}.{k}={}", sha256_hex(&v.to_string(), 8)));
                }
            }
            v => inputs.push(format!("{key}={}", sha256_hex(&v.to_string(), 8))),
        }
    }
    inputs.join(",")
}

/// The form of `command`, the command a start runs, in a script's inputs ([`script_inputs`]):
/// the first 16 hex digits of the SHA-256 of its program, its arguments, and the variables it
/// sets and removes. reims-ctl's version is no part of it: an update that changes nothing of
/// the command leaves a script's form as it was.
fn command_form(command: &Invocation) -> String {
    let env = command.env.iter().map(|(k, v)| format!("{k}={v}"));
    let env: Vec<String> = env.collect();
    let form = format!(
        "{}\x01{}\x01{}\x01{}",
        command.program.to_string_lossy(),
        command.args.join("\0"),
        env.join("\0"),
        command.unset.join("\0")
    );
    sha256_hex(&form, 16)
}

/// The first `n` hex digits of `s`'s SHA-256.
fn sha256_hex(s: &str, n: usize) -> String {
    use sha2::{Digest, Sha256};
    let hex: String = Sha256::digest(s.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    hex[..n].to_string()
}

/// Whether a script of `reims-ctl command` written from `written_from` ([`script_inputs`]) still
/// runs what a start of `vm` runs now, `now`: Ok where the command's form is the one it was
/// written from, whatever else changed, so a script whose QEMU command its user changed runs as
/// changed, for that command is never read here; else the stop, naming each of the VM's settings
/// that changed since ([`stale_script`]), as a headless start's where `headless`.
pub fn script_is_current(
    vm: &Vm,
    now: &Invocation,
    written_from: &str,
    headless: bool,
) -> Result<()> {
    let (then, current) = (inputs(written_from), inputs(&script_inputs(vm, now)));
    if then.get("command") == current.get("command") {
        return Ok(());
    }
    let keys: std::collections::BTreeSet<&String> = then.keys().chain(current.keys()).collect();
    let changed: Vec<&str> = keys
        .into_iter()
        .filter(|k| *k != "command" && then.get(*k) != current.get(*k))
        .map(String::as_str)
        .collect();
    bail!("{}", stale_script(vm.name(), headless, &changed))
}

/// A script's inputs ([`script_inputs`]), by name.
fn inputs(written: &str) -> std::collections::BTreeMap<String, String> {
    let pairs = written.split(',').filter_map(|kv| kv.split_once('='));
    pairs.map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// Why a script of `reims-ctl command` doesn't start the VM `name`: the command a start runs has
/// changed since the script was written, with the settings `changed` since, by key, its OpenCore
/// image's named as such; and how to get a new one, headless where `headless`.
fn stale_script(name: &str, headless: bool, changed: &[&str]) -> String {
    let settings: Vec<String> = changed
        .iter()
        .map(|k| match *k {
            "q35.opencore" => format!("{k} (its OpenCore image)"),
            _ => k.to_string(),
        })
        .collect();
    let settings = settings.join(", ");
    let these = if settings.is_empty() {
        String::new()
    } else {
        format!(" These settings of {name}'s changed: {settings}.")
    };
    let headless = if headless { " --headless" } else { "" };
    format!(
        "this script was not run: the command reims-ctl start runs for {name} has changed since \
         the script was printed.{these} Run `reims-ctl command {name}{headless}` to print a new \
         script, then make your own edits to it again."
    )
}

/// The line a script of `reims-ctl command` writes into the VM's QEMU log after the start line
/// ([`begin_script_log`]).
const SCRIPT_START: &str =
    "reims-ctl: a script of reims-ctl command starts this QEMU, in the script's own process";

/// Readies `vm`'s directory for a script's run of `command` as a start readies it
/// ([`prepare_run`]), and writes the head a start writes into its QEMU log: the start line
/// ([`start_line`]), the line of a headless start where `headless` ([`HEADLESS_START`]),
/// [`SCRIPT_START`], and the command, before the line that ends the head.
fn begin_script_log(vm: &Vm, headless: bool, command: &Invocation) -> Result<()> {
    prepare_run(vm)?;
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(vm.qemu_log())?;
    writeln!(log, "{}", start_line(vm))?;
    if headless {
        writeln!(log, "{HEADLESS_START}")?;
    }
    writeln!(log, "{SCRIPT_START}")?;
    if let Some(monitor) = crate::engine::monitor_line(&command.program, &command.args) {
        writeln!(log, "{monitor}")?;
    }
    log.write_all(command.shell_script("the command").as_bytes())?;
    writeln!(log, "----")?;
    Ok(())
}

/// The line a start writes first into the VM's QEMU log: reims-ctl's version, the VM's name and
/// the host's local time, as a report reads it.
fn start_line(vm: &Vm) -> String {
    format!(
        "reims-ctl {} started {} at {}",
        env!("REIMS_CTL_VERSION"),
        vm.name(),
        now_stamp("%Y-%m-%d %H:%M:%S %z")
    )
}

/// What a start of an arm64 VM whose first boot is left says where QEMU `p` runs it: a QEMU of
/// this reims-ctl's ends as that boot does, and the start that waits on it, or the next, finishes
/// the VM; an older reims-ctl's stays in Ambrosia after that boot, until it is stopped.
fn first_boot_runs(vm: &Vm, p: i32) -> String {
    let name = vm.name();
    if crate::first_boot::waited_on(vm) {
        format!(
            "{name} already runs (pid {p}), in its first boot, whose QEMU ends as that boot does: \
             the start waiting on it finishes the VM then, and where none waits, reims-ctl start \
             {name} does"
        )
    } else {
        format!(
            "{name} already runs (pid {p}), in its first boot: once that boot has reset it into \
             its firmware (Ambrosia's \"can't read the boot objects\"), stop it (reims-ctl stop \
             {name}), and its next start finishes that boot"
        )
    }
}

/// What a start's QEMU did while [`came_up`] waited for it.
#[derive(Debug, PartialEq, Eq)]
enum CameUp {
    /// It runs, with this pid: QMP answered, or its pid file still named it at [`START_WAIT`].
    Running(i32),
    /// Another QEMU runs the VM, with this pid, which its pid file names.
    Another(i32),
    /// It exited: its pid file named it, then no running QEMU; or its process ended without
    /// writing it; or it wrote none within [`PID_FILE_WAIT`], where its process can't be watched.
    Exited,
    /// Its process runs, and wrote no pid file within [`START_WAIT`].
    NotStarted,
}

/// How long a start waits for QEMU's QMP to answer.
const START_WAIT: Duration = Duration::from_secs(60);

/// How long a start waits for QEMU's pid file where it cannot tell whether QEMU's process runs
/// ([`crate::os::Detached::watched`]).
const PID_FILE_WAIT: Duration = Duration::from_secs(10);

/// Waits up to [`START_WAIT`] for a start's QEMU, looking every 150 ms: it runs once `answers`
/// (its QMP socket takes a client) while `pid` (what its pid file names, as [`pid`] reads it)
/// names a running QEMU. It has exited where its pid file named it and then none; where its
/// process, `launched`, has ended with none written, as QEMU's does where it cannot set up what an
/// option asks, a host port to forward among them; and where none is written within
/// `unwatched`, [`PID_FILE_WAIT`], and that process can't be watched. One that lives is waited for,
/// as QEMU can take longer than that to load from a slow disk. Each end is looked at once more 200 ms later, for a pid file written
/// meanwhile. A pid file that names another running QEMU than `launched` is that one's, and
/// `launched`, which can't take the file's lock from it, ends by itself.
fn came_up(
    pid: &dyn Fn() -> Option<i32>,
    answers: &dyn Fn() -> bool,
    launched: &crate::os::Detached,
    unwatched: Duration,
) -> CameUp {
    let start = Instant::now();
    let mut seen = false;
    loop {
        if let Some(p) = pid() {
            seen = true;
            if !launched.may_be(p) {
                return CameUp::Another(p);
            }
            if answers() {
                return CameUp::Running(p);
            }
        } else if seen || launched.ended() || !launched.watched() && start.elapsed() > unwatched {
            // QEMU wrote its pid file and exited, exited without writing it, or never wrote it.
            std::thread::sleep(Duration::from_millis(200));
            if pid().is_none() {
                return CameUp::Exited;
            }
        }
        if start.elapsed() > START_WAIT {
            return match pid() {
                Some(p) => CameUp::Running(p),
                None => CameUp::NotStarted,
            };
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

/// What a start says as it runs QEMU once more, after a try that ended, in the line it writes to
/// QEMU's log ([`log_again`]).
pub(crate) const AGAIN: &str = "starting it once more";

/// Writes `line`, which holds [`AGAIN`], into `vm`'s QEMU log after the try that ended, so that
/// what reads the log sees one start that goes on, not a QEMU that crashed ([`stopped`]).
pub(crate) fn log_again(vm: &Vm, line: &str) {
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(vm.qemu_log());
    if let Ok(mut log) = log {
        let _ = writeln!(log, "reims-ctl: {line}");
    }
}

/// `inv`, a start's command that `ctx` has load one Vulkan driver alone ([`Ctx::gpu_driver`]) or
/// all but NVIDIA's ([`Ctx::without_nvidia`]), with every driver loaded, where `log`, the tail of
/// QEMU's log of that start, shows the library opened no GPU: the VM's GPU does not meet what the
/// library asks of one, which reims-ctl cannot tell, and no other GPU was there to take, as the
/// library takes one where every driver is loaded. None for a command that already loads every
/// driver, or drivers the VM or the user names.
pub fn every_driver_after(log: &str, ctx: &Ctx, inv: &Invocation) -> Option<Invocation> {
    let own = ctx.gpu_driver.as_deref().map(Path::to_string_lossy);
    let limits = |(k, v): &(String, String)| {
        let alone = ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"].contains(&k.as_str());
        (alone && own.as_deref() == Some(v.as_str()))
            || (ctx.without_nvidia && (k.as_str(), v.as_str()) == crate::gpu::WITHOUT_NVIDIA)
    };
    if !log.contains(NO_GPU_OPENED) || !inv.env.iter().any(limits) {
        return None;
    }
    let mut every = inv.clone();
    every.env.retain(|e| !limits(e));
    Some(every)
}

/// The code in the line the library writes on stderr where it opens no GPU: no device the loader
/// lists meets what it asks of one. It is the library's name (`RtRefusal::NoDevice`'s, in
/// reims-vgpu-vulkan's `rt_platform::unbuilt`), whose tests hold this constant to it.
const NO_GPU_OPENED: &str = "rt-refused-no-device";

/// What that line says instead where the host has no Vulkan driver the loader finds: ash's words
/// for `VK_ERROR_INCOMPATIBLE_DRIVER`, to which the same tests hold this.
const NO_DRIVER: &str = "Unable to find a Vulkan driver";

/// How long a start waits before it runs QEMU once more, after its `tries`th try ended `how`
/// ([`ram_refused`]): [`COMMIT_RETRY`] after a first try Windows refused the VM's RAM
/// or what goes with it ([`RamRefused::commits`]); otherwise no more tries, and a second refusal among them ends the
/// start with [`memory_note`]. A user's start refused so worked when it was run again 29 s
/// later, as what Windows can commit grows where it grows a page file it manages.
pub fn retry_after(how: Option<RamRefused>, tries: u32) -> Option<Duration> {
    (how.is_some_and(RamRefused::commits) && tries == 1).then_some(COMMIT_RETRY)
}

/// How long a start Windows refused the VM's RAM waits before it runs QEMU once more
/// ([`retry_after`]).
pub const COMMIT_RETRY: Duration = Duration::from_secs(10);

/// How a [`stop`] left the VM off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Off {
    /// macOS shut down, or the VM was off, or its state is saved ([`crate::suspend`]).
    Shut,
    /// Its power was cut: macOS did not shut down.
    Cut,
}

/// Stops the VM: macOS's Control-Option-Command-Power on the USB keyboard ("quit all apps, then
/// shut down", which asks about unsaved documents), then, a third of `timeout` in, the machine's
/// power button (ACPI's on q35) and the guest's stop request ([`request_stop`]), and at `timeout` a
/// power-off; with `force`, the power-off at once. With no `timeout` it waits until the guest shuts
/// down, the button a third of [`DEFAULT_STOP_TIMEOUT`] in, and never powers the VM off: where
/// neither the keys nor the button reach the guest, it ends with an error instead. `progress` hears
/// each step, a request that did not reach the guest with QMP's answer.
///
/// The keys come first: they shut a macOS 26.7.2 guest down within 20 s (2026-11-07, Radeon 780M
/// host), asking about unsaved documents, which the stop request skips. Neither they nor the
/// button shut down a guest whose Setup Assistant is open, which macOS opens once on a Mac it has
/// not run on (`create`'s note, `new_mac_note`) and on a fresh install's first boots; the stop
/// request does, from the boot after the guest's drivers wrote its job. A guest whose drivers do
/// not take the request (older drivers) gets the keys and the button alone, as
/// before it, and its stop ends in the power-off, saying why it may have come; where nothing
/// reached the guest, it says that instead ([`UNASKED`]), since no question in the guest held
/// anything up. A stop with no `timeout` sends no request: it waits for the guest, its save
/// prompts among it, as long as that takes.
///
/// Where QEMU does not take the keys ([`qmp::untaken`]), as while another program's client holds its
/// socket, the guest runs on unasked: a stop with a `timeout` sends them again each [`ASK_AGAIN`],
/// and nothing else before them, for up to twice the `timeout`, and the guest has the whole
/// `timeout` from when they are taken. One with none ends with an error.
///
/// An arm64 VM in its first boot ([`crate::first_boot::left`]) gets neither: the stop powers the
/// VM off at once, saying that its next start finishes what that boot did, and with no
/// `timeout`, which powers nothing off, ends at once with an error saying the same. A stop there
/// once waited out its timeout in Ambrosia, where an older reims-ctl's QEMU stays after that
/// boot's reset, and blamed a question in the guest ([`NO_SHUTDOWN`]).
///
/// So does a stop with no `timeout` of a VM whose guest stands still ([`paused`]), as where the
/// host's disk is full or does not answer, or QMP paused it, and does not run to shut down: it
/// asks QMP first, sending no keys, which the guest would read once resumed, and every
/// [`PAUSE_LOOK`] while it waits, and ends with an error saying why, and the ways on. A stop with
/// a `timeout` waits it out as for any guest that does not shut down, then powers the VM off,
/// saying that it stood still ([`STOOD_STILL`]) or, on a full disk, what that loses.
///
/// A VM whose control socket is gone, as after a cleaner of temporary files took it, can be asked
/// nothing: a stop of it, with a `timeout` or none, ends within [`SOCKET_WAIT`] with an error
/// ([`unreachable()`]) and leaves it running, as waiting the `timeout` out would power off a guest
/// that nothing asked to shut down. The first boot's stop, which asks the guest nothing, is as ever.
///
/// A VM the host's hypervisor failed on ([`Paused::Failed`]) can't shut down, nor run on: a stop
/// of it, with a `timeout` or none, says so and powers it off at once.
///
/// A stop of a VM that is being suspended waits for the suspend, which ends the VM once it is saved,
/// whatever its `timeout` ([`crate::suspend::end_with`]); with `force` it gives the save up and ends
/// the VM, saying that the save was not finished.
///
/// A VM whose suspend was cut off stands still, and could not shut down: it runs on first
/// ([`resume`]), and is then asked to. Where its state was already whole it is powered off, and
/// stays suspended.
///
/// Where it ends the VM without macOS having shut down, it says so ([`Off::Cut`]), which
/// `reims-ctl stop` exits with a status of its own for.
///
/// Stopped or not, the markers that keep the host's usbmuxd off the VM's iOS devices go where no
/// running VM has them, and the host's drivers take the USB devices that a QEMU that had to be
/// killed gave no driver back ([`crate::usb::let_go`]).
pub fn stop(
    vm: &Vm,
    force: bool,
    timeout: Option<Duration>,
    progress: impl FnMut(&str),
) -> Result<Off> {
    let mut progress = progress;
    let saving = running(vm) && crate::suspend::under_way(vm);
    if saving && !force {
        return crate::suspend::end_with(vm, &mut progress);
    }
    if saving {
        // One stuck in its save, on a disk that takes nothing, answers no quit and holds a SIGTERM
        // until the save ends.
        if !crate::suspend::give_up(vm, &mut progress)
            && let Some(p) = pid(vm)
            && let Some(end) = crate::os::ENDS.last()
        {
            let qemu = Qemu::of(vm, p);
            qemu.end(end);
            qemu.ends_in(end_wait(end, true));
        }
    }
    let mode = if force {
        StopMode::Force
    } else {
        StopMode::Normal
    };
    let stopped = stop_qemu(vm, mode, timeout, &mut progress);
    if saving && stopped.is_ok() {
        progress(crate::suspend::given_up(vm));
    }
    crate::usb::let_go(&vm.config.usb);
    stopped
}

/// Asks macOS to shut down as [`stop`] does, and never powers the VM off: where macOS has not shut
/// down within `timeout`, or can't, it ends with an error and leaves the VM as it is. So it does at
/// once with a VM that is being suspended or whose suspend was cut off, and with one in its first
/// boot ([`crate::first_boot::left`]).
pub fn stop_without_power_off(
    vm: &Vm,
    timeout: Option<Duration>,
    progress: impl FnMut(&str),
) -> Result<Off> {
    if running(vm) && (crate::suspend::under_way(vm) || crate::suspend::cut_off(vm)) {
        bail!(
            "{} is being suspended, or its suspend was cut off: this stop left it as it is",
            vm.name()
        );
    }
    let stopped = stop_qemu(vm, StopMode::NoPowerOff, timeout, progress);
    crate::usb::let_go(&vm.config.usb);
    stopped
}

/// What a stop may do to the VM.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StopMode {
    /// Ask macOS to shut down, and power the VM off where it doesn't.
    Normal,
    /// Power it off at once.
    Force,
    /// Ask alone.
    NoPowerOff,
}

/// Asks the guest to shut down, as [`stop`] does, and waits up to `timeout` until it has, over one
/// connection to QEMU: on a second one it could miss that macOS restarted, and ask the next boot to
/// shut down. It asks nothing more once the guest is no longer the one it asked first, or once it
/// can't tell whether QEMU took a request. QEMU answers nobody else meanwhile.
fn watch_guest_stop(
    sock: &Path,
    keys: serde_json::Value,
    timeout: Duration,
    progress: &mut impl FnMut(&str),
) -> Result<()> {
    let mut q = qmp::Qmp::connect(sock, qmp::ANSWER)?;
    let running = |q: &mut qmp::Qmp| -> Result<bool> {
        // The events that came since the last answer, and the state, which has a pause from before
        // this connection too.
        if q.wait_for_guest_stop(Duration::from_millis(1))? {
            return Ok(false);
        }
        let status = q.execute("query-status", None);
        if q.wait_for_guest_stop(Duration::from_millis(1))? {
            return Ok(false);
        }
        let status = status?;
        if status["status"] != "running" || status["running"] != true {
            bail!("macOS stands still");
        }
        Ok(true)
    };
    if !running(&mut q)? {
        return Ok(());
    }
    let sent = q.execute("send-key", Some(keys));
    if q.wait_for_guest_stop(Duration::ZERO)? {
        return Ok(());
    }
    let asked = match sent {
        Ok(_) => {
            progress(KEYS_SENT);
            true
        }
        Err(e) if q.command_refused() => {
            progress(&keys_unsent(&e));
            false
        }
        Err(e) => return Err(e),
    };
    // As in any stop: the button a third of the timeout in, so that a desktop asks about unsaved
    // work first, and at once only where QEMU refused the keys.
    let button_at = timeout / 3;
    let mut waited = crate::work::Waited::new();
    let mut button = false;
    let mut requested = false;
    loop {
        let spent = waited.look();
        if spent >= timeout && button && requested {
            bail!("macOS did not shut down in {} s", timeout.as_secs_f64());
        }
        if !button && (!asked || spent >= button_at) {
            if !running(&mut q)? {
                return Ok(());
            }
            button = true;
            let pressed = q.execute("system_powerdown", None);
            if q.wait_for_guest_stop(Duration::ZERO)? {
                return Ok(());
            }
            match pressed {
                Ok(_) => progress("still running: pressed its power button"),
                Err(e) if q.command_refused() => progress(&button_unsent(&e, asked)),
                Err(e) => return Err(e),
            }
        }
        if !requested && spent >= button_at {
            if !running(&mut q)? {
                return Ok(());
            }
            requested = true;
            let request = q.set_display(STOP_REQUEST_PROPERTY, json!(true));
            if q.wait_for_guest_stop(Duration::ZERO)? {
                return Ok(());
            }
            match request {
                Ok(()) => progress(REQUESTED),
                Err(_) if q.command_refused() => {}
                Err(e) => return Err(e),
            }
        }
        let due = if requested { timeout } else { button_at };
        let left = due.saturating_sub(waited.look());
        if q.wait_for_guest_stop(left.min(Duration::from_millis(300)))? {
            return Ok(());
        }
    }
}

/// [`stop`]'s work on QEMU.
fn stop_qemu(
    vm: &Vm,
    mode: StopMode,
    timeout: Option<Duration>,
    mut progress: impl FnMut(&str),
) -> Result<Off> {
    let Some(p) = pid(vm) else {
        progress("not running");
        return Ok(Off::Shut);
    };
    let qemu = Qemu::of(vm, p);
    let sock = vm.qmp_socket();
    let force = mode == StopMode::Force;
    let no_power_off = mode == StopMode::NoPowerOff;
    let first_boot = !force && crate::first_boot::left(vm);
    if no_power_off && first_boot {
        bail!("{}: this stop left it as it is", first_boot_stop(vm));
    }
    if first_boot && timeout.is_none() {
        bail!(
            "{}, and a stop with no timeout would wait for a shutdown that boot may never make: a \
             forced stop powers it off, and reims-ctl start {} then finishes what that boot did",
            first_boot_stop(vm),
            vm.name()
        );
    }
    if !force && !first_boot && !has_socket(vm, &qemu) {
        if !qemu.ended() {
            bail!(unreachable(vm));
        }
        progress("shut down");
        return Ok(Off::Shut);
    }
    if !force && crate::suspend::cut_off(vm) && matches!(paused(vm, PAUSE_WAIT), Ok(Some(_))) {
        if crate::suspend::saved(vm) {
            progress("it is suspended, its state whole: ending its QEMU");
            return qemu.power_off(vm, &mut progress).map(|()| Off::Shut);
        }
        progress("a suspend of it was cut off, and its guest stands still: resuming it first");
        if let Err(e) = resume(vm) {
            progress(&format!("{e:#}"));
        }
    }
    // Whether nothing asked has reached the guest.
    let mut unasked = false;
    // Whether the hypervisor failed on it, so no guest runs on to shut down: asked first, and by a
    // stop with no timeout as it waits. Such a stop ends where the guest stands still for another
    // reason, as it would wait for good, and it powers nothing off. A QMP socket that does not
    // answer says nothing of either.
    let failed = || match paused(vm, PAUSE_WAIT) {
        Ok(Some(why)) if no_power_off => {
            bail!(
                "{}'s guest stands still, so it cannot shut down, and this stop left it as it is: \
                 {}",
                vm.name(),
                why.explain(vm)
            )
        }
        Ok(Some(Paused::Failed)) => Ok(true),
        Ok(Some(why)) if timeout.is_none() => Err(anyhow::Error::msg(why.unstopped(vm))),
        _ => Ok(false),
    };
    if !force && !first_boot && failed()? {
        progress(FAILED);
        return qemu.power_off(vm, &mut progress).map(|()| Off::Cut);
    }
    if !force && !first_boot {
        let chord: Vec<_> = ["ctrl", "alt", "meta_l", "power"]
            .iter()
            .map(|k| json!({ "type": "qcode", "data": k }))
            .collect();
        let keys = json!({ "keys": chord, "hold-time": 200 });
        if let Some(limit) = timeout.filter(|_| no_power_off) {
            watch_guest_stop(&sock, keys, limit, &mut progress).map_err(|e| {
                let left = match qemu.ended() {
                    true => "It is off",
                    false => "This stop left the VM as it is",
                };
                anyhow!("{}: {e:#}. {left}", vm.name())
            })?;
            progress(ENDING);
            if !qemu.ends_in(crate::os::QUIT_WAIT) {
                bail!("macOS in {} is off, but QEMU has not ended yet", vm.name());
            }
            progress("shut down");
            return Ok(Off::Shut);
        }
        let send_keys = || qmp::run(&sock, "send-key", Some(keys.clone()));
        // QEMU may take nothing yet ([`qmp::untaken`]): the keys, whose shutdown asks what to do with
        // unsaved work, are then sent alone until it does, and the guest's time starts from there.
        let mut unreached = crate::work::Waited::new();
        let mut told = false;
        let asked = loop {
            let e = match send_keys() {
                Ok(_) => {
                    progress(KEYS_SENT);
                    break Some(true);
                }
                Err(e) => e,
            };
            if !told {
                progress(&keys_unsent(&e));
                told = true;
            }
            if !qmp::untaken(&e) {
                break Some(false);
            }
            let Some(t) = timeout else {
                bail!(
                    "{e:#}: the keys do not reach {}, which runs on; a forced stop powers it off",
                    vm.name()
                );
            };
            if unreached.look_over(ASKS_WAIT) >= t * 2 {
                break None;
            }
            if qemu.ends_in(ASK_AGAIN) {
                progress("shut down");
                return Ok(Off::Shut);
            }
        };
        unasked = asked.is_none();
        let mut waited = crate::work::Waited::new();
        // The stop request goes beside the button a third of a timeout in, never sooner: it
        // skips the save prompts the keys ask, so a desktop gets those first.
        let button_at = timeout.unwrap_or(DEFAULT_STOP_TIMEOUT) / 3;
        let request_at = request_at(timeout);
        let (mut button, mut requested) = (false, false);
        let mut looked = Instant::now();
        while let Some(asked) = asked {
            let spent = waited.look();
            // Never before the button and the request, though a stall on a busy computer passed
            // both their times and the timeout: the guest was to be asked by them too.
            if timeout.is_some_and(|t| spent >= t) && button && requested {
                break;
            }
            if qemu.ended() {
                progress("shut down");
                return Ok(Off::Shut);
            }
            if !vm.pidfile().exists() {
                progress(ENDING);
                if !qemu.ends_in(crate::os::QUIT_WAIT) {
                    if no_power_off {
                        bail!("macOS in {} is off, but QEMU has not ended yet", vm.name());
                    }
                    qemu.power_off(vm, &mut progress)?;
                }
                progress("shut down");
                return Ok(Off::Shut);
            }
            if timeout.is_none() && looked.elapsed() >= PAUSE_LOOK {
                if failed()? {
                    break;
                }
                looked = Instant::now();
            }
            if !button && (!asked || spent >= button_at) {
                button = true;
                match qmp::run(&sock, "system_powerdown", None) {
                    Ok(_) => progress("still running: pressed its power button"),
                    Err(e) if !asked && timeout.is_none() => bail!(
                        "{e:#}: neither the keys nor the power button reach {}, which runs on; \
                         a forced stop powers it off",
                        vm.name()
                    ),
                    // QEMU removes its socket as it ends: the guest did what the keys asked.
                    Err(_) if asked && std::fs::symlink_metadata(&sock).is_err() => {}
                    Err(e) => {
                        progress(&button_unsent(&e, asked));
                        unasked = !asked;
                    }
                }
            }
            if !requested && request_at.is_some_and(|at| spent >= at) {
                requested = true;
                // A refusal (older drivers, another display device, an older QEMU) says nothing:
                // the stop goes on as it did before the request.
                if request_stop(&sock).is_ok() {
                    progress(REQUESTED);
                    unasked = false;
                }
            }
            std::thread::sleep(Duration::from_millis(300));
        }
    }
    if no_power_off {
        if qemu.ended() {
            progress("shut down");
            return Ok(Off::Shut);
        }
        bail!(
            "{} did not shut down: this stop left it as it is",
            vm.name()
        );
    }
    // A VM QEMU paused does not shut down: its guest does not run.
    match paused(vm, PAUSE_WAIT) {
        Ok(Some(Paused::DiskFull(f))) => progress(&f.lost(vm)),
        Ok(Some(Paused::Failed)) if !force => progress(FAILED),
        _ if first_boot => progress(&format!(
            "{}. Powering it off; reims-ctl start {} then finishes what that boot did",
            first_boot_stop(vm),
            vm.name()
        )),
        Ok(Some(_)) if !force => progress(STOOD_STILL),
        _ if unasked => progress(UNASKED),
        _ if !force => progress(NO_SHUTDOWN),
        _ => {}
    }
    qemu.power_off(vm, &mut progress).map(|()| Off::Cut)
}

/// Ends `vm` as the user's session ends or the computer shuts down: macOS is shut down as a stop
/// with the timeout `within` does it ([`stop`]), where it can answer. A guest that can't is waited
/// for no time: one that stands still ([`paused`]), and one with no macOS up yet ([`no_macos_yet`])
/// are powered off at once. One that is being saved ends once it is saved, as at any stop, and one
/// whose save was cut off runs on first.
#[cfg(any(target_os = "linux", all(unix, test)))]
pub fn end_with_session(vm: &Vm, within: Duration, progress: impl FnMut(&str)) -> Result<()> {
    let answers = match paused(vm, PAUSE_WAIT) {
        Ok(Some(Paused::CutOff | Paused::DiskWaits)) | Err(_) => true,
        Ok(Some(_)) => false,
        Ok(None) => !no_macos_yet(vm),
    };
    stop(vm, !answers, Some(within), progress).map(|_| ())
}

/// Whether the running `vm` has no macOS up that could shut down: its graphics driver has not
/// started ([`driver_started`]), and no kernel runs ([`kernel_runs`]). The driver alone would not
/// do: a macOS runs on without one that takes display changes where its OpenCore image holds
/// drivers from before 2026-12-05 that a start could not replace, or where the driver did not
/// start, and shuts down by the keys and the power button as any other. Where QEMU does not say
/// whether a kernel runs, macOS counts as up: a power-off would lose what is unsaved in it.
pub fn no_macos_yet(vm: &Vm) -> bool {
    driver_started(vm) == Some(false) && kernel_runs(vm) == Some(false)
}

/// Whether an operating system's kernel runs in the running x86-64 `vm`, by its first processor's
/// interrupt table ([`kernels_table`]); None where QEMU does not say.
fn kernel_runs(vm: &Vm) -> Option<bool> {
    let mut q = qmp::Qmp::connect(&vm.qmp_socket(), PAUSE_WAIT).ok()?;
    let asked = json!({ "command-line": "info registers" });
    let said = q.execute("human-monitor-command", Some(asked)).ok()?;
    kernels_table(said.as_str()?)
}

/// Whether the interrupt table that `registers`, QEMU's `info registers` of an x86-64 processor,
/// has (`IDT=`, its base and its limit) is a kernel's: in the upper half of the address space,
/// where macOS maps its kernel, and keeps the table while an app runs too. The firmware, OpenCore
/// and macOS's boot loader run on the firmware's table, in the low 4 GiB.
///
/// **Measured** (2026-12-27, KVM, two looks a second): of macOS 26.7.2 with its drivers of
/// 2026-11-07, 4 looks before its kernel had the low table and the 105 after them, to its end, the
/// high one; a VM with an empty disk had the low one in all 50.
fn kernels_table(registers: &str) -> Option<bool> {
    let table = registers.lines().find_map(|l| l.strip_prefix("IDT="))?;
    let base = u64::from_str_radix(table.split_whitespace().next()?, 16).ok()?;
    Some(base >> 63 == 1)
}

/// Whether macOS's kernel has started the graphics driver in the running `vm`, which takes the
/// display changes (reims-graphics-pci's `display-changes`) as it starts, and lets them go at a
/// reset: before that the VM is at its firmware, OpenCore's picker or the kernel's start. Drivers
/// from before that look as if they had not started ([`no_macos_yet`]). `None` where the device
/// can't tell: an arm64 VM's, whose displays have no connected state, VMware SVGA's, an older
/// QEMU's, and a QEMU that does not answer.
pub fn driver_started(vm: &Vm) -> Option<bool> {
    let mut q = qmp::Qmp::connect(&vm.qmp_socket(), PAUSE_WAIT).ok()?;
    if q.display("connected").ok()?.as_u64()? == 0 {
        return None;
    }
    q.display("display-changes").ok()?.as_bool()
}

/// How long a stop looks for the VM's control socket: QEMU makes it a moment after its pid file as
/// it starts, and removes it a moment before it ends.
const SOCKET_WAIT: Duration = Duration::from_secs(5);

/// Whether the control socket of `vm`, whose QEMU is `qemu`, is there, within [`SOCKET_WAIT`], or
/// until `qemu` ends.
fn has_socket(vm: &Vm, qemu: &Qemu) -> bool {
    let there = || std::fs::symlink_metadata(vm.qmp_socket()).is_ok();
    until(SOCKET_WAIT, || there() || qemu.ended()) && there()
}

/// What a stop says of a running VM whose control socket is gone: where it was, and the two ways
/// to stop the VM.
fn unreachable(vm: &Vm) -> String {
    format!(
        "{} runs on, but its control socket, {}, is gone, so reims-ctl can't ask it to shut down. \
         Shut macOS down from inside it (Apple menu, Shut Down), which keeps your work; a forced \
         stop powers it off",
        vm.name(),
        crate::paths::tilde(&vm.qmp_socket())
    )
}

/// The display device's property whose set to true asks the guest to shut down (QEMU's
/// reims-graphics-pci `x-stop-request`, the library's `rvg_graphics_device_request_stop`).
const STOP_REQUEST_PROPERTY: &str = "x-stop-request";

/// What a stop says once QEMU took the keys that ask the guest to shut down.
pub const KEYS_SENT: &str = "asked the guest to shut down (Control-Option-Command-Power)";

/// What a stop says once the guest is off and QEMU has yet to end: QEMU removes its pid file as its
/// exit ends (`qemu_unlink_pidfile`, its system/vl.c), and on Windows its process can take many
/// seconds more to go ([`crate::os::QUIT_WAIT`]). Nothing is left for a person to do or to lose.
pub const ENDING: &str = "macOS is off; QEMU is still closing";

/// How long a stop none of whose requests QEMU took waits before it asks again.
const ASK_AGAIN: Duration = Duration::from_millis(if cfg!(test) { 200 } else { 5000 });

/// The longest one turn of a stop takes that sends the keys and is not answered:
/// [`qmp::ANSWER`] for the connection and for QEMU's greeting, and [`ASK_AGAIN`].
const ASKS_WAIT: Duration = Duration::from_secs(25);

/// What a stop says once the guest's drivers took its request to shut down.
pub const REQUESTED: &str = "asked it to shut down through reims-vgpu's drivers too";

/// When a stop with `timeout` asks the guest's drivers to shut it down ([`request_stop`]): a third
/// of the timeout in, beside the power button; never with no timeout, which waits for the guest,
/// its save prompts among it, as long as that takes.
fn request_at(timeout: Option<Duration>) -> Option<Duration> {
    timeout.map(|t| t / 3)
}

/// How long a stop of `vm` waits for a guest that asks the person about unsaved work, before it is
/// told to shut down without asking ([`request_at`]), or, on VMware SVGA, whose guest can't be told,
/// is powered off; None where it waits as long as that takes.
pub fn told_after(vm: &Vm) -> Option<Duration> {
    let timeout = vm.config.stop_timeout();
    match vm.config.graphics().library() {
        true => request_at(timeout),
        false => timeout,
    }
}

/// Asks the guest on QMP's `sock` to shut down through its display device: the reims-graphics
/// device posts the request to the guest's kext, and a launchd job RgfxGate writes runs
/// macOS's own `/sbin/shutdown -h now`, which Setup Assistant does not hold up
/// (docs/graphics-kext/design.md, "The stop request"). QMP's error where the guest's drivers do
/// not take the request (older drivers), the device is VMware SVGA, or QEMU
/// predates the property.
pub fn request_stop(sock: &Path) -> Result<()> {
    qmp::Qmp::connect(sock, qmp::ANSWER)?.set_display(STOP_REQUEST_PROPERTY, json!(true))
}

/// What a stop says of an arm64 VM in its first boot ([`crate::first_boot::left`]): what that
/// boot does.
fn first_boot_stop(vm: &Vm) -> String {
    format!(
        "{} is in its first boot, in which macOS makes its Data volume and then resets the VM",
        vm.name()
    )
}

/// What a stop says where its keys did not reach the guest: that, and why, `e` with its causes.
fn keys_unsent(e: &anyhow::Error) -> String {
    format!("Control-Option-Command-Power did not reach the guest: {e:#}")
}

/// What a stop says where its power button did not reach the guest: that, and why, `e` with its
/// causes; after keys that did not reach it either (`asked` false), "either".
fn button_unsent(e: &anyhow::Error, asked: bool) -> String {
    if asked {
        format!("the power button did not reach the guest: {e:#}")
    } else {
        format!("the power button did not reach it either: {e:#}")
    }
}

/// What a stop says as it powers off a guest that did not shut down in its timeout. It names each
/// thing that can hold a shutdown up, as the host can't see which one did: macOS's installer and
/// Recovery among them, where no one is logged in to take the keys and the job that carries out
/// the stop request isn't there.
pub const NO_SHUTDOWN: &str = "the guest did not shut down in time (a question about an unsaved \
     document, a locked screen, or Setup Assistant, which macOS opens once on a new Mac, can hold \
     it up: look in the VM's window; macOS's installer and Recovery may not take the request at \
     all): powering off";

/// What a stop says as it powers off a guest that stands still ([`paused`]): no question in it held
/// the shutdown up, as [`NO_SHUTDOWN`] has it.
pub const STOOD_STILL: &str = "the guest stands still, so it could not shut down: powering off";

/// What a stop says as it powers off a guest that neither its keys nor its power button reached:
/// nothing in the guest held a shutdown up, as [`NO_SHUTDOWN`] has it, since none was asked for.
pub const UNASKED: &str = "neither the keys nor the power button reached the guest, so nothing \
     asked it to shut down: powering off";

/// What a stop says as it powers off a VM the host's hypervisor failed on ([`Paused::Failed`]).
pub const FAILED: &str = "this computer's hypervisor could not go on with it, so its guest can't \
     shut down: powering off";

/// Ends the QEMU `p` of `vm` once a suspend has written the VM's state: its guest stands still, so
/// nothing is lost however QEMU ends ([`power_off`]).
pub fn end_saved(vm: &Vm, p: i32) -> Result<()> {
    let ended = power_off(vm, p, &mut |_: &str| {});
    crate::usb::let_go(&vm.config.usb);
    ended.with_context(|| {
        format!(
            "{} is suspended, but its QEMU did not end: end it before the next start",
            vm.name()
        )
    })
}

/// What a stop says of a QEMU that did not take its `quit`, as it goes on to end it.
pub const UNANSWERED: &str = "QEMU does not answer: ending it";

/// [`Qemu::power_off`], of the QEMU `p` of `vm`.
fn power_off(vm: &Vm, p: i32, progress: &mut impl FnMut(&str)) -> Result<()> {
    Qemu::of(vm, p).power_off(vm, progress)
}

impl Qemu {
    /// Powers `vm`, whose QEMU it is, off: QMP's `quit`, then, where QEMU has not ended
    /// [`crate::os::QUIT_WAIT`] on, each of [`crate::os::ENDS`] in turn, each followed by its wait
    /// ([`end_wait`]). A QEMU that did not answer took no `quit`: it is told, and an end QEMU takes as
    /// one follows at once.
    fn power_off(&self, vm: &Vm, progress: &mut impl FnMut(&str)) -> Result<()> {
        let quit = qmp::run(&vm.qmp_socket(), "quit", None);
        let unanswered = quit.as_ref().is_err_and(qmp::untaken);
        let quit = quit.is_ok();
        if unanswered {
            progress(UNANSWERED);
        }
        let asks_again = crate::os::ENDS.first().is_some_and(|end| end.quits);
        let wait = match unanswered && asks_again {
            true => Duration::ZERO,
            false => crate::os::QUIT_WAIT,
        };
        if self.ends_in(wait) {
            progress("powered off");
            return Ok(());
        }
        for end in crate::os::ENDS {
            self.end(end);
            if self.ends_in(end_wait(end, quit)) {
                progress(end.said);
                return Ok(());
            }
        }
        bail!("QEMU (pid {}) did not exit", self.pid)
    }
}

/// How long a stop waits for QEMU to end after `end`, one of [`crate::os::ENDS`], `quit` whether
/// QEMU answered QMP's `quit` before it: [`crate::os::QUIT_WAIT`] after an end QEMU takes as a
/// `quit` (SIGTERM) where QEMU answered none, as while another program's client holds the QMP
/// socket (qmp.rs), since that end begins QEMU's exit; 5 s otherwise, for the OS to end the
/// process.
fn end_wait(end: &crate::os::End, quit: bool) -> Duration {
    if end.quits && !quit {
        crate::os::QUIT_WAIT
    } else {
        Duration::from_secs(5)
    }
}

/// Whether process `p` ended within `t`, of the time the computer was awake.
pub fn wait_gone(p: i32, t: Duration) -> bool {
    until(t, || !alive(p))
}

/// How a start's QEMU ended for want of host memory for the VM's RAM ([`ram_refused`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamRefused {
    /// On Linux, QEMU ended with no error of its own after the command reims-ctl logged (the
    /// log's last line is that command's `----`), as when the kernel ends a process it cannot
    /// give memory.
    Silent,
    /// On Linux, QEMU says its allocation of the RAM failed (`preallocating memory failed`).
    Allocation,
    /// On Windows, QEMU says it cannot set up the RAM (`Cannot set up guest memory 'ram'`): the
    /// section it makes for the RAM is committed whole, which Windows charges to its commit
    /// limit, the host's RAM and page file together, and refuses past it (a 32 GiB VM's start
    /// a user met failed so, with "Failed to CreateFileMapping: Insufficient system resources").
    Commit,
    /// On Windows, the RAM was committed, and what runs the VM's CPU found too little left for itself
    /// ([`crate::engine::NO_MEMORY`]).
    Beside,
}

impl RamRefused {
    /// Whether it was Windows' commit limit.
    fn commits(self) -> bool {
        matches!(self, RamRefused::Commit | RamRefused::Beside)
    }
}

/// Whether `log`, the tail of QEMU's log of a start it did not survive, shows it ended for want
/// of host memory for the VM's RAM, where QEMU takes all of that RAM as it starts
/// ([`Profile::ram_whole_at_start`]); and how.
///
/// No start is refused for the host's memory, and one that leaves the host short of it only says so
/// ([`short_host_note`]): what the host can give is read at one moment
/// ([`crate::os::memory_room_mib`]), and grows past that reading where the kernel can reclaim
/// more than Linux's `MemAvailable` counts or Windows grows a page file it manages, so a check
/// would refuse starts that work (the 32 GiB VM whose RAM Windows refused, [`RamRefused::Commit`],
/// started when it was started again 29 s later). A start that fails names the memory instead
/// ([`memory_note`]), after one more try where Windows refused it ([`retry_after`]).
pub fn ram_refused(log: &str, profile: Profile, host: Host) -> Option<RamRefused> {
    if !profile.ram_whole_at_start(host) {
        return None;
    }
    let says = |s: &str| log.lines().any(|l| l.contains(s));
    if profile.section_ram(host) {
        if says(crate::engine::NO_MEMORY) {
            return Some(RamRefused::Beside);
        }
        return says("Cannot set up guest memory 'ram'").then_some(RamRefused::Commit);
    }
    if log.lines().last().is_some_and(|l| l.trim() == "----") {
        Some(RamRefused::Silent)
    } else {
        says("preallocating memory failed").then_some(RamRefused::Allocation)
    }
}

/// `mib` of memory as the notes on a host's memory say it.
fn gib(mib: u64) -> String {
    match mib % 1024 {
        0 => format!("{} GB", mib / 1024),
        _ => format!("{:.1} GB", mib as f64 / 1024.0),
    }
}

/// The memory a start leaves the host's other programs below which it says so
/// ([`short_host_note`]), in MiB.
const HOST_KEEPS_MIB: u64 = 2048;

/// The host's RAM a VM's graphics took beyond the VM's own on a GPU that shares the CPU's memory,
/// at most, in MiB (measured, docs/known-issues.md, "QEMU uses more memory than you gave the VM").
const GRAPHICS_MIB: u64 = 2560;

/// [`short_host_note`] of `vm` as it starts on `host`, with [`GRAPHICS_MIB`] for its graphics where
/// its GPU shares the CPU's memory ([`crate::gpu::shares_ram`]). The host's GPUs, `gpus`, are asked
/// only where that can matter, as each driver starts for it.
fn short_host_of(
    vm: &Vm,
    host: Host,
    beside_mib: u64,
    free_mib: u64,
    saved: bool,
    gpus: &dyn Fn() -> Vec<crate::gpu::GpuInfo>,
) -> Option<String> {
    let ram = vm.config.memory_mib;
    let note = |graphics| short_host_note(vm.name(), ram, beside_mib, graphics, free_mib, saved);
    let shared = note(GRAPHICS_MIB)?;
    if crate::gpu::shares_ram(vm, host, gpus) {
        Some(shared)
    } else {
        note(0)
    }
}

/// What a start says where the VM's RAM, `memory_mib`, the `beside_mib` that what runs it takes
/// beside that, at most ([`crate::engine::beside_ram_mib`]), and the `graphics_mib` its graphics may
/// take of the host's RAM leave the host less than [`HOST_KEEPS_MIB`] of the memory it can give now,
/// `free_mib` ([`crate::os::memory_free_mib`]), and what to do. The VM starts all the same: a host with swap gives it the RAM, and is slow for
/// it. `reims-ctl set`, which gives a VM less, refuses a suspended one (`saved`). None where the
/// host keeps enough.
pub fn short_host_note(
    name: &str,
    memory_mib: u64,
    beside_mib: u64,
    graphics_mib: u64,
    free_mib: u64,
    saved: bool,
) -> Option<String> {
    let more_mib = beside_mib + graphics_mib;
    let left = free_mib.saturating_sub(memory_mib + more_mib);
    if left >= HOST_KEEPS_MIB {
        return None;
    }
    let ram = format!("{} of RAM", gib(memory_mib));
    let more = gib(more_mib);
    let ram = match (beside_mib, graphics_mib) {
        (0, 0) => ram,
        (_, 0) => format!("{ram} and up to {more} more as it runs"),
        (0, _) => format!("{ram} and up to {more} more for its graphics"),
        (_, g) => format!(
            "{ram} and up to {more} more as it runs, {} of that for its graphics",
            gib(g)
        ),
    };
    let short = match left {
        0 => format!("takes {ram}, and this host has {} free", gib(free_mib)),
        _ => format!("takes {ram}, which leaves this host {} free", gib(left)),
    };
    Some(format!(
        "{name} {short}, so the whole computer may become slow or stop responding: close programs, \
         {}",
        or_less(name, saved)
    ))
}

/// How a VM's RAM is made less, as the notes on a host's memory say it after "close programs".
fn or_less(name: &str, saved: bool) -> String {
    if saved {
        String::from("as its RAM can't change while it is suspended")
    } else {
        format!("or give the VM less with reims-ctl set {name} --memory SIZE")
    }
}

/// What a start says where the VM may commit up to `takes_mib` on Windows
/// ([`crate::engine::commits_mib`]), more than Windows can commit now, `room_mib`
/// ([`crate::os::memory_room_mib`]), and what to do. The VM is started all the same: QEMU ends at once
/// where Windows gives it too little to begin with, and says so ([`ram_refused`]).
pub fn commit_note(name: &str, takes_mib: u64, room_mib: u64, saved: bool) -> Option<String> {
    (room_mib < takes_mib).then(|| {
        format!(
            "{name} may take up to {} of memory, and Windows has {} left to give, its page file \
             included, so the VM may not start, or may run out of memory later: close programs, {}",
            gib(takes_mib),
            gib(room_mib),
            or_less(name, saved)
        )
    })
}

/// What a start adds where QEMU ended for want of host memory for the VM's RAM, `how`
/// ([`ram_refused`]): what the VM needs, what the host can give now, `room_mib`
/// ([`crate::os::memory_room_mib`]), where it says, and what to do. `reims-ctl set`, which gives a
/// VM less, refuses a suspended one (`saved`).
pub fn memory_note(
    name: &str,
    memory_mib: u64,
    room_mib: Option<u64>,
    how: RamRefused,
    saved: bool,
) -> String {
    let need = gib(memory_mib);
    let less = if saved {
        String::from(", as its RAM can't change while it is suspended")
    } else {
        format!(", or give it less with reims-ctl set {name} --memory SIZE")
    };
    let lead = match how {
        RamRefused::Silent => {
            "QEMU ended without an error of its own, as the kernel ends a process it cannot give \
             memory"
        }
        RamRefused::Allocation => "QEMU could not allocate the VM's RAM",
        RamRefused::Commit | RamRefused::Beside => {
            let beside = match how {
                RamRefused::Beside => crate::engine::OWN_LEAST_MIB,
                _ => 0,
            };
            let (what, and) = match beside {
                0 => (format!("its {need} of RAM"), ""),
                _ => (
                    format!(
                        "{need} of RAM and the {} or more that Rootstock takes beside it",
                        gib(beside)
                    ),
                    ", and Rootstock's memory with it,",
                ),
            };
            let commit = format!(
                "Windows did not give {name} {what}: QEMU commits all of a VM's RAM{and} \
                 as it starts, against Windows' commit limit (the host's RAM and page file \
                 together)"
            );
            return match room_mib {
                Some(r) if r >= memory_mib + beside => format!(
                    "{commit}, and Windows can commit {} more now, enough for it, so starting it \
                     again may work. If it does not, close programs to free memory{less}",
                    gib(r)
                ),
                Some(r) => format!(
                    "{commit}, and Windows can commit {} more now. Close programs to free \
                     memory{less}, and start it again",
                    gib(r)
                ),
                None => {
                    format!("{commit}. Close programs to free memory{less}, and start it again")
                }
            };
        }
    };
    let room = room_mib
        .map(|r| format!(", and this host has {} available now", gib(r)))
        .unwrap_or_default();
    format!(
        "{lead}: {name} needs {need} of free memory to start, since QEMU allocates all of its RAM \
         as it starts{room}. Free some{less}"
    )
}

/// What a start says where QEMU exited before it ran: `log`, the tail of QEMU's log, then what
/// the VM's RAM needs where QEMU ended for want of host memory, `how` ([`memory_note`]), the
/// host port where QEMU could not forward one of the VM's ([`forward_note`]), and, where QEMU
/// could not lock the VM's disk and the start found a copy an earlier start's compaction left
/// (`left_copy`, [`crate::compact::at_start`]), that compaction's qemu-img as what may hold it;
/// where the library opened no GPU, that the VM can't run here and what may help; and the way
/// on where a library it loads isn't there ([`crate::install::library_note`]), but for a suspended
/// VM, which comes back on the QEMU it ran on.
fn exited_message(vm: &Vm, log: &str, how: Option<RamRefused>, left_copy: bool) -> String {
    let saved = crate::suspend::saved(vm);
    let mut said = format!("QEMU exited:\n{log}");
    if let Some(how) = how {
        let room = crate::os::memory_room_mib();
        said.push('\n');
        said.push_str(&memory_note(
            vm.name(),
            vm.config.memory_mib,
            room,
            how,
            saved,
        ));
    }
    if let Some((forward, ssh)) = forward_refused(log, &vm.config.network) {
        said.push('\n');
        said.push_str(&forward_note(
            vm.name(),
            &forward,
            ssh,
            bind_now(&forward),
            unprivileged_port_start(),
            saved,
        ));
    }
    if left_copy && disk_lock_refused(log, &vm.disk()) {
        said.push('\n');
        said.push_str(&format!(
            "{}: its disk is locked, which a compaction an earlier start left running may hold: \
             this start found that compaction's unfinished copy beside the disk. Its qemu-img \
             lets go of the disk once it ends",
            vm.name()
        ));
    }
    if log.contains(REPAIR_FAILED) && log.contains("No space left on device") {
        said.push('\n');
        said.push_str(&format!(
            "{}: the host's disk is full. QEMU was cut off when the VM last ran, so it first \
             counts again which parts of the VM's disk image are in use, and that takes a little \
             room. Free space on the disk that holds {}, then start the VM again: nothing in it is \
             lost",
            vm.name(),
            crate::paths::tilde(&vm.disk())
        ));
    }
    if log.contains(NO_GPU_OPENED) || log.contains(NO_DRIVER) {
        said.push('\n');
        said.push_str(&no_gpu_opened(vm.name(), crate::gpu::why_none()));
    }
    let qemu = crate::install::qemu_binary_or_default(vm.config.profile);
    if !saved && let Some(note) = crate::install::library_note(&qemu, log) {
        said.push('\n');
        said.push_str(&note);
    }
    said
}

/// What QEMU ends a start with where it could not count again the clusters of a disk that was
/// killed with its counts not written ([`crate::snapshot::counts_lazily`]; block/qcow2.c), before
/// the system's reason.
const REPAIR_FAILED: &str = "Could not repair dirty image";

/// What a start of the VM `name` says where the library opened no GPU: `closed`
/// ([`crate::gpu::why_none`]) where that is why, else what may help.
fn no_gpu_opened(name: &str, closed: Option<String>) -> String {
    let why = closed.unwrap_or_else(|| {
        "no GPU here has all that VMs need of its Vulkan driver. Install your GPU's own driver, or \
         a newer one, or restart if you have just updated it"
            .into()
    });
    format!(
        "{name} can't run on this computer as it is: {why}. reims-ctl doctor says whether that \
         was enough"
    )
}

/// Whether `log`, the tail of QEMU's log, says QEMU could not take its lock on `disk`: QEMU ends
/// a start so where another process holds the image (`Failed to get "write" lock`, then `Is
/// another process using the image [PATH]?`, block/file-posix.c).
fn disk_lock_refused(log: &str, disk: &Path) -> bool {
    log.contains("Failed to get \"")
        && log
            .split("Is another process using the image [")
            .skip(1)
            .filter_map(|rest| rest.split_once("]?").map(|(p, _)| p))
            .any(|p| Path::new(p).file_name() == disk.file_name())
}

/// The host port a start's QEMU could not forward, from `log`, the tail of its log, as `network`
/// asks for it: its SSH port's forward (true) or one of its forwards. QEMU's user networking ends
/// the start where it cannot bind a `hostfwd`'s host port, naming the rule and not why (`Could not
/// set up host forwarding rule 'tcp:127.0.0.1:2222-:22'`).
pub fn forward_refused(
    log: &str,
    network: &crate::vm::Network,
) -> Option<(crate::vm::Forward, bool)> {
    let (_, rest) = log.split_once("Could not set up host forwarding rule '")?;
    let (rule, _) = rest.split_once('\'')?;
    if let Some(p) = network.ssh_port {
        let ssh = crate::vm::Forward::ssh(p);
        if ssh.hostfwd() == rule {
            return Some((ssh, true));
        }
    }
    let forward = network.forwards.iter().find(|f| f.hostfwd() == rule)?;
    Some((*forward, false))
}

/// What a start adds where QEMU could not forward `forward`'s host port: the port, the VM's
/// setting that takes it (its SSH port where `ssh`), why the host refuses it, from `bound`, a
/// bind of the port made once QEMU had ended ([`bind_now`]; none where none is made), and how to
/// give it another, which `reims-ctl set` refuses a suspended VM (`saved`): that one starts once
/// the port is free. A port another socket holds is that; a bind refused below `unprivileged`,
/// Linux's `net.ipv4.ip_unprivileged_port_start`, is a port that takes a right this user lacks.
pub fn forward_note(
    name: &str,
    forward: &crate::vm::Forward,
    ssh: bool,
    bound: Option<std::io::Result<()>>,
    unprivileged: Option<u16>,
    saved: bool,
) -> String {
    let port = format!(
        "{}:{}:{}",
        forward.protocol.as_str(),
        forward.bind.addr(),
        forward.host_port
    );
    let taker = if ssh {
        "its SSH port".to_string()
    } else {
        format!("its forward {}", forward.hostfwd())
    };
    let why = match bound {
        None => String::from(
            "another program, or another VM, may hold that port, or this user may not bind it",
        ),
        Some(Ok(())) => String::from(
            "it binds now, so what held it as QEMU started has let it go: start it again",
        ),
        Some(Err(e)) if e.kind() == std::io::ErrorKind::AddrInUse => {
            String::from("another program, or another VM, holds that port")
        }
        Some(Err(e)) if e.kind() == std::io::ErrorKind::PermissionDenied => match unprivileged {
            Some(u) if forward.host_port < u => format!(
                "on this host a port below {u} takes a right this user lacks \
                 (net.ipv4.ip_unprivileged_port_start is {u})"
            ),
            _ => format!("this user may not bind it ({e})"),
        },
        Some(Err(e)) => format!("binding it fails: {e}"),
    };
    let another = if saved {
        format!(
            "{name} is suspended, and its ports can't change until it is back: reims-ctl start \
             {name} brings it back once the port is free"
        )
    } else if ssh {
        format!("reims-ctl set {name} --ssh-port PORT gives it another")
    } else {
        format!(
            "reims-ctl set {name} --forward gives it another host port, and replaces all of its \
             forwards: give each of them again (reims-ctl show {name} lists them)"
        )
    };
    format!(
        "{name}: QEMU could not forward host port {port}, which {taker} takes: {why}. {another}"
    )
}

/// What the host answers a bind of `forward`'s host address and port now, made and let go at once
/// as QEMU's user networking makes its own: a TCP listener (std's: `SO_REUSEADDR` on Unix, as
/// QEMU's; on Windows a bind and a listen with no option) or a UDP socket. None on Windows for a
/// forward on every interface, where a listen of reims-ctl's own there may raise the firewall's
/// prompt for it; a bind of 127.0.0.1 raises none.
fn bind_now(forward: &crate::vm::Forward) -> Option<std::io::Result<()>> {
    if cfg!(windows) && forward.bind == crate::vm::ForwardBind::All {
        return None;
    }
    let ip: std::net::Ipv4Addr = forward
        .bind
        .addr()
        .parse()
        .expect("a forward binds an IPv4 address");
    let at = (ip, forward.host_port);
    Some(match forward.protocol {
        crate::vm::ForwardProtocol::Tcp => std::net::TcpListener::bind(at).map(drop),
        crate::vm::ForwardProtocol::Udp => std::net::UdpSocket::bind(at).map(drop),
    })
}

/// The first port a user binds without a right of its own, on Linux
/// (`net.ipv4.ip_unprivileged_port_start`); none elsewhere.
fn unprivileged_port_start() -> Option<u16> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    std::fs::read_to_string("/proc/sys/net/ipv4/ip_unprivileged_port_start")
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// The last `n` lines of the QEMU log at `path` that can say why QEMU ended: without the graphics
/// library's notes on its run and its counts, which it writes as QEMU exits, after QEMU's own
/// error. All of the last lines where those are all there is.
fn said_last(path: &Path, n: usize) -> String {
    let text = tail(path, usize::MAX);
    let notes = [
        "reims-vgpu INFO ",
        "reims-vgpu: rt-diag ",
        "reims-vgpu: degradation counts:",
        "reims-vgpu: counts:",
        "reims-vgpu: pacing",
    ];
    let said: Vec<&str> = text
        .lines()
        .filter(|l| !notes.iter().any(|n| l.contains(n)))
        .collect();
    match said.is_empty() {
        true => tail(path, n),
        false => said[said.len().saturating_sub(n)..].join("\n"),
    }
}

/// How much of a log's end, and of its head, is read.
const LOG_PART: u64 = 64 * 1024;

/// The first and the last 64 KiB of the QEMU log at `path`, all of a shorter one: the command of
/// the run it is of ([`last_run`]), and what ended it. The library's counts between them, some KB
/// each minute, keep the two further apart than that once a VM has run for some minutes.
pub fn run_log(path: &Path) -> String {
    let end = tail(path, usize::MAX);
    let head = || {
        let f = std::fs::File::open(path).ok()?;
        let before = f.metadata().ok()?.len().checked_sub(LOG_PART)?;
        let mut head = Vec::new();
        f.take(before.min(LOG_PART)).read_to_end(&mut head).ok()?;
        // A line cut where the two meet stays one.
        let gap = if before > LOG_PART { "\n" } else { "" };
        Some(String::from_utf8_lossy(&head).into_owned() + gap)
    };
    head().unwrap_or_default() + &end
}

/// The last `n` lines of a text file.
pub fn tail(path: &Path, n: usize) -> String {
    let Ok(mut f) = std::fs::File::open(path) else {
        return String::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(LOG_PART);
    let _ = f.seek(SeekFrom::Start(start));
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// The window of a start whose QEMU answers QMP: none where the start opens none
/// ([`qemu::opens_window`]); QEMU's own, open, where the VM's graphics are QEMU's; and reims-vgpu's
/// as the library's lines in QEMU's log since the start say ([`window_said`]), waited for up to
/// [`WINDOW_WAIT`] while QEMU runs, telling `progress` once that it waits.
fn start_window(vm: &Vm, ctx: &Ctx, progress: &mut dyn FnMut(&str)) -> StartWindow {
    if qemu::headless(vm, ctx) {
        return StartWindow::Headless;
    }
    if !qemu::opens_window(vm, ctx) {
        return StartWindow::None(None);
    }
    if !vm.config.graphics().library() {
        return StartWindow::Open;
    }
    let until = Instant::now() + WINDOW_WAIT;
    let mut told = false;
    loop {
        let said = window_said(&tail(&vm.qemu_log(), usize::MAX), vm.config.display.count);
        if let Some(window) = said {
            return match window {
                StartWindow::None(Some(why))
                    if why.contains(DESKTOP) || why.contains(NOT_OPENED) =>
                {
                    StartWindow::None(Some(desktop_named(
                        &why,
                        &vm.config.name,
                        &crate::gpu::list(),
                        drm_node_gpu,
                    )))
                }
                window => window,
            };
        }
        if Instant::now() >= until || pid(vm).is_none() {
            return StartWindow::NotShown;
        }
        if !told {
            progress("waiting for its window to show");
            told = true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A GPU as the kernel lists its DRM node: its PCI address, `0000:00:02.0`, and its PCI vendor and
/// device IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeGpu {
    pub pci: String,
    pub vendor_id: u32,
    pub device_id: u32,
}

/// The GPU of DRM node `major:minor`, as `/sys/dev/char` lists it (Linux): `None` where it lists
/// none, or the node is no PCI device's.
fn drm_node_gpu(node: (u32, u32)) -> Option<NodeGpu> {
    let device = Path::new("/sys/dev/char")
        .join(format!("{}:{}", node.0, node.1))
        .join("device");
    let id = |file: &str| {
        let text = std::fs::read_to_string(device.join(file)).ok()?;
        u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
    };
    Some(NodeGpu {
        pci: std::fs::canonicalize(&device)
            .ok()?
            .file_name()?
            .to_string_lossy()
            .into_owned(),
        vendor_id: id("vendor")?,
        device_id: id("device")?,
    })
}

/// `why`, the library's reason no window shows, for the user of VM `name`, where it ends naming
/// the GPU the desktop is drawn on by its DRM node ([`DESKTOP`]), or says a display's window has
/// not opened yet ([`NOT_OPENED`]): that GPU's number among `gpus`, as `reims-ctl gpus` numbers
/// them, found by `node_gpu` (its PCI address, else its IDs where one GPU of `gpus` has them), and
/// how to give it to the VM, since it can show a window on that desktop; where none of `gpus` is
/// that GPU, or none is named, how to list them and give the VM one. A window not opened yet
/// opens once a screen is on, which the start does not ask, so it is told both: that, and the GPU
/// to pick where a screen is on and the window does not open. Any other reason stays as it is.
pub fn desktop_named(
    why: &str,
    name: &str,
    gpus: &[crate::gpu::GpuInfo],
    node_gpu: impl Fn((u32, u32)) -> Option<NodeGpu>,
) -> String {
    let (reason, node) = match why.split_once(DESKTOP) {
        Some((reason, node)) => (reason, Some(node)),
        None => (why, None),
    };
    let not_opened = reason.split_once(NOT_OPENED).map(|(display, _)| display);
    if node.is_none() && not_opened.is_none() {
        return why.to_string();
    }
    let node = node.and_then(|n| {
        let (major, minor) = n.trim().split_once(':')?;
        Some((major.parse().ok()?, minor.parse().ok()?))
    });
    let found = node.and_then(&node_gpu).and_then(|g| {
        let by_pci = gpus
            .iter()
            .position(|o| o.pci.as_deref() == Some(g.pci.as_str()));
        let mut by_ids = gpus
            .iter()
            .enumerate()
            .filter(|(_, o)| (o.vendor_id, o.device_id) == (g.vendor_id, g.device_id));
        by_pci.or_else(|| match (by_ids.next(), by_ids.next()) {
            (Some((i, _)), None) => Some(i),
            _ => None,
        })
    });
    let list = format!(
        "`reims-ctl gpus` lists the GPUs, and `reims-ctl set {name} --gpu NUMBER` gives the VM \
         the one your screen is plugged into"
    );
    let pick = match (found, node) {
        (Some(i), _) => format!(
            "your desktop is drawn by GPU {n}, {gpu}, which can show the window: `reims-ctl set \
             {name} --gpu {n}` gives the VM that GPU",
            n = i + 1,
            gpu = gpus[i].name,
        ),
        (None, Some(_)) => format!("your desktop is drawn by another GPU: {list}"),
        (None, None) => list,
    };
    match not_opened {
        Some(display) => format!(
            "{display}{NOT_OPENED}it opens once a screen is on. If a screen is on and it does not, \
             {pick}"
        ),
        None => format!("{reason}. Y{}", pick.strip_prefix('y').unwrap_or(&pick)),
    }
}

/// What the library's lines in `log`, QEMU's log, say since the start's `----` of the windows of a
/// VM of `displays` displays (docs/api.md, "The window's lines"): open once any window presented
/// its first frame, or off screen where one was moved there by then; none, with the reason, where no window opens at all, or once every display's
/// window stays empty; `None` until one of those.
pub fn window_said(log: &str, displays: u32) -> Option<StartWindow> {
    let lines: Vec<&str> = log.lines().collect();
    let run = match lines.iter().rposition(|l| l.trim() == "----") {
        Some(i) => &lines[i + 1..],
        None => &lines[..],
    };
    let mut empty = Vec::new();
    let mut off_screen = false;
    for line in run {
        off_screen |= line.contains(WINDOW_OFF_SCREEN);
        if line.contains(WINDOW_SHOWN) {
            return Some(if off_screen {
                StartWindow::OffScreen
            } else {
                StartWindow::Open
            });
        }
        if let Some(i) = line.find(NO_WINDOW) {
            let why = line[i + NO_WINDOW.len()..].trim_end().to_string();
            if !why.starts_with("display ") {
                return Some(StartWindow::None(Some(why)));
            }
            empty.push(why);
        }
    }
    if !empty.is_empty() && empty.len() >= displays.max(1) as usize {
        return Some(StartWindow::None(empty.into_iter().next()));
    }
    None
}

/// A QEMU for tests: a process whose command line names `pidfile` and which writes its pid
/// there once it runs, as QEMU's `-pidfile` does, and runs until it is killed or the test's
/// process ends ([`keeps_its_input_open`]). It returns once the pid file names it, however long a
/// busy disk takes to load it. A pid file the test wrote itself after `spawn` could name a
/// process whose command line still reads empty: Linux wakes the parent once the child's exec has
/// replaced its memory, and sets the new program's command line after that.
#[cfg(all(test, unix))]
pub(crate) fn test_qemu(pidfile: &Path) -> std::process::Child {
    let mut sh = std::process::Command::new("sh");
    sh.args(["-c", "echo $$ > \"$0\"; read _; :"]);
    writes_its_pid(sh.arg(pidfile), pidfile)
}

/// Runs `command`, which writes its pid to `pidfile` and then runs until its input ends, and
/// returns it once the file names it. It has no limit of its own: a program loads as slowly as the
/// disk is busy, and nextest ends a test that is stuck.
#[cfg(test)]
pub(crate) fn writes_its_pid(
    command: &mut std::process::Command,
    pidfile: &Path,
) -> std::process::Child {
    let mut child = (command.stdin(std::process::Stdio::piped()).spawn()).unwrap();
    keeps_its_input_open(&mut child);
    let id = child.id();
    let written = || {
        let s = std::fs::read_to_string(pidfile).unwrap_or_default();
        s.trim().parse::<u32>().ok() == Some(id)
    };
    while !written() {
        let ended = child.try_wait().unwrap();
        assert_eq!(ended, None, "no pid file at {}", pidfile.display());
        std::thread::sleep(Duration::from_millis(10));
    }
    child
}

/// Leaves the input of `child`, which runs until that ends, open until this process ends: a wait
/// for `child` would close it, and so end it.
#[cfg(test)]
fn keeps_its_input_open(child: &mut std::process::Child) {
    std::mem::forget(child.stdin.take());
}

/// A QEMU for tests on Windows: [`qemu_named`], running only the test `runtime::tests::fake_qemu`,
/// with `pidfile` on its command line; it writes its pid there, as QEMU's `-pidfile` does, and runs
/// until it is killed, as the [`TestQemu`] drops, or the test's process ends. It returns once the
/// pid file names it, however long a busy disk takes to load it.
#[cfg(all(test, windows))]
pub(crate) fn test_qemu(pidfile: &Path) -> TestQemu {
    TestQemu(run_fake_qemu(&qemu_named(), pidfile))
}

/// A copy of this test binary beside it, named as QEMU's programs are (`os::may_be_qemu`): the
/// first test that asks makes it, and it stays for the others and for later runs of the binary, as
/// a copy for each QEMU was written, and looked through by Windows as a new program, by dozens of
/// tests at once.
#[cfg(all(test, windows))]
fn qemu_named() -> std::path::PathBuf {
    let me = std::env::current_exe().unwrap();
    let name = me.file_name().unwrap().to_str().unwrap();
    let copy = me.with_file_name(format!("qemu-system-test-{name}"));
    let lock = std::fs::File::create(copy.with_extension("lock")).unwrap();
    lock.lock().unwrap();
    // A copy keeps its original's time, and another build of the binary has another.
    let of = |path: &Path| std::fs::metadata(path).map(|m| (m.len(), m.modified().unwrap()));
    if of(&copy).ok() != Some(of(&me).unwrap()) {
        std::fs::copy(&me, &copy).unwrap();
    }
    copy
}

/// Runs `program`, this test binary or a copy of it, as `runtime::tests::fake_qemu` with `pidfile`.
#[cfg(all(test, windows))]
fn run_fake_qemu(program: &Path, pidfile: &Path) -> std::process::Child {
    let mut fake = std::process::Command::new(program);
    fake.args(["--exact", "runtime::tests::fake_qemu", "--nocapture"])
        .arg(pidfile)
        .env("REIMS_CTL_TEST_QEMU_PIDFILE", pidfile)
        .stdout(std::process::Stdio::null());
    writes_its_pid(&mut fake, pidfile)
}

/// [`test_qemu`]'s process on Windows, which ends when this drops.
#[cfg(all(test, windows))]
pub(crate) struct TestQemu(std::process::Child);

#[cfg(all(test, windows))]
impl std::ops::Deref for TestQemu {
    type Target = std::process::Child;

    fn deref(&self) -> &std::process::Child {
        &self.0
    }
}

#[cfg(all(test, windows))]
impl std::ops::DerefMut for TestQemu {
    fn deref_mut(&mut self) -> &mut std::process::Child {
        &mut self.0
    }
}

#[cfg(all(test, windows))]
impl Drop for TestQemu {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    /// Every kind of command a start makes for an x86-64 VM, as this host has it made, starts the
    /// QEMU that `REIMS_CTL_TEST_QEMU` names, whose guest stands still (`-S`): each device finds
    /// its slot and its port, and each option is one QEMU takes. The sound is the host's own, or
    /// none. QEMU's own display stands in for reims-vgpu's, whose QEMU starts only on a GPU.
    #[test]
    #[ignore = "needs a QEMU and KVM: REIMS_CTL_TEST_QEMU names its qemu-system-x86_64"]
    fn a_qemu_starts_on_every_command_of_an_x86_64_vm() {
        use crate::vm::{DiskController, HostDiskChoice, ImageFormat, UsbDevice};
        let named = std::env::var_os("REIMS_CTL_TEST_QEMU").expect("REIMS_CTL_TEST_QEMU");
        let qemu = PathBuf::from(named);
        let env = crate::testenv::Env::new("commands");
        let img = crate::testenv::qemu_img_for(&env, "commands").expect("a qemu-img");
        env.set("REIMS_CTL_QEMU", &qemu);
        let dir = env.root.join("t");
        std::fs::create_dir_all(&dir).unwrap();
        for (disk, compat) in [("disk", "1.1"), ("old", "0.10"), ("opencore", "1.1")] {
            let (compat, disk) = (
                format!("compat={compat}"),
                dir.join(format!("{disk}.qcow2")),
            );
            let args = ["create", "-q", "-f", "qcow2", "-o", &compat].map(std::ffi::OsStr::new);
            let mut args = args.to_vec();
            args.extend([disk.as_os_str(), std::ffi::OsStr::new("64M")]);
            crate::testenv::run_qemu_img(&img, &args);
        }
        // Two flash chips' worth, and a disk's: what they hold is never run.
        for (file, kib) in [
            ("OVMF_CODE.fd", 3584),
            ("OVMF_VARS.fd", 512),
            ("disk.img", 65536),
            ("installer.img", 1024),
            ("host-disk", 1024),
        ] {
            let f = std::fs::File::create(dir.join(file)).unwrap();
            reims_restore::sys::set_len(&f, kib << 10).unwrap();
        }
        let mut config = crate::vm::tests::x86_64_config();
        config.memory_mib = 512;
        config.graphics = Some(Graphics::VmwareSvga);
        config.gpu = Default::default();
        config.network.ssh_port = None;
        config.extra_args = Vec::new();
        config.extra_env = Default::default();
        let mut vm = Vm { dir, config };
        let host = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let backends = crate::install::audio_backends(&qemu);
        assert!(!backends.is_empty(), "{} does not run", qemu.display());
        let (nvme, ahci, virtio) = (
            DiskController::Nvme,
            DiskController::Ahci,
            DiskController::Virtio,
        );
        let (mut started, mut failed) = (0, Vec::new());
        for usb in [0, 5, 7, crate::usb::devices_max(Profile::Q35X86_64)] {
            // (the disk, its controller, sound and network, an installer, a disk of the host's)
            for (disk, controller, on, installer, host_disk) in [
                ("disk.qcow2", nvme, true, false, false),
                ("disk.qcow2", nvme, true, true, false),
                ("disk.qcow2", nvme, true, false, true),
                ("disk.qcow2", nvme, false, false, false),
                ("disk.qcow2", virtio, true, false, false),
                ("disk.qcow2", ahci, true, true, true),
                ("old.qcow2", nvme, true, false, false),
                ("disk.img", nvme, true, false, false),
            ] {
                let c = &mut vm.config;
                c.disk = disk.into();
                c.disk_format = match disk {
                    "disk.img" => ImageFormat::Raw,
                    _ => ImageFormat::Qcow2,
                };
                c.audio.enabled = on;
                c.network.enabled = on;
                let q = c.q35.as_mut().unwrap();
                q.disk_controller = Some(controller);
                q.installer = installer.then(|| "installer.img".into());
                c.host_disks = Vec::from_iter(host_disk.then(|| HostDiskChoice {
                    path: vm.dir.join("host-disk"),
                    name: String::new(),
                }));
                c.usb = (0..usb)
                    .map(|i| UsbDevice {
                        id: format!("1050:{i:04x}"),
                        port: None,
                        name: String::new(),
                        serial: None,
                    })
                    .collect();
                let none = PathBuf::new();
                let mut ctx = context_of(
                    &vm,
                    host,
                    qemu.clone(),
                    &backends,
                    Default::default(),
                    none.clone(),
                    none,
                );
                ctx.headless = true;
                assert_eq!(ctx.starts.is_some(), controller != ahci);
                let mut run = qemu::invocation(&vm, &ctx).unwrap();
                for a in &mut run.args {
                    // A file stands in for the host's disk.
                    *a = a.replace("driver=host_device,", "driver=file,");
                }
                run.args.push("-S".into());
                let setup =
                    format!("{usb} USB, {disk}, {controller:?}, {on}, {installer}, {host_disk}");
                match answers(&vm, &run) {
                    Ok(()) => started += 1,
                    Err(e) => failed.push(format!("{setup}: {e}\n  {:?}", run.args)),
                }
            }
        }
        assert!(
            failed.is_empty(),
            "{} failed:\n{}",
            failed.len(),
            failed.join("\n")
        );
        assert_eq!(started, 32);
    }

    /// Starts QEMU as `run` says for `vm`, asks its version over QMP and ends it; what it wrote,
    /// where it does not answer.
    fn answers(vm: &Vm, run: &qemu::Invocation) -> Result<(), String> {
        for d in &run.dirs {
            std::fs::create_dir_all(&d.path).unwrap();
        }
        let said = vm.dir.join("said");
        let mut child = std::process::Command::new(&run.program)
            .args(&run.args)
            .envs(run.env.iter().map(|(k, v)| (k, v)))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::fs::File::create(&said).unwrap())
            .spawn()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(60);
        let version = loop {
            if let Some(ended) = child.try_wait().unwrap() {
                break Err(format!("QEMU ended, {ended}"));
            }
            let asked = qmp::Qmp::connect(&vm.qmp_socket_made(), Duration::from_secs(2))
                .and_then(|mut q| q.execute("query-version", None));
            match asked {
                Ok(_) => break Ok(()),
                Err(_) if Instant::now() < until => std::thread::sleep(Duration::from_millis(50)),
                Err(e) => break Err(format!("{e:#}")),
            }
        };
        let _ = child.kill();
        let _ = child.wait();
        let _ = std::fs::remove_file(vm.qmp_socket_made());
        version.map_err(|e| format!("{e}: {}", std::fs::read_to_string(&said).unwrap().trim()))
    }

    /// The line a plug the guest cannot take reads: one line, naming update-opencore
    #[test]
    fn a_plug_the_guest_cannot_take_names_update_opencore() {
        let line = no_display_changes("mac");
        assert!(!line.contains('\n'), "one line");
        assert!(line.starts_with("mac's macOS does not take display changes"));
        assert!(line.contains("try again once it is up"));
        assert!(line.contains("reims-ctl update-opencore mac"));
    }

    /// A plug and an unplug change only their displays' bits; display 0 never goes, a display
    /// past the device's four and one named both ways are refused, and the state reads a line
    /// a display
    #[test]
    fn displays_plug_in_and_out_by_their_bits() {
        assert_eq!(plugged(0b0001, &[1], &[]).unwrap(), 0b0011);
        assert_eq!(plugged(0b0011, &[], &[1]).unwrap(), 0b0001);
        assert_eq!(plugged(0b0011, &[2, 3], &[1]).unwrap(), 0b1101);
        assert_eq!(
            plugged(0b0011, &[1], &[]).unwrap(),
            0b0011,
            "plugged in already"
        );
        assert_eq!(plugged(0b0001, &[], &[]).unwrap(), 0b0001);
        assert!(plugged(0b0011, &[], &[0]).is_err(), "display 0 stays");
        assert!(plugged(0b0001, &[4], &[]).is_err(), "no display 4");
        assert!(plugged(0b0001, &[2], &[2]).is_err(), "both ways");
        assert_eq!(
            displays_line("t", 0b0101),
            "t: display 0 plugged in\nt: display 1 unplugged\nt: display 2 plugged in\n\
             t: display 3 unplugged"
        );
    }

    /// Where the library's reason no window shows names the GPU the desktop is drawn on by its DRM
    /// node, the start names that GPU by its number in `reims-ctl gpus` and says how to give it to
    /// the VM: found by its PCI address, else by IDs one GPU alone has; where none of the GPUs is
    /// it, it says how to list them and give the VM one. A reason without the node stays as the
    /// library said it. A host whose desktop is drawn on its integrated GPU, the VM's discrete GPU
    /// presenting to no window of the desktop's.
    #[test]
    fn a_no_window_reason_names_the_gpu_the_desktop_is_drawn_on() {
        let gpu = |name: &str, ids: (u32, u32), pci: &str| -> crate::gpu::GpuInfo {
            serde_json::from_value(json!({
                "name": name, "vendor_id": ids.0, "device_id": ids.1, "kind": "integrated",
                "driver_file": "/icd/icd.json", "pci": pci,
            }))
            .unwrap()
        };
        let gpus = [
            gpu("NVIDIA GeForce RTX 2080", (0x10de, 0x1e87), "0000:67:00.0"),
            gpu("AMD Radeon 780M Graphics", (0x1002, 0x1900), "0000:c5:00.0"),
        ];
        let reason = "this GPU cannot show a window on this desktop: it presents to neither \
                      its Wayland compositor nor its X server";
        let why = format!("{reason}; the desktop is drawn on DRM node 226:0");
        let igpu = |node: (u32, u32)| {
            (node == (226, 0)).then(|| NodeGpu {
                pci: "0000:c5:00.0".into(),
                vendor_id: 0x1002,
                device_id: 0x1900,
            })
        };
        let named = format!(
            "{reason}. Your desktop is drawn by GPU 2, AMD Radeon 780M Graphics, which can show \
             the window: `reims-ctl set mac --gpu 2` gives the VM that GPU"
        );
        assert_eq!(desktop_named(&why, "mac", &gpus, igpu), named);
        let elsewhere = |node| {
            igpu(node).map(|g| NodeGpu {
                pci: "0000:c6:00.0".into(),
                ..g
            })
        };
        assert_eq!(
            desktop_named(&why, "mac", &gpus, elsewhere),
            named,
            "by its IDs, where its address is not listed"
        );
        let unlisted = format!(
            "{reason}. Your desktop is drawn by another GPU: `reims-ctl gpus` lists the GPUs, and \
             `reims-ctl set mac --gpu NUMBER` gives the VM the one your screen is plugged into"
        );
        assert_eq!(desktop_named(&why, "mac", &gpus[..1], igpu), unlisted);
        assert_eq!(desktop_named(&why, "mac", &gpus, |_| None), unlisted);
        assert_eq!(desktop_named(reason, "mac", &gpus, igpu), reason);
        // A window not opened yet: both readings, a screen off or a GPU to pick.
        let library = "display 0's window has not opened yet: it opens once a screen is on; if a \
                       screen is on and it does not, this GPU may not show a window on this \
                       desktop";
        assert_eq!(
            desktop_named(&format!("{library}{DESKTOP}226:0"), "mac", &gpus, igpu),
            "display 0's window has not opened yet: it opens once a screen is on. If a screen is \
             on and it does not, your desktop is drawn by GPU 2, AMD Radeon 780M Graphics, which \
             can show the window: `reims-ctl set mac --gpu 2` gives the VM that GPU"
        );
        assert_eq!(
            desktop_named(library, "mac", &gpus, igpu),
            "display 0's window has not opened yet: it opens once a screen is on. If a screen is \
             on and it does not, `reims-ctl gpus` lists the GPUs, and `reims-ctl set mac --gpu \
             NUMBER` gives the VM the one your screen is plugged into"
        );
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64 -display none\n----\n";
        assert_eq!(
            window_said(&format!("{head}reims-vgpu: no window: {why}\n"), 1),
            Some(StartWindow::None(Some(why.clone()))),
            "the library's line, its node and all"
        );
    }

    /// The window shows once the library's line says a window presented its first frame, since
    /// the start's `----`; none shows where no window opens at all, with the library's reason, or
    /// once every display's window stays empty; until then nothing is said yet. A line of an
    /// earlier start counts for nothing
    #[test]
    fn a_start_s_window_is_what_the_library_said_of_it() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64 -display none\n----\n";
        let at = |lines: &str| format!("{head}{lines}");
        assert_eq!(window_said(&at(""), 1), None);
        assert_eq!(
            window_said(&at("reims-vgpu INFO x: the window opens\n"), 1),
            None
        );
        assert_eq!(
            window_said(&at("reims-vgpu: window shown: display 0\n"), 1),
            Some(StartWindow::Open)
        );
        // The user's report: the GPU presents to neither window system.
        let neither = "this GPU cannot show a window on this desktop: it presents to neither \
                       its Wayland compositor nor its X server";
        assert_eq!(
            window_said(&at(&format!("reims-vgpu: no window: {neither}\n")), 1),
            Some(StartWindow::None(Some(neither.into())))
        );
        let empty = "reims-vgpu: no window: display 1's window stays empty: the GPU makes no \
                     swapchain for it\n";
        assert_eq!(
            window_said(&at(empty), 2),
            None,
            "display 0's may still show"
        );
        assert_eq!(
            window_said(
                &at(&format!("{empty}reims-vgpu: window shown: display 0\n")),
                2
            ),
            Some(StartWindow::Open)
        );
        let both = format!("{empty}{}", empty.replace("display 1", "display 0"));
        assert_eq!(
            window_said(&at(&both), 2),
            Some(StartWindow::None(Some(
                "display 1's window stays empty: the GPU makes no swapchain for it".into()
            )))
        );
        let earlier = format!("reims-vgpu: window shown: display 0\n{head}");
        assert_eq!(window_said(&earlier, 1), None, "an earlier start's");
    }

    /// The library's guest drivers' lines, as it writes them (docs/api.md, "The guest drivers'
    /// lines").
    const LEFT_LINE: &str = "reims-vgpu: guest drivers left: macOS's graphics driver read the \
                             device's wire version, 3, and left the device: the guest's \
                             reims-vgpu kexts are of another build than this host's, so macOS \
                             draws its desktop in software, without Metal\n";
    const FULL_WORDS: &str = "the guest's Metal bundle is of wire version 2, and its graphics \
                              driver and this host speak 3, so macOS draws its desktop in \
                              software, without Metal; RgfxGate, which replaces the bundle as \
                              macOS boots: its write of the bundle failed (error 28, ENOSPC, no \
                              space left on macOS's disk)";
    const LATE_WORDS: &str = "the guest's Metal bundle is of wire version 2, and its graphics \
                              driver and this host speak 3, so macOS draws its desktop in \
                              software, without Metal; RgfxGate, which replaces the bundle as \
                              macOS boots: gave up waiting for the Data volume, which had not \
                              mounted about 60 s into the boot";
    const USED_LINE: &str = "reims-vgpu: guest bundle used: the guest's Metal bundle is of this \
                             host's wire version, 3, on this boot, so macOS draws its desktop \
                             with Metal again\n";

    /// The clock's lines of a run: the last one holds, a clock left behind is told while the VM
    /// runs, and one that was set is not.
    #[test]
    fn a_clock_left_behind_is_told_until_it_is_set() {
        let behind =
            "reims-vgpu: guest clock not set: the guest's graphics driver didn't find it\n";
        let set = "reims-vgpu: guest clock set: macOS counts the time as time asleep\n";
        let said = guest_drivers_said(&format!("----\n{set}{behind}"));
        assert_eq!(said.clock, Some(false));
        let told = guest_drivers_advice("t", &said, true, false);
        assert!(
            told.len() == 1 && told[0].contains("restart macOS"),
            "{told:?}"
        );
        assert!(guest_drivers_advice("t", &said, false, false).is_empty());
        let said = guest_drivers_said(&format!("----\n{behind}{set}"));
        assert_eq!(said.clock, Some(true));
        assert!(guest_drivers_advice("t", &said, true, false).is_empty());
        assert_eq!(guest_drivers_said(&format!("{behind}----\n")).clock, None);
    }

    /// The clock's lines are found in the log's file too, which is searched before it is read.
    #[test]
    fn the_clock_s_lines_are_found_in_the_log() {
        let d = std::env::temp_dir().join(format!("reims-ctl-clock-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (line, clock) in [(CLOCK_SET, true), (CLOCK_NOT_SET, false)] {
            let log = d.join(format!("{clock}.log"));
            std::fs::write(&log, format!("----\n{line}why\n")).unwrap();
            assert_eq!(guest_drivers_in(&log).clock, Some(clock));
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// What the library's guest drivers' lines in `log`, QEMU's log, say since the start's `----`.
    fn guest_drivers_said(log: &str) -> GuestDrivers {
        let mut said = GuestDrivers::default();
        for line in log.lines() {
            said.take(line);
        }
        said
    }

    /// The guest drivers' lines of a run count from its start's `----`: kexts that left, and the
    /// last bundle line, where it said the bundle was not used; a later boot's line that it was
    /// used again clears that. A healthy run's log says nothing.
    #[test]
    fn a_run_s_guest_drivers_are_what_the_library_said() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64 -display none\n----\n";
        let at = |lines: &str| format!("{head}{lines}");
        assert_eq!(guest_drivers_said(&at("")), GuestDrivers::default());
        assert_eq!(
            guest_drivers_said(&at("reims-vgpu: window shown: display 0\n")),
            GuestDrivers::default()
        );
        let left = guest_drivers_said(&at(LEFT_LINE));
        assert!(left.left && left.bundle.is_none());
        let late = format!("reims-vgpu: guest bundle not used: {LATE_WORDS}\n");
        assert_eq!(
            guest_drivers_said(&at(&late)).bundle.as_deref(),
            Some(LATE_WORDS)
        );
        assert_eq!(
            guest_drivers_said(&at(&format!("{late}{USED_LINE}"))),
            GuestDrivers::default(),
            "restarted, and used again"
        );
        assert_eq!(
            guest_drivers_said(&format!("{LEFT_LINE}{late}{head}")),
            GuestDrivers::default(),
            "an earlier start's"
        );
    }

    /// Kexts of another build: the command that gives the VM this reims-ctl's, while its image
    /// still holds the old ones, after a stop where it runs; nothing once its image holds these.
    /// A bundle not used: the library's words, and what lets RgfxGate replace it, after freeing
    /// space where its write found the disk full; this reims-ctl's drivers where an older
    /// RgfxGate ran. A healthy run: nothing.
    #[test]
    fn guest_drivers_of_another_build_are_told_with_what_to_do() {
        let left = GuestDrivers {
            left: true,
            ..GuestDrivers::default()
        };
        let running = guest_drivers_advice("t", &left, true, true);
        assert_eq!(
            running,
            [
                "t's macOS runs reims-vgpu's drivers of another build than this reims-ctl's, so \
                 macOS draws its desktop in software, without Metal. To give it this reims-ctl's, \
                 stop it, then press U in reims-ctl or run reims-ctl update-opencore t."
            ]
        );
        let stopped = guest_drivers_advice("t", &left, false, true);
        assert!(
            stopped[0].starts_with("t's last boot ran reims-vgpu's macOS drivers")
                && stopped[0].ends_with("press U in reims-ctl or run reims-ctl update-opencore t."),
            "{stopped:?}"
        );
        assert!(guest_drivers_advice("t", &left, false, false).is_empty());
        let full = GuestDrivers {
            bundle: Some(FULL_WORDS.into()),
            ..GuestDrivers::default()
        };
        assert_eq!(
            guest_drivers_advice("t", &full, true, true),
            [format!(
                "t's macOS: {FULL_WORDS}. Free some space on macOS's disk, then restart macOS in \
                 it, to let RgfxGate replace the bundle."
            )]
        );
        let late = GuestDrivers {
            bundle: Some(LATE_WORDS.into()),
            ..GuestDrivers::default()
        };
        assert_eq!(
            guest_drivers_advice("t", &late, false, false),
            [format!(
                "t's last boot: {LATE_WORDS}. To let RgfxGate replace the bundle, start it."
            )]
        );
        let untold = GuestDrivers {
            bundle: Some(
                "the guest's Metal bundle is of wire version 2, and its graphics driver and this \
                 host speak 3, so macOS draws its desktop in software, without Metal; RgfxGate, \
                 which replaces the bundle as macOS boots: an RgfxGate older than the graphics \
                 driver ran, which installs its own bundle"
                    .into(),
            ),
            ..GuestDrivers::default()
        };
        assert!(
            guest_drivers_advice("t", &untold, false, false)[0]
                .ends_with("press U in reims-ctl or run reims-ctl update-opencore t."),
        );
        assert!(guest_drivers_advice("t", &GuestDrivers::default(), true, true).is_empty());
    }

    /// A window that stopped, its GPU lost or its desktop ended, is told while the VM runs, with
    /// what brings its picture back; its start still says the window opened, and the next run's log
    /// says nothing
    #[test]
    fn a_window_that_stopped_is_told_while_the_vm_runs() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64\n----\n";
        for why in [
            "reims-vgpu: window stopped: display 0: its GPU's device is lost; it keeps its last \
             frame, and the VM runs on",
            "reims-vgpu: no window: the desktop this VM's window was on has ended; the VM runs on \
             with none",
        ] {
            let log = format!("{head}reims-vgpu: window shown: display 0\n{why}\n");
            assert_eq!(window_said(&log, 1), Some(StartWindow::Open));
            let said = guest_drivers_said(&log);
            assert_eq!(
                guest_drivers_advice("t", &said, true, false),
                [
                    "t's window no longer shows macOS, which runs on. To get the picture back, run \
                     reims-ctl stop t, then start it again."
                ],
                "{why}"
            );
            assert!(guest_drivers_advice("t", &said, false, false).is_empty());
            let next = guest_drivers_said(&format!("{log}{head}"));
            assert_eq!(next, GuestDrivers::default());
        }
    }

    /// A window moved off every screen before its first frame is told at the start, and while the
    /// VM runs, naming what is known to do it; one moved there later is told while the VM runs;
    /// the next run's log says nothing.
    #[test]
    fn a_window_off_every_screen_is_told_with_what_moves_it() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64\n----\n";
        let off = "reims-vgpu: window off screen: display 0: Windows or another program moved it \
                   off every screen: at -32000,-32000, 1760x1023, not minimized, with no owner\n";
        let shown = "reims-vgpu: window shown: display 0\n";
        for (log, window) in [
            (format!("{head}{off}{shown}"), StartWindow::OffScreen),
            (format!("{head}{shown}{off}"), StartWindow::Open),
        ] {
            assert_eq!(window_said(&log, 1), Some(window));
            let said = guest_drivers_said(&log);
            let told = guest_drivers_advice("t", &said, true, false);
            assert_eq!(told, [off_screen_advice("t")]);
            assert!(told[0].contains("wsmd.exe"), "{told:?}");
            assert!(guest_drivers_advice("t", &said, false, false).is_empty());
            let next = format!("{log}{head}");
            assert_eq!(guest_drivers_said(&next), GuestDrivers::default());
            assert_eq!(window_said(&next, 1), None);
        }
        assert_eq!(window_said(&format!("{head}{off}"), 1), None, "not yet");
    }

    /// A VM whose GPU was lost is told of while it runs, once, with a window or without one
    #[test]
    fn a_vm_whose_gpu_was_lost_is_told_of_while_it_runs() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64\n----\n";
        let lost = "2026-12-24T10:00:00.1Z reims-vgpu: the rt platform's device on GPU (1234:def0) \
                    was lost at vkQueueSubmit2 (ERROR_DEVICE_LOST), with 3 command buffers \
                    committed and not complete: every command buffer fails from here on, and \
                    nothing makes the device again (rt-device-lost)\n";
        let window = "reims-vgpu: window stopped: display 0: its GPU's device is lost; it keeps \
                      its last frame, and the VM runs on\n";
        for log in [
            format!("{head}{lost}"),
            format!("{head}{lost}{window}"),
            format!("{head}{window}{lost}"),
        ] {
            let said = guest_drivers_said(&log);
            assert_eq!(
                guest_drivers_advice("t", &said, true, false),
                [
                    "The GPU has stopped working for t, so its picture stands still while macOS \
                     runs on. To get the picture back, run reims-ctl stop t, then start it again."
                ],
                "{log}"
            );
            assert!(guest_drivers_advice("t", &said, false, false).is_empty());
            let next = guest_drivers_said(&format!("{log}{head}"));
            assert_eq!(next, GuestDrivers::default());
        }
    }

    /// A VM whose host's graphics driver was updated is told of while it runs, once the library
    /// says so, and not of its next run.
    #[test]
    fn a_driver_updated_under_a_vm_is_told_while_it_runs() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64\n----\n";
        let log = format!(
            "{head}2026-12-23T10:00:00.1Z reims-vgpu WARN reims_vgpu::platform: the graphics \
             driver on this computer seems to have been updated while the VM ran, so heavy GPU \
             work in it fails: shut the VM down and start it again\n"
        );
        let said = guest_drivers_said(&log);
        let told = guest_drivers_advice("t", &said, true, false);
        assert_eq!(told.len(), 1, "{told:?}");
        assert!(
            told[0].ends_with("Shut t down and start it again."),
            "{told:?}"
        );
        assert!(guest_drivers_advice("t", &said, false, false).is_empty());
        let next = guest_drivers_said(&format!("{log}{head}"));
        assert_eq!(next, GuestDrivers::default());
    }

    /// A VM that runs on another GPU than the one it asks for is told of, the one asked for by its
    /// name where the VM's settings pick it, while it runs and until its next start
    #[test]
    fn a_vm_on_another_gpu_than_its_own_is_told_of() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64\n----\n";
        let log = |asked: &str| {
            format!(
                "{head}2026-12-23T10:00:00.1Z reims-vgpu WARN reims_vgpu::platform: not the GPU \
                 asked for: {asked} was not found, so the VM runs on AMD Radeon 780M (RADV PHOENIX)\n"
            )
        };
        let gpu = crate::vm::Gpu {
            select: Some("10DE:2204".into()),
            name: Some("NVIDIA GeForce RTX 3090".into()),
            ..Default::default()
        };
        let (asked, on) = guest_drivers_said(&log("10de:2204")).other_gpu.unwrap();
        assert_eq!(on, "AMD Radeon 780M (RADV PHOENIX)");
        let gpus = (gpu_named(&gpu, asked), on);
        assert!(other_gpu_warning("t", &gpus).starts_with(
            "t's GPU, NVIDIA GeForce RTX 3090, was not found, so it runs on AMD Radeon 780M (RADV \
             PHOENIX). "
        ));
        // Named by a variable of the user's, or by its address.
        assert_eq!(gpu_named(&gpu, "8086:a7a0".into()), "8086:a7a0");
        let twin = crate::vm::Gpu {
            pci: Some("0000:02:00.0".into()),
            ..gpu
        };
        assert_eq!(
            gpu_named(&twin, "pci-0000_02_00_0".into()),
            "NVIDIA GeForce RTX 3090"
        );
        let next = guest_drivers_said(&format!("{}{head}", log("10de:2204")));
        assert_eq!(next, GuestDrivers::default());
    }

    /// What a failed start shows ends at QEMU's own error, or the library's fatal line, not at the
    /// notes and counts the library writes as QEMU exits
    #[test]
    fn a_start_that_failed_shows_qemus_error_not_the_librarys_counts() {
        let env = crate::testenv::Env::new("said-last");
        let log = env.root.join("qemu.log");
        let error = "2026-12-22T14:04:34.511442Z qemu-system-x86_64: -device \
                     reims-graphics-pci,romfile=/a.rom: failed to find romfile \"/a.rom\"";
        let mut text = format!(
            "exec qemu\n2026-12-22T14:04:34.4Z reims-vgpu INFO reims_vgpu::graphics: up\n{error}\n"
        );
        for _ in 0..20 {
            text.push_str("2026-12-22T14:04:34.5Z reims-vgpu: rt-diag memory: 0 blocks\n");
        }
        text.push_str("2026-12-22T14:04:34.6Z reims-vgpu: degradation counts: a 1\n");
        text.push_str("2026-12-22T14:04:34.6Z reims-vgpu: counts: b 2\n");
        std::fs::write(&log, &text).unwrap();
        assert_eq!(said_last(&log, 15), format!("exec qemu\n{error}"));
        assert_eq!(said_last(&log, 1), error);

        let fatal = "2026-12-22T14:04:34.5Z reims-vgpu: fatal: the GPU was lost";
        std::fs::write(&log, format!("{text}{fatal}\n")).unwrap();
        assert_eq!(said_last(&log, 1), fatal, "the library's own end");
        std::fs::write(&log, "2026-12-22T14:04:34.4Z reims-vgpu INFO a: b\n").unwrap();
        assert!(said_last(&log, 15).ends_with("a: b"), "all there is");
    }

    // Reference is the old parser, including its rule for an unterminated tail.
    fn check_driver_scan(bytes: &[u8], widths: &[usize]) {
        let whole = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |n| n + 1);
        let expected = guest_drivers_said(&String::from_utf8_lossy(&bytes[..whole]));
        for &width in widths {
            let mut read = LogRead {
                head: vec![],
                at: 17,
                said: GuestDrivers::default(),
            };
            read.scan(BufReader::with_capacity(width, bytes));
            assert_eq!(read.at, 17 + whole as u64, "width {width}");
            assert_eq!(read.said, expected, "width {width}");
        }
    }

    #[test]
    fn driver_scan_preserves_priority_and_complete_lines_at_every_boundary() {
        let mut log = Vec::new();
        for line in [
            format!("  {DRIVERS_LEFT}unavailable"),
            format!("{WINDOW_STOPPED}one"),
            format!("{WINDOW_OFF_SCREEN}one"),
            GPU_LOST.to_string(),
            DRIVER_UPDATED.to_string(),
            format!("{NOT_ASKED_FOR}a{RUNS_ON}b"),
            format!("{DRAWS_ON_CPU}{CPU_RUNS_ON}software"),
            format!("{GPU_IS}0, one: automatic"),
            format!("{BUNDLE_NOT_USED}old \t"),
            BUNDLE_USED.to_string(),
            format!("{BUNDLE_NOT_USED}again"),
            format!("{BUNDLE_USED} {BUNDLE_NOT_USED}still absent"),
            format!("{GPU_IS}0, two: user{NAMED}x)"),
            NOT_ASKED_FOR.to_string(),
            DRAWS_ON_CPU.to_string(),
            "prefix ----".into(),
            "\u{2003}----\u{a0}".into(),
            format!("{BUNDLE_NOT_USED}ignored {DESKTOP_ENDED}"),
            format!("{GPU_LOST} precedes {DRIVERS_LEFT}"),
            format!("{CLOCK_SET}as asleep"),
            format!("{CLOCK_NOT_SET}no driver"),
        ] {
            log.extend_from_slice(line.as_bytes());
            log.extend_from_slice(b"\r\n");
            check_driver_scan(&log, &[1, 7, 31, 64, 4096]);
        }
        log.extend_from_slice(b"\xffreims-vgpu: guest bundle not used: a\xffb\r\n----");
        check_driver_scan(&log, &[1, 9, 13, 4096]);
    }

    #[test]
    fn driver_scan_handles_long_lines_and_split_utf8() {
        let noise = "x".repeat(700_000);
        let blank = "\u{2003}".repeat(150_000);
        let mut log = format!("{DRIVERS_LEFT}x\n{noise}----\n{blank}----\n");
        check_driver_scan(log.as_bytes(), &[4093, 131_071, 262_144]);
        log.push_str(&format!(
            "{noise}{BUNDLE_NOT_USED}{blank}details\n{noise}----\r\n"
        ));
        log.push_str(&format!("{noise}{GPU_LOST}"));
        check_driver_scan(log.as_bytes(), &[4093, 131_071, 262_144]);
    }

    /// The log is read from where the last read ended, a line QEMU is still writing left for the
    /// next, and from its start again once it was rotated: a start's new log.
    #[test]
    fn a_qemu_log_is_read_on_as_it_grows() {
        let d = std::env::temp_dir().join(format!("reims-ctl-drivers-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let log = d.join("qemu.log");
        let head = "reims-ctl 0.1.0 started t at 2026-12-02 08:00:00 -0800\n----\n";
        std::fs::write(&log, format!("{head}reims-vgpu INFO x: a boot\n")).unwrap();
        assert_eq!(guest_drivers_in(&log), GuestDrivers::default());
        let mut f = std::fs::OpenOptions::new().append(true).open(&log).unwrap();
        let (first, rest) = LEFT_LINE.split_at(20);
        f.write_all(first.as_bytes()).unwrap();
        assert_eq!(
            guest_drivers_in(&log),
            GuestDrivers::default(),
            "half a line"
        );
        f.write_all(rest.as_bytes()).unwrap();
        assert!(guest_drivers_in(&log).left);
        f.write_all(b"reims-vgpu INFO x: on\n").unwrap();
        assert!(guest_drivers_in(&log).left, "kept");
        drop(f);
        // The next start rotates the log: its first line names another time.
        std::fs::write(
            &log,
            head.replace("08:00:00", "08:05:00") + "reims-vgpu INFO x: a boot, and a longer one\n",
        )
        .unwrap();
        assert_eq!(guest_drivers_in(&log), GuestDrivers::default());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A start on reims-vgpu's GPU asks for Linux 7.2 or later: 7.1 is refused with the reason
    /// and what to do, as are Debian 13's 6.12 and the 6.18 line, and 7.2 and every later release
    /// start.
    #[test]
    fn a_start_on_our_gpu_asks_for_linux_7_2() {
        assert_eq!(kernel_version("6.12.117+deb13-amd64\n"), Some((6, 12)));
        assert_eq!(kernel_version("7.1.9-arch1-1"), Some((7, 1)));
        assert_eq!(kernel_version("7.3.3-1-cachyos"), Some((7, 3)));
        assert_eq!(kernel_version("7.2"), Some((7, 2)));
        assert_eq!(kernel_version("garbage"), None);
        let m = kernel_problem((7, 1)).unwrap();
        assert!(
            m.contains("Linux 7.1,") && m.contains("Linux 7.2 or later") && m.contains("udmabuf"),
            "{m}"
        );
        assert!(kernel_problem((6, 12)).is_some());
        assert!(kernel_problem((6, 18)).is_some());
        assert!(kernel_problem((7, 2)).is_none());
        assert!(kernel_problem((7, 3)).is_none());
        assert!(kernel_problem((8, 0)).is_none());
    }

    /// A start's check refuses a VM on reims-vgpu's GPU on Linux 7.1, naming the 7.2 it needs,
    /// and takes it on Linux 7.2: an arm64 VM, which x86-64 Linux runs on TCG, with no /dev/kvm.
    #[test]
    fn a_start_on_our_gpu_refuses_linux_7_1_itself() {
        let d = std::env::temp_dir().join(format!("reims-ctl-floor-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let config = "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
                      disk = \"disk.img\"\n[vmapple]\naux = \"aux.img\"\necid = \"0x1\"\n";
        std::fs::write(d.join(crate::vm::CONFIG_FILE), config).unwrap();
        std::fs::write(d.join("disk.img"), "").unwrap();
        std::fs::write(d.join("aux.img"), "").unwrap();
        let vm = Vm::load(&d).unwrap();
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let on = |v: (u32, u32)| {
            preflight_on(&vm, linux, &move || Some(v), &|| None).map_err(|e| e.to_string())
        };
        let (old, floor) = (on((7, 1)), on((7, 2)));
        let _ = std::fs::remove_dir_all(&d);
        let e = old.unwrap_err();
        assert!(
            e.contains("Linux 7.1,") && e.contains("Linux 7.2 or later"),
            "{e}"
        );
        assert_eq!(floor, Ok(()));
    }

    /// A start's check on Windows refuses an x86-64 VM where the Windows Hypervisor Platform is
    /// off or runs no hypervisor, saying which and what to do, and an arm64 VM, which runs
    /// without it, on neither.
    #[test]
    fn a_start_on_windows_says_what_its_hypervisor_lacks() {
        let d = std::env::temp_dir().join(format!("reims-ctl-whpx-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in ["disk", "opencore", "code", "vars", "aux"] {
            std::fs::write(d.join(f), "").unwrap();
        }
        let vm = |profile: &str, own: &str| {
            let config = format!(
                "name = \"t\"\nprofile = \"{profile}\"\ncpus = 2\nmemory_mib = 4096\n\
                 disk = \"disk\"\n{own}\n"
            );
            std::fs::write(d.join(crate::vm::CONFIG_FILE), config).unwrap();
            Vm::load(&d).unwrap()
        };
        let x86 = vm(
            "q35-x86_64",
            "[q35]\nopencore = \"opencore\"\nfirmware_code = \"code\"\nfirmware_vars = \"vars\"",
        );
        let arm = vm("vmapple-arm64", "[vmapple]\naux = \"aux\"\necid = \"0x1\"");
        let windows = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let on = |vm: &Vm, whpx: Option<bool>| {
            preflight_on(vm, windows, &|| None, &|| whpx).map_err(|e| e.to_string())
        };
        let (off, idle) = (on(&x86, None), on(&x86, Some(false)));
        let fine = [on(&x86, Some(true)), on(&arm, None), on(&arm, Some(false))];
        let _ = std::fs::remove_dir_all(&d);
        let (off, idle) = (off.unwrap_err(), idle.unwrap_err());
        assert!(
            off.contains("is off: turn it on in Windows Features"),
            "{off}"
        );
        assert!(off.contains("restart Windows"), "{off}");
        assert!(
            idle.contains("turn virtualization (VT-x or AMD-V) on"),
            "{idle}"
        );
        assert_eq!(fine, [Ok(()), Ok(()), Ok(())]);
    }

    /// A VM on Windows, `t`, whose settings name its GPU by the manifest `file` alone: under the
    /// GPU's `name` where there is one, else by the path only, as `--gpu FILE.json` gives it.
    fn vm_with_driver(env: &crate::testenv::Env, name: Option<&str>, file: &Path) -> (Vm, Host) {
        let d = env.root.join("vms/t");
        std::fs::create_dir_all(&d).unwrap();
        let mut config = format!(
            "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
             disk = \"disk.qcow2\"\n[gpu]\ndriver_file = \"{}\"\n",
            crate::testenv::toml_path(file)
        );
        if let Some(n) = name {
            config.push_str(&format!("name = \"{n}\"\n"));
        }
        config.push_str(
            "[q35]\nopencore = \"opencore.qcow2\"\nfirmware_code = \"OVMF_CODE.fd\"\n\
             firmware_vars = \"OVMF_VARS.fd\"\n",
        );
        std::fs::write(d.join(crate::vm::CONFIG_FILE), config).unwrap();
        let windows = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        (Vm::load(&d).unwrap(), windows)
    }

    fn intel(file: &Path) -> crate::gpu::GpuInfo {
        crate::gpu::GpuInfo {
            name: "Intel(R) UHD Graphics 630".into(),
            vendor_id: 0x8086,
            device_id: 0x3e9b,
            kind: "integrated".into(),
            driver_file: file.into(),
            shares_driver: false,
            shares_ids: false,
            driver_id: 0,
            past_manifest: false,
            driver_version: 0,
            driver_name: String::new(),
            driver_info: String::new(),
            pci: None,
            twin: false,
        }
    }

    /// A start of a VM whose GPU's manifest a driver update moved, as Windows moves an Intel
    /// driver's to a DriverStore directory of another hash and removes the old one: the start
    /// finds the GPU through the new manifest of the same file name, saves it in the VM's
    /// settings, says so once, and QEMU's loader is limited to the new one, not to the path
    /// that is gone. What another command saved in the settings meanwhile stays.
    #[test]
    fn a_start_finds_its_gpus_moved_driver_and_saves_it() {
        let env = crate::testenv::Env::new("refind-gpu");
        let store = env.root.join("DriverStore");
        let (old, new) = (
            store.join("iigd_dch.inf_amd64_0a1b2c3d/igvk64.json"),
            store.join("iigd_dch.inf_amd64_9f8e7d6c/igvk64.json"),
        );
        std::fs::create_dir_all(new.parent().unwrap()).unwrap();
        std::fs::write(&new, "{}").unwrap();
        let (mut vm, windows) = vm_with_driver(&env, Some("Intel(R) UHD Graphics 630"), &old);
        let mut theirs = Vm::load(&vm.dir).unwrap();
        theirs.config.cpus += 1;
        theirs.save().unwrap();
        let mut said = Vec::new();
        let new_ = new.clone();
        refind_gpu(
            &mut vm,
            windows,
            &move || vec![vec![intel(&new_)]],
            &mut |s| said.push(s.to_string()),
        )
        .unwrap();
        assert_eq!(vm.config.gpu.driver_file.as_deref(), Some(new.as_path()));
        let saved = Vm::load(&vm.dir).unwrap().config;
        assert_eq!(saved.gpu.driver_file.as_deref(), Some(new.as_path()));
        assert_eq!(saved.cpus, theirs.config.cpus);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(
            said[0].contains(&new.display().to_string()) && said[0].contains("is gone"),
            "{said:?}"
        );
        let inv = qemu::invocation(&vm, &crate::qemu::tests::ctx(windows)).unwrap();
        let files: Vec<&str> = (inv.env.iter())
            .filter(|(k, _)| k == "VK_DRIVER_FILES")
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(files, [new.to_string_lossy()]);
        // The next start finds it where it is, and says nothing.
        let mut again = Vec::new();
        let new_ = new.clone();
        refind_gpu(
            &mut vm,
            windows,
            &move || vec![vec![intel(&new_)]],
            &mut |s| again.push(s.to_string()),
        )
        .unwrap();
        assert!(again.is_empty(), "{again:?}");
    }

    /// A start asks for its GPU's driver and works on while the driver answers: once, for the VM
    /// with what the start adds to its environment, and again only where its GPU's settings
    /// changed meanwhile.
    #[test]
    fn a_start_works_on_while_its_gpus_driver_answers() {
        use std::sync::{Mutex, mpsc};
        let env = crate::testenv::Env::new("asked-driver");
        let old = env.root.join("icd/old.json");
        let (vm, host) = vm_with_driver(&env, Some("Intel(R) UHD Graphics 630"), &old);
        let extras = StartExtras::parse(None, &["ADDED=yes".to_string()]).unwrap();
        let (go, wait) = mpsc::channel::<()>();
        let (wait, asked) = (Mutex::new(wait), Arc::new(Mutex::new(Vec::new())));
        let seen = Arc::clone(&asked);
        let ask: Arc<AskDriver> = Arc::new(move |vm: &Vm, _| {
            let gone_on = wait.lock().unwrap().recv_timeout(Duration::from_secs(10));
            assert_eq!(vm.config.extra_env["ADDED"], "yes");
            seen.lock().unwrap().push(gone_on.is_ok());
            vm.config.gpu.driver_file.clone()
        });
        let first = AskedDriver::by(&vm, host, &extras, Arc::clone(&ask));
        go.send(()).unwrap();
        let mut starts = vm.clone();
        extras.apply(&mut starts.config);
        assert_eq!(first.answer(&starts), Some(old));
        assert_eq!(*asked.lock().unwrap(), [true], "the start waited");

        let first = AskedDriver::by(&vm, host, &extras, ask);
        let new = env.root.join("icd/new.json");
        starts.config.gpu.driver_file = Some(new.clone());
        go.send(()).unwrap();
        go.send(()).unwrap();
        assert_eq!(first.answer(&starts), Some(new));
    }

    /// A start of a VM whose GPU no driver offers now ends before QEMU runs, with one plain
    /// message that names the GPU and how to pick another, not the loader's; one whose settings
    /// name a manifest by its path alone, which is gone, names the path. Neither changes the
    /// settings.
    #[test]
    fn a_start_whose_gpu_has_no_driver_now_says_so() {
        let env = crate::testenv::Env::new("refind-gpu-gone");
        let old = env
            .root
            .join("DriverStore/iigd_dch.inf_amd64_0a1b2c3d/igvk64.json");
        let (mut vm, windows) = vm_with_driver(&env, Some("Intel(R) UHD Graphics 630"), &old);
        let saved = std::fs::read(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let e = refind_gpu(&mut vm, windows, &Vec::new, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Intel(R) UHD Graphics 630")
                && e.contains("has no driver installed now")
                && e.contains("reims-ctl set t --gpu"),
            "{e}"
        );
        assert!(!e.contains("vkCreateInstance"), "{e}");
        assert_eq!(
            std::fs::read(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            saved
        );
        let (mut typed, _) = vm_with_driver(&env, None, &old);
        let saved = std::fs::read(typed.dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let e = refind_gpu(
            &mut typed,
            windows,
            &|| panic!("nothing to look for"),
            &mut |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains(&old.display().to_string()) && e.contains("no longer there"),
            "{e}"
        );
        assert_eq!(
            std::fs::read(typed.dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            saved
        );
    }

    /// The command of a VM whose GPU's manifest a driver update moved, as `reims-ctl command`
    /// prints it, limits QEMU's loader to the manifest its start finds the GPU through, not to
    /// the path that is gone, and saves nothing, as only the start saves it; where no manifest
    /// offers the GPU now, the command names the saved one, and the start says why.
    #[test]
    fn the_command_of_a_vm_whose_gpu_driver_moved_names_it_where_it_is() {
        let env = crate::testenv::Env::new("command-refind-gpu");
        let store = env.root.join("DriverStore");
        let (old, new) = (
            store.join("iigd_dch.inf_amd64_0a1b2c3d/igvk64.json"),
            store.join("iigd_dch.inf_amd64_9f8e7d6c/igvk64.json"),
        );
        std::fs::create_dir_all(new.parent().unwrap()).unwrap();
        std::fs::write(&new, "{}").unwrap();
        let (vm, windows) = vm_with_driver(&env, Some("Intel(R) UHD Graphics 630"), &old);
        let saved = std::fs::read(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap();
        let files = |vm: &Vm| -> Vec<String> {
            let inv = qemu::invocation(vm, &crate::qemu::tests::ctx(windows)).unwrap();
            (inv.env.into_iter())
                .filter(|(k, _)| k == "VK_DRIVER_FILES")
                .map(|(_, v)| v)
                .collect()
        };
        let new_ = new.clone();
        let printed = as_started(&vm, windows, &move || vec![vec![intel(&new_)]]);
        assert_eq!(files(&printed), [new.to_string_lossy()]);
        assert_eq!(
            std::fs::read(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap(),
            saved,
            "the command saves nothing"
        );
        let printed = as_started(&vm, windows, &Vec::new);
        assert_eq!(files(&printed), [old.to_string_lossy()]);
    }

    /// A stop waits for QEMU to end after `quit` for as long as QEMU's own exit may take before
    /// it ends QEMU: 5 s for the reads of the displays and 5 s for the library's release as the
    /// reims-graphics device is torn down, 3.51 s for the flush of the guest's disk, 5 s for the
    /// library's quiesce, and the longest whole exit measured on the OS, 0.44 s on Linux and
    /// 28.1 s on Windows. So 19 s on Linux and macOS, and on Windows 60 s, past its 46.61 s. A
    /// wait short of the sum, 10 s or 18.949 s with Linux's exit, does not cover it.
    #[test]
    fn the_wait_after_quit_covers_qemu_s_bounded_exit() {
        use crate::os::{QEMU_EXIT_MEASURED, QUIT_WAIT, covers_qemu_exit, qemu_exit_bound};
        assert!(covers_qemu_exit(QUIT_WAIT, QEMU_EXIT_MEASURED));
        let linux = Duration::from_millis(440);
        let windows = Duration::from_millis(28_100);
        assert_eq!(qemu_exit_bound(linux), Duration::from_millis(18_950));
        assert_eq!(qemu_exit_bound(windows), Duration::from_millis(46_610));
        #[cfg(unix)]
        assert_eq!(
            (QUIT_WAIT, QEMU_EXIT_MEASURED),
            (Duration::from_secs(19), linux)
        );
        #[cfg(windows)]
        assert_eq!(
            (QUIT_WAIT, QEMU_EXIT_MEASURED),
            (Duration::from_secs(60), windows)
        );
        assert!(!covers_qemu_exit(Duration::from_secs(10), linux));
        assert!(!covers_qemu_exit(Duration::from_millis(18_949), linux));
        assert!(covers_qemu_exit(Duration::from_millis(18_950), linux));
        assert!(!covers_qemu_exit(Duration::from_secs(46), windows));
    }

    /// After a SIGTERM where QMP's `quit` had no answer from QEMU, a stop waits for QEMU's whole
    /// exit before it sends SIGKILL, since QEMU takes SIGTERM as a `quit` and begins that exit
    /// then; after a `quit` that QEMU answered, SIGTERM asks nothing more, and the stop waits 5 s,
    /// as after SIGKILL or TerminateProcess, for the OS to end the process.
    #[test]
    fn a_sigterm_that_begins_qemu_s_exit_waits_for_the_whole_exit() {
        let five = Duration::from_secs(5);
        let waits: Vec<_> = (crate::os::ENDS.iter())
            .map(|end| (end.said, end_wait(end, false), end_wait(end, true)))
            .collect();
        #[cfg(unix)]
        assert_eq!(
            waits,
            [
                ("powered off (SIGTERM)", crate::os::QUIT_WAIT, five),
                ("killed (SIGKILL)", five, five),
            ]
        );
        #[cfg(windows)]
        assert_eq!(waits, [("killed (TerminateProcess)", five, five)]);
    }

    /// The limit at which an NVIDIA GPU takes a guest uncopied is a mapping per 4 KiB page of it
    /// past the library's 16,384 and 8,192, as the library's own line names it
    #[test]
    fn the_suggested_max_map_count_covers_a_guest_in_4k_pages() {
        let x86 = Profile::Q35X86_64;
        assert_eq!(max_map_count(16 * 1024, x86, 4096), (4_218_880, 8_388_608));
        assert_eq!(max_map_count(4096, x86, 4096), (1_073_152, 2_097_152));
        assert_eq!(max_map_count(2048, x86, 4096), (548_864, 1_048_576));
        assert!(map_count_note(8_388_608, 16 * 1024, x86, 4096).is_none());
        let note = map_count_note(65_530, 16 * 1024, x86, 4096).unwrap();
        assert!(
            note.contains("past about 159 MB of a 16 GB guest's memory"),
            "{note}"
        );
        assert!(note.contains("vm.max_map_count=8388608"), "{note}");
    }

    /// An arm64 guest's pages are 16 KiB, so it takes a quarter of the mappings an x86-64 guest of
    /// as much RAM does, on a host of 4 KiB pages as on one of 16, and the note names no higher
    /// limit than that. A host of 64 KiB pages maps nothing smaller, so there it takes a quarter
    /// of those again
    #[test]
    fn the_suggested_max_map_count_covers_an_arm64_guest_in_16k_pages() {
        let arm64 = Profile::VmappleArm64;
        for host_page in [4096, 16_384] {
            let count = |memory_mib| max_map_count(memory_mib, arm64, host_page);
            assert_eq!(count(16 * 1024), (1_073_152, 2_097_152));
            assert_eq!(count(8 * 1024), (548_864, 1_048_576));
        }
        assert_eq!(
            max_map_count(16 * 1024, arm64, 65_536),
            (286_720, 1_048_576)
        );
        assert!(map_count_note(1_048_576, 8 * 1024, arm64, 16_384).is_none());
        let note = map_count_note(1_048_576, 16 * 1024, arm64, 16_384).unwrap();
        assert!(
            note.contains("past about 16000 MB of a 16 GB guest's memory"),
            "{note}"
        );
        assert!(note.contains("vm.max_map_count=2097152"), "{note}");
    }

    /// The limit is told for the VM that needs the most mappings, which is not always the one with
    /// the most RAM, and for a new VM only where there are none
    #[test]
    fn the_guest_that_needs_the_most_mappings_sets_the_max_map_count() {
        let (x86, arm64) = (Profile::Q35X86_64, Profile::VmappleArm64);
        let new = (16 * 1024, x86);
        let vms = [(16 * 1024, arm64), (8 * 1024, x86), (4096, x86)];
        assert_eq!(most_mapped(vms, new, 4096), (8 * 1024, x86));
        let one = [(8 * 1024, arm64)];
        assert_eq!(most_mapped(one, new, 4096), (8 * 1024, arm64));
        assert_eq!(most_mapped([], new, 4096), new);
    }

    /// Doctor gives the limit on every host, and what raising it brings only where the GPU copies
    #[test]
    fn doctors_line_on_the_max_map_count_has_the_limit_and_the_note_where_it_helps() {
        let new = (16 * 1024, Profile::VmappleArm64);
        let line = |n, copies| map_count_line(n, [], new, 16_384, copies);
        assert_eq!(line(65_530, false), "65530");
        assert_eq!(line(2_097_152, true), "2097152");
        let said = line(65_530, true);
        assert!(said.starts_with("65530: on an NVIDIA GPU"), "{said}");
        assert!(said.contains("vm.max_map_count=2097152"), "{said}");
    }

    /// A start QEMU ended on a host port it could not forward, where QEMU names only the rule,
    /// names the port, the VM's setting that takes it (a forward of either protocol, or its SSH
    /// port) and why: here another socket holds it. QEMU's other ends, and a rule the VM does not
    /// ask for, add nothing to its log's tail.
    #[test]
    fn a_start_on_a_held_host_port_names_the_forward_and_the_port() {
        let config = r#"
            name = "mac"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
        "#;
        let mut vm = Vm {
            dir: std::env::temp_dir(),
            config: toml::from_str(config).unwrap(),
        };
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let t = tcp.local_addr().unwrap().port();
        let udp = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let u = udp.local_addr().unwrap().port();
        // QEMU's line as it ends such a start, with the time `-msg timestamp=on` puts first.
        let qemu = |rule: &str| {
            format!(
                "----\n2026-12-06T22:05:25.996064Z qemu-system-x86_64: -netdev \
                 user,id=net0,ipv6=off,hostfwd={rule}: Could not set up host forwarding rule \
                 '{rule}'"
            )
        };
        let held = "another program, or another VM, holds that port";
        vm.config.network.ssh_port = None;
        vm.config.network.forwards = vec![
            crate::vm::Forward::parse(&format!("tcp:127.0.0.1:{t}-:22")).unwrap(),
            crate::vm::Forward::parse(&format!("udp:127.0.0.1:{u}-:5353")).unwrap(),
        ];
        let log = qemu(&format!("tcp:127.0.0.1:{t}-:22"));
        let said = exited_message(&vm, &log, None, false);
        assert!(
            said.starts_with(&format!("QEMU exited:\n{log}\n")),
            "{said}"
        );
        assert!(
            said.contains(&format!(
                "mac: QEMU could not forward host port tcp:127.0.0.1:{t}, which its forward \
                 tcp:127.0.0.1:{t}-:22 takes: {held}. reims-ctl set mac --forward gives it"
            )),
            "{said}"
        );
        let log = qemu(&format!("udp:127.0.0.1:{u}-:5353"));
        let said = exited_message(&vm, &log, None, false);
        assert!(
            said.contains(&format!(
                "host port udp:127.0.0.1:{u}, which its forward udp:127.0.0.1:{u}-:5353 takes: \
                 {held}"
            )),
            "{said}"
        );
        vm.config.network.forwards.clear();
        vm.config.network.ssh_port = Some(t);
        let log = qemu(&format!("tcp:127.0.0.1:{t}-:22"));
        let said = exited_message(&vm, &log, None, false);
        assert!(
            said.contains(&format!(
                "host port tcp:127.0.0.1:{t}, which its SSH port takes: {held}. reims-ctl set \
                 mac --ssh-port PORT gives it another"
            )),
            "{said}"
        );
        for log in [
            qemu("tcp:127.0.0.1:1-:22"),
            "qemu: another error".to_string(),
        ] {
            assert_eq!(
                exited_message(&vm, &log, None, false),
                format!("QEMU exited:\n{log}")
            );
        }
        drop((tcp, udp));
    }

    /// A start whose QEMU found a library gone, on Linux and on macOS, says what to run; that of a
    /// suspended VM, whose QEMU no update replaces, does not.
    #[test]
    fn a_start_on_a_qemu_whose_library_is_gone_says_to_update() {
        let env = crate::testenv::Env::new("library-gone");
        let vm = &two_on_one_disk(&env)[0];
        let linux = "----\nqemu-system-x86_64: error while loading shared libraries: \
                     libfdt.so.1: cannot open shared object file: No such file or directory";
        let mac = "----\ndyld[411]: Library not loaded: /opt/homebrew/opt/dtc/lib/libfdt.1.dylib";
        for log in [linux, mac] {
            let said = exited_message(vm, log, None, false);
            assert!(said.contains("Run reims-ctl update"), "{said}");
        }
        // A release archive's QEMU loads this system's libraries, so an update brings none.
        let root = env.root.join("unpacked");
        std::fs::create_dir_all(root.join("qemu/bin")).unwrap();
        std::fs::write(root.join("THIRD-PARTY.txt"), "").unwrap();
        let qemu = root.join("qemu/bin").join(vm.config.profile.qemu_binary());
        std::fs::write(&qemu, "").unwrap();
        env.set("REIMS_CTL_QEMU", &qemu);
        let said = exited_message(vm, linux, None, false);
        let note = "QEMU needs a library this system doesn't have, libfdt.so.1. To get it, install";
        assert!(
            said.contains(note) && !said.contains("reims-ctl update"),
            "{said}"
        );
        crate::suspend::suspended_on(&vm.dir, &[]);
        assert!(!exited_message(vm, linux, None, false).contains("reims-ctl update"));
    }

    /// A suspended VM's start that QEMU ended for a held host port, or for want of memory, does not
    /// name `reims-ctl set`, which refuses the VM until it is back: it says to start the VM again
    /// once the port is free, and to free memory.
    #[test]
    fn a_suspended_vms_refused_start_names_no_setting_it_cant_change() {
        let env = crate::testenv::Env::new("suspended-refused");
        let mut vm = two_on_one_disk(&env).remove(0);
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = tcp.local_addr().unwrap().port();
        vm.config.network.ssh_port = Some(port);
        let log = format!(
            "qemu-system-x86_64: Could not set up host forwarding rule 'tcp:127.0.0.1:{port}-:22'"
        );
        let refused = || exited_message(&vm, &log, Some(RamRefused::Silent), false);
        let name = vm.name();
        let said = refused();
        for setting in ["--ssh-port PORT", "--memory SIZE"] {
            assert!(
                said.contains(&format!("reims-ctl set {name} {setting}")),
                "{said}"
            );
        }
        crate::suspend::suspended_on(&vm.dir, &[]);
        let said = refused();
        assert!(!said.contains("reims-ctl set"), "{said}");
        assert!(
            said.contains(&format!(
                "another program, or another VM, holds that port. {name} is suspended, and its \
                 ports can't change until it is back: reims-ctl start {name} brings it back once \
                 the port is free"
            )),
            "{said}"
        );
        assert!(
            said.contains("Free some, as its RAM can't change while it is suspended"),
            "{said}"
        );
    }

    /// A start QEMU ended because it could not lock the VM's disk, where the start found the
    /// unfinished copy of an earlier start's compaction, names that compaction's qemu-img as what
    /// may hold the lock. Without that copy, or with the lock refused on another image, it adds
    /// nothing to QEMU's lines.
    #[test]
    fn a_start_on_a_locked_disk_names_a_compaction_left_running() {
        let config = r#"
            name = "mac"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
        "#;
        let vm = Vm {
            dir: std::path::PathBuf::from("/vms/mac"),
            config: toml::from_str(config).unwrap(),
        };
        // QEMU's lines as it ends such a start, with the time `-msg timestamp=on` puts first.
        let locked = |image: &str| {
            format!(
                "2026-12-15T21:30:02.118303Z qemu-system-x86_64: -drive \
                 id=disk,if=none,format=qcow2,file={image}: Failed to get \"write\" lock\nIs \
                 another process using the image [{image}]?"
            )
        };
        let log = locked("/vms/mac/disk.qcow2");
        let note = "mac: its disk is locked, which a compaction an earlier start left running may \
                    hold: this start found that compaction's unfinished copy beside the disk. Its \
                    qemu-img lets go of the disk once it ends";
        assert_eq!(
            exited_message(&vm, &log, None, true),
            format!("QEMU exited:\n{log}\n{note}")
        );
        assert_eq!(
            exited_message(&vm, &log, None, false),
            format!("QEMU exited:\n{log}")
        );
        let other = locked("/vms/mac/opencore.qcow2");
        assert_eq!(
            exited_message(&vm, &other, None, true),
            format!("QEMU exited:\n{other}")
        );
        // A disk killed with its counts unwritten, on a full host disk: that, not damage, is why.
        let unrepaired = |why: &str| {
            format!(
                "qemu-system-x86_64: -drive id=disk,if=none,format=qcow2,file=/vms/mac/disk.qcow2,\
                 lazy-refcounts=on: Could not repair dirty image: {why}"
            )
        };
        let full = unrepaired("No space left on device");
        assert_eq!(
            exited_message(&vm, &full, None, false),
            format!(
                "QEMU exited:\n{full}\nmac: the host's disk is full. QEMU was cut off when the VM \
                 last ran, so it first counts again which parts of the VM's disk image are in \
                 use, and that takes a little room. Free space on the disk that holds {}, then \
                 start the VM again: nothing in it is lost",
                crate::paths::tilde(&vm.disk())
            )
        );
        let other = unrepaired("Input/output error");
        assert_eq!(
            exited_message(&vm, &other, None, false),
            format!("QEMU exited:\n{other}")
        );
    }

    /// Why a host refuses a forward's port, as a bind of it answers: a port below Linux's
    /// unprivileged floor takes a right the user lacks, which the note names with the floor; a
    /// port that binds once QEMU has ended was let go meanwhile; with no bind made, the note names
    /// both causes.
    #[test]
    fn a_forwards_refused_port_says_why_the_host_refused_it() {
        let smb = crate::vm::Forward::parse("tcp:0.0.0.0:445-:445").unwrap();
        let denied = || std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let note = forward_note("mac", &smb, false, Some(Err(denied())), Some(1024), false);
        assert_eq!(
            note,
            "mac: QEMU could not forward host port tcp:0.0.0.0:445, which its forward \
             tcp:0.0.0.0:445-:445 takes: on this host a port below 1024 takes a right this user \
             lacks (net.ipv4.ip_unprivileged_port_start is 1024). reims-ctl set mac --forward \
             gives it another host port, and replaces all of its forwards: give each of them \
             again (reims-ctl show mac lists them)"
        );
        let note = forward_note("mac", &smb, false, Some(Err(denied())), None, false);
        assert!(
            note.contains("takes: this user may not bind it ("),
            "{note}"
        );
        let note = forward_note("mac", &smb, false, Some(Ok(())), Some(1024), false);
        assert!(
            note.contains("takes: it binds now, so what held it"),
            "{note}"
        );
        // Not bound (Windows, every interface): the rule and the setting, with both causes.
        let note = forward_note("mac", &smb, false, None, None, false);
        assert!(
            note.contains(
                "tcp:0.0.0.0:445-:445 takes: another program, or another VM, may hold that port, \
                 or this user may not bind it. reims-ctl set mac --forward"
            ),
            "{note}"
        );
    }

    /// A start whose VM's RAM leaves the host under 2 GiB says so, with what is left, or with
    /// what the host has where the RAM is more, and names the command that gives the VM less, but
    /// for a suspended VM, which the command refuses; one that leaves 2 GiB says nothing.
    #[test]
    fn a_start_that_leaves_the_host_short_of_memory_says_so() {
        assert_eq!(short_host_note("mac", 8192, 0, 0, 10240, false), None);
        assert_eq!(
            short_host_note("mac", 8192, 0, 0, 9728, false).as_deref(),
            Some(
                "mac takes 8 GB of RAM, which leaves this host 1.5 GB free, so the whole \
                 computer may become slow or stop responding: close programs, or give the VM less \
                 with reims-ctl set mac --memory SIZE"
            )
        );
        for free in [8192, 3584] {
            let note = short_host_note("mac", 8192, 0, 0, free, false).unwrap();
            let has = format!(
                "mac takes 8 GB of RAM, and this host has {} free",
                gib(free)
            );
            assert!(note.starts_with(&has), "{note}");
        }
        // What runs the VM takes its own beside the RAM.
        assert_eq!(short_host_note("mac", 8192, 4096, 0, 14336, false), None);
        let note = short_host_note("mac", 8192, 4096, 0, 13312, false).unwrap();
        let has = "mac takes 8 GB of RAM and up to 4 GB more as it runs, which leaves this host 1 GB free";
        assert!(note.starts_with(has), "{note}");
        let note = short_host_note("mac", 8192, 0, 0, 9728, true).unwrap();
        let end = ": close programs, as its RAM can't change while it is suspended";
        assert!(note.ends_with(end), "{note}");
    }

    /// On a computer of 8 GB with 6 free, a VM of 4 whose GPU shares the CPU's memory is told of, with
    /// what its graphics may take, and one on a card of its own isn't. Where the memory is enough
    /// either way, the host's GPUs are not asked; where it is short either way, only a GPU that
    /// shares it has the graphics counted.
    #[test]
    fn a_start_counts_the_graphics_of_a_gpu_that_shares_the_hosts_memory() {
        let mut vm = qemu::tests::q35_vm();
        vm.config.memory_mib = 4096;
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let said = |beside, free, kind: &str| {
            let gpu = crate::gpu::tests::gpu("A GPU", (0x8086, 1), kind, "/icd/a.json");
            short_host_of(&vm, linux, beside, free, false, &|| vec![gpu.clone()])
        };
        let note = said(0, 6144, "integrated").unwrap();
        let has = " takes 4 GB of RAM and up to 2.5 GB more for its graphics, and this host has 6 GB \
                   free, so the whole computer may become slow or stop responding";
        assert!(note.contains(has), "{note}");
        assert_eq!(said(0, 6144, "discrete"), None);
        let note = said(0, 5120, "discrete").unwrap();
        assert!(note.contains(" takes 4 GB of RAM, which leaves"), "{note}");
        let note = said(1024, 8192, "integrated").unwrap();
        let has = " 4 GB of RAM and up to 3.5 GB more as it runs, 2.5 GB of that for its graphics, \
                   which leaves this host 0.5 GB free";
        assert!(note.contains(has), "{note}");
        let unasked = || panic!("the host's GPUs were asked");
        assert_eq!(short_host_of(&vm, linux, 0, 8704, false, &unasked), None);
    }

    /// A start on Windows of a VM that may commit more than Windows has left says both, and what
    /// helps; one with room enough says nothing.
    #[test]
    fn a_start_that_windows_may_have_no_memory_for_says_so() {
        assert_eq!(commit_note("mac", 13312, 13312, false), None);
        assert_eq!(
            commit_note("mac", 13312, 9728, false).as_deref(),
            Some(
                "mac may take up to 13 GB of memory, and Windows has 9.5 GB left to give, its page \
                 file included, so the VM may not start, or may run out of memory later: close \
                 programs, or give the VM less with reims-ctl set mac --memory SIZE"
            )
        );
        let note = commit_note("mac", 13312, 9728, true).unwrap();
        assert!(note.ends_with("as its RAM can't change while it is suspended"));
    }

    /// This host says what it can give, and no more than its RAM.
    #[test]
    fn this_hosts_free_memory_is_within_its_ram() {
        let free = crate::os::memory_free_mib().unwrap();
        assert!(
            free > 0 && free <= crate::os::memory_mib().unwrap(),
            "{free}"
        );
    }

    /// A start QEMU did not survive on Linux, with no error of its own or with its allocation's,
    /// names the memory the VM's RAM needs and what the host has available.
    #[test]
    fn a_vm_whose_qemu_ends_silently_is_told_what_its_ram_needs() {
        let note = memory_note("mac", 8192, Some(3584), RamRefused::Silent, false);
        assert!(
            note.starts_with("QEMU ended without an error of its own")
                && note.contains("mac needs 8 GB of free memory to start")
                && note.contains("this host has 3.5 GB available now")
                && note.contains("reims-ctl set mac --memory SIZE"),
            "{note}"
        );
        let note = memory_note("mac", 8192, Some(3584), RamRefused::Allocation, false);
        assert!(
            note.starts_with("QEMU could not allocate the VM's RAM: mac needs 8 GB")
                && note.contains("this host has 3.5 GB available now")
                && note.contains("reims-ctl set mac --memory SIZE"),
            "{note}"
        );
    }

    /// A start that loaded its GPU's own Vulkan driver alone runs once more with every driver where
    /// the library opened no GPU: a GPU below what the library asks of one is passed over for
    /// another then, as before a start limited the loader. The GPU stays named, its other
    /// variables too; the second try, another error, and drivers the VM or the user names get no
    /// more tries. So does a start that left NVIDIA's driver out.
    #[test]
    fn a_start_whose_gpu_the_library_cannot_use_loads_every_driver() {
        let log = "2026-12-23T08:00:00.1Z reims-vgpu: MTLCreateSystemDefaultDevice: \
                   metal2vulkan-runtime refused it (AMD Radeon 780M Graphics: Vulkan 1.1); refused \
                   (rt-refused-no-device), the first of its kind\n\
                   qemu-system-x86_64: -device reims-graphics-pci: no device";
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let own = Ctx {
            gpu_driver: Some("/icd/radeon.json".into()),
            ..qemu::tests::ctx(linux)
        };
        let all = qemu::tests::ctx(linux);
        let var = |k: &str, v: &str| (k.to_string(), v.to_string());
        let pick = var("MESA_VK_DEVICE_SELECT", "1002:1900");
        let of = |env: &[(String, String)]| Invocation {
            program: "/bin/qemu".into(),
            args: vec!["-S".into()],
            env: env.to_vec(),
            unset: Vec::new(),
            dirs: Vec::new(),
        };
        let limited = of(&[
            pick.clone(),
            var("VK_DRIVER_FILES", "/icd/radeon.json"),
            var("VK_ICD_FILENAMES", "/icd/radeon.json"),
        ]);
        let every = every_driver_after(log, &own, &limited).unwrap();
        assert_eq!(every.env, std::slice::from_ref(&pick));
        assert_eq!(
            (&every.program, &every.args),
            (&limited.program, &limited.args)
        );

        assert!(every_driver_after(log, &own, &every).is_none());
        assert!(every_driver_after(log, &all, &limited).is_none());
        let users = of(&[pick, var("VK_DRIVER_FILES", "/icd/users.json")]);
        assert!(every_driver_after(log, &own, &users).is_none());
        let but_nvidia = var(crate::gpu::WITHOUT_NVIDIA.0, crate::gpu::WITHOUT_NVIDIA.1);
        let left_out = Ctx {
            without_nvidia: true,
            ..qemu::tests::ctx(linux)
        };
        let started = of(&[var("A", "b"), but_nvidia]);
        let every = every_driver_after(log, &left_out, &started).unwrap();
        assert_eq!(every.env, [var("A", "b")]);
        assert!(every_driver_after(log, &left_out, &every).is_none());
        assert!(every_driver_after(log, &all, &started).is_none());
        let other = "qemu-system-x86_64: -device reims-graphics-pci: no memory";
        assert!(every_driver_after(other, &own, &limited).is_none());
    }

    /// A start whose library opened no GPU, or found no Vulkan driver, says in plain words that the
    /// VM can't run here, after the library's; another end does not.
    #[test]
    fn a_start_with_no_gpu_it_can_use_says_so() {
        let env = crate::testenv::Env::new("no-gpu-opened");
        let vm = &two_on_one_disk(&env)[0];
        let log = "2026-12-23T08:00:00.1Z reims-vgpu: MTLCreateSystemDefaultDevice: \
                   metal2vulkan-runtime refused it (Old card: Vulkan 1.1); refused \
                   (rt-refused-no-device), the first of its kind";
        let said = exited_message(vm, log, None, false);
        assert!(
            said.starts_with(&format!("QEMU exited:\n{log}\n"))
                && said.contains(&format!(
                    "\n{} can't run on this computer as it is: ",
                    vm.name()
                )),
            "{said}"
        );
        let none = "metal2vulkan-runtime refused it (vkCreateInstance failed: Unable to find a \
                    Vulkan driver; Vulkan { call: \"vkCreateInstance\", result: \
                    ERROR_INCOMPATIBLE_DRIVER }); the first of \
                    Vulkan-vkCreateInstance-ERROR_INCOMPATIBLE_DRIVER (rt-refused-vulkan)";
        let said = exited_message(vm, none, None, false);
        assert!(
            said.contains(" can't run on this computer as it is: "),
            "{said}"
        );
        let other = exited_message(vm, "qemu-system-x86_64: no disk", None, false);
        assert_eq!(other, "QEMU exited:\nqemu-system-x86_64: no disk");
    }

    /// Issue 426: on a host whose counter runs at 1 GHz, an arm64 VM is told of only where
    /// Ambrosia's last boot couldn't have its kernel count at 24 MHz, in Ambrosia's own words.
    #[test]
    fn a_macos_that_cannot_count_at_24_mhz_is_told_of() {
        let env = crate::testenv::Env::new("counter");
        let mut vm = two_on_one_disk(&env).into_iter().next().unwrap();
        vm.config.profile = Profile::VmappleArm64;
        assert_eq!(counter_warning(&vm), None);
        let scaled = "ambrosia: the counter runs at 1000000000 Hz: the kernel's 882 reads of it and \
                      4 settings of its timer now count at 24 MHz\n";
        let not = "ambrosia: the counter runs at 1000000000 Hz, and macOS expects 24 MHz: the kernel \
                   can't be made to count so, as its code has spare room for 700 of 886 changes\n";
        std::fs::create_dir_all(vm.logs_dir()).unwrap();
        for (log, told) in [
            (format!("ambrosia: Ambrosia 0.1.7\n{scaled}"), false),
            (format!("ambrosia: Ambrosia 0.1.7\n{not}Darwin\n"), true),
            // macOS was updated in the VM and restarted.
            (format!("{scaled}{not}"), true),
            (format!("{not}{scaled}"), false),
        ] {
            std::fs::write(vm.serial_log(), &log).unwrap();
            let said = counter_warning(&vm);
            assert_eq!(said.is_some(), told, "{log}");
            assert!(said.is_none_or(|s| s.contains("at 1000 MHz")));
        }
        vm.config.profile = Profile::Q35X86_64;
        std::fs::write(vm.serial_log(), not).unwrap();
        assert_eq!(counter_warning(&vm), None);
        use crate::host::fast_counter;
        assert!(fast_counter("kvm", Some(1_000_000_000)));
        for (accel, hz) in [
            ("kvm", Some(crate::host::MACS_COUNTER_HZ)),
            ("kvm", Some(19_200_000)),
            ("kvm", None),
            ("hvf", Some(1_000_000_000)),
            ("tcg", Some(1_000_000_000)),
        ] {
            assert!(!fast_counter(accel, hz), "{accel} at {hz:?}");
        }
    }

    /// A VM drawn on the CPU is told of, by the implementation's name, while it runs and until its
    /// next start; one whose settings pick that implementation is not.
    #[test]
    fn a_vm_drawn_on_the_cpu_is_told_of() {
        let env = crate::testenv::Env::new("drawn-on-cpu");
        let mut vm = two_on_one_disk(&env).into_iter().next().unwrap();
        let head = "reims-ctl 0.1.0 started a at now\nqemu-system-x86_64\n----\n";
        let line = "2026-12-23T10:00:00.1Z reims-vgpu WARN reims_vgpu_vulkan::device_choice: \
                    drawing on the CPU, which is very slow: the VM runs on llvmpipe (LLVM 21.1, \
                    256 bits)\n";
        let log = vm.qemu_log();
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        std::fs::write(&log, format!("{head}{line}")).unwrap();
        assert_eq!(on_cpu(&vm), None);
        let mut qemu = test_qemu(&vm.pidfile());
        let cpu = "llvmpipe (LLVM 21.1, 256 bits)";
        assert_eq!(on_cpu(&vm).as_deref(), Some(cpu));
        let said = guest_drivers_warning(&vm);
        assert!(said.contains(&on_cpu_warning(vm.name(), cpu)), "{said:?}");
        vm.config.gpu.name = Some(cpu.into());
        assert_eq!(on_cpu(&vm), None);
        let _ = qemu.kill();
        let _ = qemu.wait();
        let next = guest_drivers_said(&format!("{head}{line}{head}"));
        assert_eq!(next, GuestDrivers::default());
    }

    /// A start's QEMU ended for want of memory for the VM's RAM where it takes all of it as it
    /// starts, on Linux and Windows, and its log shows it: on Linux, QEMU ended silently after the
    /// command or said its allocation failed; on Windows, QEMU said it could not set up the RAM, as
    /// a 32 GiB VM's start a user met did. Another error, and a VM on a Mac, whose RAM is taken as
    /// the guest touches it, are not.
    #[test]
    fn a_start_that_ended_for_want_of_ram_is_told_from_qemus_log() {
        use crate::host::Arch;
        let host = |os| Host {
            os,
            arch: Arch::X86_64,
        };
        let (linux, windows, mac) = (host(Os::Linux), host(Os::Windows), host(Os::Mac));
        let (q35, arm) = (Profile::Q35X86_64, Profile::VmappleArm64);
        let command = "export REIMS_VGPU_LOG=warn\nexec qemu-system-x86_64 \\\n  -object \
                       memory-backend-ram,id=ram,size=32768M,share=on\n----";
        assert_eq!(ram_refused(command, q35, linux), Some(RamRefused::Silent));
        assert_eq!(ram_refused(command, arm, linux), Some(RamRefused::Silent));
        assert_eq!(ram_refused(command, arm, mac), None);
        let prealloc = format!(
            "{command}\nqemu-system-x86_64: qemu_prealloc_mem: preallocating memory failed: \
             Cannot allocate memory"
        );
        assert_eq!(
            ram_refused(&prealloc, q35, linux),
            Some(RamRefused::Allocation)
        );
        let other = format!("{command}\nqemu-system-x86_64: -drive file=disk.qcow2: No such file");
        assert_eq!(ram_refused(&other, q35, linux), None);

        let commit = format!(
            "{command}\nC:\\qemu\\qemu-system-x86_64.exe: -object \
             memory-backend-ram,id=ram,size=32768M,share=on: Cannot set up guest memory 'ram': \
             Failed to CreateFileMapping: Insufficient system resources exist to complete the \
             requested service."
        );
        assert_eq!(ram_refused(&commit, q35, windows), Some(RamRefused::Commit));
        let beside = format!(
            "{command}\nqemu-system-aarch64.exe: rootstock: Windows has no 1024 MiB of memory for the \
             monitor beside the guest's: The paging file is too small for this operation to \
             complete."
        );
        assert_eq!(ram_refused(&beside, arm, windows), Some(RamRefused::Beside));
        assert_eq!(retry_after(Some(RamRefused::Beside), 1), Some(COMMIT_RETRY));
        // On Windows, QEMU says why it ended: an end with no error of its own is not taken for
        // the RAM's.
        assert_eq!(ram_refused(command, q35, windows), None);
        assert_eq!(ram_refused(&other, q35, windows), None);
    }

    /// A start Windows refused the VM's RAM names the RAM QEMU commits as it starts, what
    /// Windows can commit now and what to do: with less room than the VM needs, close programs
    /// or give it less; with enough, as when the next start a user met worked 29 s later, start
    /// it again; and where Windows does not say, the same as with too little.
    #[test]
    fn a_start_windows_refused_ram_names_what_it_can_commit() {
        let note = memory_note(
            "mac",
            32768,
            Some(20 * 1024 + 512),
            RamRefused::Commit,
            false,
        );
        assert_eq!(
            note,
            "Windows did not give mac its 32 GB of RAM: QEMU commits all of a VM's RAM as it \
             starts, against Windows' commit limit (the host's RAM and page file together), and \
             Windows can commit 20.5 GB more now. Close programs to free memory, or give it less \
             with reims-ctl set mac --memory SIZE, and start it again"
        );
        let note = memory_note("mac", 32768, Some(40 * 1024), RamRefused::Commit, false);
        assert!(
            note.ends_with(
                "Windows can commit 40 GB more now, enough for it, so starting it again may \
                 work. If it does not, close programs to free memory, or give it less with \
                 reims-ctl set mac --memory SIZE"
            ),
            "{note}"
        );
        let note = memory_note("mac", 32768, None, RamRefused::Commit, false);
        assert!(
            note.ends_with(
                "(the host's RAM and page file together). Close programs to free memory, or give \
                 it less with reims-ctl set mac --memory SIZE, and start it again"
            ),
            "{note}"
        );
        // What Rootstock needs beside it counts too: room for the RAM alone is not enough.
        let beside = |room| memory_note("mac", 8192, Some(room), RamRefused::Beside, false);
        let note = beside(8704);
        assert!(
            note.starts_with(
                "Windows did not give mac 8 GB of RAM and the 1 GB or more that Rootstock takes \
                 beside it: QEMU commits all of a VM's RAM, and Rootstock's memory with it, as it \
                 starts"
            ) && note.contains("can commit 8.5 GB more now. Close programs"),
            "{note}"
        );
        assert!(beside(9216).contains("enough for it"));
    }

    /// A start Windows refused the VM's RAM runs once more after a wait, as a user's start run
    /// again 29 s later worked; a second refusal, and every other end of QEMU, end the start.
    #[test]
    fn a_start_windows_refused_ram_runs_once_more() {
        use RamRefused::{Allocation, Commit, Silent};
        let windows = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let log = "----\nC:\\qemu\\qemu-system-x86_64.exe: -object \
                   memory-backend-ram,id=ram,size=32768M,share=on: Cannot set up guest memory \
                   'ram': Failed to CreateFileMapping: Insufficient system resources exist to \
                   complete the requested service.";
        let how = ram_refused(log, Profile::Q35X86_64, windows);
        assert_eq!(how, Some(Commit));
        assert_eq!(retry_after(how, 1), Some(COMMIT_RETRY));
        assert_eq!(retry_after(how, 2), None);
        for how in [None, Some(Silent), Some(Allocation)] {
            assert_eq!(retry_after(how, 1), None, "{how:?}");
        }
    }

    /// doctor names the clock a host keeps time by, and says what it means where that is not the
    /// CPUs' own, as on a computer whose Linux runs on the HPET.
    #[test]
    fn a_host_that_distrusts_its_cpus_clock_is_told_so() {
        assert_eq!(clock_note("tsc"), "tsc");
        assert_eq!(
            clock_note("hpet"),
            "hpet, as Linux doesn't trust this CPU's own clock, the TSC. The usual cause is the \
             PC's firmware, and an update of it (BIOS or UEFI) can mend that. Until then \
             reims-vgpu's drivers in the VM keep macOS's time in step; a macOS release they don't \
             know yet can panic and restart"
        );
    }

    /// The thrashing guard is told of above 0 only, read from its file as the kernel writes it,
    /// and the line that keeps it off is the one scripts/install-ctl.sh shows, for the same file.
    #[test]
    fn the_thrashing_guard_is_told_of_above_0_with_its_fix() {
        let env = crate::testenv::Env::new("min-ttl");
        let file = env.root.join("min_ttl_ms");
        assert_eq!(min_ttl_ms(&file), None);
        std::fs::write(&file, "100\n").unwrap();
        assert_eq!(min_ttl_ms(&file), Some(100));
        std::fs::write(&file, "0\n").unwrap();
        assert_eq!(min_ttl_ms(&file), Some(0));
        assert_eq!(min_ttl_note(0), None);
        let note = min_ttl_note(100).unwrap();
        assert!(note.starts_with("100: "), "{note}");
        assert!(
            note.contains("last 100 ms") && note.contains("QEMU"),
            "{note}"
        );
        let fix = min_ttl_fix(false);
        assert!(fix.contains(&format!("sudo tee {MIN_TTL_FILE}")), "{fix}");
        assert!(fix.contains(MIN_TTL_TMPFILES), "{fix}");
        assert!(min_ttl_fix(true).starts_with("it's 0 now"));
        let script = include_str!("../../../scripts/install-ctl.sh");
        assert!(script.contains(&format!("min_ttl_file={MIN_TTL_FILE}\n")));
        assert!(script.contains(&format!("min_ttl_line='{MIN_TTL_TMPFILES}'\n")));
    }

    /// The udmabuf message names the group that owns the node, says what to do where root alone
    /// may open it or there is none, and says why the group is needed over ssh
    #[test]
    fn the_udmabuf_message_names_the_fix() {
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let m = udmabuf_message(&denied, Some((992, "kvm".into())), false);
        assert!(m.contains("crash at higher resolutions"), "{m}");
        assert!(
            m.contains("sudo usermod -aG kvm $USER) and log in again"),
            "{m}"
        );
        assert!(!m.contains("ssh"), "{m}");
        let m = udmabuf_message(&denied, Some((78, "render".into())), true);
        assert!(m.contains("usermod -aG render"), "{m}");
        assert!(m.contains("Over ssh"), "{m}");
        let m = udmabuf_message(&denied, Some((0, "root".into())), false);
        assert!(
            m.contains("Only root") && m.contains("GROUP=\"kvm\""),
            "{m}"
        );
        // A group that opens more than such devices, or has no name, is not one to join.
        for name in ["kmem", "disk", "wheel", "961"] {
            let m = udmabuf_message(&denied, Some((961, name.into())), false);
            assert!(m.contains(&format!("its group, {name}, is not one")), "{m}");
            assert!(
                m.contains("GROUP=\"kvm\"") && !m.contains(&format!("-aG {name}")),
                "{m}"
            );
            let m = render_node_message(Path::new("/dev/dri/renderD128"), 961, name, false);
            assert!(m.contains(&format!("its group, {name}, is not one")), "{m}");
            assert!(
                m.contains("GROUP=\"render\"") && !m.contains(&format!("-aG {name}")),
                "{m}"
            );
        }
        let script = include_str!("../../../scripts/install-ctl.sh");
        let groups = format!("device_groups='^({})$'\n", DEVICE_GROUPS.join("|"));
        assert!(script.contains(&groups), "{groups}");
        let missing = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert!(udmabuf_message(&missing, None, false).contains("modprobe udmabuf"));
        #[cfg(unix)]
        let no_module = std::io::Error::from_raw_os_error(libc::ENODEV);
        #[cfg(windows)]
        let no_module = std::io::Error::other("no such device");
        let m = udmabuf_message(&no_module, Some((992, "kvm".into())), false);
        assert!(
            m.contains("doesn't open") && m.contains("modprobe udmabuf"),
            "{m}"
        );
    }

    /// An account that may not open its GPU's render node is told the group to join, and by a start
    /// that found no GPU in place of a driver to install; where root alone may open it, how to give
    /// it to a group.
    #[test]
    fn a_closed_render_node_is_told_with_the_group_that_opens_it() {
        let node = Path::new("/dev/dri/renderD128");
        let m = render_node_message(node, 992, "render", false);
        assert_eq!(
            m,
            "you can't open /dev/dri/renderD128, which your GPU's driver needs. Add yourself to \
             the render group that owns it (sudo usermod -aG render $USER) and log in again"
        );
        let said = no_gpu_opened("mac", Some(m));
        assert!(
            said.starts_with(
                "mac can't run on this computer as it is: you can't open /dev/dri/renderD128, "
            ) && !said.contains("Install"),
            "{said}"
        );
        assert!(no_gpu_opened("mac", None).contains(". Install your GPU's own driver"));
        assert!(render_node_message(node, 992, "render", true).contains("Over ssh"));
        let m = render_node_message(node, 0, "root", false);
        assert!(
            m.starts_with("only root can open") && m.contains("GROUP=\"render\""),
            "{m}"
        );
    }

    /// A group's name is read from /etc/group's form by its id
    #[test]
    fn a_group_is_named_by_its_id() {
        let groups = "root:x:0:\nkvm:x:992:anees\nrender:x:989:\n";
        assert_eq!(group_in(groups, 992).as_deref(), Some("kvm"));
        assert_eq!(group_in(groups, 0).as_deref(), Some("root"));
        assert_eq!(group_in(groups, 5), None);
    }

    /// QEMU's invocation for the launch tests: a program, its arguments and what it sets and
    /// removes of the environment.
    fn qemu_invocation() -> Invocation {
        Invocation {
            program: "/opt/qemu/bin/qemu-system-x86_64".into(),
            args: ["-name", "kv-26", "-pidfile", "/vms/kv-26/qemu.pid"]
                .map(String::from)
                .to_vec(),
            env: vec![("REIMS_VGPU_LOG".to_owned(), "info".to_owned())],
            unset: vec!["REIMS_VGPU_WINDOW".to_owned()],
            dirs: vec![],
        }
    }

    /// A command's program, arguments and environment changes, as [`command_of`] reads them.
    type CommandParts = (String, Vec<String>, Vec<(String, Option<String>)>);

    /// The program, arguments and environment changes `inv`'s command runs with.
    fn command_of(inv: &Invocation) -> CommandParts {
        let cmd = inv.command();
        let s = |o: &std::ffi::OsStr| o.to_string_lossy().into_owned();
        let mut envs: Vec<_> = cmd.get_envs().map(|(k, v)| (s(k), v.map(s))).collect();
        envs.sort();
        (s(cmd.get_program()), cmd.get_args().map(s).collect(), envs)
    }

    /// In a scope, the command is `systemd-run --user --scope` with the VM's own unit, then
    /// QEMU's program and arguments as they were, and QEMU's environment changes on it, which
    /// systemd-run's own process carries into QEMU; without one, it is QEMU's command as it was.
    #[test]
    fn a_scope_runs_qemu_through_systemd_run_under_the_vms_unit() {
        let plain = command_of(&qemu_invocation());
        let env = vec![
            ("REIMS_VGPU_LOG".to_owned(), Some("info".to_owned())),
            ("REIMS_VGPU_WINDOW".to_owned(), None),
        ];
        assert_eq!(plain.0, "/opt/qemu/bin/qemu-system-x86_64");
        assert_eq!(plain.2, env);
        let scope = Launch::Scope(scope_unit("kv-26"));
        let (program, args, envs) = command_of(&launched(qemu_invocation(), "kv-26", &scope, 262));
        assert_eq!(program, "systemd-run");
        let mut want: Vec<String> = [
            "--user",
            "--scope",
            "--quiet",
            "--collect",
            "--unit=reims-ctl-kv-26.scope",
            "--description=reims-ctl: kv-26's QEMU",
            "--property=CPUWeight=100",
            &format!(
                "--property=TimeoutStopSec={}",
                crate::os::QUIT_WAIT.as_secs()
            ),
            "--property=ManagedOOMPreference=avoid",
            "--expand-environment=no",
            "--",
            "/opt/qemu/bin/qemu-system-x86_64",
        ]
        .map(String::from)
        .to_vec();
        want.extend(plain.1.iter().cloned());
        assert_eq!(args, want);
        assert_eq!(envs, env);
        for no_scope in [Launch::Plain(None), Launch::Plain(Some("why"))] {
            assert_eq!(
                command_of(&launched(qemu_invocation(), "kv-26", &no_scope, 262)),
                plain
            );
        }
    }

    /// The scope asks systemd-oomd to choose the VM last, of a systemd that knows how.
    #[test]
    fn a_scope_asks_to_be_the_last_ended_for_memory() {
        let scope = Launch::Scope(scope_unit("kv-26"));
        for (systemd, asks) in [(262, true), (248, true), (247, false), (0, false)] {
            let (_, args, _) = command_of(&launched(qemu_invocation(), "kv-26", &scope, systemd));
            let dashes = args.iter().position(|a| a == "--").unwrap();
            let avoid = "--property=ManagedOOMPreference=avoid".to_owned();
            assert_eq!(args[..dashes].contains(&avoid), asks, "systemd {systemd}");
        }
    }

    /// A path holding `$`, as a VM's directory may, reaches QEMU through a scope as written: a
    /// systemd-run of systemd 254 or later, which takes `--expand-environment=` (and from 258
    /// expands a scope's arguments unless told not to), is given `no`, and an older one, which
    /// expands nothing, is given nothing; `reims-ctl command` prints the same path. The version
    /// is the number on the first line of `systemd-run --version`.
    #[test]
    fn a_path_holding_a_dollar_reaches_qemu_through_a_scope_as_written() {
        let mut inv = qemu_invocation();
        let written = ["/vms/${X}/disk.qcow2", "/vms/a$$b/OVMF_VARS.fd", "$X"];
        inv.args.extend(written.map(String::from));
        let mut qemu = vec![inv.program.to_string_lossy().into_owned()];
        qemu.extend(inv.args.iter().cloned());
        let scope = Launch::Scope(scope_unit("kv-26"));
        for (systemd, told) in [(262, true), (258, true), (254, true), (253, false)] {
            let (_, args, _) = command_of(&launched(inv.clone(), "kv-26", &scope, systemd));
            let dashes = args.iter().position(|a| a == "--").unwrap();
            assert_eq!(
                args[..dashes].contains(&"--expand-environment=no".to_owned()),
                told,
                "systemd {systemd}: {args:?}"
            );
            assert_eq!(args[dashes + 1..], qemu, "systemd {systemd}");
        }
        let script = inv.shell_script("the command");
        for w in written {
            assert!(script.contains(&format!("'{w}'")), "{w}: {script}");
        }
        assert_eq!(
            systemd_version("systemd 262 (262.1-1-arch)\n+PAM +AUDIT"),
            262
        );
        assert_eq!(systemd_version("systemd 252 (252.39-1~deb12u1)"), 252);
        assert_eq!(systemd_version("systemd-run 1.0"), 0);
        assert_eq!(systemd_version(""), 0);
    }

    /// Once QEMU runs in its scope, a start logs the `cpu.weight` of QEMU's cgroup, found by the
    /// cgroup v2 path in its `/proc/PID/cgroup`, and warns where that cgroup has none, as where
    /// the user's manager has no CPU controller to give it.
    #[test]
    fn a_start_logs_its_scopes_cpu_weight_and_warns_where_there_is_none() {
        let path = "/user.slice/user-1000.slice/user@1000.service/app.slice/reims-ctl-kv-26.scope";
        let cgroup = format!("0::{path}\n");
        let weight = |p: &str| (p == path).then(|| format!("{SCOPE_CPU_WEIGHT}\n"));
        assert_eq!(
            scope_weight_line(Some(&cgroup), weight),
            "reims-ctl: the scope's CPU weight is 100"
        );
        assert_eq!(
            scope_weight_line(Some(&cgroup), |_| None),
            format!(
                "warning: QEMU's cgroup {path} has no CPU weight: the user's systemd manager has \
                 no CPU controller to give its scope, so QEMU shares the CPU with the user's \
                 other processes by nice alone"
            )
        );
        for unread in [None, Some("1:name=systemd:/user.slice\n")] {
            assert_eq!(
                scope_weight_line(unread, |_| Some("300".to_owned())),
                "reims-ctl: QEMU's cgroup v2 path was not read, so its scope's CPU weight is not \
                 known"
            );
        }
    }

    /// On Linux a start takes a scope of its own where the user's manager answers and outlasts
    /// the VM's start: the caller runs under it, or it lingers. Otherwise QEMU runs as before,
    /// with a warning that says why; elsewhere as before, with none.
    #[test]
    fn a_start_takes_a_scope_where_a_user_manager_keeps_it() {
        let m = |answers, caller_inside, lingers| UserManager {
            answers,
            caller_inside,
            lingers,
            systemd_run: 262,
        };
        let cases = [
            (m(true, true, false), true),
            (m(true, false, true), true),
            (m(true, true, true), true),
            (m(true, false, false), false),
            (m(false, true, true), false),
            (m(false, false, false), false),
        ];
        for (manager, scoped) in cases {
            let launch = launch("kv-26", manager);
            let note = launch_note("kv-26", &launch);
            if !cfg!(target_os = "linux") {
                assert_eq!(launch, Launch::Plain(None), "{manager:?}");
                assert_eq!(note, None);
            } else if scoped {
                assert_eq!(launch, Launch::Scope("reims-ctl-kv-26.scope".to_owned()));
                assert_eq!(note, None);
            } else {
                assert!(matches!(launch, Launch::Plain(Some(_))), "{manager:?}");
                let note = note.unwrap();
                assert!(
                    note.starts_with(
                        "kv-26's QEMU runs in the cgroup of the process that started it, not in a \
                         systemd user scope of its own ("
                    ),
                    "{note}"
                );
                let why = if manager.answers {
                    "this login runs outside the user's systemd manager"
                } else {
                    "no systemd user manager answers"
                };
                assert!(note.contains(why), "{note}");
            }
        }
    }

    /// A start right after a VM's QEMU ended finds its scope still active: QEMU removes its pid
    /// file as it begins to exit, and the scope ends a moment after its last process (a start 0 s
    /// after a guest shut down was refused so). It waits for the scope to end, for as long as a
    /// stop waits for QEMU's end after `quit`, and refuses as before where the scope still runs
    /// then, or where a QEMU of the VM runs again meanwhile.
    #[test]
    fn a_start_waits_for_the_scope_of_a_qemu_that_just_ended() {
        use crate::os::{QEMU_EXIT_MEASURED, covers_qemu_exit};
        assert!(covers_qemu_exit(SCOPE_END_WAIT, QEMU_EXIT_MEASURED));
        let unit = scope_unit("kv-26");
        // A scope active for its first `n` looks.
        let looks = &std::cell::Cell::new(0);
        let active_for = |n| {
            looks.set(0);
            move || {
                looks.set(looks.get() + 1);
                looks.get() <= n
            }
        };
        scope_ended("kv-26", &unit, SCOPE_END_WAIT, active_for(2), || None).unwrap();
        assert_eq!(looks.get(), 3, "it ends at the third look");
        scope_ended("kv-26", &unit, SCOPE_END_WAIT, active_for(0), || None).unwrap();
        assert_eq!(looks.get(), 1, "a scope that has ended is not waited for");
        // A scope that still runs at the wait's end: the refusal.
        let wait = Duration::from_millis(300);
        let t = Instant::now();
        let e = scope_ended("kv-26", &unit, wait, || true, || None).unwrap_err();
        assert!(t.elapsed() >= wait, "{:?}", t.elapsed());
        assert_eq!(
            format!("{e:#}"),
            "kv-26's QEMU still runs in its systemd user scope reims-ctl-kv-26.scope, though its \
             pid file names no running QEMU: systemctl --user stop reims-ctl-kv-26.scope ends it"
        );
        // A QEMU of the VM that runs again meanwhile, from a start racing this one.
        let e = scope_ended("kv-26", &unit, SCOPE_END_WAIT, || true, || Some(4242)).unwrap_err();
        assert_eq!(format!("{e:#}"), "kv-26 already runs (pid 4242)");
    }

    /// The shell script of a QEMU that writes its pid to the file `$0` and runs while that file is
    /// there, so for as long as the test's directory, however slow the host is.
    #[cfg(unix)]
    const RUNS_WITH_ITS_PID_FILE: &str =
        "echo $$ > \"$0\"; while [ -e \"$0\" ]; do sleep 0.1; done";

    /// A start whose QEMU exits before it writes its pid file, as QEMU does where it cannot set
    /// up a host port to forward, says so once QEMU's process has ended, run detached as a start
    /// runs it, not 10 s in (a start so refused waited 10-11 s): here the wait for a process that
    /// can't be watched never runs out, so only the process's end can make it say so. One whose
    /// pid file names another running QEMU says which, though that one answers; and one whose own
    /// QEMU answers runs.
    #[test]
    fn a_start_whose_qemu_exits_before_its_pid_file_says_so_once_it_ends() {
        let env = crate::testenv::Env::new("came-up");
        let pidfile = env.root.join("qemu.pid");
        // A stand-in QEMU that runs while this file is there and writes no pid file.
        let runs = env.root.join("runs");
        std::fs::write(&runs, "").unwrap();
        #[cfg(unix)]
        let stand_in = {
            let mut c = std::process::Command::new("sh");
            c.args(["-c", "while [ -e \"$0\" ]; do sleep 0.1; done"]);
            c.arg(&runs);
            c
        };
        #[cfg(windows)]
        let stand_in = {
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "runtime::tests::fake_qemu", "--nocapture"]);
            c.env("REIMS_CTL_TEST_QEMU_WHILE", &runs);
            c
        };
        let log = std::fs::File::create(env.root.join("qemu.log")).unwrap();
        let detached = crate::os::spawn_detached(stand_in, log).unwrap();
        // It is told to end at the start's third look, so the first two find it running.
        let looks = std::cell::Cell::new(0);
        let look = || {
            looks.set(looks.get() + 1);
            if looks.get() == 3 {
                assert!(!detached.ended(), "it runs");
                std::fs::remove_file(&runs).unwrap();
            }
            pid_at(&pidfile)
        };
        let came = came_up(&look, &|| false, &detached, Duration::MAX);
        assert_eq!(came, CameUp::Exited);
        assert!(looks.get() > 3, "said at look {}", looks.get());
        assert!(detached.ended());
        let mut running = test_qemu(&pidfile);
        let came = came_up(&|| pid_at(&pidfile), &|| true, &detached, PID_FILE_WAIT);
        let _ = running.kill();
        let _ = running.wait();
        assert_eq!(came, CameUp::Another(running.id() as i32));
        #[cfg(unix)]
        {
            let mut own = std::process::Command::new("sh");
            own.args(["-c", RUNS_WITH_ITS_PID_FILE]);
            own.arg(&pidfile);
            let log = std::fs::File::create(env.root.join("qemu.log")).unwrap();
            let detached = crate::os::spawn_detached(own, log).unwrap();
            let came = came_up(&|| pid_at(&pidfile), &|| true, &detached, PID_FILE_WAIT);
            assert!(matches!(came, CameUp::Running(_)), "{came:?}");
        }
    }

    /// A start waits for a QEMU that takes long to load, its process alive with no pid file
    /// written: here 1 s, past the wait for one that can't be watched, which is what a start took
    /// for its end.
    #[cfg(unix)]
    #[test]
    fn a_start_waits_for_a_qemu_that_is_slow_to_load() {
        let env = crate::testenv::Env::new("came-up-slow");
        let pidfile = env.root.join("qemu.pid");
        let mut slow = std::process::Command::new("sh");
        slow.args(["-c", &format!("sleep 1; {RUNS_WITH_ITS_PID_FILE}")]);
        slow.arg(&pidfile);
        let log = std::fs::File::create(env.root.join("qemu.log")).unwrap();
        let detached = crate::os::spawn_detached(slow, log).unwrap();
        assert!(detached.watched());
        let answers = || true;
        let came = came_up(&|| pid_at(&pidfile), &answers, &detached, Duration::ZERO);
        assert!(matches!(came, CameUp::Running(_)), "{came:?}");
    }

    /// What [`test_qemu`] runs as a QEMU on Windows: this test binary, which writes its pid to
    /// the file `REIMS_CTL_TEST_QEMU_PIDFILE` names and runs until its input ends, or writes none
    /// and runs while the file `REIMS_CTL_TEST_QEMU_WHILE` names is there; in a run of the tests,
    /// nothing.
    #[cfg(windows)]
    #[test]
    fn fake_qemu() {
        if let Some(runs) = std::env::var_os("REIMS_CTL_TEST_QEMU_WHILE") {
            while Path::new(&runs).exists() {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        if let Some(pidfile) = std::env::var_os("REIMS_CTL_TEST_QEMU_PIDFILE") {
            std::fs::write(pidfile, format!("{}\n", std::process::id())).unwrap();
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        }
    }

    /// A pid file names a running QEMU only while its process runs, its command line names the
    /// file and, on Windows, its program is a QEMU's: not once it ends, nor where another file
    /// names its pid, nor, on Windows, for a process of another program.
    #[test]
    fn a_pid_file_names_a_qemu_only_while_it_runs() {
        let env = crate::testenv::Env::new("pidfile");
        let pidfile = env.root.join("qemu.pid");
        let mut qemu = test_qemu(&pidfile);
        let id = qemu.id() as i32;
        assert_eq!(pid_at(&pidfile), Some(id));
        // As Windows' QEMU leaves it where the one before it had a pid two digits longer.
        std::fs::write(&pidfile, format!("{id}\n2\n")).unwrap();
        assert_eq!(
            pid_at(&pidfile),
            Some(id),
            "an earlier pid's digits are after it"
        );
        let other = env.root.join("other.pid");
        std::fs::write(&other, format!("{id}\n")).unwrap();
        assert_eq!(pid_at(&other), None, "its command line names another file");
        let _ = qemu.kill();
        let _ = qemu.wait();
        assert_eq!(pid_at(&pidfile), None, "it ended");
        // A process of another program whose command line names the file is no QEMU, where
        // Windows reads its program's name (os::may_be_qemu): this test binary as itself.
        #[cfg(windows)]
        {
            let mut other = run_fake_qemu(&std::env::current_exe().unwrap(), &pidfile);
            let seen = pid_at(&pidfile);
            let _ = other.kill();
            let _ = other.wait();
            assert_eq!(seen, None);
        }
    }

    /// A VM does not start on a disk another VM, using it in place too, runs on.
    #[test]
    fn a_vm_does_not_start_on_a_disk_another_runs_on() {
        let env = crate::testenv::Env::new("start-shared");
        let disk = env.root.join("disk.img");
        std::fs::write(&disk, "").unwrap();
        let mut reg = crate::vm::Registry::default();
        let mut vms = Vec::new();
        for name in ["a", "b"] {
            let dir = env.root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            let config = format!(
                r#"
                name = "{name}"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "{}"
                [q35]
                opencore = "opencore.qcow2"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#,
                crate::testenv::toml_path(&disk)
            );
            std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
            reg.add(name, &dir).unwrap();
            vms.push(Vm::load(&dir).unwrap());
        }
        reg.save().unwrap();
        // a runs.
        let mut qemu = test_qemu(&vms[0].pidfile());
        let r = start(
            &vms[1],
            Host::current(),
            false,
            &StartExtras::default(),
            &mut |_| {},
        );
        let _ = qemu.kill();
        let _ = qemu.wait();
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.starts_with("a is running on b's disk"), "{e}");
    }

    /// A start whose VM is stopped before its QEMU runs ends there, whatever else it would have
    /// said of the VM, and leaves the VM free.
    #[test]
    fn a_start_called_off_runs_no_qemu() {
        let env = crate::testenv::Env::new("called-off");
        let vm = two_on_one_disk(&env).remove(0);
        let extras = StartExtras::default();
        extras.called_off.store(true, Ordering::SeqCst);
        let e = start(&vm, Host::current(), false, &extras, &mut |_| {}).unwrap_err();
        assert!(e.is::<CalledOff>(), "{e:#}");
        assert!(!vm.qemu_log().exists());
        drop(hold_to_start(&vm, &mut |_| {}).unwrap());
    }

    /// A start whose VM is stopped as its QEMU comes up powers that QEMU off. On macOS alone, as a
    /// start on Linux can run QEMU in a scope of the user's own systemd.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_start_called_off_as_qemu_comes_up_powers_it_off() {
        let env = crate::testenv::Env::new("called-off-late");
        let vm = two_on_one_disk(&env).remove(0);
        let host = Host::current();
        let inv = Invocation {
            program: "/bin/sh".into(),
            args: vec![
                "-c".into(),
                "echo $$ > \"$0\"; sleep 30; :".into(),
                vm.pidfile().to_string_lossy().into_owned(),
            ],
            env: vec![],
            unset: vec![],
            dirs: vec![],
        };
        let extras = StartExtras::default();
        let (off, of) = (extras.called_off.clone(), vm.clone());
        let stops = std::thread::spawn(move || {
            assert!(until(Duration::from_secs(20), || pid(&of).is_some()));
            off.store(true, Ordering::SeqCst);
            // It answers QMP from here on.
            let p = pid(&of).unwrap();
            crate::testenv::fake_qmp(&of.qmp_socket(), move |asked| {
                if asked["execute"] == "quit" {
                    // SAFETY: the process this test started.
                    unsafe { libc::kill(p, libc::SIGKILL) };
                }
                json!({ "return": {} })
            })
        });
        let ctx = crate::qemu::tests::ctx(host);
        let boot = Runs::Boot { left_copy: false };
        let e = run_qemu(&vm, host, &ctx, &inv, boot, &extras, &mut |_| {}).unwrap_err();
        let asked = stops.join().unwrap();
        assert!(e.is::<CalledOff>(), "{e:#}");
        assert_eq!(pid(&vm), None);
        assert!(asked.lock().unwrap().contains(&"quit".to_string()));
    }

    /// A VM suspended on a QEMU that a script started comes back by the script, or, where that ends
    /// without a QEMU, adds an argument the QEMU has already or runs another QEMU, by the QEMU itself,
    /// which notes no script: a line says so, what the script started has ended, and the state is
    /// still there to load
    #[cfg(target_os = "linux")]
    #[test]
    fn a_way_back_runs_qemu_itself_where_its_script_does_not() {
        let env = crate::testenv::Env::new("back-by-script");
        let started = env.root.join("started");
        let beside = format!("sleep 1000 & echo $! > {}\n", crate::testenv::sh(&started));
        let exec = "exec \"${0%/*}/qemu\" \"$@\"";
        let other = crate::suspend::tests::sh_as_qemu(&env.root);
        for (at, (script, by_script)) in [
            (exec.to_owned(), true),
            (format!("{beside}exit 1"), false),
            (format!("{beside}{exec} -added"), false),
            (format!("exec {} \"$@\"", crate::testenv::sh(&other)), false),
        ]
        .into_iter()
        .enumerate()
        {
            let mut vm = two_on_one_disk(&env).remove(0);
            // Each with a socket of its own: the last one's fake still listens on its.
            let dir = env.root.join(format!("vm-{at}"));
            std::fs::rename(&vm.dir, &dir).unwrap();
            vm.dir = dir;
            vm.config.name = format!("by-script-{at}-{}", std::process::id());
            let pidfile = vm.pidfile();
            let ran = ["-c", RUNS_WITH_ITS_PID_FILE, pidfile.to_str().unwrap()];
            crate::suspend::tests::leave_started_by(&vm, &script, &ran.map(String::from));
            let saved = crate::suspend::open(&vm).unwrap();
            let host = Host::current();
            let inv = Invocation {
                program: saved.script().unwrap(),
                args: saved.args(),
                env: vec![],
                unset: vec![],
                dirs: vec![],
            };
            let of = vm.clone();
            let answers = std::thread::spawn(move || {
                assert!(until(Duration::from_secs(20), || pid(&of).is_some()));
                let sock = of.qmp_socket();
                crate::testenv::fake_qmp(&sock, move |asked| {
                    if asked["execute"] == "quit" {
                        // SAFETY: the process this test started.
                        unsafe { libc::kill(pid(&of).unwrap(), libc::SIGKILL) };
                    }
                    json!({ "return": {} })
                })
            });
            let ctx = crate::qemu::tests::ctx(host);
            let (mut said, none) = (Vec::new(), StartExtras::default());
            let mut tell = |line: &str| said.push(line.to_owned());
            let back = Runs::Back(&saved);
            let ran = run_qemu(&vm, host, &ctx, &inv, back, &none, &mut tell);
            let (p, ..) = ran.unwrap();
            answers.join().unwrap();
            let (as_saved, noted) = (saved.runs(p), crate::suspend::tests::noted_script(p));
            std::fs::remove_file(&pidfile).unwrap();
            assert!(as_saved, "{script}");
            assert_eq!(noted.as_deref(), by_script.then_some("start"), "{script}");
            let fell_back = said.iter().any(|l| l.ends_with("once more without it"));
            assert_eq!(fell_back, !by_script, "{said:?}");
            assert!(crate::suspend::saved(&vm));
            if let Ok(left) = std::fs::read_to_string(&started) {
                let left: i32 = left.trim().parse().unwrap();
                assert!(until(Duration::from_secs(20), || !alive(left)), "{script}");
                std::fs::remove_file(&started).unwrap();
            }
            assert!(script_failed(&saved, &CameUp::NotStarted));
        }
    }

    /// A suspended VM comes back on the engine it ran on, whatever a boot would take now: one of
    /// TCG's on TCG. Where that can't run, the start ends with its reason, and the state stays.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_state_whose_engine_cannot_run_stays() {
        let env = crate::testenv::Env::new("back-on-engine");
        let vm = two_on_one_disk(&env).remove(0);
        let left = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            crate::suspend::tests::leave_started_by(&vm, "exec \"${0%/*}/qemu\" \"$@\"", &args);
            crate::suspend::open(&vm).unwrap()
        };
        let tcg = ["-accel", "tcg,thread=multi", "-cpu", "max"];
        assert_eq!(left(&tcg).args()[..2], tcg[..2]);

        let refusal = "echo 'qemu: -accel rootstock: there is no /dev/kvm' >&2; exit 1";
        let saved = left(&["-c", refusal]);
        let inv = Invocation {
            program: saved.program(),
            args: saved.args(),
            env: vec![],
            unset: vec![],
            dirs: vec![],
        };
        let host = Host::current();
        let ctx = crate::qemu::tests::ctx(host);
        let (back, none) = (Runs::Back(&saved), StartExtras::default());
        let e = run_qemu(&vm, host, &ctx, &inv, back, &none, &mut |_| {}).unwrap_err();
        let said = crate::suspend::kept(&vm, &e);
        assert!(said.contains("there is no /dev/kvm"), "{said}");
        assert!(said.contains("--discard-suspended"), "{said}");
        assert!(crate::suspend::saved(&vm));
    }

    /// VMs a and b in the list of VMs, both on one disk and one OpenCore image, each used in
    /// place, as loaded.
    fn two_on_one_disk(env: &crate::testenv::Env) -> Vec<Vm> {
        let (disk, image) = (env.root.join("disk.img"), env.root.join("opencore.qcow2"));
        std::fs::write(&disk, "").unwrap();
        std::fs::write(&image, "").unwrap();
        let mut reg = crate::vm::Registry::default();
        let mut vms = Vec::new();
        for name in ["a", "b"] {
            let dir = env.root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            let config = format!(
                r#"
                name = "{name}"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "{}"
                [q35]
                opencore = "{}"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#,
                crate::testenv::toml_path(&disk),
                crate::testenv::toml_path(&image)
            );
            std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
            reg.add(name, &dir).unwrap();
            vms.push(Vm::load(&dir).unwrap());
        }
        reg.save().unwrap();
        vms
    }

    /// A VM does not start while another is suspended on its disk, its OpenCore image or its
    /// firmware's variables alone, and nothing of it is changed first; once that one's state is
    /// given up, none holds it back.
    #[test]
    fn a_vm_does_not_start_on_what_another_is_suspended_on() {
        let env = crate::testenv::Env::new("guards-suspended");
        let mut vms = two_on_one_disk(&env);
        assert!(refuse_shared_files(&vms[1]).is_ok());
        std::fs::create_dir(vms[0].dir.join("suspended")).unwrap();
        let e = format!("{:#}", refuse_shared_files(&vms[1]).unwrap_err());
        assert!(e.starts_with("a is suspended on b's disk"), "{e}");
        vms[1].config.disk = "its-own.img".into();
        let e = format!("{:#}", refuse_shared_files(&vms[1]).unwrap_err());
        assert!(e.starts_with("a is suspended on b's OpenCore image"), "{e}");
        assert!(e.contains("reims-ctl start a --discard-suspended"), "{e}");
        let vars = vms[0].dir.join("OVMF_VARS.fd");
        let q = vms[1].config.q35.as_mut().unwrap();
        q.opencore = "its-own.qcow2".into();
        q.firmware_vars = vars;
        let e = format!("{:#}", refuse_shared_files(&vms[1]).unwrap_err());
        assert!(
            e.starts_with("a is suspended on b's firmware's variables"),
            "{e}"
        );
        let mut said = Vec::new();
        let warned = prepare(&mut vms[1], &mut |s| said.push(s.to_string()));
        assert!(said.is_empty() && warned.is_empty(), "{said:?} {warned:?}");
        assert!(crate::suspend::discard(&vms[0]).unwrap());
        assert!(refuse_shared_files(&vms[1]).is_ok());
    }

    /// The guards against two VMs on one disk or one OpenCore image refuse where the list of
    /// VMs can't be read, naming its error, since it may name a VM that runs there; a list that
    /// isn't there names none.
    #[test]
    fn the_in_use_guards_refuse_where_the_list_of_vms_can_t_be_read() {
        let env = crate::testenv::Env::new("guards-unread-list");
        let vms = two_on_one_disk(&env);
        let list = crate::paths::registry_file();
        std::fs::write(&list, b"[[vm]\n").unwrap();
        for (r, what) in [
            (running_on_disk(&vms[1]), "disk"),
            (running_on_image(&vms[1]), "OpenCore image"),
        ] {
            let e = format!("{:#}", r.unwrap_err());
            let said = format!(
                "can't tell whether another VM runs on b's {what}: the list of VMs can't be read \
                 (parse {}",
                list.display()
            );
            assert!(e.starts_with(&said), "{e}");
        }
        std::fs::remove_file(&list).unwrap();
        assert_eq!(running_on_disk(&vms[1]).unwrap(), None);
        assert_eq!(running_on_image(&vms[1]).unwrap(), None);
    }

    /// A VM whose settings don't read holds the guards against two VMs on one disk or one
    /// OpenCore image back while its pid file names a running QEMU, as its disk and image can't
    /// be known; stopped, it holds nothing back.
    #[test]
    fn a_vm_whose_settings_don_t_read_holds_the_guards_back_only_while_it_runs() {
        let env = crate::testenv::Env::new("guards-unread-vm");
        let vms = two_on_one_disk(&env);
        std::fs::write(vms[0].dir.join(crate::vm::CONFIG_FILE), b"name = \n").unwrap();
        assert_eq!(running_on_disk(&vms[1]).unwrap(), None);
        assert_eq!(running_on_image(&vms[1]).unwrap(), None);
        let mut qemu = test_qemu(&vms[0].pidfile());
        let found = [
            (running_on_disk(&vms[1]), "disk"),
            (running_on_image(&vms[1]), "OpenCore image"),
        ];
        let _ = qemu.kill();
        let _ = qemu.wait();
        for (r, what) in found {
            let e = format!("{:#}", r.unwrap_err());
            let said = format!(
                "can't tell whether another VM runs on b's {what}: a runs (pid {}), and its \
                 settings can't be read (",
                qemu.id()
            );
            assert!(e.starts_with(&said), "{e}");
        }
    }

    /// A suspended VM whose settings don't read holds back what would change the files its record
    /// names, and no other VM: the refusal names its vm.toml and the ways on that work then, which
    /// `--discard-suspended`, a start, is not. Mended, or taken off the list, it holds back as any
    /// suspended VM, or nothing.
    #[test]
    fn a_suspended_vm_whose_settings_don_t_read_holds_back_only_its_files() {
        let env = crate::testenv::Env::new("guards-unread-suspended");
        let mut vms = two_on_one_disk(&env);
        crate::suspend::suspended_on(&vms[0].dir, &vms[0].files());
        let settings = vms[0].dir.join(crate::vm::CONFIG_FILE);
        let good = std::fs::read(&settings).unwrap();
        std::fs::write(&settings, b"name = \n").unwrap();
        for (r, what) in [
            (refuse_shared_files(&vms[1]), "disk"),
            (refuse_suspended_image(&vms[1]), "OpenCore image"),
        ] {
            let e = format!("{:#}", r.unwrap_err());
            assert!(
                e.starts_with(&format!("a is suspended on b's {what}")),
                "{e}"
            );
            assert!(e.contains(&settings.display().to_string()), "{e}");
            assert!(e.contains("reims-ctl delete a --keep-files"), "{e}");
            assert!(
                !e.contains("--discard-suspended") && !e.contains('\n'),
                "{e}"
            );
        }
        // Mended, its state can be given up by a start.
        std::fs::write(&settings, good).unwrap();
        let e = format!("{:#}", refuse_shared_files(&vms[1]).unwrap_err());
        assert!(e.contains("reims-ctl start a --discard-suspended"), "{e}");
        std::fs::write(&settings, b"name = \n").unwrap();
        // A VM on none of its files is not held back.
        let shared = vms[1].clone();
        vms[1].config.disk = "its-own.img".into();
        vms[1].config.q35.as_mut().unwrap().opencore = "its-own.qcow2".into();
        assert!(refuse_shared_files(&vms[1]).is_ok());
        // With no record to read either, which files it needs can't be told.
        std::fs::write(vms[0].dir.join("suspended/suspended.toml"), b"version = \n").unwrap();
        let e = format!("{:#}", refuse_shared_files(&vms[1]).unwrap_err());
        assert!(
            e.starts_with("can't tell whether another VM is suspended on b's disk: a is suspended"),
            "{e}"
        );
        assert!(e.contains("reims-ctl delete a --keep-files"), "{e}");
        // The way on it names.
        crate::cli::delete_vm("a", true).unwrap();
        assert!(refuse_shared_files(&shared).is_ok());
        assert!(vms[0].dir.join("suspended").is_dir());
    }

    /// A stopped VM's state says why it stopped, as the last run in its QEMU log tells: the
    /// cause of the ask to shut it down QEMU traced, by name, with QEMU's line of a signal;
    /// reims-vgpu's fatal line over any; where the run asked for the trace and has none, that
    /// QEMU ended without a shutdown, killed or crashed. A run of an earlier reims-ctl, which
    /// asked for no trace, says nothing but a signal, and an earlier run's cause is not the
    /// last's.
    #[test]
    fn a_stopped_vms_state_says_why_it_stopped() {
        let run = |trace: &str, lines: &str| {
            format!(
                "reims-ctl 0.1.0 started t at 2026-12-02 11:00:00 -0800\n#!/bin/sh\n\
                 exec qemu-system-x86_64 \\\n  -name t{trace} \\\n  -pidfile /vms/t/qemu.pid\n\
                 ----\n{lines}"
            )
        };
        let traced = " \\\n  -trace qemu_system_shutdown_request";
        let why = |lines: &str| stop_reason(&run(traced, lines));
        let cause = |n: u32| why(&format!("qemu_system_shutdown_request reason={n}\n"));
        assert_eq!(cause(6).as_deref(), Some("its guest shut down"));
        assert_eq!(cause(5).as_deref(), Some("its window was closed"));
        assert_eq!(
            cause(2).as_deref(),
            Some("QEMU was told to quit (reims-ctl stop's power off, or another QMP client)")
        );
        assert_eq!(cause(8).as_deref(), Some("its guest panicked"));
        assert_eq!(
            cause(1).as_deref(),
            Some("QEMU ended it on an error of the host's")
        );
        assert_eq!(
            cause(7).as_deref(),
            Some("QEMU shut it down (shutdown cause 7)")
        );
        let signal = "2026-12-02T19:00:01.000000Z qemu-system-x86_64: terminating on signal 15 \
                      from pid 7 (kill)\n";
        let signalled = "QEMU ended on a signal (terminating on signal 15 from pid 7 (kill))";
        assert_eq!(
            why(&format!("qemu_system_shutdown_request reason=4\n{signal}")).as_deref(),
            Some(signalled)
        );
        // systemd's own, the user's manager and the computer's.
        for sender in ["1234 (/usr/lib/systemd/systemd)", "1 (/sbin/init)"] {
            let signal = format!("qemu-system-x86_64: terminating on signal 15 from pid {sender}");
            assert_eq!(
                why(&format!(
                    "qemu_system_shutdown_request reason=4\n{signal}\n"
                ))
                .as_deref(),
                Some("this computer shut down, or its user logged out, which cut the VM's power")
            );
        }
        assert_eq!(cause(4).as_deref(), Some("QEMU ended on a signal"));
        let killed =
            "QEMU ended without shutting it down, as it does when killed or when it crashes";
        assert_eq!(why("").as_deref(), Some(killed));
        assert_eq!(
            why("reims-vgpu: fatal: display.pipeline.no_library\n").as_deref(),
            Some("reims-vgpu: fatal: display.pipeline.no_library")
        );
        // The last fault in the log is named, and not one of a run that QEMU ended itself.
        let panic = "reims-vgpu: panic: panicked at x.rs:1:2: a bug\n";
        let fault = "reims-vgpu: exception 0xc0000005 at d.dll+0x10 (a read of 0x0)\n";
        assert_eq!(
            why(&format!("{panic}{fault}more\n")).unwrap(),
            format!("{killed}; its log's last fault: {}", fault.trim_end())
        );
        assert_eq!(
            why(&format!("{panic}qemu_system_shutdown_request reason=6\n")).as_deref(),
            Some("its guest shut down")
        );
        // A start tried again: the last run's.
        let twice = format!(
            "{}{}",
            run(traced, "qemu_system_shutdown_request reason=6\n"),
            run(traced, "")
        );
        assert_eq!(stop_reason(&twice).as_deref(), Some(killed));
        // Between a start's two tries: the start goes on, with no word of a crash.
        for line in [
            "the graphics library found no GPU it can use: starting it once more with",
            "Windows did not give the VM its RAM: starting it once more in 10 s",
        ] {
            assert_eq!(why(&format!("an error\nreims-ctl: {line}\n")), None);
        }
        // Whether QEMU exited, writing the library's counts at its exit.
        let exited = |lines: &str| stopped(&run(traced, lines)).map(|s| s.exited());
        assert_eq!(
            exited("qemu_system_shutdown_request reason=5\n"),
            Some(true)
        );
        assert_eq!(exited(signal), Some(true));
        assert_eq!(exited(""), Some(false));
        assert_eq!(
            exited("reims-vgpu: fatal: display.pipeline.no_library\n"),
            Some(false)
        );
        // Killed for memory, as the user's journal alone knows.
        let oom = [
            r#"{"MESSAGE_ID":"fe6faa94e7774663a0da52717891d8ef","_BOOT_ID":"e037048bc992444b"}"#,
            r#"{"_BOOT_ID":"e037048bc992444b","MESSAGE_ID":"d989611b15e44c9dbf31e3c81256e4ed"}"#,
        ];
        let other = r#"{"MESSAGE_ID":"39f53479d3a045ac8e11786248231fbf"}"#;
        let said = |lines: &str, journal: &str| {
            let journal = journal.to_owned();
            ended_by(&run(traced, lines), &|| Some(journal.clone())).unwrap()
        };
        for line in oom {
            let end = said("", &format!("{line}\n{other}\n"));
            assert_eq!(end.end, End::OutOfMemory, "{line}");
            assert_eq!(
                format!("{}. {}", end.why, end.next("kv-26").unwrap()),
                "this computer ran short of memory, and the system ended the VM. Close programs, or \
                 give it less with reims-ctl set kv-26 --memory SIZE, and start it again"
            );
            assert_eq!(
                end.listed("kv-26").unwrap(),
                format!(
                    "kv-26 is stopped: {}. {}",
                    end.why,
                    end.next("kv-26").unwrap()
                )
            );
            // A cause in the log stands.
            assert_eq!(said(signal, line).end, End::Exited);
            let fatal = "reims-vgpu: fatal: display.pipeline.no_library\n";
            assert_eq!(said(fatal, line).end, End::Fault);
        }
        assert_eq!(said("", other).why, killed);
        assert_eq!(said("", other).listed("kv-26"), None);
        assert!(said("", "").next("kv-26").unwrap().contains("report kv-26"));
        assert_eq!(ended_by(&run(traced, ""), &|| None).unwrap().why, killed);
        // A run of an earlier reims-ctl, and no run.
        assert_eq!(stop_reason(&run("", "")), None);
        assert_eq!(stop_reason(&run("", signal)).as_deref(), Some(signalled));
        assert_eq!(stop_reason(""), None);
    }

    /// The user's own systemd manager, on this host: a VM's scope asks systemd-oomd to choose it
    /// last, and the end of a VM whose scope a process was killed in for memory says so, from the
    /// journal. The memory is the scope's own limit, so nothing else on the host is touched.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "needs the user's systemd manager, with its journal, and python3"]
    fn a_vm_ended_for_memory_says_so_from_the_users_journal() {
        let manager = UserManager::current();
        assert!(manager.answers, "no systemd manager of this user's answers");
        let f = FakeQemu::new("oom-scope", "running", false);
        let unit = scope_unit(f.vm.name());
        std::fs::create_dir_all(f.vm.logs_dir()).unwrap();
        let log = "exec qemu \\\n  -trace qemu_system_shutdown_request\n----\n";
        std::fs::write(f.vm.qemu_log(), log).unwrap();
        let scoped = |script: &str, limits: &[&str]| {
            let mut inv = qemu_invocation();
            inv.program = "python3".into();
            inv.args = vec!["-c".to_owned(), script.to_owned()];
            let scope = Launch::Scope(unit.clone());
            let mut run = launched(inv, f.vm.name(), &scope, manager.systemd_run);
            let at = run.args.iter().position(|a| a == "--").unwrap();
            let limits = limits.iter().map(|l| format!("--property={l}"));
            run.args.splice(at..at, limits);
            run.command()
        };
        let mut quiet = scoped("import time; time.sleep(3)", &[]).spawn().unwrap();
        std::thread::sleep(Duration::from_secs(1));
        let show = std::process::Command::new("systemctl")
            .args([
                "--user",
                "show",
                "--value",
                "--property=ManagedOOMPreference",
            ])
            .arg(&unit)
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&show.stdout).trim(), "avoid");
        assert!(quiet.wait().unwrap().success());
        let told = |vm: &Vm| ended(vm, log).unwrap();
        assert_eq!(told(&f.vm).end, End::Untold, "it ended by itself");
        scope_ended(
            f.vm.name(),
            &unit,
            SCOPE_END_WAIT,
            || unit_active(&unit),
            || None,
        )
        .unwrap();
        let takes = "b = b'x' * (1 << 28); import time; time.sleep(20)";
        let limits = ["MemoryMax=64M", "MemorySwapMax=0"];
        assert!(!scoped(takes, &limits).status().unwrap().success());
        let asked = Instant::now();
        while told(&f.vm).end != End::OutOfMemory {
            let journal = scope_journal(&f.vm);
            assert!(asked.elapsed() < Duration::from_secs(20), "{journal:?}");
            std::thread::sleep(Duration::from_millis(200));
        }
        println!("{}", state_line(&f.vm, None, None));
    }

    /// A VM that crashed says so after a long run too, whose log's head, with the run's command, is
    /// far from its end, and what to do then.
    #[test]
    fn a_crash_after_a_long_run_is_told() {
        let f = FakeQemu::new("long-run", "running", false);
        std::fs::create_dir_all(f.vm.logs_dir()).unwrap();
        let counts = "reims-vgpu: degradation counts: x 1\n";
        let write = |counts_of: usize, end: &str| {
            let head = "reims-ctl 0.1.0 started t at now\nexec qemu \\\n  \
                        -trace qemu_system_shutdown_request\n----\n";
            let log = format!("{head}{}{end}", counts.repeat(counts_of / counts.len()));
            std::fs::write(f.vm.qemu_log(), &log).unwrap();
            log
        };
        let killed =
            "QEMU ended without shutting it down, as it does when killed or when it crashes";
        for kib in [0, 60, 100, 128, 200, 1000] {
            write(kib << 10, "");
            assert_eq!(stopped_why(&f.vm).as_deref(), Some(killed), "{kib} KiB");
        }
        assert_eq!(
            state_line(&f.vm, None, None),
            format!(
                "stopped: {killed}. Start it again; if it happens again, reims-ctl report {} zips \
                 what a bug report needs",
                f.vm.name()
            )
        );
        write(200 << 10, "qemu_system_shutdown_request reason=6\n");
        assert_eq!(
            state_line(&f.vm, None, None),
            "stopped: its guest shut down"
        );
        // Nothing of a log of up to 128 KiB is left out or cut.
        let log = write(100 << 10, "the end");
        assert_eq!(run_log(&f.vm.qemu_log()), log);
    }

    /// A start leaves the pid file and the QMP socket where they are, a running QEMU's among
    /// them: QEMU's lock on its pid file is what ends a second QEMU of the VM, from a start
    /// racing this one, before it opens the disks the first one writes.
    ///
    /// Its VMs are in a directory short enough for each one's own socket on Linux and macOS,
    /// whatever `$TMPDIR` is ([`crate::testenv::SocketDir`]), so it writes nothing in the runtime
    /// directory there.
    #[test]
    fn a_start_leaves_the_pid_file_and_socket_to_qemu() {
        let dir = crate::testenv::SocketDir::new("prepare");
        let d = dir.0.clone();
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
        "#;
        let vm = Vm {
            dir: d.clone(),
            config: toml::from_str(config).unwrap(),
        };
        let sock = vm.qmp_socket();
        std::fs::create_dir_all(sock.parent().unwrap()).unwrap();
        std::fs::write(&sock, "").unwrap();
        std::fs::write(vm.pidfile(), "1234\n").unwrap();
        // Another VM's socket in the same directory, as the runtime directory holds every VM's
        // on Windows, and same-named VMs' in two lists of VMs: a start leaves it too.
        let other = Vm {
            dir: d.join("other"),
            config: vm.config.clone(),
        };
        let theirs = other.qmp_socket_made();
        assert_ne!(theirs, sock);
        std::fs::create_dir_all(theirs.parent().unwrap()).unwrap();
        std::fs::write(&theirs, "").unwrap();
        assert_eq!(prepare_run(&vm).unwrap(), sock);
        assert_eq!(std::fs::read_to_string(vm.pidfile()).unwrap(), "1234\n");
        assert!(sock.exists());
        assert!(theirs.exists());
        assert!(vm.logs_dir().is_dir());
        let _ = std::fs::remove_file(&sock);
        let _ = std::fs::remove_file(&theirs);
    }

    /// A QMP socket's path too long for a socket, as a long `%TEMP%` makes it on Windows, is
    /// refused, naming the path and its length, which a start does before QEMU runs
    /// ([`prepare_run`]).
    #[test]
    fn a_qmp_socket_path_too_long_for_a_socket_is_refused_with_its_length() {
        let long = Path::new(r"C:\Users")
            .join("u".repeat(100))
            .join("socket.qmp");
        let len = long.as_os_str().len();
        let refused = crate::vm::check_socket_path(&long).unwrap_err().to_string();
        assert!(
            refused.starts_with(&format!(
                "the VM's QMP socket, {}, is {len} bytes long, past the ",
                long.display()
            )),
            "{refused}"
        );
        crate::vm::check_socket_path(&Path::new("/run").join("s.qmp")).unwrap();
    }

    /// The tables of QEMU's `info registers` with macOS 26.7.2 at its desktop, as QEMU 11.2 writes
    /// them.
    const KERNEL_REGISTERS: &str =
        "GDT=     fffff68380039000 00000097\r\nIDT=     fffff68380094000 00001000\r\n";

    /// The same at the firmware.
    const FIRMWARE_REGISTERS: &str =
        "GDT=     00000000fffffeb0 0000003f\r\nIDT=     000000000081ef58 00000fff\r\n";

    /// The file a [`FakeQemu`]'s disk writes, which `query-block` names.
    const FULL_FILE: &str = "/vms/t/disk.qcow2";

    /// A running VM for a test whose fake QMP answers as QEMU does: a test QEMU running for it,
    /// and `status`, as `query-status` answers it, which `cont` makes `running` unless the
    /// host's disk is still `full`; each command `refused` names gets QMP's error for a command
    /// QEMU does not have. Its VM and its directory are named for `tag` and the process: where
    /// the temporary directory's path is too long for its QMP socket, the socket in the runtime
    /// directory is named for that directory (`vm::qmp_socket_in`), which no other test's VM has.
    struct FakeQemu {
        vm: Vm,
        status: std::sync::Arc<std::sync::Mutex<&'static str>>,
        asked: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        qemu: std::sync::Arc<std::sync::Mutex<Option<TestQemuOf>>>,
        /// Whether QEMU still writes a suspend's state, until `migrate_cancel`.
        migrating: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Whether the state QEMU was taking broke off.
        broke_off: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Whether `io-error` is a host's disk with no room, and not one that does not answer.
        no_room: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Whether macOS's graphics driver has started ([`no_macos_yet`]).
        #[cfg(unix)]
        driver: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Whether its kernel runs ([`kernel_runs`]).
        #[cfg(unix)]
        kernel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    #[cfg(unix)]
    type TestQemuOf = std::process::Child;
    #[cfg(windows)]
    type TestQemuOf = TestQemu;

    impl FakeQemu {
        fn new(tag: &str, status: &'static str, full: bool) -> FakeQemu {
            FakeQemu::refusing(tag, status, full, &[])
        }

        fn refusing(
            tag: &str,
            status: &'static str,
            full: bool,
            refused: &'static [&'static str],
        ) -> FakeQemu {
            let id = std::process::id();
            let d = std::env::temp_dir().join(format!("reims-ctl-{tag}-{id}"));
            std::fs::create_dir_all(&d).unwrap();
            let config = format!(
                r#"
                name = "{tag}-{id}"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "disk.qcow2"
                [q35]
                opencore = "opencore.qcow2"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            );
            let vm = Vm {
                dir: d,
                config: toml::from_str(&config).unwrap(),
            };
            FakeQemu::of(vm, status, full, refused)
        }

        /// A test QEMU running `vm`, its fake QMP answering as [`FakeQemu::refusing`]'s does.
        fn of(
            vm: Vm,
            status: &'static str,
            full: bool,
            refused: &'static [&'static str],
        ) -> FakeQemu {
            std::fs::create_dir_all(vm.qmp_socket().parent().unwrap()).unwrap();
            let status = std::sync::Arc::new(std::sync::Mutex::new(status));
            let qemu = std::sync::Arc::new(std::sync::Mutex::new(None::<TestQemuOf>));
            let (now, running) = (status.clone(), qemu.clone());
            let migrating = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let writes = migrating.clone();
            let broke_off = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let broke = broke_off.clone();
            let driver = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
            let started = driver.clone();
            let kernel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
            let runs = kernel.clone();
            let no_room = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
            let nospace = no_room.clone();
            let asked = crate::testenv::fake_qmp(&vm.qmp_socket(), move |asked| {
                let command = asked["execute"].as_str().unwrap_or_default();
                if refused.contains(&command) {
                    let desc = format!("The command {command} has not been found");
                    return json!({ "error": { "class": "CommandNotFound", "desc": desc } });
                }
                let mut now = now.lock().unwrap();
                let answer = match command {
                    "query-status" => json!({ "running": *now == "running", "status": *now }),
                    "query-block" => json!([
                        { "device": "opencore", "io-status": "ok",
                          "inserted": { "file": "/vms/t/opencore.qcow2" } },
                        { "device": "disk",
                          "io-status": if *now == "io-error" && nospace.load(Ordering::SeqCst) {
                              "nospace"
                          } else {
                              "ok"
                          },
                          "inserted": { "file": FULL_FILE } },
                    ]),
                    "qom-list" => json!([{ "name": "xhci", "type": "child<qemu-xhci>" }]),
                    "qom-get" => match asked["arguments"]["property"].as_str() {
                        Some("connected") => json!(1),
                        Some("display-changes") => json!(started.load(Ordering::SeqCst)),
                        _ => json!({}),
                    },
                    "human-monitor-command" => match runs.load(Ordering::SeqCst) {
                        true => json!(KERNEL_REGISTERS),
                        false => json!(FIRMWARE_REGISTERS),
                    },
                    "query-migrate" if writes.load(Ordering::SeqCst) => {
                        json!({ "status": "active" })
                    }
                    "query-migrate" if broke.load(Ordering::SeqCst) => {
                        json!({ "status": "failed" })
                    }
                    "query-migrate" => json!({ "status": "completed" }),
                    "migrate_cancel" => {
                        writes.store(false, Ordering::SeqCst);
                        json!({})
                    }
                    // QEMU runs the failed writes again, which pause the VM again at once where
                    // the disk is still full.
                    "cont" if !full => {
                        *now = "running";
                        json!({})
                    }
                    "quit" => {
                        if let Some(mut q) = running.lock().unwrap().take() {
                            let _ = q.kill();
                            let _ = q.wait();
                        }
                        json!({})
                    }
                    _ => json!({}),
                };
                json!({ "return": answer })
            });
            *qemu.lock().unwrap() = Some(test_qemu(&vm.pidfile()));
            FakeQemu {
                vm,
                status,
                asked,
                qemu,
                migrating,
                broke_off,
                no_room,
                #[cfg(unix)]
                driver,
                #[cfg(unix)]
                kernel,
            }
        }

        fn commands(&self) -> Vec<String> {
            self.asked.lock().unwrap().clone()
        }

        /// Sets QEMU's state to `status` once a stop has sent the guest its first keys: a stop
        /// that found the guest running, however slow the host.
        fn stands_once_asked(&self, status: &'static str) -> std::thread::JoinHandle<()> {
            let (now, asked) = (self.status.clone(), self.asked.clone());
            std::thread::spawn(move || {
                let end = Instant::now() + Duration::from_secs(60);
                while !asked.lock().unwrap().iter().any(|c| c == "send-key") {
                    assert!(Instant::now() < end, "the stop sent no keys");
                    std::thread::sleep(Duration::from_millis(5));
                }
                *now.lock().unwrap() = status;
            })
        }
    }

    impl Drop for FakeQemu {
        fn drop(&mut self) {
            if let Some(mut q) = self.qemu.lock().unwrap().take() {
                let _ = q.kill();
                let _ = q.wait();
            }
            let _ = std::fs::remove_file(self.vm.qmp_socket());
            let _ = std::fs::remove_dir_all(&self.vm.dir);
        }
    }

    /// An x86-64 VM is told once among its warnings where this host gives VMs no AES
    /// instructions, and not where it gives them, or where its CPU flags can't be read; an arm64
    /// VM is never told.
    #[test]
    fn a_host_without_aes_is_told_once_among_the_warnings() {
        let env = crate::testenv::Env::new("aes-note");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(&dir).unwrap();
        let config = "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
                      disk = \"disk.img\"\n[q35]\nopencore = \"opencore.img\"\n\
                      firmware_code = \"OVMF_CODE.fd\"\nfirmware_vars = \"OVMF_VARS.fd\"\n";
        let vm = Vm {
            dir,
            config: toml::from_str(config).unwrap(),
        };
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let told = |aes| {
            let w = warnings_on(&vm, linux, aes);
            w.iter().filter(|w| w.as_str() == AES_NOTE).count()
        };
        assert_eq!(told(Some(false)), 1);
        assert_eq!(told(Some(true)), 0);
        assert_eq!(told(None), 0);
        let mut arm64 = vm.clone();
        arm64.config.profile = Profile::VmappleArm64;
        assert_eq!(aes_note(&arm64, Some(false)), None);
        assert_eq!(aes_note(&vm, Some(false)).as_deref(), Some(AES_NOTE));
    }

    /// A running VM whose start was headless says so in its state, with the command that shows
    /// its screen, as its QEMU log's head says ([`started_headless`]); one whose log has no such
    /// head, or the line only after its `----`, among QEMU's own lines, runs as any other.
    #[test]
    fn a_headless_start_says_so_in_the_vm_s_state() {
        let f = FakeQemu::new("headless", "running", false);
        let p = pid(&f.vm).expect("the test QEMU's pid");
        let name = f.vm.name().to_string();
        std::fs::create_dir_all(f.vm.logs_dir()).unwrap();
        let head = format!("reims-ctl 0.1.0 started {name} at now\n");
        let log = |text: &str| std::fs::write(f.vm.qemu_log(), text).unwrap();

        log(&format!(
            "{head}{HEADLESS_START}\nqemu-system-x86_64 -display none\n----\nqemu: up\n"
        ));
        assert!(started_headless(&f.vm));
        assert_eq!(
            state_line(&f.vm, Some(p), None),
            format!(
                "running headless (pid {p}), with no window: reims-ctl view {name} shows its screen"
            )
        );
        log(&format!(
            "{head}qemu-system-x86_64 -display none\n----\n{HEADLESS_START}\n"
        ));
        assert!(!started_headless(&f.vm));
        assert_eq!(
            state_line(&f.vm, Some(p), None),
            format!("running (pid {p})")
        );
        std::fs::remove_file(f.vm.qemu_log()).unwrap();
        assert!(!started_headless(&f.vm));
        assert_eq!(state_line(&f.vm, None, None), "stopped");
    }

    #[test]
    fn a_log_s_last_five_and_its_first_are_kept() {
        let env = crate::testenv::Env::new("rotate");
        let log = env.root.join("qemu.log");
        for start in 1..=9 {
            rotate(&log);
            std::fs::write(&log, format!("start {start}")).unwrap();
        }
        let kept = |name: &str| std::fs::read_to_string(env.root.join(name)).unwrap();
        let names = ["", ".1", ".2", ".3", ".4", ".first"].map(|n| format!("qemu{n}.log"));
        assert_eq!(
            names.each_ref().map(|n| kept(n)),
            [9, 8, 7, 6, 5, 1].map(|n| format!("start {n}"))
        );
        assert_eq!(std::fs::read_dir(&env.root).unwrap().count(), 6);
    }

    /// A script of reims-ctl command begins the VM's QEMU log as a start does, the earlier run's
    /// log rotated: the start line, the line of a headless start, that a script starts this QEMU,
    /// and the script's command with its environment, before the line that ends the head. The
    /// VM's state reads that head as a start's.
    #[test]
    fn a_script_begins_the_qemu_log_as_a_start_does() {
        let env = crate::testenv::Env::new("script-log");
        let dir = env.root.join("vm");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        let config = "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
                      disk = \"disk.img\"\n[q35]\nopencore = \"opencore.img\"\n\
                      firmware_code = \"OVMF_CODE.fd\"\nfirmware_vars = \"OVMF_VARS.fd\"\n";
        let vm = Vm {
            dir,
            config: toml::from_str(config).unwrap(),
        };
        std::fs::write(vm.qemu_log(), "an earlier run\n").unwrap();
        let command = Invocation {
            program: "/q/qemu".into(),
            args: vec!["-name".into(), "t".into()],
            env: vec![("X".into(), "1 2".into())],
            unset: vec!["Y".into()],
            dirs: vec![],
        };
        begin_script_log(&vm, true, &command).unwrap();
        let earlier = std::fs::read_to_string(vm.logs_dir().join("qemu.1.log")).unwrap();
        assert_eq!(earlier, "an earlier run\n");
        let log = std::fs::read_to_string(vm.qemu_log()).unwrap();
        let (first, head) = log.split_once('\n').unwrap();
        let start = format!("reims-ctl {} started t at ", env!("REIMS_CTL_VERSION"));
        assert!(first.starts_with(&start), "{log}");
        let written = format!(
            "{HEADLESS_START}\n{SCRIPT_START}\n#!/bin/sh\n# the command\nunset Y\n\
             export X='1 2'\nexec /q/qemu \\\n  -name t\n----\n"
        );
        assert_eq!(head, written);
        assert!(started_headless(&vm));
    }

    /// A script of reims-ctl command runs while the command a start runs is the one it was
    /// written from, whatever else of the VM's settings changed; where that command changed, it
    /// stops, naming the settings that changed since by key, its OpenCore image's as such, or
    /// none where only the command did, as an update can change it.
    #[test]
    fn a_script_stops_where_the_command_start_runs_changed_naming_the_settings() {
        let config = "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 8192\n\
                      disk = \"disk.img\"\n[q35]\nopencore = \"opencore.img\"\n\
                      opencore_format = \"raw\"\nfirmware_code = \"OVMF_CODE.fd\"\n\
                      firmware_vars = \"OVMF_VARS.fd\"\n";
        let vm = Vm {
            dir: "/v/t".into(),
            config: toml::from_str(config).unwrap(),
        };
        let command = |args: &str| Invocation {
            program: "/q/qemu".into(),
            args: args.split(' ').map(String::from).collect(),
            env: vec![],
            unset: vec![],
            dirs: vec![],
        };
        let then = command("-m 8G -drive file=opencore.img");
        let written = script_inputs(&vm, &then);
        assert!(script_is_current(&vm, &then, &written, false).is_ok());
        // A setting its command does not take.
        let mut timeout = vm.clone();
        timeout.config.stop_timeout_secs = 30;
        assert!(script_is_current(&timeout, &then, &written, false).is_ok());
        // Its memory, and its OpenCore image made new.
        let mut renewed = vm.clone();
        renewed.config.memory_mib = 4096;
        let q = renewed.config.q35.as_mut().unwrap();
        q.opencore = "opencore.qcow2".into();
        q.opencore_format = ImageFormat::Qcow2;
        let now = command("-m 4G -drive file=opencore.qcow2");
        let stop = script_is_current(&renewed, &now, &written, true).unwrap_err();
        assert_eq!(
            stop.to_string(),
            "this script was not run: the command reims-ctl start runs for t has changed since \
             the script was printed. These settings of t's changed: memory_mib, q35.opencore \
             (its OpenCore image), q35.opencore_format. Run `reims-ctl command t --headless` to \
             print a new script, then make your own edits to it again."
        );
        // A flag an update adds, with the same settings.
        let updated = command("-m 8G -drive file=opencore.img -S");
        let stop = script_is_current(&vm, &updated, &written, false).unwrap_err();
        assert_eq!(
            stop.to_string(),
            "this script was not run: the command reims-ctl start runs for t has changed since \
             the script was printed. Run `reims-ctl command t` to print a new script, then make \
             your own edits to it again."
        );
    }

    /// A VM that QEMU paused because the host's disk is full says so in its state, with the
    /// file QEMU could not write and how to go on, as QMP answers for such a VM: `query-status`
    /// `io-error`, and `query-block` the disk whose `io-status` is `nospace`. Once QEMU runs it
    /// again, its state says it runs.
    #[test]
    fn a_vm_paused_on_a_full_host_disk_says_so() {
        let f = FakeQemu::new("full", "io-error", false);
        let p = pid(&f.vm);
        let paused = state_line(&f.vm, p, super::paused(&f.vm, PAUSE_WAIT).unwrap().as_ref());
        *f.status.lock().unwrap() = "running";
        let resumed = state_line(&f.vm, p, super::paused(&f.vm, PAUSE_WAIT).unwrap().as_ref());

        let p = p.expect("the test QEMU's pid");
        assert_eq!(
            paused,
            format!(
                "paused (pid {p}): the host's disk is full, and QEMU could not write {}. To go \
                 on, free space on the disk that holds it, then resume the VM (reims-ctl resume \
                 {}, or R in the interface): its guest carries on from where it stopped",
                crate::paths::tilde(Path::new(FULL_FILE)),
                f.vm.name()
            )
        );
        assert_eq!(resumed, format!("running (pid {p})"));
        assert_eq!(
            f.commands(),
            ["query-status", "query-block", "query-status"]
        );
    }

    /// A VM that stands still until the host's disk answers says so, and how to turn it off
    /// without waiting. No resume runs it, a suspend is refused with the same words, and QEMU is
    /// sent neither.
    #[test]
    fn a_vm_that_waits_for_the_disk_says_so() {
        let f = FakeQemu::new("waits", "io-error", false);
        f.no_room.store(false, Ordering::SeqCst);
        let why = paused(&f.vm, PAUSE_WAIT).unwrap();
        assert_eq!(why, Some(Paused::DiskWaits));
        let p = pid(&f.vm);
        let line = state_line(&f.vm, p, why.as_ref());
        assert!(line.contains("): this computer's disk does not answer it. It goes on by itself"));
        assert!(line.ends_with(&format!("reims-ctl stop {} --force", f.vm.name())));
        let refused = resume(&f.vm).unwrap_err().to_string();
        assert!(
            refused.contains("cannot be resumed: this computer's disk"),
            "{refused}"
        );
        assert!(!f.commands().contains(&"cont".to_owned()));
        *f.status.lock().unwrap() = "running";
        assert_eq!(paused(&f.vm, PAUSE_WAIT).unwrap(), None);
    }

    /// While the disk never answers, every way to end the VM ends in its time: a stop with a timeout
    /// and the session's end ask macOS, which runs on where the disk answers, and power the VM off
    /// once their time is over; a forced stop does so at once; and one with no timeout, which powers
    /// nothing off, ends with an error that names the forced one.
    #[test]
    fn a_vm_that_waits_for_the_disk_ends_by_every_stop() {
        let within = Duration::from_millis(600);
        type End = fn(&Vm, Duration, &mut Vec<String>) -> Result<()>;
        let ends: &[(&str, End, &[&str])] = &[
            (
                "waits-stop",
                |vm, t, said| stop(vm, false, Some(t), |s| said.push(s.into())).map(|_| ()),
                &[KEYS_SENT, STOOD_STILL, "powered off"],
            ),
            #[cfg(unix)]
            (
                "waits-leave",
                |vm, t, said| end_with_session(vm, t, |s| said.push(s.into())),
                &[KEYS_SENT, STOOD_STILL, "powered off"],
            ),
            (
                "waits-force",
                |vm, _, said| stop(vm, true, None, |s| said.push(s.into())).map(|_| ()),
                &["powered off"],
            ),
        ];
        for &(tag, end, steps) in ends {
            let f = FakeQemu::new(tag, "io-error", false);
            f.no_room.store(false, Ordering::SeqCst);
            let mut said = Vec::new();
            end(&f.vm, within, &mut said).unwrap();
            said.retain(|s| !s.contains("power button") && s != REQUESTED);
            assert_eq!(said, steps, "{tag}");
        }

        let f = FakeQemu::new("waits-none", "io-error", false);
        f.no_room.store(false, Ordering::SeqCst);
        let why = stop(&f.vm, false, None, |_| ()).unwrap_err().to_string();
        assert!(why.contains("a stop with no timeout powers nothing off: this computer's disk"));
        assert!(why.ends_with(" --force"), "{why}");
        let sent = f.commands();
        assert!(!sent.contains(&"send-key".to_owned()) && !sent.contains(&"quit".to_owned()));
    }

    /// A resume of a VM QEMU paused because the host's disk is full, once there is room on it,
    /// sends QMP's cont, watches the VM run on, and says it resumed; its state then says it runs.
    #[test]
    fn a_resume_resumes_a_vm_paused_on_a_full_disk() {
        let f = FakeQemu::new("resume", "io-error", false);
        let said = resume(&f.vm).unwrap();
        let after = paused(&f.vm, PAUSE_WAIT).unwrap();
        let commands = f.commands();

        assert_eq!(
            said,
            format!(
                "{}: resumed; its guest carries on from where it stopped",
                f.vm.name()
            )
        );
        assert_eq!(after, None);
        assert_eq!(commands[..3], ["query-status", "query-block", "cont"]);
        assert_eq!(commands.iter().filter(|c| *c == "query-block").count(), 1);
    }

    /// A resume of a VM that is not paused says so, and sends no cont: one that runs, and one
    /// that is not running at all.
    #[test]
    fn a_resume_of_a_vm_not_paused_says_so() {
        let f = FakeQemu::new("unpaused", "running", false);
        let runs = format!("{:#}", resume(&f.vm).unwrap_err());
        let commands = f.commands();
        if let Some(mut q) = f.qemu.lock().unwrap().take() {
            let _ = q.kill();
            let _ = q.wait();
        }
        let stopped = format!("{:#}", resume(&f.vm).unwrap_err());

        let name = f.vm.name();
        assert_eq!(runs, format!("{name} is not paused: it runs"));
        assert_eq!(stopped, format!("{name} is not running"));
        assert_eq!(commands, ["query-status"]);
    }

    /// A start that brought a suspended VM back and was cut off leaves its QEMU standing still, its
    /// state still there. Another start names it and the way on; a resume finishes it, the state
    /// out of the next start's reach, and one of a VM whose start still runs is refused.
    #[test]
    fn a_resume_finishes_a_start_that_was_cut_off_bringing_a_vm_back() {
        let f = FakeQemu::new("cut-off-back", "inmigrate", false);
        crate::suspend::tests::leave_suspended(&f.vm);
        let name = f.vm.name();
        let p = pid(&f.vm).expect("the test QEMU's pid");
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let e = start(&f.vm, linux, true, &StartExtras::default(), &mut |_| {}).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!(
                "{name} already runs (pid {p}), but the start that was bringing it back where it \
                 was was cut off: reims-ctl resume {name} finishes that"
            )
        );
        let other = crate::hold::tests::by_another(&f.vm, "starting it");
        let e = resume(&f.vm).unwrap_err().to_string();
        assert!(e.starts_with(&format!("{name} is busy: ")), "{e}");
        assert!(f.commands().is_empty());
        drop(other);
        assert_eq!(resume_wait(&f.vm), crate::suspend::QMP_WAIT);
        let said = resume(&f.vm).unwrap();
        assert_eq!(
            said,
            format!("{name}: back where it was when it was suspended")
        );
        assert!(!crate::suspend::saved(&f.vm));
        assert_eq!(*f.status.lock().unwrap(), "running");
    }

    /// A start killed before QEMU had the whole state leaves a QEMU that can take it no more: a
    /// resume ends that one and starts the VM again, as it ran, held by nobody, its state still
    /// there. What that start says where it fails is what the resume says.
    #[test]
    fn a_resume_starts_a_vm_again_whose_start_was_killed_midway() {
        for fails in [false, true] {
            let tag = if fails { "midway-no" } else { "midway-yes" };
            let f = FakeQemu::new(tag, "inmigrate", false);
            f.broke_off.store(true, Ordering::SeqCst);
            crate::suspend::tests::leave_suspended(&f.vm);
            let ran_headless = crate::suspend::open(&f.vm).unwrap().headless();
            let started = std::cell::Cell::new(None);
            let said = resume_by(&f.vm, &|headless| {
                assert_eq!(pid(&f.vm), None, "the old QEMU runs");
                drop(crate::hold::of(&f.vm, "starting it").expect("held by the resume"));
                assert!(crate::suspend::saved(&f.vm));
                started.set(Some(headless));
                if fails {
                    bail!("the start's own words");
                }
                Ok(())
            });
            assert_eq!(started.get(), Some(ran_headless));
            let name = f.vm.name();
            let back = format!("{name}: back where it was when it was suspended");
            match said {
                Ok(said) => assert_eq!((said, fails), (back, false)),
                Err(e) => assert_eq!(
                    (e.to_string().as_str(), fails),
                    ("the start's own words", true)
                ),
            }
        }
    }

    /// A QEMU that has the whole state may have let its guest run on, so a resume that cannot tell
    /// ends nothing and starts nothing: it names the way on, and the state is kept.
    #[test]
    fn a_resume_ends_no_qemu_that_has_the_whole_state() {
        let f = FakeQemu::refusing("whole-no-cont", "inmigrate", false, &["cont"]);
        crate::suspend::tests::leave_suspended(&f.vm);
        let e = resume_by(&f.vm, &|_| panic!("started again")).unwrap_err();
        let way = format!("reims-ctl stop {} --force", f.vm.name());
        assert!(e.to_string().contains(&way), "{e}");
        assert!(pid(&f.vm).is_some());
        assert!(crate::suspend::saved(&f.vm));
    }

    /// A suspend that was killed part way leaves the VM's guest standing still, its state not whole:
    /// the VM is paused, and its state and another start's refusal say why and name the way on. A
    /// resume ends what is left of the save before it lets the guest run, gives it its USB
    /// devices back and removes the part, and one paused by something else is not said to be cut off.
    #[test]
    fn a_vm_whose_suspend_was_cut_off_is_paused_and_a_resume_goes_on() {
        let mut f = FakeQemu::new("cut-off", "postmigrate", false);
        f.vm.config.usb = vec![toml::from_str("id = \"1234:5678\"").unwrap()];
        let asked = paused(&f.vm, PAUSE_WAIT).unwrap();
        assert_eq!(asked, Some(Paused::Asked));
        let part = crate::suspend::tests::leave_part(&f.vm);
        let (name, p) = (f.vm.name(), pid(&f.vm).expect("the test QEMU's pid"));
        let why = format!(
            "a suspend of it, or its start after one, was cut off part way. To go on, resume the \
             VM (reims-ctl resume {name}, or R in the interface): its guest carries on from where \
             it stopped"
        );
        let stands = paused(&f.vm, PAUSE_WAIT).unwrap();
        assert_eq!(stands, Some(Paused::CutOff));
        let line = state_line(&f.vm, Some(p), stands.as_ref());
        assert_eq!(line, format!("paused (pid {p}): {why}"));
        assert_eq!(
            already_runs(&f.vm, p),
            format!("{name} already runs (pid {p}), paused: {why}")
        );

        f.migrating.store(true, Ordering::SeqCst);
        let before = f.commands().len();
        assert_eq!(resume_wait(&f.vm), crate::suspend::QMP_WAIT);
        resume(&f.vm).unwrap();
        assert_eq!(resume_wait(&f.vm), Duration::from_secs(10));
        let commands = &f.commands()[before..];
        let at = |c: &str| commands.iter().position(|a| a == c);
        assert!(at("migrate_cancel") < at("cont"), "{commands:?}");
        assert!(at("migrate_cancel").is_some(), "{commands:?}");
        assert!(at("cont") < at("device_add"), "{commands:?}");
        assert!(!part.exists());
        assert_eq!(paused(&f.vm, PAUSE_WAIT).unwrap(), None);
    }

    /// A VM the hypervisor could not go on with says so, and what to do, where QEMU's state would
    /// have it running (KVM) or paused by a person (WHPX). It isn't resumed: QEMU refuses the one,
    /// and the other stops again at once.
    #[test]
    fn a_vm_the_hypervisor_failed_on_says_so() {
        for (status, log) in [
            ("internal-error", "KVM internal error. Suberror: 1\n"),
            (
                "paused",
                "qemu-system-x86_64: WHPX: Unexpected VP exit code 4\n",
            ),
        ] {
            let f = FakeQemu::new("hypervisor", status, false);
            std::fs::create_dir_all(f.vm.logs_dir()).unwrap();
            std::fs::write(f.vm.qemu_log(), format!("qemu\n----\n{log}")).unwrap();
            let (name, p) = (f.vm.name(), pid(&f.vm));
            let state = paused(&f.vm, PAUSE_WAIT).unwrap();
            assert_eq!(state, Some(Paused::Failed), "{status}");
            let why = format!(
                "this computer's hypervisor could not go on with it. Turn it off (reims-ctl stop \
                 {name} --force). Start it again; if it happens again, reims-ctl report {name} \
                 zips what a bug report needs"
            );
            let line = state_line(&f.vm, p, state.as_ref());
            assert_eq!(line, format!("paused (pid {}): {why}", p.unwrap()));
            let refused = resume(&f.vm).unwrap_err().to_string();
            assert_eq!(refused, format!("{name} cannot be resumed: {why}"));
            assert!(!f.commands().contains(&"cont".into()));
        }
    }

    /// While a suspend is under way, whose QEMU answers it alone, the VM's state says so at once,
    /// asking QEMU nothing, and so do the commands that work its screen; the VM is neither paused
    /// nor cut off, though its guest stands still.
    #[test]
    fn a_vm_being_suspended_says_so() {
        let f = FakeQemu::new("suspending", "paused", false);
        crate::suspend::tests::leave_part(&f.vm);
        let p = pid(&f.vm).expect("the test QEMU's pid");
        let suspend = crate::suspend::tests::under_way_on(&f.vm);
        let state = paused(&f.vm, PAUSE_WAIT).unwrap();
        assert_eq!(state, None);
        assert_eq!(
            state_line(&f.vm, Some(p), state.as_ref()),
            format!("being suspended (pid {p}): it turns off by itself once it is saved")
        );
        let out = f.vm.dir.join("screen.png");
        for refused in [
            crate::screen::screenshot(&f.vm, 0, &Default::default(), &out),
            crate::view::run(&f.vm, &Default::default()).map(drop),
            displays(&f.vm, &[1], &[]).map(drop),
        ] {
            let said = refused.unwrap_err().to_string();
            assert!(said.contains("is being suspended"), "{said}");
        }
        assert!(f.commands().is_empty());
        drop(suspend);
        assert_eq!(paused(&f.vm, PAUSE_WAIT).unwrap(), Some(Paused::CutOff));
    }

    /// A stop of a VM whose suspend was cut off lets its guest run on first, as one that stands
    /// still reads no request to shut down and would lose its open apps' work at the timeout. One
    /// whose state was already whole loses nothing: its QEMU ends, and it stays suspended.
    #[test]
    fn a_stop_of_a_vm_whose_suspend_was_cut_off_resumes_it_first() {
        let timeout = Some(Duration::from_millis(400));
        let f = FakeQemu::new("cut-off-stop", "paused", false);
        crate::suspend::tests::leave_part(&f.vm);
        stop(&f.vm, false, timeout, |_| {}).unwrap();
        let commands = f.commands();
        let at = |c: &str| commands.iter().position(|a| a == c);
        assert!(at("cont").is_some(), "{commands:?}");
        assert!(at("cont") < at("send-key"), "{commands:?}");

        let f = FakeQemu::new("cut-off-saved", "postmigrate", false);
        crate::suspend::tests::leave_suspended(&f.vm);
        stop(&f.vm, false, timeout, |_| {}).unwrap();
        assert_eq!(f.commands(), ["query-status", "quit"]);
        assert!(crate::suspend::saved(&f.vm));
    }

    /// A VM whose start was cut off as it brought it back, before QEMU had all of its state, stands
    /// still and is said to, and a stop of it ends its QEMU at once, its state kept. A QEMU that
    /// waits for a state where the VM has none saved is not said to be paused, nor one whose start
    /// still brings the VM back, in this process or another.
    #[test]
    fn a_vm_whose_start_was_cut_off_before_its_state_was_in_stands_still() {
        let f = FakeQemu::new("cut-off-load", "inmigrate", false);
        assert_eq!(paused(&f.vm, PAUSE_WAIT).unwrap(), None);
        crate::suspend::tests::leave_suspended(&f.vm);
        let starts = crate::hold::tests::by_another(&f.vm, STARTING);
        assert_eq!(paused(&f.vm, PAUSE_WAIT).unwrap(), None);
        drop(starts);
        let starts = crate::hold::of(&f.vm, STARTING).unwrap();
        assert_eq!(paused(&f.vm, PAUSE_WAIT).unwrap(), None);
        drop(starts);
        assert_eq!(paused(&f.vm, PAUSE_WAIT).unwrap(), Some(Paused::CutOff));
        stop(&f.vm, false, Some(Duration::from_millis(400)), |_| {}).unwrap();
        let commands = f.commands();
        assert!(!commands.contains(&"send-key".to_string()), "{commands:?}");
        assert!(crate::suspend::saved(&f.vm));
    }

    /// A start of a suspended VM with an option that is for a boot is refused in one sentence, which
    /// names both ways on, and the VM stays suspended.
    #[test]
    fn a_start_of_a_suspended_vm_takes_no_option_of_a_boot() {
        let env = crate::testenv::Env::new("suspended-extras");
        let vm = Vm {
            dir: env.root.join("t"),
            config: crate::vm::tests::x86_64_config(),
        };
        crate::suspend::tests::leave_suspended(&vm);
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let extras = StartExtras {
            args: vec!["-snapshot".into()],
            ..StartExtras::default()
        };
        let e = start(&vm, linux, false, &extras, &mut |_| {}).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!(
                "{} is suspended and comes back as it ran, so --headless, --extra-args and --env \
                 can't be given: start it without them, or add --discard-suspended to boot it \
                 fresh, which loses what was unsaved in its open apps",
                vm.name()
            )
        );
        assert!(crate::suspend::saved(&vm));
    }

    /// A suspended arm64 VM comes back whatever its own configuration for the firmware holds, which a
    /// boot alone reads: its start gets as far as running the QEMU it ran on
    #[test]
    fn a_way_back_does_not_read_what_a_boot_alone_does() {
        let env = crate::testenv::Env::new("way-back-config");
        let bin = env.root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let qemu = bin.join("qemu-system-aarch64");
        std::fs::write(&qemu, b"").unwrap();
        env.set("REIMS_CTL_QEMU", &qemu);
        let mut vm = crate::snapshot::tests::arm64_vm(&env);
        vm.config.graphics = Some(Graphics::ReimsVgpu);
        vm.config.audio.enabled = false;
        std::fs::write(vm.ambrosia_config(), b"not a bundle").unwrap();
        let refused = |to| {
            let ctx = context_but_gpu(&vm, arm64_mac(), to);
            ctx.err().map(|e| format!("{e:#}"))
        };
        assert_eq!(refused(Purpose::WayBack), None);
        assert!(refused(Purpose::Boot).is_some());
        // Its QEMU doesn't run.
        crate::suspend::tests::leave_with(&vm, "open");
        let none = StartExtras::default();
        let e = start(&vm, arm64_mac(), false, &none, &mut |_| {}).unwrap_err();
        let e = format!("{e:#}");
        assert!(!e.contains("config.cpio") && e.contains("is kept"), "{e}");
        assert!(crate::suspend::saved(&vm));
    }

    /// A pin uses the chosen default or the explicit backend. A VM with nothing to pin
    /// never lists the host's sound devices.
    #[test]
    fn a_pin_uses_the_backend_selected_for_this_start() {
        use crate::vm::AudioStream::{Default, Device};

        let mut audio = crate::vm::Audio::default();
        assert_eq!(backend_for_pins(&audio, "pipewire"), None);
        audio.input = Device("mic".into());
        assert_eq!(backend_for_pins(&audio, "pipewire"), Some("pipewire"));
        assert_eq!(backend_for_pins(&audio, "dsound"), None);
        audio.input = Default;
        audio.output = Device("speaker".into());
        audio.backend = Some("alsa".into());
        assert_eq!(backend_for_pins(&audio, "none"), Some("alsa"));
        audio.enabled = false;
        assert_eq!(backend_for_pins(&audio, "none"), None);
    }

    /// An audio backend the VM's QEMU was not built with is refused, naming those it has; where
    /// they can't be told, or the VM names none, nothing is.
    #[test]
    fn an_audio_backend_its_qemu_lacks_is_refused() {
        let mut config = crate::vm::tests::x86_64_config();
        config.audio.backend = Some("pipewier".into());
        let mut vm = Vm {
            dir: "/vms/t".into(),
            config,
        };
        let has = ["none", "pipewire"].map(String::from);
        assert_eq!(
            refuse_no_backend(&vm, &has).unwrap_err().to_string(),
            "this QEMU has no pipewier audio backend; it has none, pipewire"
        );
        assert!(refuse_no_backend(&vm, &[]).is_ok());
        for named in [Some("pipewire".to_string()), None] {
            vm.config.audio.backend = named;
            assert!(refuse_no_backend(&vm, &has).is_ok());
        }
    }

    /// A resume of a VM whose disk is still full, which QEMU pauses again at once as it runs the
    /// failed writes again, says so and names the file QEMU could not write: never a success.
    #[test]
    fn a_resume_on_a_disk_still_full_says_it_paused_again() {
        let f = FakeQemu::new("again", "io-error", true);
        let e = format!("{:#}", resume(&f.vm).unwrap_err());
        let commands = f.commands();

        assert_eq!(
            e,
            format!(
                "{} paused again: the host's disk is still full, and QEMU could not write {}. \
                 First free space on the disk that holds it, then resume it again",
                f.vm.name(),
                crate::paths::tilde(Path::new(FULL_FILE))
            )
        );
        assert_eq!(
            commands,
            [
                "query-status",
                "query-block",
                "cont",
                "query-status",
                "query-block"
            ]
        );
    }

    /// A stop of a VM QEMU paused because the host's disk is full says, before it powers the VM
    /// off, that this loses the writes QEMU holds, and names the other way out.
    #[test]
    fn a_stop_of_a_vm_paused_on_a_full_disk_says_what_powering_off_loses() {
        let f = FakeQemu::new("lost", "io-error", false);
        let mut steps = Vec::new();
        stop(&f.vm, true, None, |s| steps.push(s.to_string())).unwrap();

        assert_eq!(
            steps,
            [
                format!(
                    "paused because the host's disk is full (QEMU could not write {}): powering \
                     it off loses the writes QEMU holds for its guest. The other way out: free \
                     space on the disk that holds it, then reims-ctl resume {}. Powering off",
                    crate::paths::tilde(Path::new(FULL_FILE)),
                    f.vm.name()
                ),
                "powered off".to_string(),
            ]
        );
        assert_eq!(f.commands(), ["query-status", "query-block", "quit"]);
    }

    /// A stop of `vm` with no timeout, on a thread of its own, within 10 s: a stop that waits for
    /// good would hold the test (its test QEMU, a child not reaped, never leaves the process table).
    fn bounded(vm: &Vm) -> Result<Off, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        let vm = vm.clone();
        std::thread::spawn(move || {
            let _ = tx.send(stop(&vm, false, None, |_| {}).map_err(|e| format!("{e:#}")));
        });
        let ended = rx.recv_timeout(Duration::from_secs(10));
        ended.expect("the stop ended within 10 s")
    }

    /// A stop with no timeout of a VM QEMU paused because the host's disk is full ends at once
    /// with an error naming the disk and the ways out, as its guest cannot shut down while it is
    /// paused and such a stop powers nothing off: it sends no keys, which the guest would read
    /// once resumed, and powers nothing off. A VM QEMU pauses so while the stop waits for its
    /// guest ends the stop the same way within [`PAUSE_LOOK`] and QMP's answer.
    #[test]
    fn a_stop_with_no_timeout_of_a_vm_paused_on_a_full_disk_ends_with_an_error() {
        let said = |vm: &Vm| {
            format!(
                "{} is paused because the host's disk is full (QEMU could not write {}): its \
                 guest cannot shut down while it is paused, and a stop with no timeout powers \
                 nothing off. To go on, free space on the disk that holds it, then reims-ctl \
                 resume {} and stop it again; or a forced stop powers it off, which loses the \
                 writes QEMU holds for its guest",
                vm.name(),
                crate::paths::tilde(Path::new(FULL_FILE)),
                vm.name()
            )
        };
        let f = FakeQemu::new("pausednolimit", "io-error", false);
        let paused = bounded(&f.vm);
        assert_eq!(paused, Err(said(&f.vm)));
        assert_eq!(f.commands(), ["query-status", "query-block"]);
        assert!(pid(&f.vm).is_some(), "the VM is not powered off");

        let f = FakeQemu::new("pausesnolimit", "running", false);
        let pauses = f.stands_once_asked("io-error");
        let paused = bounded(&f.vm);
        pauses.join().unwrap();
        assert_eq!(paused, Err(said(&f.vm)));
        let commands = f.commands();
        assert_eq!(commands[..2], ["query-status", "send-key"], "{commands:?}");
        assert_eq!(
            commands[commands.len() - 2..],
            ["query-status", "query-block"],
            "{commands:?}"
        );
        assert!(!commands.contains(&"quit".to_string()), "{commands:?}");
    }

    /// A stop with no timeout of a VM paused over QMP ends with an error too, which names the way
    /// on, and sends the guest nothing: as the stop begins, or as it waits.
    #[test]
    fn a_stop_with_no_timeout_of_a_vm_that_stands_still_ends_with_an_error() {
        let said = |vm: &Vm| {
            format!(
                "{}'s guest stands still, so it cannot shut down, and a stop with no timeout \
                 powers nothing off: {}",
                vm.name(),
                Paused::Asked.explain(vm)
            )
        };
        let f = FakeQemu::new("stillnolimit", "paused", false);
        assert_eq!(bounded(&f.vm), Err(said(&f.vm)));
        assert_eq!(f.commands(), ["query-status"]);
        assert!(pid(&f.vm).is_some(), "the VM is not powered off");
        drop(f);

        let f = FakeQemu::new("stillsnolimit", "running", false);
        let stands = f.stands_once_asked("paused");
        let ended = bounded(&f.vm);
        stands.join().unwrap();
        assert_eq!(ended, Err(said(&f.vm)));
        assert!(pid(&f.vm).is_some(), "the VM is not powered off");
    }

    /// A stop that powers off a VM that stands still at its timeout says so, and blames no question
    /// in the guest ([`NO_SHUTDOWN`]).
    #[test]
    fn a_stop_that_powers_off_a_vm_that_stands_still_says_so() {
        let f = FakeQemu::new("stilllimit", "paused", false);
        let mut steps = Vec::new();
        let timeout = Some(Duration::from_millis(400));
        let off = stop(&f.vm, false, timeout, |s| steps.push(s.to_string())).unwrap();
        assert_eq!(off, Off::Cut);
        assert_eq!(steps[steps.len() - 2..], [STOOD_STILL, "powered off"]);
    }

    /// At the session's end macOS is shut down as a stop with a timeout does it. A guest that can't
    /// answer is not waited for: one that is paused, one on a full disk and one at its firmware are
    /// powered off at once, asked nothing.
    #[cfg(unix)]
    #[test]
    fn a_session_s_end_shuts_macos_down_and_waits_for_no_guest_that_cannot_answer() {
        let long = Duration::from_secs(60);
        let end = |f: &FakeQemu, within| {
            let mut steps = Vec::new();
            end_with_session(&f.vm, within, |s| steps.push(s.to_string())).unwrap();
            assert_eq!(pid(&f.vm), None);
            steps
        };
        let f = FakeQemu::new("leave", "running", false);
        let steps = end(&f, Duration::from_millis(600));
        assert_eq!(
            steps[0],
            "asked the guest to shut down (Control-Option-Command-Power)"
        );
        assert_eq!(steps[steps.len() - 2..], [NO_SHUTDOWN, "powered off"]);

        for (tag, status) in [("leave-paused", "paused"), ("leave-full", "io-error")] {
            let f = FakeQemu::new(tag, status, true);
            let steps = end(&f, long);
            assert_eq!(steps.last().unwrap(), "powered off", "{tag}");
            assert!(!f.commands().contains(&"send-key".to_owned()), "{tag}");
        }

        let f = FakeQemu::new("leave-firmware", "running", false);
        f.driver.store(false, Ordering::SeqCst);
        f.kernel.store(false, Ordering::SeqCst);
        assert_eq!(end(&f, long), ["powered off"]);
        assert!(!f.commands().contains(&"send-key".to_owned()));
    }

    /// A macOS whose graphics driver takes no display changes, as those from before 2026-12-05, or
    /// did not start, is asked to shut down at the session's end and given its time, as any other:
    /// its kernel runs. So is one of which QEMU does not say whether it does.
    #[cfg(unix)]
    #[test]
    fn a_session_s_end_asks_a_macos_with_no_driver_to_shut_down() {
        for (tag, refused) in [
            ("leave-old-driver", &[] as &'static [&'static str]),
            ("leave-no-registers", &["human-monitor-command"]),
        ] {
            let f = FakeQemu::refusing(tag, "running", false, refused);
            f.driver.store(false, Ordering::SeqCst);
            let mut steps = Vec::new();
            let said = |s: &str| steps.push(s.to_string());
            end_with_session(&f.vm, Duration::from_millis(600), said).unwrap();
            assert_eq!(steps[0], KEYS_SENT, "{tag}");
            assert_eq!(steps[steps.len() - 2..], [NO_SHUTDOWN, "powered off"]);
        }
    }

    /// A kernel's interrupt table is told from the firmware's by where it lies, and an answer
    /// without one tells nothing.
    #[test]
    fn a_kernel_is_known_by_its_interrupt_table() {
        assert_eq!(kernels_table(KERNEL_REGISTERS), Some(true));
        assert_eq!(kernels_table(FIRMWARE_REGISTERS), Some(false));
        let reset = "GDT=     00000000 0000ffff\r\nIDT=     00000000 0000ffff\r\n";
        assert_eq!(kernels_table(reset), Some(false));
        assert_eq!(kernels_table(""), None);
    }

    /// A session that ends while a stop of the VM is under way, which waits for macOS as long as it
    /// takes: the end asks macOS too, cuts the power at its own limit, once, and the stop sees the
    /// VM ended. Where systemd's patience ends first, it kills the process that asks and then ends
    /// QEMU by its signal: whatever still waits for the VM ends at once, with nothing powered off a
    /// second time.
    #[cfg(unix)]
    #[test]
    fn a_session_s_end_beside_a_stop_under_way_ends_the_vm_once() {
        let under_way = |f: &FakeQemu| {
            let vm = f.vm.clone();
            let stop = std::thread::spawn(move || {
                let mut steps = Vec::new();
                stop(&vm, false, None, |s| steps.push(s.to_string())).unwrap();
                steps
            });
            let until = Instant::now() + Duration::from_secs(20);
            while !f.commands().contains(&"send-key".to_owned()) {
                assert!(Instant::now() < until, "the stop asked nothing");
                std::thread::sleep(Duration::from_millis(20));
            }
            stop
        };
        let quits = |f: &FakeQemu| f.commands().iter().filter(|c| *c == "quit").count();

        let f = FakeQemu::new("leave-stop", "running", false);
        let stop = under_way(&f);
        let mut steps = Vec::new();
        end_with_session(&f.vm, Duration::from_millis(600), |s| {
            steps.push(s.to_string());
        })
        .unwrap();
        assert_eq!(steps.last().unwrap(), "powered off");
        assert_eq!(stop.join().unwrap().last().unwrap(), "shut down");
        assert_eq!(quits(&f), 1);

        let f = FakeQemu::new("leave-killed", "running", false);
        let stop = under_way(&f);
        let vm = f.vm.clone();
        let leaves = std::thread::spawn(move || {
            let mut steps = Vec::new();
            let said = |s: &str| steps.push(s.to_string());
            end_with_session(&vm, Duration::from_secs(60), said).unwrap();
            steps
        });
        std::thread::sleep(Duration::from_millis(500));
        let mut qemu = f.qemu.lock().unwrap().take().unwrap();
        // SAFETY: a signal to this test's own child, not yet waited for.
        unsafe { libc::kill(i32::try_from(qemu.id()).unwrap(), libc::SIGTERM) };
        qemu.wait().unwrap();
        assert_eq!(leaves.join().unwrap().last().unwrap(), "shut down");
        assert_eq!(stop.join().unwrap().last().unwrap(), "shut down");
        assert_eq!(quits(&f), 0);
    }

    /// A stop that never powers the VM off sends each request once, over one connection, and none
    /// once the guest reset, panicked, paused or went to sleep, or QEMU's connection broke: what
    /// follows would ask another boot. It succeeds only by QEMU's word that the guest shut down.
    #[test]
    fn a_protected_stop_never_takes_another_boot_with_it() {
        use std::io::{BufRead, BufReader, Write};

        let order = ["send-key", "system_powerdown", "qom-set"];
        for (tag, cut, signal, success, count) in [
            ("s-ready", 1, "SHUTDOWN", true, 1),
            ("s-fadt", 1, "RESET", false, 1),
            ("s-late", 1, "AFTER", false, 1),
            ("s-panic", 1, "GUEST_PANICKED", false, 1),
            ("s-suspend", 1, "SUSPEND", false, 1),
            ("s-paused", 1, "STOP", false, 1),
            ("s-read", 1, "PAUSED", false, 1),
            ("s-pipe", 1, "EOF", false, 1),
            ("s-acpi", 2, "RESET", false, 2),
            ("s-driver", 3, "SHUTDOWN", true, 3),
            ("s-other", 1, "WRONG", false, 1),
            ("s-normal", 4, "NONE", false, 3),
            ("s-no-key", 1, "REJECT", false, 3),
        ] {
            let dir = crate::testenv::SocketDir::new(tag);
            let sock = dir.0.join("qmp.sock");
            let listener = crate::os::UnixListener::bind(&sock).unwrap();
            let server = std::thread::spawn(move || {
                let mut peer = listener.incoming().next().unwrap().unwrap();
                peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                let mut sent = Vec::new();
                let mut start = None;
                writeln!(peer, "{}", json!({"QMP": {}})).unwrap();
                let reader = BufReader::new(peer.try_clone().unwrap());
                for line in reader.lines().map_while(Result::ok) {
                    let ask: serde_json::Value = serde_json::from_str(&line).unwrap();
                    let cmd = ask["execute"].as_str().unwrap();
                    let mut reply = json!({"id": ask["id"], "return": {}});
                    if cmd == "query-status" {
                        let paused = signal == "PAUSED" && sent.len() == cut;
                        reply["return"] = json!({
                            "status": if paused { "paused" } else { "running" },
                            "running": !paused
                        });
                    } else if cmd != "qmp_capabilities" {
                        if cmd == "send-key" {
                            start = Some(Instant::now());
                        } else if cmd == "qom-set" || signal != "REJECT" {
                            assert!(start.unwrap().elapsed() >= Duration::from_millis(50));
                        }
                        sent.push(cmd.to_string());
                        if sent.len() == cut {
                            let event = match signal {
                                "EOF" => break,
                                "REJECT" => {
                                    reply = json!({"id":ask["id"], "error":{"desc":"refused"}});
                                    None
                                }
                                "AFTER" => {
                                    writeln!(peer, "{reply}").unwrap();
                                    writeln!(peer, "{}", json!({"event":"RESET"})).unwrap();
                                    continue;
                                }
                                "PAUSED" => None,
                                "SHUTDOWN" => Some(json!({
                                    "event":"SHUTDOWN", "data":{"reason":"guest-shutdown"}
                                })),
                                "WRONG" => Some(json!({
                                    "event":"SHUTDOWN", "data":{"reason":"guest-reset"}
                                })),
                                _ => Some(json!({"event":signal})),
                            };
                            if let Some(e) = event {
                                writeln!(peer, "{e}").unwrap();
                            }
                        }
                    }
                    writeln!(peer, "{reply}").unwrap();
                }
                sent
            });
            let outcome = watch_guest_stop(
                &sock,
                json!({"keys": [], "hold-time": 200}),
                Duration::from_millis(150),
                &mut |_| {},
            );
            let sent = server.join().unwrap();
            assert_eq!(sent, &order[..count], "{tag}");
            assert_eq!(outcome.is_ok(), success, "{tag}: {outcome:?}");
        }
    }

    /// Such a stop leaves the VM running where macOS doesn't shut down in time, and where its guest
    /// stands still, of which it asks nothing and says why.
    #[test]
    fn a_stop_without_power_off_leaves_qemu_on_timeout_or_failure() {
        for status in ["running", "internal-error", "paused"] {
            let f = FakeQemu::new("no-power-off", status, false);
            let err =
                stop_without_power_off(&f.vm, Some(Duration::from_millis(60)), |_| {}).unwrap_err();
            let why = match status {
                "running" => "did not shut down in 0.06 s. This stop left the VM as it is",
                "paused" => "this stop left it as it is: something paused it",
                _ => "this stop left it as it is: this computer's hypervisor could not go on",
            };
            assert!(err.to_string().contains(why), "{err}");
            assert!(pid(&f.vm).is_some());
            let sent = f.commands();
            assert!(!sent.iter().any(|c| c == "quit"));
            assert_eq!(sent.iter().any(|c| c == "send-key"), status == "running");
            assert_eq!(sent.iter().any(|c| c == "qom-set"), status == "running");
        }
    }

    /// A stop of a VM the hypervisor failed on, with a timeout and with none, powers it off at once
    /// and says why, where it once asked a guest that does not run and waited; one it fails on
    /// while a stop with no timeout waits is powered off too.
    #[test]
    fn a_stop_of_a_vm_the_hypervisor_failed_on_powers_it_off_at_once() {
        for timeout in [Some(Duration::from_secs(60)), None] {
            let f = FakeQemu::new("stop-failed", "internal-error", false);
            let mut steps = Vec::new();
            let off = stop(&f.vm, false, timeout, |s| steps.push(s.to_string())).unwrap();
            assert_eq!(off, Off::Cut);
            assert_eq!(steps, [FAILED, "powered off"]);
            assert_eq!(f.commands(), ["query-status", "quit"]);
        }
        let f = FakeQemu::new("stop-fails", "running", false);
        let fails = f.stands_once_asked("internal-error");
        let mut steps = Vec::new();
        stop(&f.vm, false, None, |s| steps.push(s.to_string())).unwrap();
        fails.join().unwrap();
        assert_eq!(steps[steps.len() - 2..], [FAILED, "powered off"]);
    }

    /// A stop none of whose requests QEMU took, as while another program's client holds its socket,
    /// asks again until one is taken, and gives the guest its whole timeout from then: it powers off
    /// no guest that nobody asked and that shuts down once asked.
    #[cfg(unix)]
    #[test]
    fn a_stop_asks_again_until_qemu_takes_it_and_then_waits_its_timeout() {
        let f = FakeQemu::new("stop-again", "running", false);
        let sock = f.vm.qmp_socket();
        let away = sock.with_extension("away");
        std::fs::rename(&sock, &away).unwrap();
        // A socket that takes no connection: nobody listens there any more.
        crate::testenv::unattended_socket(&sock);
        let timeout = Duration::from_secs(4);
        let qemu = f.qemu.clone();
        let (asked, at_asked) = std::sync::mpsc::channel();
        let guest = std::thread::spawn(move || {
            // QEMU takes connections again past the timeout, and well before twice that, where the
            // stop asks no more.
            std::thread::sleep(timeout * 3 / 2);
            std::fs::rename(&away, &sock).unwrap();
            // The guest shuts down well within the timeout of being asked.
            at_asked.recv().unwrap();
            std::thread::sleep(timeout / 4);
            let taken = qemu.lock().unwrap().take();
            let mut qemu = taken.expect("no quit was sent");
            let _ = qemu.kill();
            let _ = qemu.wait();
        });
        let mut steps = Vec::new();
        let off = stop(&f.vm, false, Some(timeout), |s| {
            if s == KEYS_SENT {
                asked.send(()).unwrap();
            }
            steps.push(s.to_string());
        })
        .unwrap();
        // The guest of a stop that never asked waits for no word of it.
        drop(asked);
        assert_eq!(off, Off::Shut, "{steps:?}");
        guest.join().unwrap();
        assert_eq!(steps.last().unwrap(), "shut down", "{steps:?}");
        assert_eq!(steps.iter().filter(|s| *s == KEYS_SENT).count(), 1);
        // Said once, however often it asked.
        let unsent = |s: &&String| s.contains("did not reach");
        assert_eq!(steps.iter().filter(unsent).count(), 1, "{steps:?}");
        assert!(!f.commands().contains(&"quit".to_string()));
    }

    /// Where QEMU takes requests again just after it did not take the keys, the guest gets the keys
    /// first, for which its apps ask about unsaved documents, and the button and the drivers'
    /// request in their time after them. A stop with no timeout whose keys are not taken ends with
    /// an error, and the VM runs on.
    #[cfg(unix)]
    #[test]
    fn a_stop_sends_the_keys_first_once_qemu_takes_them() {
        let f = FakeQemu::new("stop-keys", "running", false);
        let sock = f.vm.qmp_socket();
        let away = sock.with_extension("away");
        std::fs::rename(&sock, &away).unwrap();
        // A socket that takes no connection: nobody listens there any more.
        crate::testenv::unattended_socket(&sock);

        let e = bounded(&f.vm).unwrap_err();
        assert!(e.contains("the keys do not reach"), "{e}");
        assert!(pid(&f.vm).is_some(), "the VM is not powered off");

        let mut steps = Vec::new();
        let timeout = Some(Duration::from_secs(1));
        stop(&f.vm, false, timeout, |s| {
            if s.contains("did not reach") {
                std::fs::rename(&away, &sock).unwrap();
            }
            steps.push(s.to_string());
        })
        .unwrap();
        let pressed = "still running: pressed its power button";
        assert_eq!(
            steps[1..],
            [KEYS_SENT, pressed, REQUESTED, NO_SHUTDOWN, "powered off"]
        );
        assert_eq!(
            f.commands(),
            [
                "send-key",
                "system_powerdown",
                "qom-set",
                "query-status",
                "quit"
            ]
        );
    }

    /// A stop says of each request to shut down that did not reach the guest what QMP answered,
    /// and where neither the keys nor the power button reached it, says at its timeout that
    /// nothing asked the guest to shut down: not [`NO_SHUTDOWN`], which blames a question in the
    /// guest that no request reached. Where the keys reached the guest, its timeout's line stays
    /// [`NO_SHUTDOWN`].
    #[test]
    fn a_stop_says_which_requests_did_not_reach_the_guest_and_what_qmp_answered() {
        let refused = |c: &str| format!("QMP {c}: The command {c} has not been found");
        let timeout = Some(Duration::from_secs(1));

        let f = FakeQemu::refusing(
            "unasked",
            "running",
            false,
            &["send-key", "system_powerdown", "qom-set"],
        );
        let mut steps = Vec::new();
        stop(&f.vm, false, timeout, |s| steps.push(s.to_string())).unwrap();
        assert_eq!(
            steps,
            [
                format!(
                    "Control-Option-Command-Power did not reach the guest: {}",
                    refused("send-key")
                ),
                format!(
                    "the power button did not reach it either: {}",
                    refused("system_powerdown")
                ),
                "neither the keys nor the power button reached the guest, so nothing asked it to \
                 shut down: powering off"
                    .to_string(),
                "powered off".to_string(),
            ]
        );
        assert_eq!(
            f.commands(),
            [
                "query-status",
                "send-key",
                "system_powerdown",
                "qom-set",
                "query-status",
                "quit"
            ]
        );

        let f = FakeQemu::refusing(
            "unpressed",
            "running",
            false,
            &["system_powerdown", "qom-set"],
        );
        let mut steps = Vec::new();
        stop(&f.vm, false, timeout, |s| steps.push(s.to_string())).unwrap();
        assert_eq!(
            steps,
            [
                "asked the guest to shut down (Control-Option-Command-Power)".to_string(),
                format!(
                    "the power button did not reach the guest: {}",
                    refused("system_powerdown")
                ),
                NO_SHUTDOWN.to_string(),
                "powered off".to_string(),
            ]
        );
        assert_eq!(
            f.commands(),
            [
                "query-status",
                "send-key",
                "system_powerdown",
                "qom-set",
                "query-status",
                "quit"
            ]
        );
    }

    /// Where the guest has shut down and QEMU, its socket removed, is still ending a third of the
    /// timeout in, when the power button's time comes, the stop says nothing of the button.
    #[test]
    fn a_stop_says_nothing_of_the_button_while_qemu_ends() {
        let f = FakeQemu::new("stop-ending", "running", false);
        let sock = f.vm.qmp_socket();
        let mut ends = None;
        let mut steps = Vec::new();
        stop(&f.vm, false, Some(Duration::from_secs(6)), |s| {
            if s == KEYS_SENT {
                std::fs::remove_file(&sock).unwrap();
                let qemu = f.qemu.clone();
                ends = Some(std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_secs(3));
                    let mut q = qemu.lock().unwrap().take().unwrap();
                    let _ = q.kill();
                    let _ = q.wait();
                }));
            }
            steps.push(s.to_string());
        })
        .unwrap();
        ends.unwrap().join().unwrap();
        assert_eq!(steps, [KEYS_SENT, "shut down"]);
        assert_eq!(f.commands(), ["query-status", "send-key"]);
    }

    /// Where QEMU has removed its pid file and its process still ends, the stop says so once, and
    /// waits past its timeout for it: the guest shut down, and was not powered off.
    #[test]
    fn a_stop_says_that_qemu_is_still_closing_and_waits_for_it() {
        let f = FakeQemu::new("stop-closing", "running", false);
        let mut ends = None;
        let mut steps = Vec::new();
        let off = stop(&f.vm, false, Some(Duration::from_secs(1)), |s| {
            if s == KEYS_SENT {
                std::fs::remove_file(f.vm.pidfile()).unwrap();
                let qemu = f.qemu.clone();
                ends = Some(std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_secs(3));
                    let mut q = qemu.lock().unwrap().take().unwrap();
                    let _ = q.kill();
                    let _ = q.wait();
                }));
            }
            steps.push(s.to_string());
        })
        .unwrap();
        ends.unwrap().join().unwrap();
        assert_eq!(off, Off::Shut);
        assert_eq!(steps, [KEYS_SENT, ENDING, "shut down"]);
        assert_eq!(f.commands(), ["query-status", "send-key"]);
    }

    /// A stop with a timeout asks the guest's drivers to shut it down a third of the timeout in,
    /// beside the power button, by a `qom-set` of the display device's `x-stop-request`, and says
    /// so where they took it. Where they did not (older drivers, an arm64 VM's, VMware SVGA, an
    /// older QEMU), QMP's refusal changes nothing the stop says or does: the stop goes on as it
    /// did before the request. A stop with no timeout sends none. However late the stop comes to
    /// look again, it presses the button and sends the request before it powers the VM off.
    #[test]
    fn a_stop_asks_the_guests_drivers_a_third_of_its_timeout_in() {
        let timeout = Some(Duration::from_secs(1));
        let keys = "asked the guest to shut down (Control-Option-Command-Power)";
        let button = "still running: pressed its power button";

        let f = FakeQemu::new("requested", "running", false);
        let mut steps = Vec::new();
        let off = stop(&f.vm, false, timeout, |s| steps.push(s.to_string())).unwrap();
        assert_eq!(off, Off::Cut);
        assert_eq!(steps, [keys, button, REQUESTED, NO_SHUTDOWN, "powered off"]);
        assert_eq!(
            f.commands(),
            [
                "query-status",
                "send-key",
                "system_powerdown",
                "qom-set",
                "query-status",
                "quit"
            ]
        );

        let f = FakeQemu::refusing("unrequested", "running", false, &["qom-set"]);
        let mut steps = Vec::new();
        stop(&f.vm, false, timeout, |s| steps.push(s.to_string())).unwrap();
        assert_eq!(steps, [keys, button, NO_SHUTDOWN, "powered off"]);
        assert_eq!(
            f.commands(),
            [
                "query-status",
                "send-key",
                "system_powerdown",
                "qom-set",
                "query-status",
                "quit"
            ]
        );

        // A timeout over before the stop's second look, as after a stall on a busy computer.
        let f = FakeQemu::new("stalled", "running", false);
        let mut steps = Vec::new();
        let short = Some(Duration::from_millis(100));
        stop(&f.vm, false, short, |s| steps.push(s.to_string())).unwrap();
        assert_eq!(steps, [keys, button, REQUESTED, NO_SHUTDOWN, "powered off"]);

        assert_eq!(qmp::DISPLAY_PATH, "/machine/peripheral/gfx");
        assert_eq!(STOP_REQUEST_PROPERTY, "x-stop-request");
        assert_eq!(
            request_at(Some(Duration::from_secs(90))),
            Some(Duration::from_secs(30))
        );
        assert_eq!(request_at(None), None);
    }

    /// A stop of an arm64 VM in its first boot, which its start has not finished yet (the
    /// restore's copies `isc.pre-eacs` and `aux.pre-eacs` in the VM's directory), sends the guest
    /// nothing and powers the VM off at once, saying so and that its next start finishes what
    /// that boot did: a stop there once waited out its timeout and blamed a question in the guest
    /// ([`NO_SHUTDOWN`]). With no timeout, which powers nothing off, it ends at once with an
    /// error saying the same.
    #[test]
    fn a_stop_in_an_arm64_vms_first_boot_says_so_and_waits_for_no_guest() {
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
        let first_boot = |tag: &str| {
            let f = FakeQemu::new(tag, "running", false);
            for c in [EACS_ISC, EACS_AUX] {
                std::fs::write(f.vm.dir.join(c), "").unwrap();
            }
            let said = format!(
                "{} is in its first boot, in which macOS makes its Data volume and then resets \
                 the VM",
                f.vm.name()
            );
            (f, said)
        };

        let (f, said) = first_boot("firstboot");
        let mut steps = Vec::new();
        let t = Instant::now();
        stop(&f.vm, false, Some(Duration::from_secs(20)), |s| {
            steps.push(s.to_string())
        })
        .unwrap();
        let took = t.elapsed();
        assert_eq!(
            steps,
            [
                format!(
                    "{said}. Powering it off; reims-ctl start {} then finishes what that boot did",
                    f.vm.name()
                ),
                "powered off".to_string(),
            ]
        );
        assert_eq!(f.commands(), ["query-status", "quit"]);
        assert!(took < Duration::from_secs(10), "{took:?}");

        let (f, said) = first_boot("firstboot0");
        let e = format!("{:#}", stop(&f.vm, false, None, |_| {}).unwrap_err());
        let runs = pid(&f.vm).is_some();
        assert_eq!(
            e,
            format!(
                "{said}, and a stop with no timeout would wait for a shutdown that boot may never \
                 make: a forced stop powers it off, and reims-ctl start {} then finishes what \
                 that boot did",
                f.vm.name()
            )
        );
        assert!(f.commands().is_empty(), "{:?}", f.commands());
        assert!(runs);
    }

    /// An arm64 VM, `t`, of the tests' own restore (reims-restore's testkit) in `env`'s `vms/t`,
    /// left for its first boot as a create leaves it; with its disk's table and its NVRAM. The
    /// restore's clone of its disk, which a restore keeps to start the VM again from where the
    /// file system makes one and the testkit's restore leaves out, is a stand-in holding `the
    /// restored disk`, as reims-restore's own tests write it.
    fn restored_vm(
        env: &crate::testenv::Env,
    ) -> (Vm, reims_restore::gpt::Table, reims_restore::aux::Nvram) {
        let dir = env.root.join("vms/t");
        std::fs::create_dir_all(&dir).unwrap();
        let (t, n, _) = reims_restore::pipeline::testkit::restore_for_eacs(&dir);
        std::fs::write(
            dir.join(reims_restore::pipeline::EACS_DISK),
            b"the restored disk",
        )
        .unwrap();
        std::fs::write(
            dir.join(crate::vm::CONFIG_FILE),
            "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
             disk = \"disk.img\"\ndisk_format = \"raw\"\n\n[vmapple]\naux = \"aux.img\"\n\
             ecid = \"0x7\"\n",
        )
        .unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        vm.config.graphics = Some(Graphics::ReimsVgpu);
        vm.config.audio.enabled = false;
        (vm, t, n)
    }

    /// An arm64 Mac, where an arm64 VM's start refuses nothing of the host's.
    fn arm64_mac() -> Host {
        Host {
            os: Os::Mac,
            arch: crate::host::Arch::Aarch64,
        }
    }

    /// An arm64 VM brought to an arm64 Linux host whose CPU has no pointer authentication is
    /// refused at its start with the reason, before /dev/kvm is asked for; on an x86-64 host, where
    /// QEMU emulates the CPU, it isn't.
    #[test]
    fn a_start_refuses_an_arm64_vm_on_a_cpu_without_pointer_authentication() {
        use crate::host::tests::{ARMV8_2, with_arm64_features};
        let env = crate::testenv::Env::new("start-arm64-cpu");
        let (vm, ..) = restored_vm(&env);
        let on = |arch| {
            let host = Host {
                os: Os::Linux,
                arch,
            };
            with_arm64_features(ARMV8_2, || preflight(&vm, host)).map_err(|e| e.to_string())
        };
        let e = on(crate::host::Arch::Aarch64).unwrap_err();
        assert!(e.starts_with("arm64 macOS needs a CPU with"), "{e}");
        assert_eq!(on(crate::host::Arch::X86_64), Ok(()));
    }

    /// A start ends before QEMU for an arm64 VM that has more CPUs than one boots with, where the
    /// host has them to give.
    #[test]
    fn a_start_refuses_an_arm64_vm_with_too_many_cpus() {
        let env = crate::testenv::Env::new("start-arm64-cpus");
        let (mut vm, ..) = restored_vm(&env);
        vm.config.cpus = 24;
        let on = |cores| {
            let cores = crate::create::HostCores {
                performance: cores,
                efficiency: 0,
            };
            crate::create::on_a_host_of(cores, cores.performance, 65536);
            preflight(&vm, arm64_mac()).map_err(|e| e.to_string())
        };
        assert_eq!(on(16), Ok(()));
        let e = on(32).unwrap_err();
        assert!(e.contains("reims-ctl set t --cpus 16"), "{e}");
    }

    /// An arm64 VM whose first boot made its Data volume and reset, which an older reims-ctl
    /// left for its finish by hand (its QEMU stopped in Ambrosia, then stopped), is
    /// finished by its next start before QEMU runs: the restore's copies go, and what that boot's
    /// kernel wrote to its console, the start says so,
    /// and it goes on to start the VM, here as far as Ambrosia's image, which the tests do not
    /// download.
    #[test]
    fn a_start_finishes_a_first_boot_an_older_reims_ctl_left() {
        use reims_restore::pipeline::{EACS_AUX, EACS_DISK, EACS_ISC, testkit};
        let env = crate::testenv::Env::new("first-boot-older");
        let (vm, t, n) = restored_vm(&env);
        testkit::boot_by_eacs(&vm.dir, &t, &n);
        std::fs::create_dir_all(vm.logs_dir()).unwrap();
        std::fs::write(vm.serial_log(), "that boot's console").unwrap();
        let mut said = Vec::new();
        let e = start(&vm, arm64_mac(), true, &StartExtras::default(), &mut |s| {
            said.push(s.to_string())
        })
        .unwrap_err();
        assert!(!vm.serial_log().exists());
        assert_eq!(
            said,
            [
                "macOS's first boot made its Data volume: the VM is finished, and starts again on \
                 its own",
                "turn off automatic updates in this macOS (System Settings, General, Software \
                 Update): macOS can't update itself inside an Apple silicon VM. For a newer macOS, \
                 shut the VM down and run reims-ctl upgrade"
            ]
        );
        assert!(
            format!("{e:#}").starts_with("the tests download nothing"),
            "{e:#}"
        );
        for f in [EACS_ISC, EACS_AUX, EACS_DISK] {
            assert!(!vm.dir.join(f).exists(), "{f}");
        }
    }

    /// A start of a restored arm64 VM whose kernel patches are gone makes them again from its disk
    /// and says so, once. One whose macOS was not restored by reims-ctl starts without them, and one
    /// whose kernel can't be read is refused, with what to do.
    #[test]
    fn a_start_makes_a_restored_vms_lost_kernel_patches_again() {
        use reims_restore::own_patches::testkit as macos;
        let env = crate::testenv::Env::new("lost-patches");
        let (vm, t, n) = restored_vm(&env);
        macos::write(&vm.disk(), &t, n.group, true);
        for f in [
            reims_restore::pipeline::EACS_ISC,
            reims_restore::pipeline::EACS_AUX,
        ] {
            std::fs::remove_file(vm.dir.join(f)).unwrap();
        }
        let file = vm.ambrosia_config();
        let start = || {
            let mut said = Vec::new();
            let e = start(&vm, arm64_mac(), true, &StartExtras::default(), &mut |s| {
                said.push(s.to_string())
            })
            .unwrap_err();
            (said, format!("{e:#}"))
        };
        // The start ends at Ambrosia's image, which the tests do not download.
        let made = format!(
            "made {} again from the VM's disk: it was missing, and this macOS does not start \
             without it",
            file.display()
        );
        std::fs::remove_file(&file).unwrap();
        let (said, e) = start();
        assert!(e.starts_with("the tests download nothing"), "{e}");
        assert_eq!(said, [made]);
        let bytes = std::fs::read(&file).unwrap();
        assert!(bytes.starts_with(b"070701"));
        assert_eq!(start().0, [""; 0]);
        assert_eq!(std::fs::read(&file).unwrap(), bytes);

        std::fs::remove_file(&file).unwrap();
        macos::write(&vm.disk(), &t, n.group, false);
        let (said, e) = start();
        assert!(e.starts_with("the tests download nothing"), "{e}");
        assert!(said.is_empty() && !file.exists(), "{said:?}");

        macos::write(&vm.disk(), &t, n.group, true);
        reims_restore::pipeline::testkit::write_main(&vm.disk(), &t, n.group, false, true);
        let (said, e) = start();
        assert!(said.is_empty() && !file.exists(), "{said:?}");
        assert!(e.contains("config.cpio is missing"), "{e}");
        assert!(
            e.contains("copy it back from where the VM was copied from"),
            "{e}"
        );
    }

    /// The patches come from a qcow2 disk as from a raw one, and a macOS on it that needs none is
    /// left without.
    #[test]
    fn a_lost_config_is_made_again_from_a_qcow2_disk() {
        use reims_restore::own_patches::testkit as macos;
        let env = crate::testenv::Env::new("lost-patches-qcow2");
        let Some(img) = crate::testenv::qemu_img_for(&env, "lost-patches-qcow2") else {
            return;
        };
        let (mut vm, t, n) = restored_vm(&env);
        let raw = vm.disk();
        vm.config.disk = "disk.qcow2".into();
        vm.config.disk_format = ImageFormat::Qcow2;
        let file = vm.ambrosia_config();
        for ours in [true, false] {
            macos::write(&raw, &t, n.group, ours);
            let args = ["convert", "-f", "raw", "-O", "qcow2"].map(std::ffi::OsStr::new);
            let mut args = args.to_vec();
            let disk = vm.disk();
            args.extend([raw.as_os_str(), disk.as_os_str()]);
            crate::testenv::run_qemu_img(&img, &args);
            let _ = std::fs::remove_file(&file);
            let mut said = Vec::new();
            own_patches(&vm, &mut |s| said.push(s.to_string())).unwrap();
            assert_eq!((said.len(), file.exists()), (usize::from(ours), ours));
        }
    }

    /// A start of a VM whose suspend was cut off for good, as by the host's shutdown, says why macOS
    /// boots in place of going on, once. An arm64 VM stands in for the x86-64 one, as its start ends
    /// at Ambrosia's image, which the tests do not download.
    #[test]
    fn a_start_after_a_suspend_that_was_cut_off_says_so() {
        use reims_restore::pipeline::testkit;
        let env = crate::testenv::Env::new("start-suspend-cut-off");
        let (vm, t, n) = restored_vm(&env);
        testkit::boot_by_eacs(&vm.dir, &t, &n);
        let said_by_a_start = || {
            let mut said = Vec::new();
            start(&vm, arm64_mac(), true, &StartExtras::default(), &mut |s| {
                said.push(s.to_string())
            })
            .unwrap_err();
            said
        };
        let part = crate::suspend::tests::leave_part(&vm);
        let said = said_by_a_start();
        assert_eq!(
            said[0],
            "its last suspend was cut off before its state was whole, so macOS boots: what was \
             unsaved in its open apps is lost"
        );
        assert!(!part.exists());
        assert_eq!(said_by_a_start(), [""; 0]);
    }

    /// The guest's writes of an arm64 VM's first boot cut short after EACS deleted the restore's
    /// LocalPolicy (and the guest wrote its NVRAM), then the `stop` that powers it off, which says
    /// so in the VM's state; the fake QEMU it stopped.
    fn stop_first_boot(
        vm: &Vm,
        t: &reims_restore::gpt::Table,
        n: &reims_restore::aux::Nvram,
    ) -> FakeQemu {
        use reims_restore::pipeline::testkit;
        testkit::write_isc(&vm.disk(), t, n, false);
        testkit::guest_aux(&vm.dir, n, 1);
        let f = FakeQemu::of(vm.clone(), "running", false, &[]);
        let mut steps = Vec::new();
        stop(&f.vm, false, Some(Duration::from_secs(20)), |s| {
            steps.push(s.to_string())
        })
        .unwrap();
        assert_eq!(steps.last().map(String::as_str), Some("powered off"));
        assert_eq!(
            state_line(vm, pid(vm), None),
            "stopped, its first boot unfinished: reims-ctl start t finishes it"
        );
        f
    }

    /// An arm64 VM's first boot that `stop` powers off before macOS made its Data volume says so
    /// in the VM's state ([`stop_first_boot`]). Where the restore kept a clone of its disk, as
    /// where the VM's file system makes clones, the VM's next start puts the VM back as the
    /// restore left it before QEMU runs, saying what that loses, for one more first boot.
    #[test]
    fn a_first_boot_stopped_by_stop_starts_again_where_the_file_system_makes_clones() {
        use reims_restore::pipeline::{AUX_TRIMMED, EACS_AUX, EACS_TRIES};
        let env = crate::testenv::Env::new("first-boot-stopped");
        let (vm, t, n) = restored_vm(&env);
        let restored_aux = std::fs::read(vm.dir.join(EACS_AUX)).unwrap();
        let _qemu = stop_first_boot(&vm, &t, &n);
        let mut said = Vec::new();
        let e = start(&vm, arm64_mac(), true, &StartExtras::default(), &mut |s| {
            said.push(s.to_string())
        })
        .unwrap_err();
        assert!(
            format!("{e:#}").starts_with("the tests download nothing"),
            "{e:#}"
        );
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(
            said[0].starts_with(
                "macOS's first boot was cut short before its Data volume was ready: the VM is back \
                 as the restore left it for one more first boot (try 2 of 20), losing only what \
                 that boot wrote"
            ),
            "{}",
            said[0]
        );
        assert_eq!(
            std::fs::read(vm.dir.join(AUX_TRIMMED)).unwrap(),
            restored_aux
        );
        assert_eq!(
            std::fs::read_to_string(vm.dir.join(EACS_TRIES)).unwrap(),
            "1\n"
        );
        assert_eq!(std::fs::read(vm.disk()).unwrap(), b"the restored disk");
    }

    /// An arm64 VM's first boot that `stop` powers off before macOS made its Data volume says so
    /// in the VM's state ([`stop_first_boot`]). Where the restore kept no clone of its disk, as
    /// where the VM's file system makes no clones, the VM's next start gives up before QEMU runs,
    /// saying to restore the VM again, and puts nothing back: the disk and the auxiliary storage
    /// stay as that boot left them, the restore's other copies stay, and no boot is counted.
    #[test]
    fn a_first_boot_stopped_by_stop_gives_up_where_the_file_system_makes_no_clones() {
        use reims_restore::pipeline::{
            AUX_TRIMMED, EACS_AGAIN, EACS_AUX, EACS_DISK, EACS_ISC, EACS_TRIES,
        };
        use std::io::{Read as _, Seek as _, SeekFrom};
        let env = crate::testenv::Env::new("first-boot-stopped-no-clone");
        let (vm, t, n) = restored_vm(&env);
        std::fs::remove_file(vm.dir.join(EACS_DISK)).unwrap();
        let _qemu = stop_first_boot(&vm, &t, &n);
        // The first MiB of the disk's iBoot system container, which the boot wrote.
        let isc = |disk: &Path| {
            let mut f = std::fs::File::open(disk).unwrap();
            f.seek(SeekFrom::Start(t.isc().offset())).unwrap();
            let mut b = vec![0u8; 1 << 20];
            f.read_exact(&mut b).unwrap();
            b
        };
        let booted_isc = isc(&vm.disk());
        let booted_aux = std::fs::read(vm.dir.join(AUX_TRIMMED)).unwrap();
        let mut said = Vec::new();
        let e = start(&vm, arm64_mac(), true, &StartExtras::default(), &mut |s| {
            said.push(s.to_string())
        })
        .unwrap_err();
        let e = format!("{e:#}");
        assert!(
            e.contains(&format!(
                "macOS's first boot was cut short before its Data volume was ready, and {} holds no \
                 copy of the restored disk to start again from, which a restore keeps only where \
                 the file system makes clones: restore the VM again (reims-ctl delete t, then \
                 reims-ctl create t --ipsw)",
                vm.dir.display()
            )),
            "{e}"
        );
        assert!(said.is_empty(), "{said:?}");
        assert_eq!(isc(&vm.disk()), booted_isc);
        assert_eq!(std::fs::read(vm.dir.join(AUX_TRIMMED)).unwrap(), booted_aux);
        assert_ne!(booted_aux, std::fs::read(vm.dir.join(EACS_AUX)).unwrap());
        for c in [EACS_ISC, EACS_AUX] {
            assert!(vm.dir.join(c).is_file(), "{c}");
        }
        for c in [EACS_DISK, EACS_TRIES, EACS_AGAIN] {
            assert!(!vm.dir.join(c).exists(), "{c}");
        }
    }

    /// Only a first boot that macOS's own reset ended is finished. One that was ended otherwise,
    /// as macOS filled the Data volume it had just made, whose disk looks the same, starts again
    /// from the restore's copies, which stay: a stop, the window's close, a signal, a kill or a
    /// power cut, a reset from outside, a panic. A boot whose end no command saw is finished by the
    /// line QEMU itself wrote, whatever the library wrote after it, and so is one whose log is gone.
    #[test]
    fn only_a_first_boot_that_macos_ended_itself_is_finished() {
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC, EACS_TRIES, testkit};
        let reset = "2026-12-29T10:00:00Z qemu-system-aarch64: info: VM reset asked for: ";
        let guest = format!("{reset}guest-reset\n");
        let exit = "reims-vgpu: counts: rt-submit-barriers 5\n".repeat(4000);
        let trace = |n: u32| Some(format!("qemu_system_shutdown_request reason={n}\n"));
        for (how, lines, console, finished) in [
            ("its reset", Some(guest.clone() + &exit), "Darwin\n", true),
            ("a lost log", None, "", true),
            ("a stop", trace(2), "", false),
            ("the window's close", trace(5), "", false),
            ("a signal", trace(4), "", false),
            ("a kill or a power cut", Some(exit.clone()), "", false),
            (
                "another's reset",
                Some(format!("{reset}host-qmp-system-reset\n")),
                "",
                false,
            ),
            (
                "a panic",
                Some(guest.clone()),
                "panic(cpu 0 caller 0x1): why\n",
                false,
            ),
        ] {
            let env = crate::testenv::Env::new("first-boot-ends");
            let (vm, t, n) = restored_vm(&env);
            testkit::boot_by_eacs(&vm.dir, &t, &n);
            std::fs::create_dir_all(vm.logs_dir()).unwrap();
            std::fs::write(vm.serial_log(), console).unwrap();
            if let Some(lines) = lines {
                let head = "reims-ctl 0.1.0 started t at 2026-12-29 10:00:00 +0000\n#!/bin/sh\n\
                            exec qemu-system-aarch64 \\\n  -trace qemu_system_shutdown_request\n\
                            ----\n";
                std::fs::write(vm.qemu_log(), format!("{head}{lines}")).unwrap();
            }
            let mut said = Vec::new();
            let e = start(&vm, arm64_mac(), true, &StartExtras::default(), &mut |s| {
                said.push(s.to_string())
            })
            .unwrap_err();
            let e = format!("{e:#}");
            assert!(e.starts_with("the tests download nothing"), "{how}: {e}");
            let kept = [EACS_ISC, EACS_AUX].map(|f| vm.dir.join(f).exists());
            assert_eq!(kept, [!finished; 2], "{how}: {said:?}");
            assert_eq!(vm.dir.join(EACS_TRIES).exists(), !finished, "{how}");
            let says = match finished {
                true => crate::first_boot::FINISHED,
                false => "macOS's first boot was cut short before its Data volume was ready",
            };
            assert!(said[0].starts_with(says), "{how}: {said:?}");
        }
    }

    /// A start of an arm64 VM whose first boot runs, as an older reims-ctl's QEMU, which serves
    /// no socket for a waiter, stays running in Ambrosia after that boot, refuses before it
    /// finishes anything, naming the stop that lets its next start finish that boot.
    #[test]
    fn a_start_of_a_first_boot_that_runs_finishes_nothing() {
        use reims_restore::pipeline::{EACS_AGAIN, EACS_AUX, EACS_DISK, EACS_ISC, EACS_TRIES};
        let env = crate::testenv::Env::new("first-boot-runs");
        let (vm, t, n) = restored_vm(&env);
        reims_restore::pipeline::testkit::boot_by_eacs(&vm.dir, &t, &n);
        let f = FakeQemu::of(vm.clone(), "running", false, &[]);
        let p = pid(&f.vm).expect("the test QEMU's pid");
        let e = start(&vm, arm64_mac(), true, &StartExtras::default(), &mut |_| {}).unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            format!(
                "t already runs (pid {p}), in its first boot: once that boot has reset it into its \
                 firmware (Ambrosia's \"can't read the boot objects\"), stop it (reims-ctl stop \
                 t), and its next start finishes that boot"
            )
        );
        for c in [EACS_ISC, EACS_AUX, EACS_DISK] {
            assert!(vm.dir.join(c).is_file(), "{c}");
        }
        for c in [EACS_TRIES, EACS_AGAIN] {
            assert!(!vm.dir.join(c).exists(), "{c}");
        }
    }

    /// A QMP socket's directory is made the user's alone, and one others may write into is
    /// refused: one made 0755 by an earlier reims-ctl is taken as it is
    #[cfg(unix)]
    #[test]
    fn a_qmp_socket_directory_others_may_write_into_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let d = std::env::temp_dir().join(format!("reims-ctl-private-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let new = d.join("made");
        private_dir(&new).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&new), 0o700);
        let earlier = d.join("earlier");
        std::fs::create_dir(&earlier).unwrap();
        std::fs::set_permissions(&earlier, std::fs::Permissions::from_mode(0o755)).unwrap();
        private_dir(&earlier).unwrap();
        let open = d.join("open");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o777)).unwrap();
        let refused = private_dir(&open);
        let file = d.join("file");
        std::fs::write(&file, "").unwrap();
        let not_dir = private_dir(&file);
        let _ = std::fs::remove_dir_all(&d);
        assert!(refused.is_err(), "{refused:?}");
        assert!(not_dir.is_err(), "{not_dir:?}");
    }

    /// A stop timeout of 0 is no limit, as an SSH port of 0 is no forward: stop asks QMP whether
    /// QEMU paused the VM, then asks the guest to shut down, waits for it and powers nothing off.
    /// Where nothing reaches the guest, it ends with an error rather than wait for good.
    #[test]
    fn a_stop_timeout_of_0_waits_for_the_guest() {
        let d = std::env::temp_dir().join(format!("reims-ctl-stop-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        // A directory of its own: where its path is too long for its QMP socket, the socket in
        // the runtime directory is named for that directory (vm::qmp_socket_in), which no other
        // test's VM has.
        let config = format!(
            r#"
            name = "stop-{}"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            stop_timeout_secs = 0
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
            std::process::id()
        );
        let vm = Vm {
            dir: d.clone(),
            config: toml::from_str(&config).unwrap(),
        };
        let qemu = || test_qemu(&vm.pidfile());
        let mut running = qemu();
        // Outside the VM's directory on Windows, as every VM's (vm::qmp_socket_outside).
        std::fs::create_dir_all(vm.qmp_socket().parent().unwrap()).unwrap();
        let asked = crate::testenv::fake_qmp(&vm.qmp_socket(), |_| json!({ "return": {} }));
        let (tx, rx) = std::sync::mpsc::channel();
        let stopping = {
            let vm = vm.clone();
            std::thread::spawn(move || {
                stop(&vm, false, vm.config.stop_timeout(), |s| {
                    let _ = tx.send(s.to_string());
                })
            })
        };
        let until = Instant::now() + Duration::from_secs(8);
        while asked.lock().unwrap().len() < 2 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_secs(1));
        let commands = asked.lock().unwrap().clone();
        let waited = alive(running.id() as i32);
        // The guest shuts down.
        let _ = running.kill();
        let _ = running.wait();
        let stopped = stopping.join().unwrap();
        let steps: Vec<String> = rx.try_iter().collect();

        std::fs::remove_file(vm.qmp_socket()).unwrap();
        let mut running = qemu();
        let unreached = stop(&vm, false, vm.config.stop_timeout(), |_| {});
        let _ = running.kill();
        let _ = running.wait();
        std::fs::remove_dir_all(&d).unwrap();

        assert_eq!(commands, ["query-status", "send-key"]);
        assert!(waited);
        stopped.unwrap();
        assert_eq!(
            steps.last().map(String::as_str),
            Some("shut down"),
            "{steps:?}"
        );
        let e = format!("{:#}", unreached.unwrap_err());
        assert!(e.ends_with("a forced stop powers it off"), "{e}");
    }

    /// A stop of a running VM whose control socket is gone, as after a cleaner of temporary files
    /// took it, ends with an error before its timeout and leaves the VM running, where it once
    /// waited the timeout out and powered off a guest it had asked nothing. A forced stop powers
    /// it off.
    #[test]
    fn a_stop_of_a_vm_whose_socket_is_gone_powers_nothing_off() {
        let f = FakeQemu::new("stop-no-socket", "running", false);
        std::fs::remove_file(f.vm.qmp_socket()).unwrap();
        let p = pid(&f.vm).unwrap();
        let mut steps = Vec::new();
        let timeout = Some(SOCKET_WAIT + Duration::from_secs(3));
        let refused = stop(&f.vm, false, timeout, |s| steps.push(s.to_string()));
        // Not `alive`: a child that ended and is not waited for still has its pid.
        let ended = f.qemu.lock().unwrap().as_mut().unwrap().try_wait().unwrap();
        assert_eq!((ended, steps), (None, Vec::<String>::new()));
        let e = format!("{:#}", refused.unwrap_err());
        assert!(
            e.contains("its control socket") && e.contains("is gone"),
            "{e}"
        );
        assert!(e.contains("Shut macOS down from inside it"), "{e}");
        let mut qemu = f.qemu.lock().unwrap().take().unwrap();
        let reaped = std::thread::spawn(move || qemu.wait());
        stop(&f.vm, true, None, |_| {}).unwrap();
        reaped.join().unwrap().unwrap();
        assert!(!alive(p));
    }

    /// A stop whose keys do not reach the guest says so, and why, with every cause: where QEMU
    /// does not answer on its QMP socket, as while another program's client is connected to it
    /// (qmp.rs), that, not the OS's bare EAGAIN, which is all a user's stop printed
    /// ("Resource temporarily unavailable (os error 11)"); where nothing listens there, the
    /// connect's error after the socket's path.
    #[test]
    fn a_stop_whose_keys_do_not_reach_the_guest_says_why() {
        let dir = crate::testenv::SocketDir::new("stop-unanswered");
        let sock = dir.0.join("qmp.sock");
        // A QEMU's socket while another client is connected to it: it accepts no other.
        let _held = crate::os::UnixListener::bind(&sock).unwrap();
        let t = Duration::from_millis(200);
        let unanswered = qmp::Qmp::connect(&sock, t).err();
        let none = dir.0.join("none.sock");
        let refused = qmp::Qmp::connect(&none, t).err();
        let unanswered = keys_unsent(&unanswered.unwrap());
        let refused = keys_unsent(&refused.unwrap());
        assert_eq!(
            unanswered,
            format!(
                "Control-Option-Command-Power did not reach the guest: QEMU did not answer on {} \
                 in 0.2 s: QEMU answers one QMP client at a time, and no other while a program \
                 stays connected to that socket",
                sock.display()
            )
        );
        let lead = format!(
            "Control-Option-Command-Power did not reach the guest: connect to {}: ",
            none.display()
        );
        assert!(
            refused.starts_with(&lead) && refused.len() > lead.len(),
            "{refused}"
        );
    }

    /// A QEMU that does not answer is said to, and ended at once, where a stop once waited for the
    /// `quit` it did not take.
    #[cfg(unix)]
    #[test]
    fn a_qemu_that_does_not_answer_is_ended_without_a_wait_for_its_quit() {
        let dir = crate::testenv::SocketDir::new("stop-stands");
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#;
        let vm = Vm {
            dir: dir.0.clone(),
            config: toml::from_str(config).unwrap(),
        };
        let _stands = crate::os::UnixListener::bind(vm.qmp_socket()).unwrap();
        let mut qemu = test_qemu(&vm.pidfile());
        let p = qemu.id() as i32;
        // Collected as it ends, as init does: macOS counts it as running until then.
        let ended = std::thread::spawn(move || qemu.wait());
        let mut steps = Vec::new();
        let started = Instant::now();
        let stopped = power_off(&vm, p, &mut |s: &str| steps.push(s.to_string()));
        let took = started.elapsed();
        stopped.unwrap();
        ended.join().unwrap().unwrap();
        assert_eq!(steps, [UNANSWERED, "powered off (SIGTERM)"]);
        assert!(took < crate::os::QUIT_WAIT, "{took:?}");
    }

    /// A stop of a VM whose QEMU ended, and whose pid another program has since, takes the VM for
    /// off, and leaves that program alone.
    #[test]
    fn a_stop_ends_no_other_program_that_has_qemu_s_pid() {
        let f = FakeQemu::new("stop-reused", "running", false);
        let mut q = f.qemu.lock().unwrap().take().unwrap();
        let _ = q.kill();
        let _ = q.wait();
        // A program that names another VM's pid file has the pid.
        let theirs = f.vm.pidfile().with_file_name("another.pid");
        let mut other = test_qemu(&theirs);
        let other_pid = other.id() as i32;
        std::fs::write(f.vm.pidfile(), other_pid.to_string()).unwrap();
        let mut steps = Vec::new();
        let mut say = |s: &str| steps.push(s.to_string());
        let stopped = power_off(&f.vm, other_pid, &mut say);
        // A stop that had looked before the pid was given away, where nothing holds the process.
        let looked = Qemu {
            kept: false,
            ..Qemu::of(&f.vm, other_pid)
        };
        for end in crate::os::ENDS {
            looked.end(end);
        }
        let again = (looked.ended(), looked.power_off(&f.vm, &mut say));
        // What a signal does, it does at once.
        std::thread::sleep(Duration::from_millis(300));
        let runs_on = other.try_wait().unwrap().is_none();
        let _ = other.kill();
        let _ = other.wait();
        stopped.unwrap();
        again.1.unwrap();
        assert!(runs_on && again.0);
        assert_eq!(steps, ["powered off", "powered off"]);
    }

    /// The QEMU a stop holds stays the one it was: once that has ended, it is no other process
    /// that a later signal could reach.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_held_qemu_that_ended_is_no_other_process() {
        let f = FakeQemu::new("stop-held", "running", false);
        let mut q = f.qemu.lock().unwrap().take().unwrap();
        let held = Qemu::of(&f.vm, q.id() as i32);
        assert!(held.kept && !held.ended());
        let _ = q.kill();
        let _ = q.wait();
        assert!(held.ended());
        for end in crate::os::ENDS {
            held.end(end);
        }
    }

    /// An x86-64 VM with an installer has install steps, which name the disk to erase as Disk
    /// Utility names it on the disk's controller, and on NVMe and virtio install there as on
    /// SATA; on SATA, with no image to read its size from, as one of several.
    #[test]
    fn install_steps_name_the_disk_on_its_controller() {
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            installer = "installer.img"
        "#;
        let mut vm = Vm {
            dir: "/vms/t".into(),
            config: toml::from_str(config).unwrap(),
        };
        let steps = install_steps(&vm).unwrap();
        assert!(steps.starts_with("To install macOS, start t:"), "{steps}");
        assert!(
            steps.contains(
                "erase the VM's disk (one of the QEMU HARDDISK Media; the others are the installer and \
                 OpenCore's) as APFS"
            ),
            "{steps}"
        );
        let q = vm.config.q35.as_mut().unwrap();
        q.disk_controller = Some(DiskController::Nvme);
        let steps = install_steps(&vm).unwrap();
        assert!(steps.starts_with("To install macOS, start t:"), "{steps}");
        assert!(
            steps.contains("erase the VM's disk (QEMU NVMe Ctrl Media) as APFS"),
            "{steps}"
        );
        assert!(!steps.contains("--disk-controller"), "{steps}");
        vm.config.q35.as_mut().unwrap().disk_controller = Some(DiskController::Virtio);
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains("erase the VM's disk (Apple Inc. VirtIO Block Media) as APFS"),
            "{steps}"
        );
        vm.config.q35.as_mut().unwrap().installer = None;
        assert_eq!(install_steps(&vm), None);
    }

    /// A disk with an APFS volume on it, as a create makes a new one, is installed onto as it is.
    #[test]
    fn install_steps_erase_no_disk_that_is_formatted() {
        let env = crate::testenv::Env::new("install-steps-formatted");
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            installer = "installer.img"
        "#;
        let vm = Vm {
            dir: env.root.clone(),
            config: toml::from_str(config).unwrap(),
        };
        // Too small for a partition, then one a create makes.
        crate::new_disk::make(&vm.disk(), 64 << 20).unwrap();
        assert!(install_guide(&vm).unwrap().erase.is_some());
        std::fs::remove_file(vm.disk()).unwrap();
        crate::new_disk::make(&vm.disk(), 64 << 30).unwrap();
        assert_eq!(install_guide(&vm).unwrap().erase, None);
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains("into macOS Recovery. Pick Reinstall macOS. Once macOS is installed"),
            "{steps}"
        );
    }

    /// On SATA, where Disk Utility names OpenCore's image, the installer and the host's disks
    /// QEMU HARDDISK Media as it names the VM's disk, the install steps name the disk by its size
    /// in whole decimal GB, as the largest where it is, and say what the others are; on NVMe and
    /// virtio its name alone is the disk's.
    #[test]
    fn install_steps_name_the_sata_disk_by_its_size() {
        let env = crate::testenv::Env::new("install-steps-sata");
        let qcow2 = |name: &str, bytes: u64| {
            let mut h = vec![0u8; 32];
            h[..4].copy_from_slice(b"QFI\xfb");
            h[7] = 3;
            h[24..32].copy_from_slice(&bytes.to_be_bytes());
            std::fs::write(env.root.join(name), h).unwrap();
        };
        let raw = |name: &str, bytes: u64| {
            let f = std::fs::File::create(env.root.join(name)).unwrap();
            reims_restore::sys::set_len(&f, bytes).unwrap();
        };
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            installer = "installer.img"
        "#;
        let mut vm = Vm {
            dir: env.root.clone(),
            config: toml::from_str(config).unwrap(),
        };
        // A new VM's: the default 128 GiB disk, which Disk Utility shows as 137.44 GB.
        qcow2("disk.qcow2", 128 << 30);
        qcow2("opencore.qcow2", 64 << 20);
        raw("installer.img", 16 << 20);
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains(
                "Open Disk Utility, erase the VM's disk (the largest QEMU HARDDISK Media, about 137 GB; the \
                 others are the installer and OpenCore's) as APFS and quit Disk Utility."
            ),
            "{steps}"
        );
        // A disk smaller than another of them: its size alone.
        qcow2("disk.qcow2", 1 << 30);
        qcow2("opencore.qcow2", 2 << 30);
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains(
                "erase the VM's disk (the QEMU HARDDISK Media of about 1 GB; the others are the installer \
                 and OpenCore's) as APFS"
            ),
            "{steps}"
        );
        // The host's disks, whose sizes are not read, are QEMU HARDDISK Media too.
        qcow2("disk.qcow2", 256 << 30);
        qcow2("opencore.qcow2", 64 << 20);
        vm.config.host_disks = vec![crate::vm::HostDiskChoice {
            path: "/dev/disk/by-id/ata-x".into(),
            name: String::new(),
        }];
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains(
                "erase the VM's disk (the QEMU HARDDISK Media of about 275 GB; the others are the \
                 installer, OpenCore's and the host's disks the VM is given) as APFS"
            ),
            "{steps}"
        );
        // NVMe and virtio: the disk's own name, as before.
        vm.config.q35.as_mut().unwrap().disk_controller = Some(DiskController::Nvme);
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains("erase the VM's disk (QEMU NVMe Ctrl Media) as APFS"),
            "{steps}"
        );
        vm.config.q35.as_mut().unwrap().disk_controller = Some(DiskController::Virtio);
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains("erase the VM's disk (Apple Inc. VirtIO Block Media) as APFS"),
            "{steps}"
        );
    }

    /// An x86-64 VM's install steps end with ejecting the installer, which the VM need not stop
    /// for.
    #[test]
    fn install_steps_end_with_ejecting_the_installer() {
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            installer = "installer.img"
        "#;
        let vm = Vm {
            dir: "/vms/t".into(),
            config: toml::from_str(config).unwrap(),
        };
        let end = "Once macOS is installed, eject the installer (reims-ctl eject t). The VM can \
                   keep running: the installer goes at its next start.";
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.ends_with(end) && !steps.contains("error mode") && !steps.contains("--network"),
            "{steps}"
        );
    }

    /// A VM whose disk holds macOS with its installer still attached is told of the installer at
    /// each start; one with a new disk, or one that doesn't read, is told nothing.
    #[test]
    fn an_installed_vm_is_told_of_the_installer_left_attached() {
        let env = crate::testenv::Env::new("installer-left");
        let more = "installer = \"/isos/BaseSystem.img\"\n";
        let mut vm = sata_era_vm(&env.root.join("old"), more);
        vm.config.disk_format = ImageFormat::Raw;
        std::fs::write(vm.disk(), vec![0u8; 1 << 16]).unwrap();
        assert_eq!(left_installer(&vm), None);
        crate::macos::tests::macos_disk(&vm.disk(), "26.7.2", "25G332");
        let told = prepare(&mut vm, &mut |_| {});
        let line = "old holds macOS, and its installer is still attached: once the install is \
                    done, reims-ctl eject old takes it out at the next start";
        assert!(told.iter().any(|w| w == line), "{told:?}");
        std::fs::remove_file(vm.disk()).unwrap();
        assert_eq!(left_installer(&vm), None);
    }

    /// An offline installer's steps say to install with the network off, before the VM starts,
    /// and that it is on again with the installer ejected, which the VM need not stop for; with
    /// the network already off, as a create makes it, only the second.
    #[test]
    fn offline_install_steps_install_with_the_network_off() {
        let config = r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            installer = "macos-26.6.2-offline-installer.img"
        "#;
        let mut vm = Vm {
            dir: "/vms/t".into(),
            config: toml::from_str(config).unwrap(),
        };
        // True of a VM that already runs too, as after `create --offline --start`.
        let off = "install with the VM's network off (reims-ctl set t --network false, or Network \
                   in its edit form; its next start has it off)";
        let on = "eject the installer (reims-ctl eject t), which turns its network back on. The \
                  VM can keep running: the installer goes, and the network comes back, at its next \
                  start.";
        let steps = install_steps(&vm).unwrap();
        assert!(
            steps.contains(off)
                && steps.find(off) < steps.find("To install macOS, start t")
                && steps.ends_with(on),
            "{steps}"
        );
        vm.config.network.enabled = false;
        let steps = install_steps(&vm).unwrap();
        assert!(
            !steps.contains("--network false") && steps.ends_with(on),
            "{steps}"
        );
    }

    /// The system disk's list of what starts read is `disk.starts` in the VM's directory, so it
    /// goes where the VM goes, and only on a controller whose device QEMU has `read-ahead` for:
    /// another QEMU ends at its start on the option.
    #[test]
    fn the_list_of_what_starts_read_is_in_the_vms_directory() {
        let env = crate::testenv::Env::new("starts");
        let mut vm = sata_era_vm(&env.root.join("old"), "");
        // One that reads ahead for NVMe alone, and an older one.
        let help = "#!/bin/sh\necho '  serial=<str>'\n";
        let ahead = format!("{help}[ \"$2\" != nvme,help ] || echo '  read-ahead=<str>'\n");
        let ahead = crate::testenv::program(&env.root.join("ahead"), &ahead);
        let older = crate::testenv::program(&env.root.join("older"), help);
        let mut on = |controller, qemu: &Path| {
            vm.config.q35.as_mut().unwrap().disk_controller = Some(controller);
            starts(&vm, qemu)
        };
        let list = env.root.join("old").join("disk.starts");
        assert_eq!(on(DiskController::Nvme, &ahead), Some(list));
        assert_eq!(on(DiskController::Virtio, &ahead), None);
        assert_eq!(on(DiskController::Ahci, &ahead), None);
        assert_eq!(on(DiskController::Nvme, &older), None);
    }

    /// The tablet holds moves only for a guest whose CPU is emulated, and only of a QEMU whose
    /// tablet can: an older one, or another the user names, ends at its start on the setting.
    #[test]
    fn a_tablet_that_cannot_hold_moves_is_not_asked_to() {
        use crate::host::{Arch, Os};
        let env = crate::testenv::Env::new("tablet-holds");
        let older = "#!/bin/sh\necho '  head=<uint32>  -  (default: 0)'\n";
        let holds = format!(
            "{older}echo '  move-hold-us=<uint32>  -  (default: 0)'\necho $* >> $0.asked\n"
        );
        let holds = crate::testenv::program(&env.root.join("holds"), &holds);
        let older = crate::testenv::program(&env.root.join("older"), older);
        let none = env.root.join("none");
        let on = |os, arch| Host { os, arch };
        let arm = Profile::VmappleArm64;
        for os in [Os::Linux, Os::Windows] {
            let x86 = on(os, Arch::X86_64);
            assert!(tablet_holds(arm, x86, None, &holds));
            assert!(!tablet_holds(arm, x86, None, &older));
            assert!(!tablet_holds(arm, x86, None, &none));
        }
        let asked = || std::fs::read_to_string(env.root.join("holds.asked")).unwrap();
        let before = asked();
        assert_eq!(before.trim(), "-device usb-vmapple-tablet,help");
        for (profile, host, engine) in [
            (arm, on(Os::Linux, Arch::X86_64), Some("swift")),
            (arm, on(Os::Mac, Arch::Aarch64), None),
            (arm, on(Os::Linux, Arch::Aarch64), None),
            (Profile::Q35X86_64, on(Os::Linux, Arch::X86_64), None),
        ] {
            assert!(!tablet_holds(profile, host, engine, &holds));
        }
        assert_eq!(asked(), before);
    }

    /// The settings of an x86-64 VM as a reims-ctl from before NVMe was the default wrote them,
    /// with no disk controller, in `dir`, with `more` at the end of its `[q35]` table.
    fn sata_era_vm(dir: &Path, more: &str) -> Vm {
        std::fs::create_dir_all(dir).unwrap();
        let config = format!(
            "name = \"old\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
             disk = \"disk.qcow2\"\ndisk_format = \"qcow2\"\n\n[q35]\nopencore = \"opencore.qcow2\"\n\
             firmware_code = \"OVMF_CODE.fd\"\nfirmware_vars = \"OVMF_VARS.fd\"\ndisk_port = 3\n{more}"
        );
        std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
        Vm::load(dir).unwrap()
    }

    fn settings(vm: &Vm) -> String {
        std::fs::read_to_string(vm.dir.join(crate::vm::CONFIG_FILE)).unwrap()
    }

    /// What a start's preparation told of a move of the disk to NVMe.
    fn moved_lines(vm: &mut Vm) -> Vec<String> {
        let mut said = Vec::new();
        prepare(vm, &mut |s| said.push(s.to_string()));
        said.retain(|s| s.contains("NVMe"));
        said
    }

    /// A start of a VM whose settings name no disk controller, as a VM made before NVMe was the
    /// default has, moves its disk from SATA to NVMe: its settings name NVMe before QEMU starts,
    /// one line says so and how to move it back, and the next start moves nothing. A start that
    /// fails after the move leaves the settings naming NVMe.
    #[test]
    fn a_start_moves_a_disk_named_by_no_controller_to_nvme_once() {
        let env = crate::testenv::Env::new("nvme-move");
        let mut vm = sata_era_vm(&env.root.join("old"), "");
        assert!(!settings(&vm).contains("disk_controller"));
        assert_eq!(
            moved_lines(&mut vm),
            [
                "its disk moves from SATA to NVMe, as a new VM's is, and its settings now name \
                 NVMe: reims-ctl set old --disk-controller ahci moves it back"
            ]
        );
        assert!(
            settings(&vm).contains("\ndisk_controller = \"nvme\"\n"),
            "{}",
            settings(&vm)
        );
        let q = vm.config.q35.as_ref().unwrap();
        assert_eq!(q.disk_controller, Some(DiskController::Nvme));
        // The next start moves nothing, and says nothing of it.
        let before = settings(&vm);
        let mut again = Vm::load(&vm.dir).unwrap();
        assert!(moved_lines(&mut again).is_empty());
        assert_eq!(settings(&vm), before);
        // A start that fails after the move (here, with no disk) leaves it on NVMe.
        let mut fresh = sata_era_vm(&env.root.join("failing"), "");
        assert_eq!(moved_lines(&mut fresh).len(), 1);
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let e = start(&fresh, linux, true, &StartExtras::default(), &mut |_| {}).unwrap_err();
        assert!(format!("{e:#}").contains("is missing"), "{e:#}");
        let q = Vm::load(&fresh.dir).unwrap().config.q35.unwrap();
        assert_eq!(q.disk_controller, Some(DiskController::Nvme));
    }

    /// A VM whose settings name no disk controller stays on SATA while an installer is attached,
    /// its settings as they were, and moves at the first start after the installer is ejected;
    /// one whose settings name SATA stays there.
    #[test]
    fn an_installer_or_sata_chosen_keeps_the_disk_on_sata() {
        let env = crate::testenv::Env::new("nvme-kept");
        let mut vm = sata_era_vm(
            &env.root.join("installing"),
            "installer = \"/isos/BaseSystem.img\"\n",
        );
        let before = settings(&vm);
        assert!(moved_lines(&mut vm).is_empty());
        assert_eq!(settings(&vm), before);
        assert_eq!(vm.config.q35.as_ref().unwrap().disk_controller, None);
        vm.config.q35.as_mut().unwrap().installer = None;
        vm.save().unwrap();
        assert_eq!(moved_lines(&mut vm).len(), 1);
        assert!(settings(&vm).contains("disk_controller = \"nvme\"\n"));
        // SATA chosen, as `set --disk-controller ahci` and the edit form save it.
        let mut vm = sata_era_vm(&env.root.join("sata"), "disk_controller = \"ahci\"\n");
        let before = settings(&vm);
        assert!(moved_lines(&mut vm).is_empty());
        assert_eq!(settings(&vm), before);
        let q = vm.config.q35.as_ref().unwrap();
        assert_eq!(q.disk_controller, Some(DiskController::Ahci));
    }

    /// An arm64 VM's command attaches its trimmed auxiliary storage, which a start makes from its
    /// `aux.img` where it has none ([`trim_aux`]): the command makes it the same way, so it runs
    /// before a first start, and keeps one the guest has written its NVRAM into.
    #[test]
    fn the_command_of_an_arm64_vm_makes_its_trimmed_auxiliary_storage() {
        let env = crate::testenv::Env::new("aux-command");
        let dir = env.root.join("a64");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(crate::vm::CONFIG_FILE),
            "name = \"a64\"\nprofile = \"vmapple-arm64\"\ncpus = 4\nmemory_mib = 8192\n\
             disk = \"disk.img\"\ndisk_format = \"raw\"\n\n[vmapple]\naux = \"aux.img\"\n\
             ecid = \"0x7\"\n",
        )
        .unwrap();
        let mut vm = Vm::load(&dir).unwrap();
        vm.config.graphics = Some(Graphics::ReimsVgpu);
        vm.config.audio.enabled = false;
        let aux: Vec<u8> = (0..AUX_HEADER + 4096).map(|i| (i % 251) as u8).collect();
        std::fs::write(dir.join("aux.img"), &aux).unwrap();
        let mac = Host {
            os: Os::Mac,
            arch: crate::host::Arch::Aarch64,
        };
        let trimmed = vm.aux_trimmed();
        assert!(!trimmed.exists());
        let inv = invocation_for_print(&vm, mac, false).unwrap();
        let pflash = format!(
            "file={},if=pflash,format=raw",
            qemu::opt(&trimmed.to_string_lossy())
        );
        assert!(inv.args.contains(&pflash), "{:?}", inv.args);
        assert_eq!(std::fs::read(&trimmed).unwrap(), &aux[AUX_HEADER..]);
        std::fs::write(&trimmed, b"nvram").unwrap();
        invocation_for_print(&vm, mac, false).unwrap();
        assert_eq!(std::fs::read(&trimmed).unwrap(), b"nvram");
    }

    /// The command a VM whose settings name no disk controller is shown (`reims-ctl command`) is
    /// the one its next start runs, with the disk on NVMe, saying so, though only the start
    /// saves it; with an installer attached, the disk stays on SATA. The host's disks it is given
    /// take the AHCI ports the disk leaves: with three, the third moves from port 5 to port 3.
    #[test]
    fn the_command_of_a_vm_naming_no_controller_has_the_disk_its_start_moves() {
        let env = crate::testenv::Env::new("nvme-command");
        let mut vm = sata_era_vm(&env.root.join("old"), "");
        vm.config.host_disks = ["ata-A_1", "ata-B_2", "ata-C_3"]
            .map(|d| crate::vm::HostDiskChoice {
                path: Path::new("/dev/disk/by-id").join(d),
                name: String::new(),
            })
            .to_vec();
        vm.save().unwrap();
        let before = settings(&vm);
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let disk_devices = |vm: &Vm| -> Vec<String> {
            let a = invocation_for_print(vm, linux, false).unwrap().args;
            (a.iter())
                .filter(|x| x.contains("drive=disk") || x.contains("drive=hostdisk"))
                .cloned()
                .collect()
        };
        assert_eq!(
            disk_devices(&vm),
            [
                "nvme,drive=disk,serial=reims-ctl,addr=0xa",
                "ide-hd,bus=sata.0,drive=hostdisk0",
                "ide-hd,bus=sata.1,drive=hostdisk1",
                "ide-hd,bus=sata.3,drive=hostdisk2",
            ]
        );
        let comment = crate::cli::script_comment(&vm, false);
        assert!(
            comment.contains("reims-ctl start moves the disk from SATA to NVMe"),
            "{comment}"
        );
        assert_eq!(settings(&vm), before);
        // Its start runs the same.
        let mut started = Vm::load(&vm.dir).unwrap();
        assert_eq!(moved_lines(&mut started).len(), 1);
        assert_eq!(disk_devices(&started), disk_devices(&vm));
        assert!(!crate::cli::script_comment(&started, false).contains("NVMe"));
        // With an installer attached, the disk stays on SATA, port 3, and the third disk on 5.
        vm.config.q35.as_mut().unwrap().installer = Some("/isos/BaseSystem.img".into());
        assert_eq!(
            disk_devices(&vm),
            [
                "ide-hd,bus=sata.3,drive=disk,rotation_rate=1",
                "ide-hd,bus=sata.0,drive=hostdisk0",
                "ide-hd,bus=sata.1,drive=hostdisk1",
                "ide-hd,bus=sata.5,drive=hostdisk2",
            ]
        );
        assert!(!crate::cli::script_comment(&vm, false).contains("NVMe"));
    }
}
