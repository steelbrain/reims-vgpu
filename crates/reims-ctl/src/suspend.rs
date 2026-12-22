//! A VM suspended to disk: `reims-ctl suspend` pauses a running VM, has QEMU write its whole
//! state (its RAM, its devices and its GPU's memory) into the VM's directory and ends QEMU, and
//! the VM's next start brings it back where it was instead of booting it. Nothing in the guest
//! takes part, and no setting asks for it.
//!
//! What it keeps, in the VM's directory:
//! - `suspended/`: QEMU's migration stream, `state`, and its record, `suspended.toml`, with the
//!   command the VM ran on. The state holds all the guest's memory, open documents and keys
//!   among it: the directory is the user's alone (0700) and so is the file (0600), from before
//!   its first byte, no log or report takes either, and both go once the VM is back.
//! - `suspended-qemu/`: the QEMU the VM ran on, its build's whole directory (hard links where the
//!   file system makes them, else copies) and its device's option ROM. Another build of the
//!   library refuses the state, so an update of reims-ctl, which replaces QEMU, leaves the way
//!   back whole. A VM brought back runs on it, and the VM's next boot removes it.
//!
//! A suspend builds `suspended.part/` and renames it into place last, once the state and the
//! record are on the disk; QEMU quits after that. Any failure before the rename removes it and
//! lets the guest run on, so a suspend either ends with the VM off and its state whole, or
//! leaves the VM as it was. A host that dies in the middle leaves the part, which the next start
//! removes as it boots the VM, as after a power cut.
//!
//! A state is loaded once: a guest run twice from it, its disk moved on in between, would destroy
//! its file systems. A start loads it into a QEMU that stands still, renames the directory to
//! `suspended.used/` once every byte of it is back, and only then lets the guest run. A load that
//! fails keeps the state whole. For the same reason the record holds the size and the time of
//! last change of each of the VM's files, and a start refuses a state whose files changed; and
//! while a VM is suspended, what would change them, or its settings, is refused
//! ([`refuse_saved`]).

use crate::host::{Host, Profile};
use crate::qmp::Qmp;
use crate::runtime;
use crate::vm::Vm;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// A suspended VM's state and its record, in the VM's directory.
const DIR: &str = "suspended";
/// The same while a suspend writes it.
const PART: &str = "suspended.part";
/// The same once a start has loaded it, until it is removed.
const USED: &str = "suspended.used";
/// The QEMU a suspended VM ran on, in the VM's directory.
const QEMU: &str = "suspended-qemu";
/// QEMU's migration stream, in [`DIR`].
const STATE: &str = "state";
/// The record, in [`DIR`].
const RECORD: &str = "suspended.toml";
/// The version of the record a suspend writes, and the one a start reads.
const RECORD_VERSION: u32 = 1;

/// What a user of the suspended `vm` is told before they rely on it: only the same graphics driver
/// gives the guest its graphics memory again. Mesa's for AMD cards names itself by its version
/// alone (measured: `driverUUID` "AMD-MESA-DRV" and `driverVersion` 26.3.2 of the package
/// 26.3.2-arch3.2), so a distribution's rebuild of one version is still the same; Intel's may
/// name its build, which any update of the system can change. An update of reims-ctl does not
/// matter: the VM comes back on the QEMU it ran on, which is kept ([`keep_qemu`]).
pub fn before_an_update(vm: &Vm) -> String {
    let amd = matches!(vm.config.gpu.selected(), Ok(Some((0x1002, _))));
    let what = if amd {
        "graphics driver"
    } else {
        "graphics driver or its system"
    };
    format!(
        "Do that before you update this computer's {what}: after an update it can't be brought \
         back, only booted fresh, and what was unsaved in its open apps is lost"
    )
}

/// The graphics device's property that says why a save asked now would be refused, "" where it
/// would not.
const SNAPSHOT_REFUSAL: &str = "snapshot-refusal";

/// How long QEMU has to answer QMP while it saves or loads: it answers nothing while the device
/// writes or reads the GPU's memory, gigabytes of it on a slow disk.
const QMP_WAIT: Duration = Duration::from_secs(900);

/// How often a save or a load asks QEMU how it stands.
const LOOK: Duration = Duration::from_millis(100);

/// How often a save says how far it is.
const TELL: Duration = Duration::from_secs(3);

/// What a suspended VM's state needs beside the guest's RAM: the device's memory QEMU saves
/// (BAR 2, 1 GiB) and as much again for the GPU's memory and to spare.
const BESIDE_RAM_MIB: u64 = 2048;

/// A suspended VM's record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Record {
    /// [`RECORD_VERSION`].
    version: u32,
    /// When it was suspended, in the host's local time.
    suspended: String,
    /// The QEMU to run, in [`QEMU`] where its build's directory was kept.
    program: PathBuf,
    /// Its arguments, as the VM ran on but for the host's USB devices, which are given to the
    /// guest again once it is back.
    args: Vec<String>,
    /// The guest's TSC in Hz, 0 where QEMU gave none: the guest was told it is constant, so the
    /// VM comes back on a host that can give it the same.
    tsc_frequency: u64,
    /// Whether the VM ran with no window.
    headless: bool,
    /// The length of [`STATE`].
    state_bytes: u64,
    /// The VM's files as they were.
    files: Vec<Stamp>,
}

impl Record {
    /// Refuses a record whose command names a file that is not there: its QEMU could not start.
    fn names_what_is_there(&self) -> Result<()> {
        if !self.program.is_file() {
            bail!(
                "the QEMU it ran on, {}, is no longer there",
                crate::paths::tilde(&self.program)
            );
        }
        if let Some(gone) = files_named(&self.args).iter().find(|f| !f.exists()) {
            bail!(
                "a file it ran on, {}, is no longer there",
                crate::paths::tilde(gone)
            );
        }
        Ok(())
    }
}

/// One of the VM's files, as it was when the VM was suspended.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Stamp {
    path: PathBuf,
    bytes: u64,
    /// Its time of last change, in nanoseconds since 1970.
    changed_ns: u64,
}

impl Stamp {
    fn of(path: &Path) -> Result<Stamp> {
        let read = || -> Result<Stamp> {
            let m = std::fs::metadata(path)?;
            let changed = m.modified()?.duration_since(std::time::UNIX_EPOCH)?;
            Ok(Stamp {
                path: path.to_path_buf(),
                bytes: m.len(),
                changed_ns: u64::try_from(changed.as_nanos())?,
            })
        };
        read().with_context(|| format!("read {}", crate::paths::tilde(path)))
    }
}

/// Whether `vm` is suspended: its next start brings it back.
pub fn saved(vm: &Vm) -> bool {
    vm.dir.join(DIR).is_dir()
}

/// Since when `vm` is suspended, where it is.
pub fn since(vm: &Vm) -> Option<String> {
    saved(vm).then(|| match read(vm) {
        Ok(r) => r.suspended,
        Err(_) => "an unknown time".to_string(),
    })
}

/// Refuses what waits while `vm` is suspended: `what`, such as `its settings can't change`, with
/// the ways on.
pub fn refuse_saved(vm: &Vm, what: &str) -> Result<()> {
    if !saved(vm) {
        return Ok(());
    }
    let name = vm.name();
    bail!(
        "{name} is suspended, and {what} until it is back: reims-ctl start {name} brings it back, \
         and reims-ctl start {name} --discard-suspended boots it fresh, which loses what was \
         unsaved in its open apps"
    );
}

/// What to do first where `other`, a suspended VM, holds up what would change its files. Its
/// state given up is the way on where its start is refused too.
pub fn ways_on(other: &str) -> String {
    format!(
        "start and stop {other} first, or give up its suspended state and what was unsaved in its \
         open apps (reims-ctl start {other} --discard-suspended)"
    )
}

/// Removes what a suspend that was cut off, or a VM that was brought back and has ended, left in
/// `vm`'s directory. Nothing for a VM that is suspended or runs, on what it names.
pub fn tidy(vm: &Vm) {
    if saved(vm) || runtime::running(vm) {
        return;
    }
    for left in [PART, USED, QEMU] {
        let _ = std::fs::remove_dir_all(vm.dir.join(left));
    }
}

/// Gives up `vm`'s suspended state, so that its next start boots it: whether it had one.
pub fn discard(vm: &Vm) -> Result<bool> {
    if !saved(vm) {
        return Ok(false);
    }
    if let Some(p) = runtime::pid(vm) {
        bail!("{} runs (pid {p}): nothing was discarded", vm.name());
    }
    let dir = vm.dir.join(DIR);
    std::fs::remove_dir_all(&dir)
        .with_context(|| format!("remove {}", crate::paths::tilde(&dir)))?;
    tidy(vm);
    Ok(true)
}

// ------------------------------------------------------------------ the save

/// Suspends the running `vm`: what it says once it is done. A refusal or a failure, and `cancel`
/// set before the device's state is written, leave the guest running, and the error says so.
pub fn suspend(
    vm: &Vm,
    host: Host,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<String> {
    let name = vm.name();
    let Some(pid) = runtime::pid(vm) else {
        if saved(vm) {
            bail!("{name} is suspended already: reims-ctl start {name} brings it back");
        }
        bail!("{name} is not running");
    };
    supported(vm, host)?;
    let (exe, args) = running_command(pid)
        .with_context(|| format!("read the command {name} runs on, to bring it back with"))?;
    refuse_command(name, &args)?;
    refuse_usb_storage(vm, &crate::usb::host_devices())?;
    room(vm, reims_restore::pipeline::free_space(&vm.dir)?)?;

    let mut q = Qmp::connect(&vm.qmp_socket(), QMP_WAIT)?;
    if migrating(&mut q)? {
        bail!("{name} is being suspended already");
    }
    if q.execute("query-status", None)?["running"] != true {
        bail!(
            "{name} is paused, and only a running VM can be suspended: reims-ctl resume {name} \
             lets it run on"
        );
    }
    refuse_now(&mut q, name)?;
    let tsc_frequency = tsc_frequency(&mut q)?;
    for left in [PART, USED] {
        let _ = std::fs::remove_dir_all(vm.dir.join(left));
    }
    let runs_on_kept = runs_on(&std::fs::canonicalize(&vm.dir)?.join(QEMU), &exe, &args);
    let (program, args) = keep_qemu(&vm.dir, &exe, args)?;
    let record = Record {
        version: RECORD_VERSION,
        suspended: crate::os::now_stamp("%Y-%m-%d %H:%M:%S"),
        program,
        args,
        tsc_frequency,
        headless: runtime::started_headless(vm),
        state_bytes: 0,
        files: Vec::new(),
    };

    let taken = crate::usb::take_out(&mut q);
    if let Err(e) = taken.and_then(|()| save(&mut q, vm, record, progress, cancel)) {
        crate::usb::put_back(vm, &mut q);
        // The one it runs on, where it was brought back before, stays.
        if !runs_on_kept {
            let _ = std::fs::remove_dir_all(vm.dir.join(QEMU));
        }
        return Err(e);
    }
    progress("saved: ending QEMU");
    drop(q);
    runtime::end_saved(vm, pid)?;
    Ok(format!(
        "{name} is suspended: reims-ctl start {name} brings it back where it was. {}.",
        before_an_update(vm)
    ))
}

/// Refuses a VM this version does not suspend.
fn supported(vm: &Vm, host: Host) -> Result<()> {
    let name = vm.name();
    if vm.config.profile != Profile::Q35X86_64 {
        bail!("{name} is an arm64 VM, and only x86-64 VMs can be suspended in this version");
    }
    if !cfg!(target_os = "linux") {
        bail!("suspend works only on Linux in this version");
    }
    if vm.config.profile.accel(host) != "kvm" {
        bail!("{name} runs without KVM, and only a VM that runs with it can be suspended");
    }
    if !vm.config.host_disks.is_empty() {
        bail!(
            "{name} has a whole disk of this host's, which the host or another system could write \
             while {name} is suspended: take it back first (reims-ctl disks {name} --remove)"
        );
    }
    Ok(())
}

/// Refuses a command whose disks do not outlive its QEMU.
fn refuse_command(name: &str, args: &[String]) -> Result<()> {
    if args.iter().any(|a| a.starts_with("id=installer,")) {
        bail!(
            "{name} runs with its installer, which goes at a start after it is ejected: once macOS \
             is installed, eject it (reims-ctl eject {name}) if you have not yet, then stop and \
             start {name}, and suspend it then"
        );
    }
    let lost = |a: &String| a == "-snapshot" || a.split(',').any(|o| o == "snapshot=on");
    if args.iter().any(lost) {
        bail!(
            "{name} runs with -snapshot, or a disk with snapshot=on, whose writes are lost as \
             QEMU ends: it can't be suspended"
        );
    }
    Ok(())
}

/// Refuses a VM that has one of the host's USB disks: the guest would find it gone, as if pulled
/// out, with what it had not written yet lost.
fn refuse_usb_storage(vm: &Vm, devices: &[crate::usb::HostDevice]) -> Result<()> {
    let has = devices
        .iter()
        .find(|d| d.kinds.contains(&"storage") && vm.config.usb.iter().any(|u| d.is(u)));
    match has {
        Some(d) => bail!(
            "{0} has the USB disk {1}, which a suspend would pull out of it: eject it in macOS, \
             take it back (reims-ctl usb {0} --remove {2}), then suspend",
            vm.name(),
            d.name,
            d.id()
        ),
        None => Ok(()),
    }
}

/// Refuses a suspend its disk has no room for, with `free` bytes free.
fn room(vm: &Vm, free: u64) -> Result<()> {
    let needs = vm.config.memory_mib.saturating_add(BESIDE_RAM_MIB);
    let free = free >> 20;
    if free < needs {
        bail!(
            "suspending {} can take {} on the disk that holds {}, which has {} free: free some \
             space there first",
            vm.name(),
            crate::vm::format_mib(needs),
            crate::paths::tilde(&vm.dir),
            crate::vm::format_mib(free)
        );
    }
    Ok(())
}

/// The program QEMU `pid` runs, its symbolic links followed, and its arguments.
#[cfg(target_os = "linux")]
fn running_command(pid: i32) -> Result<(PathBuf, Vec<String>)> {
    let exe = std::fs::read_link(format!("/proc/{pid}/exe"))?;
    if !exe.is_file() {
        bail!(
            "its QEMU, {}, is no longer there: an update removed it",
            crate::paths::tilde(&exe)
        );
    }
    let line = crate::os::cmdline(pid).context("no command line")?;
    let mut args = Vec::new();
    for a in line.strip_suffix(&[0]).unwrap_or(&line).split(|&b| b == 0) {
        args.push(String::from_utf8(a.to_vec()).context("an argument is not UTF-8")?);
    }
    args.remove(0);
    Ok((exe, args))
}

#[cfg(not(target_os = "linux"))]
fn running_command(_pid: i32) -> Result<(PathBuf, Vec<String>)> {
    bail!("suspend works only on Linux in this version")
}

/// The guest's TSC frequency in Hz, as every vCPU has it.
fn tsc_frequency(q: &mut Qmp) -> Result<u64> {
    let cpus = q.execute("query-cpus-fast", None)?;
    let first = cpus[0]["qom-path"].as_str().context("QEMU lists no vCPU")?;
    let at = json!({ "path": first, "property": "tsc-frequency" });
    Ok(q.execute("qom-get", Some(at))?.as_u64().unwrap_or(0))
}

/// Refuses, before a file is written, a USB device is taken out or the guest is paused, what QEMU
/// would refuse as it began to save the VM `name`: a device that holds a migration up (one of the
/// host's passed through), and what its graphics device says of a save asked now. The device asks
/// again as the save begins, as the guest runs on until then. A QEMU from before the property
/// says it there alone.
fn refuse_now(q: &mut Qmp, name: &str) -> Result<()> {
    let state = q.execute("query-migrate", None)?;
    if let Some(why) = state["blocked-reasons"][0].as_str() {
        return Err(runs_on_for(name, &device_s(why, name)));
    }
    let at = json!({ "path": crate::logs::DISPLAY_PATH, "property": SNAPSHOT_REFUSAL });
    let said = q.execute("qom-get", Some(at)).unwrap_or_default();
    match said.as_str().unwrap_or_default() {
        "" => Ok(()),
        why => Err(runs_on_for(name, &why.replace("the VM", name))),
    }
}

/// What a user is told of a suspend refused or failed for `why`, whose VM `name` runs on. The
/// device's refusals can be whole sentences: "NAME can't be suspended on ...".
fn runs_on_for(name: &str, why: &str) -> anyhow::Error {
    if why.starts_with(&format!("{name} can't be suspended")) {
        anyhow!("{why}. {name} runs on")
    } else {
        anyhow!("{name} was not suspended, and runs on: {why}")
    }
}

/// Whether QEMU writes the VM's state now.
fn migrating(q: &mut Qmp) -> Result<bool> {
    let state = q.execute("query-migrate", None)?;
    let status = state["status"].as_str().unwrap_or("none");
    Ok(!ended(status) && status != "none")
}

/// Why QEMU did not save or load the VM `name`, from `query-migrate`'s answer `s`: the graphics
/// device's own words, without QEMU's before them, where it is the device that refused.
fn reason(s: &serde_json::Value, name: &str) -> String {
    device_s(
        s["error-desc"].as_str().unwrap_or("QEMU gave no reason"),
        name,
    )
}

/// `said`, or what the graphics device said in it, of the VM `name`.
fn device_s(said: &str, name: &str) -> String {
    const DEVICE: &str = "reims-graphics-pci: ";
    match said.rfind(DEVICE) {
        Some(at) => said[at + DEVICE.len()..].replace("the VM", name),
        None => said.to_string(),
    }
}

/// Whether `status`, `query-migrate`'s, is a migration's end.
fn ended(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "cancelled")
}

/// Pauses `vm`, has QEMU write its state and `record` into [`DIR`], and leaves QEMU standing
/// still, its state no longer its own. On any failure the part is removed and the guest runs on.
fn save(
    q: &mut Qmp,
    vm: &Vm,
    record: Record,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    let name = vm.name();
    q.execute("stop", None)?;
    let part = vm.dir.join(PART);
    let Err(why) = save_stopped(q, vm, &part, record, progress, cancel) else {
        return Ok(());
    };
    let _ = std::fs::remove_dir_all(&part);
    match q.execute("cont", None) {
        Ok(_) => Err(runs_on_for(name, &format!("{why:#}"))),
        Err(e) => Err(anyhow!(
            "{name} was not suspended: {why:#}. It is paused, and did not run on ({e:#}): \
             reims-ctl resume {name} tries again"
        )),
    }
}

/// [`save`] once the VM stands still.
fn save_stopped(
    q: &mut Qmp,
    vm: &Vm,
    part: &Path,
    mut record: Record,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<()> {
    let name = vm.name();
    crate::os::create_private_dir(part)
        .with_context(|| format!("create {}", crate::paths::tilde(part)))?;
    let state = part.join(STATE);
    private_file(&state).with_context(|| format!("create {}", crate::paths::tilde(&state)))?;
    // QEMU's own limit on a migration, 128 MiB/s, is for a network others use.
    q.execute(
        "migrate-set-parameters",
        Some(json!({ "max-bandwidth": 1u64 << 40 })),
    )?;
    q.execute("migrate", Some(json!({ "uri": file_uri(&state)? })))?;
    let mut told = Instant::now();
    let mut cancelled = false;
    loop {
        let s = q.execute("query-migrate", None)?;
        match s["status"].as_str().unwrap_or("none") {
            "completed" => break,
            "failed" => bail!("{}", reason(&s, name)),
            "cancelled" => bail!("it was interrupted"),
            _ => {}
        }
        if cancel.load(Ordering::SeqCst) && !cancelled {
            cancelled = true;
            q.execute("migrate_cancel", None)?;
        }
        if told.elapsed() >= TELL {
            told = Instant::now();
            if let Some(b) = s["ram"]["transferred"].as_u64() {
                progress(&format!(
                    "saving: {} written",
                    crate::vm::format_mib(b >> 20)
                ));
            }
        }
        std::thread::sleep(LOOK);
    }
    record.names_what_is_there()?;
    // QEMU has written the disks' last blocks and let go of them: nothing changes them now.
    record.files = (vm.files().iter())
        .map(|f| Stamp::of(f))
        .collect::<Result<_>>()?;
    let file = std::fs::File::open(&state)?;
    record.state_bytes = file.metadata()?.len();
    file.sync_all().context("write the state to the disk")?;
    let at = part.join(RECORD);
    let mut f = private_file(&at)?;
    std::io::Write::write_all(&mut f, toml::to_string(&record)?.as_bytes())?;
    f.sync_all()?;
    crate::snapshot::sync_dir(part);
    std::fs::rename(part, vm.dir.join(DIR))?;
    crate::snapshot::sync_dir(&vm.dir);
    Ok(())
}

/// A new file at `path` that its user alone may read and write.
fn private_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}

/// The URI QEMU reads or writes `path` by.
fn file_uri(path: &Path) -> Result<String> {
    let p = path.to_str().context("the VM's directory is not UTF-8")?;
    Ok(format!("file:{p}"))
}

// ------------------------------------------------------------------ the command it comes back with

/// Whether the QEMU at `exe`, whose command has `args`, runs on what `kept` holds: its program,
/// or, where that is one the user named, its device's option ROM alone.
fn runs_on(kept: &Path, exe: &Path, args: &[String]) -> bool {
    exe.starts_with(kept) || files_named(args).iter().any(|f| f.starts_with(kept))
}

/// The files that `args` have QEMU open: its disks, its firmware and its devices' option ROMs.
fn files_named(args: &[String]) -> Vec<PathBuf> {
    let file = |a: &String, key: &str| {
        let (_, value) = option_value(a, key)?;
        value
            .starts_with('/')
            .then(|| PathBuf::from(value.replace(",,", ",")))
    };
    (args.iter())
        .flat_map(|a| ["file", "filename", "romfile"].map(|key| file(a, key)))
        .flatten()
        .collect()
}

/// Keeps the QEMU at `exe`, whose command has `args`, in [`QEMU`] of the VM's directory `dir`,
/// and gives the program and the arguments that run it from there, as `args` run it now
/// ([`cleaned`]). `exe` is in the `bin` of its build's directory, all of which is kept; one
/// that is not, a QEMU the user named, is run where it is. What a VM that was brought back runs
/// on is kept already, and stays as it is through every suspend until the VM has ended
/// ([`tidy`]).
fn keep_qemu(dir: &Path, exe: &Path, args: Vec<String>) -> Result<(PathBuf, Vec<String>)> {
    // As /proc names `exe`, which may be there already.
    let kept = std::fs::canonicalize(dir)?.join(QEMU);
    let mut args = cleaned(args);
    if runs_on(&kept, exe, &args) {
        return Ok((exe.to_path_buf(), args));
    }
    let _ = std::fs::remove_dir_all(&kept);
    std::fs::create_dir_all(&kept)?;
    let bin = exe.parent().filter(|b| b.ends_with("bin"));
    let program = match (bin.and_then(Path::parent), exe.file_name()) {
        (Some(build), Some(file)) => {
            let to = kept.join("build");
            link_tree(build, &to)
                .with_context(|| format!("keep its QEMU, {}", crate::paths::tilde(build)))?;
            for a in &mut args {
                *a = moved(a, build, &to);
            }
            to.join("bin").join(file)
        }
        _ => exe.to_path_buf(),
    };
    for a in &mut args {
        let Some((at, rom)) = option_value(a, "romfile") else {
            continue;
        };
        let from = PathBuf::from(rom.replace(",,", ","));
        if from.as_os_str().is_empty() || from.starts_with(&kept) {
            continue;
        }
        let to = kept.join(from.file_name().context("a romfile that names no file")?);
        std::fs::copy(&from, &to)
            .with_context(|| format!("keep {}", crate::paths::tilde(&from)))?;
        a.replace_range(at, &escaped(&to));
    }
    Ok((program, args))
}

/// `args` without what a start adds to bring a VM back ([`Saved::args`]), as those of a VM that
/// was brought back have it, and without the host's USB devices.
fn cleaned(args: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(args.len());
    let mut args = args.into_iter().peekable();
    while let Some(a) = args.next() {
        let value = args.peek().map_or("", String::as_str);
        match a.as_str() {
            "-S" => continue,
            "-incoming" => {
                args.next();
                continue;
            }
            "-device" if value.split(',').next() == Some("usb-host") => {
                args.next();
                continue;
            }
            "-cpu" => {
                let cpu: Vec<&str> = (value.split(','))
                    .filter(|o| !o.starts_with("tsc-frequency="))
                    .collect();
                let cpu = cpu.join(",");
                args.next();
                out.extend([a, cpu]);
                continue;
            }
            _ => out.push(a),
        }
    }
    out
}

/// `path` as a value of a QEMU option, its commas doubled.
fn escaped(path: &Path) -> String {
    path.to_string_lossy().replace(',', ",,")
}

/// `arg` with the paths in it below `from` below `to`: `from` itself, and any other name a
/// symbolic link gives it (`qemu/current`).
fn moved(arg: &str, from: &Path, to: &Path) -> String {
    // The path an argument's value begins with, up to its next option.
    let mut out = String::with_capacity(arg.len());
    let mut rest = arg;
    while let Some(slash) = rest.find('/') {
        let begins = slash == 0 || rest[..slash].ends_with(['=', ':', ',']);
        let (before, at) = rest.split_at(slash);
        out.push_str(before);
        let end = path_end(at);
        let (path, after) = at.split_at(end);
        let named = PathBuf::from(path.replace(",,", ","));
        let below = begins
            .then(|| (named.ancestors()).find(|a| is_same_dir(a, from)))
            .flatten()
            .and_then(|a| named.strip_prefix(a).ok());
        match below {
            Some(below) => out.push_str(&escaped(&to.join(below))),
            None => out.push_str(path),
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Where the path `at` begins with ends: at a comma that is not doubled, or at its end.
fn path_end(at: &str) -> usize {
    let b = at.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b',' {
            if b.get(i + 1) != Some(&b',') {
                return i;
            }
            i += 1;
        }
        i += 1;
    }
    b.len()
}

/// Whether `a` names the directory `dir`, whose path has no symbolic link in it.
fn is_same_dir(a: &Path, dir: &Path) -> bool {
    a == dir || std::fs::canonicalize(a).is_ok_and(|a| a == dir)
}

/// The value of option `key` in `arg`, a QEMU option's, still escaped, and where it lies.
fn option_value(arg: &str, key: &str) -> Option<(std::ops::Range<usize>, String)> {
    let key = format!("{key}=");
    let at = match arg.starts_with(&key) {
        true => key.len(),
        false => arg.find(&format!(",{key}"))? + 1 + key.len(),
    };
    let end = at + path_end(&arg[at..]);
    Some((at..end, arg[at..end].to_string()))
}

/// The directory `from` and all it holds, at `to`: a file as a hard link where the file system
/// makes one, else a copy.
fn link_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let (src, dst, kind) = (e.path(), to.join(e.file_name()), e.file_type()?);
        if kind.is_dir() {
            link_tree(&src, &dst)?;
        } else if kind.is_symlink() {
            // Its own relative links hold in the copy; another is followed.
            let target = std::fs::read_link(&src)?;
            #[cfg(unix)]
            if target.is_relative() {
                std::os::unix::fs::symlink(&target, &dst)?;
                continue;
            }
            std::fs::copy(src.with_file_name(target), &dst)?;
        } else if std::fs::hard_link(&src, &dst).is_err() {
            std::fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ the way back

/// A suspended VM's state, read and found whole ([`open`]).
pub struct Saved {
    record: Record,
    dir: PathBuf,
}

/// `vm`'s record.
fn read(vm: &Vm) -> Result<Record> {
    let at = vm.dir.join(DIR).join(RECORD);
    let text = std::fs::read_to_string(&at)
        .with_context(|| format!("read {}", crate::paths::tilde(&at)))?;
    let record: Record =
        toml::from_str(&text).with_context(|| format!("parse {}", crate::paths::tilde(&at)))?;
    if record.version != RECORD_VERSION {
        bail!(
            "another version of reims-ctl suspended it (record {}, not {RECORD_VERSION})",
            record.version
        );
    }
    Ok(record)
}

/// The state `vm` comes back from: refused, the state kept, where it is not whole or the VM's
/// files are no longer as they were.
pub fn open(vm: &Vm) -> Result<Saved> {
    let checked = || -> Result<Saved> {
        let record = read(vm)?;
        let dir = vm.dir.join(DIR);
        let state = dir.join(STATE);
        let now = Stamp::of(&state)?.bytes;
        if now != record.state_bytes {
            bail!(
                "{} has {now} bytes, not the {} it was saved with",
                crate::paths::tilde(&state),
                record.state_bytes
            );
        }
        for was in &record.files {
            if Stamp::of(&was.path)? != *was {
                bail!(
                    "{} changed since {} was suspended, and the guest, brought back, would \
                     destroy what is on it now",
                    crate::paths::tilde(&was.path),
                    vm.name()
                );
            }
        }
        record.names_what_is_there()?;
        Ok(Saved { record, dir })
    };
    checked().map_err(|e| anyhow!("{}", kept(vm, &e)))
}

/// What a start says where it could not bring `vm` back, for `why`: its state is kept, and what
/// to do.
pub fn kept(vm: &Vm, why: &anyhow::Error) -> String {
    let name = vm.name();
    let why = format!("{why:#}");
    // The device's words where it needs something of the user first are whole sentences.
    if why.ends_with(&format!("start {name} again")) {
        return format!(
            "{why}: its suspended state is kept. To give that state up and boot fresh, losing \
             unsaved work: reims-ctl start {name} --discard-suspended"
        );
    }
    format!(
        "{name} could not be brought back: {why}. Its suspended state is kept as it was, and \
         the next start tries it again. Or reims-ctl start {name} --discard-suspended gives that \
         state up and boots it fresh, which loses what was unsaved in its open apps"
    )
}

impl Saved {
    /// Whether the VM ran with no window.
    pub fn headless(&self) -> bool {
        self.record.headless
    }

    /// The QEMU to run.
    pub fn program(&self) -> PathBuf {
        self.record.program.clone()
    }

    /// Its arguments: the VM's as it ran, standing still until its state is loaded, on a CPU whose
    /// TSC runs as the guest was told it does, which QEMU refuses where this host can't.
    pub fn args(&self) -> Vec<String> {
        let mut args = self.record.args.clone();
        let tsc = self.record.tsc_frequency;
        if tsc != 0
            && let Some(at) = args.iter().position(|a| a == "-cpu")
            && let Some(cpu) = args.get_mut(at + 1)
        {
            cpu.push_str(&format!(",tsc-frequency={tsc}"));
        }
        args.extend(["-S", "-incoming", "defer"].map(String::from));
        args
    }

    /// Loads the state into the VM's QEMU, started with [`Self::args`], and lets the guest run. An
    /// error before that keeps the state, and the QEMU, which never ran the guest, is to be
    /// ended. QEMU opens the VM's disks for writing only at its `cont` (a VM with an incoming
    /// state holds them inactive), so until then they stay byte for byte as they were.
    pub fn load(&self, vm: &Vm, progress: &mut dyn FnMut(&str)) -> Result<()> {
        let mut q = Qmp::connect(&vm.qmp_socket(), QMP_WAIT)?;
        progress("bringing it back where it was");
        self.load_on(&mut q, vm)?;
        crate::usb::put_back(vm, &mut q);
        // The guest has every byte of it; what does not go now goes at the next start.
        let _ = std::fs::remove_dir_all(vm.dir.join(USED));
        Ok(())
    }

    fn load_on(&self, q: &mut Qmp, vm: &Vm) -> Result<()> {
        let uri = file_uri(&self.dir.join(STATE))?;
        q.execute(
            "migrate-incoming",
            Some(json!({ "uri": uri, "exit-on-error": false })),
        )?;
        loop {
            let s = q.execute("query-migrate", None)?;
            match s["status"].as_str().unwrap_or("none") {
                "completed" => break,
                "failed" | "cancelled" => bail!("{}", reason(&s, vm.name())),
                _ => std::thread::sleep(LOOK),
            }
        }
        // From here the state is used: on the disk before the guest runs, so a host that dies
        // after never loads it again.
        let used = vm.dir.join(USED);
        let _ = std::fs::remove_dir_all(&used);
        std::fs::rename(&self.dir, &used)?;
        crate::snapshot::sync_dir(&vm.dir);
        if let Err(e) = q.execute("cont", None) {
            std::fs::rename(&used, &self.dir)?;
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
