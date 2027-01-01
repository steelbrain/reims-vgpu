//! A VM suspended to disk: `reims-ctl suspend` pauses a running VM, has QEMU write its whole
//! state (its RAM, its devices and its GPU's memory) into the VM's directory and ends QEMU, and
//! the VM's next start brings it back where it was instead of booting it. Nothing in the guest
//! takes part, and no setting asks for it.
//!
//! What it keeps, in the VM's directory:
//! - `suspended/`: QEMU's migration stream, packed ([`packed`]), in `state`, and its record,
//!   `suspended.toml`, with the command the VM ran on. Where QEMU can, it gives the guest's memory
//!   over channels beside that stream, each packed in a file of its own, `state-1` and on
//!   ([`channels`]). The state holds all the guest's memory, open documents and keys among it: the
//!   directory is the user's alone (0700) and so are the files (0600), from before their first byte,
//!   no log or report takes any, and all go once the VM is back.
//! - `suspended-qemu/`: the QEMU the VM ran on, its build's whole directory (hard links where the
//!   file system makes them, else copies), its device's option ROM, and an arm64 VM's firmware and
//!   that firmware's configuration. Another build of the library refuses the state, so an update of
//!   reims-ctl, which replaces QEMU, leaves the way back whole. A VM brought back runs on it, and
//!   the VM's next boot removes it. One that is only ever suspended so stays on it, which reims-ctl
//!   says once another is installed ([`old_build`]). Where a script beside QEMU started it, as a
//!   package may put one in QEMU's place, the way back runs that script ([`note_program`]), and
//!   QEMU itself where the script does not run it as it ran ([`Saved::runs`]).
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
//! fails keeps the state whole, and so does a QEMU that ends before the guest wrote anything
//! ([`run_from`]). For the same reason the record holds the size and the time of
//! last change of each of the VM's files, and a start refuses a state whose files changed; and
//! while a VM is suspended, what would change them, or its settings, is refused
//! ([`refuse_saved`]), and so is what another VM that shares one of them would do to it: a start,
//! a new OpenCore image, a snapshot ([`crate::runtime::other_suspended`]).
//!
//! **While the state is written nothing ends the VM by accident**, as the unsaved work of its open
//! apps would go with it. The suspend holds a lock in the VM's directory ([`under_way`]), by which
//! a stop knows to wait for it ([`end_with`]): the VM ends once it is saved, and runs on where it
//! can't be. QEMU holds a shutdown asked for meanwhile (its window's close, a signal, as when the
//! person logs out) until the save has ended, and the suspend itself finishes though its terminal
//! closes or it is sent SIGTERM. Ctrl-C gives the save up, and the guest runs on; a forced stop
//! gives it up and ends the VM, the way out where something is stuck. The suspend lets go of its
//! lock only once the VM is off or runs on, so whoever waits for it can say which.

use crate::host::{Host, Os, Profile};
use crate::qmp::{Qmp, Unanswered};
use crate::record::private_file;
use crate::reims_util::size;
use crate::runtime;
use crate::update::Source;
use crate::vm::Vm;
use crate::work::{Count, Counted};
use anyhow::{Context, Result, anyhow, bail};
use reims_restore::sys::{steps, sync_dir, synced};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

mod packed;

/// A suspended VM's state and its record, in the VM's directory.
const DIR: &str = "suspended";
/// The same while a suspend writes it.
const PART: &str = "suspended.part";
/// The same once a start has loaded it, until it is removed.
const USED: &str = "suspended.used";
/// The QEMU a suspended VM ran on, in the VM's directory.
const QEMU: &str = "suspended-qemu";
/// In [`PART`], what a forced stop leaves the suspend that writes it: give the save up.
const GIVE_UP: &str = "give-up";
/// The file in the VM's directory a suspend under way holds a lock on ([`Lock`]).
const LOCK: &str = "suspend.lock";
/// QEMU's migration stream, packed ([`packed`]), in [`DIR`]; a channel's beside it is
/// [`stream_file`]'s.
const STATE: &str = "state";
/// The record, in [`DIR`].
const RECORD: &str = "suspended.toml";
/// The version of the record a suspend writes whose state goes over channels, and the newest one a
/// start reads.
const RECORD_VERSION: u32 = 3;
/// The version of a record whose [`STATE`] is the whole state, packed: what every suspend wrote before
/// 2026-12-29, and one still does whose QEMU or host has no channels ([`channels`]).
const RECORD_ONE_STREAM: u32 = 2;
/// The version of a record whose [`STATE`] is QEMU's stream as it is, which QEMU reads itself: a
/// suspend of reims-ctl before 2026-12-23 wrote it, and a start still brings its VM back.
const RECORD_UNPACKED: u32 = 1;

/// What a user of the suspended `vm` is told before they rely on it: only the same graphics driver
/// gives the guest its graphics memory again. Mesa's for AMD cards names itself by its version
/// alone (measured: `driverUUID` "AMD-MESA-DRV" and `driverVersion` 26.3.2 of the package
/// 26.3.2-arch3.2), so a distribution's rebuild of one version is still the same; Intel's may
/// name its build, which any update of the system can change. An update of reims-ctl alone does
/// not matter: the VM comes back on the QEMU it ran on, which is kept ([`keep_qemu`]). One of the
/// whole system asks first ([`crate::update::Source::loses_suspended`]).
pub fn before_an_update(vm: &Vm) -> String {
    format!(
        "Do that before you update this computer's {}: after an update it can't be brought back, \
         only booted fresh, and what was unsaved in its open apps is lost{}",
        what_loses(vm),
        own_update(Source::here().ok().as_ref())
    )
}

/// What an update of the reims-ctl installed as `source` means for a suspended VM, as a further
/// sentence: nothing where it replaces reims-vgpu alone, and a new driver, perhaps, where it is one
/// of the whole system. Of a package that the system's own command updates, nothing is said, as
/// that command brings the system's other packages too.
fn own_update(source: Option<&Source>) -> &'static str {
    match source {
        Some(Source::Checkout | Source::Archive(_)) => ". Updating reims-vgpu itself is fine",
        Some(Source::System(..)) => ". Here reims-ctl update can bring a new graphics driver too",
        Some(Source::Package(_)) | None => "",
    }
}

/// [`before_an_update`] in a line.
pub fn before_an_update_in_short(vm: &Vm) -> String {
    format!(
        "Resume it before you update this computer's {}, or its unsaved work is lost.",
        what_loses(vm)
    )
}

/// What of the host's an update of loses the suspended `vm`.
fn what_loses(vm: &Vm) -> &'static str {
    let amd = matches!(vm.config.gpu.selected(), Ok(Some((0x1002, _))));
    if amd {
        "graphics driver"
    } else {
        "graphics driver or its system"
    }
}

/// The graphics device's property that says why a save asked now would be refused, "" where it
/// would not.
const SNAPSHOT_REFUSAL: &str = "snapshot-refusal";

/// What brings a VM that runs on an older build onto the one installed.
const START_AGAIN: &str = "Shut macOS down in it once and start it again, then suspend it";

/// How long QEMU has to answer QMP while it saves or loads: it answers nothing while the device
/// writes or reads the GPU's memory, gigabytes of it on a slow disk.
pub(crate) const QMP_WAIT: Duration = Duration::from_secs(900);

/// How long QEMU has to answer a suspend outside the save itself, but for [`STOP_WAIT`]: it only
/// looks something up there, or lets the guest go on. The device's own waits, for the GPU's work and
/// the pipelines under way, are `migrate`'s, in the save. One that takes longer hangs, as where one of
/// the VM's CPUs stops answering it, and [`QMP_WAIT`] at each step would keep the suspend for an hour.
const STANDS_WAIT: Duration = Duration::from_secs(60);

/// How long QEMU has to stop the VM for a save: it answers once the disks have ended the guest's
/// writes and hold what the host kept of them in memory, which can be gigabytes, on a slow drive.
const STOP_WAIT: Duration = Duration::from_secs(300);

/// The graphics device's property that is true where its QEMU may save and load over several channels:
/// one without it would wait for ever, as it loads, for a channel that ended early.
const SNAPSHOT_CHANNELS: &str = "snapshot-channels";

/// The most channels a state goes over. A thread of QEMU's and one of ours carry each.
const MOST_CHANNELS: usize = 8;

/// How often a save or a load asks QEMU how it stands.
const LOOK: Duration = Duration::from_millis(100);

/// How long QEMU has to tell of a connection that a killed start made and left.
const CONNECTED_WAIT: Duration = Duration::from_secs(1);

/// How long a forced stop waits for a suspend to give its save up.
const GIVE_UP_WAIT: Duration = Duration::from_secs(5);

/// How long a suspend that lost its QEMU waits to see it ended.
const END_WAIT: Duration = Duration::from_secs(20);

/// How long a suspend tries again where what refuses it can pass by itself ([`while_it_passes`]).
const PASSING: Duration = Duration::from_secs(10);

/// The pause between two of its tries, while the guest runs on.
const PASSING_LOOK: Duration = Duration::from_millis(500);

/// What refusals that pass by themselves say: the device's, for an app's textures over a surface it
/// is letting go of and a library still being sent, and [`TOO_LATE`]'s and [`TOO_EARLY`]'s.
const CAN_PASS: &str = "again in a moment";

/// What QEMU says of a save of a VM on Rootstock where a virtual CPU did not stand still in time,
/// before and after words of its own.
const TOO_LATE: &str = "has not come to a stop";

/// What it says before the VM's first virtual CPU has begun, in the first moment of a start.
const TOO_EARLY: &str = "has only just been started";

/// How long a suspend that a forced stop gave up waits to see the stop end QEMU: longer than the
/// stop's own waits ([`runtime::stop`]).
fn turn_off_wait() -> Duration {
    crate::os::QUIT_WAIT * 2 + END_WAIT
}

/// How often a save says how far it is.
const TELL: Duration = Duration::from_secs(3);

/// What a suspended VM's state needs beside the guest's RAM: the device's memory QEMU saves
/// (BAR 2, 1 GiB) and as much again for the GPU's memory and to spare.
const BESIDE_RAM_MIB: u64 = 2048;

/// A suspended VM's record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Record {
    /// [`RECORD_VERSION`], [`RECORD_ONE_STREAM`] or [`RECORD_UNPACKED`].
    version: u32,
    /// When it was suspended, in the host's local time.
    suspended: String,
    /// The QEMU to run, in [`QEMU`] where its build's directory was kept.
    program: PathBuf,
    /// The script beside [`Self::program`] that started it, where one did ([`script_of`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    script: Option<PathBuf>,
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
    /// The length of each channel's file ([`stream_file`]), in their order; none where the whole state
    /// is in [`STATE`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    channel_bytes: Vec<u64>,
    /// Whether reims-ctl itself changes [`Self::files`], as it takes or puts back a snapshot, which
    /// leaves the guest's data as it was: they are not held against what they were then.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    changing: bool,
    /// The VM's files as they were.
    files: Vec<Stamp>,
}

/// The file in `dir` of stream `index` of a state: QEMU's first stream, then its channels'.
fn stream_file(dir: &Path, index: usize) -> PathBuf {
    match index {
        0 => dir.join(STATE),
        channel => dir.join(format!("{STATE}-{channel}")),
    }
}

/// How many channels the QEMU at `q` gives its VM's memory over, beside its first stream: one a
/// vCPU of the VM, whose CPUs stand idle for as long, and no more than this host has CPU threads.
/// None where it can't, where that is one alone, or for an arm64 VM: no save of one over channels has
/// been tried.
fn channels(q: &mut Qmp, profile: Profile) -> usize {
    if profile != Profile::Q35X86_64 || !q.display(SNAPSHOT_CHANNELS).is_ok_and(|can| can == true) {
        return 0;
    }
    let cpus = q.execute("query-cpus-fast", None).unwrap_or_default();
    let cpus = cpus.as_array().map_or(0, Vec::len);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    match cpus.min(threads) {
        0 | 1 => 0,
        many => many.min(MOST_CHANNELS),
    }
}

/// Has QEMU, before a save or a load, use `channels` channels beside its first stream, or none.
fn set_channels(q: &mut Qmp, channels: usize) -> Result<()> {
    let on = json!([{ "capability": "multifd", "state": channels > 0 }]);
    q.execute(
        "migrate-set-capabilities",
        Some(json!({ "capabilities": on })),
    )?;
    if channels > 0 {
        let many = json!({ "multifd-channels": channels });
        q.execute("migrate-set-parameters", Some(many))?;
    }
    Ok(())
}

impl Record {
    /// Each stream's file in `dir`, and its length.
    fn streams(&self, dir: &Path) -> Vec<(PathBuf, u64)> {
        (std::iter::once(&self.state_bytes).chain(&self.channel_bytes))
            .enumerate()
            .map(|(i, bytes)| (stream_file(dir, i), *bytes))
            .collect()
    }

    /// The first of the VM's files that is not as it was when the VM was suspended.
    fn changed(&self) -> Result<Option<&Path>> {
        for was in &self.files {
            if Stamp::of(&was.path)? != *was {
                return Ok(Some(&was.path));
            }
        }
        Ok(None)
    }

    /// Whether nothing wrote a disk of the VM's since it was suspended, its guest neither: not
    /// where there is no telling, as with a device, whose node keeps its time while the disk behind
    /// it is written, or with extra arguments, which may give the guest a disk that no file here is.
    fn fits(&self) -> bool {
        !self.changing
            && !self.files.is_empty()
            && self.files.iter().all(|f| f.path.is_file())
            && extras(&self.args).is_some_and(<[String]>::is_empty)
            && matches!(self.changed(), Ok(None))
    }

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
            let m = steps::metadata(path)?;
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
    saved_in(&vm.dir)
}

/// [`saved`], of the VM whose directory `dir` is, whether its settings read or not.
pub fn saved_in(dir: &Path) -> bool {
    dir.join(DIR).is_dir()
}

/// Since when `vm` is suspended, where it is.
pub fn since(vm: &Vm) -> Option<String> {
    saved(vm).then(|| match read(vm) {
        Ok(r) => r.suspended,
        Err(_) => "an unknown time".to_string(),
    })
}

/// What the user of `vm` is told where it is suspended on, or runs again on, a build of reims-vgpu
/// other than the one installed: no update reaches it until macOS shuts down.
pub fn old_build(vm: &Vm) -> Option<String> {
    let installed = crate::install::qemu_binary(vm.config.profile).ok()?;
    kept_build(vm)
        .filter(|kept| !same_build(kept, &installed))
        .map(|_| old_build_line(vm))
}

/// [`old_build`] right after an update, which installed another build than any VM keeps. It asks for
/// no installed build: the reims-ctl that updated a release archive is still the older version, and
/// finds the older version's ([`crate::install::packed_qemu`]).
pub fn left_by_an_update(vm: &Vm) -> Option<String> {
    kept_build(vm).map(|_| old_build_line(vm))
}

/// The kept QEMU ([`keep_qemu`]) that `vm` is suspended on, or that it runs on since it was brought
/// back; None where it has none of a build of reims-ctl's.
fn kept_build(vm: &Vm) -> Option<PathBuf> {
    let bin = vm.dir.join(QEMU).join("build").join("bin");
    let kept = bin.join(vm.config.profile.qemu_binary());
    (kept.is_file() && (saved(vm) || runtime::running(vm))).then_some(kept)
}

/// Whether the QEMU `kept` is the file `installed`, linked or copied ([`link_tree`]): of its size,
/// and last changed when it was, but for the 2 s to which some file systems keep that time.
fn same_build(kept: &Path, installed: &Path) -> bool {
    let of = |p: &Path| steps::metadata(p).and_then(|m| Ok((m.len(), m.modified()?)));
    let (Ok((a, then)), Ok((b, now))) = (of(kept), of(installed)) else {
        return true;
    };
    let apart = now
        .duration_since(then)
        .unwrap_or_else(|earlier| earlier.duration());
    a == b && apart <= Duration::from_secs(2)
}

fn old_build_line(vm: &Vm) -> String {
    let first = if saved(vm) { "start it, " } else { "" };
    format!(
        "{} is still on the reims-vgpu it was suspended with, not the one installed now. To bring \
         it up to date, {first}shut down macOS in it once, and start it again.",
        vm.name()
    )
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

/// The ways on where `other`, a suspended VM, holds up what would change one of its files, for the
/// end of a refusal. Giving up its state is the one left where its own start is refused too.
pub fn ways_on(other: &str) -> String {
    format!(
        "start and stop {other} first, or give up its suspended state and what was unsaved in its \
         open apps (reims-ctl start {other} --discard-suspended)"
    )
}

/// [`ways_on`] where the settings of `other` don't read, with `err`: no start gives up its state
/// then, as a start reads them.
pub fn ways_on_unread(other: &str, err: &anyhow::Error) -> String {
    // A parse error's first line names the file and the place; the rest quotes the line.
    let err = format!("{err:#}");
    let err = err.lines().next().unwrap_or_default();
    format!(
        "its settings can't be read ({err}): put them right first, or take {other} off the list \
         and give up its suspended state and what was unsaved in its open apps (reims-ctl delete \
         {other} --keep-files, which leaves its files where they are)"
    )
}

/// The files the VM whose directory is `dir` is suspended on, by its record.
pub fn files_in(dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(read_in(dir)?.files.into_iter().map(|f| f.path).collect())
}

/// Makes the VM whose directory is `dir` one suspended on `files`, with no state.
#[cfg(test)]
pub(crate) fn suspended_on(dir: &Path, files: &[PathBuf]) {
    let stamp = |path: &PathBuf| Stamp {
        path: path.clone(),
        bytes: 0,
        changed_ns: 0,
    };
    let record = Record {
        version: RECORD_ONE_STREAM,
        suspended: String::new(),
        program: PathBuf::new(),
        script: None,
        args: Vec::new(),
        tsc_frequency: 0,
        headless: true,
        state_bytes: 0,
        channel_bytes: Vec::new(),
        changing: false,
        files: files.iter().map(stamp).collect(),
    };
    steps::create_dir_all(dir.join(DIR)).unwrap();
    let text = toml::to_string(&record).unwrap();
    std::fs::write(dir.join(DIR).join(RECORD), text).unwrap();
}

/// Removes what a suspend that was cut off, or a VM that was brought back and has ended, left in
/// `vm`'s directory: whether a suspend was cut off, and its guest never ran on. Nothing for a VM
/// that is suspended or runs, on what it names.
pub fn tidy(vm: &Vm) -> bool {
    if saved(vm) || runtime::running(vm) {
        return false;
    }
    let cut_off = vm.dir.join(PART).exists();
    for left in [PART, USED, QEMU] {
        let _ = steps::remove_dir_all(vm.dir.join(left));
    }
    cut_off
}

/// Gives up `vm`'s suspended state, so that its next start boots it: whether it had one.
pub fn discard(vm: &Vm) -> Result<bool> {
    if !saved(vm) {
        return Ok(false);
    }
    let _held = crate::hold::of(vm, "discarding its suspended state")?;
    if let Some(p) = runtime::pid(vm) {
        bail!("{} runs (pid {p}): nothing was discarded", vm.name());
    }
    let dir = vm.dir.join(DIR);
    steps::remove_dir_all(&dir).with_context(|| format!("remove {}", crate::paths::tilde(&dir)))?;
    tidy(vm);
    Ok(true)
}

// ------------------------------------------------------------------ a suspend under way

/// Set to give up the suspends of this process, and what brings a VM back ([`Saved::load`]): at
/// Ctrl-C ([`stop_at_interrupt`]).
static CANCEL: AtomicBool = AtomicBool::new(false);

/// The suspended VMs this process brings back: each start that does, from before its QEMU runs
/// until its guest does, or until that QEMU has ended.
pub static LOADING: Count = Count::new();

/// The suspends running in this process ([`Lock`]).
static RUNNING: Count = Count::new();

/// The flag the suspends of this process watch.
pub fn cancel_flag() -> &'static AtomicBool {
    &CANCEL
}

/// From now, Ctrl-C gives up this process's suspend, whose guest runs on, or the start that brings
/// a VM back, whose state is kept; its terminal's close and SIGTERM, as when the person logs out,
/// let it finish.
pub fn stop_at_interrupt() {
    crate::os::set_at_interrupt(&CANCEL);
    crate::os::outlive_the_session();
}

/// Waits for the suspends running in this process, and for the VMs it brings back, as the interface
/// ends. Ctrl-C gives them up ([`stop_at_interrupt`]).
pub fn finish_all() {
    let work = [
        (
            &RUNNING,
            "Saving the VM being suspended first. Ctrl-C gives that up, and the VM runs on.",
        ),
        (
            &LOADING,
            "Bringing the suspended VM back first. Ctrl-C gives that up, and it stays suspended.",
        ),
    ];
    for (running, says) in work {
        if running.now() == 0 {
            continue;
        }
        stop_at_interrupt();
        crate::os::say(says);
        while running.now() > 0 {
            std::thread::sleep(LOOK);
        }
    }
}

/// Held by a suspend from before it stops the VM until the VM has ended or runs on: an exclusive
/// lock on [`LOCK`], which the OS lets go of however this process ends. The file goes with it; one
/// a killed suspend left is locked by none.
struct Lock {
    #[expect(dead_code, reason = "held for its lock alone")]
    file: std::fs::File,
    path: PathBuf,
    #[expect(dead_code, reason = "held for its count alone")]
    counted: Counted,
}

impl Lock {
    fn new(vm: &Vm) -> Result<Lock> {
        let path = vm.dir.join(LOCK);
        let at = || crate::paths::tilde(&path);
        let file = std::fs::File::create(&path).with_context(|| format!("create {}", at()))?;
        // [`under_way`] holds it, shared, for an instant.
        let end = Instant::now() + Duration::from_secs(1);
        while let Err(e) = file.try_lock() {
            match e {
                std::fs::TryLockError::WouldBlock if Instant::now() < end => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                std::fs::TryLockError::WouldBlock => {
                    bail!("{} is being suspended already", vm.name())
                }
                std::fs::TryLockError::Error(e) => {
                    return Err(e).with_context(|| format!("lock {}", at()));
                }
            }
        }
        Ok(Lock {
            file,
            path,
            counted: RUNNING.one(),
        })
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Whether a suspend of `vm` is under way, in this process or another ([`Lock`]).
pub fn under_way(vm: &Vm) -> bool {
    std::fs::File::open(vm.dir.join(LOCK))
        .is_ok_and(|f| matches!(f.try_lock_shared(), Err(std::fs::TryLockError::WouldBlock)))
}

/// Whether a suspend of `vm`, or a start that brings it back from one, was cut off part way, as its
/// reims-ctl was killed: what it leaves is there, and no suspend is under way. Its QEMU, where it
/// still runs, may stand still, which [`runtime::paused`] asks it.
pub fn cut_off(vm: &Vm) -> bool {
    (vm.dir.join(PART).exists() || saved(vm)) && !under_way(vm)
}

/// Ends the save that a suspend which was cut off left QEMU, at `q`, to write by itself.
pub fn end_cut_off(q: &mut Qmp) -> Result<()> {
    if migrating(q)? {
        q.execute("migrate_cancel", None)?;
        while migrating(q)? {
            std::thread::sleep(LOOK);
        }
    }
    Ok(())
}

/// Once the guest of `vm`, whose suspend was cut off, runs on: gives it back the USB devices the
/// suspend took out, and removes what there is of its state.
pub fn clear_cut_off(vm: &Vm, q: &mut Qmp) {
    crate::usb::put_back(vm, q);
    let _ = steps::remove_dir_all(vm.dir.join(PART));
}

/// A stop of `vm` while a suspend of it is under way: waits for the suspend, which ends the VM once
/// it is saved. An error where the VM could not be saved, and runs on.
pub fn end_with(vm: &Vm, progress: &mut dyn FnMut(&str)) -> Result<runtime::Off> {
    progress(
        "it is being suspended, and turns off by itself once it is saved: waiting for that (stop \
         --force gives the save up and turns it off now)",
    );
    while under_way(vm) {
        std::thread::sleep(LOOK);
    }
    let name = vm.name();
    if runtime::running(vm) {
        bail!("{name} was not suspended, and runs on: stop it again to shut it down");
    }
    if saved(vm) {
        progress("suspended");
        return Ok(runtime::Off::Shut);
    }
    progress("it is off, but was not saved: what was unsaved in its open apps is lost");
    Ok(runtime::Off::Cut)
}

/// A forced stop of `vm` while a suspend of it is under way: the suspend is asked to give its save
/// up, and has [`GIVE_UP_WAIT`] to. Whether QEMU is free of the save, and takes a `quit`: the save
/// has ended, or [`PART`] is gone, by which the suspend says that it gave the save up and waits for
/// QEMU's end, or that the save was whole.
pub fn give_up(vm: &Vm, progress: &mut dyn FnMut(&str)) -> bool {
    progress("it is being suspended: giving the save up");
    let part = vm.dir.join(PART);
    let end = Instant::now() + GIVE_UP_WAIT;
    let mut asked = false;
    while under_way(vm) {
        if asked && !part.exists() {
            return true;
        }
        if Instant::now() >= end {
            return false;
        }
        // Where the suspend has written nothing yet there is no directory to leave it in.
        asked = asked || std::fs::write(part.join(GIVE_UP), "").is_ok();
        std::thread::sleep(LOOK);
    }
    true
}

/// Once a forced stop has ended `vm`, whose save it gave up: what is left of the save goes, and
/// what it says. The save may have been whole before it was given up.
pub fn given_up(vm: &Vm) -> &'static str {
    if saved(vm) {
        return "it was saved before it could be given up: it is suspended";
    }
    let _ = steps::remove_dir_all(vm.dir.join(PART));
    "its save was not finished, and it is off: what was unsaved in its open apps is lost"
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
    let Standing { q, pid, .. } = &mut stand(vm, host, progress, cancel)?;
    progress("saved: ending QEMU");
    // QMP serves one client, and what ends QEMU asks it there.
    q.take();
    runtime::end_saved(vm, *pid)?;
    Ok(format!(
        "{0} is suspended: reims-ctl start {0} brings it back where it was. {1}.",
        vm.name(),
        before_an_update(vm)
    ))
}

/// What a save says first: all that could refuse it did not, and the guest stands still next.
pub(crate) const SAVING: &str = "saving: leave the computer on until this ends";

/// `progress` for a suspend that is a part of something larger, which is told `begins` once the save
/// begins, and nothing of it where the suspend is refused before.
pub fn once_it_saves<'a>(
    begins: String,
    progress: &'a mut dyn FnMut(&str),
) -> impl FnMut(&str) + 'a {
    let mut begins = Some(begins);
    move |line| {
        if line == SAVING
            && let Some(begins) = begins.take()
        {
            progress(&begins);
        }
        progress(line);
    }
}

/// What works on a VM as it is suspended, given where to tell of it ([`suspend_while`]).
pub type Meanwhile<'a> = dyn FnMut(&mut dyn FnMut(&str)) + 'a;

/// Suspends the running `vm` as [`suspend`] does, but for its QEMU, which stands still while
/// `meanwhile` works on the VM as it is suspended, and then lets the guest run on: whether it does.
/// Where that fails the VM is suspended, its QEMU ended, and a start brings it back.
///
/// QEMU has written and let go of the disks once it has saved, as for another QEMU to go on with
/// them. At its `cont` it takes them again, and reads anew what others may have changed in them, a
/// qcow2 disk's snapshots among it. The guest learns there that time went by, as after any stop.
pub fn suspend_while(
    vm: &Vm,
    host: Host,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
    meanwhile: &mut Meanwhile<'_>,
) -> Result<bool> {
    let mut standing = stand(vm, host, progress, cancel)?;
    // `meanwhile` holds the VM for itself; that it is being suspended goes on.
    standing.held.take();
    meanwhile(progress);
    let mut q = standing.q.take().context("no QMP")?;
    if let Err(e) = run_from(&vm.dir.join(DIR), vm, &mut q) {
        progress(&format!(
            "its QEMU did not run on ({e:#}): starting it again"
        ));
        drop(q);
        runtime::end_saved(vm, standing.pid)?;
        return Ok(false);
    }
    crate::usb::put_back(vm, &mut q);
    let _ = steps::remove_dir_all(vm.dir.join(USED));
    let_go_of_kept(vm, standing.runs_on_kept);
    Ok(true)
}

/// Removes the QEMU that a suspend of `vm` kept, once the VM runs on without its state: not where
/// it runs on that copy, having been brought back before (`runs_on_kept`), as its next suspend
/// names the files in it.
fn let_go_of_kept(vm: &Vm, runs_on_kept: bool) {
    if !runs_on_kept {
        let _ = steps::remove_dir_all(vm.dir.join(QEMU));
    }
}

/// Lets the guest of `vm` run in the QEMU at `q`, which stands still at the state in `dir`: from
/// here that is used, on the disk before the guest runs, so a host that dies after never loads it.
/// An error leaves it as it was, but where the guest may have written its disks, which the state no
/// longer fits: where QEMU ended once it said that it lets the guest run, and one of them changed.
/// QEMU says so before a CPU of the guest's runs, and can still end first, as where Rootstock can't
/// mark the disks as changed. The state then fits them as before.
fn run_from(dir: &Path, vm: &Vm, q: &mut Qmp) -> Result<()> {
    let used = vm.dir.join(USED);
    let (record, qemu) = (read(vm).ok(), runtime::pid(vm));
    let _ = steps::remove_dir_all(&used);
    crate::os::rename_held(dir, &used, crate::os::HELD_FOLDER)?;
    if let Err(e) = q.cont() {
        let mut fits = !q.resumed();
        // A QEMU that doesn't answer may run the guest yet, and one that closed QMP may still write
        // until its process is gone, which an unknown one never shows.
        if !fits
            && !e.is::<Unanswered>()
            && q.execute("query-status", None).is_err()
            && qemu.is_some_and(|p| runtime::wait_gone(p, END_WAIT))
        {
            fits = record.is_some_and(|r| r.fits());
        }
        if fits {
            crate::os::rename_held(&used, dir, crate::os::HELD_FOLDER)?;
        }
        return Err(e);
    }
    Ok(())
}

/// A VM that is suspended, its QEMU still there and standing still.
struct Standing {
    q: Option<Qmp>,
    pid: i32,
    /// Whether it runs on the QEMU kept for its state, having been brought back before.
    runs_on_kept: bool,
    held: Option<crate::hold::Hold>,
    #[expect(dead_code, reason = "held for its lock alone")]
    under_way: Lock,
}

/// Suspends the running `vm` but for its QEMU's end.
fn stand(
    vm: &Vm,
    host: Host,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Standing> {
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
    let held = crate::hold::of(vm, "suspending it")?;
    let under_way = Lock::new(vm)?;

    let mut q = Qmp::connect(&vm.qmp_socket(), STANDS_WAIT)?;
    if migrating(&mut q)? {
        bail!("{name} is being suspended already");
    }
    let status = q.execute("query-status", None)?;
    if status["running"] != true {
        let status = status["status"].as_str().unwrap_or_default();
        return Err(anyhow::Error::msg(not_running(vm, status)));
    }
    let mut until = None;
    while_it_passes(&mut until, cancel, progress, |_| refuse_now(&mut q, name))?;
    crate::disc::take_out(&mut q, name)?;
    crate::outbox::take_out(&mut q, name)?;
    let tsc_frequency = match vm.config.profile {
        Profile::Q35X86_64 => tsc_frequency(&mut q)?,
        // An emulated arm64 CPU's counter runs at a frequency of the machine's own.
        Profile::VmappleArm64 => 0,
    };
    for left in [PART, USED] {
        let _ = steps::remove_dir_all(vm.dir.join(left));
    }
    let runs_on_kept = runs_on(&steps::canonicalize(&vm.dir)?.join(QEMU), &exe, &args);
    let script = script_of(pid, &exe);
    let (program, args) = keep_qemu(&vm.dir, &exe, args)?;
    let channels = channels(&mut q, vm.config.profile);
    let record = Record {
        version: match channels {
            0 => RECORD_ONE_STREAM,
            _ => RECORD_VERSION,
        },
        suspended: crate::os::now_stamp("%Y-%m-%d %H:%M:%S"),
        script: script.map(|s| program.with_file_name(s)),
        program,
        args,
        tsc_frequency,
        headless: runtime::started_headless(vm),
        state_bytes: 0,
        channel_bytes: vec![0; channels],
        changing: false,
        files: Vec::new(),
    };

    let taken = crate::usb::take_out(vm, &mut q);
    let gone = || runtime::wait_gone(pid, END_WAIT);
    let answer = taken.and_then(|()| {
        while_it_passes(&mut until, cancel, progress, |progress| {
            save(&mut q, vm, record.clone(), progress, cancel, &gone)
        })
    });
    if let Err(mut e) = answer {
        if e.is::<GivenUp>() {
            progress("a forced stop gave its save up: waiting for it to turn off");
            // QMP serves one client, and the stop asks QEMU to quit there.
            drop(q);
            let gone = || runtime::wait_gone(pid, turn_off_wait());
            e = turned_off(vm, &vm.qmp_socket(), &gone);
        } else if runtime::running(vm) {
            crate::usb::put_back(vm, &mut q);
        }
        let_go_of_kept(vm, runs_on_kept);
        return Err(e);
    }
    Ok(Standing {
        q: Some(q),
        pid,
        runs_on_kept,
        held: Some(held),
        under_way,
    })
}

/// Whether the hypervisor failed on `vm`, as its QEMU, at `q`, answers.
fn failed(q: &mut Qmp, vm: &Vm) -> bool {
    let status = q.execute("query-status", None).unwrap_or_default();
    runtime::hypervisor_failed(vm, status["status"].as_str().unwrap_or_default())
}

/// The refusal of a suspend of `vm`, whose guest stands still in QEMU's state `status`.
fn not_running(vm: &Vm, status: &str) -> String {
    let name = vm.name();
    if runtime::hypervisor_failed(vm, status) {
        let why = runtime::Paused::Failed.explain(vm);
        return format!("{name} cannot be suspended: {why}");
    }
    if status == "io-error" {
        return format!(
            "{name} stands still for this computer's disk, and only a running VM can be \
             suspended: reims-ctl list says what it waits for"
        );
    }
    format!(
        "{name} is paused, and only a running VM can be suspended: reims-ctl resume {name} lets \
         it run on"
    )
}

/// What runs the CPU of `vm` on `host` that keeps it from being suspended, a clause after its name:
/// an x86-64 VM is saved with KVM, and an arm64 one where QEMU emulates its CPU.
fn unsaved_cpu(vm: &Vm, host: Host) -> Option<&'static str> {
    let profile = vm.config.profile;
    if crate::engine::suspends(profile, host) {
        return None;
    }
    Some(match profile {
        Profile::Q35X86_64 => "runs without KVM, which a suspend needs",
        Profile::VmappleArm64 => {
            "runs on this computer's own arm64 CPU, and in this version an arm64 VM can be \
             suspended only on an x86-64 computer"
        }
    })
}

/// Whether the interfaces have a suspend for a VM of `profile` on `host`: where [`supported`] refuses
/// none for what runs it. What of the VM itself keeps it from one, they say as it is asked for
/// ([`known_refusal`]).
pub fn offered(profile: Profile, host: Host) -> bool {
    host.os == Os::Linux && crate::engine::suspends(profile, host)
}

/// Refuses a VM this version does not suspend.
pub fn supported(vm: &Vm, host: Host) -> Result<()> {
    let name = vm.name();
    if host.os != Os::Linux {
        bail!("suspend works only on Linux in this version");
    }
    if let Some(why) = unsaved_cpu(vm, host) {
        bail!("{name} {why}");
    }
    if !vm.config.host_disks.is_empty() {
        bail!(
            "{name} has a whole disk of this host's, which the host or another system could write \
             while {name} is suspended: take it back first (reims-ctl disks {name} --remove)"
        );
    }
    Ok(())
}

/// What of the command a VM runs with keeps it from being suspended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keeps {
    /// An installer's drive, by the id [`crate::qemu`] gives it whatever the installer is.
    Installer,
    /// A disk whose writes are lost as its QEMU ends.
    LostWrites,
    /// The host's Wi-Fi or Bluetooth.
    Radio,
}

fn keeps(args: &[String]) -> Option<Keeps> {
    let lost = |a: &String| a == "-snapshot" || a.split(',').any(|o| o == "snapshot=on");
    let radio = |a: &String| {
        let device = a.split(',').next().unwrap_or_default();
        device == crate::wireless::WIFI_DEVICE || device == crate::wireless::BLUETOOTH_DEVICE
    };
    if args.iter().any(|a| a.starts_with("id=installer,")) {
        Some(Keeps::Installer)
    } else if args.iter().any(lost) {
        Some(Keeps::LostWrites)
    } else {
        args.iter().any(radio).then_some(Keeps::Radio)
    }
}

/// Why the running `vm`, `paused` or not, can't be suspended as it is, a sentence or two for beside
/// what suspends it: as far as that is known without asking its QEMU, which [`suspend`] does.
pub fn known_refusal(vm: &Vm, host: Host, paused: bool) -> Option<String> {
    let name = vm.name();
    if paused {
        return Some(format!(
            "{name} is paused, and only a VM that runs can be suspended."
        ));
    }
    if let Some(why) = unsaved_cpu(vm, host) {
        return Some(format!("{name} {why}."));
    }
    if !vm.config.host_disks.is_empty() {
        return Some(format!(
            "{name} has a whole disk of this host's, which may change while {name} is suspended."
        ));
    }
    if !vm.config.usb.is_empty() || vm.config.webcam.pinned().is_some() {
        let devices = crate::usb::host_devices();
        if let Some(d) = usb_storage(vm, &devices) {
            return Some(format!(
                "{name} has the USB disk {}. Eject it in macOS, and take it back first.",
                d.name
            ));
        }
    }
    let (_, args) = running_command(runtime::pid(vm)?).ok()?;
    Some(match keeps(&args)? {
        Keeps::Installer => format!(
            "{name} runs with its installer. Once macOS is installed, take the installer out, \
             and stop and start {name}."
        ),
        Keeps::LostWrites => {
            format!("{name} runs with -snapshot, and loses what it wrote as it ends.")
        }
        Keeps::Radio => {
            format!("{name} uses this host's Wi-Fi or Bluetooth, whose connections can't be saved.")
        }
    })
}

/// Refuses a command whose disks do not outlive its QEMU, or whose radios can't be saved
/// ([`Keeps`]).
fn refuse_command(name: &str, args: &[String]) -> Result<()> {
    match keeps(args) {
        None => Ok(()),
        Some(Keeps::Installer) => bail!(
            "{name} runs with its installer, which goes at a start after it is ejected: once macOS \
             is installed, eject it (reims-ctl eject {name}) if you have not yet, then stop and \
             start {name}, and suspend it then"
        ),
        Some(Keeps::LostWrites) => bail!(
            "{name} runs with -snapshot, or a disk with snapshot=on, whose writes are lost as \
             QEMU ends: it can't be suspended"
        ),
        Some(Keeps::Radio) => bail!(
            "{name} runs with this host's Wi-Fi or Bluetooth, whose connections can't be saved, so \
             it can't be suspended: stop it instead (reims-ctl stop {name}), or turn wireless \
             off (reims-ctl set {name} --wireless false), start it again and suspend it then"
        ),
    }
}

/// The USB disk of `devices` that `vm` is given, if any.
fn usb_storage<'a>(
    vm: &Vm,
    devices: &'a [crate::usb::HostDevice],
) -> Option<&'a crate::usb::HostDevice> {
    let webcam = vm.config.webcam.pinned();
    let given = |d: &crate::usb::HostDevice| vm.config.usb.iter().chain(webcam).any(|u| d.is(u));
    devices
        .iter()
        .find(|d| d.kinds.contains(&"storage") && given(d))
}

/// Refuses a VM that has one of the host's USB disks: the guest would find it gone, as if pulled
/// out, with what it had not written yet lost.
fn refuse_usb_storage(vm: &Vm, devices: &[crate::usb::HostDevice]) -> Result<()> {
    match usb_storage(vm, devices) {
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

/// The most a state of `vm` takes on the disk.
pub fn needs(vm: &Vm) -> u64 {
    vm.config.memory_mib.saturating_add(BESIDE_RAM_MIB) << 20
}

/// Refuses to write a state of `vm` where its directory's file system may not hold a file that
/// large.
pub fn fits(vm: &Vm) -> Result<()> {
    let (needs, name) = (needs(vm), vm.name());
    let what = format!("the memory of {name} can take {} there", size(needs));
    let then = format!("shut it down instead (reims-ctl stop {name})");
    crate::create::check_fits(&vm.dir, needs, &what, &then)
}

/// Refuses a suspend its disk has no room for, with `free` bytes free, or can't hold ([`fits`]).
fn room(vm: &Vm, free: u64) -> Result<()> {
    fits(vm)?;
    let needs = needs(vm);
    if free < needs {
        bail!(
            "suspending {} can take {} on the disk that holds {}, which has {} free: free some \
             space there first",
            vm.name(),
            size(needs),
            crate::paths::tilde(&vm.dir),
            size(free)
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
            "its QEMU, {}, is no longer there: an update removed it. {START_AGAIN}",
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

/// The variable of QEMU's environment that names the program a start ran ([`note_program`]).
const STARTED: &str = "REIMS_CTL_STARTED";

/// Notes `program` in the environment of the QEMU that `cmd` starts with it: it may be a script
/// that sets things up and runs the QEMU beside it by `exec`, of which /proc tells nothing. The
/// note is the process's own, so it is never one of another start, and it names the real
/// directory, which an update that moves a symbolic link leaves.
pub fn note_program(cmd: &mut std::process::Command, program: &Path) {
    let dir = program.parent().and_then(|d| steps::canonicalize(d).ok());
    match dir.zip(program.file_name()) {
        Some((dir, name)) => cmd.env(STARTED, dir.join(name)),
        None => cmd.env_remove(STARTED),
    };
}

/// The name of the script that started QEMU `pid`, whose program is `exe`, where it notes one
/// ([`note_program`]) that lies beside `exe`.
fn script_of(pid: i32, exe: &Path) -> Option<std::ffi::OsString> {
    let env = std::fs::read(format!("/proc/{pid}/environ")).ok()?;
    let noted = (env.split(|&b| b == 0))
        .find_map(|v| v.strip_prefix(STARTED.as_bytes())?.strip_prefix(b"="))?;
    let noted = Path::new(std::str::from_utf8(noted).ok()?);
    let beside = noted.parent() == exe.parent() && noted != exe && noted.is_file();
    noted.file_name().filter(|_| beside).map(Into::into)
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
/// again as the save begins, as the guest runs on until then. reims-graphics without the property is
/// of a QEMU from before any could save: the VM has run since before an update.
fn refuse_now(q: &mut Qmp, name: &str) -> Result<()> {
    let state = q.execute("query-migrate", None)?;
    if let Some(why) = state["blocked-reasons"][0].as_str() {
        return Err(runs_on_for(name, &device_s(why, name)));
    }
    let said = match q.display(SNAPSHOT_REFUSAL) {
        Err(e) if e.to_string().contains("'vmware-svga.") => {
            let why =
                "its graphics are vmware-svga, and only a VM with reims-vgpu's can be suspended";
            return Err(runs_on_for(name, why));
        }
        Err(e) if e.to_string().contains(SNAPSHOT_REFUSAL) => {
            let why = "its reims-vgpu is from before an update, and can't save it";
            return Err(runs_on_for(name, &format!("{why}. {START_AGAIN}")));
        }
        said => said.unwrap_or_default(),
    };
    match said.as_str().unwrap_or_default() {
        "" => Ok(()),
        why => Err(runs_on_for(name, &why.replace("the VM", name))),
    }
}

/// `ask`'s answer, asked again where its refusal is one that can pass by itself ([`CAN_PASS`]), the
/// guest running on in between: until `until`, which the first such refusal of a suspend sets
/// [`PASSING`] ahead, and says so. What `ask` says of its progress is said once, however often it is
/// asked. `cancel` ends it with the refusal.
fn while_it_passes(
    until: &mut Option<Instant>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(&str),
    mut ask: impl FnMut(&mut dyn FnMut(&str)) -> Result<()>,
) -> Result<()> {
    let mut told: Vec<String> = Vec::new();
    loop {
        let asked = ask(&mut |line| {
            if !told.iter().any(|t| t == line) {
                told.push(line.to_owned());
                progress(line);
            }
        });
        let Err(e) = asked else {
            return Ok(());
        };
        let why = format!("{e:#}");
        if !why.contains(CAN_PASS) || cancel.load(Ordering::SeqCst) {
            return Err(e);
        }
        let first = until.is_none();
        if Instant::now() >= *until.get_or_insert_with(|| Instant::now() + PASSING) {
            return Err(e);
        }
        if first {
            progress(&format!(
                "the VM is busy: trying again for up to {} seconds",
                PASSING.as_secs()
            ));
        }
        std::thread::sleep(PASSING_LOOK);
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
/// device's own words, without QEMU's before them, where it is the device that refused, and what to
/// do where a virtual CPU was too late ([`TOO_LATE`]) or none has begun ([`TOO_EARLY`]). One that is
/// only slow makes it at a second try, and one that hangs at none.
fn reason(s: &serde_json::Value, name: &str) -> String {
    let said = s["error-desc"].as_str().unwrap_or("QEMU gave no reason");
    if said.contains(TOO_LATE) {
        return format!(
            "one of its processors did not stop in time, as can happen while this computer is \
             short of memory. Suspend {name} again in a moment; if that keeps failing, shut macOS \
             down in it and start it again"
        );
    }
    if said.contains(TOO_EARLY) {
        return format!("it has only just been started. Suspend {name} again in a moment");
    }
    device_s(said, name)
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

/// The error of a [`save`] that a forced stop gave up: the guest stands still, for the stop to
/// end.
#[derive(Debug)]
struct GivenUp;

impl std::fmt::Display for GivenUp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a forced stop gave its save up")
    }
}

impl std::error::Error for GivenUp {}

/// What the suspend of `vm` says once a forced stop gave its save up: that it is off, once the
/// stop has ended QEMU, which `gone` waits for. Where the stop did not, as one that was itself
/// interrupted, the guest runs on, asked at QMP's `socket`.
fn turned_off(vm: &Vm, socket: &Path, gone: &dyn Fn() -> bool) -> anyhow::Error {
    let name = vm.name();
    if gone() {
        return anyhow!(
            "{name} is off: a forced stop gave its save up. What was unsaved in its open apps is \
             lost; reims-ctl start {name} boots it"
        );
    }
    let runs_on = || -> Result<()> {
        let mut q = Qmp::connect(socket, END_WAIT)?;
        q.cont()?;
        crate::usb::put_back(vm, &mut q);
        Ok(())
    };
    match runs_on() {
        Ok(()) => runs_on_for(
            name,
            "a forced stop gave its save up, but did not turn it off",
        ),
        Err(e) => anyhow!(
            "{name} was not suspended: a forced stop gave its save up, but did not turn it off, \
             and it did not run on ({e:#}): reims-ctl stop {name} --force tries again"
        ),
    }
}

/// Pauses `vm`, has QEMU write its state and `record` into [`DIR`], and leaves QEMU standing
/// still, its state no longer its own. On any failure the part is removed and the guest runs on,
/// or, where QEMU ended, is off: `gone` waits for that, and says it. A save that a forced stop
/// gave up is [`GivenUp`], and its guest stays as it stands.
fn save(
    q: &mut Qmp,
    vm: &Vm,
    record: Record,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
    gone: &dyn Fn() -> bool,
) -> Result<()> {
    let name = vm.name();
    could_be_whole(vm, &record).map_err(|e| runs_on_for(name, &format!("{e:#}")))?;
    // A shutdown of the computer waits for the save for a minute or two at most, then kills it.
    progress(SAVING);
    let part = vm.dir.join(PART);
    let channels = !record.channel_bytes.is_empty();
    // Where `stop`'s answer is lost, the guest can stand still all the same.
    let saved = (q.answers_within(STOP_WAIT))
        .and_then(|()| q.execute("stop", None))
        .and_then(|_| q.answers_within(QMP_WAIT))
        .and_then(|()| save_stopped(q, vm, &part, record, progress, cancel));
    // A QEMU that runs on may be suspended by an older reims-ctl, which listens for one stream alone.
    if channels {
        let _ = q.answers_within(STANDS_WAIT);
        let _ = set_channels(q, 0);
        let _ = q.answers_within(QMP_WAIT);
    }
    let Err(why) = saved else {
        return Ok(());
    };
    let _ = q.answers_within(STANDS_WAIT);
    let given_up = part.join(GIVE_UP).exists();
    let _ = steps::remove_dir_all(&part);
    if given_up {
        return Err(GivenUp.into());
    }
    match q.cont() {
        Ok(()) => Err(runs_on_for(name, &format!("{why:#}"))),
        Err(_) if gone() => Err(anyhow!(
            "{name} is off, and its save was not finished: QEMU ended while it wrote it{}. What was \
             unsaved in its open apps is lost; reims-ctl start {name} boots it",
            runtime::stopped_why(vm).map_or(String::new(), |s| format!(" ({s})"))
        )),
        // It ran as the suspend looked, and may have failed since.
        Err(_) if failed(q, vm) => Err(anyhow!(
            "{name} was not suspended: {why:#}. It did not run on: {}",
            runtime::Paused::Failed.explain(vm)
        )),
        Err(e) => Err(anyhow!(
            "{name} was not suspended: {why:#}. It is paused, and did not run on ({e:#}): \
             reims-ctl resume {name} tries again"
        )),
    }
}

/// Refuses, while the guest still runs, what would keep the save of `vm` with `record` from being
/// whole once its memory is written: a file missing that a start would need, or whose state a
/// record can't hold, and a socket QEMU can't write to. [`save_stopped`] asks the same again at its
/// end, as minutes pass until then.
fn could_be_whole(vm: &Vm, record: &Record) -> Result<()> {
    record.names_what_is_there()?;
    let files = stamps(vm, record)?;
    toml::to_string(&Record {
        files,
        ..record.clone()
    })?;
    socket_uri(vm)?;
    state_socket(vm).map(drop)
}

/// The files whose change `vm`, suspended with `record`, does not come back from, as they are now.
fn stamps(vm: &Vm, record: &Record) -> Result<Vec<Stamp>> {
    (files_of(vm, &record.args).iter())
        .map(|f| Stamp::of(f))
        .collect()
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
    let channels = record.channel_bytes.len();
    let packing = Packing::start(vm, part, channels)?;
    if channels > 0 {
        set_channels(q, channels)?;
    }
    // QEMU's own limit on a migration, 128 MiB/s, is for a network others use.
    q.execute(
        "migrate-set-parameters",
        Some(json!({ "max-bandwidth": 1u64 << 40 })),
    )?;
    q.execute("migrate", Some(json!({ "uri": socket_uri(vm)? })))?;
    let mut told = Instant::now();
    let mut cancelled = false;
    loop {
        let s = q.execute("query-migrate", None)?;
        match s["status"].as_str().unwrap_or("none") {
            "completed" => break,
            // Where the file took no more, as on a full disk, or the state could not be packed, QEMU
            // tells only of a closed socket.
            "failed" => {
                let why = packing.end().err().filter(is_ours);
                return Err(why.unwrap_or_else(|| anyhow!(reason(&s, name))));
            }
            "cancelled" => bail!("it was interrupted"),
            _ => {}
        }
        if !cancelled && (cancel.load(Ordering::SeqCst) || part.join(GIVE_UP).exists()) {
            cancelled = true;
            q.execute("migrate_cancel", None)?;
        }
        if told.elapsed() >= TELL {
            told = Instant::now();
            let written = packing.written.load(Ordering::Relaxed);
            progress(&format!("saving: {} written", size(written)));
        }
        std::thread::sleep(LOOK);
    }
    packing.finish()?;
    record.names_what_is_there()?;
    // QEMU has written the disks' last blocks and let go of them: nothing changes them now.
    record.files = stamps(vm, &record)?;
    // The sync takes seconds on a slow disk, and looks at no cancel.
    progress("saving: writing it to the disk");
    // Windows writes a file out only through a handle that may write it, and renames no
    // directory while a file in it is open: each is closed again here.
    let written = |index: usize| -> Result<u64> {
        let m = steps::open_to_write(stream_file(part, index))
            .and_then(|f| synced(&f).and_then(|()| f.metadata()))
            .context("write the state to the disk")?;
        Ok(m.len())
    };
    record.state_bytes = written(0)?;
    for (i, bytes) in record.channel_bytes.iter_mut().enumerate() {
        *bytes = written(i + 1)?;
    }
    let text = toml::to_string(&record)?;
    private_file(&part.join(RECORD)).and_then(|mut f| {
        std::io::Write::write_all(&mut f, text.as_bytes())?;
        synced(&f)
    })?;
    let _ = sync_dir(part);
    crate::os::rename_held(part, &vm.dir.join(DIR), crate::os::HELD_FOLDER)?;
    Ok(())
}

/// Whether `e` says that the state could not be packed or its file took no more, not that QEMU's end
/// of a socket went.
fn is_ours(e: &anyhow::Error) -> bool {
    e.is::<packed::Unwritten>() || e.is::<packed::Unpacked>()
}

/// A state QEMU writes on the VM's socket ([`Vm::state_socket`]), over its first stream and each of
/// its channels, each packed into its file on a thread of its own. Dropped before its
/// [`Packing::finish`], it ends where it stands.
struct Packing {
    socket: PathBuf,
    /// What the files hold so far.
    written: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<Result<()>>>,
}

impl Packing {
    /// Listens for QEMU, and packs what it writes into new files in `dir`: its first stream's, and one
    /// for each of its `channels`.
    fn start(vm: &Vm, dir: &Path, channels: usize) -> Result<Packing> {
        let files = (0..=channels)
            .map(|i| {
                let at = stream_file(dir, i);
                private_file(&at).with_context(|| format!("create {}", crate::paths::tilde(&at)))
            })
            .collect::<Result<Vec<_>>>()?;
        let socket = state_socket(vm)?;
        let listener = crate::os::UnixListener::bind(&socket)
            .with_context(|| format!("listen on {}", crate::paths::tilde(&socket)))?;
        let written = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (count, stopped, at) = (Arc::clone(&written), Arc::clone(&stop), socket.clone());
        let thread =
            std::thread::spawn(move || pack_streams(&listener, &at, files, &count, &stopped));
        Ok(Packing {
            socket,
            written,
            stop,
            thread: Some(thread),
        })
    }

    /// Waits until all QEMU wrote is in the files.
    fn finish(mut self) -> Result<()> {
        self.joined()
    }

    /// Ends it where it stands: an error where a file took no more.
    fn end(mut self) -> Result<()> {
        self.stop();
        self.joined()
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        // Where QEMU did not connect all its streams, this ends the wait for them.
        let _ = crate::os::connect_within(&self.socket, QMP_WAIT);
    }

    fn joined(&mut self) -> Result<()> {
        let done = self.thread.take().map(|t| t.join());
        let _ = std::fs::remove_file(&self.socket);
        done.unwrap_or(Ok(Ok(())))
            .unwrap_or_else(|_| Err(anyhow!("the thread that writes the state died")))
    }
}

impl Drop for Packing {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.stop();
            let _ = self.joined();
        }
    }
}

/// Takes a connection of QEMU's on `listener`, whose socket is at `at`, for each of `files`, in the
/// order QEMU makes them, its first stream's first, and packs each into its file until all have
/// ended, all on the same threads. A stream whose file takes no more closes its connection, at which
/// QEMU ends its others.
fn pack_streams(
    listener: &crate::os::UnixListener,
    at: &Path,
    mut files: Vec<std::fs::File>,
    written: &AtomicU64,
    stop: &AtomicBool,
) -> Result<()> {
    std::thread::scope(|s| {
        let packers = Arc::new(packed::Packers::start(s, files.len()));
        let mut packs = Vec::new();
        let mut answer = Ok(());
        for file in &mut files {
            let mut qemu = match connected(listener) {
                Ok(qemu) => qemu,
                Err(e) => {
                    answer = Err(e);
                    break;
                }
            };
            let packers = Arc::clone(&packers);
            packs.push(s.spawn(move || packers.pack(&mut qemu, file, written, stop)));
            // It may be this process's own connection, which ends the wait ([`Packing::stop`]).
            if stop.load(Ordering::SeqCst) {
                break;
            }
        }
        // The streams' alone: the threads that pack end with the last of them.
        drop(packers);
        let _ = std::fs::remove_file(at);
        for pack in packs {
            let packed = pack
                .join()
                .unwrap_or_else(|_| Err(anyhow!("a thread that writes the state died")));
            if let Err(e) = packed
                && (answer.is_ok() || is_ours(&e))
            {
                answer = Err(e);
            }
        }
        answer
    })
}

/// QEMU's next connection on `listener`.
fn connected(listener: &crate::os::UnixListener) -> Result<crate::os::UnixStream> {
    // Windows' is this crate's own (os/windows/socket.rs), which the ban does not name.
    #[cfg_attr(unix, expect(clippy::disallowed_methods, reason = "`stop` ends it"))]
    let qemu = listener.incoming().next().context("no connection")?;
    let qemu = qemu.context("QEMU's connection")?;
    crate::os::unless_closed(qemu.set_read_timeout(Some(packed::LOOK)))
        .context("QEMU's connection")?;
    Ok(qemu)
}

/// A packed state whose streams, each on a thread of its own, are unpacked into the VM's QEMU, until
/// this drops.
struct Unpacking {
    stop: Arc<AtomicBool>,
    /// How many bytes QEMU has taken, of all streams.
    given: Arc<AtomicU64>,
    threads: Vec<JoinHandle<Result<(), packed::Broken>>>,
}

/// A connection to QEMU that counts what it takes in [`Unpacking::given`].
struct Giving {
    to: crate::os::UnixStream,
    given: Arc<AtomicU64>,
}

impl std::io::Write for Giving {
    fn write(&mut self, piece: &[u8]) -> std::io::Result<usize> {
        let taken = self.to.write(piece)?;
        self.given.fetch_add(taken as u64, Ordering::SeqCst);
        Ok(taken)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.to.flush()
    }
}

impl Unpacking {
    /// Unpacks the streams in `files` into the QEMU that listens on `vm`'s socket
    /// ([`Vm::state_socket`]): its first, then each channel's. QEMU tells them apart by what they begin
    /// with.
    fn start(vm: &Vm, files: &[PathBuf]) -> Result<Unpacking> {
        let open = |at: &PathBuf| {
            steps::open(at).with_context(|| format!("open {}", crate::paths::tilde(at)))
        };
        let files = files.iter().map(open).collect::<Result<Vec<_>>>()?;
        let socket = vm.state_socket();
        // Dropped where one does not connect, it ends the others.
        let mut unpacking = Unpacking {
            stop: Arc::new(AtomicBool::new(false)),
            given: Arc::new(AtomicU64::new(0)),
            threads: Vec::new(),
        };
        let given = Arc::clone(&unpacking.given);
        let connect = || -> Result<Giving> {
            let to = crate::os::connect_within(&socket, QMP_WAIT).context("connect to QEMU")?;
            crate::os::unless_closed(to.set_write_timeout(Some(packed::LOOK)))
                .context("QEMU's connection")?;
            let given = Arc::clone(&given);
            Ok(Giving { to, given })
        };
        let all = || -> Result<()> {
            for (index, file) in files.into_iter().enumerate() {
                let mut qemu = connect()?;
                let stopped = Arc::clone(&unpacking.stop);
                // QEMU waits for each to begin before it takes the next.
                let thread = std::thread::spawn(move || match index {
                    0 => packed::unpack(&file, &mut qemu, &stopped),
                    _ => packed::unpack_alone(&file, &mut qemu, &stopped),
                });
                unpacking.threads.push(thread);
            }
            Ok(())
        };
        let connected = all();
        let _ = std::fs::remove_file(&socket);
        connected.map(|()| unpacking)
    }

    /// Whether QEMU has taken more of the state than `before`, which it sets to what it has.
    fn goes_on(&self, before: &mut u64) -> bool {
        let now = self.given.load(Ordering::SeqCst);
        std::mem::replace(before, now) != now
    }

    /// What is wrong with the state, where that is why QEMU did not load it.
    fn fault(mut self) -> Option<packed::Broken> {
        self.end()
    }

    /// Ends every stream where it stands: what is wrong with the first that is not whole.
    fn end(&mut self) -> Option<packed::Broken> {
        self.stop.store(true, Ordering::SeqCst);
        let ended: Vec<_> = self.threads.drain(..).map(JoinHandle::join).collect();
        (ended.into_iter().flatten())
            .filter_map(Result::err)
            .find(|b| !matches!(b, packed::Broken::Left))
    }
}

impl Drop for Unpacking {
    fn drop(&mut self) {
        self.end();
    }
}

/// Where the VM's state passes ([`Vm::state_socket`]), its directory made and nothing there.
fn state_socket(vm: &Vm) -> Result<PathBuf> {
    let socket = vm.state_socket();
    crate::vm::check_socket_path(&socket)?;
    if let Some(dir) = socket.parent() {
        crate::os::private_dir(dir)?;
    }
    let _ = std::fs::remove_file(&socket);
    Ok(socket)
}

/// The URI QEMU connects to, or listens on, that socket by.
fn socket_uri(vm: &Vm) -> Result<String> {
    let socket = vm.state_socket();
    let p = socket
        .to_str()
        .context("the runtime directory is not UTF-8")?;
    Ok(format!("unix:{p}"))
}

/// The URI QEMU reads `path` by.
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

/// The files whose change a VM suspended on `args` does not come back from: its own
/// ([`Vm::files`]) and each other disk that `args` have QEMU write, as one of its extra arguments
/// names, whose file system its guest holds in memory too. One it only reads is left out, and so
/// is a device of the host's, whose file tells no change.
///
/// Two of an arm64 VM's own are none of them, and not every such VM has them: the auxiliary storage
/// its restore left, as QEMU has the copy [`Vm::aux_trimmed`], and [`Vm::ambrosia_config`], which a
/// boot alone reads.
fn files_of(vm: &Vm, args: &[String]) -> Vec<PathBuf> {
    use crate::paths::real;
    let on = |a: &str, key: &str| option_value(a, key).is_some_and(|(_, v)| v == "on");
    let mut files = vm.files();
    if let Some(a) = &vm.config.vmapple {
        let unread = [vm.path(&a.aux), vm.ambrosia_config()];
        files.retain(|f| !unread.contains(f));
    }
    for a in args {
        if on(a, "readonly") || on(a, "read-only") || a.starts_with(LOADER) {
            continue;
        }
        let named = ["file", "filename"]
            .iter()
            .filter_map(|key| file_named(a, key));
        for f in named.filter(|f| f.is_file()) {
            if !files.iter().any(|have| real(have) == real(&f)) {
                files.push(f);
            }
        }
    }
    files
}

/// What a VM's own extra arguments gave of `args`, a command of reims-ctl's: all after its last
/// option ([`crate::qemu::LAST`]). `None` where it has none such.
fn extras(args: &[String]) -> Option<&[String]> {
    let last = args.iter().position(|a| a == crate::qemu::LAST)?;
    args.get(last + 2..)
}

/// The files that `args` have QEMU open: its disks, its firmware and its devices' option ROMs.
fn files_named(args: &[String]) -> Vec<PathBuf> {
    let bios = (args.iter().zip(args.iter().skip(1)))
        .filter(|(option, _)| *option == BIOS)
        .map(|(_, path)| PathBuf::from(path));
    (args.iter())
        .flat_map(|a| ["file", "filename", "romfile"].map(|key| file_named(a, key)))
        .flatten()
        .chain(bios)
        .collect()
}

/// The option that names an arm64 VM's firmware, by its path as it is.
const BIOS: &str = "-bios";
/// How the device begins that puts a file into an arm64 VM's memory: the configuration its firmware
/// takes our kexts from.
const LOADER: &str = "loader,";

/// The file that `args[at]` names of what reims-ctl keeps outside a build's directory, and which an
/// update of it may remove: a device's option ROM, an arm64 VM's firmware and that firmware's
/// configuration. Where in the argument it is named, and the path.
fn beside_build(args: &[String], at: usize) -> Option<(std::ops::Range<usize>, PathBuf)> {
    let a = args.get(at)?;
    if at > 0 && args[at - 1] == BIOS {
        return Some((0..a.len(), PathBuf::from(a)));
    }
    let key = if a.starts_with(LOADER) {
        "file"
    } else {
        "romfile"
    };
    let (named, path) = option_value(a, key)?;
    (!path.is_empty()).then(|| (named, PathBuf::from(path.replace(",,", ","))))
}

/// The file option `key` of `arg`, a QEMU option's, names by its whole path: from the root, on Windows
/// from a drive's or a share's.
fn file_named(arg: &str, key: &str) -> Option<PathBuf> {
    let (_, value) = option_value(arg, key)?;
    let path = PathBuf::from(value.replace(",,", ","));
    path.has_root().then_some(path)
}

/// Keeps the QEMU at `exe`, whose command has `args`, in [`QEMU`] of the VM's directory `dir`,
/// and gives the program and the arguments that run it from there, as `args` run it now
/// ([`cleaned`]). `exe` is in the `bin` of its build's directory, all of which is kept; one
/// that is not, a QEMU the user named, is run where it is. What a VM that was brought back runs
/// on is kept already, and stays as it is through every suspend until the VM has ended
/// ([`tidy`]). What is copied is on the disk before the suspend's record is, as nothing else
/// brings the VM back.
fn keep_qemu(dir: &Path, exe: &Path, args: Vec<String>) -> Result<(PathBuf, Vec<String>)> {
    // As /proc names `exe`, which may be there already.
    let kept = steps::canonicalize(dir)?.join(QEMU);
    let mut args = cleaned(args);
    if runs_on(&kept, exe, &args) {
        return Ok((exe.to_path_buf(), args));
    }
    let _ = steps::remove_dir_all(&kept);
    steps::create_dir_all(&kept)?;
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
    for i in 0..args.len() {
        let Some((at, from)) = beside_build(&args, i) else {
            continue;
        };
        if from.starts_with(&kept) {
            continue;
        }
        let to = kept.join(from.file_name().context("an argument names no file")?);
        crate::copy::file(&from, &to, &mut |_| {})
            .with_context(|| format!("keep {}", crate::paths::tilde(&from)))?;
        // `-bios` takes its path as it is, commas and all.
        let bios = i > 0 && args[i - 1] == BIOS;
        let to = if bios {
            to.to_string_lossy().into_owned()
        } else {
            escaped(&to)
        };
        args[i].replace_range(at, &to);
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
    // `/` alone: only Linux keeps a QEMU ([`running_command`]).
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
    a == dir || steps::canonicalize(a).is_ok_and(|a| a == dir)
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
/// makes one, else a copy, and a relative symbolic link as one where it takes those, as FAT and
/// exFAT do not, else what it leads to.
fn link_tree(from: &Path, to: &Path) -> Result<()> {
    steps::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let (src, dst, kind) = (e.path(), to.join(e.file_name()), e.file_type()?);
        if kind.is_dir() {
            link_tree(&src, &dst)?;
        } else if kind.is_symlink() {
            // Its own relative links hold in the copy; another is followed.
            let target = std::fs::read_link(&src)?;
            #[cfg(unix)]
            if target.is_relative() && steps::symlink(&target, &dst).is_ok() {
                continue;
            }
            let target = src.with_file_name(target);
            if !target.is_dir() {
                copy_as_changed(&target, &dst)?;
            } else if steps::canonicalize(from)?.starts_with(steps::canonicalize(&target)?) {
                bail!("{} leads to a folder it is in", crate::paths::tilde(&src));
            } else {
                link_tree(&target, &dst)?;
            }
        } else if steps::hard_link(&src, &dst).is_err() {
            copy_as_changed(&src, &dst)?;
        }
    }
    Ok(())
}

/// Copies the file `src` to `dst`, last changed when `src` was, as a hard link would have it, which
/// tells the build from another ([`same_build`]).
fn copy_as_changed(src: &Path, dst: &Path) -> Result<()> {
    crate::copy::file(src, dst, &mut |_| {})?;
    if let Ok(changed) = std::fs::metadata(src).and_then(|m| m.modified())
        && let Ok(f) = std::fs::OpenOptions::new().write(true).open(dst)
    {
        let _ = f.set_modified(changed);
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
    read_in(&vm.dir)
}

/// The record of the VM whose directory is `dir`.
fn read_in(dir: &Path) -> Result<Record> {
    let at = dir.join(DIR).join(RECORD);
    let text =
        steps::read_to_string(&at).with_context(|| format!("read {}", crate::paths::tilde(&at)))?;
    let record: Record =
        toml::from_str(&text).with_context(|| format!("parse {}", crate::paths::tilde(&at)))?;
    if !(RECORD_UNPACKED..=RECORD_VERSION).contains(&record.version) {
        bail!(
            "a newer reims-ctl suspended it (record {}, and this one reads up to \
             {RECORD_VERSION}): bring it back with that one, or update this one",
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
        for (stream, bytes) in record.streams(&dir) {
            let now = Stamp::of(&stream)?.bytes;
            if now != bytes {
                bail!(
                    "{} has {now} bytes, not the {bytes} it was saved with",
                    crate::paths::tilde(&stream)
                );
            }
            if record.version != RECORD_UNPACKED {
                packed::check(&stream)?;
            }
        }
        if !record.changing
            && let Some(changed) = record.changed()?
        {
            bail!(
                "{} changed since {} was suspended, and the guest, brought back, would destroy \
                 what is on it now",
                crate::paths::tilde(changed),
                vm.name()
            );
        }
        record.names_what_is_there()?;
        Ok(Saved { record, dir })
    };
    checked().map_err(|e| anyhow!("{}", kept(vm, &e)))
}

/// What a start says where it could not bring `vm` back, for `why`: its state is kept, or used up
/// ([`run_from`]), and what to do.
pub fn kept(vm: &Vm, why: &anyhow::Error) -> String {
    let name = vm.name();
    let why = format!("{why:#}");
    if !saved(vm) {
        return format!(
            "{name} came back, and its QEMU ended as it ran on: {why}. What was unsaved in its open \
             apps is lost; reims-ctl start {name} boots it"
        );
    }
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

// ------------------------------------------------------------------ in a snapshot

/// Keeps the state the suspended `vm` has, and the QEMU it comes back on, in the new directory
/// `to` of a snapshot of it: the same files by another name where the file system links them, as
/// nothing writes them again.
pub fn keep_in(vm: &Vm, to: &Path) -> Result<()> {
    crate::os::create_private_dir(to)
        .with_context(|| format!("create {}", crate::paths::tilde(to)))?;
    for part in [DIR, QEMU] {
        let from = vm.dir.join(part);
        if from.is_dir() {
            link_tree(&from, &to.join(part)).context("keep its memory")?;
        }
    }
    Ok(())
}

/// The space the state kept in `from` takes ([`keep_in`]).
pub fn kept_bytes(from: &Path) -> u64 {
    let dir = from.join(DIR);
    (0..)
        .map_while(|i| steps::metadata(stream_file(&dir, i)).ok())
        .map(|m| crate::os::allocated(&m))
        .sum()
}

/// Why the state kept in `from` can't be `vm`'s again; `None` where it can. It names the VM's
/// files by their whole paths, and so does the command it comes back on.
pub fn unfit(vm: &Vm, from: &Path) -> Option<String> {
    let ours = |f: &Path| f.starts_with(&vm.dir) || vm.files().iter().any(|o| o == f);
    match read_in(from) {
        Ok(r) if r.files.iter().all(|f| ours(&f.path)) => None,
        Ok(_) => Some(format!("{} was moved or renamed since", vm.name())),
        Err(e) => Some(format!("{e:#}")),
    }
}

/// Makes `vm`, which is off and has no state, suspended with the one kept in `from`. Its files are
/// taken as they are ([`settle`]), so they have to be as the snapshot has them. Run again after a
/// cut, it ends the same.
pub fn put_in(vm: &Vm, from: &Path) -> Result<()> {
    for left in [PART, USED, QEMU, DIR] {
        let left = vm.dir.join(left);
        if left.exists() {
            steps::remove_dir_all(&left)
                .with_context(|| format!("remove {}", crate::paths::tilde(&left)))?;
        }
    }
    let part = vm.dir.join(PART);
    crate::os::create_private_dir(&part)?;
    link_tree(&from.join(DIR), &part).context("put its memory back")?;
    if from.join(QEMU).is_dir() {
        link_tree(&from.join(QEMU), &vm.dir.join(QEMU)).context("put its QEMU back")?;
    }
    let mut r = read_in(from)?;
    r.changing = true;
    write_record(&part.join(RECORD), &r)?;
    crate::os::rename_held(&part, &vm.dir.join(DIR), crate::os::HELD_FOLDER)?;
    Ok(())
}

/// Refuses `files`, those whose change `vm` does not come back from, where one is none of `kept`, the
/// VM's that a snapshot keeps: another disk's data.
fn all_kept<'a>(
    vm: &Vm,
    files: impl IntoIterator<Item = &'a PathBuf>,
    kept: &[PathBuf],
) -> Result<()> {
    let real = crate::paths::real;
    let ours = |f: &Path| kept.iter().any(|k| real(k) == real(f));
    match files.into_iter().find(|f| !ours(f)) {
        None => Ok(()),
        Some(f) => bail!(
            "{} has {} too, which no snapshot keeps, and it would not fit its memory later",
            vm.name(),
            crate::paths::tilde(f)
        ),
    }
}

/// The arguments of the QEMU the running `vm` runs on.
pub fn arguments(vm: &Vm) -> Result<Vec<String>> {
    let pid = runtime::pid(vm).with_context(|| format!("{} is not running", vm.name()))?;
    Ok(running_command(pid)?.1)
}

/// Refuses, before `vm`, which runs on `args`, is suspended for a snapshot, what [`unsettle`] would
/// refuse once its memory is written: `kept` are the VM's files that the snapshot keeps.
pub fn could_keep(vm: &Vm, args: &[String], kept: &[PathBuf]) -> Result<()> {
    all_kept(vm, &files_of(vm, args), kept)
}

/// Says that reims-ctl changes the files of the suspended `vm` from now ([`Record::changing`]), for
/// a snapshot of it. A file another disk's data is in, which no snapshot keeps, is refused: `kept`
/// are the VM's that one keeps.
pub fn unsettle(vm: &Vm, kept: &[PathBuf]) -> Result<()> {
    let mut r = read(vm)?;
    all_kept(vm, r.files.iter().map(|f| &f.path), kept)?;
    r.changing = true;
    write_record(&vm.dir.join(DIR).join(RECORD), &r)
}

/// Takes the files of the suspended `vm` as they are now for those its guest left.
pub fn settle(vm: &Vm) -> Result<()> {
    let mut r = read(vm)?;
    r.changing = false;
    for f in &mut r.files {
        *f = Stamp::of(&f.path)?;
    }
    write_record(&vm.dir.join(DIR).join(RECORD), &r)
}

/// Writes `r` to a file of its own in the place of `file`, which a snapshot may have by another
/// name.
fn write_record(file: &Path, r: &Record) -> Result<()> {
    crate::record::replace_private(file, toml::to_string(r)?.as_bytes())
        .with_context(|| format!("write {}", crate::paths::tilde(file)))
}

/// Has the guest brought back on the command `args` look at its network anew: the cable of each of
/// its cards goes out and back in, on which macOS gives its address up and asks for one. The guest
/// knows nothing of the time between, in which a bridged VM's address may have become another's. A VM
/// behind this computer has lost its connections: QEMU's network keeps none in a state (libslirp's
/// `slirp_state_save`), and a program that only waits for news would go on waiting. The ports
/// forwarded to the guest are the new QEMU's own.
fn back_on_the_network(args: &[String], q: &mut Qmp) {
    let cards: Vec<&str> = (args.windows(2).filter(|w| w[0] == "-netdev"))
        .filter_map(|w| w[1].split(',').find_map(|o| o.strip_prefix("id=")))
        .collect();
    let mut cables = |up: bool| {
        let mut taken = false;
        for name in &cards {
            let link = json!({ "name": name, "up": up });
            taken |= q.execute("set_link", Some(link)).is_ok();
        }
        taken
    };
    if cables(false) {
        std::thread::sleep(CABLE_OUT);
    }
    cables(true);
}

/// How long the cables are out then: long enough for the guest to see it.
const CABLE_OUT: Duration = Duration::from_secs(1);

impl Saved {
    /// Whether the VM ran with no window.
    pub fn headless(&self) -> bool {
        self.record.headless
    }

    /// The QEMU to run.
    pub fn program(&self) -> PathBuf {
        self.record.program.clone()
    }

    /// The script to start it with, where one did and is there.
    pub fn script(&self) -> Option<PathBuf> {
        self.record.script.clone().filter(|s| s.is_file())
    }

    /// Whether process `pid` is [`Self::program`] with [`Self::args`]: a script can add arguments,
    /// which are there already, or name a QEMU by a path that an update gave to another build.
    pub fn runs(&self, pid: i32) -> bool {
        running_command(pid)
            .is_ok_and(|(exe, args)| exe == self.record.program && args == self.args())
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
    /// state holds them inactive), so until then they stay byte for byte as they were. Setting
    /// `cancel` before it is loaded is such an error.
    pub fn load(
        &self,
        vm: &Vm,
        progress: &mut dyn FnMut(&str),
        cancel: &[&AtomicBool],
    ) -> Result<()> {
        let mut q = Qmp::connect(&vm.qmp_socket(), QMP_WAIT)?;
        progress("bringing it back where it was");
        self.load_on(&mut q, vm, cancel)?;
        self.back(vm, &mut q);
        Ok(())
    }

    /// Finishes a [`Self::load`] into the VM's QEMU at `q` that was cut off, as its reims-ctl was
    /// killed: from its start where QEMU was not told of the state yet, else once QEMU has it all.
    pub fn finish_load(&self, vm: &Vm, q: &mut Qmp) -> Result<()> {
        match q.execute("query-migrate", None)?["status"].as_str() {
            None | Some("none") => self.load_on(q, vm, &[])?,
            // It waits for a packed state on its socket, or that reims-ctl went as it connected.
            Some("setup") if self.record.version != RECORD_UNPACKED => {
                match Unpacking::start(vm, &self.packed()) {
                    Ok(unpacking) => self.run_loaded(q, vm, &[], Some(unpacking))?,
                    Err(nobody) => {
                        std::thread::sleep(CONNECTED_WAIT);
                        if q.execute("query-migrate", None)?["status"] == "setup" {
                            return Err(nobody);
                        }
                        self.run_loaded(q, vm, &[], None)?;
                    }
                }
            }
            // It has it all, or tells that its state broke off as that reims-ctl went.
            Some(_) => self.run_loaded(q, vm, &[], None)?,
        }
        self.back(vm, q);
        Ok(())
    }

    /// Once the guest runs on.
    fn back(&self, vm: &Vm, q: &mut Qmp) {
        crate::usb::put_back(vm, q);
        back_on_the_network(&self.record.args, q);
        // The guest has every byte of it; what does not go now goes at the next start.
        let _ = steps::remove_dir_all(vm.dir.join(USED));
    }

    /// The files of the state's streams.
    fn packed(&self) -> Vec<PathBuf> {
        let streams = self.record.streams(&self.dir).into_iter();
        streams.map(|(at, _)| at).collect()
    }

    fn load_on(&self, q: &mut Qmp, vm: &Vm, cancel: &[&AtomicBool]) -> Result<()> {
        let state = self.dir.join(STATE);
        let packed = self.record.version != RECORD_UNPACKED;
        let uri = if packed {
            state_socket(vm)?;
            socket_uri(vm)?
        } else {
            file_uri(&state)?
        };
        let channels = self.record.channel_bytes.len();
        if channels > 0 {
            set_channels(q, channels)?;
        }
        q.execute(
            "migrate-incoming",
            Some(json!({ "uri": uri, "exit-on-error": false })),
        )?;
        let unpacking = packed
            .then(|| Unpacking::start(vm, &self.packed()))
            .transpose()?;
        self.run_loaded(q, vm, cancel, unpacking)
    }

    /// Waits until QEMU has the whole state, which `unpacking` gives it where it is packed, and lets
    /// the guest run.
    fn run_loaded(
        &self,
        q: &mut Qmp,
        vm: &Vm,
        cancel: &[&AtomicBool],
        unpacking: Option<Unpacking>,
    ) -> Result<()> {
        // QEMU answers nothing while it waits for its channels, which can be until the whole state is
        // read. So `cancel` ends the streams, which ends that wait.
        let stop = unpacking.as_ref().map(|u| Arc::clone(&u.stop));
        std::thread::scope(|s| {
            let (over, ended) = std::sync::mpsc::channel::<()>();
            if let Some(stop) = stop {
                s.spawn(move || {
                    while ended.recv_timeout(LOOK) == Err(RecvTimeoutError::Timeout) {
                        if cancel.iter().any(|c| c.load(Ordering::SeqCst)) {
                            stop.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                });
            }
            let loaded = Self::wait_loaded(q, vm, cancel, unpacking);
            drop(over);
            loaded
        })?;
        if !self.record.channel_bytes.is_empty() {
            // As after a save.
            let _ = set_channels(q, 0);
        }
        // The saved command predates any changes made while the VM ran. Keep that
        // command intact for process identification, and set host policy before cont.
        // Older commands can have an unnamed device with no /peripheral/gfx.
        let gfx = self.record.args.iter().any(|a| {
            a.starts_with("reims-graphics-pci,") && a.split(',').any(|part| part == "id=gfx")
        });
        if gfx {
            let path = json!({ "path": crate::qmp::DISPLAY_PATH });
            let properties = q.execute("qom-list", Some(path))?;
            let list = properties
                .as_array()
                .context("expected display properties")?;
            if list.iter().any(|p| p["name"] == "clipboard") {
                q.set_display("clipboard", json!(vm.config.clipboard))?;
            }
        }
        run_from(&self.dir, vm, q)
    }

    /// Waits until QEMU has the whole state: an error where it has not, or `cancel` came first.
    fn wait_loaded(
        q: &mut Qmp,
        vm: &Vm,
        cancel: &[&AtomicBool],
        mut unpacking: Option<Unpacking>,
    ) -> Result<()> {
        let interrupted = || cancel.iter().any(|c| c.load(Ordering::SeqCst));
        let mut given = 0;
        loop {
            if interrupted() {
                bail!("it was interrupted");
            }
            let s = match q.execute("query-migrate", None) {
                // It may answer nothing until its channels have ended ([`Self::run_loaded`]), however
                // long a large state on a slow disk takes: it hangs only where it takes no more.
                Err(e)
                    if e.is::<Unanswered>()
                        && unpacking.as_ref().is_some_and(|u| u.goes_on(&mut given)) =>
                {
                    continue;
                }
                s => s?,
            };
            match s["status"].as_str().unwrap_or("none") {
                "completed" => break,
                "failed" | "cancelled" if interrupted() => bail!("it was interrupted"),
                // Of a state that broke off, as one found damaged does, QEMU tells only that.
                "failed" | "cancelled" => match unpacking.take().and_then(Unpacking::fault) {
                    Some(fault) => return Err(fault.into()),
                    None => bail!("{}", reason(&s, vm.name())),
                },
                _ => std::thread::sleep(LOOK),
            }
        }
        // QEMU has all of it, so what gave it that ends. It holds the state's files open, and Windows
        // renames no directory while a file in it is open.
        drop(unpacking.take());
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
