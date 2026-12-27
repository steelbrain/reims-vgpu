//! A trial of something a GPU's driver lists and no one has seen it do, run so that the worst it
//! can do is done once: when it runs, what is kept of it, and when it never runs again. The trial
//! itself is a process of its own ([`Start`]); `tried_hevc` is its one user, on Windows, but for
//! [`Kept`], which `graphics::media_foundation` keeps its trial's verdict in too. The module names no driver and calls none, so its tests run on every host.
//!
//! A driver asked for what it cannot do may stop the GPU, and Windows then resets it for every
//! process: the VM's own device may be lost too, though the trial ran in another process.
//! So:
//! - **It runs while no one is there** ([`Rest`]): once every display of the guest has slept for
//!   [`ASLEEP`], the guest has given the GPU next to nothing in the last [`LOOK`], and no other VM
//!   of this library's runs on the PC. Never beside a start.
//! - **Its verdict counts from the next start** ([`Kept::state`]), as a guest's kext reads the
//!   video caps once, as its kernel starts. It is kept for the driver, Mesa's version and the
//!   trial's own number together, and any other has it tried again; an update of the library that
//!   leaves the trial as it was does not.
//! - **A try that never finished is never repeated for that driver** ([`State::Unfinished`]),
//!   whatever Mesa's version or the trial: a marker is on the disk before the trial's process
//!   starts, and goes only once the trial has said its verdict. It stays where that process crashed
//!   or ran out of time, where the VM's process or the PC went down meanwhile, and where the VM's
//!   GPU device was lost during the try or within [`AFTER`] of it.
//! - **None runs on a PC whose last run lost its GPU device** ([`Losses`]), nor in a run that lost
//!   its own.

use std::any::Any;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_video::core::runtime::{Bell, MonoTime, Runtime, park_for_good};
use reims_vgpu_vulkan::core::sync::Mutex;

/// How long every display of the guest has slept before a try.
pub(super) const ASLEEP: Duration = Duration::from_secs(3 * 60);

/// The time over which the guest's work is counted before a try, and until the next look where it
/// was too much.
pub(super) const LOOK: Duration = Duration::from_secs(60);

/// The most command buffers of the guest's in [`LOOK`] that still let a try run. **Measured** on a
/// macOS 26.7.2 guest whose display slept with no app open: 2 to 25 a minute, and macOS's own work
/// in bursts of up to 717, which puts a try off to a later look. An app that draws more than 10 times a
/// second, a command buffer each, holds it off.
pub(super) const QUIET: u64 = 600;

/// How long after a try a loss of the VM's GPU device is still laid to it.
const AFTER: Duration = Duration::from_secs(60);

/// The first line of a verdict's file.
const HEADER: &str = "reims-vgpu trial 1";

/// What is kept of a trial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::graphics) enum State {
    /// Nothing for this driver, Mesa's version and trial: it may be tried.
    New,
    /// A try was begun on this driver and never finished.
    Unfinished,
    /// It passed, with what the trial said of it.
    Passed(String),
    /// It did not, with why.
    Failed(String),
}

/// Where a trial's marker and verdict are kept: two files of a driver's in the library's cache
/// directory.
#[derive(Clone, Debug)]
pub(in crate::graphics) struct Kept {
    marker: PathBuf,
    verdict: PathBuf,
    /// The lines of a verdict's file that say what it is of.
    of: String,
}

impl Kept {
    /// The trial `what` of `driver`, a name that changes with the driver's version and the GPU, for
    /// `trial`, all else its verdict is kept by, in `dir`.
    pub(in crate::graphics) fn new(dir: &Path, what: &str, driver: &str, trial: &str) -> Self {
        let line = |s: &str| s.replace(['\n', '\r'], " ");
        let (driver, trial) = (line(driver), line(trial));
        let file = |kind: &str| dir.join(format!("{what}-{:016x}.{kind}", fnv(&driver)));
        Self {
            marker: file("trying"),
            verdict: file("verdict"),
            of: format!("{HEADER}\ndriver {driver}\nwith {trial}\n"),
        }
    }

    /// What is kept.
    pub(in crate::graphics) fn state(&self) -> State {
        // A marker that cannot be asked after counts as one.
        if !matches!(self.marker.try_exists(), Ok(false)) {
            return State::Unfinished;
        }
        let Ok(text) = std::fs::read_to_string(&self.verdict) else {
            return State::New;
        };
        let said = text
            .strip_prefix(&self.of)
            .and_then(|s| s.strip_suffix('\n'));
        match said.and_then(|said| said.split_once(' ')) {
            Some(("passed", said)) => State::Passed(said.to_owned()),
            Some(("failed", why)) => State::Failed(why.to_owned()),
            _ => State::New,
        }
    }

    /// Marks a try as begun, on the disk by the return: `false` where one was already, another
    /// process's among them. No try is to run where it answers `false` or fails.
    fn begin(&self) -> std::io::Result<bool> {
        let dir = self.marker.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir)?;
        let mut marker = match (OpenOptions::new().write(true).create_new(true)).open(&self.marker)
        {
            Ok(marker) => marker,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(false),
            Err(e) => return Err(e),
        };
        marker.write_all(self.of.as_bytes())?;
        marker.sync_all()?;
        // The file's name is the directory's: on Windows it is flushed with the file.
        #[cfg(unix)]
        File::open(dir)?.sync_all()?;
        Ok(true)
    }

    /// Keeps the finished try's verdict, and then lets its marker go.
    fn end(&self, verdict: &Result<String, String>) -> std::io::Result<()> {
        self.keep(verdict)?;
        std::fs::remove_file(&self.marker)
    }

    /// Keeps `verdict`, of a trial with no marker (`graphics::media_foundation`) too.
    pub(in crate::graphics) fn keep(
        &self,
        verdict: &Result<String, String>,
    ) -> std::io::Result<()> {
        let said = match verdict {
            Ok(said) => format!("passed {said}"),
            Err(why) => format!("failed {why}"),
        };
        let text = format!("{}{}\n", self.of, said.replace(['\n', '\r'], " "));
        if let Some(dir) = self.verdict.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let beside = (self.verdict).with_extension(format!("verdict.{}", std::process::id()));
        std::fs::write(&beside, text)?;
        std::fs::rename(&beside, &self.verdict)
    }

    /// Lets go of a verdict that no longer holds.
    #[cfg(any(windows, test))]
    pub(in crate::graphics) fn forget(&self) {
        let _ = std::fs::remove_file(&self.verdict);
    }

    /// Lets the marker go of a try whose process never started.
    fn not_begun(&self) {
        let _ = std::fs::remove_file(&self.marker);
    }
}

/// FNV-1a of `s`: a file's name for a driver's.
fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Whether the VM's GPU device was lost, in the PC's last run of the library or in this one (the
/// module's docs): a file in the library's cache directory says so to the next run.
pub(crate) struct Losses {
    file: Option<PathBuf>,
    /// The last run lost it.
    before: bool,
    run: Mutex<Run>,
}

/// What [`Losses`] knows of this run.
#[derive(Default)]
struct Run {
    lost: bool,
    /// The try of this run, its clock, and when it ended.
    tried: Option<(Kept, Arc<dyn Runtime>, Option<MonoTime>)>,
}

impl Losses {
    /// What the last run left in `dir`, which this run takes: the next learns of this one alone.
    pub(super) fn new(dir: Option<&Path>) -> Self {
        let file = dir.map(|dir| dir.join("device-lost"));
        let before = (file.as_ref()).is_some_and(|file| std::fs::remove_file(file).is_ok());
        Self {
            file,
            before,
            run: Mutex::default(),
        }
    }

    /// The VM's GPU device was lost: this run tries nothing more, nor does the next, and a try
    /// under way or just ended counts as one that never finished.
    pub(crate) fn lost(&self) {
        let mut run = self.run.lock();
        run.lost = true;
        if let Some(file) = &self.file {
            let _ = file.parent().map(std::fs::create_dir_all);
            let _ = File::create(file).and_then(|file| file.sync_all());
        }
        if let Some((kept, clock, ended)) = run.tried.take()
            && ended.is_none_or(|ended| clock.elapsed_since(ended) <= AFTER)
        {
            // Its marker is there while it runs.
            let _ = kept.begin();
        }
    }

    /// Why nothing is tried in this run, if it is not.
    fn why_not(&self) -> Option<&'static str> {
        if self.run.lock().lost {
            Some("this run lost its GPU device")
        } else {
            self.before.then_some("the last run lost its GPU device")
        }
    }

    /// Marks the try of `kept` as begun ([`Kept::begin`]).
    fn begin(&self, kept: &Kept, clock: &Arc<dyn Runtime>) -> std::io::Result<bool> {
        let mut run = self.run.lock();
        let begun = kept.begin()?;
        if begun {
            run.tried = Some((kept.clone(), Arc::clone(clock), None));
        }
        Ok(begun)
    }

    /// Keeps the verdict of the try of this run, unless the device was lost during it: whether it
    /// did.
    fn end(&self, kept: &Kept, verdict: &Result<String, String>) -> std::io::Result<bool> {
        let mut run = self.run.lock();
        if run.lost {
            return Ok(false);
        }
        kept.end(verdict)?;
        if let Some((_, clock, ended)) = &mut run.tried {
            *ended = Some(clock.now());
        }
        Ok(true)
    }
}

/// A VM's hold of the file that says one runs, shared among the PC's VMs, and a try's of all of it.
struct Running(File);

impl Running {
    /// The hold of `dir`'s file. It waits for nothing: where another VM's try has the file, this
    /// one is not counted.
    fn new(dir: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let file = (OpenOptions::new().write(true).create(true).truncate(false))
            .open(dir.join("running"))?;
        let _ = file.try_lock_shared();
        Ok(Self(file))
    }

    /// `body`'s answer, where no other VM runs; `None` where one does.
    fn alone<R>(&self, body: impl FnOnce() -> R) -> Option<R> {
        let _ = self.0.unlock();
        let answer = self.0.try_lock().is_ok().then(body);
        let _ = self.0.unlock();
        let _ = self.0.try_lock_shared();
        answer
    }
}

/// Who is told what a trial's process answered: `Ok` with its word, or `Err` with how it ended
/// where that was no success.
pub(super) type Answered = Box<dyn FnOnce(Result<String, String>) + Send>;

/// Starts the trial's process, which ends as what it returns drops. `Err` where none started.
pub(super) type Start = Box<dyn Fn(Answered) -> Result<Box<dyn Any + Send>, String> + Send + Sync>;

/// A trial that waits for its moment (the module's docs).
pub(super) struct Rest {
    clock: Arc<dyn Runtime>,
    /// What is tried, as the log names it.
    what: &'static str,
    kept: Kept,
    losses: Arc<Losses>,
    running: Running,
    /// How many command buffers the guest has given the GPU so far.
    work: Box<dyn Fn() -> u64 + Send + Sync>,
    /// Reads the verdict of what the trial's process said.
    read: fn(&str) -> Result<String, String>,
    start: Start,
    state: Mutex<Waits>,
    changed: Bell,
}

/// [`Rest`]'s state.
#[derive(Default)]
struct Waits {
    asleep: bool,
    /// Counts each change of `asleep`: a wait goes on only while it stands.
    turn: u64,
    /// The try was begun, or given up for this run.
    done: bool,
}

impl Rest {
    /// The trial `what` of `kept`, whose files are in `dir`, on the host's `clock`.
    #[expect(
        clippy::too_many_arguments,
        reason = "each is another part of the trial"
    )]
    pub(super) fn new(
        clock: &Arc<dyn Runtime>,
        what: &'static str,
        dir: &Path,
        kept: Kept,
        losses: &Arc<Losses>,
        work: Box<dyn Fn() -> u64 + Send + Sync>,
        read: fn(&str) -> Result<String, String>,
        start: Start,
    ) -> std::io::Result<Arc<Self>> {
        Ok(Arc::new(Self {
            clock: Arc::clone(clock),
            what,
            kept,
            losses: Arc::clone(losses),
            running: Running::new(dir)?,
            work,
            read,
            start,
            state: Mutex::default(),
            changed: Bell::new(),
        }))
    }

    /// Why this run does not try it, if it does not.
    pub(super) fn why_not(&self) -> Option<&'static str> {
        self.losses.why_not()
    }

    /// Every display of the guest sleeps, or one woke.
    pub(super) fn asleep(self: &Arc<Self>, asleep: bool) {
        let turn = {
            let mut state = self.state.lock();
            if state.asleep == asleep || state.done {
                return;
            }
            state.asleep = asleep;
            state.turn = state.turn.wrapping_add(1);
            state.turn
        };
        self.changed.ring();
        if asleep && self.why_not().is_none() {
            let this = Arc::clone(self);
            let waits = Box::new(move || this.wait(turn));
            if let Err(e) = self.clock.spawn("reims-vgpu.graphics-video-trial", waits) {
                log::warn!("hardware video: {}: not tried: no thread ({e})", self.what);
            }
        }
    }

    /// Tries it now, whatever the displays do.
    #[cfg(all(test, windows))]
    pub(super) fn at_once(self: &Arc<Self>) {
        let turn = self.state.lock().turn;
        self.begin(turn);
    }

    /// Whether the displays woke since `turn`, now or before `time` has passed.
    fn woke_within(&self, turn: u64, time: Duration) -> bool {
        let deadline = self.clock.deadline_in(time);
        let woke = || (self.state.lock().turn != turn).then_some(());
        (self.changed)
            .wait_until(&*self.clock, deadline, woke)
            .is_some()
    }

    /// Waits for the moment, on a thread of its own, and tries then; ends with no try where a
    /// display wakes first.
    fn wait(self: &Arc<Self>, turn: u64) {
        if self.woke_within(turn, ASLEEP.saturating_sub(LOOK)) {
            return;
        }
        loop {
            let before = (self.work)();
            if self.woke_within(turn, LOOK) {
                return;
            }
            if (self.work)().saturating_sub(before) <= QUIET && self.tried(turn) {
                return;
            }
        }
    }

    /// Tries it now, unless another VM runs: whether nothing is left to wait for.
    fn tried(self: &Arc<Self>, turn: u64) -> bool {
        self.running.alone(|| self.begin(turn)).is_some()
    }

    /// Begins the try, and waits for its end.
    fn begin(self: &Arc<Self>, turn: u64) {
        {
            let mut state = self.state.lock();
            if state.done || state.turn != turn {
                return;
            }
            state.done = true;
        }
        let what = self.what;
        if let Some(why) = self.why_not() {
            log::info!("hardware video: {what}: not tried: {why}");
            return;
        }
        // No process is started once the host's exit began, which waits for this start and not for
        // the trial.
        let Some(step) = self.clock.exit_step() else {
            park_for_good()
        };
        match self.losses.begin(&self.kept, &self.clock) {
            Ok(true) => {}
            Ok(false) => {
                log::info!("hardware video: {what}: not tried: another VM tries it");
                return;
            }
            Err(e) => {
                log::warn!("hardware video: {what}: not tried: its marker was not kept: {e}");
                return;
            }
        }
        let from = self.clock.now();
        let ended = Arc::new((Mutex::new(false), Bell::new()));
        let (this, tell) = (Arc::clone(self), Arc::clone(&ended));
        let answered = Box::new(move |said| {
            this.ended(said, from);
            *tell.0.lock() = true;
            tell.1.ring();
        });
        let started = (self.start)(answered);
        drop(step);
        match started {
            Ok(process) => {
                (ended.1).wait(&*self.clock, || ended.0.lock().then_some(()));
                drop(process);
            }
            Err(why) => {
                self.kept.not_begun();
                log::warn!("hardware video: {what}: not tried: {why}");
            }
        }
    }

    /// The trial's process answered `said`: its verdict is kept, where it gave one.
    fn ended(&self, said: Result<String, String>, from: MonoTime) {
        let (what, took) = (self.what, self.clock.elapsed_since(from).as_millis());
        let verdict = match said.as_deref().map(str::trim) {
            Ok("") => Err("it said nothing".to_owned()),
            Ok(said) => Ok((self.read)(said)),
            Err(how) => Err(how.to_owned()),
        };
        let kept = match &verdict {
            Ok(verdict) => self.losses.end(&self.kept, verdict),
            Err(_) => Ok(false),
        };
        match (verdict, kept) {
            (Ok(Ok(said)), Ok(true)) => log::info!(
                "hardware video: {what}: tried in {took} ms, and it passed: {said}; offered from \
                 the next start"
            ),
            (Ok(Err(why)), Ok(true)) => {
                log::warn!("hardware video: {what}: tried in {took} ms, and not offered: {why}")
            }
            (Ok(_), Ok(false)) => log::warn!(
                "hardware video: {what}: tried in {took} ms, and never again with this driver: \
                 the VM's GPU device was lost meanwhile"
            ),
            (Err(how), _) => log::warn!(
                "hardware video: {what}: its try did not finish in {took} ms, and there is none \
                 again with this driver: {how}"
            ),
            (_, Err(e)) => log::warn!(
                "hardware video: {what}: tried in {took} ms, and its verdict was not kept: {e}"
            ),
        }
    }
}

#[cfg(test)]
mod tests;
