//! What an update of reims-ctl changes in the VMs an older one made: each migration runs once, at
//! the first run of the new reims-ctl (the restart after `update`, or any later command), on every
//! VM it is for, a running one too, as QEMU reads a VM's settings at its start. A VM another
//! reims-ctl is using then, one that is suspended, whose settings can't change until it is back, and
//! one whose settings can't be read, as on a drive that is not plugged in, get it at their next
//! start ([`at_start`]). Each change is told in one line a VM, and a VM it can't change stays as it
//! was, told why and how to change it by hand.
//!
//! The record is `migrations.toml` in the config directory: `done`, the last migration run, and
//! `deferred`, the directories of the VMs that wait for their next start. A lock beside it,
//! `migrations.lock`, keeps two reims-ctl starting at once from migrating a VM twice.
//!
//! Migrations 1 to 4, of 11-07 and 11-08, made again the OpenCore images of VMs from before this
//! device and its kexts. They do nothing now, as a start makes such an image again whenever it
//! finds one ([`crate::runtime::prepare`]); their numbers stay, as the record counts from them.
//! Migrations 5 to 7 change only a VM's settings:
//! - Migration 5 is for the VMs given a GPU from `reims-ctl gpus` by a reims-ctl that named it by
//!   its driver's manifest alone, which hid the host's other GPUs from the library: where the
//!   host's list has that GPU, by its manifest, name and any device ID, its settings name it as a
//!   pick from the list does now ([`crate::gpu::GpuInfo::to_config`]), by its IDs where those
//!   name it. A running VM's too: QEMU reads them at the VM's next start. The host's GPUs are
//!   listed once a run, and only for a VM that has such a GPU.
//! - Migration 6 is for the VMs whose GPU a reims-ctl saved under a driver's manifest whose probe
//!   finds GPUs of other drivers too ([`crate::gpu`], "A probe past its manifest"), which does
//!   not name that GPU: as a user's Windows host saved a GTX 1650 Ti under Intel's manifest,
//!   with no IDs. Where that manifest's probe now goes past it and finds one GPU of the
//!   settings' name and any device ID, they name it as a pick of that GPU from the list does
//!   now, by its IDs, as migration 5's do; a running VM's too, and the probes run as migration
//!   5's list does.
//! - Migration 7 is for the VMs whose settings name a QEMU, accelerator, CPU or option ROM of
//!   their own, or keep their OpenCore image as it is, which a reims-ctl of 2026-12-11 wrote
//!   and this one reads past ([`crate::vm::RETIRED_PER_VM`]): their settings are saved without
//!   them, and the line names them. A running VM's too: QEMU reads its settings at the VM's next
//!   start.

use crate::gpu::GpuInfo;
use crate::paths;
use crate::vm::{CONFIG_FILE, Registry, Vm};
use anyhow::{Context, Result};
use reims_restore::sys::steps;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The migrations this reims-ctl carries: 1 to this.
pub const CURRENT: u32 = 7;

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
struct State {
    /// The last migration run.
    #[serde(default)]
    done: u32,
    /// The VMs that wait for their next start, by their directories: those another reims-ctl was
    /// using then, that were suspended, or whose settings could not be read, and those whose snapshot from before a
    /// migration was restored ([`defer`]).
    #[serde(default)]
    deferred: Vec<PathBuf>,
}

fn state_file() -> PathBuf {
    paths::config_dir().join("migrations.toml")
}

/// The migrations' record: none run where there is no file. An error where there is one this
/// build can't read, or can't read as the record: taken for none run, every migration would run
/// again on each VM, at every run, since its save is refused over the file
/// ([`crate::record::old_text`]).
fn load() -> Result<State> {
    let file = state_file();
    match steps::read_to_string(&file) {
        Ok(text) => toml::from_str(&text).with_context(|| format!("parse {}", file.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(State::default()),
        Err(e) => Err(e).with_context(|| format!("read {}", file.display())),
    }
}

/// Writes `state` over its file as it is, keeping what another build of reims-ctl wrote there in
/// its place and form ([`crate::record::text_over`]); refused, with the file left as it is, where
/// this build can't read it or keep what it holds ([`crate::record::Refused`]).
fn save(state: &State) -> Result<()> {
    let file = state_file();
    steps::create_dir_all(file.parent().unwrap())?;
    crate::record::save(state, &file, &[])
}

/// How long a run waits for another's migrations, which ask each of the host's GPU drivers: past
/// it, that one stands still, as on a VM's drive that no longer answers.
const OTHERS: Duration = Duration::from_secs(60);

/// The migrations' lock, held until it drops; None where it can't be taken within `limit`, which
/// migrates nothing this run.
fn lock(limit: Duration) -> Option<File> {
    let file = paths::config_dir().join("migrations.lock");
    steps::create_dir_all(file.parent()?).ok()?;
    let f = steps::create(&file).ok()?;
    crate::os::lock_within(&f, limit).then_some(f)
}

/// What a migration does to a VM.
#[derive(Debug, PartialEq)]
enum Plan {
    /// Nothing: a VM the migration is not for.
    Skip,
    /// It is in use, or suspended: at its next start.
    Defer,
    /// Its settings can't be read, by this error: at its next start.
    Unread(String),
    /// Migrations 5 and 6: its GPU's settings replaced by these.
    Gpu(crate::vm::Gpu),
    /// Migration 7: its settings saved without these, which it names, as
    /// [`crate::vm::RETIRED_PER_VM`] writes them.
    Retired(Vec<&'static str>),
}

/// Migration 5's plan for `vm`, of the host's GPUs `gpus`, asked only where its settings name a
/// GPU of the list by its driver's manifest and name with no IDs: the settings a pick of that
/// GPU from the list gives, where they name it by its IDs and the list has one GPU of that
/// manifest, name and device ID (where the settings keep one).
fn plan_5(vm: &Vm, gpus: impl FnOnce() -> Vec<GpuInfo>) -> Plan {
    let g = &vm.config.gpu;
    let (Some(file), Some(name), None) = (&g.driver_file, &g.name, &g.select) else {
        return Plan::Skip;
    };
    let gpus = gpus();
    let listed: Vec<&GpuInfo> = (gpus.iter())
        .filter(|l| {
            &l.driver_file == file
                && &l.name == name
                && g.device_id.is_none_or(|id| id == l.device_id)
        })
        .collect();
    match listed.as_slice() {
        [only] if only.to_config().select.is_some() => Plan::Gpu(only.to_config()),
        _ => Plan::Skip,
    }
}

/// Migration 6's plan for `vm`, of what each of the host's manifests' probes found, `probes`,
/// asked only where its settings name a GPU by its driver's manifest and name with no IDs: where
/// the probe of that manifest went past it ([`crate::gpu::went_past`]) and found one GPU of that
/// name and device ID (where the settings keep one), the settings a pick of the GPU of its IDs
/// from the list gives, where they name it by its IDs.
fn plan_6(vm: &Vm, probes: impl FnOnce() -> Vec<Vec<GpuInfo>>) -> Plan {
    let g = &vm.config.gpu;
    let (Some(file), Some(name), None) = (&g.driver_file, &g.name, &g.select) else {
        return Plan::Skip;
    };
    let probes = probes();
    let found: Vec<(u32, u32)> = (probes.iter())
        .filter(|p| p.iter().any(|f| &f.driver_file == file) && crate::gpu::went_past(p))
        .flatten()
        .filter(|f| &f.name == name && g.device_id.is_none_or(|id| id == f.device_id))
        .map(|f| (f.vendor_id, f.device_id))
        .collect();
    let [ids] = found.as_slice() else {
        return Plan::Skip;
    };
    let gpus = crate::gpu::from_probes(probes);
    let listed: Vec<&GpuInfo> = (gpus.iter())
        .filter(|l| (l.vendor_id, l.device_id) == *ids)
        .collect();
    match listed.as_slice() {
        [only] if only.to_config().select.is_some() => Plan::Gpu(only.to_config()),
        _ => Plan::Skip,
    }
}

/// Migration 7's plan for `vm`: the settings of [`crate::vm::RETIRED_PER_VM`] its file names,
/// which its load read past.
fn plan_7(vm: &Vm) -> Plan {
    let saved = match steps::read_to_string(vm.dir.join(CONFIG_FILE)) {
        Ok(text) => text,
        Err(e) => return Plan::Unread(e.to_string()),
    };
    let Ok(saved) = saved.parse::<toml::Table>() else {
        return Plan::Skip;
    };
    let named: Vec<&'static str> = crate::vm::RETIRED_PER_VM
        .into_iter()
        .filter(|key| {
            let (table, key) = key
                .split_once('.')
                .map_or((None, *key), |(t, k)| (Some(t), k));
            match table {
                None => saved.contains_key(key),
                Some(t) => saved
                    .get(t)
                    .and_then(toml::Value::as_table)
                    .is_some_and(|t| t.contains_key(key)),
            }
        })
        .collect();
    if named.is_empty() {
        Plan::Skip
    } else {
        Plan::Retired(named)
    }
}

/// What each of the host's manifests' probes found ([`crate::gpu::probes`]), probed at the first
/// ask of a run.
fn host_probes() -> Vec<Vec<GpuInfo>> {
    static PROBED: std::sync::OnceLock<Vec<Vec<GpuInfo>>> = std::sync::OnceLock::new();
    PROBED.get_or_init(crate::gpu::probes).clone()
}

/// The host's GPUs ([`crate::gpu::list`]), from [`host_probes`].
fn host_gpus() -> Vec<GpuInfo> {
    crate::gpu::from_probes(host_probes())
}

/// Migration `n`'s plan for `vm`.
fn plan_of(n: u32, vm: &Vm) -> Plan {
    match n {
        5 => plan_5(vm, host_gpus),
        6 => plan_6(vm, host_probes),
        7 => plan_7(vm),
        _ => Plan::Skip,
    }
}

/// What [`run`] says first, and in place of what it changed where that is nothing.
const UPDATED: &str = "reims-ctl is updated. What the update changes in the VMs an older one made:";
const NOTHING: &str = "nothing: each VM is as this reims-ctl makes them.";

/// Those of the lines `said` by [`run`] that say what it changed or left, for a box whose title says
/// the rest.
pub fn changed(mut said: Vec<String>) -> Vec<String> {
    said.retain(|s| s != UPDATED && s != NOTHING);
    said
}

/// Runs the migrations this reims-ctl carries that have not run, on every VM in the registry,
/// telling `say` what each did. Where none has run yet and there are VMs, the first line says the
/// update worked. A record that can't be written is told, and the migrations run again next time.
/// One that can't be read is told, and none runs until it can be. So is another reims-ctl that has
/// them under way and does not end.
pub fn run(say: &mut dyn FnMut(&str)) {
    run_within(OTHERS, say)
}

/// [`run`], waiting up to `limit` for another reims-ctl's.
fn run_within(limit: Duration, say: &mut dyn FnMut(&str)) {
    if load().is_ok_and(|state| state.done >= CURRENT) {
        return;
    }
    let Some(_lock) = lock(limit) else {
        return say(
            "reims-ctl's update of its VMs waits: another reims-ctl is at it, or its lock can't be \
             taken",
        );
    };
    let mut state = match load() {
        Ok(state) => state,
        Err(e) => return say(&format!("reims-ctl's update of its VMs waits: {e:#}")),
    };
    if state.done >= CURRENT {
        return;
    }
    let registry = match Registry::load() {
        Ok(r) => r,
        Err(e) => return say(&format!("reims-ctl's update of its VMs waits: {e:#}")),
    };
    if !registry.vms.is_empty() {
        say(UPDATED);
    }
    let mut told = false;
    for e in &registry.vms {
        let mut vm = match Vm::load(&e.dir) {
            Ok(vm) => vm,
            Err(err) => {
                say(&format!(
                    "{}: left as it was, and updated at its next start: {err:#}",
                    e.name
                ));
                told = true;
                if !state.deferred.iter().any(|d| same_dir(d, &e.dir)) {
                    state.deferred.push(e.dir.clone());
                }
                continue;
            }
        };
        // A VM that waited for its start since an earlier update still has every migration to run.
        let waited = state.deferred.iter().any(|d| same_dir(d, &vm.dir));
        let first = if waited { 1 } else { state.done + 1 };
        // One another command holds waits: it may be starting it, or changing its settings. So
        // does a suspended one, whose settings can't change.
        let held = crate::hold::of(&vm, "updating it");
        // Its settings as they are now that it is held: another command may have saved them.
        if held.is_ok()
            && let Ok(now) = Vm::load(&e.dir)
        {
            vm = now;
        }
        let waits = held.is_err() || crate::suspend::saved(&vm);
        let mut defer = false;
        for n in first..=CURRENT {
            let p = match plan_of(n, &vm) {
                p if p != Plan::Skip && waits => Plan::Defer,
                p => p,
            };
            defer = matches!(p, Plan::Defer | Plan::Unread(_));
            if let Some(line) = carry_out(&mut vm, p, n) {
                say(&line);
                told = true;
            }
            if defer {
                break;
            }
        }
        if !defer {
            state.deferred.retain(|d| !same_dir(d, &vm.dir));
        } else if !waited {
            state.deferred.push(vm.dir.clone());
        }
    }
    if !registry.vms.is_empty() && !told {
        say(NOTHING);
    }
    state.done = CURRENT;
    if let Err(e) = save(&state) {
        say(&format!(
            "reims-ctl couldn't record its update of the VMs ({e:#}): it runs again next time"
        ));
    }
}

/// The last migration run: the level a VM's snapshot records ([`crate::snapshot`]). An error,
/// naming the record, where it can't be read ([`load`]): a snapshot taken then would record a
/// level that isn't known, so a snapshot waits until it can be read.
pub fn level() -> Result<u32> {
    load().map(|state| state.done)
}

/// Has the migrations run again on the VM in `dir` at its next start ([`at_start`]): its
/// snapshot, restored, is of an older level, from before some of them ran. An error where that
/// can't be recorded: the migrations' lock can't be taken, or their record read or written.
pub fn defer(dir: &Path) -> Result<()> {
    let _lock = lock(OTHERS).context("reims-ctl's migrations lock can't be taken")?;
    let mut state = load()?;
    if !state.deferred.iter().any(|d| same_dir(d, dir)) {
        state.deferred.push(dir.to_path_buf());
        save(&state)?;
    }
    Ok(())
}

/// At a start of a stopped VM, the migrations that waited for it, now, telling `progress`.
/// None where the migrations' record can't be read, which [`run`] tells. The record names the VM
/// until they are done, so a start killed among them leaves them to the next, where those that ran
/// find nothing to do.
pub fn at_start(vm: &mut Vm, progress: &mut dyn FnMut(&str)) {
    let deferred = |state: State| state.deferred.iter().any(|d| same_dir(d, &vm.dir));
    if !load().is_ok_and(deferred) {
        return;
    }
    let Some(_lock) = lock(OTHERS) else { return };
    let Ok(mut state) = load() else { return };
    if !state.deferred.iter().any(|d| same_dir(d, &vm.dir)) {
        return;
    }
    let name = format!("{}: ", vm.name());
    let mut unread = false;
    for n in 1..=CURRENT {
        let p = plan_of(n, vm);
        unread |= matches!(p, Plan::Unread(_));
        if let Some(line) = carry_out(vm, p, n) {
            progress(line.strip_prefix(&name).unwrap_or(&line));
        }
    }
    if unread {
        return;
    }
    state.deferred.retain(|d| !same_dir(d, &vm.dir));
    if let Err(e) = save(&state) {
        progress(&format!(
            "reims-ctl couldn't record its update of this VM ({e:#}): it runs again at the next \
             start"
        ));
    }
}

/// Whether `a` and `b` are one directory: by their paths alone where either is not there, as two
/// on a drive that is not plugged in.
fn same_dir(a: &Path, b: &Path) -> bool {
    a == b || steps::canonicalize(a).is_ok_and(|a| steps::canonicalize(b).is_ok_and(|b| a == b))
}

/// Carries out migration `n`'s `plan` on `vm`: the line telling what happened, or None where
/// nothing did.
fn carry_out(vm: &mut Vm, plan: Plan, n: u32) -> Option<String> {
    let name = vm.name().to_string();
    match plan {
        Plan::Skip => None,
        Plan::Defer if crate::suspend::saved(vm) => Some(format!(
            "{name} is suspended: it is updated at its first start after it is back"
        )),
        Plan::Defer => Some(format!(
            "{name} is in use by another reims-ctl: it is updated at its next start"
        )),
        Plan::Unread(why) => Some(format!(
            "{name}: left as it was, and updated at its next start: {why}"
        )),
        Plan::Gpu(gpu) => Some(match pick_gpu(vm, gpu, n) {
            Ok(line) => format!("{name}: {line}"),
            Err(e) => format!(
                "{name}: left as it was: {e:#}; reims-ctl set {name} --gpu NUMBER picks its GPU \
                 again, from reims-ctl gpus"
            ),
        }),
        Plan::Retired(keys) => {
            let keys: Vec<&str> = keys
                .iter()
                .map(|k| k.rsplit('.').next().unwrap_or(k))
                .collect();
            // A start renewed no image of a VM that kept its own: now one may.
            let image = if keys.contains(&"keep_opencore") {
                let format = vm.config.q35.as_ref().map(|q| q.opencore_format);
                format!(
                    "; a start may now make its OpenCore image new, and the one it replaces in \
                     the VM's directory then stays there as {}",
                    crate::opencore::kept_name(format.unwrap_or_default())
                )
            } else {
                String::new()
            };
            let keys = match keys.as_slice() {
                [one] => one.to_string(),
                [first @ .., last] => format!("{} and {last}", first.join(", ")),
                [] => String::new(),
            };
            Some(match vm.save() {
                Ok(()) => format!(
                    "{name}: its settings named {keys}, which no VM chooses now: they are \
                     dropped, and it starts as every VM does, on the QEMU, accelerator, CPU and \
                     option ROM reims-ctl gives it{image}"
                ),
                Err(e) => format!(
                    "{name}: left as it was: {e:#}; reims-ctl reads past its settings' {keys}, \
                     and their next save drops them{image}"
                ),
            })
        }
    }
}

/// Gives `vm` the GPU settings `gpu` and saves them (migration `n`, 5 or 6); what changed, or an
/// error with the VM as it was.
fn pick_gpu(vm: &mut Vm, gpu: crate::vm::Gpu, n: u32) -> Result<String> {
    let before = std::mem::replace(&mut vm.config.gpu, gpu);
    if let Err(e) = vm.save() {
        vm.config.gpu = before;
        return Err(e);
    }
    let g = &vm.config.gpu;
    let why = match n {
        5 => "instead of hiding the host's other GPUs, so its window can be drawn on the GPU \
              your desktop runs on"
            .to_string(),
        _ => format!(
            "instead of by the Vulkan driver file it was saved with, {}, which finds GPUs of \
             other drivers too",
            (before.driver_file.as_deref())
                .and_then(Path::file_name)
                .unwrap_or_default()
                .to_string_lossy()
        ),
    };
    Ok(format!(
        "its GPU, {}, is now picked by its IDs ({}) {why}",
        g.name.as_deref().unwrap_or("?"),
        g.select.as_deref().unwrap_or("?"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use reims_restore::sys::steps::Turns;

    /// A reims-ctl that stands still in its migrations holds up no other for good: that one says
    /// so, goes on, and leaves them to the next run.
    #[test]
    fn migrations_that_never_end_hold_no_other_reims_ctl() {
        let _env = crate::testenv::Env::new("migrate-stuck");
        let other = lock(OTHERS).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut said = Vec::new();
            run_within(Duration::from_millis(300), &mut |l| said.push(l.to_owned()));
            let _ = tx.send(said);
        });
        let said = rx.recv_timeout(Duration::from_secs(30));
        let said = said.expect("it still waits after 30 s");
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("another reims-ctl is at it"), "{said:?}");
        assert_eq!(level().unwrap(), 0);
        drop(other);
        run(&mut |_| {});
        assert_eq!(level().unwrap(), CURRENT);
    }

    /// An x86-64 VM in `dir`, named after it.
    fn vm(dir: &Path) -> Vm {
        std::fs::create_dir_all(dir).unwrap();
        let config = format!(
            r#"
            name = "{name}"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.img"
            disk_format = "raw"
            graphics = "reims-vgpu"
            [q35]
            opencore = "opencore.img"
            opencore_format = "raw"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#,
            name = dir.file_name().unwrap().to_string_lossy()
        );
        std::fs::write(dir.join(CONFIG_FILE), config).unwrap();
        Vm::load(dir).unwrap()
    }

    /// [`vm`] whose settings name a QEMU of its own, which migration 7 drops.
    fn vm_with_a_qemu(dir: &Path) -> Vm {
        vm(dir);
        let file = dir.join(CONFIG_FILE);
        let text = std::fs::read_to_string(&file).unwrap();
        let own = "qemu = \"/opt/qemu-system-x86_64\"\ncpus = 2\n";
        std::fs::write(&file, text.replacen("cpus = 2\n", own, 1)).unwrap();
        Vm::load(dir).unwrap()
    }

    /// What [`run`] said.
    fn ran() -> Vec<String> {
        let mut said = Vec::new();
        run(&mut |s| said.push(s.to_string()));
        said
    }

    /// The migrations' record is on the disk before the save's rename gives it its name.
    #[test]
    fn the_migrations_record_is_synced_before_it_is_renamed() {
        let _env = crate::testenv::Env::new("synced-migrations");
        let save = || save(&State::default());
        crate::record::assert_synced_before_renamed(&state_file(), &save);
    }

    /// The migrations' save over a record this build can't read, as one that isn't UTF-8 or that
    /// its mode keeps from the user, is refused, naming the file, and leaves the file byte for
    /// byte.
    #[test]
    fn the_migrations_save_over_a_record_this_build_cannot_read_leaves_it() {
        let _env = crate::testenv::Env::new("unreadable-migrations");
        let state = State {
            done: CURRENT,
            deferred: vec![],
        };
        crate::record::assert_unreadable_refused(&state_file(), &|| save(&state));
    }

    /// A migrations' record this build can't read, one that isn't UTF-8 or that isn't the record
    /// (a `done` that isn't a number), is not taken for none run: no migration runs, the run says
    /// why, naming the file, and the record is left byte for byte.
    #[test]
    fn a_migrations_record_this_build_cannot_read_runs_none() {
        let _env = crate::testenv::Env::new("unreadable-migrations-run");
        let file = state_file();
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let held: [&[u8]; 2] = [b"done = \"\xff\"\n", b"done = \"six\"\n"];
        for held in held {
            std::fs::write(&file, held).unwrap();
            let mut said = Vec::new();
            run(&mut |s| said.push(s.to_string()));
            assert_eq!(said.len(), 1, "{said:?}");
            assert!(
                said[0].starts_with("reims-ctl's update of its VMs waits: "),
                "{said:?}"
            );
            assert!(said[0].contains("migrations.toml"), "{said:?}");
            assert_eq!(std::fs::read(&file).unwrap(), held);
        }
    }

    /// The migrations' record keeps what a newer reims-ctl wrote into it: a key of its own and a
    /// table of its own stay as written, byte for byte, as the last migration run changes, whose
    /// line is all that changes.
    #[test]
    fn the_migrations_record_keeps_what_a_newer_build_wrote() {
        let env = crate::testenv::Env::new("newer-migrations");
        save(&State {
            done: 3,
            deferred: vec![env.root.join("vms/a")],
        })
        .unwrap();
        let file = state_file();
        let ours = std::fs::read_to_string(&file).unwrap();
        let newer = ours.replacen("done = 3\n", "done = 3\nstarted = \"2026-12-03\"\n", 1)
            + "\n[notes]\nskipped = [\"b\"]\n";
        assert!(newer.contains("started = "), "{newer}");
        std::fs::write(&file, &newer).unwrap();
        let mut state = load().unwrap();
        assert_eq!(state.done, 3);
        state.done = 4;
        save(&state).unwrap();
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            newer.replacen("done = 3\n", "done = 4\n", 1)
        );
    }

    /// A VM whose settings, as a reims-ctl before migration 5 saved a pick from `reims-ctl gpus`,
    /// end with `gpu`, its `[gpu]` table.
    fn vm_with_gpu(dir: &Path, gpu: &str) -> Vm {
        vm(dir);
        let file = dir.join(CONFIG_FILE);
        let text = std::fs::read_to_string(&file).unwrap() + gpu;
        std::fs::write(&file, text).unwrap();
        Vm::load(dir).unwrap()
    }

    /// A GPU of the host's list.
    fn listed(name: &str, ids: (u32, u32), kind: &str, file: &str) -> GpuInfo {
        GpuInfo {
            name: name.into(),
            vendor_id: ids.0,
            device_id: ids.1,
            kind: kind.into(),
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

    const NVIDIA: &str = "/usr/share/vulkan/icd.d/nvidia_icd.json";
    const RADEON: &str = "/usr/share/vulkan/icd.d/radeon_icd.json";
    const LVP: &str = "/usr/share/vulkan/icd.d/lvp_icd.json";
    const AMDVLK: &str = "/usr/share/vulkan/icd.d/amd_icd64.json";

    /// A host's list: an RTX 3090, an RX 7900 XTX and a Radeon 780M on RADV, which drives both,
    /// and lavapipe.
    fn host() -> Vec<GpuInfo> {
        let mut xtx = listed(
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            (0x1002, 0x744c),
            "discrete",
            RADEON,
        );
        let mut igpu = listed(
            "AMD Radeon 780M Graphics (RADV PHOENIX)",
            (0x1002, 0x15bf),
            "integrated",
            RADEON,
        );
        xtx.shares_driver = true;
        igpu.shares_driver = true;
        vec![
            listed(
                "NVIDIA GeForce RTX 3090",
                (0x10de, 0x2204),
                "discrete",
                NVIDIA,
            ),
            xtx,
            igpu,
            listed("llvmpipe (LLVM 23.1.4, 256 bits)", (0x10005, 0), "cpu", LVP),
        ]
    }

    /// Migration 5 names a GPU an older reims-ctl gave a VM from the list by its IDs, its device
    /// ID kept where its driver drives several, and tells it in one line; the settings saved,
    /// the next run leaves the VM be without listing the host's GPUs.
    #[test]
    fn migration_5_names_a_gpu_from_the_list_by_its_ids() {
        let env = crate::testenv::Env::new("migrate-gpu");
        let unasked = || -> Vec<GpuInfo> { panic!("the host's GPUs were listed") };
        let dir = env.root.join("nv");
        let mut v = vm_with_gpu(
            &dir,
            "[gpu]\ndriver_file = \"/usr/share/vulkan/icd.d/nvidia_icd.json\"\n\
             name = \"NVIDIA GeForce RTX 3090\"\n",
        );
        let plan = plan_5(&v, host);
        let want = crate::vm::Gpu {
            driver_file: Some(NVIDIA.into()),
            device_id: None,
            select: Some("10de:2204".into()),
            pci: None,
            name: Some("NVIDIA GeForce RTX 3090".into()),
        };
        assert_eq!(plan, Plan::Gpu(want.clone()));
        let line = carry_out(&mut v, plan, 5).unwrap();
        assert_eq!(
            line,
            "nv: its GPU, NVIDIA GeForce RTX 3090, is now picked by its IDs (10de:2204) instead \
             of hiding the host's other GPUs, so its window can be drawn on the GPU your desktop \
             runs on"
        );
        let saved = Vm::load(&dir).unwrap();
        assert_eq!(saved.config.gpu, want);
        assert_eq!(plan_of(5, &saved), Plan::Skip);
        assert_eq!(plan_5(&saved, unasked), Plan::Skip);

        let dir = env.root.join("xtx");
        let v = vm_with_gpu(
            &dir,
            "[gpu]\ndriver_file = \"/usr/share/vulkan/icd.d/radeon_icd.json\"\n\
             device_id = 29772\nname = \"AMD Radeon RX 7900 XTX (RADV NAVI31)\"\n",
        );
        assert_eq!(
            plan_5(&v, host),
            Plan::Gpu(crate::vm::Gpu {
                driver_file: Some(RADEON.into()),
                device_id: Some(0x744c),
                select: Some("1002:744c".into()),
                pci: None,
                name: Some("AMD Radeon RX 7900 XTX (RADV NAVI31)".into()),
            })
        );
    }

    /// Migration 5 leaves a VM's GPU be where IDs cannot name it or the list does not have it:
    /// lavapipe, a GPU another manifest reaches too, a manifest given by its path, a GPU of
    /// another host, and a device ID the list does not have for that GPU; the host's GPUs are
    /// listed only for a VM whose settings name a GPU of the list.
    #[test]
    fn migration_5_leaves_gpus_their_ids_cannot_name() {
        let env = crate::testenv::Env::new("migrate-gpu-kept");
        let unasked = || -> Vec<GpuInfo> { panic!("the host's GPUs were listed") };
        let gpu = |file: &str, extra: &str, name: &str| {
            format!("[gpu]\ndriver_file = \"{file}\"\n{extra}name = \"{name}\"\n")
        };
        let lvp = vm_with_gpu(
            &env.root.join("lvp"),
            &gpu(LVP, "", "llvmpipe (LLVM 23.1.4, 256 bits)"),
        );
        assert_eq!(plan_5(&lvp, host), Plan::Skip);
        let twin = || {
            let mut list = host();
            list[1].shares_ids = true;
            let mut amdvlk = list[1].clone();
            amdvlk.driver_file = AMDVLK.into();
            list.push(amdvlk);
            list
        };
        let xtx = vm_with_gpu(
            &env.root.join("xtx"),
            &gpu(
                RADEON,
                "device_id = 29772\n",
                "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            ),
        );
        assert!(matches!(plan_5(&xtx, host), Plan::Gpu(_)));
        assert_eq!(plan_5(&xtx, twin), Plan::Skip);
        let elsewhere = vm_with_gpu(
            &env.root.join("elsewhere"),
            &gpu(NVIDIA, "", "NVIDIA GeForce RTX 2080"),
        );
        assert_eq!(plan_5(&elsewhere, host), Plan::Skip);
        let other_id = vm_with_gpu(
            &env.root.join("other-id"),
            &gpu(
                RADEON,
                "device_id = 5567\n",
                "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            ),
        );
        assert_eq!(plan_5(&other_id, host), Plan::Skip);
        let path = vm_with_gpu(
            &env.root.join("path"),
            "[gpu]\ndriver_file = \"/opt/mesa/share/vulkan/icd.d/radeon_icd.x86_64.json\"\n",
        );
        assert_eq!(plan_5(&path, unasked), Plan::Skip);
        let auto = vm(&env.root.join("auto"));
        assert_eq!(plan_5(&auto, unasked), Plan::Skip);
    }

    /// Migration 6 names a GPU saved under a manifest whose probe goes past it by its IDs, as on
    /// a user's Windows host: an Intel GPU and a GTX 1650 Ti, the GTX saved under Intel's
    /// igvk64.json with its device ID and no IDs to pick it, where the probe of Intel's manifest
    /// finds both GPUs. The VM then starts on the GTX's IDs, the loader limited to no driver; the
    /// settings saved, the next run leaves it be without probing. Where NVIDIA's probe found the
    /// GTX too, the pick is from that probe, as the list has it.
    #[test]
    fn migration_6_names_a_gpu_its_manifest_probe_went_past_by_its_ids() {
        let env = crate::testenv::Env::new("migrate-gpu-past");
        let unasked = || -> Vec<Vec<GpuInfo>> { panic!("the host's GPUs were probed") };
        const INTEL: &str = "C:/drivers/intel/igvk64.json";
        const NV: &str = "C:/drivers/nvidia/nv-vk64.json";
        const GTX: &str = "NVIDIA GeForce GTX 1650 Ti";
        // VkDriverId: 4 is NVIDIA's, 5 Intel's on Windows.
        let found = |name: &str, ids: (u32, u32), kind: &str, file: &str, driver_id: u32| GpuInfo {
            driver_id,
            ..listed(name, ids, kind, file)
        };
        let uhd = |file| {
            found(
                "Intel(R) UHD Graphics",
                (0x8086, 0x9bc4),
                "integrated",
                file,
                5,
            )
        };
        let gtx = |file| found(GTX, (0x10de, 0x1f95), "discrete", file, 4);
        let windows = crate::host::Host {
            os: crate::host::Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let start_env = |v: &Vm| -> std::collections::BTreeMap<String, String> {
            let ctx = crate::qemu::tests::ctx(windows);
            let inv = crate::qemu::invocation(v, &ctx).unwrap();
            inv.env.into_iter().collect()
        };
        let saved_shape =
            format!("[gpu]\ndriver_file = \"{INTEL}\"\ndevice_id = 8085\nname = \"{GTX}\"\n");

        let dir = env.root.join("mac");
        let mut v = vm_with_gpu(&dir, &saved_shape);
        let before = start_env(&v);
        assert_eq!(before["VK_DRIVER_FILES"], INTEL);
        assert_eq!(before["VK_LOADER_DEVICE_ID_FILTER"], "0x1f95");
        // Intel's probe found both GPUs; NVIDIA's, the GTX alone.
        let host = || vec![vec![uhd(INTEL), gtx(INTEL)], vec![gtx(NV)]];
        let plan = plan_6(&v, host);
        let want = crate::vm::Gpu {
            driver_file: Some(NV.into()),
            device_id: None,
            select: Some("10de:1f95".into()),
            pci: None,
            name: Some(GTX.into()),
        };
        assert_eq!(plan, Plan::Gpu(want.clone()));
        assert_eq!(plan_5(&v, || crate::gpu::from_probes(host())), Plan::Skip);
        let line = carry_out(&mut v, plan, 6).unwrap();
        assert_eq!(
            line,
            "mac: its GPU, NVIDIA GeForce GTX 1650 Ti, is now picked by its IDs (10de:1f95) \
             instead of by the Vulkan driver file it was saved with, igvk64.json, which finds \
             GPUs of other drivers too"
        );
        let saved = Vm::load(&dir).unwrap();
        assert_eq!(saved.config.gpu, want);
        let after = start_env(&saved);
        assert_eq!(after["MESA_VK_DEVICE_SELECT"], "10de:1f95");
        assert_eq!(after["VK_LOADER_DEVICE_SELECT"], "0x10de:0x1f95");
        for limit in [
            "VK_DRIVER_FILES",
            "VK_ICD_FILENAMES",
            "VK_LOADER_DEVICE_ID_FILTER",
        ] {
            assert!(!after.contains_key(limit), "{limit} in {after:?}");
        }
        assert_eq!(plan_of(6, &saved), Plan::Skip);
        assert_eq!(plan_6(&saved, unasked), Plan::Skip);

        // NVIDIA's probe found both GPUs too: the GTX is listed from Intel's, by its IDs; and so
        // where the settings keep no device ID.
        let v = vm_with_gpu(&env.root.join("every"), &saved_shape);
        let every = || vec![vec![uhd(INTEL), gtx(INTEL)], vec![gtx(NV), uhd(NV)]];
        assert_eq!(
            plan_6(&v, every),
            Plan::Gpu(crate::vm::Gpu {
                driver_file: Some(INTEL.into()),
                device_id: Some(0x1f95),
                select: Some("10de:1f95".into()),
                pci: None,
                name: Some(GTX.into()),
            })
        );
        let no_id = vm_with_gpu(
            &env.root.join("no-id"),
            &saved_shape.replace("device_id = 8085\n", ""),
        );
        assert_eq!(plan_6(&no_id, every), plan_6(&v, every));
        // Each probe keeps to its manifest: Intel's finds no GTX, and the VM is left be.
        assert_eq!(
            plan_6(&v, || vec![vec![uhd(INTEL)], vec![gtx(NV)]]),
            Plan::Skip
        );
        // A device ID Intel's probe did not find, and a VM with no GPU chosen, are left be.
        let other = vm_with_gpu(
            &env.root.join("other"),
            &saved_shape.replace("8085", "8086"),
        );
        assert_eq!(plan_6(&other, host), Plan::Skip);
        let auto = vm(&env.root.join("auto"));
        assert_eq!(plan_6(&auto, unasked), Plan::Skip);
    }

    /// The migrations of a reims-ctl from before this one's kexts do nothing: a start does what
    /// they did ([`crate::runtime::prepare`]).
    #[test]
    fn migrations_1_to_4_leave_every_vm_be() {
        let env = crate::testenv::Env::new("migrate-none");
        let v = vm_with_a_qemu(&env.root.join("a"));
        for n in 1..=4 {
            assert_eq!(plan_of(n, &v), Plan::Skip, "{n}");
        }
    }

    /// The first run records the migrations, and later ones do nothing; a VM another reims-ctl is
    /// using then, or that is suspended, waits for its next start, which migrates it once.
    #[test]
    fn migrations_run_once_and_a_vm_in_use_or_suspended_waits_for_its_start() {
        let env = crate::testenv::Env::new("migrate-run");
        // No VMs: recorded, nothing said.
        let said = ran();
        assert!(said.is_empty(), "{said:?}");
        assert_eq!(load().unwrap().done, CURRENT);
        let _ = std::fs::remove_file(state_file());

        // Four VMs: three for a migration to change, one of them in use and one suspended, and one
        // for none.
        let mut reg = Registry::default();
        for name in ["idle", "busy", "saved", "plain"] {
            let dir = env.root.join(name);
            match name {
                "plain" => vm(&dir),
                _ => vm_with_a_qemu(&dir),
            };
            reg.add(name, &dir).unwrap();
        }
        reg.save().unwrap();
        let waiting = ["busy", "saved"].map(|name| env.root.join(name));
        let load_vm = |dir: &PathBuf| Vm::load(dir).unwrap();
        crate::suspend::suspended_on(&waiting[1], &[]);
        let another = crate::hold::tests::by_another(&load_vm(&waiting[0]), "starting it");
        let said = ran();
        assert!(said[0].starts_with("reims-ctl is updated"), "{said:?}");
        for line in [
            "idle: its settings named qemu, ",
            "busy is in use by another reims-ctl: it is updated at its next start",
            "saved is suspended: it is updated at its first start after it is back",
        ] {
            assert!(said.iter().any(|s| s.starts_with(line)), "{said:?}");
        }
        assert_eq!(said.len(), 4, "{said:?}");
        assert_eq!(changed(said.clone()), said[1..]);
        let state = load().unwrap();
        assert_eq!(state.done, CURRENT);
        assert_eq!(state.deferred, waiting);
        let said = ran();
        assert!(said.is_empty(), "{said:?}");

        // Where it changes none it says so, which is nothing for the desktop interface to show.
        let _ = std::fs::remove_file(state_file());
        let mut reg = Registry::load().unwrap();
        let four = reg.clone();
        reg.vms.retain(|e| e.name == "plain");
        reg.save().unwrap();
        let said = ran();
        assert_eq!(said, [UPDATED, NOTHING]);
        assert_eq!(changed(said), Vec::<String>::new());
        four.save().unwrap();
        save(&state).unwrap();

        // Free again, and back, each one's start migrates it, and only once.
        drop(another);
        assert!(crate::suspend::discard(&load_vm(&waiting[1])).unwrap());
        for (n, dir) in waiting.iter().enumerate() {
            let mut v = load_vm(dir);
            let mut said = Vec::new();
            at_start(&mut v, &mut |s| {
                // A start killed here leaves the rest to the next.
                assert_eq!(load().unwrap().deferred, waiting[n..]);
                said.push(s.to_string());
            });
            assert_eq!(said.len(), 1, "{said:?}");
            assert!(said[0].starts_with("its settings named qemu, "), "{said:?}");
            assert_eq!(load().unwrap().deferred, waiting[n + 1..]);
            assert_eq!(plan_of(7, &load_vm(dir)), Plan::Skip);
            let mut said = Vec::new();
            at_start(&mut v, &mut |s| said.push(s.to_string()));
            assert!(said.is_empty(), "{said:?}");
        }
    }

    /// VMs whose directories are not there as the migrations run, as those on a drive that is not
    /// plugged in, are said to be left as they were, each of them waits, and each is updated at its
    /// next start, once the drive is back.
    #[test]
    fn vms_on_a_drive_that_is_not_there_are_updated_at_their_next_starts() {
        let env = crate::testenv::Env::new("migrate-unplugged");
        let (drive, unplugged) = (env.root.join("drive"), env.root.join("unplugged"));
        let names = ["one", "two"];
        let mut reg = Registry::default();
        for name in names {
            let dir = drive.join(name);
            vm_with_a_qemu(&dir);
            reg.add(name, &dir).unwrap();
        }
        reg.save().unwrap();
        std::fs::rename(&drive, &unplugged).unwrap();
        let said = ran();
        for name in names {
            let left = format!("{name}: left as it was, and updated at its next start: ");
            assert!(said.iter().any(|s| s.starts_with(&left)), "{said:?}");
        }
        let state = load().unwrap();
        assert_eq!(state.done, CURRENT);
        assert_eq!(state.deferred, names.map(|n| drive.join(n)));

        std::fs::rename(&unplugged, &drive).unwrap();
        for name in names {
            let mut v = Vm::load(&drive.join(name)).unwrap();
            let mut said = Vec::new();
            at_start(&mut v, &mut |s| said.push(s.to_string()));
            assert_eq!(said.len(), 1, "{name}: {said:?}");
            assert_eq!(plan_of(7, &v), Plan::Skip, "{name}");
        }
        assert!(load().unwrap().deferred.is_empty());
    }

    /// A VM whose settings name a QEMU, accelerator, CPU and option ROM of its own and keep its
    /// OpenCore image, as a reims-ctl of 2026-12-11 wrote them, loads with them read past, as one
    /// naming none; migration 7 saves its settings without them and names them in one line, and
    /// finds nothing to do after. A VM naming none is left be.
    #[test]
    fn migration_7_drops_a_vms_own_qemu_accelerator_cpu_rom_and_kept_image() {
        let env = crate::testenv::Env::new("migrate-retired");
        let plain = vm(&env.root.join("plain"));
        assert_eq!(plan_of(7, &plain), Plan::Skip);
        let dir = env.root.join("mac27");
        vm(&dir);
        let file = dir.join(CONFIG_FILE);
        let text = std::fs::read_to_string(&file)
            .unwrap()
            .replacen(
                "cpus = 2\n",
                "qemu = \"D:/qemu/bin/qemu-system-x86_64.exe\"\ncpus = 2\n",
                1,
            )
            .replacen(
                "[q35]\n",
                "[q35]\naccel = \"whpx,hyperv=off\"\ncpu = \"Haswell-noTSX,stepping=3,enforce\"\n\
                 graphics_rom = \"D:/prebuilt/ReimsGraphics.rom\"\nkeep_opencore = true\n",
                1,
            );
        assert!(
            text.contains("keep_opencore") && text.contains("qemu ="),
            "{text}"
        );
        std::fs::write(&file, &text).unwrap();
        let mut v = Vm::load(&dir).unwrap();
        assert_eq!(v.config.q35, plain.config.q35);
        let plan = plan_of(7, &v);
        assert_eq!(
            plan,
            Plan::Retired(vec![
                "qemu",
                "q35.accel",
                "q35.cpu",
                "q35.graphics_rom",
                "q35.keep_opencore"
            ])
        );
        let line = carry_out(&mut v, plan, 7).unwrap();
        assert_eq!(
            line,
            "mac27: its settings named qemu, accel, cpu, graphics_rom and keep_opencore, which \
             no VM chooses now: they are dropped, and it starts as every VM does, on the QEMU, \
             accelerator, CPU and option ROM reims-ctl gives it; a start may now make its \
             OpenCore image new, and the one it replaces in the VM's directory then stays there \
             as opencore.old.img"
        );
        let saved = std::fs::read_to_string(&file).unwrap();
        for key in ["qemu =", "accel", "cpu =", "graphics_rom", "keep_opencore"] {
            assert!(!saved.contains(key), "{key}: {saved}");
        }
        let saved = Vm::load(&dir).unwrap();
        assert_eq!(saved.config, v.config);
        assert_eq!(plan_of(7, &saved), Plan::Skip);
    }

    /// The migrations, or those a VM's start runs, of which a step is refused or that are cut off
    /// at it, forget no VM: its settings stay whole, and the next run or its next start changes it,
    /// where this one didn't say that it stays as it was.
    fn migrations_refused_or_cut_off_at_any_step_forget_no_vm(turns: Turns) {
        let names = ["one", "two"];
        let mut bad = Vec::new();
        for at_a_start in [false, true] {
            let env = std::cell::RefCell::new(None);
            let run = |turn: &steps::Turn| {
                drop(env.take());
                let made = crate::testenv::Env::new("migrate-steps");
                let dirs = names.map(|name| made.root.join(name));
                let mut reg = Registry::default();
                for (name, dir) in names.iter().zip(&dirs) {
                    vm_with_a_qemu(dir);
                    reg.add(name, dir).unwrap();
                }
                reg.save().unwrap();
                env.replace(Some(made));
                if !at_a_start {
                    return (dirs, turn.run(ran));
                }
                // Both wait for their starts, of which the first's is the one.
                save(&State {
                    done: CURRENT,
                    deferred: dirs.to_vec(),
                })
                .unwrap();
                let mut said = Vec::new();
                let mut first = Vm::load(&dirs[0]).unwrap();
                turn.run(|| at_start(&mut first, &mut |s| said.push(format!("one: {s}"))));
                (dirs, said)
            };
            let look = |(dirs, said): ([PathBuf; 2], Vec<String>), step: &str| {
                let mut later = ran();
                for (name, dir) in names.iter().zip(&dirs) {
                    let mut vm = match Vm::load(dir) {
                        Ok(vm) => vm,
                        Err(e) => {
                            bad.push(format!("{step}: {name}: {e:#}"));
                            continue;
                        }
                    };
                    at_start(&mut vm, &mut |s| later.push(s.to_string()));
                    let told = format!("{name}: left as it was");
                    let vm = Vm::load(dir).unwrap();
                    if plan_of(7, &vm) != Plan::Skip && !said.iter().any(|s| s.starts_with(&told)) {
                        bad.push(format!("{step}: {name} is forgotten: {said:?}, {later:?}"));
                    }
                }
                let state = load().unwrap();
                if state.done != CURRENT || !state.deferred.is_empty() {
                    bad.push(format!("{step}: {state:?}"));
                }
            };
            let steps = turns.take(run, look);
            assert!(steps.len() * turns.of > 8, "{steps:#?}");
        }
        assert!(bad.is_empty(), "{} findings: {bad:#?}", bad.len());
    }
    crate::testenv::share_turns!(migrations_refused_or_cut_off_at_any_step_forget_no_vm);
}
