//! One command at a time on a VM's files: what a command holds ([`Hold`]) from before it reads the
//! VM's state until it is done with its disk, its firmware's variables, its OpenCore image or its
//! settings. A start holds the VM until its QEMU answers, and a suspended VM's until its state is
//! loaded; a suspend, a snapshot taken, restored, renamed or deleted, a new OpenCore image, an
//! installer put in or taken out, a larger disk, a new name, a save of the settings, a copy of its
//! disk for another VM and its delete hold it until they end.
//!
//! Without it two commands on one VM each looked only for a running QEMU, and met in what they
//! wrote: two starts compacted its disk into one copy, and the first renamed the second's half of
//! it over the disk; a start beside one that brought a suspended VM back ended the VM it had just
//! brought back; and a snapshot copied a disk a start had begun to write.
//!
//! The hold is an exclusive lock on [`LOCK`] in the VM's directory (flock on Unix, LockFileEx on
//! Windows), which the OS lets go of however the process ends, so none is ever left to clear: the
//! file stays, locked by nobody. Beside it, [`BY`] says who holds it, for the other's refusal; it
//! is read only while the lock is held, so one a killed process left says nothing.
//!
//! Where the directory's file system takes no lock (some network ones), or the file can't be
//! made, a command goes on without: each still looks for a running QEMU, an unfinished restore and
//! a suspended state itself, as before there was a lock, and this process's own threads are kept
//! apart either way. A script of `reims-ctl command` holds the VM only while its
//! `__prepare-start` runs, since its QEMU is the shell's own.
//!
//! Two VMs can name one disk, used in place, and each command on them holds its own VM. So what
//! reads or writes the disk itself, a start with its compaction, a snapshot, a resize and a copy of
//! the disk for another VM, holds the disk too ([`with_disk`]), by its real path: a second start on
//! it is refused before it touches the first one's compacted copy, or puts its own over a disk the
//! first one's VM has opened.
//!
//! A command run by another that holds the VM, on the same thread, as the renewal of its image
//! within a start, shares its hold. `stop` takes none: it is how a start or a suspend under way is
//! ended.

use crate::vm::Vm;
use anyhow::{Result, anyhow};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread::ThreadId;
use std::time::Duration;

/// The file in a VM's directory whose lock is the hold.
pub const LOCK: &str = ".reims-ctl-lock";

/// Who holds the VM ([`Holder`]), written once the lock is taken and removed before it goes.
const BY: &str = ".reims-ctl-held-by";

/// What a save of a VM's settings does to it.
pub const SAVING: &str = "saving its settings";

/// How long a change of a VM's settings waits for another's ([`to_save`]). A test's waits longer: it
/// may run where a drive takes longer than this for one save.
const SAVES_WAIT: Duration = Duration::from_secs(if cfg!(test) { 600 } else { 10 });

/// How often a start looks again whether a VM it waits for is free ([`waiting`]).
const LOOK: Duration = Duration::from_millis(100);

/// The holds of this process.
static HELD: Mutex<Vec<Held>> = Mutex::new(Vec::new());

/// A hold of this process's, shared by what its thread runs under it.
struct Held {
    dir: PathBuf,
    thread: ThreadId,
    /// The [`Hold`]s out on it.
    shared: usize,
    doing: String,
    /// The locked file; None where the file system takes no lock.
    file: Option<File>,
}

/// A VM held for a command ([`of`]), until it is dropped.
#[derive(Debug)]
#[must_use]
pub struct Hold {
    /// The VM's directory, its links resolved.
    dir: PathBuf,
    thread: ThreadId,
    /// Its disk, where the command holds that too ([`with_disk`]).
    disk: Option<Box<Hold>>,
}

impl Drop for Hold {
    fn drop(&mut self) {
        // The disk goes first: who waits for the VM ([`waiting`]) then finds both free.
        drop(self.disk.take());
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        let ours = |h: &Held| h.dir == self.dir && h.thread == self.thread;
        let Some(i) = held.iter().position(ours) else {
            return;
        };
        held[i].shared -= 1;
        if held[i].shared > 0 {
            return;
        }
        if let Some(f) = held.swap_remove(i).file {
            let _ = std::fs::remove_file(self.dir.join(BY));
            // Not left to the close: a child another thread forked holds the file on until it
            // runs its program, and with it a lock that is not let go of.
            let _ = f.unlock();
        }
    }
}

/// Why a VM is not a command's to hold.
#[derive(Debug)]
enum Refused {
    Held(Holder),
    /// It was deleted while the command waited for its lock.
    Deleted,
}

impl Refused {
    /// The refusal of a command on the VM `name`.
    fn error(&self, name: &str) -> anyhow::Error {
        match self {
            Refused::Held(h) => anyhow!("{}", h.refusal(name, "the VM")),
            Refused::Deleted => anyhow!("{name} was deleted meanwhile, with its files"),
        }
    }
}

/// What holds a VM another command wants, or the list of VMs ([`crate::vm::Registry::change`]).
#[derive(Debug)]
pub struct Holder {
    /// What it does, "starting it"; None where the file that names it ([`by`]) doesn't say.
    doing: Option<String>,
    /// Who it is, "another reims-ctl (pid 12, reims-ctl start)"; None for this process.
    other: Option<String>,
}

impl Holder {
    /// "another reims-ctl (pid 12, reims-ctl start) is starting it".
    pub fn is_doing(&self) -> String {
        let who = self.other.as_deref().unwrap_or("this reims-ctl");
        let doing = self.doing.as_deref().unwrap_or("working on it");
        format!("{who} is {doing}")
    }

    /// The refusal of a command on `what`, a VM's name or its disk, while this holds it, with the
    /// way on, which calls it `it`.
    pub fn refusal(&self, what: &str, it: &str) -> String {
        let end = match self.other {
            Some(_) => format!(". If it never ends, end that process: {it} is then free at once"),
            None => String::new(),
        };
        format!(
            "{what} is busy: {}. Try again once that is done{end}",
            self.is_doing()
        )
    }
}

/// Holds `vm` for a command that is `doing` something to it, "starting it", or refuses at once,
/// saying what holds it.
pub fn of(vm: &Vm, doing: &str) -> Result<Hold> {
    of_dir(vm.name(), &vm.dir, doing)
}

/// [`of`] the VM `name` in `dir`, whose settings may not read.
pub fn of_dir(name: &str, dir: &Path, doing: &str) -> Result<Hold> {
    take(dir, doing).map_err(|r| r.error(name))
}

/// [`of`], and `vm`'s disk with it, which another VM's command may hold: refused then too, saying
/// for which VM.
pub fn with_disk(vm: &Vm, doing: &str) -> Result<Hold> {
    let mut hold = of(vm, doing)?;
    hold.add_disk(vm)?;
    Ok(hold)
}

impl Hold {
    /// Holds `vm`'s disk too, until this hold goes ([`with_disk`]).
    pub fn add_disk(&mut self, vm: &Vm) -> Result<()> {
        let disk = vm.disk();
        let dir = disk_dir(&disk);
        // Where it can't be made, this process's threads are kept apart alone.
        let _ = std::fs::create_dir_all(&dir);
        let held = take(&dir, &format!("using it for {}", vm.name())).map_err(|r| {
            let what = format!("{}'s disk, {},", vm.name(), crate::paths::tilde(&disk));
            match r {
                Refused::Held(h) => anyhow!("{}", h.refusal(&what, "the disk")),
                Refused::Deleted => anyhow!("{what} was let go of just now: try again"),
            }
        })?;
        self.disk = Some(Box::new(held));
        Ok(())
    }
}

/// The directory whose [`LOCK`] is the hold of `disk`, by its real path, so that every VM that
/// names the disk meets there. In the data directory, not beside the disk, whose folder is the
/// user's.
fn disk_dir(disk: &Path) -> PathBuf {
    let disk = crate::paths::real(disk);
    crate::paths::data_dir()
        .join("disk-locks")
        .join(crate::vm::path_hash(&disk))
}

/// [`of`], waiting while another holds it, which `progress` is told once: for the start of an arm64
/// VM whose first boot is left, which a waiting command starts again by itself after the guest
/// reset it ([`crate::first_boot::wait`]). A user's start beside that one waits, and then finds
/// QEMU running, so no boot's end is finished twice, which would count a try twice.
pub fn waiting(vm: &Vm, doing: &str, progress: &mut dyn FnMut(&str)) -> Result<Hold> {
    let mut told = false;
    loop {
        match take(&vm.dir, doing) {
            Ok(h) => return Ok(h),
            Err(r @ Refused::Deleted) => return Err(r.error(vm.name())),
            Err(Refused::Held(holder)) => {
                if !std::mem::replace(&mut told, true) {
                    progress(&format!("waiting: {}", holder.is_doing()));
                }
                std::thread::sleep(LOOK);
            }
        }
    }
}

/// [`of_dir`] for a change of the VM's settings, waiting up to [`SAVES_WAIT`] while what holds it
/// changes them too, which ends by itself: two changes made at once are then both made. Any other
/// command is refused at once.
pub fn to_save(name: &str, dir: &Path) -> Result<Hold> {
    let since = std::time::Instant::now();
    loop {
        match take(dir, SAVING) {
            Ok(h) => return Ok(h),
            // One that has only just taken it, or lets go of it, doesn't say what it does.
            Err(Refused::Held(h))
                if h.doing.as_deref().is_none_or(|d| d == SAVING)
                    && since.elapsed() < SAVES_WAIT =>
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(r) => return Err(r.error(name)),
        }
    }
}

/// The hold of the VM in `dir`, or who has it.
fn take(dir: &Path, doing: &str) -> std::result::Result<Hold, Refused> {
    take_locked(dir, doing, reims_restore::download::try_lock_let_go)
}

/// [`take`], whose lock's file `lock` locks, as [`reims_restore::download::try_lock_let_go`] does.
fn take_locked(
    dir: &Path,
    doing: &str,
    mut lock: impl FnMut(&File) -> std::io::Result<bool>,
) -> std::result::Result<Hold, Refused> {
    let dir = crate::paths::real(dir);
    let thread = std::thread::current().id();
    {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = held.iter_mut().find(|h| h.dir == dir) {
            if h.thread != thread {
                return Err(Refused::Held(Holder {
                    doing: Some(h.doing.clone()),
                    other: None,
                }));
            }
            h.shared += 1;
            return Ok(Hold {
                dir,
                thread,
                disk: None,
            });
        }
        // Among this process's before its lock is taken, which can take a second: its other
        // threads look here first, and the other VMs' holds don't wait for it.
        held.push(Held {
            dir: dir.clone(),
            thread,
            shared: 1,
            doing: doing.to_string(),
            file: None,
        });
    }
    let hold = Hold {
        dir,
        thread,
        disk: None,
    };
    let path = hold.dir.join(LOCK);
    let file = loop {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path);
        let Ok(file) = file else { return Ok(hold) };
        // Err where the file system takes no lock.
        match lock(&file) {
            Ok(true) => {}
            // `hold` goes, holding nothing.
            Ok(false) => return Err(Refused::Held(holder(&hold.dir.join(BY)))),
            Err(_) => return Ok(hold),
        }
        // The lock of a file a delete removed while this waited for it keeps nobody out: the VM is
        // gone, or another was made in its place, with a lock of its own.
        if is_at(&file, &path) {
            break file;
        }
        if !hold.dir.exists() {
            return Err(Refused::Deleted);
        }
    };
    let _ = std::fs::write(hold.dir.join(BY), by(doing));
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = held.iter_mut().find(|h| h.dir == hold.dir) {
        h.file = Some(file);
    }
    drop(held);
    Ok(hold)
}

/// Whether a command holds `vm`, of this process or another, asked without taking it. False where the
/// directory's file system takes no lock and the command is another process's.
pub fn held(vm: &Vm) -> bool {
    let dir = crate::paths::real(&vm.dir);
    let ours = {
        let held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        held.iter().any(|h| h.dir == dir)
    };
    ours || File::open(dir.join(LOCK))
        .is_ok_and(|f| matches!(f.try_lock_shared(), Err(std::fs::TryLockError::WouldBlock)))
}

/// Whether `file` is still the one at `path`. On Windows, whose metadata of an open file does not
/// tell the file, whether one is there.
fn is_at(file: &File, path: &Path) -> bool {
    let id = |m: std::io::Result<std::fs::Metadata>| crate::os::file_id(path, &m.ok()?);
    std::fs::metadata(path).is_ok() && id(file.metadata()) == id(std::fs::metadata(path))
}

/// This process as the holder of a lock for what it is `doing`, for [`holder`] in another.
pub fn by(doing: &str) -> String {
    format!("{}\n{}\n{doing}\n", std::process::id(), command())
}

/// Who holds the lock whose holder the file `by` names ([`by`]).
pub fn holder(by: &Path) -> Holder {
    let text = std::fs::read_to_string(by).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    match lines[..] {
        // Another thread of this process.
        [pid, _, doing] if pid == std::process::id().to_string() => Holder {
            doing: Some(doing.to_string()),
            other: None,
        },
        [pid, command, doing] => Holder {
            doing: Some(doing.to_string()),
            other: Some(format!("another reims-ctl (pid {pid}, {command})")),
        },
        _ => Holder {
            doing: None,
            other: Some("another reims-ctl".to_string()),
        },
    }
}

/// The command this process runs, as another names it: `reims-ctl start`, with no argument of
/// it, which may hold what is not to be written down; the interface's is `reims-ctl` alone.
fn command() -> String {
    let word = std::env::args().nth(1).unwrap_or_default();
    let named = !word.is_empty() && word.bytes().all(|b| b.is_ascii_lowercase() || b == b'-');
    if named && !word.starts_with('-') {
        format!("reims-ctl {word}")
    } else {
        "reims-ctl".to_string()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testenv::Env;

    /// `vm` held as another process holds it while it is `doing` something, until it drops.
    pub fn by_another(vm: &Vm, doing: &str) -> File {
        lock_by_another(&vm.dir, doing)
    }

    /// The hold in `dir` taken as another process takes it for what it is `doing`.
    fn lock_by_another(dir: &Path, doing: &str) -> File {
        std::fs::create_dir_all(dir).unwrap();
        let f = File::create(dir.join(LOCK)).unwrap();
        f.lock().unwrap();
        let by = format!("4242\nreims-ctl start\n{doing}\n");
        std::fs::write(dir.join(BY), by).unwrap();
        f
    }

    /// An x86-64 VM `t` in `env`, with no file but its directory.
    fn vm(env: &Env) -> Vm {
        let dir = env.root.join("t");
        std::fs::create_dir_all(&dir).unwrap();
        let config = crate::vm::tests::x86_64_config();
        Vm { dir, config }
    }

    /// A VM another process holds is refused at once, saying which process does what and how to
    /// go on; one whose holder died, its lock gone with it, is free at once, though what it wrote
    /// of itself is still there.
    #[test]
    fn a_vm_another_process_holds_is_refused_until_it_ends() {
        let env = Env::new("hold-process");
        let vm = vm(&env);
        let other = by_another(&vm, "starting it");
        assert_eq!(
            of(&vm, "deleting it").unwrap_err().to_string(),
            "t is busy: another reims-ctl (pid 4242, reims-ctl start) is starting it. Try again \
             once that is done. If it never ends, end that process: the VM is then free at once"
        );
        // It hasn't said yet what it does.
        std::fs::remove_file(vm.dir.join(BY)).unwrap();
        let e = of(&vm, "deleting it").unwrap_err().to_string();
        assert!(
            e.starts_with("t is busy: another reims-ctl is working on it."),
            "{e}"
        );
        std::fs::write(vm.dir.join(BY), "4242\nreims-ctl start\nstarting it\n").unwrap();
        drop(other);
        let held = of(&vm, "deleting it").unwrap();
        let by = std::fs::read_to_string(vm.dir.join(BY)).unwrap();
        assert!(by.starts_with(&format!("{}\nreims-ctl", std::process::id())));
        assert!(by.ends_with("\ndeleting it\n"), "{by:?}");
        drop(held);
        assert!(!vm.dir.join(BY).exists());
        let again = File::open(vm.dir.join(LOCK)).unwrap();
        assert!(reims_restore::download::try_lock_let_go(&again).unwrap());
    }

    /// Of two VMs on one disk used in place, however each names it, the second's start is refused
    /// while the first's holds the disk, and leaves the first's unfinished compacted copy beside
    /// it; so is a snapshot. A save of the second's settings, which touches no disk, goes on.
    #[cfg(unix)]
    #[test]
    fn a_start_is_refused_while_another_vms_start_holds_their_disk() {
        use crate::runtime::{StartExtras, start};
        let env = Env::new("hold-disk");
        let (real, link) = (env.root.join("disks"), env.root.join("link"));
        std::fs::create_dir_all(&real).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let shared = real.join("shared.qcow2");
        std::fs::write(&shared, b"QFI\xfb").unwrap();
        let unfinished = real.join("shared.qcow2.4242.compacting");
        std::fs::write(&unfinished, b"half").unwrap();
        let mut b = vm(&env);
        b.config.disk = link.join("shared.qcow2");
        let other = lock_by_another(&disk_dir(&shared), "using it for a");
        let linux = crate::host::Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let want = format!(
            "t's disk, {}, is busy: another reims-ctl (pid 4242, reims-ctl start) is using it \
             for a. Try again once that is done. If it never ends, end that process: the disk is \
             then free at once",
            crate::paths::tilde(&b.disk())
        );
        let e = start(&b, linux, true, &StartExtras::default(), &mut |_| {})
            .map(drop)
            .unwrap_err();
        assert_eq!(e.to_string(), want);
        let go = std::sync::atomic::AtomicBool::new(false);
        let e = crate::snapshot::take(&b, None, &mut |_| {}, &go)
            .map(drop)
            .unwrap_err();
        assert_eq!(e.to_string(), want);
        assert_eq!(std::fs::read(&unfinished).unwrap(), b"half");
        b.save().unwrap();
        drop(other);
        drop(with_disk(&b, "starting it").unwrap());
    }

    /// What one thread runs under its hold shares it, and the VM is free once the last ends;
    /// another thread of the process, as another work of the interface's, is refused, where the
    /// file system takes no lock too.
    #[test]
    fn a_thread_shares_its_hold_and_another_is_refused() {
        let env = Env::new("hold-threads");
        let on_a_lock = vm(&env);
        // No directory to make the file in stands for a file system that takes no lock.
        let without = Vm {
            dir: env.root.join("missing"),
            config: on_a_lock.config.clone(),
        };
        for vm in [&on_a_lock, &without] {
            let outer = of(vm, "starting it").unwrap();
            let inner = of(vm, "saving its settings").unwrap();
            drop(outer);
            let other = || {
                std::thread::scope(|s| {
                    s.spawn(|| of(vm, "deleting it").map(drop).map_err(|e| e.to_string()))
                        .join()
                        .unwrap()
                })
            };
            assert_eq!(
                other().unwrap_err(),
                "t is busy: this reims-ctl is starting it. Try again once that is done"
            );
            drop(inner);
            other().unwrap();
        }
    }

    /// A start that waits for a VM says once what holds it, and has it once it is free.
    #[test]
    fn a_wait_ends_as_the_holder_does() {
        let env = Env::new("hold-wait");
        let vm = vm(&env);
        let mut other = Some(by_another(&vm, "starting it"));
        let mut said = Vec::new();
        let held = waiting(&vm, "starting it", &mut |s| {
            said.push(s.to_string());
            drop(other.take());
        })
        .unwrap();
        assert_eq!(
            said,
            ["waiting: another reims-ctl (pid 4242, reims-ctl start) is starting it"]
        );
        drop(held);
    }

    /// A command that has the file of a VM's lock open as the VM is deleted is refused, and makes
    /// nothing in its place: its lock is of a file that is gone.
    #[cfg(unix)]
    #[test]
    fn a_vm_deleted_while_a_command_waits_for_it_is_gone() {
        let env = Env::new("hold-deleted");
        let vm = vm(&env);
        let mut other = Some(by_another(&vm, "deleting it"));
        // The delete ends once the command has the lock's file open, before it looks at the lock.
        let refused = take_locked(&vm.dir, "saving its settings", |file| {
            std::fs::remove_dir_all(&vm.dir).unwrap();
            drop(other.take());
            reims_restore::download::try_lock_let_go(file)
        });
        let e = refused.unwrap_err().error("t");
        assert_eq!(e.to_string(), "t was deleted meanwhile, with its files");
        assert!(!vm.dir.exists());
    }

    /// A delete holds the VM until its files are gone: another command never gets hold of what is
    /// left of them, to start it or write in it.
    #[cfg(unix)]
    #[test]
    fn a_delete_holds_the_vm_until_its_files_are_gone() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let env = Env::new("hold-to-the-end");
        let vm = vm(&env);
        vm.save().unwrap();
        crate::vm::Registry::change(&mut |_| {}, |reg| reg.add("t", &vm.dir)).unwrap();
        // Enough that their removal takes a while, for a command that asks all along.
        let many = vm.dir.join("many");
        std::fs::create_dir(&many).unwrap();
        for i in 0..5000 {
            std::fs::write(many.join(i.to_string()), "").unwrap();
        }
        let (asks, done) = (AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            let other = s.spawn(|| {
                let mut refused = 0;
                while !done.load(Ordering::SeqCst) {
                    match of_dir("t", &vm.dir, "starting it") {
                        // The delete has it from now on.
                        Err(_) => refused += 1,
                        Ok(_held) if refused > 0 => {
                            assert!(!vm.dir.exists(), "held while its files are being removed");
                        }
                        Ok(_held) => asks.store(true, Ordering::SeqCst),
                    }
                }
                refused
            });
            while !asks.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            // The delete is refused itself where the other command has the VM just then.
            let deleted = loop {
                match crate::cli::delete_vm("t", false) {
                    Err(e) if e.to_string().starts_with("t is busy") => {}
                    r => break r,
                }
            };
            done.store(true, Ordering::SeqCst);
            assert!(other.join().unwrap() > 0);
            deleted.unwrap();
        });
        assert!(!vm.dir.exists());
    }

    /// Whatever writes a VM's disk, image, variables or settings is refused while another command
    /// holds the VM, before it changes anything: a second start, what a script runs before its
    /// QEMU, a snapshot taken, restored, renamed or deleted, a new image, an installer, a save of
    /// the settings, a suspended state discarded and a delete.
    #[test]
    fn whatever_writes_a_vm_is_refused_while_another_command_holds_it() {
        use crate::runtime::{StartExtras, prepare_start, start};
        use crate::{cli, opencore, qemu, snapshot, vm::CONFIG_FILE};
        let env = Env::new("hold-writers");
        let vm = vm(&env);
        vm.save().unwrap();
        let mut reg = crate::vm::Registry::load().unwrap();
        reg.add("t", &vm.dir).unwrap();
        reg.save().unwrap();
        crate::suspend::suspended_on(&vm.dir, &[]);
        let list = || {
            let mut names: Vec<_> = (std::fs::read_dir(&vm.dir).unwrap())
                .map(|e| e.unwrap().file_name())
                .collect();
            names.sort();
            (names, std::fs::read(vm.dir.join(CONFIG_FILE)).unwrap())
        };
        let other = by_another(&vm, "compacting its disk");
        let before = list();
        let linux = crate::host::Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let go = std::sync::atomic::AtomicBool::new(false);
        let mut quiet = |_: &str| {};
        let mut copy = vm.clone();
        let extras = StartExtras::default();
        let script = qemu::Invocation {
            program: "qemu".into(),
            args: Vec::new(),
            env: Vec::new(),
            unset: Vec::new(),
            dirs: Vec::new(),
        };
        let refused: Vec<(&str, Result<()>)> = vec![
            (
                "start",
                start(&vm, linux, true, &extras, &mut quiet).map(drop),
            ),
            (
                "script",
                prepare_start(&vm, linux, true, &extras, "", &script, &mut quiet),
            ),
            ("take", snapshot::take(&vm, None, &mut quiet, &go).map(drop)),
            (
                "restore",
                snapshot::restore(&vm, "a", &mut quiet, &go).map(drop),
            ),
            ("rename", snapshot::rename(&vm, "a", "b").map(drop)),
            ("delete", snapshot::delete(&vm, "a", &mut quiet).map(drop)),
            (
                "image",
                opencore::renew(&mut copy, None, &mut quiet).map(drop),
            ),
            (
                "eject",
                cli::set_installer(&mut copy, None, &mut quiet).map(drop),
            ),
            ("save", vm.save()),
            ("discard", crate::suspend::discard(&vm).map(drop)),
            ("rename the VM", crate::rename::rename("t", "u").map(drop)),
            ("delete the VM", cli::delete_vm("t", false).map(drop)),
        ];
        for (what, r) in refused {
            let e = r.expect_err(what).to_string();
            assert!(
                e.starts_with(
                    "t is busy: another reims-ctl (pid 4242, reims-ctl start) is compacting its \
                     disk."
                ),
                "{what}: {e}"
            );
        }
        assert_eq!(list(), before);
        assert!(crate::vm::Registry::load().unwrap().find("t").is_some());
        // And free again, it is deleted whole, its lock's file with it.
        drop(other);
        cli::delete_vm("t", false).unwrap();
        assert!(!vm.dir.exists());
    }
}
