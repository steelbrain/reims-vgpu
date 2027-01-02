use super::*;
use crate::ipsw::{Found, Source};
use crate::snapshot::tests::{arm64_vm, leftovers, raw_image};
use crate::testenv::Env;
use reims_restore::catalog::Entry;
use reims_restore::pipeline::{AUX_TRIMMED, CONFIG, DISK};
use reims_restore::sys::steps::Turns;
use std::cell::Cell;
use std::sync::atomic::Ordering::SeqCst;

/// An upgrade that writes a disk of `b`, or does what a test asks of it.
struct Fake {
    /// The macOS `latest` is.
    latest: (&'static str, &'static str),
    /// What its check of the VM's disk refuses with.
    refuses: Option<&'static str>,
    fails: bool,
    /// Its upgrade is stopped part way.
    stopped: bool,
    downloads: Cell<u32>,
}

/// One that succeeds.
fn works() -> Fake {
    Fake {
        latest: ("27.3.1", "26C91"),
        refuses: None,
        fails: false,
        stopped: false,
        downloads: Cell::new(0),
    }
}

impl Source for Fake {
    fn find(&self, want: &str, _: &mut dyn FnMut(&str)) -> Result<Found> {
        assert_eq!(want, "latest");
        let entry = Entry {
            version: self.latest.0.into(),
            build: self.latest.1.into(),
            url: "https://updates.cdn-apple.com/x/an.ipsw".into(),
            sha1: None,
            size: None,
        };
        Ok(Found::Download {
            entry,
            total: 1 << 20,
            have: 0,
        })
    }

    fn download(&self, _: &Entry, _: &mut dyn FnMut(&str), _: &AtomicBool) -> Result<PathBuf> {
        self.downloads.set(self.downloads.get() + 1);
        Ok("an.ipsw".into())
    }
}

impl Upgrader for Fake {
    fn ipsws(&self) -> &dyn Source {
        self
    }

    fn check(&self, _: &Path) -> Result<Macos> {
        match self.refuses {
            Some(why) => bail!("{why}"),
            None => Ok(macos(("26.6.2".into(), "25G83".into()))),
        }
    }

    fn release(&self, _: &Path) -> Result<Macos> {
        unreachable!("no IPSW is named by its path here")
    }

    fn upgrade(
        &self,
        ipsw: &Path,
        from: &Path,
        to: &Path,
        _: &mut dyn FnMut(&str),
        cancel: &AtomicBool,
    ) -> Result<()> {
        assert_eq!(ipsw, Path::new("an.ipsw"));
        assert!(from.join(DISK).is_file());
        raw_image(&to.join(DISK), b'b');
        if self.stopped {
            cancel.store(true, SeqCst);
            bail!("stopped");
        }
        if self.fails {
            bail!("Apple's TSS doesn't sign this build");
        }
        std::fs::write(to.join(AUX_TRIMMED), b"new nvram")?;
        std::fs::write(to.join(CONFIG), b"new bundle")?;
        Ok(())
    }
}

/// An arm64 VM that has started, with a snapshot an older reims-ctl took, without the bundle.
fn vm(env: &Env) -> Vm {
    let vm = arm64_vm(env);
    std::fs::write(vm.aux_trimmed(), b"old nvram").unwrap();
    let cancel = AtomicBool::new(false);
    let s = snapshot::take(&vm, Some("mine"), &mut |_| {}, &cancel).unwrap();
    assert_eq!(s.absent, [PathBuf::from(CONFIG)]);
    let record = vm.dir.join(snapshot::DIR).join(&s.id).join("snapshot.toml");
    let text = std::fs::read_to_string(&record).unwrap();
    let text = text.replace("absent = [\"config.cpio\"]", "absent = []");
    std::fs::write(&record, text + "\n# theirs\n").unwrap();
    std::fs::write(vm.ambrosia_config(), b"old bundle").unwrap();
    vm
}

fn upgrade(vm: &Vm, with: &Fake) -> Result<Option<String>> {
    let cancel = AtomicBool::new(false);
    run(vm, "latest", &mut |_| true, &mut |_| {}, with, &cancel)
}

/// The VM's disk's first byte, its NVRAM and its bundle.
fn holds(vm: &Vm) -> (u8, Vec<u8>, Vec<u8>) {
    let read = |p: PathBuf| std::fs::read(p).unwrap();
    let (nvram, bundle) = (read(vm.aux_trimmed()), read(vm.ambrosia_config()));
    (read(vm.disk())[0], nvram, bundle)
}

fn old() -> (u8, Vec<u8>, Vec<u8>) {
    (b'a', b"old nvram".to_vec(), b"old bundle".to_vec())
}

fn new() -> (u8, Vec<u8>, Vec<u8>) {
    (b'b', b"new nvram".to_vec(), b"new bundle".to_vec())
}

fn names(vm: &Vm) -> Vec<String> {
    let list = snapshot::list(vm).unwrap();
    list.into_iter().map(|s| s.name).collect()
}

fn nothing_left(vm: &Vm) {
    assert_eq!(leftovers(vm), Vec::<String>::new());
    assert!(!vm.dir.join(BUILDING).exists());
}

/// An upgrade puts the new files in the VM and keeps it as it was in a snapshot; that one, and one
/// an older reims-ctl took, bring back the old disk with the bundle its macOS starts with.
#[test]
fn an_upgraded_vm_goes_back_to_any_snapshot_of_before() {
    let env = Env::new("upgrade");
    let vm = vm(&env);
    let settings = std::fs::read(vm.dir.join("vm.toml")).unwrap();
    let mut asked = String::new();
    let cancel = AtomicBool::new(false);
    let agree = &mut |q: &str| {
        asked = q.to_string();
        true
    };
    let said = run(&vm, "latest", agree, &mut |_| {}, &works(), &cancel);
    let said = said.unwrap().unwrap();
    assert!(
        asked.starts_with("Upgrade t from macOS 26.6.2 (25G83) to 27.3.1 (26C91)?"),
        "{asked}"
    );
    assert!(asked.contains("\"before macOS 27.3.1\""), "{asked}");
    assert!(!asked.contains("not tried"), "{asked}");
    let back = "reims-ctl snapshot restore t \"before macOS 27.3.1\"";
    assert!(said.contains(back), "{said}");
    assert_eq!(holds(&vm), new());
    assert_eq!(std::fs::read(vm.dir.join("vm.toml")).unwrap(), settings);
    assert_eq!(names(&vm), ["mine", "before macOS 27.3.1"]);
    nothing_left(&vm);
    for s in ["mine", "before macOS 27.3.1"] {
        snapshot::restore(&vm, s, &mut |_| {}, &cancel).unwrap();
        assert_eq!(holds(&vm), old(), "{s}");
        upgrade(&vm, &works()).unwrap().unwrap();
        assert_eq!(holds(&vm), new(), "{s}");
    }
    let numbered = ["(2)", "(3)"].map(|n| format!("before macOS 27.3.1 {n}"));
    assert_eq!(names(&vm)[2..], numbered);
    // What a newer reims-ctl wrote in a snapshot's record stays.
    let kept = snapshot::find(&vm, "mine").unwrap().id;
    let record = vm.dir.join(snapshot::DIR).join(kept).join("snapshot.toml");
    let text = std::fs::read_to_string(record).unwrap();
    assert!(text.ends_with("# theirs\n"), "{text}");
}

/// Everything that puts an arm64 VM's files elsewhere or back takes each one its restore left, but
/// for two that nothing changes after it: a snapshot gone back to, and an upgrade gone back from,
/// also where the VM lost the files meanwhile. And reims-ctl counts them among the VM's files, by
/// which it tells that another VM is on them, or suspended on them. A file a restore comes to leave
/// that isn't taken along fails here.
#[test]
fn each_file_a_restore_leaves_goes_where_the_vm_goes() {
    use reims_restore::pipeline::{AUX, EACS_AUX, EACS_DISK, EACS_ISC, MACHINE_IDENTIFIER, MADE};
    let env = Env::new("files-go-along");
    let vm = vm(&env);
    std::fs::write(vm.dir.join(MACHINE_IDENTIFIER), b"an ecid").unwrap();
    // The first boot's, gone once it is finished.
    let left = MADE
        .iter()
        .filter(|f| ![EACS_ISC, EACS_AUX, EACS_DISK].contains(*f));
    let changes: Vec<PathBuf> = left
        .filter(|f| ![AUX, MACHINE_IDENTIFIER].contains(*f))
        .map(|f| vm.dir.join(f))
        .collect();
    let bytes = || -> Vec<_> { changes.iter().map(|f| std::fs::read(f).unwrap()).collect() };
    let was = bytes();
    for f in &changes {
        assert!(vm.files().contains(f), "{}", f.display());
    }
    let cancel = AtomicBool::new(false);
    snapshot::take(&vm, Some("whole"), &mut |_| {}, &cancel).unwrap();
    upgrade(&vm, &works()).unwrap().unwrap();
    for s in ["whole", "before macOS 27.3.1"] {
        for f in &changes[1..] {
            std::fs::remove_file(f).unwrap();
        }
        snapshot::restore(&vm, s, &mut |_| {}, &cancel).unwrap();
        assert!(bytes() == was, "{s}");
    }
}

/// An upgrade that fails, is stopped or is not agreed to leaves the VM as it was, with no snapshot
/// more and nothing left in its directory but its log.
#[test]
fn an_upgrade_that_does_not_end_leaves_the_vm_as_it_was() {
    let env = Env::new("upgrade-fails");
    let vm = vm(&env);
    let fails = Fake {
        fails: true,
        ..works()
    };
    let e = format!("{:#}", upgrade(&vm, &fails).unwrap_err());
    assert!(
        e.starts_with("the upgrade failed, and t is as it was"),
        "{e}"
    );
    assert!(e.contains(LOG) && e.contains("TSS"), "{e}");
    let stopped = Fake {
        stopped: true,
        ..works()
    };
    let e = format!("{:#}", upgrade(&vm, &stopped).unwrap_err());
    assert_eq!(e, "the upgrade was stopped, and t is as it was");
    let cancel = AtomicBool::new(false);
    let no = run(
        &vm,
        "latest",
        &mut |_| false,
        &mut |_| {},
        &works(),
        &cancel,
    );
    assert!(no.unwrap().is_none());
    // Of an upgrade we have not tried, the question says so.
    let untried = Fake {
        latest: ("27.3.2", "26C99"),
        ..works()
    };
    let mut asked = String::new();
    let refuse = &mut |q: &str| {
        asked = q.to_string();
        false
    };
    run(&vm, "latest", refuse, &mut |_| {}, &untried, &cancel).unwrap();
    assert!(asked.contains("We have not tried this upgrade"), "{asked}");
    let m = |version: &str| Macos {
        version: version.into(),
        build: None,
    };
    for now in ["15.6.1", "26.6.2", "27.2.1"] {
        assert!(tried(&m(now), &m("27.3.1")), "{now}");
        assert!(!tried(&m(now), &m("27.3.2")), "{now}");
    }
    assert!(!tried(&m("15.6"), &m("27.3.1")));
    let e = check_copy(&vm, (70 << 30) - 1, 70 << 30, 20 << 30).unwrap_err();
    let e = e.to_string();
    assert!(
        e.starts_with("upgrading t needs about 75.2 GB free in "),
        "{e}"
    );
    assert!(e.contains("21.5 GB of it to keep the VM"), "{e}");
    check_copy(&vm, 70 << 30, 70 << 30, 20 << 30).unwrap();
    assert_eq!(holds(&vm), old());
    assert_eq!(names(&vm), ["mine"]);
    nothing_left(&vm);
}

/// What can't be upgraded is refused before anything is downloaded.
#[test]
fn what_cant_be_upgraded_is_refused_before_a_download() {
    let env = Env::new("upgrade-refused");
    let vm = vm(&env);
    let refused = |vm: &Vm, with: &Fake| {
        let e = format!("{:#}", upgrade(vm, with).unwrap_err());
        assert_eq!(with.downloads.get(), 0, "{e}");
        e
    };
    let latest = |version, build| Fake {
        latest: (version, build),
        ..works()
    };
    let e = refused(&vm, &latest("26.6.2", "25G83"));
    assert_eq!(e, "t already has macOS 26.6.2 (25G83)");
    let e = refused(&vm, &latest("26.6.1", "25G80"));
    assert!(e.contains("newer than 26.6.1 (25G80)"), "{e}");
    let encrypted = Fake {
        refuses: Some("FileVault is on"),
        ..works()
    };
    assert_eq!(refused(&vm, &encrypted), "FileVault is on");
    let mut other = vm.clone();
    other.config.disk = "disk.qcow2".into();
    other.config.disk_format = crate::vm::ImageFormat::Qcow2;
    let e = refused(&other, &works());
    assert!(
        e.contains("not the one reims-ctl made for it, disk.img"),
        "{e}"
    );
    use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
    for f in [EACS_ISC, EACS_AUX] {
        std::fs::write(vm.dir.join(f), b"before").unwrap();
    }
    let e = refused(&vm, &works());
    assert!(e.contains("has not finished its first boot"), "{e}");
    let mut other = vm.clone();
    other.config.vmapple = None;
    assert!(refused(&other, &works()).contains("Software Update"));
    assert_eq!(holds(&vm), old());
}

/// An upgrade cut off as its files go in, as by a host that dies there, is finished by the restore
/// its refusal names, run again; until then the VM does not start, and it can be cut off again.
#[test]
fn an_upgrade_cut_off_as_it_goes_in_is_finished_by_its_restore() {
    use crate::snapshot::tests::{CUT, Cut};
    let env = Env::new("upgrade-cut");
    let vm = vm(&env);
    let cancel = AtomicBool::new(false);
    let mut order = vec!["prepare".to_string(), "undo".into(), "apply".into()];
    for f in [DISK, AUX_TRIMMED, CONFIG] {
        order.extend([format!("moved {f}"), format!("swapped {f}")]);
    }
    order.extend(["settings".into(), "finish".into()]);
    let name = "the upgrade to macOS 27.3.1";
    for at in &order {
        CUT.with(|c| *c.borrow_mut() = Some(at.clone()));
        let e = upgrade(&vm, &works()).unwrap_err();
        assert!(e.is::<Cut>(), "{at}: {e:#}");
        let e = snapshot::take(&vm, None, &mut |_| {}, &cancel).unwrap_err();
        let way = format!("reims-ctl snapshot restore t {name:?}");
        assert!(format!("{e:#}").ends_with(&way), "{at}: {e:#}");
        assert!(names(&vm).contains(&name.to_string()), "{at}");
        // Once more, where that run reaches another cut.
        CUT.with(|c| *c.borrow_mut() = Some("finish".into()));
        let e = snapshot::restore(&vm, name, &mut |_| {}, &cancel).unwrap_err();
        assert!(e.is::<Cut>(), "{at}: {e:#}");
        let done = snapshot::restore(&vm, name, &mut |_| {}, &cancel).unwrap();
        assert!(
            done.starts_with("t: the upgrade to macOS 27.3.1 is in"),
            "{done}"
        );
        assert_eq!(holds(&vm), new(), "{at}");
        assert_eq!(names(&vm), ["mine", "before macOS 27.3.1"], "{at}");
        nothing_left(&vm);
        snapshot::restore(&vm, "before macOS 27.3.1", &mut |_| {}, &cancel).unwrap();
        snapshot::delete(&vm, "before macOS 27.3.1", &mut |_| {}).unwrap();
        assert_eq!(holds(&vm), old(), "{at}");
    }
}

/// An upgrade of which one step is refused, or which is cut off at it, leaves the VM as it was, or
/// says that its restore is to be run, which finishes it: never a VM that is some of each and
/// starts so. The next upgrade of one that is as it was ends whole.
fn an_upgrade_refused_or_cut_off_at_any_step_leaves_no_mix(turns: Turns) {
    let mut bad = Vec::new();
    let env = std::cell::RefCell::new(None);
    let run = |turn: &steps::Turn| {
        drop(env.take());
        let made = Env::new("upgrade-steps");
        let vm = vm(&made);
        env.replace(Some(made));
        let answer = turn.run(|| upgrade(&vm, &works()));
        (vm, answer)
    };
    let look = |(vm, answer): (Vm, Result<Option<String>>), step: &str| {
        let going = snapshot::list(&vm).unwrap().into_iter().find(|s| s.upgrade);
        if let Some(why) = snapshot::cut_off(&vm) {
            let name = going.map(|s| s.name).unwrap_or_default();
            let cancel = AtomicBool::new(false);
            let ended = snapshot::restore(&vm, &name, &mut |_| {}, &cancel);
            if ended.is_err() || holds(&vm) != new() {
                bad.push(format!("{step}: {why}: {ended:?}, {:?}", holds(&vm)));
            }
        } else if holds(&vm) != if answer.is_ok() { new() } else { old() } {
            bad.push(format!("{step}: {answer:?}, {:?}", holds(&vm)));
        }
        if holds(&vm) == old() {
            let again = upgrade(&vm, &works());
            if again.is_err() || holds(&vm) != new() {
                bad.push(format!("{step}, again: {again:?}, {:?}", holds(&vm)));
            }
        }
    };
    let steps = turns.take(run, look);
    assert!(steps.len() * turns.of > 30, "{steps:#?}");
    assert_eq!(bad, Vec::<String>::new());
}
crate::testenv::share_turns!(
    an_upgrade_refused_or_cut_off_at_any_step_leaves_no_mix,
    "copy vm.toml"
);
