use super::super::tests::{arm64_vm, filled, leftovers, names, raw_image, x86_vm};
use super::*;
use crate::suspend::tests::{leave_with, use_up};
use crate::testenv::Env;
use std::path::PathBuf;

/// A VM as a checkpoint works it, without a QEMU: what its guest has in memory, and each memory
/// a start brought back.
struct Fake<'a> {
    vm: &'a Vm,
    up: bool,
    memory: &'static str,
    back: Vec<String>,
    /// The bytes free, whatever this machine has.
    free: u64,
    /// The starts that fail before one works.
    fails: u32,
    /// Set as it is suspended, as by a Ctrl-C soon after.
    stops: Option<&'a AtomicBool>,
    /// Whether its QEMU runs on after a snapshot.
    runs_on: bool,
    /// The arguments of its QEMU.
    args: Vec<String>,
    /// Whether its suspend is refused, as its graphics or a device of the host's can.
    refuses: bool,
}

impl<'a> Fake<'a> {
    fn new(vm: &'a Vm, memory: &'static str) -> Fake<'a> {
        Fake {
            vm,
            up: true,
            memory,
            back: Vec::new(),
            free: u64::MAX,
            fails: 0,
            stops: None,
            runs_on: true,
            args: Vec::new(),
            refuses: false,
        }
    }
}

impl Guest for Fake<'_> {
    fn runs(&self) -> bool {
        self.up
    }

    fn refuse(&self) -> Result<()> {
        Ok(())
    }

    fn could_keep(&self, kept: &[PathBuf]) -> Result<()> {
        suspend::could_keep(self.vm, &self.args, kept)
    }

    fn free(&self) -> Result<u64> {
        Ok(self.free)
    }

    fn suspend(&mut self, progress: &mut dyn FnMut(&str)) -> Result<()> {
        assert!(self.up);
        if self.refuses {
            progress(BUSY);
            bail!("its graphics can't be saved");
        }
        progress(suspend::SAVING);
        leave_with(self.vm, self.memory);
        self.up = false;
        if let Some(stop) = self.stops {
            stop.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    fn suspend_while(
        &mut self,
        progress: &mut dyn FnMut(&str),
        meanwhile: &mut suspend::Meanwhile<'_>,
    ) -> Result<bool> {
        self.suspend(progress)?;
        meanwhile(progress);
        if self.runs_on {
            assert_eq!(use_up(self.vm)?, self.memory);
        }
        self.up = self.runs_on;
        Ok(self.up)
    }

    fn start(&mut self) -> Result<()> {
        assert!(!self.up);
        if self.fails > 0 {
            self.fails -= 1;
            bail!("no start this time");
        }
        self.back.push(use_up(self.vm)?);
        self.up = true;
        Ok(())
    }

    fn let_go(&mut self, s: &Snapshot) -> Result<()> {
        assert!(self.up, "before the VM runs");
        super::super::delete(self.vm, &s.name, &mut |_| {}).map(drop)
    }
}

/// What a suspend can say before it is refused.
const BUSY: &str = "the VM is busy: trying again for up to 20 seconds";

/// No Ctrl-C.
static GO: AtomicBool = AtomicBool::new(false);

fn disk(vm: &Vm) -> Vec<u8> {
    std::fs::read(vm.disk()).unwrap()
}

/// Takes the snapshot `one` of `vm` with `first` in its memory, whose guest then writes its disk.
fn one_then_more(vm: &Vm, first: &'static str) {
    let mut guest = Fake::new(vm, first);
    let s = take_running(vm, Some("one"), &mut guest, &mut |_| {}, &GO).unwrap();
    assert!(s.memory);
    assert!(
        super::super::held(vm, &s)
            .describe()
            .ends_with(", with its memory")
    );
    assert!(guest.up);
    assert!(guest.back.is_empty(), "it was started again");
    assert!(!suspend::saved(vm));
    raw_image(&vm.disk(), b'b');
}

/// A running VM's snapshot holds its memory and its disk at one moment, and leaves it running. The
/// way back keeps the present the same way first, says under which name, and brings both back;
/// and so does the way back from there, to the present that was.
#[test]
fn a_vm_goes_back_to_what_was_open_then_and_forth_again() {
    let env = Env::new("checkpoint");
    let vm = x86_vm(&env, None);
    one_then_more(&vm, "a letter");
    let mut guest = Fake::new(&vm, "a letter, longer");
    let mut said = Vec::new();
    let done = go_back(
        &vm,
        "one",
        &mut guest,
        &mut |l| said.push(l.to_string()),
        &GO,
    )
    .unwrap();
    assert_eq!(guest.back, ["a letter"]);
    assert_eq!(disk(&vm), filled(b'a'));
    let kept = names(&vm);
    assert_eq!(kept.len(), 2);
    let present = kept.iter().find(|n| *n != "one").unwrap();
    assert!(present.starts_with("before going back "), "{present}");
    assert!(
        done.ends_with(&format!(
            "kept as the snapshot {present:?}, until you go back again"
        )),
        "{done}"
    );
    assert!(
        said[0].contains(&format!("as the snapshot {present:?}")),
        "{said:?}"
    );
    assert_eq!(leftovers(&vm), Vec::<String>::new());

    go_back(&vm, present, &mut guest, &mut |_| {}, &GO).unwrap();
    assert_eq!(guest.back, ["a letter", "a letter, longer"]);
    assert_eq!(disk(&vm), filled(b'b'));
    assert_eq!(names(&vm).len(), 3, "the one it went back to stays");
}

/// A snapshot of a running VM, and a way back, say that they keep it as it is once its save begins,
/// and not where the suspend is refused
#[test]
fn a_snapshot_says_that_it_begins_once_nothing_refuses_it() {
    let env = Env::new("checkpoint-begins");
    let vm = x86_vm(&env, None);
    one_then_more(&vm, "open");
    let mut guest = Fake::new(&vm, "open");
    for refuses in [true, false] {
        guest.refuses = refuses;
        for (back, begins) in [
            (false, "taking a snapshot of it as it runs: "),
            (true, "keeping it as it is now first, "),
        ] {
            let mut said = Vec::new();
            let say = &mut |l: &str| said.push(l.to_string());
            let refused = match back {
                false => take_running(&vm, Some("two"), &mut guest, say, &GO).is_err(),
                true => go_back(&vm, "one", &mut guest, say, &GO).is_err(),
            };
            assert_eq!(refused, refuses, "{begins}");
            if refuses {
                assert_eq!(said, [BUSY], "{begins}");
            } else {
                assert!(said[0].starts_with(begins), "{said:?}");
                assert_eq!(said[1], suspend::SAVING);
            }
        }
    }
}

/// Of the presents that ways back kept, the newest stays, and one that got a name of its own. The
/// others go, as is told, and so does one that a failed way back put back.
#[test]
fn a_way_back_lets_go_of_what_an_earlier_one_kept() {
    let env = Env::new("checkpoint-one-present");
    let vm = x86_vm(&env, None);
    one_then_more(&vm, "open");
    take(&vm, Some("before going back"), &mut |_| {}, &GO).unwrap();
    let mut guest = Fake::new(&vm, "open");
    let mut back = || go_back(&vm, "one", &mut guest, &mut |_| {}, &GO).unwrap();
    let kept = |ours: &[&str]| {
        let all = list(&vm).unwrap().into_iter();
        let all: Vec<_> = all.filter(|s| !ours.contains(&&*s.name)).collect();
        assert_eq!(all.len(), 1, "{all:?}");
        assert!(all[0].by_go_back);
        all[0].name.clone()
    };
    let ours = ["one", "before going back"];
    back();
    let first = kept(&ours);
    let said = back();
    let gone = format!(". {first:?}, which the last way back kept, is gone: ");
    assert!(said.contains(&gone), "{said}");
    let second = kept(&ours);
    super::super::rename(&vm, &second, "mine").unwrap();
    assert!(!back().contains("is gone"));
    kept(&["one", "before going back", "mine"]);
}

/// The snapshots to go back to are listed the newest first, each with its time and space. One
/// taken with the VM shut down is not among them, and one whose memory does not read says so.
#[test]
fn the_snapshots_to_go_back_to_are_listed() {
    let env = Env::new("checkpoint-listed");
    let vm = x86_vm(&env, None);
    assert!(listed(&vm).unwrap().is_empty());
    take(&vm, Some("off"), &mut |_| {}, &GO).unwrap();
    one_then_more(&vm, "a letter");
    // The list goes by milliseconds.
    std::thread::sleep(std::time::Duration::from_millis(5));
    let mut guest = Fake::new(&vm, "more");
    take_running(&vm, Some("two"), &mut guest, &mut |_| {}, &GO).unwrap();
    let lines = listed(&vm).unwrap();
    assert_eq!(lines.len(), 2, "{lines:?}");
    for (line, name) in lines.iter().zip(["two", "one"]) {
        let taken = find(&vm, name).unwrap().taken;
        assert!(
            line.starts_with(&format!("{name}: taken {taken}, ")),
            "{line}"
        );
        assert!(line.ends_with(", with its memory"), "{line}");
    }
    let one = find(&vm, "one").unwrap();
    let memory = super::super::dir_of(&vm, &one.id).join(super::super::MEMORY);
    std::fs::remove_dir_all(memory).unwrap();
    let lines = listed(&vm).unwrap();
    assert!(
        lines[1].contains(". It can't be gone back to: "),
        "{lines:?}"
    );
}

/// Whatever fails once the VM stands still, it starts again with all that was open: where the
/// snapshot can't be taken, or was stopped, where the old one can't be put back, and where the VM
/// does not start from it.
#[test]
fn a_vm_that_was_suspended_starts_again_whatever_fails() {
    let env = Env::new("checkpoint-fails");
    let vm = x86_vm(&env, None);
    let stop = AtomicBool::new(false);
    let mut guest = Fake::new(&vm, "open");
    guest.stops = Some(&stop);
    let e = take_running(&vm, Some("one"), &mut guest, &mut |_| {}, &stop).unwrap_err();
    assert!(
        e.to_string().starts_with("the snapshot was stopped"),
        "{e:#}"
    );
    assert!(guest.up && !stop.load(Ordering::SeqCst));
    assert!(guest.back.is_empty());
    assert!(names(&vm).is_empty());
    assert_eq!(leftovers(&vm), Vec::<String>::new());
    // Its QEMU doesn't run on.
    guest.stops = None;
    guest.runs_on = false;
    take_running(&vm, Some("kept"), &mut guest, &mut |_| {}, &stop).unwrap();
    assert!(guest.up);
    assert_eq!(guest.back, ["open"]);
    super::super::delete(&vm, "kept", &mut |_| {}).unwrap();

    one_then_more(&vm, "open");
    // The present can't be kept.
    let mut guest = Fake::new(&vm, "unsaved");
    guest.stops = Some(&stop);
    let e = go_back(&vm, "one", &mut guest, &mut |_| {}, &stop).unwrap_err();
    assert!(
        format!("{e:#}").starts_with("t did not go back to \"one\""),
        "{e:#}"
    );
    assert_eq!((guest.up, names(&vm).len()), (true, 1));
    // The old one doesn't start.
    guest.stops = None;
    guest.fails = 1;
    let e = go_back(&vm, "one", &mut guest, &mut |_| {}, &stop).unwrap_err();
    let e = format!("{e:#}");
    assert!(e.contains("and is as it was: no start this time"), "{e}");
    assert_eq!((guest.up, names(&vm).len()), (true, 2));
    // The old one can't be put back.
    let one = find(&vm, "one").unwrap();
    let vars = super::super::dir_of(&vm, &one.id).join("files/OVMF_VARS.fd");
    std::fs::write(vars, "").unwrap();
    let e = go_back(&vm, "one", &mut guest, &mut |_| {}, &stop).unwrap_err();
    assert!(format!("{e:#}").contains("is as it was: "), "{e:#}");
    assert!(guest.up);
    assert_eq!(guest.back, ["unsaved"; 3]);
    assert_eq!(disk(&vm), filled(b'b'));
}

/// An arm64 VM's snapshot as it runs is taken whatever of its own files QEMU doesn't read is there:
/// the auxiliary storage its restore left, and the configuration of its firmware
#[test]
fn an_arm64_vm_is_kept_as_it_runs_whichever_files_it_has() {
    for (aux, config) in [(true, true), (true, false), (false, false)] {
        let env = Env::new("checkpoint-arm64");
        let vm = arm64_vm(&env);
        std::fs::write(vm.aux_trimmed(), b"nvram").unwrap();
        if !aux {
            std::fs::remove_file(vm.dir.join("aux.img")).unwrap();
        }
        if config {
            std::fs::write(vm.ambrosia_config(), b"a bundle").unwrap();
        }
        let guest = Fake::new(&vm, "open");
        ready(&vm, &guest, 1).unwrap();
    }
}

/// What a snapshot of a running VM can't be taken of, or has no room for, is refused before the
/// guest stands still, with how to take one of the VM shut down; and one without memory is
/// nothing to go back to.
#[test]
fn a_snapshot_of_a_running_vm_that_cannot_be_is_refused_first() {
    let env = Env::new("checkpoint-refused");
    let mut vm = x86_vm(&env, None);
    let none = AtomicBool::new(false);
    take(&vm, Some("off"), &mut |_| {}, &none).unwrap();
    let mut guest = Fake::new(&vm, "open");
    let e = go_back(&vm, "off", &mut guest, &mut |_| {}, &none).unwrap_err();
    assert!(
        e.to_string().contains("keeps no memory to go back to"),
        "{e}"
    );
    assert!(go_back(&vm, "none", &mut guest, &mut |_| {}, &none).is_err());
    assert!(guest.up);
    let one = ready(&vm, &guest, 1).unwrap();
    guest.free = 2 * one;
    ready(&vm, &guest, 2).unwrap();
    guest.free = 2 * one - 1;
    let e = take_running(&vm, Some("on"), &mut guest, &mut |_| {}, &none)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("and as much again when you go back to it"),
        "{e}"
    );
    assert!(guest.up && guest.back.is_empty());
    guest.free = one - 1;
    assert!(ready(&vm, &guest, 1).is_err());
    // A disk of the user's own arguments, which no snapshot keeps.
    let more = env.root.join("more.img");
    std::fs::write(&more, "more").unwrap();
    guest.free = u64::MAX;
    guest.args = vec![format!("file={},format=raw,if=none", more.display())];
    let e = take_running(&vm, Some("on"), &mut guest, &mut |_| {}, &none).unwrap_err();
    assert!(
        e.to_string()
            .contains("more.img too, which no snapshot keeps"),
        "{e}"
    );
    assert!(guest.up && guest.back.is_empty());
    drop(guest);
    vm.config.disk = env.root.join("elsewhere.img");
    let guest = Fake::new(&vm, "open");
    let e = ready(&vm, &guest, 1).unwrap_err().to_string();
    assert!(
        e.starts_with("t is running: shut it down first (reims-ctl stop t)"),
        "{e}"
    );
    assert!(e.contains("elsewhere.img is not in snapshots"), "{e}");
}
