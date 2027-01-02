//! Which monitor a suspended arm64 VM comes back on, where an accelerator of QEMU's own ran it. The
//! QEMU it ran on is kept with its monitor ([`super::keep_qemu`]), and an update installs another. A
//! monitor reads what an earlier one of its interface saved, so the way back puts the installed one
//! in the kept one's place ([`exchange`]).
//!
//! Only a QEMU that has the monitor look at the state first is given another one. It asks as it loads
//! the state, before that is marked as used and before the guest's disks change, and says [`GOES_ON`]
//! where the monitor can go on with it. Where the VM did not come back and that was not said, it comes
//! back on the monitor it was suspended with ([`come_back`]).
//!
//! That one stays beside the other, in [`SAVED_WITH`], until the VM's next suspend. Each is written
//! beside its place and renamed into it, so both are whole after a power cut, and the files the kept
//! build shares with others, as hard links, stay as they are.

use super::{QEMU, Record, Saved};
use crate::engine;
use crate::record::replace_private;
use crate::runtime;
use crate::vm::Vm;
use aho_corasick::AhoCorasick;
use anyhow::Result;
use reims_restore::sys::steps;
use std::path::{Path, PathBuf};

/// The monitor a VM was suspended with, in [`QEMU`], while the installed one has its place.
const SAVED_WITH: &str = "suspended-monitor";

/// What QEMU says once the monitor has looked at a state and can go on with it.
const GOES_ON: &str = "the monitor can go on with the saved VM";

/// The monitor in the build that is kept for `record`, a state of `vm`'s, by its real path, and the
/// name of its accelerator. None where the VM ran on none, or its QEMU is one the user named.
fn kept(vm: &Vm, record: &Record) -> Option<(PathBuf, String)> {
    let name = engine::of_args(&record.args)?;
    let file = steps::canonicalize(engine::monitor_file(&record.program, &name)?).ok()?;
    let ours = steps::canonicalize(vm.dir.join(QEMU)).ok()?;
    file.starts_with(ours).then_some((file, name))
}

/// Puts the installed monitor in the place of the one kept for `record`, where it is another and the
/// kept QEMU can have it look at the state: whether it did.
fn exchange(vm: &Vm, record: &Record) -> Result<bool> {
    let Some((place, name)) = kept(vm, record) else {
        return Ok(false);
    };
    // Of a start that was cut off.
    put_back(vm, &place)?;
    let installed = crate::install::qemu_binary(vm.config.profile)?;
    let Some(installed) = engine::monitor_file(&installed, &name).filter(|f| f.is_file()) else {
        return Ok(false);
    };
    let (was, new) = (steps::read(&place)?, steps::read(installed)?);
    if was == new || !reads(&new, &was) || !asks(&record.program)? {
        return Ok(false);
    }
    replace_private(&vm.dir.join(QEMU).join(SAVED_WITH), &was)?;
    replace_private(&place, &new)?;
    Ok(true)
}

/// Puts the monitor `vm` was suspended with back in its `place`, where another has it.
fn put_back(vm: &Vm, place: &Path) -> Result<()> {
    let was = vm.dir.join(QEMU).join(SAVED_WITH);
    if was.is_file() {
        crate::os::rename_held(&was, place, crate::os::HELD_FILE)?;
    }
    Ok(())
}

/// Forgets the monitor that `vm`, which is suspended once more, was suspended with before.
pub(super) fn forget(kept: &Path) -> Result<()> {
    match steps::remove_file(kept.join(SAVED_WITH)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Whether the monitor `new` reads what the monitor `was` saved and can say so before the VM runs, by
/// the heads of their files (`MonitorImageHeader` in QEMU's `accel/rootstock/monitor_abi.h`): 8 bytes
/// of code, the magic number, the interface's version and, in a word with other flags, that it looks.
fn reads(new: &[u8], was: &[u8]) -> bool {
    const MAGIC: [u8; 8] = 0x0072_6f74_696e_6f6d_u64.to_le_bytes();
    const LOOKS: u32 = 0x200;
    let head = |of: &[u8]| {
        let (magic, rest) = of.get(8..24)?.split_at(8);
        let (version, flags) = rest.split_at(4);
        let word = |b: &[u8]| b.try_into().map(u32::from_le_bytes).ok();
        (magic == MAGIC).then_some((word(version)?, word(flags)?))
    };
    let (Some((new, flags)), Some((was, _))) = (head(new), head(was)) else {
        return false;
    };
    new == was && flags & LOOKS != 0
}

/// Whether the QEMU `program` has the monitor look at a state as it loads it: whether it has the words
/// it then says.
fn asks(program: &Path) -> Result<bool> {
    let words = AhoCorasick::new([GOES_ON])?;
    let found = words.stream_find_iter(std::fs::File::open(program)?).next();
    Ok(found.transpose()?.is_some())
}

/// A try to bring a VM back, which tells what it does to what it is given ([`come_back`]).
pub type Come<'a, T> = dyn FnMut(&mut dyn FnMut(&str)) -> Result<T> + 'a;

/// Runs `come`, a try to bring `vm` back from `saved` that tells `progress`, on the installed monitor
/// where it can be ([`exchange`]). Where that fails and QEMU had not said that the monitor can go on,
/// it runs `come` once more on the monitor the VM was suspended with, whose words are then the error.
/// `may` says whether the start is still wanted. A `come` that fails has ended its QEMU.
pub fn come_back<T>(
    vm: &Vm,
    saved: &Saved,
    may: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(&str),
    come: &mut Come<'_, T>,
) -> Result<T> {
    // Without the exchange it comes back on what it has.
    let exchanged = exchange(vm, &saved.record).unwrap_or(false);
    let came = come(progress);
    let refused = came.is_err()
        && exchanged
        && may()
        && super::saved(vm)
        && !runtime::running(vm)
        && !runtime::run_log(&vm.qemu_log()).contains(GOES_ON);
    let Some((place, name)) = kept(vm, &saved.record).filter(|_| refused) else {
        return came;
    };
    put_back(vm, &place)?;
    let line = format!(
        "the installed {name} did not take {vm}'s saved state: {again} with the one it was suspended \
         with",
        name = engine::called(&name),
        vm = vm.name(),
        again = runtime::AGAIN,
    );
    progress(&line);
    runtime::log_again(vm, &line);
    come(progress)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Profile;
    use crate::testenv::Env;
    use std::cell::RefCell;

    /// A monitor's file that ends in `tail`, of the interface's `version`, which looks where `looks`.
    fn image(version: u32, looks: bool, tail: &str) -> Vec<u8> {
        let flags: u32 = if looks { 0x3700 } else { 0x3500 };
        let mut of = vec![0xcc; 8];
        of.extend(b"monitor\0");
        of.extend(version.to_le_bytes());
        of.extend(flags.to_le_bytes());
        of.extend(tail.as_bytes());
        of
    }

    /// A VM suspended on a build of QEMU that holds `words` and ran the monitor `was`, where `new` is
    /// installed since: the VM, its state, its monitor's place, and the same file by another name, as
    /// another VM's kept build has it.
    fn suspended(env: &Env, words: &str, was: &[u8], new: &[u8]) -> (Vm, Saved, PathBuf, PathBuf) {
        let mut vm = crate::snapshot::tests::arm64_vm(env);
        vm.config.profile = Profile::VmappleArm64;
        let build = |at: &Path, qemu: &str, monitor: &[u8]| {
            for d in ["bin", "share/qemu"] {
                std::fs::create_dir_all(at.join(d)).unwrap();
            }
            std::fs::write(at.join("bin/qemu"), qemu).unwrap();
            std::fs::write(at.join("share/qemu/rootstock.bin"), monitor).unwrap();
            at.join("bin/qemu")
        };
        env.set(
            "REIMS_CTL_QEMU",
            build(&env.root.join("installed"), "", new),
        );
        super::super::tests::leave_with(&vm, "open");
        let kept = vm.dir.join(QEMU).join("build");
        build(&kept, &format!("code{words}code"), was);
        let mut record = super::super::read(&vm).unwrap();
        record.args = ["-accel", "rootstock,store=s"].map(String::from).to_vec();
        super::super::write_record(&vm.dir.join("suspended/suspended.toml"), &record).unwrap();
        let (place, other) = (
            kept.join("share/qemu/rootstock.bin"),
            env.root.join("other"),
        );
        let _ = std::fs::remove_file(&other);
        // A FAT disk, where a VM may be kept, has no links.
        if std::fs::hard_link(&place, &other).is_err() {
            std::fs::copy(&place, &other).unwrap();
        }
        let saved = super::super::open(&vm).unwrap();
        (vm, saved, place, other)
    }

    /// A suspended VM comes back on the installed monitor, where that has the interface of the one it
    /// was suspended with and the kept QEMU has it look at the state first; else on its own. Another
    /// build that shares the file keeps its own, and its own goes as the VM is suspended again.
    #[test]
    fn a_vm_comes_back_on_the_installed_monitor_where_that_can_look() {
        let (was, new) = (image(8, true, "old"), image(8, true, "new"));
        for (at, words, was, new, takes) in [
            ("takes", GOES_ON, was.clone(), new.clone(), true),
            ("first", GOES_ON, image(8, false, "old"), new.clone(), true),
            ("same", GOES_ON, was.clone(), was.clone(), false),
            (
                "interface",
                GOES_ON,
                was.clone(),
                image(9, true, "new"),
                false,
            ),
            ("blind", GOES_ON, was.clone(), image(8, false, "new"), false),
            ("no-words", "", was.clone(), new.clone(), false),
            ("no-monitor", GOES_ON, was.clone(), b"new".to_vec(), false),
        ] {
            let env = Env::new(&format!("monitor-{at}"));
            let (vm, saved, place, other) = suspended(&env, words, &was, &new);
            let ran = come_back(&vm, &saved, &|| true, &mut |l| panic!("{l}"), &mut |_| {
                Ok(std::fs::read(&place)?)
            });
            assert!(
                ran.unwrap() == if takes { new } else { was.clone() },
                "{at}"
            );
            assert!(std::fs::read(other).unwrap() == was, "{at}");
            let beside = vm.dir.join(QEMU).join(SAVED_WITH);
            assert_eq!(std::fs::read(&beside).ok(), takes.then_some(was), "{at}");
            let program = std::fs::canonicalize(&saved.record.program).unwrap();
            super::super::keep_qemu(&vm.dir, &program, saved.record.args).unwrap();
            assert!(!beside.exists(), "{at}");
        }
        // None is installed.
        let env = Env::new("monitor-gone");
        let (vm, saved, place, _) = suspended(&env, GOES_ON, &was, &new);
        std::fs::remove_file(env.root.join("installed/share/qemu/rootstock.bin")).unwrap();
        let ran = come_back(&vm, &saved, &|| true, &mut |_| {}, &mut |_| {
            Ok(std::fs::read(&place)?)
        });
        assert!(ran.unwrap() == was);
    }

    /// Where the installed monitor doesn't say that it can go on with the state, the VM comes back on
    /// its own, whose words are the error where it can't either. Not once it was said, nor where the
    /// state is used or the start is called off.
    #[test]
    fn a_vm_whose_state_the_installed_monitor_refuses_comes_back_on_its_own() {
        let (was, new) = (image(8, true, "old"), image(8, true, "new"));
        let took = format!("rootstock: {GOES_ON}, and took 9 ms to say so");
        for (at, says, used, off, tries) in [
            ("refuses", "the monitor's words", false, false, 2),
            ("took", took.as_str(), false, false, 1),
            ("used", "", true, false, 1),
            ("off", "", false, true, 1),
        ] {
            for comes in [true, false] {
                let env = Env::new(&format!("monitor-{at}-{comes}"));
                let (vm, saved, place, other) = suspended(&env, GOES_ON, &was, &new);
                let (ran, mut said) = (RefCell::new(Vec::new()), Vec::new());
                let mut come = |_: &mut dyn FnMut(&str)| {
                    let has = std::fs::read(&place)?;
                    let own = has == was;
                    ran.borrow_mut().push(has);
                    if own && comes {
                        return Ok(());
                    }
                    std::fs::create_dir_all(vm.logs_dir())?;
                    std::fs::write(vm.qemu_log(), says)?;
                    if used {
                        std::fs::remove_dir_all(vm.dir.join("suspended"))?;
                    }
                    anyhow::bail!("{}", if own { "its own's" } else { "the new one's" })
                };
                let mut tell = |l: &str| said.push(l.to_owned());
                let came = come_back(&vm, &saved, &|| !off, &mut tell, &mut come);
                let all = [new.clone(), was.clone()];
                assert!(ran.into_inner() == all[..tries], "{at}");
                let why = came.map_err(|e| e.to_string());
                let then = match (tries, comes) {
                    (2, true) => Ok(()),
                    (2, false) => Err("its own's".to_string()),
                    _ => Err("the new one's".to_string()),
                };
                assert_eq!(why, then, "{at}");
                assert_eq!(said.len(), tries - 1, "{said:?}");
                assert!(
                    said.iter()
                        .all(|l| l.contains("the installed Rootstock did not take"))
                );
                assert!(std::fs::read(other).unwrap() == was);
            }
        }
    }

    /// A start of a suspended VM takes that way: where its QEMU doesn't come up on the installed
    /// monitor, as one here that can't run, it says so and tries the VM's own.
    #[test]
    fn a_start_tries_the_installed_monitor_and_then_the_vms_own() {
        use crate::host::{Arch, Host, Os};
        let env = Env::new("monitor-start");
        let (was, new) = (image(8, true, "old"), image(8, true, "new"));
        let (mut vm, _, place, _) = suspended(&env, GOES_ON, &was, &new);
        vm.config.graphics = Some(crate::vm::Graphics::ReimsVgpu);
        vm.config.audio.enabled = false;
        let host = Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        };
        let (none, mut said) = (runtime::StartExtras::default(), Vec::new());
        let mut tell = |l: &str| said.push(l.to_owned());
        let e = runtime::start(&vm, host, false, &none, &mut tell).unwrap_err();
        assert!(format!("{e:#}").contains("is kept"), "{e:#}");
        let again = said
            .iter()
            .filter(|l| l.contains("the installed Rootstock did not take"));
        assert_eq!(again.count(), 1, "{said:?}");
        assert!(std::fs::read(place).unwrap() == was && crate::suspend::saved(&vm));
    }

    /// A computer that stops once the files are exchanged leaves both whole: the next start has the one
    /// the VM was suspended with again, whatever is installed then
    #[test]
    fn a_start_cut_off_after_the_exchange_leaves_both_monitors() {
        let env = Env::new("monitor-cut-off");
        let (was, new) = (image(8, true, "old"), image(8, true, "new"));
        let (vm, saved, place, _) = suspended(&env, GOES_ON, &was, &new);
        let beside = vm.dir.join(QEMU).join(SAVED_WITH);
        assert!(exchange(&vm, &saved.record).unwrap());
        assert!(std::fs::read(&place).unwrap() == new && std::fs::read(&beside).unwrap() == was);
        // Again: what is beside is still the one it was suspended with.
        assert!(exchange(&vm, &saved.record).unwrap());
        assert!(std::fs::read(&place).unwrap() == new && std::fs::read(&beside).unwrap() == was);
        let installed = env.root.join("installed/share/qemu/rootstock.bin");
        std::fs::write(installed, image(9, true, "newer")).unwrap();
        assert!(!exchange(&vm, &saved.record).unwrap());
        assert!(std::fs::read(&place).unwrap() == was && !beside.exists());
    }
}
