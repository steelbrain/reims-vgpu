//! Giving a VM another name (`reims-ctl rename OLD NEW`): its settings (`vm.toml`) and the
//! registry (`vms.toml`) take the new name while the VM stays in the same folder.
//!
//! The folder is not moved: other VMs may use files in it in place, and settings may name its
//! absolute path.
//!
//! `vm.toml` is written first and `vms.toml` last, within one change of the list. If saving the
//! list fails, `vm.toml` is put back to its former name. A kill between the two writes leaves the
//! list with the old name and `vm.toml` with the new: running the same rename again finds the
//! entry by its old name and finishes it.

use crate::vm::{Registry, Vm, check_name};
use crate::{paths, runtime, snapshot};
use anyhow::{Result, bail};

/// Gives the stopped VM `name` the new name `new`, keeping its folder where it is, and returns
/// what happened.
pub fn rename(name: &str, new: &str) -> Result<String> {
    check_name(new)?;
    if new == name {
        bail!("{name} already has that name");
    }
    let mut vm = Registry::load()?.open(name)?;
    let _held = crate::hold::of_dir(name, &vm.dir, "renaming it")?;
    // Another command may have saved the VM before this held it.
    vm = Vm::load(&vm.dir)?;
    snapshot::refuse_cut_off(&vm)?;
    crate::suspend::refuse_saved(&vm, "its name can't change")?;
    if let Some(p) = runtime::pid(&vm) {
        bail!(
            "{name} is running (pid {p}): shut it down first (reims-ctl stop {name}), then \
             rename it"
        );
    }
    let former = vm.config.name.clone();
    let dir = vm.dir.clone();
    let mut notes = String::new();
    let mut saved = false;
    let changed = Registry::change(&mut |n| notes += &format!("\nnote: {n}"), |reg| {
        if reg.find(name).is_none_or(|e| e.dir != dir) {
            bail!("the list of VMs changed meanwhile: try again");
        }
        reg.remove(name);
        reg.add(new, &dir)?;
        vm.config.name = new.to_string();
        vm.save()?;
        saved = true;
        Ok(())
    });
    if let Err(e) = changed {
        if saved {
            vm.config.name = former;
            if let Err(kept) = vm.save() {
                return Err(e.context(format!(
                    "{name}'s own settings have the name {new} already, and could not be put back \
                     ({kept:#}): run the same rename again to finish it"
                )));
            }
        }
        return Err(e);
    }
    let shown = paths::tilde(&dir);
    let taken = if dir == crate::create::default_dir(name) {
        format!(", so a new VM named {name} needs a --dir of its own")
    } else {
        String::new()
    };
    Ok(format!(
        "{name} is now {new}. Its folder stays {shown}{taken}. What was made for {name} doesn't \
         find it any more: make a desktop shortcut or a script again, and put {new} in the \
         settings of an AI client that uses it. If another VM is ever named {name}, an old shortcut \
         starts that one{notes}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::tests::x86_vm;
    use crate::testenv::Env;
    use crate::vm::CONFIG_FILE;
    use reims_restore::sys::steps::Turns;
    use std::sync::atomic::AtomicBool;

    /// A renamed VM keeps its folder and every other setting, and going back to a snapshot taken
    /// before keeps its new name.
    #[test]
    fn a_renamed_vm_keeps_its_folder_and_settings() {
        let env = Env::new("rename-keeps");
        let vm = x86_vm(&env, None);
        let go = AtomicBool::new(false);
        snapshot::take(&vm, Some("before"), &mut |_| {}, &go).unwrap();
        let said = rename("t", "work").unwrap();
        let start = format!("t is now work. Its folder stays {}", paths::tilde(&vm.dir));
        assert!(said.starts_with(&start), "{said}");
        let old = "If another VM is ever named t, an old shortcut starts that one";
        assert!(said.ends_with(old), "{said}");
        let reg = Registry::load().unwrap();
        assert!(reg.find("t").is_none());
        let renamed = reg.open("work").unwrap();
        assert_eq!(renamed.dir, vm.dir);
        let mut expected = vm.config.clone();
        expected.name = "work".into();
        assert_eq!(renamed.config, expected);
        // By the VM as an interface read it before the rename.
        snapshot::restore(&vm, "before", &mut |_| {}, &go).unwrap();
        assert_eq!(Vm::load(&vm.dir).unwrap().config, expected);
    }

    /// A rename cut off after writing `vm.toml` and before saving the list is finished by running
    /// the same rename again.
    #[test]
    fn a_rename_cut_off_is_finished_by_the_same_command() {
        let env = Env::new("rename-cut-off");
        let mut vm = x86_vm(&env, None);
        vm.config.name = "work".into();
        vm.save().unwrap();
        assert!(Registry::load().unwrap().find("t").is_some());
        assert_eq!(Vm::load(&vm.dir).unwrap().name(), "work");
        // Until then no guard takes the VM for another one on its own files.
        let mine = |_: &std::path::Path| true;
        crate::suspend::suspended_on(&vm.dir, &[vm.disk()]);
        assert!(runtime::other_suspended(&vm, "w", mine).unwrap().is_none());
        crate::suspend::discard(&vm).unwrap();
        assert!(
            runtime::other_using(Some(&vm.dir), "w", |_| true)
                .unwrap()
                .is_none()
        );
        rename("t", "work").unwrap();
        let reg = Registry::load().unwrap();
        assert!(reg.find("t").is_none());
        let renamed = reg.open("work").unwrap();
        assert_eq!(renamed.dir, vm.dir);
        assert_eq!(renamed.name(), "work");
    }

    /// A taken name, an invalid one, the VM's own name, a missing VM, a running VM and a
    /// suspended one are refused, leaving `vm.toml` and `vms.toml` byte for byte as they were.
    #[test]
    fn what_can_t_be_renamed_stays_as_it_is() {
        let env = Env::new("rename-refused");
        let vm = x86_vm(&env, None);
        let other_dir = env.root.join("vms").join("other");
        std::fs::create_dir_all(&other_dir).unwrap();
        Registry::change(&mut |_| {}, |reg| reg.add("other", &other_dir)).unwrap();
        let vm_file = vm.dir.join(CONFIG_FILE);
        let reg_file = paths::registry_file();
        let vm_before = std::fs::read(&vm_file).unwrap();
        let reg_before = std::fs::read(&reg_file).unwrap();
        let refused = |old: &str, new: &str, why: &str| {
            let e = format!("{:#}", rename(old, new).unwrap_err());
            assert!(e.contains(why), "{old} -> {new}: {e}");
            assert_eq!(
                std::fs::read(&vm_file).unwrap(),
                vm_before,
                "{old} -> {new}"
            );
            assert_eq!(
                std::fs::read(&reg_file).unwrap(),
                reg_before,
                "{old} -> {new}"
            );
        };
        refused("t", "other", "already exists");
        refused("t", "a b", "a VM's name is");
        refused("t", "t", "t already has that name");
        refused("missing", "work", "no VM named missing");
        let mut qemu = runtime::test_qemu(&vm.pidfile(), 60);
        let running = rename("t", "work");
        let _ = qemu.kill();
        let _ = qemu.wait();
        let e = format!("{:#}", running.unwrap_err());
        assert!(e.starts_with("t is running (pid "), "{e}");
        assert!(e.ends_with("reims-ctl stop t), then rename it"), "{e}");
        assert_eq!(std::fs::read(&vm_file).unwrap(), vm_before);
        assert_eq!(std::fs::read(&reg_file).unwrap(), reg_before);
        let _ = std::fs::remove_file(vm.pidfile());
        crate::suspend::suspended_on(&vm.dir, &[]);
        refused("t", "work", "t is suspended, and its name can't change");
    }

    /// The guards over a VM's files take no list entry of its own directory for another VM, one that
    /// names it through a link or, on Windows, in another case among them.
    #[test]
    fn no_guard_takes_another_path_to_the_vm_for_another_vm() {
        let env = Env::new("rename-same-dir");
        let vm = x86_vm(&env, None);
        #[cfg(unix)]
        let again = {
            let link = env.root.join("link");
            std::os::unix::fs::symlink(&vm.dir, &link).unwrap();
            link
        };
        #[cfg(windows)]
        let again = std::path::PathBuf::from(vm.dir.to_str().unwrap().to_uppercase());
        assert_ne!(again, vm.dir);
        Registry::change(&mut |_| {}, |reg| reg.add("again", &again)).unwrap();
        let another =
            |except: Option<&std::path::Path>| runtime::other_using(except, "w", |_| true).unwrap();
        assert!(another(None).is_some());
        assert_eq!(another(Some(&vm.dir)), None);
        assert_eq!(another(Some(&again)), None);
        crate::suspend::suspended_on(&vm.dir, &[vm.disk()]);
        let other = runtime::other_suspended(&vm, "w", |_| true).unwrap();
        assert!(other.is_none());
    }

    /// Whichever step of a rename is refused, as on a full disk, it is made whole or leaves both
    /// files byte for byte as they were. One cut off at any step, as by a kill, is finished by the
    /// same command where it isn't made: no VM is lost, or on the list twice.
    #[test]
    fn a_rename_refused_or_cut_off_at_any_step_is_whole_or_can_be_run_again() {
        for cut in [false, true] {
            let env = std::cell::RefCell::new(None);
            let files = || {
                let read = |f: &std::path::Path| std::fs::read_to_string(f).unwrap();
                let env = env.borrow();
                let env: &Env = env.as_ref().unwrap();
                let vm = env.root.join("vms").join("t").join(CONFIG_FILE);
                (read(&vm), read(&paths::registry_file()))
            };
            let turns = Turns {
                cut,
                fails: None,
                nth: 0,
                of: 1,
            };
            let steps = turns.take(
                |turn| {
                    drop(env.take());
                    let made = Env::new("rename-steps");
                    x86_vm(&made, None);
                    env.replace(Some(made));
                    let before = files();
                    (before, turn.run(|| rename("t", "work")))
                },
                |(before, answer), step| {
                    let at = format!("{step}: {answer:?}");
                    if answer.is_err() && !cut {
                        assert_eq!(files(), before, "{at}");
                        return;
                    }
                    if answer.is_err() && Registry::load().unwrap().find("work").is_none() {
                        rename("t", "work").unwrap_or_else(|e| panic!("{at}: {e:#}"));
                    }
                    let reg = Registry::load().unwrap();
                    assert_eq!(reg.vms.len(), 1, "{at}");
                    assert_eq!(reg.open("work").unwrap().name(), "work", "{at}");
                },
            );
            // The list's save is among them, after the settings'.
            assert!(steps.iter().any(|s| s.contains(".vms.toml.")), "{steps:?}");
        }
    }
}
