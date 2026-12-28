//! Growing a VM's disk (`reims-ctl resize`): `qemu-img resize` gives the image its new size, and
//! macOS, once it is told to ([`IN_MACOS`]), the space to its APFS container. It never shrinks one:
//! macOS would first have to let go of the end of the disk, and what is cut off there is lost.
//!
//! A grown disk has its GPT's backup header where the old end was. macOS 26.7.2 showed the disk at
//! its new size, with the rest as free space, but `diskutil apfs resizeContainer` changed nothing
//! before `diskutil repairDisk` had fitted the partition map to the disk: it ended with "Finished
//! APFS operation" and exit code 0, the partition as large as before. After the repair, the same
//! command grew the running system's container over all of the space, and needed neither `sudo` nor
//! Recovery (measured on a disk grown from 128 to 200 GiB, NVMe, with Recovery a volume inside the
//! container).
//!
//! Only an x86-64 VM's disk grows. Whether macOS could use the space on an arm64 VM's, which its
//! restore lays out, has not been tried.
//!
//! The VM's snapshots stay: each keeps the disk's size as it was, which going back to it brings
//! back. QEMU refuses to resize an image of version 2 that has any (block/qcow2.c,
//! `qcow2_co_truncate`).

use crate::host::Profile;
use crate::vm::{ImageFormat, Vm, format_mib, qcow2_version};
use crate::{create, install, paths, snapshot};
use anyhow::{Context, Result, bail};
use std::process::Command;

/// What a person runs in the guest for macOS to use the space its disk grew by. They find the disk
/// by themselves: macOS numbers its disks anew at each start, and the VM's own was `disk0` in two
/// starts of one VM and `disk1`, after OpenCore's, in the third (measured, macOS 26.7.2). No line
/// has a comment, which zsh takes for arguments where a person types or pastes it; and `repairDisk`
/// asks whether to go on, and would take a line pasted after it for the answer.
pub const IN_MACOS: &str = "\
\x20 D=$(diskutil info / | awk '/Physical Store/ {print $NF}'); echo $D
  diskutil repairDisk ${D%s*}
  diskutil apfs resizeContainer $D 0
The first finds the partition macOS is on, such as disk0s2; the number can change at each start. The \
second fits the partition map to the larger disk. It warns that it might erase a small partition \
the VM doesn't start from: answer y. The third then gives macOS the space. Without the second it \
changes nothing, though it says it finished.";

/// Grows the disk of `vm`, which is shut down, to `size_mib` MiB, and says what is left to do in
/// macOS.
pub fn resize(vm: &Vm, size_mib: u64) -> Result<String> {
    let name = vm.name();
    if vm.config.profile != Profile::Q35X86_64 {
        bail!("{name}: only an x86-64 VM's disk can be resized");
    }
    let _held = crate::hold::with_disk(vm, "resizing its disk")?;
    snapshot::refuse_waiting(vm)?;
    snapshot::stopped(vm, "resize its disk")?;
    let disk = vm.disk();
    if snapshot::own(vm, &vm.config.disk).is_none() {
        bail!(
            "{name}'s disk is used in place, at {}, and reims-ctl resizes only a disk in the VM's \
             own directory",
            paths::tilde(&disk)
        );
    }
    let format = vm.config.disk_format;
    let now = format.guest_bytes(&disk)?;
    let (size, from, to) = (
        size_mib << 20,
        format_mib(now.div_ceil(1 << 20)),
        format_mib(size_mib),
    );
    if size == now {
        bail!("{name}'s disk is already {to}");
    }
    if size < now {
        bail!("{name}'s disk is {from}, and it only grows: {to} would cut off its end");
    }
    if format == ImageFormat::Qcow2
        && qcow2_version(&disk) == Some(2)
        && !snapshot::tags(&disk)?.is_empty()
    {
        bail!(
            "{name}'s disk is an old qcow2 image (version 2), which QEMU can't resize while it holds \
             snapshots: delete them first (reims-ctl snapshot list {name} lists reims-ctl's, and \
             qemu-img snapshot -l {} all of them)",
            paths::tilde(&disk)
        );
    }
    // Where the disk is a link, the file system that holds what it links to.
    let real = paths::real(&disk);
    create::check_fits(
        real.parent().unwrap_or(&vm.dir),
        size,
        &format!("the VM's disk would grow to {to}"),
        "its disk can't grow there",
    )?;
    let img = install::qemu_img(vm.config.profile)?;
    #[expect(
        clippy::disallowed_methods,
        reason = "ended early, it leaves half a change"
    )]
    let out = Command::new(&img)
        .args(["resize", "-q", "-f", format.as_str()])
        .arg(&disk)
        .arg(size.to_string())
        .output()
        .with_context(|| format!("run {}", img.display()))?;
    if !out.status.success() {
        bail!(
            "qemu-img could not resize {}: {}",
            paths::tilde(&disk),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(format!(
        "{name}: its disk grew from {from} to {to}. For macOS to use the space, start the VM and \
         run these in one window of its Terminal, one at a time:\n{IN_MACOS}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::tests::x86_vm;
    use crate::testenv::{Env, qemu_img_for, run_qemu_img};
    use std::ffi::OsStr;
    use std::sync::atomic::AtomicBool;

    /// The bytes the guest's disk of `vm` holds.
    fn bytes(vm: &Vm) -> u64 {
        vm.config.disk_format.guest_bytes(&vm.disk()).unwrap()
    }

    /// A qcow2 or raw disk grows, and a snapshot from before has the disk at its old size.
    #[test]
    fn a_disk_grows_and_a_snapshot_keeps_its_old_size() {
        let env = Env::new("resize-grows");
        let Some(img) = qemu_img_for(&env, "a_disk_grows") else {
            return;
        };
        for format in [ImageFormat::Qcow2, ImageFormat::Raw] {
            let vm = x86_vm(&env, (format == ImageFormat::Qcow2).then_some(&*img));
            assert_eq!(bytes(&vm), 4 << 20);
            let go = AtomicBool::new(false);
            snapshot::take(&vm, Some("before"), &mut |_| {}, &go).unwrap();
            let said = resize(&vm, 8).unwrap();
            assert!(said.contains("from 4 MB to 8 MB"), "{said}");
            assert!(said.contains(IN_MACOS), "{said}");
            assert_eq!(bytes(&vm), 8 << 20);
            snapshot::restore(&vm, "before", &mut |_| {}, &go).unwrap();
            assert_eq!(bytes(&vm), 4 << 20);
            std::fs::remove_dir_all(&vm.dir).unwrap();
        }
    }

    /// The commands for macOS name the disk macOS is on, whichever number it has at this start.
    #[cfg(unix)]
    #[test]
    fn the_commands_for_macos_find_its_disk() {
        let commands: Vec<&str> = (IN_MACOS.lines()).filter(|l| l.starts_with("  ")).collect();
        assert_eq!(commands.len(), 3);
        // The lines of macOS 26.7.2's `diskutil info /` that say where it is.
        let diskutil = "diskutil() {\n  case $1 in\n    info) printf '%s\\n' \
                        '   Part of Whole:             disk2' \
                        '   APFS Container:            disk2' \
                        '   APFS Physical Store:       disk1s2' ;;\n    \
                        *) echo \"ran $*\" ;;\n  esac\n}\n";
        let out = Command::new("sh")
            .args(["-c", &format!("{diskutil}{}", commands.join("\n"))])
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "disk1s2\nran repairDisk disk1\nran apfs resizeContainer disk1s2 0\n",
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// A version 2 qcow2 image is refused while it holds a snapshot, saying what to delete, and
    /// grows once it holds none.
    #[test]
    fn an_old_image_grows_once_its_snapshots_are_deleted() {
        let env = Env::new("resize-old-image");
        let Some(img) = qemu_img_for(&env, "an_old_image_grows") else {
            return;
        };
        let vm = x86_vm(&env, Some(&*img));
        let disk = vm.disk();
        let qemu_img = |args: &[&str]| {
            let args = args.iter().map(OsStr::new);
            let args: Vec<&OsStr> = args.chain([disk.as_os_str()]).collect();
            run_qemu_img(&img, &args);
        };
        qemu_img(&["amend", "-q", "-f", "qcow2", "-o", "compat=0.10"]);
        qemu_img(&["snapshot", "-c", "theirs"]);
        let e = format!("{:#}", resize(&vm, 8).unwrap_err());
        assert!(e.contains("version 2"), "{e}");
        assert!(e.contains("snapshot list t"), "{e}");
        assert_eq!(bytes(&vm), 4 << 20);
        qemu_img(&["snapshot", "-d", "theirs"]);
        resize(&vm, 8).unwrap();
        assert_eq!(bytes(&vm), 8 << 20);
    }

    /// A size that is no larger is refused, as are an arm64 VM's disk, one used in place, and any
    /// while the VM runs, is suspended or is held; the disk stays as it is.
    #[test]
    fn what_can_t_grow_is_refused_and_stays_as_it_is() {
        let env = Env::new("resize-refused");
        let mut vm = x86_vm(&env, None);
        let before = std::fs::read(vm.disk()).unwrap();
        let refused = |vm: &Vm, mib: u64, why: &str| {
            let e = format!("{:#}", resize(vm, mib).unwrap_err());
            assert!(e.contains(why), "{e}");
        };
        refused(&vm, 2, "only grows");
        refused(&vm, 4, "already 4 MB");
        let odd = std::fs::File::options()
            .write(true)
            .open(vm.disk())
            .unwrap();
        reims_restore::sys::set_len(&odd, (4 << 20) + 512).unwrap();
        refused(&vm, 4, "is 5 MB, and it only grows: 4 MB would");
        reims_restore::sys::set_len(&odd, 4 << 20).unwrap();
        {
            let _other = crate::hold::tests::by_another(&vm, "starting it");
            refused(&vm, 8, "is busy");
        }
        let mut qemu = crate::runtime::test_qemu(&vm.pidfile());
        let running = resize(&vm, 8);
        let _ = qemu.kill();
        let _ = qemu.wait();
        let e = format!("{:#}", running.unwrap_err());
        assert!(e.starts_with("t is running"), "{e}");
        let _ = std::fs::remove_file(vm.pidfile());
        vm.config.profile = Profile::VmappleArm64;
        refused(&vm, 8, "only an x86-64 VM's disk");
        vm.config.profile = Profile::Q35X86_64;
        let disk = vm.disk();
        vm.config.disk = env.root.join("elsewhere.img");
        std::fs::copy(&disk, &vm.config.disk).unwrap();
        refused(&vm, 8, "used in place");
        assert_eq!(std::fs::read(&vm.config.disk).unwrap(), before);
        vm.config.disk = "disk.img".into();
        crate::suspend::suspended_on(&vm.dir, &[]);
        refused(&vm, 8, "t is suspended");
        assert_eq!(std::fs::read(&disk).unwrap(), before);
    }
}
