//! Files of a running VM handed to this computer: `reims-ctl receive` and the MCP server's
//! `receive_files`.
//!
//! The VM gets an empty USB disk, which macOS mounts as it does any, at `/Volumes/OUTBOX`. What is
//! wanted is copied to it in macOS and the disk ejected there, and only then is it read, by QEMU's
//! word of the ejection and the file system's own that all of it was written. So nothing in the
//! guest takes part but macOS, and nothing comes out that wasn't put there.
//!
//! What it holds is a guest's, which may be set on doing harm: [`fat`] reads it as such, and here
//! files and folders alone are made of it, new ones in the one folder its user named, never over
//! or through what is there.

use crate::disc::{Drive, has_disc};
use crate::qmp::Qmp;
use crate::vm::Vm;
use anyhow::{Context, Result, bail};
use fat::{Disk, Found};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub(crate) mod fat;

/// The disk's name, and its folder in macOS's `/Volumes`.
const NAME: &str = "OUTBOX";
const DRIVE: Drive = Drive {
    usb: "outbox-usb",
    drive: "outbox",
    medium: "outbox-disk",
    kind: "scsi-hd",
};
/// The disk's image, in a directory of its own in the VM's.
const IMAGE: &str = "outbox/disk.img";

/// Makes an empty disk's image at `path`, in a directory that is its user's alone.
fn make(path: &Path) -> Result<()> {
    let dir = path.parent().unwrap_or(path);
    let _ = std::fs::remove_dir_all(dir);
    let free = reims_restore::pipeline::free_space(dir.parent().unwrap_or(dir))?;
    if free < fat::LONG + (1 << 30) {
        bail!(
            "not enough space for the disk: it takes up to {}, and {} has {} free",
            crate::reims_util::size(fat::LONG),
            crate::paths::tilde(dir),
            crate::reims_util::size(free)
        );
    }
    let now = std::time::SystemTime::now().duration_since(UNIX_EPOCH);
    let id = now.unwrap_or_default().as_secs() as u32;
    crate::os::create_private_dir(dir)?;
    fat::format(&mut File::create(path)?, NAME, id)?;
    Ok(())
}

/// Saves what `found` lists of `disk` in the folder `to`, all of it or nothing, and gives the
/// names of what is directly in it. Refused where one of them is there.
fn save(
    disk: &mut Disk<File>,
    found: &Found,
    to: &Path,
    cut: &dyn Fn() -> bool,
) -> Result<Vec<String>> {
    let tops = (found.items.iter()).filter(|i| i.path.components().count() == 1);
    let tops: Vec<_> = tops.map(|i| i.path.display().to_string()).collect();
    let shown = crate::paths::tilde(to);
    if let Some(there) = tops.iter().find(|t| to.join(t).symlink_metadata().is_ok()) {
        bail!("{shown} has {there:?} already, which is left as it is: name another folder");
    }
    let need = found.items.iter().filter_map(|i| i.file.as_ref());
    let need = need.map(|f| u64::from(f.1)).sum::<u64>();
    let free = reims_restore::pipeline::free_space(to)?;
    if need + (1 << 20) > free {
        let (need, free) = (crate::reims_util::size(need), crate::reims_util::size(free));
        bail!("not enough space to save them: they take {need}, and {shown} has {free} free");
    }
    let mut made: Vec<PathBuf> = Vec::new();
    let mut all = || {
        for i in &found.items {
            let path = to.join(&i.path);
            let failed = || format!("write {}", crate::paths::tilde(&path));
            // Neither follows a link at `path` or takes what is there.
            let file = match &i.file {
                None => std::fs::create_dir(&path).map(|()| None),
                Some(f) => File::create_new(&path).map(|to| Some((to, f))),
            };
            let file = file.with_context(failed)?;
            if i.path.components().count() == 1 {
                made.push(path.clone());
            }
            if let Some((mut to, (at, bytes))) = file {
                disk.copy(at, *bytes, &mut to, cut).with_context(failed)?;
            }
        }
        Ok(())
    };
    let done: Result<()> = all();
    if done.is_err() {
        for p in made {
            let _ = std::fs::remove_file(&p).or_else(|_| std::fs::remove_dir_all(&p));
        }
    }
    done.map(|()| tops)
}

/// The first twenty of `names` as a list, quoted: they are a guest's words.
fn listed(names: &[String]) -> String {
    let some: Vec<_> = names.iter().take(20).map(|n| format!("{n:?}")).collect();
    match names.len().saturating_sub(20) {
        0 => some.join(", "),
        n => format!("{} and {n} more", some.join(", ")),
    }
}

/// Gives the running `vm` an empty disk, or saves in the folder `to` what macOS put on the one it
/// had and ejected, and says which, and what is next.
pub fn receive(vm: &Vm, to: &Path, cut: &dyn Fn() -> bool) -> Result<String> {
    let name = vm.name();
    let shown = crate::paths::tilde(to);
    if !std::fs::metadata(to)
        .with_context(|| format!("read {shown}"))?
        .is_dir()
    {
        bail!("{shown} is not a folder");
    }
    let image = vm.dir.join(IMAGE);
    let mut q = Qmp::connect(&vm.qmp_socket(), crate::qmp::ANSWER)?;
    if DRIVE.of(&mut q)?.is_some_and(|d| has_disc(&d)) {
        bail!(
            "{name} still has the disk {NAME}: copy what you want to it in macOS, eject it there, \
             then receive again"
        );
    }
    let insert = |q: &mut Qmp| DRIVE.insert(q, vm, &image);
    let next = format!(
        "copy to it in macOS, eject it there (Command-E with it selected in Finder), then \
             receive again to save it in {shown}"
    );
    if !image.is_file() {
        make(&image).with_context(|| format!("write {}", crate::paths::tilde(&image)))?;
        insert(&mut q)?;
        return Ok(format!(
            "{name} has an empty disk now, for up to 4 GB: in a few seconds macOS shows {NAME}, in \
             Finder and at /Volumes/{NAME}. Nothing is saved yet: {next}"
        ));
    }
    // QEMU closes the image before it is read.
    DRIVE.empty(&mut q)?;
    drop(q);
    let again = || insert(&mut Qmp::connect(&vm.qmp_socket(), crate::qmp::ANSWER)?);
    let gone = || std::fs::remove_dir_all(vm.dir.join(IMAGE).parent().unwrap_or(&vm.dir));
    let read = Disk::open(File::open(&image)?).and_then(|d| match d {
        Some(mut d) => d.list(cfg!(windows), cut).map(|found| Some((d, found))),
        None => Ok(None),
    });
    let (mut disk, found) = match read {
        Ok(Some(read)) => read,
        Ok(None) => {
            again()?;
            bail!("macOS had not finished with the disk {NAME}, and has it again: {next}");
        }
        Err(e) if cut() => return Err(e),
        Err(e) => {
            let _ = gone();
            return Err(e.context(format!(
                "nothing of the disk {NAME} was saved, and it is gone: receive again for a new one"
            )));
        }
    };
    let tops = save(&mut disk, &found, to, cut)?;
    drop(disk);
    let mut said = match tops.is_empty() {
        true => format!("nothing on the disk {NAME} to save"),
        false => format!(
            "saved in {shown}: {}. They come from the VM: open none that you don't trust",
            listed(&tops)
        ),
    };
    if found.links > 0 {
        said += &format!(
            ". Links are left out ({}): the disk holds none",
            found.links
        );
    }
    if tops.is_empty() || !found.left.is_empty() {
        if !found.left.is_empty() {
            said += &format!(
                ". Left out, as no file here can have the name: {}",
                listed(&found.left)
            );
        }
        again()?;
        return Ok(format!(
            "{said}. {name} has the disk again: eject it when done, or change it there, eject it, \
             and receive again into another folder"
        ));
    }
    let _ = gone();
    Ok(said)
}

/// Takes the drive out of the VM of `q`, named `name`, for a suspend, which keeps nothing of this
/// computer's. Refused while the disk is in it.
pub fn take_out(q: &mut Qmp, name: &str) -> Result<()> {
    if !DRIVE.take_out(q)? {
        bail!("{name} has the disk {NAME} in, for files of the VM's: eject it in macOS first");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
