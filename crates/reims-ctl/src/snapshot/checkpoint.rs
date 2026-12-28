//! Snapshots of a VM that runs, with its memory, and the way back to one: `reims-ctl snapshot
//! take` of a running VM, `reims-ctl snapshot go-back`, and the MCP server's `checkpoint` and
//! `go_back`.
//!
//! A take suspends the VM ([`crate::suspend`]) and takes the snapshot of it as it is suspended,
//! while its QEMU stands still, and then lets that run on. A way back takes such a snapshot of
//! the present first, so nothing is written over that isn't kept, and only then puts the old one
//! back and starts it, on a QEMU of its own.
//!
//! **The VM comes back whatever fails.** Once it is suspended, each way out has it run: on the QEMU
//! that stands there, on another with what a failed take left, which is all of it, or with the
//! present's snapshot put back where the old one can't be put back or doesn't start.

use super::{Snapshot, find, list, new_name, restore, take, take_copy, take_suspended};
use crate::paths;
use crate::reims_util::size;
use crate::suspend;
use crate::vm::Vm;
use anyhow::{Context, Result, anyhow, bail};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

/// A VM as a checkpoint works it.
pub trait Guest {
    /// Whether it runs.
    fn runs(&self) -> bool;
    /// Refuses one that can never be suspended.
    fn refuse(&self) -> Result<()>;
    /// Refuses one that has a file its memory must fit which is none of `kept`, those a snapshot keeps.
    fn could_keep(&self, kept: &[PathBuf]) -> Result<()>;
    /// The bytes free where its state goes.
    fn free(&self) -> Result<u64>;
    /// Suspends it, or leaves it running.
    fn suspend(&mut self, progress: &mut dyn FnMut(&str)) -> Result<()>;
    /// Suspends it, or leaves it running, has `meanwhile` work on it, and lets it run on: whether
    /// it does. Where not, it is suspended.
    fn suspend_while(
        &mut self,
        progress: &mut dyn FnMut(&str),
        meanwhile: &mut suspend::Meanwhile<'_>,
    ) -> Result<bool>;
    /// Starts it, on its settings as they are then: one that is suspended goes on where it was.
    fn start(&mut self) -> Result<()>;
    /// Lets go of its snapshot `s` as it runs.
    fn let_go(&mut self, s: &Snapshot) -> Result<()>;
}

/// The refusal of a snapshot of the running `vm`, `why` it can't be taken as it runs.
fn shut_down_first(vm: &Vm, why: &anyhow::Error) -> anyhow::Error {
    let name = vm.name();
    anyhow!(
        "{name} is running: shut it down first (reims-ctl stop {name}), then take the snapshot. \
         It can't be taken as it runs: {why:#}"
    )
}

/// Refuses, before the running `vm` stands still, a snapshot of it that would not fit the disk,
/// `times` over, or whose disks a snapshot leaves out: the guest, back in its memory, would not
/// know what is on them. Gives the most that one takes.
fn ready(vm: &Vm, guest: &dyn Guest, times: u64) -> Result<u64> {
    guest.refuse().map_err(|e| shut_down_first(vm, &e))?;
    if let Some(o) = super::left_out(vm).first() {
        let why = anyhow!(
            "{} is not in snapshots, as it is {}",
            paths::tilde(&o.path),
            o.why
        );
        return Err(shut_down_first(vm, &why));
    }
    let kept = super::kept_of(vm, &super::parts(vm));
    (guest.could_keep(&kept)).map_err(|e| shut_down_first(vm, &e))?;
    super::refuse_cut_off(vm)?;
    super::others_off(vm, "take the snapshot")?;
    super::migrations(vm)?;
    let one = suspend::needs(vm) + take_copy(vm)?.map_or(0, |c| c.bytes);
    let free = guest.free()?;
    if one * times > free {
        let again = match times {
            1 => "",
            _ => ", and as much again when you go back to it",
        };
        bail!(
            "not enough space: a snapshot of {} as it runs takes up to {}{again}, and {} has {} \
             free",
            vm.name(),
            size(one),
            paths::tilde(&vm.dir),
            size(free)
        );
    }
    Ok(one)
}

/// Takes a snapshot named `name`, or the time now, of the running `vm` with its memory, and lets it
/// run on. `cancel` ends the take where it is, and the VM runs on.
pub fn take_running(
    vm: &Vm,
    name: Option<&str>,
    guest: &mut dyn Guest,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Snapshot> {
    // Room for the way back too, which keeps the present first.
    let one = ready(vm, guest, 2)?;
    let name = new_name(vm, name)?;
    let begins = format!(
        "taking a snapshot of it as it runs: it stands still until its memory is on the disk, and \
         the snapshot takes up to {}",
        size(one)
    );
    let mut taken = Err(anyhow!("the snapshot was not taken"));
    let runs = guest
        .suspend_while(
            &mut suspend::once_it_saves(begins, progress),
            &mut |progress| {
                taken = take_suspended(vm, &name, progress, cancel);
            },
        )
        .map_err(|e| shut_down_first(vm, &e))?;
    // What a Ctrl-C ended is over: the start is not to end with it.
    cancel.store(false, Ordering::SeqCst);
    let back = if runs { Ok(()) } else { guest.start() };
    match (taken, back) {
        (taken, Ok(())) => taken,
        (Ok(s), Err(e)) => bail!(
            "the snapshot {:?} is taken, but {} is not back yet: {e:#}",
            s.name,
            vm.name()
        ),
        (Err(no), Err(e)) => bail!("{no:#}, and {} is not back yet: {e:#}", vm.name()),
    }
}

/// Puts `vm` back as it was in its snapshot `name`, which keeps its memory, and starts it: it goes
/// on from there. What it is now is kept first, in a snapshot of its own, which the answer names.
/// Where that can't be, nothing is put back. Once the VM runs, those that earlier ways back kept of
/// their presents go, but for the one this went back to.
pub fn go_back(
    vm: &Vm,
    name: &str,
    guest: &mut dyn Guest,
    progress: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<String> {
    let s = find(vm, name).map_err(|e| match with_memory(vm) {
        Ok(those) if !those.is_empty() => {
            e.context(format!("those to go back to: {}", those.join(", ")))
        }
        _ => e,
    })?;
    if !s.memory {
        bail!(
            "the snapshot {name:?} was taken with {0} shut down, and keeps no memory to go back \
             to: shut {0} down, then reims-ctl snapshot restore {0} {name:?}",
            vm.name()
        );
    }
    if let Some(why) = super::unfit(vm, &s) {
        bail!("{} can't go back to {name:?}: {why}", vm.name());
    }
    let now = present_name(vm)?;
    let ran = guest.runs();
    let present = if ran {
        ready(vm, guest, 1)?;
        let begins = format!("keeping it as it is now first, as the snapshot {now:?}");
        guest.suspend(&mut suspend::once_it_saves(begins, progress))?;
        take_suspended(vm, &now, progress, cancel)
    } else if suspend::saved(vm) {
        take_suspended(vm, &now, progress, cancel)
    } else {
        take(vm, Some(&now), progress, cancel)
    };
    let present = match present {
        Ok(p) => p,
        Err(e) => {
            cancel.store(false, Ordering::SeqCst);
            if ran {
                guest
                    .start()
                    .with_context(|| format!("{e:#}, and it is not back yet"))?;
            }
            return Err(e.context(format!("{} did not go back to {name:?}", vm.name())));
        }
    };
    // Where that can't be said it stays, as one a person took.
    let _ = super::mark_by_go_back(vm, &present);
    let gone = suspend::discard(vm)
        .and_then(|_| restore(vm, name, progress, cancel))
        .and_then(|_| {
            cancel.store(false, Ordering::SeqCst);
            guest.start()
        });
    let Err(e) = gone else {
        return Ok(format!(
            "{} is back as it was at {}, in {name:?}. What it was until now is kept as the \
             snapshot {:?}, until you go back again{}",
            vm.name(),
            s.taken,
            present.name,
            earlier_gone(vm, &[&s.id, &present.id], guest)
        ));
    };
    cancel.store(false, Ordering::SeqCst);
    progress("that failed: putting it back as it was until now");
    let again = suspend::discard(vm)
        .and_then(|_| restore(vm, &present.name, progress, cancel))
        .and_then(|_| if ran { guest.start() } else { Ok(()) });
    match again {
        Ok(()) => bail!(
            "{} did not go back to {name:?}, and is as it was: {e:#}",
            vm.name()
        ),
        Err(a) => bail!(
            "{0} did not go back to {name:?}: {e:#}. It is not back as it was either: {a:#}. What \
             it was is kept as the snapshot {1:?}: reims-ctl snapshot restore {0} {1:?}, then \
             reims-ctl start {0}",
            vm.name(),
            present.name
        ),
    }
}

/// Lets go of what earlier ways back kept of the running `vm`, but for `stay`, and says so.
fn earlier_gone(vm: &Vm, stay: &[&str], guest: &mut dyn Guest) -> String {
    let all = list(vm).unwrap_or_default().into_iter();
    let earlier = all.filter(|s| s.by_go_back && !stay.contains(&&*s.id));
    let said = earlier.map(|s| {
        let held = super::held(vm, &s).describe();
        match guest.let_go(&s) {
            Ok(()) => format!(
                ". {:?}, which the last way back kept, is gone: {held}",
                s.name
            ),
            Err(e) => format!(
                ". {:?}, which the last way back kept, is not gone yet ({e:#}), and the next one \
                 ends that: {held}",
                s.name
            ),
        }
    });
    said.collect()
}

/// A name of its own for the snapshot of `vm` as it is, with the time.
fn present_name(vm: &Vm) -> Result<String> {
    let now = crate::os::now_stamp("before going back %Y-%m-%d %H:%M:%S");
    let had = list(vm)?;
    let names = (1..).map(|n| match n {
        1 => now.clone(),
        n => format!("{now} ({n})"),
    });
    let mut free = names.filter(|name| had.iter().all(|s| s.name != *name));
    free.next().context("no name is free")
}

/// `vm`'s snapshots to go back to, the newest first: each one's name, when it was taken, its space,
/// and why it can't be gone back to where that is known.
pub fn listed(vm: &Vm) -> Result<Vec<String>> {
    let to_go_back_to = list(vm)?.into_iter().rev().filter(|s| s.memory);
    let line = |s: Snapshot| {
        let mut line = format!(
            "{}: taken {}, {}",
            s.name,
            s.taken,
            super::held(vm, &s).describe()
        );
        if let Some(why) = super::unfit(vm, &s) {
            line.push_str(&format!(". It can't be gone back to: {why}"));
        }
        line
    };
    Ok(to_go_back_to.map(line).collect())
}

/// The names of `vm`'s snapshots that keep its memory.
fn with_memory(vm: &Vm) -> Result<Vec<String>> {
    let named = list(vm)?.into_iter().filter(|s| s.memory);
    Ok(named.map(|s| format!("{:?}", s.name)).collect())
}

#[cfg(test)]
mod tests;
