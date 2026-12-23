//! On Linux, what keeps the computer from turning off under a running macOS: a process beside each
//! VM's QEMU that holds one of logind's locks on a shutdown while the guest runs
//! (`systemd-inhibit --what=shutdown --mode=block`). A shutdown ends QEMU by a signal, which the
//! guest sees as its power being cut.
//!
//! A start runs the process, reims-ctl's own `__shutdown-lock` ([`beside`]), once QEMU answers. It
//! ends with QEMU, and the lock with it, so nothing that ends the VM waits for it: a stop, a
//! suspend, an update. A paused VM holds no lock ([`crate::runtime::paused`]). A lock is an
//! offer: with no `systemd-inhibit`, or where logind refuses it, the VM runs on without one, and
//! QEMU's log says so in one line.
//!
//! **Who gets it and what it stops** (systemd's source, 252 to 260: `src/login/logind-dbus.c`,
//! `org.freedesktop.login1.policy`): polkit gives the lock without a password to a user at the
//! computer, and not to one whose only sessions are remote. Up to systemd 256 a block lock does
//! not stop a shutdown its own user asks for, so there it changes nothing; from 257 it stops
//! everyone's, root's too, until they ask again to go on without it (`systemctl poweroff -i`).
//! Reims OS follows Arch Linux, whose systemd is past 257.
//!
//! **Which desktops** ([`locks_on`]): one that asks logind before it closes anything, as sway's
//! and any other compositor's own menu does with `systemctl poweroff`, keeps its session where
//! logind refuses. Plasma up to 6.8 closes the session first (plasma-workspace,
//! `startkde/plasma-shutdown/shutdown.cpp`, `logoutComplete`), so a refusal leaves the computer on
//! at its login; there a VM's window holds the session itself, as Plasma asks every window to
//! close and the window asks the person. GNOME asks logind first and says nothing of a refusal
//! (gnome-session, `gsm-systemd.c`, `reboot_or_poweroff_done`). What the others do was not read.
//! So the desktops with a session manager of their own get no lock.

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

/// How often the process looks whether QEMU paused the VM. QEMU's end it sees at once.
const LOOK: Duration = Duration::from_secs(10);

/// The desktops, as `XDG_CURRENT_DESKTOP` names them, whose session manager shuts the computer
/// down itself, and which get no lock (the module doc).
const OWN_SHUTDOWN: [&str; 15] = [
    "GNOME",
    "KDE",
    "XFCE",
    "X-Cinnamon",
    "Cinnamon",
    "MATE",
    "LXQt",
    "LXDE",
    "Budgie",
    "COSMIC",
    "Pantheon",
    "Unity",
    "Deepin",
    "DDE",
    "UKUI",
];

/// Whether a VM started in the desktop `current`, an `XDG_CURRENT_DESKTOP` (names between
/// colons), holds a lock: in all but [`OWN_SHUTDOWN`], and where there is no desktop.
fn locks_on(current: &str) -> bool {
    !current
        .split(':')
        .any(|d| OWN_SHUTDOWN.iter().any(|o| o.eq_ignore_ascii_case(d)))
}

/// What the lock says of itself, which systemctl and a desktop show the person as they turn the
/// computer off.
fn why(name: &str) -> String {
    format!("macOS is running in {name}. Shut macOS down first.")
}

/// The program that holds a lock for `name` until its input ends.
fn inhibit(name: &str) -> Command {
    let mut cmd = Command::new("systemd-inhibit");
    cmd.args(["--what=shutdown", "--mode=block", "--who=reims-ctl"])
        .arg(format!("--why={}", why(name)))
        .arg("cat");
    cmd
}

/// A lock, held by a program of [`inhibit`]'s until this drops: its input ends then, also where
/// this process is killed.
struct Lock(Child);

impl Lock {
    /// `cmd` run with an input that stays open.
    fn take(mut cmd: Command) -> std::io::Result<Lock> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map(Lock)
    }

    /// Where the program has ended by itself, which it does where it did not get the lock, what
    /// it said.
    fn lost(&mut self) -> Option<String> {
        let status = self.0.try_wait().ok().flatten()?;
        let mut said = String::new();
        if let Some(mut err) = self.0.stderr.take() {
            let _ = err.read_to_string(&mut said);
        }
        let said = said.split_whitespace().collect::<Vec<_>>().join(" ");
        Some(if said.is_empty() {
            format!("systemd-inhibit ended ({status})")
        } else {
            said
        })
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.wait();
    }
}

/// Holds a lock of `inhibit`'s, a new one each time, while the guest runs, until the VM ended.
/// `ended` waits for that as long as it is told, and says whether it came. `stands_still` says
/// whether the guest is paused, None where QEMU did not say, which changes nothing. `say` gets one
/// line where no lock was had, and none is tried again.
fn hold(
    name: &str,
    inhibit: &dyn Fn() -> Command,
    ended: &mut dyn FnMut(Duration) -> bool,
    stands_still: &mut dyn FnMut() -> Option<bool>,
    say: &mut dyn FnMut(&str),
) {
    let mut lock: Option<Lock> = None;
    loop {
        let mut refused = lock.as_mut().and_then(Lock::lost);
        match stands_still() {
            Some(true) => lock = None,
            Some(false) if lock.is_none() => match Lock::take(inhibit()) {
                Ok(l) => lock = Some(l),
                Err(e) => refused = Some(format!("systemd-inhibit: {e}")),
            },
            _ => {}
        }
        if let Some(why) = refused {
            say(&format!(
                "reims-ctl: turning this computer off does not wait for macOS in {name}: {why}"
            ));
            return;
        }
        if ended(LOOK) {
            return;
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::runtime::{self, Launch, UserManager};
    use crate::vm::Vm;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    /// The desktop a command of reims-ctl's belongs to: this process's `XDG_CURRENT_DESKTOP`, or
    /// the one the user's systemd manager has, as a command over SSH beside a desktop has none.
    pub fn desktop() -> String {
        if let Ok(d) = std::env::var("XDG_CURRENT_DESKTOP")
            && !d.is_empty()
        {
            return d;
        }
        Command::new("systemctl")
            .args(["--user", "show-environment"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .find_map(|l| l.strip_prefix("XDG_CURRENT_DESKTOP=").map(str::to_owned))
            })
            .unwrap_or_default()
    }

    /// Runs the process that holds `vm`'s lock beside its QEMU, `pid`, which runs as `launch`
    /// says: in a scope of its own where QEMU has one, so that the end of the terminal or service
    /// that started the VM leaves both. Nothing here keeps the VM from running: where the process
    /// does not run, QEMU's log says so.
    pub fn beside(vm: &Vm, pid: i32, launch: &Launch, manager: UserManager) {
        // The tests' reims-ctl is the test program, which has no such command.
        if cfg!(test) || !locks_on(&desktop()) {
            return;
        }
        let Ok(mut log) = std::fs::OpenOptions::new().append(true).open(vm.qemu_log()) else {
            return;
        };
        let ran = std::env::current_exe().and_then(|me| {
            let inv = crate::qemu::Invocation {
                program: me,
                args: vec![
                    "__shutdown-lock".to_owned(),
                    vm.name().to_owned(),
                    pid.to_string(),
                ],
                env: vec![],
                unset: vec![],
                dirs: vec![],
            };
            let inv = match launch {
                Launch::Scope(_) => runtime::in_scope(
                    inv,
                    vec![format!(
                        "--description=reims-ctl: keeps the computer on for {}",
                        vm.name()
                    )],
                    manager.systemd_run,
                ),
                Launch::Plain(_) => inv,
            };
            crate::os::spawn_detached(inv.command(), log.try_clone()?)
        });
        if let Err(e) = ran {
            use std::io::Write;
            let _ = writeln!(
                log,
                "reims-ctl: turning this computer off does not wait for macOS in {}: {e}",
                vm.name()
            );
        }
    }

    /// Holds `vm`'s lock until its QEMU, `pid`, has ended.
    pub fn run(vm: &Vm, pid: i32) {
        // SAFETY: pidfd_open takes a pid and flags, and gives a new descriptor or -1.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        let Ok(fd) = i32::try_from(fd) else { return };
        // The VM's QEMU is this pid as the descriptor holds it, not another process given it since.
        if fd < 0 || runtime::pid(vm) != Some(pid) {
            return;
        }
        // SAFETY: a descriptor just made, which nothing else has.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        hold(
            vm.name(),
            &|| inhibit(vm.name()),
            &mut |wait| {
                let mut p = libc::pollfd {
                    fd: fd.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                let ms = i32::try_from(wait.as_millis()).unwrap_or(i32::MAX);
                // SAFETY: one pollfd, which outlives the call.
                unsafe { libc::poll(&raw mut p, 1, ms) > 0 }
            },
            &mut || {
                runtime::paused(vm, runtime::PAUSE_WAIT)
                    .ok()
                    .map(|p| p.is_some())
            },
            // The start gave this process QEMU's log as its output.
            &mut |line| println!("{line}"),
        );
    }
}
#[cfg(target_os = "linux")]
pub use linux::{beside, desktop, run};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Runs [`hold`] with a shell for `systemd-inhibit`, which appends a line to `log` as it
    /// starts and another once its input ends: `script` first. `looks` are what QEMU answers, look
    /// by look, and the VM ends after the last. Gives the lines said, and `log` as it was at each
    /// wait and after the end: at a wait `log` is given 10 s to read as `logs` has it there, as a
    /// busy computer runs a shell late.
    fn held(
        tag: &str,
        script: &str,
        looks: &[Option<bool>],
        logs: &[&str],
    ) -> (Vec<String>, Vec<String>) {
        let dir = std::env::temp_dir().join(format!("reims-ctl-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("log");
        let read = || {
            let read = std::fs::read_to_string(&log).unwrap_or_default();
            read.replace('\n', " ")
        };
        let shell = || {
            let mut cmd = Command::new("sh");
            cmd.arg("-c")
                .arg(format!(
                    "{script}\necho on >> \"$0\"; cat; echo off >> \"$0\""
                ))
                .arg(&log);
            cmd
        };
        let (mut said, mut seen) = (Vec::new(), Vec::new());
        let mut left = looks.iter();
        let mut waits = 0;
        hold(
            "kv-26",
            &shell,
            &mut |_| {
                // The shell writes, or ends, a moment after it is run.
                std::thread::sleep(Duration::from_millis(300));
                let end = Instant::now() + Duration::from_secs(10);
                while logs.get(waits).is_some_and(|l| read() != *l) && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(20));
                }
                waits += 1;
                seen.push(read());
                waits == looks.len()
            },
            &mut || *left.next().unwrap(),
            &mut |l| said.push(l.to_owned()),
        );
        seen.push(read());
        std::fs::remove_dir_all(&dir).unwrap();
        (said, seen)
    }

    /// The lock is held while the guest runs and let go while it is paused, an answer QEMU does
    /// not give changes neither, and it is let go by the time the process ends, with the VM.
    #[test]
    fn a_lock_is_held_while_the_guest_runs_and_let_go_with_the_vm() {
        let looks = [None, Some(false), None, Some(true), None, Some(false)];
        let logs = [
            "",
            "on ",
            "on ",
            "on off ",
            "on off ",
            "on off on ",
            "on off on off ",
        ];
        let (said, seen) = held("lock-held", "", &looks, &logs[..looks.len()]);
        assert_eq!(said, [""; 0]);
        assert_eq!(seen, logs);
    }

    /// A lock logind refuses, and a host without systemd-inhibit, are said in one line, and
    /// neither is tried again.
    #[test]
    fn a_lock_not_had_is_said_once_and_not_tried_again() {
        let (said, seen) = held(
            "lock-refused",
            "echo 'Failed to inhibit: Access denied' >&2; echo no >> \"$0\"; exit 1",
            &[Some(false); 4],
            &[],
        );
        assert_eq!(
            said,
            [
                "reims-ctl: turning this computer off does not wait for macOS in kv-26: Failed to \
              inhibit: Access denied"
            ]
        );
        assert_eq!(seen.last().unwrap(), "no ");

        let mut said = Vec::new();
        hold(
            "kv-26",
            &|| Command::new("/no/systemd-inhibit"),
            &mut |_| panic!("it waited"),
            &mut || Some(false),
            &mut |l| said.push(l.to_owned()),
        );
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("systemd-inhibit: "), "{said:?}");
    }

    /// The lock is one on a shutdown, and names the VM and the way on.
    #[test]
    fn the_lock_names_the_vm() {
        let cmd = inhibit("kv-26");
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy()).collect();
        assert_eq!(cmd.get_program(), "systemd-inhibit");
        assert_eq!(
            args,
            [
                "--what=shutdown",
                "--mode=block",
                "--who=reims-ctl",
                "--why=macOS is running in kv-26. Shut macOS down first.",
                "cat",
            ]
        );
    }

    /// Plasma, GNOME and the other desktops that shut the computer down themselves get no lock;
    /// sway, and a VM started outside any desktop, do.
    #[test]
    fn a_desktop_that_shuts_down_by_itself_gets_no_lock() {
        for none in ["KDE", "ubuntu:GNOME", "Budgie:GNOME", "X-Cinnamon"] {
            assert!(!locks_on(none), "{none}");
        }
        for lock in ["", "sway", "Hyprland", "niri", "i3"] {
            assert!(locks_on(lock), "{lock}");
        }
    }
}
