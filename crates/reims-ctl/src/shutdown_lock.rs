//! On Linux, what keeps a log-out or the computer's shutdown from cutting a running macOS's power:
//! a process beside each VM's QEMU. While the guest runs it holds a lock that has the person asked,
//! or the shutdown refused ([`lock`]); and where the session ends all the same, it shuts macOS down
//! first ([`linux::leave`]). A session's end ends QEMU by a signal, which the guest sees as its power
//! being cut.
//!
//! A start runs the process, reims-ctl's own `__shutdown-lock` ([`beside`]), once QEMU answers. It
//! ends with QEMU, and the lock with it, so nothing that ends the VM waits for it: a stop, a
//! suspend, an update. A paused VM holds no lock ([`crate::runtime::paused`]). A lock is an
//! offer: with no program to hold it, or where it is refused, the VM runs on without one, and
//! QEMU's log says so in one line.
//!
//! **The orderly stop.** The user's systemd manager ends its units at the user's last log-out and
//! at the computer's shutdown. The process runs in a scope of its own, ordered after QEMU's
//! (`After=`), and systemd stops units in the reverse of their order (systemd.unit(5)): SIGTERM
//! comes to this process first, and to QEMU only once it has ended. In between it does what
//! `reims-ctl stop --timeout` does, for [`linux::LEAVE_IN`], and waits for no guest that can't answer
//! ([`crate::runtime::end_with_session`]). systemd gives a scope 90 s, and Fedora 45, before it
//! kills it (`DefaultTimeoutStopSec=`), and goes on to QEMU then. logind's delay locks
//! would not do: they hold a shutdown for 5 s (`InhibitDelayMaxSec=`), and a log-out not at all. A
//! VM with no scope ([`crate::runtime::launch`]) has no such stop, nor has one whose process was
//! killed: their QEMU gets the signal at once. So does a QEMU that a person or reims-ctl signals.
//!
//! **Who gets logind's lock and what it stops** (systemd's source, 252 to 260:
//! `src/login/logind-dbus.c`, `org.freedesktop.login1.policy`): polkit gives the lock without a password to a user at the
//! computer, and not to one whose only sessions are remote. Up to systemd 256 a block lock does
//! not stop a shutdown its own user asks for, so there it changes nothing; from 257 it stops
//! everyone's, root's too, until they ask again to go on without it (`systemctl poweroff -i`).
//! Reims OS follows Arch Linux, whose systemd is past 257.
//!
//! **Which desktops** ([`lock`]): one that asks logind before it closes anything, as sway's
//! and any other compositor's own menu does with `systemctl poweroff`, keeps its session where
//! logind refuses. Plasma up to 6.8 closes the session first (plasma-workspace,
//! `startkde/plasma-shutdown/shutdown.cpp`, `logoutComplete`), so a refusal leaves the computer on
//! at its login; there a VM's window holds the session itself, as Plasma asks every window to
//! close and the window asks the person. GNOME asks logind first and says nothing of a refusal
//! (gnome-session, `gsm-systemd.c`, `reboot_or_poweroff_done`), but its session manager takes locks
//! of its own on a log-out, which cover a restart and a shutdown too: its dialog then names the
//! app and the lock's reason beside Cancel and Power Off, and goes on by itself when its countdown
//! ends (`gsm-manager.c`, `end_session_or_show_shell_dialog`; gnome-shell, `endSessionDialog.js`,
//! which shows only a lock whose app has a desktop file, [`APP`]). MATE's session manager takes the
//! same locks. What the others do was not read, so they get no lock.

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

/// How often the process looks whether QEMU paused the VM. QEMU's end it sees at once.
const LOOK: Duration = Duration::from_secs(10);

/// The desktop file install-ctl.sh writes for the VMs' windows, by its name without `.desktop`.
const APP: &str = "reims-vgpu";

/// The desktops, as `XDG_CURRENT_DESKTOP` names them, whose session manager shuts the computer
/// down itself, and which get no lock (the module doc).
const OWN_SHUTDOWN: [&str; 13] = [
    "KDE",
    "XFCE",
    "X-Cinnamon",
    "Cinnamon",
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

/// What the lock says of itself, which systemctl and the desktop show the person as they turn the
/// computer off.
fn why(name: &str) -> String {
    format!("macOS is running in {name}. Shut macOS down first.")
}

/// The program that holds a lock for `name` until its input ends, for a VM started in the desktop
/// `current`, an `XDG_CURRENT_DESKTOP` (names between colons), empty for none; None in a desktop of
/// [`OWN_SHUTDOWN`].
fn lock(current: &str, name: &str) -> Option<Command> {
    let is = |name: &str| current.split(':').any(|d| d.eq_ignore_ascii_case(name));
    let session = |program| {
        let mut cmd = Command::new(program);
        cmd.args(["--inhibit", "logout", "--app-id", APP, "--reason"])
            .arg(why(name));
        cmd
    };
    let mut cmd = if is("GNOME") {
        session("gnome-session-inhibit")
    } else if is("MATE") {
        session("mate-session-inhibit")
    } else if OWN_SHUTDOWN.into_iter().any(is) {
        return None;
    } else {
        let mut cmd = Command::new("systemd-inhibit");
        cmd.args(["--what=shutdown", "--mode=block", "--who=reims-ctl"])
            .arg(format!("--why={}", why(name)));
        cmd
    };
    cmd.arg("cat");
    Some(cmd)
}

/// A lock, held by a program of [`lock`]'s until this drops: its input ends then, also where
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
            format!("the program that holds it ended ({status})")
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

/// What a wait of [`hold`]'s came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    /// Its time passed.
    Passed,
    /// The VM ended.
    Ended,
    /// This process was told to end (SIGTERM).
    Told,
}

/// Holds a lock of `lock`'s, a new one each time, while the guest runs, until the VM ended or this
/// process is told to end, which it returns, the lock let go. `wait` waits for either as long as
/// it is told. `stands_still` says whether the guest is paused, None where QEMU did not say, which
/// changes nothing. `say` gets one line where no lock was had, and none is tried again. With no
/// `lock` it waits alone.
fn hold(
    name: &str,
    mut lock: Option<&dyn Fn() -> Command>,
    wait: &mut dyn FnMut(Duration) -> Wait,
    stands_still: &mut dyn FnMut() -> Option<bool>,
    say: &mut dyn FnMut(&str),
) -> Wait {
    let mut held: Option<Lock> = None;
    loop {
        if let Some(cmd) = lock {
            let mut refused = held.as_mut().and_then(Lock::lost);
            match stands_still() {
                Some(true) => held = None,
                Some(false) if held.is_none() => {
                    let cmd = cmd();
                    let program = cmd.get_program().to_string_lossy().into_owned();
                    match Lock::take(cmd) {
                        Ok(l) => held = Some(l),
                        Err(e) => refused = Some(format!("{program}: {e}")),
                    }
                }
                _ => {}
            }
            if let Some(why) = refused {
                say(&format!(
                    "reims-ctl: turning this computer off does not wait for macOS in {name}: {why}"
                ));
                (lock, held) = (None, None);
            }
        }
        match wait(LOOK) {
            Wait::Passed => {}
            end => return end,
        }
    }
}

/// The options of the scope this process runs in beside `name`'s QEMU, whose scope is `qemu`:
/// ordered after it, so that systemd stops this one first (the module doc).
fn scope_options(name: &str, qemu: &str) -> Vec<String> {
    vec![
        format!("--description=reims-ctl: shuts macOS down in {name} before the session ends"),
        format!("--property=After={qemu}"),
    ]
}

/// The systemd unit that `cgroup`, a process's `/proc/PID/cgroup`, has it in.
fn unit_of(cgroup: &str) -> Option<&str> {
    let path = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?;
    path.rsplit('/').find(|unit| !unit.is_empty())
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::runtime::{self, Launch, UserManager};
    use crate::vm::Vm;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    /// How long macOS has to shut down where the session ends (the module doc): under the shortest
    /// time a systemd in use gives a scope, with the power-off after it.
    const LEAVE_IN: Duration = Duration::from_secs(30);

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

    /// Runs the process that stands beside `vm`'s QEMU, `pid`, which runs as `launch` says: in a
    /// scope of its own where QEMU has one, so that the end of the terminal or service that started
    /// the VM leaves both, and systemd stops this one first. Without a scope it runs for the lock
    /// alone. Nothing here keeps the VM from running: where the process does not run, QEMU's log
    /// says so.
    pub fn beside(vm: &Vm, pid: i32, launch: &Launch, manager: UserManager) {
        // The tests' reims-ctl is the test program, which has no such command.
        if cfg!(test) {
            return;
        }
        if matches!(launch, Launch::Plain(_)) && lock(&desktop(), vm.name()).is_none() {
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
                Launch::Scope(qemu) => {
                    runtime::in_scope(inv, scope_options(vm.name(), qemu), manager.systemd_run)
                }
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

    /// A descriptor that `made` gave, or None where it gave -1.
    fn owned(made: i64) -> Option<OwnedFd> {
        let fd = i32::try_from(made).ok().filter(|fd| *fd >= 0)?;
        // SAFETY: a descriptor its caller just made, which nothing else has.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// A descriptor that reads once SIGTERM came, which ends this process no more.
    fn told_to_end() -> Option<OwnedFd> {
        // SAFETY: a zeroed set is a valid one to hand to sigemptyset, and each call takes that set,
        // which outlives it.
        unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&raw mut set);
            libc::sigaddset(&raw mut set, libc::SIGTERM);
            libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, std::ptr::null_mut());
            owned(libc::signalfd(-1, &raw const set, libc::SFD_CLOEXEC).into())
        }
    }

    /// Whether the user's systemd manager is ending the unit this process runs in. A SIGTERM from
    /// anyone else ends this process alone, and the VM runs on.
    fn session_ends() -> bool {
        let cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let Some(unit) = unit_of(&cgroup) else {
            return false;
        };
        Command::new("systemctl")
            .args(["--user", "show", "--value", "--property=ActiveState", unit])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .is_ok_and(|o| o.stdout.trim_ascii() == b"deactivating")
    }

    /// Shuts `vm`'s macOS down as the session ends, saying in QEMU's log what it did.
    fn leave(vm: &Vm) {
        println!(
            "reims-ctl: the session ends, or the computer shuts down: shutting macOS down in {}",
            vm.name()
        );
        let said = |line: &str| println!("reims-ctl: {line}");
        if let Err(e) = runtime::end_with_session(vm, LEAVE_IN, said) {
            println!("reims-ctl: {e:#}");
        }
    }

    /// Stands beside `vm`'s QEMU, `pid`, until it has ended (the module doc).
    pub fn run(vm: &Vm, pid: i32) {
        // SAFETY: pidfd_open takes a pid and flags, and gives a new descriptor or -1.
        let qemu = owned(unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) });
        // The VM's QEMU is this pid as the descriptor holds it, not another process given it since.
        let (Some(qemu), Some(told)) = (qemu, told_to_end()) else {
            return;
        };
        if runtime::pid(vm) != Some(pid) {
            return;
        }
        let desktop = desktop();
        let locks = lock(&desktop, vm.name()).is_some();
        let make = || lock(&desktop, vm.name()).expect("a desktop that has a lock");
        let end = hold(
            vm.name(),
            locks.then_some(&make),
            &mut |wait| {
                let mut p = [&qemu, &told].map(|fd| libc::pollfd {
                    fd: fd.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                });
                let ms = i32::try_from(wait.as_millis()).unwrap_or(i32::MAX);
                // SAFETY: two pollfds, which outlive the call.
                unsafe { libc::poll(p.as_mut_ptr(), 2, ms) };
                match p.map(|p| p.revents != 0) {
                    [true, _] => Wait::Ended,
                    [_, true] => Wait::Told,
                    _ => Wait::Passed,
                }
            },
            &mut || {
                runtime::paused(vm, runtime::PAUSE_WAIT)
                    .ok()
                    .map(|p| p.is_some())
            },
            // The start gave this process QEMU's log as its output.
            &mut |line| println!("{line}"),
        );
        if end == Wait::Told && session_ends() {
            leave(vm);
        }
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
            Some(&shell),
            &mut |_| {
                // The shell writes, or ends, a moment after it is run.
                std::thread::sleep(Duration::from_millis(300));
                let end = Instant::now() + Duration::from_secs(10);
                while logs.get(waits).is_some_and(|l| read() != *l) && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(20));
                }
                waits += 1;
                seen.push(read());
                match waits == looks.len() {
                    true => Wait::Ended,
                    false => Wait::Passed,
                }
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
        let mut waits = [Wait::Passed, Wait::Told].into_iter();
        let end = hold(
            "kv-26",
            Some(&|| Command::new("/no/systemd-inhibit")),
            &mut |_| waits.next().unwrap(),
            &mut || Some(false),
            &mut |l| said.push(l.to_owned()),
        );
        assert_eq!(end, Wait::Told, "it waits on without the lock");
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("/no/systemd-inhibit: "), "{said:?}");
    }

    /// With no lock to hold, as in Plasma, the process still waits for the session's end, asking
    /// QEMU nothing meanwhile.
    #[test]
    fn a_desktop_with_no_lock_still_has_its_end_waited_for() {
        let mut waits = [Wait::Passed, Wait::Passed, Wait::Told].into_iter();
        let end = hold(
            "kv-26",
            None,
            &mut |_| waits.next().unwrap(),
            &mut || panic!("it asked QEMU"),
            &mut |l| panic!("{l}"),
        );
        assert_eq!(end, Wait::Told);
    }

    /// The process's scope is ordered after QEMU's, so that systemd, which stops units in the
    /// reverse of their order, ends it first; and it knows its own unit, to ask whether systemd is
    /// ending that.
    #[test]
    fn systemd_stops_the_process_before_qemu() {
        assert_eq!(
            scope_options("kv-26", "reims-ctl-kv-26.scope"),
            [
                "--description=reims-ctl: shuts macOS down in kv-26 before the session ends",
                "--property=After=reims-ctl-kv-26.scope",
            ]
        );
        let slice = "/user.slice/user-1000.slice/user@1000.service/app.slice";
        assert_eq!(
            unit_of(&format!("0::{slice}/run-p12-i34.scope\n")),
            Some("run-p12-i34.scope")
        );
        assert_eq!(unit_of("0::/\n"), None);
        assert_eq!(unit_of("1:name=systemd:/a.scope\n"), None);
    }

    /// Each desktop's lock names the VM and the way on: logind's on a shutdown in sway, in other
    /// sessions with no session manager and in none, and the session manager's on a log-out in
    /// GNOME and MATE, for the app the VMs' windows have a desktop file as. Plasma and the other
    /// desktops that shut the computer down themselves get none.
    #[test]
    fn each_desktop_gets_the_lock_it_heeds() {
        const WHY: &str = "macOS is running in kv-26. Shut macOS down first.";
        let line = |current: &str| {
            lock(current, "kv-26").map(|cmd| {
                let args = cmd.get_args().map(|a| a.to_string_lossy().into_owned());
                (
                    cmd.get_program().to_string_lossy().into_owned(),
                    args.collect::<Vec<_>>(),
                )
            })
        };
        let of = |program: &str, args: &[&str]| {
            let args = args.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>();
            Some((program.to_owned(), args))
        };
        let why = format!("--why={WHY}");
        let logind = [
            "--what=shutdown",
            "--mode=block",
            "--who=reims-ctl",
            &why,
            "cat",
        ];
        for current in ["", "sway", "Hyprland", "niri", "i3"] {
            assert_eq!(line(current), of("systemd-inhibit", &logind), "{current}");
        }
        let session = [
            "--inhibit",
            "logout",
            "--app-id",
            "reims-vgpu",
            "--reason",
            WHY,
            "cat",
        ];
        for current in ["GNOME", "ubuntu:GNOME", "GNOME-Classic:GNOME"] {
            assert_eq!(
                line(current),
                of("gnome-session-inhibit", &session),
                "{current}"
            );
        }
        assert_eq!(line("MATE"), of("mate-session-inhibit", &session));
        for none in ["KDE", "X-Cinnamon", "XFCE"] {
            assert_eq!(line(none), None, "{none}");
        }
    }
}
