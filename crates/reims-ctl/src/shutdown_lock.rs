//! On Linux, what keeps a log-out or the computer's shutdown from cutting a running macOS's power:
//! a process beside each VM's QEMU. While the guest runs it holds a lock that has the person asked,
//! or the shutdown refused ([`lock`]); and where the session ends all the same, it shuts macOS down
//! first (`leave`). A session's end ends QEMU by a signal, which the guest sees as its power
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
//! `reims-ctl stop --timeout` does, for `LEAVE_IN`, and waits for no guest that can't answer
//! ([`crate::runtime::end_with_session`]). A VM with no scope ([`crate::runtime::launch`]) has no
//! such stop, nor has one whose process was killed: their QEMU gets the signal at once. So does a
//! QEMU that a person or reims-ctl signals.
//!
//! **How long systemd waits.** It kills what is left of a unit after the unit's `TimeoutStopSec=`,
//! and goes on to the next. A scope that sets none gets the user manager's
//! `DefaultTimeoutStopSec=`: 90 s in systemd's own build, 45 s in Fedora's, and 10 s in CachyOS's
//! configuration (**measured**, systemd 262), under which macOS had 10 s and no more. So both scopes
//! set theirs: this process's [`STOP_IN`], and QEMU's the time QEMU takes to end
//! ([`crate::os::QUIT_WAIT`]). Above them the system's manager gives the user's whole manager 120 s
//! (`user@.service`), and 60 s in Fedora's build, and then kills everything in it. So the two fit
//! in 60 s together ([`MANAGER_IN`]); several VMs' scopes stop side by side. **Read** from
//! systemd's source (`units/user@.service.in`, 4/3 of `-Ddefault-user-timeout-sec`) and Fedora's
//! package. logind's delay locks play no part, and would not do: they hold a shutdown for 5 s
//! (`InhibitDelayMaxSec=`), and a log-out not at all.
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

/// How long macOS has to shut down where the session ends (the module doc).
///
/// **Measured** (2026-12-27, macOS 26.7.2 on KVM with 6 vCPUs and an Iris Xe, a systemd user manager
/// ended by SIGTERM, one run each but the first): 8.2 and 9.3 s from the signal to QEMU's end with
/// an idle desktop, and 17.5 s where Terminal asked about a running command, of which 10 s pass
/// before the guest is told to shut down without asking. A longer time holds every shutdown of the
/// computer whose guest does not answer for as long, and past [`MANAGER_IN`] it would be cut off.
const LEAVE_IN: Duration = Duration::from_secs(30);

/// How long systemd gives this process to end once it has told it to, whatever the host's default
/// is (the module doc): [`LEAVE_IN`], and the few questions to systemd and QEMU around it. What
/// remains then is QEMU's end, which the signal that QEMU's scope gets next asks for as QMP's `quit`
/// does ([`crate::os::ENDS`]), so nothing is lost where this process is killed waiting for it.
const STOP_IN: Duration = Duration::from_secs(LEAVE_IN.as_secs() + 10);

/// The shortest time the system's manager gives a user's manager to end, with every unit in it:
/// Fedora's (the module doc).
const MANAGER_IN: Duration = Duration::from_secs(60);

const _: () = assert!(
    STOP_IN.as_secs() + crate::os::QUIT_WAIT.as_secs() <= MANAGER_IN.as_secs(),
    "this process's scope and QEMU's, one after the other, outlast the user's manager"
);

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
        // What it ran may be there still, `cat`, which ends with this input and holds the other end
        // of what is read here.
        drop(self.0.stdin.take());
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
        crate::ask::end_within(&mut self.0, LET_GO);
    }
}

/// How long the program has to end once its input has: it does in some milliseconds, and where the
/// desktop's session manager stands still, macOS's own time to shut down runs meanwhile.
const LET_GO: Duration = Duration::from_secs(2);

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
/// ordered after it, so that systemd stops this one first, and given [`STOP_IN`] to end (the
/// module doc).
fn scope_options(name: &str, qemu: &str) -> Vec<String> {
    vec![
        format!("--description=reims-ctl: shuts macOS down in {name} before the session ends"),
        format!("--property=After={qemu}"),
        crate::runtime::stop_limit(STOP_IN),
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

    /// The desktop a command of reims-ctl's belongs to: this process's `XDG_CURRENT_DESKTOP`, or
    /// the one the user's systemd manager has, as a command over SSH beside a desktop has none.
    pub fn desktop() -> String {
        if let Ok(d) = std::env::var("XDG_CURRENT_DESKTOP")
            && !d.is_empty()
        {
            return d;
        }
        crate::ask::ask(Command::new("systemctl").args(["--user", "show-environment"]))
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
        let show = ["--user", "show", "--value", "--property=ActiveState", unit];
        crate::ask::ask(Command::new("systemctl").args(show))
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
                // One that waits for the disk runs on by itself, and is to be shut down.
                runtime::paused(vm, runtime::PAUSE_WAIT)
                    .ok()
                    .map(|p| p.is_some_and(|why| why != runtime::Paused::DiskWaits))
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

    /// A program that does not end with its input, as one whose session manager stands still, holds
    /// up neither a paused guest's process nor its end, in whose time macOS has to shut down.
    #[test]
    fn a_lock_whose_program_never_ends_is_let_go_all_the_same() {
        let began = Instant::now();
        let looks = [Some(false), Some(true)];
        let logs = ["held ", "held "];
        let script = "echo held >> \"$0\"; exec sleep 60";
        let (said, _) = held("lock-stuck", script, &looks, &logs);
        assert_eq!(said, [""; 0]);
        assert!(began.elapsed() < Duration::from_secs(30));
    }

    /// Where the program was ended and what it ran was not, which holds its streams, what it said
    /// is told all the same.
    #[cfg(unix)]
    #[test]
    fn a_lock_whose_program_left_another_running_is_told() {
        let script = "exec 3<&0; cat <&3 & echo gone >&2; exit 1";
        let (said, _) = held("lock-left", script, &[Some(false); 3], &[]);
        let gone = "reims-ctl: turning this computer off does not wait for macOS in kv-26: gone";
        assert_eq!(said, [gone]);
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
    /// reverse of their order, ends it first, and has a limit of its own to its end, longer than
    /// macOS has; and it knows its own unit, to ask whether systemd is ending that.
    #[test]
    fn systemd_stops_the_process_before_qemu() {
        assert_eq!(
            scope_options("kv-26", "reims-ctl-kv-26.scope"),
            [
                "--description=reims-ctl: shuts macOS down in kv-26 before the session ends",
                "--property=After=reims-ctl-kv-26.scope",
                "--property=TimeoutStopSec=40",
            ]
        );
        assert!(STOP_IN > LEAVE_IN);
        let slice = "/user.slice/user-1000.slice/user@1000.service/app.slice";
        assert_eq!(
            unit_of(&format!("0::{slice}/run-p12-i34.scope\n")),
            Some("run-p12-i34.scope")
        );
        assert_eq!(unit_of("0::/\n"), None);
        assert_eq!(unit_of("1:name=systemd:/a.scope\n"), None);
    }

    /// A systemd user manager of this test's own, in a cgroup of its own below the test's, with no
    /// unit but its end's, which gives a unit 1 s to end unless the unit says otherwise. The host's
    /// and the user's managers know nothing of it.
    #[cfg(target_os = "linux")]
    struct Manager {
        run: Child,
        runtime: std::path::PathBuf,
        cgroup: std::path::PathBuf,
    }

    #[cfg(target_os = "linux")]
    impl Manager {
        /// One in `dir`, or why this host has none: no systemd, or a cgroup that isn't the user's,
        /// as an SSH login's.
        fn start(dir: &std::path::Path) -> Result<Manager, String> {
            use std::os::unix::process::CommandExt;
            let lib = ["/usr/lib/systemd", "/lib/systemd"]
                .map(std::path::Path::new)
                .into_iter()
                .find(|lib| lib.join("systemd").exists())
                .ok_or("no systemd here")?;
            let own = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
            let own = own.lines().find_map(|l| l.strip_prefix("0::"));
            let cgroup = std::path::Path::new("/sys/fs/cgroup")
                .join(own.ok_or("no cgroup v2 here")?.trim_start_matches('/'))
                .join(format!("reims-ctl-test-{}", std::process::id()));
            std::fs::create_dir(&cgroup).map_err(|e| format!("{}: {e}", cgroup.display()))?;

            let units = dir.join("units");
            std::fs::create_dir_all(&units).unwrap();
            std::fs::write(units.join("test.target"), "[Unit]\n").unwrap();
            for unit in ["exit.target", "shutdown.target", "systemd-exit.service"] {
                std::fs::copy(lib.join("user").join(unit), units.join(unit)).unwrap();
            }
            // The host's own drop-ins are read too, and the last by name counts.
            let conf = dir.join("config/systemd/user.conf.d");
            std::fs::create_dir_all(&conf).unwrap();
            std::fs::write(
                conf.join("zz-test.conf"),
                "[Manager]\nDefaultTimeoutStopSec=1s\n",
            )
            .unwrap();
            let runtime = dir.join("run");
            std::fs::create_dir_all(&runtime).unwrap();
            let log = std::fs::File::create(dir.join("manager.log")).unwrap();
            let procs =
                std::ffi::CString::new(format!("{}/cgroup.procs", cgroup.display())).unwrap();
            let mut cmd = Command::new(lib.join("systemd"));
            cmd.args(["--user", "--unit=test.target", "--log-target=console"])
                .env("XDG_RUNTIME_DIR", &runtime)
                .env("XDG_CONFIG_HOME", dir.join("config"))
                .env("SYSTEMD_UNIT_PATH", &units)
                .env_remove("DBUS_SESSION_BUS_ADDRESS")
                .env_remove("NOTIFY_SOCKET")
                .stdin(Stdio::null())
                .stdout(log.try_clone().unwrap())
                .stderr(log);
            // SAFETY: open, write and close are async-signal-safe, and `procs` was made before.
            unsafe {
                cmd.pre_exec(move || {
                    let fd = libc::open(procs.as_ptr(), libc::O_WRONLY | libc::O_CLOEXEC);
                    let moved = fd >= 0 && libc::write(fd, c"0".as_ptr().cast(), 1) == 1;
                    let error = std::io::Error::last_os_error();
                    libc::close(fd);
                    if moved { Ok(()) } else { Err(error) }
                });
            }
            let run = match cmd.spawn() {
                Ok(run) => run,
                Err(e) => {
                    let _ = std::fs::remove_dir(&cgroup);
                    return Err(format!("systemd: {e}"));
                }
            };
            Ok(Manager {
                run,
                runtime,
                cgroup,
            })
        }

        /// `cmd`, whose `--user` means this manager.
        fn told(&self, mut cmd: Command) -> Command {
            cmd.env("XDG_RUNTIME_DIR", &self.runtime)
                .env_remove("DBUS_SESSION_BUS_ADDRESS");
            cmd
        }

        /// What `systemctl --user` says to `args`.
        fn systemctl(&self, args: &[&str]) -> String {
            let mut cmd = Command::new("systemctl");
            cmd.arg("--user").args(args);
            let out = self.told(cmd).output().unwrap();
            String::from_utf8_lossy(&out.stdout).trim().to_owned()
        }
    }

    #[cfg(target_os = "linux")]
    impl Drop for Manager {
        fn drop(&mut self) {
            // Where the test failed, what is left in the cgroup, the manager among it.
            let _ = std::fs::write(self.cgroup.join("cgroup.kill"), "1");
            let _ = self.run.wait();
            // Its cgroups, which a manager that ended by itself has removed but for its own.
            for _ in 0..50 {
                let below = std::fs::read_dir(&self.cgroup).into_iter().flatten();
                for dir in below.flatten() {
                    for unit in std::fs::read_dir(dir.path())
                        .into_iter()
                        .flatten()
                        .flatten()
                    {
                        let _ = std::fs::remove_dir(unit.path());
                    }
                    let _ = std::fs::remove_dir(dir.path());
                }
                if std::fs::remove_dir(&self.cgroup).is_ok() || !self.cgroup.exists() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    /// Where the user's manager gives a unit 1 s to end, as CachyOS's gives 10 s, the end of the
    /// session still waits for macOS and then for QEMU: a real systemd tells a stand-in for the
    /// process first, which takes 3 s, and one for QEMU once that has ended, which takes 3 s too, and
    /// kills neither.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_low_default_of_systemd_s_leaves_macos_its_time() {
        use crate::qemu::Invocation;
        use crate::runtime::{Launch, UserManager, in_scope, launched, scope_unit};
        // No other test's stand-ins are on PATH meanwhile.
        let _env = crate::testenv::Env::new("stop-limit");
        let dir = crate::testenv::SocketDir::new("stop-limit-run");
        let mut manager = match Manager::start(&dir.0) {
            Ok(m) => m,
            Err(why) => return eprintln!("skipped: {why}"),
        };
        let systemd_run = UserManager::current().systemd_run;
        let log = || std::fs::read_to_string(dir.0.join("manager.log")).unwrap_or_default();
        let asked = Instant::now();
        while manager.systemctl(&["is-active", "test.target"]) != "active" {
            let ended = manager.run.try_wait().unwrap();
            assert!(ended.is_none(), "the manager ended ({ended:?}): {}", log());
            assert!(asked.elapsed() < Duration::from_secs(30), "{}", log());
            std::thread::sleep(Duration::from_millis(100));
        }
        let default = manager.systemctl(&["show", "--property=DefaultTimeoutStopUSec"]);
        assert_eq!(default, "DefaultTimeoutStopUSec=1s");

        let ends = dir.0.join("ends");
        let read = || std::fs::read_to_string(&ends).unwrap_or_default();
        let stand_in = |name: &str| Invocation {
            program: "sh".into(),
            args: [
                "-c",
                "trap 'echo $0 told >> \"$1\"; sleep 3; echo $0 ended >> \"$1\"; exit' TERM\n\
                 echo $0 up >> \"$1\"\nwhile :; do sleep 0.1; done",
                name,
                ends.to_str().unwrap(),
            ]
            .map(str::to_owned)
            .to_vec(),
            env: vec![],
            unset: vec![],
            dirs: vec![],
        };
        let unit = scope_unit("kv-26");
        let scope = Launch::Scope(unit.clone());
        let mut beside = Vec::new();
        for (name, inv) in [
            (
                "qemu",
                launched(stand_in("qemu"), "kv-26", &scope, systemd_run),
            ),
            (
                "macos",
                in_scope(
                    stand_in("macos"),
                    scope_options("kv-26", &unit),
                    systemd_run,
                ),
            ),
        ] {
            beside.push(manager.told(inv.command()).spawn().unwrap());
            let asked = Instant::now();
            while !read().contains(&format!("{name} up\n")) {
                assert!(asked.elapsed() < Duration::from_secs(30), "{}", log());
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        // The session's end: the system's manager ends the user's by this signal.
        // SAFETY: a signal to this test's own child, not yet waited for.
        unsafe { libc::kill(i32::try_from(manager.run.id()).unwrap(), libc::SIGTERM) };
        let status = manager.run.wait().unwrap();
        for mut child in beside {
            child.wait().unwrap();
        }
        assert_eq!(
            read(),
            "qemu up\nmacos up\nmacos told\nmacos ended\nqemu told\nqemu ended\n",
            "{status}: {}",
            log()
        );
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
