//! Keeps the computer from going to sleep for want of use while reims-ctl works by itself: a
//! create, with its download, its restore and its disk's copy, a compaction, a snapshot's full
//! copy, an installer's conversion, and an update. People start these and leave, and a computer
//! nobody uses goes to sleep after its set minutes with the work half done.
//!
//! [`hold`] keeps it awake until what it returns drops, or this process ends, however it ends. The
//! screen may go dark, and a closed lid and the person's own Sleep do what they always do. It is an
//! offer, with nothing said of it: where the host has no such service, the work goes on as it
//! would.
//!
//! - **macOS**: `caffeinate -i -w <this process>`, which also ends with this process.
//! - **Windows**: `SetThreadExecutionState`, the thread's own, so its end takes it back.
//! - **Linux**: the desktop's program that holds such a lock while a command runs ([`inhibit`]),
//!   the command being a `cat` that waits for input which never comes. Each desktop puts the
//!   computer to sleep itself, and by its own rule (read from their code, 2026-12-23):
//!   - GNOME asks its session alone, for a lock on `suspend` (gnome-settings-daemon,
//!     `gsd-power-manager.c`, `is_action_inhibited`): one of logind's changes nothing there.
//!   - Plasma takes logind's `idle` for the screen's (powerdevil, `powerdevilpolicyagent.cpp`),
//!     and logind's `sleep` would refuse the person's own Sleep too, so it gets the desktops' older
//!     lock on power management, through `kde-inhibit --power`.
//!   - Elsewhere, and where the desktop's program is not installed, it is logind's `idle`, which
//!     logind's own `IdleAction` follows. What the other desktops ask was not read.

use std::marker::PhantomData;
#[cfg(unix)]
use std::process::{Child, Command, Stdio};

/// The computer kept awake, until this drops: on the thread that asked, which on Windows holds it
/// itself.
#[must_use]
pub struct Awake {
    #[cfg(unix)]
    held: Option<Child>,
    /// What the thread asked for before.
    #[cfg(windows)]
    before: u32,
    _thread: PhantomData<*const ()>,
}

/// Keeps the computer awake (the module doc).
pub fn hold() -> Awake {
    // The tests' creates keep no one's computer awake.
    #[cfg(all(unix, test))]
    let held = None;
    #[cfg(all(target_os = "macos", not(test)))]
    let held = run(caffeinate());
    #[cfg(all(target_os = "linux", not(test)))]
    let held = {
        let desktop = crate::shutdown_lock::desktop();
        run(inhibit(&desktop)).or_else(|| run(inhibit("")))
    };
    #[cfg(windows)]
    let before = {
        use windows_sys::Win32::System::Power::{ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
        execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    };
    Awake {
        #[cfg(unix)]
        held,
        #[cfg(windows)]
        before,
        _thread: PhantomData,
    }
}

/// Asks Windows for `state` from now on, for this thread; what the thread asked for before, or 0
/// where Windows refused.
#[cfg(windows)]
fn execution_state(state: u32) -> u32 {
    // SAFETY: takes flags alone, and changes this thread's.
    unsafe { windows_sys::Win32::System::Power::SetThreadExecutionState(state) }
}

/// The program that keeps a Mac awake while this process runs, or until it is ended itself.
#[cfg(target_os = "macos")]
fn caffeinate() -> Command {
    let mut cmd = Command::new("/usr/bin/caffeinate");
    cmd.args(["-i", "-w", &std::process::id().to_string()]);
    cmd
}

/// The program that keeps the computer awake in the desktop `current`, an `XDG_CURRENT_DESKTOP`
/// (names between colons), until its input ends or it is ended itself.
#[cfg(any(target_os = "linux", all(unix, test)))]
fn inhibit(current: &str) -> Command {
    const WHY: &str = "Working on a virtual machine";
    let is = |name: &str| current.split(':').any(|d| d.eq_ignore_ascii_case(name));
    let mut cmd;
    if is("GNOME") {
        cmd = Command::new("gnome-session-inhibit");
        cmd.args(["--inhibit", "suspend", "--app-id", "reims-ctl"])
            .args(["--reason", WHY]);
    } else if is("KDE") {
        cmd = Command::new("kde-inhibit");
        cmd.arg("--power");
    } else {
        cmd = Command::new("systemd-inhibit");
        cmd.args(["--what=idle", "--mode=block", "--who=reims-ctl"])
            .arg(format!("--why={WHY}"));
    }
    cmd.arg("cat");
    cmd
}

/// `cmd` run beside this process, saying nothing, with an input that stays open until this process
/// ends; None where it doesn't run.
#[cfg(unix)]
fn run(mut cmd: Command) -> Option<Child> {
    crate::reims_util::end_with_parent(&mut cmd);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

impl Drop for Awake {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(mut child) = self.held.take() {
            // Its input ends first: a command it ran ends by that.
            drop(child.stdin.take());
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(windows)]
        if self.before != 0 {
            execution_state(self.before | windows_sys::Win32::System::Power::ES_CONTINUOUS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each desktop's program is asked to keep the computer from sleeping, and none for the screen,
    /// the lid or the person's own Sleep; where there is no desktop, logind is.
    #[cfg(unix)]
    #[test]
    fn each_desktop_is_asked_its_own_way() {
        let line = |desktop: &str| {
            let cmd = inhibit(desktop);
            let args = cmd.get_args().map(|a| a.to_string_lossy().into_owned());
            let mut all = vec![cmd.get_program().to_string_lossy().into_owned()];
            all.extend(args);
            all.join(" ")
        };
        for gnome in ["GNOME", "ubuntu:GNOME"] {
            assert_eq!(
                line(gnome),
                "gnome-session-inhibit --inhibit suspend --app-id reims-ctl --reason Working on a \
                 virtual machine cat"
            );
        }
        assert_eq!(line("KDE"), "kde-inhibit --power cat");
        for other in ["", "sway", "XFCE"] {
            assert_eq!(
                line(other),
                "systemd-inhibit --what=idle --mode=block --who=reims-ctl --why=Working on a \
                 virtual machine cat"
            );
        }
    }

    /// The program runs until the work's end, which ends it and what it ran; a host without it
    /// changes nothing.
    #[cfg(unix)]
    #[test]
    fn the_program_ends_with_the_work() {
        let dir = std::env::temp_dir().join(format!("reims-ctl-awake-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("log");
        // As systemd-inhibit does: a command beside it, on its input, which a shell gives such a
        // command only by another descriptor.
        let script = "exec 3<&0; (cat <&3; echo off >> \"$0\") & echo on >> \"$0\"; wait";
        let mut shell = Command::new("sh");
        shell.args(["-c", script]).arg(&log);
        let is = |want: &str| {
            let start = std::time::Instant::now();
            while std::fs::read_to_string(&log).unwrap_or_default() != want {
                assert!(start.elapsed().as_secs() < 10, "not {want:?} in 10 s");
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        };
        let awake = Awake {
            held: run(shell),
            _thread: PhantomData,
        };
        is("on\n");
        drop(awake);
        is("on\noff\n");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(run(Command::new("/no/systemd-inhibit")).is_none());
    }

    /// macOS itself lists the lock a Mac is kept awake by, one on its idle sleep alone, for as long
    /// as the work runs.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_mac_is_kept_awake_while_the_work_runs() {
        let held = run(caffeinate()).expect("caffeinate runs");
        let mine = format!("pid {}(caffeinate)", held.id());
        let locks = || -> Vec<String> {
            let out = Command::new("/usr/bin/pmset")
                .args(["-g", "assertions"])
                .output()
                .unwrap();
            (String::from_utf8_lossy(&out.stdout).lines())
                .filter(|l| l.contains(&mine))
                .map(str::to_owned)
                .collect()
        };
        let start = std::time::Instant::now();
        while locks().is_empty() {
            assert!(start.elapsed().as_secs() < 10, "no lock in 10 s");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let now = locks();
        assert_eq!(now.len(), 1, "{now:?}");
        assert!(now[0].contains(" PreventUserIdleSystemSleep "), "{now:?}");
        drop(Awake {
            held: Some(held),
            _thread: PhantomData,
        });
        assert_eq!(locks(), [""; 0]);
    }

    /// The thread asks Windows to stay awake while either of two pieces of work runs, and for what
    /// it asked before once both ended.
    #[cfg(windows)]
    #[test]
    fn a_thread_asks_for_no_more_once_the_work_ended() {
        use windows_sys::Win32::System::Power::{ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
        let asks = || {
            let now = execution_state(ES_CONTINUOUS);
            execution_state(now | ES_CONTINUOUS);
            now & ES_SYSTEM_REQUIRED != 0
        };
        assert!(!asks());
        let outer = hold();
        assert!(asks());
        drop(hold());
        assert!(asks());
        drop(outer);
        assert!(!asks());
    }
}
