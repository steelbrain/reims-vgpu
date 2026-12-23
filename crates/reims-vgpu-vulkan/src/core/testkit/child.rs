//! Child processes of the tests: this test binary run again on one test ([`said_by_a_child`]), and
//! what a test that starts a process meant to die needs of it ([`no_core_at_spawn`],
//! [`exit_signal`]).

// Architecture 17.3, the testkit: the core limit, set between a child's `fork` and `exec`.
#![cfg_attr(unix, allow(unsafe_code))]
// A test harness reports failure by panicking (17.4: test-only code, as `testkit::capture`).
#![allow(clippy::panic)]

use std::ffi::c_int;
use std::process::{Command, ExitStatus};

/// Makes the process `cmd` starts leave no core when it dies: on Unix its soft core limit is set
/// to 0 before it runs, the hard limit kept. Every test that starts a process meant to die (a
/// child of the test binary run again, a C program) starts it so, since systemd-coredump keeps
/// every core it is given and a run may lift the limit to catch a test process's own crash.
/// Nothing on Windows, which has no core limit.
pub fn no_core_at_spawn(cmd: &mut Command) -> &mut Command {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // SAFETY: the closure runs in the child between `fork` and `exec`, and calls only
        // `getrlimit` and `setrlimit`, which are async-signal-safe and allocate nothing.
        unsafe {
            cmd.pre_exec(|| {
                set_core_limit(0);
                Ok(())
            });
        }
    }
    cmd
}

/// Sets this process's soft core limit to `soft` bytes, or to the hard limit where that is lower.
#[cfg(unix)]
fn set_core_limit(soft: libc::rlim_t) {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit writes the one rlimit it is given.
    if unsafe { libc::getrlimit(libc::RLIMIT_CORE, &mut limit) } != 0 {
        return;
    }
    limit.rlim_cur = soft.min(limit.rlim_max);
    // SAFETY: setrlimit reads the one rlimit it is given, whose hard limit is the process's own.
    let _ = unsafe { libc::setrlimit(libc::RLIMIT_CORE, &limit) };
}

/// The signal a child's exit status says it died of; `None` for an exit.
#[cfg(unix)]
pub fn exit_signal(status: ExitStatus) -> Option<c_int> {
    use std::os::unix::process::ExitStatusExt as _;
    status.signal()
}

/// [`exit_signal`] on Windows: the Unix signal a child ended by its exit status's exception would
/// have died of, so one assertion holds on every OS: a fast fail (an abort), an access or paging
/// fault, the stack's overflow, an illegal or privileged instruction, a breakpoint.
#[cfg(windows)]
pub fn exit_signal(status: ExitStatus) -> Option<c_int> {
    match status.code()?.cast_unsigned() {
        0xC000_0409 => Some(6),                // SIGABRT
        0xC000_0005 | 0xC000_00FD => Some(11), // SIGSEGV
        0xC000_0006 => Some(7),                // SIGBUS
        0xC000_001D | 0xC000_0096 => Some(4),  // SIGILL
        0x8000_0003 => Some(5),                // SIGTRAP
        _ => None,
    }
}

/// The environment's marker of a child: the test it runs.
const CHILD: &str = "REIMS_VGPU_CHILD_TEST";

/// What `body` writes on stderr in a process of its own: a line the library writes once a
/// process, or any line, with none of another test's beside it. The test `name` of the module
/// `module_path` calls it: the parent runs this test binary again on that test alone and answers
/// the child's stderr, and the child runs `body` and answers `None`, where the test returns. A
/// child that ran no test (a wrong `name`), or that failed, fails the test.
pub fn said_by_a_child(module_path: &str, name: &str, body: impl FnOnce()) -> Option<String> {
    // libtest names a test by its module's path without the crate.
    let test = match module_path.split_once("::") {
        Some((_, module)) => format!("{module}::{name}"),
        None => name.to_owned(),
    };
    if std::env::var_os(CHILD).is_some_and(|child| child == test.as_str()) {
        body();
        return None;
    }
    let out = std::env::current_exe()
        .and_then(|exe| {
            no_core_at_spawn(&mut Command::new(exe))
                .args(["--exact", &test, "--nocapture", "--test-threads=1"])
                .env(CHILD, &test)
                .output()
        })
        .unwrap_or_else(|e| panic!("{test}: its child did not run: {e}"));
    let ran = String::from_utf8_lossy(&out.stdout).contains("1 passed");
    assert!(out.status.success() && ran, "{test}: its child: {out:?}");
    Some(String::from_utf8_lossy(&out.stderr).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A child's stderr is what its body wrote
    #[test]
    fn a_child_s_stderr_is_its_body_s() {
        let name = "a_child_s_stderr_is_its_body_s";
        let Some(said) = said_by_a_child(module_path!(), name, || eprintln!("said")) else {
            return;
        };
        assert_eq!(said.trim_end(), "said");
    }

    /// A name that is no test fails the test, since its child ran none
    #[test]
    #[should_panic(expected = "0 passed")]
    fn a_name_of_no_test_fails() {
        said_by_a_child(module_path!(), "no_such_test", || {});
    }

    /// A process started with [`no_core_at_spawn`] starts with a soft core limit of 0, though its
    /// parent's is not: the parent first sets its own to 1 KiB, too small for a core of its own,
    /// and a process started without it keeps that.
    #[cfg(unix)]
    #[test]
    fn a_process_started_to_leave_no_core_has_a_core_limit_of_0() {
        set_core_limit(1024);
        let limit = |cmd: &mut Command| {
            let out = cmd.args(["-c", "ulimit -S -c"]).output().unwrap();
            String::from_utf8_lossy(&out.stdout).trim().to_owned()
        };
        assert_eq!(limit(no_core_at_spawn(&mut Command::new("/bin/sh"))), "0");
        let mut own = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit writes the one rlimit it is given.
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_CORE, &mut own) }, 0);
        if own.rlim_cur != 0 {
            assert_ne!(limit(&mut Command::new("/bin/sh")), "0");
        }
    }
}
