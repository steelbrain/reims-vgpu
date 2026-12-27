//! Questions to other programs: QEMU's help, a version, `qemu-img info`, what systemd says of a
//! unit. reims-ctl runs the program for its answer alone and waits for it, so a program that never
//! ends would hold a VM's start, the list of VMs or a report for good.
//!
//! One did (**measured** on a Windows host, 2026-12-24, once): QEMU, asked `-audiodev help`, was
//! still there 10 minutes later. A dump of it had one thread left, in the process's exit, waiting
//! in KERNELBASE.dll for a lock that the exit had ended the holder of (**inferred**). Its output
//! closes only as the process ends, so its reader can't tell that the answer is whole.
//!
//! So a question has a limit, at which its program is killed and asked once more: whatever held the
//! first run, a second seldom meets. Where that one does not end either, the question fails, and
//! the error says which program did not answer.
//!
//! A program that does a user's work, as `qemu-img convert` or a build, is no question and has no
//! limit. Clippy refuses every wait that has none (clippy.toml), so each of those says at its place
//! why it may take as long as it takes.

use crate::logs::{End, run_keeping};
use std::io::{Error, ErrorKind, Result};
use std::process::{Child, Command, ExitStatus, Output};
use std::time::{Duration, Instant};

/// How long a program may take to answer. An answer takes some milliseconds, and QEMU's on Windows
/// 140 ms; a cold disk, a virus scan of a new QEMU or a busy computer make it seconds.
pub const LIMIT: Duration = Duration::from_secs(30);

/// How long one may take whose answer grows with a disk image, or that asks another computer.
pub const LONG: Duration = Duration::from_secs(600);

/// What `command`, given no input, wrote and how it ended, as [`Command::output`]: within
/// [`LIMIT`], or in a second run where the first did not end.
pub fn ask(command: &mut Command) -> Result<Output> {
    ask_within(command, LIMIT)
}

/// [`ask`], each of the two runs within `limit`.
pub fn ask_within(command: &mut Command, limit: Duration) -> Result<Output> {
    for _ in 0..2 {
        let run = run_keeping(command, limit, usize::MAX);
        match run.end {
            End::Exited(status) => {
                return Ok(Output {
                    status,
                    stdout: run.stdout,
                    stderr: run.stderr,
                });
            }
            End::Failed(e) => return Err(e),
            End::TimedOut(_) => {}
        }
    }
    let program = std::path::Path::new(command.get_program());
    let name = program.file_name().unwrap_or(program.as_os_str());
    Err(Error::new(
        ErrorKind::TimedOut,
        format!(
            "{} did not answer in {} seconds, asked twice, and was stopped",
            name.to_string_lossy(),
            limit.as_secs()
        ),
    ))
}

/// Waits up to `limit` for `child` to end by itself, and how it did. One that has not is killed,
/// and given a second to go: a process stuck in a driver can outlive its kill.
pub fn end_within(child: &mut Child, limit: Duration) -> Option<ExitStatus> {
    let ended = |child: &mut Child, limit: Duration| {
        let until = Instant::now() + limit;
        loop {
            match child.try_wait() {
                Ok(None) if Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                ended => return ended.ok().flatten(),
            }
        }
    };
    let status = ended(child, limit);
    if status.is_none() {
        let _ = child.kill();
        ended(child, Duration::from_secs(1));
    }
    status
}

/// Takes the end of `child` on a thread of its own, however late it comes, so that it is left
/// behind as no zombie.
pub fn reap(mut child: Child) {
    #[expect(clippy::disallowed_methods, reason = "nothing waits for the thread")]
    std::thread::spawn(move || child.wait());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in that writes its answer and then does not end, as the QEMU of the module's
    /// comment, in each of its first `hangs` runs, and in later ones ends with 3; and how often it
    /// ran.
    fn stand_in(env: &crate::testenv::Env, hangs: u32) -> (Command, impl Fn() -> usize) {
        let runs = env.root.join("runs");
        let script = format!(
            "#!/bin/sh\necho run >> {0}\necho answer\n\
             [ $(grep -c run {0}) -gt {hangs} ] || exec sleep 60\nexit 3\n",
            crate::testenv::sh(&runs)
        );
        let program = crate::testenv::program(&env.root.join("asked"), &script);
        let ran = move || std::fs::read_to_string(&runs).unwrap().lines().count();
        (Command::new(program), ran)
    }

    /// A program that hangs is ended at the limit and asked again, and its second answer is the
    /// answer.
    #[test]
    fn a_program_that_hangs_once_is_asked_again() {
        let env = crate::testenv::Env::new("ask-again");
        let (mut program, ran) = stand_in(&env, 1);
        let started = Instant::now();
        let out = ask_within(&mut program, Duration::from_secs(5)).unwrap();
        assert!(started.elapsed() < Duration::from_secs(30));
        assert_eq!(out.stdout.trim_ascii(), b"answer");
        assert_eq!((out.status.code(), ran()), (Some(3), 2));
    }

    /// One that hangs each time is asked twice, and the error names it and the wait.
    #[test]
    fn a_program_that_always_hangs_is_named() {
        let env = crate::testenv::Env::new("ask-never");
        let (mut program, ran) = stand_in(&env, u32::MAX);
        let e = ask_within(&mut program, Duration::from_secs(5)).unwrap_err();
        assert_eq!((e.kind(), ran()), (ErrorKind::TimedOut, 2));
        let said = e.to_string();
        assert!(said.starts_with("asked"), "{said}");
        assert!(
            said.ends_with(" did not answer in 5 seconds, asked twice, and was stopped"),
            "{said}"
        );
    }

    /// An answer past the 64 MiB a report keeps of a log is whole, as `qemu-img map`'s of a large and
    /// scattered disk is: cut, it is no JSON.
    #[cfg(unix)]
    #[test]
    fn a_long_answer_is_whole() {
        const LONG: usize = (64 << 20) + 5;
        let mut program = Command::new("/bin/sh");
        program.args([
            "-c",
            &format!("head -c {} /dev/zero && printf end", LONG - 3),
        ]);
        let out = ask(&mut program).unwrap();
        assert_eq!(out.stdout.len(), LONG);
        assert!(out.stdout.ends_with(b"end"));
    }

    /// A program that is not there is no hang: it is asked once, and the error is the start's.
    #[test]
    fn a_program_that_is_not_there_is_not_asked_again() {
        let mut none = Command::new("reims-ctl-test-no-such-tool");
        assert_eq!(ask(&mut none).unwrap_err().kind(), ErrorKind::NotFound);
    }
}
