//! Which run a running VM's QEMU is, for a report ([`identify`]): the one the last start of
//! reims-ctl start wrote logs/qemu.log for, or one reims-ctl start did not start. A start rotates
//! the log, writes its start line and the command at its head, and gives the file to QEMU as its
//! output (`runtime::start`); QEMU itself writes the VM's pid file, its serial log and its QMP
//! socket. A script of reims-ctl command has reims-ctl begin the log so too
//! (`runtime::prepare_start`). So a QEMU started otherwise, by a script an older reims-ctl
//! command wrote or by hand, runs as the VM beside the log of an earlier start, and its library
//! writes its lines wherever its starter sent its output.
//!
//! On every host, the pid file's time, which QEMU writes as it starts, is set against the time of
//! the log's last start line; on Linux, also the file QEMU's stderr is open on against the log's
//! device and inode ([`not_the_last_start`]). On Linux the report names QEMU's program and its
//! start time from `/proc` too, and sets its command line against what reims-ctl start would run
//! now, flag by flag ([`command_apart`]).

use super::resets::{MICROS, head_time};
use crate::build_version::civil_date;
use crate::qemu::Invocation;
use crate::vm::Vm;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// How long after a start's line its QEMU may write its pid file: the 60 s a start waits for QEMU
/// to answer (`runtime::START_WAIT`), and 2 s for a file system that keeps times to 2 s.
const PID_FILE_AFTER: i64 = 62 * MICROS;

/// How long before a start's line its pid file's time may read: the line's time is to the
/// second, and some file systems keep times to 2 s.
const PID_FILE_BEFORE: i64 = 2 * MICROS;

/// The most of a QEMU log's head that is read for its start line: a start writes it first.
const HEAD_BYTES: u64 = 1 << 20;

/// The last start a QEMU log names: its line's time, in microseconds since 1970, and the time as
/// the line writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LastStart {
    pub at: i64,
    pub text: String,
}

/// Why a running QEMU is not the last start's ([`not_the_last_start`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum NotLast {
    /// The log names no start.
    NoStart,
    /// Its output goes to another file than the log.
    Output(PathBuf),
    /// Its pid file was written this many microseconds after the log's last start line (before
    /// it, where negative), outside the wait of a start.
    PidFile(i64),
}

/// What a report knows of a running VM's QEMU ([`identify`]).
#[derive(Clone, Debug)]
pub(super) struct Running {
    pub pid: i32,
    /// When it started, in microseconds since 1970, and what says so.
    pub started: Option<(i64, &'static str)>,
    pub last_start: Option<LastStart>,
    /// The program it runs, where the host tells it (Linux).
    pub exe: Option<PathBuf>,
    /// Why it is not the last start's QEMU; None where it is.
    pub not_last: Option<NotLast>,
}

impl Running {
    /// state.txt's line for a QEMU that is not the last start's: when it started, that reims-ctl
    /// start did not start it, the log's start, and why. None for the last start's.
    pub fn says(&self) -> Option<String> {
        let why = self.not_last.as_ref()?;
        let started = match self.started {
            Some((at, from)) => format!("started at {} ({from})", utc(at)),
            None => "started at a time this host does not tell".to_string(),
        };
        let log = match &self.last_start {
            Some(s) => format!("logs/qemu.log is the start of {}", s.text),
            None => "logs/qemu.log names no start of reims-ctl's".to_string(),
        };
        let because = match why {
            NotLast::NoStart => String::new(),
            NotLast::Output(path) => {
                format!(": its output goes to {}, not logs/qemu.log", path.display())
            }
            NotLast::PidFile(d) if *d >= 0 => {
                format!(": its pid file was written {} after that start", span(*d))
            }
            NotLast::PidFile(d) => {
                format!(": its pid file was written {} before that start", span(-d))
            }
        };
        let mut s = format!(
            "this QEMU, pid {}, {started}, was not started by reims-ctl start; {log}{because}. A \
             script an older reims-ctl command wrote, or a QEMU run by hand, starts it so, and its \
             library writes its lines to that QEMU's output",
            self.pid
        );
        if let Some(exe) = &self.exe {
            s.push_str(&format!("\nits program: {}", exe.display()));
        }
        Some(s)
    }
}

/// What a report knows of `vm`'s running QEMU, `pid`: when it started, the last start its QEMU
/// log names, its program, and whether it is that start's ([`not_the_last_start`]).
pub(super) fn identify(vm: &Vm, pid: i32) -> Running {
    let log = vm.qemu_log();
    let last_start = last_start(&head_of(&log));
    let pid_written = std::fs::metadata(vm.pidfile())
        .and_then(|m| m.modified())
        .ok()
        .and_then(micros);
    let log_id = std::fs::metadata(&log)
        .ok()
        .and_then(|m| crate::os::file_id(&log, &m));
    let output = crate::os::open_file(pid, 2);
    let output = output.map(|f| (Some(f.id) == log_id, f.path));
    let started = crate::os::started(pid)
        .and_then(micros)
        .map(|t| (t, "the kernel's record of the process"))
        .or_else(|| pid_written.map(|t| (t, "its pid file's time")));
    Running {
        pid,
        started,
        not_last: not_the_last_start(last_start.as_ref().map(|s| s.at), pid_written, output),
        last_start,
        exe: crate::os::exe(pid),
    }
}

/// Why a running QEMU is not the run whose start a QEMU log names last, at `last_start`
/// (microseconds since 1970), if it is not: the log names none; or `output`, the file its stderr
/// is open on where the host tells it (Linux), whether that is the log and its path, is another
/// file; or `pid_written`, its pid file's time, is outside the start's wait: from
/// [`PID_FILE_BEFORE`] before the start's line to [`PID_FILE_AFTER`] after it. None where none
/// of those says so.
pub(super) fn not_the_last_start(
    last_start: Option<i64>,
    pid_written: Option<i64>,
    output: Option<(bool, PathBuf)>,
) -> Option<NotLast> {
    let Some(start) = last_start else {
        return Some(NotLast::NoStart);
    };
    if let Some((false, path)) = output {
        return Some(NotLast::Output(path));
    }
    let d = pid_written? - start;
    let inside = (-PID_FILE_BEFORE..=PID_FILE_AFTER).contains(&d);
    (!inside).then_some(NotLast::PidFile(d))
}

/// The head of the QEMU log at `log`, where a start writes its line: its first [`HEAD_BYTES`].
fn head_of(log: &Path) -> String {
    use std::io::Read;
    let mut b = Vec::new();
    if let Ok(f) = std::fs::File::open(log) {
        let _ = f.take(HEAD_BYTES).read_to_end(&mut b);
    }
    String::from_utf8_lossy(&b).into_owned()
}

/// The last start line of a QEMU log's `head`, `reims-ctl <version> started <vm> at <time>`
/// (`runtime::start`), where it has one: a start Windows refused the VM's RAM writes a second.
pub(super) fn last_start(head: &str) -> Option<LastStart> {
    head.lines().rev().find_map(|line| {
        let at = head_time(line)?;
        let (_, text) = line.rsplit_once(" at ")?;
        Some(LastStart {
            at,
            text: text.trim().to_string(),
        })
    })
}

/// The commit a running QEMU's library was built from, as the directory of its program, `exe`,
/// names it: scripts/install-ctl.sh installs each build in `qemu/<date>-<time>-<commit>/bin`.
/// None for a program elsewhere.
pub(super) fn install_commit(exe: &Path) -> Option<String> {
    let bin = exe.parent()?;
    if bin.file_name()? != "bin" {
        return None;
    }
    let id = bin.parent()?.file_name()?.to_str()?;
    let mut parts = id.splitn(3, '-');
    let (date, time, commit) = (parts.next()?, parts.next()?, parts.next()?);
    let digits = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_digit());
    let hex = !commit.is_empty() && commit.bytes().all(|b| b.is_ascii_hexdigit());
    let named = digits(date, 8) && digits(time, 6) && hex;
    named.then(|| commit.to_string())
}

/// system.txt's section on a running QEMU's command line, on Linux: its flags, each with its
/// value ([`crate::qemu::flags`]), set against those of `now`, what reims-ctl start would run now.
/// It lists those only in the one and those only in the other, one a line, each as often as it is
/// in one more than in the other, and both programs where they differ. `cmdline` is the QEMU's
/// `/proc/PID/cmdline`, its program and its arguments, each ended by a NUL; None where the kernel
/// gives none.
pub(super) fn command_apart(cmdline: Option<&[u8]>, now: Result<&Invocation, String>) -> String {
    let Some(cmdline) = cmdline else {
        return "not compared: the kernel gives no command line of the running QEMU".into();
    };
    let inv = match now {
        Ok(inv) => inv,
        Err(e) => return format!("not compared: what start would run now is not known: {e}"),
    };
    let cmdline = cmdline.strip_suffix(b"\0").unwrap_or(cmdline);
    let mut args = cmdline.split(|&b| b == 0);
    let program = String::from_utf8_lossy(args.next().unwrap_or_default());
    let args: Vec<String> = args.map(|a| String::from_utf8_lossy(a).into()).collect();
    let (ran, runs) = (crate::qemu::flags(&args), crate::qemu::flags(&inv.args));
    let start = inv.program.to_string_lossy();
    let programs = if program == start {
        String::new()
    } else {
        format!("its program: {program}\nstart's program: {start}\n")
    };
    let ran_only = listed("only in the running QEMU's", &only_in(&ran, &runs));
    let now_only = only_in(&runs, &ran);
    let now_only = listed("only in what reims-ctl start would run now", &now_only);
    format!("{programs}{ran_only}{now_only}")
}

/// The flags of `these` that are not in `those`, each as often as it is in `these` more than in
/// `those`, in their order in `these`.
fn only_in(these: &[String], those: &[String]) -> Vec<String> {
    let mut rest: Vec<&String> = those.iter().collect();
    let mut only = Vec::new();
    for flag in these {
        match rest.iter().position(|r| *r == flag) {
            Some(i) => {
                rest.swap_remove(i);
            }
            None => only.push(flag.clone()),
        }
    }
    only
}

/// `title`, and below it `flags`, one a line; `none` beside it where there are none.
fn listed(title: &str, flags: &[String]) -> String {
    match flags {
        [] => format!("{title}: none\n"),
        _ => format!("{title}:\n{}\n", flags.join("\n")),
    }
}

/// `t`, microseconds since 1970, in UTC as a start line writes a time: `2026-12-06 22:00:21
/// +0000`.
pub(super) fn utc(t: i64) -> String {
    let secs = t.div_euclid(MICROS);
    let (days, s) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, d) = civil_date(days);
    let (h, min, s) = (s / 3_600, s / 60 % 60, s % 60);
    format!("{y:04}-{m:02}-{d:02} {h:02}:{min:02}:{s:02} +0000")
}

/// How long `us` microseconds are, in the largest unit that keeps two figures: `45 s`, `12 min`,
/// `5 h`, `9 days`.
fn span(us: i64) -> String {
    let s = us / MICROS;
    match s {
        ..120 => format!("{s} s"),
        120..7_200 => format!("{} min", s / 60),
        7_200..172_800 => format!("{} h", s / 3_600),
        _ => format!("{} days", s / 86_400),
    }
}

/// `t` in microseconds since 1970; None before it.
pub(super) fn micros(t: SystemTime) -> Option<i64> {
    let since = t.duration_since(SystemTime::UNIX_EPOCH).ok()?;
    i64::try_from(since.as_micros()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-12-06 22:00:21 UTC, a start line's time.
    const START: i64 = 1_796_594_421 * MICROS;

    /// A QEMU is the last start's where its pid file was written from 2 s before the start's line
    /// to 62 s after it, and its output, where the host tells it, is the log; not where the log
    /// names no start, its output is another file, or its pid file is older or newer than that.
    #[test]
    fn a_qemu_is_the_last_start_s_by_its_pid_file_s_time_and_its_output() {
        let pts = PathBuf::from("/dev/pts/3");
        let to = |log: bool| Some((log, pts.clone()));
        let after = |s: i64, out| not_the_last_start(Some(START), Some(START + s * MICROS), out);
        assert_eq!(after(1, None), None);
        assert_eq!(after(-2, to(true)), None);
        assert_eq!(after(62, to(true)), None);
        assert_eq!(after(1, to(false)), Some(NotLast::Output(pts.clone())));
        let late = 9 * 86_400;
        assert_eq!(after(late, None), Some(NotLast::PidFile(late * MICROS)));
        assert_eq!(after(-3, to(true)), Some(NotLast::PidFile(-3 * MICROS)));
        let no_start = not_the_last_start(None, Some(START), to(true));
        assert_eq!(no_start, Some(NotLast::NoStart));
        // A pid file's time unread, with nothing else against it, is no reason.
        assert_eq!(not_the_last_start(Some(START), None, to(true)), None);
    }

    /// A log's last start line is read with its time, as the line writes it and in UTC
    /// microseconds; a log with none names none.
    #[test]
    fn the_log_s_last_start_line_is_read() {
        let head = "reims-ctl 0.1.0 started t at 2026-12-06 14:00:21 -0800\n#!/bin/sh\n----\n\
                    reims-ctl: Windows did not give the VM its RAM\n\
                    reims-ctl 0.1.0 started t at 2026-12-06 22:00:31 +0000\n";
        let second = LastStart {
            at: START + 10 * MICROS,
            text: "2026-12-06 22:00:31 +0000".into(),
        };
        assert_eq!(last_start(head), Some(second));
        assert_eq!(last_start(&head[..60]).map(|s| s.at), Some(START));
        assert_eq!(last_start("qemu-system-x86_64: started\n"), None);
        assert_eq!(utc(START), "2026-12-06 22:00:21 +0000");
    }

    /// The commit of a QEMU's library is read from the directory scripts/install-ctl.sh installs
    /// its build in, its date, time and commit; a program elsewhere names none.
    #[test]
    fn a_qemu_s_install_directory_names_its_commit() {
        let at = |p: &str| install_commit(Path::new(p));
        let build = "/h/.local/share/reims-ctl/qemu/20261206-215512-d6d41e8/bin";
        let qemu = format!("{build}/qemu-system-x86_64");
        assert_eq!(at(&qemu), Some("d6d41e8".into()));
        let gone = format!("{build}/qemu-system-x86_64 (deleted)");
        assert_eq!(at(&gone), Some("d6d41e8".into()));
        let current = "/h/.local/share/reims-ctl/qemu/current/bin/qemu-system-x86_64";
        assert_eq!(at(current), None);
        assert_eq!(at("/usr/bin/qemu-system-x86_64"), None);
        assert_eq!(at("/h/q/20261206-215512-d6d41e8/qemu-system-x86_64"), None);
    }

    /// A QEMU that is not the last start's is said to be so with when it started, the log's
    /// start and why; the last start's is said nothing of.
    #[test]
    fn a_qemu_not_the_last_start_s_is_said_to_be_so() {
        let days = 9 * 86_400 * MICROS;
        let exe = PathBuf::from("/q/20261215-101010-abc1234/bin/qemu-system-x86_64");
        let running = |not_last| Running {
            pid: 30873,
            started: Some((START + days, "its pid file's time")),
            last_start: Some(LastStart {
                at: START,
                text: "2026-12-06 22:00:21 +0000".into(),
            }),
            exe: Some(exe.clone()),
            not_last,
        };
        assert_eq!(running(None).says(), None);
        assert_eq!(
            running(Some(NotLast::PidFile(days))).says().unwrap(),
            "this QEMU, pid 30873, started at 2026-12-15 22:00:21 +0000 (its pid file's time), \
             was not started by reims-ctl start; logs/qemu.log is the start of 2026-12-06 \
             22:00:21 +0000: its pid file was written 9 days after that start. A script an \
             older reims-ctl command wrote, or a QEMU run by hand, starts it so, and its library \
             writes its lines to that QEMU's output\n\
             its program: /q/20261215-101010-abc1234/bin/qemu-system-x86_64"
        );
        let out = running(Some(NotLast::Output("/dev/pts/3".into())));
        let out = out.says().unwrap();
        let goes = "22:00:21 +0000: its output goes to /dev/pts/3, not logs/qemu.log. A ";
        assert!(out.contains(goes), "{out}");
        let mut none = running(Some(NotLast::NoStart));
        none.last_start = None;
        let none = none.says().unwrap();
        let names = "start; logs/qemu.log names no start of reims-ctl's. A script";
        assert!(none.contains(names), "{none}");
        assert_eq!(span(45 * MICROS), "45 s");
        assert_eq!(span(30 * 60 * MICROS), "30 min");
        assert_eq!(span(5 * 3_600 * MICROS), "5 h");
    }

    /// A running QEMU's flags, each with its value, are set against what start would run now:
    /// those only in each, one a line, as often as each is in one more than in the other, and the
    /// programs where they differ; where either is not known, it says so.
    #[test]
    fn a_running_qemu_s_flags_are_set_against_what_start_would_run() {
        // Arguments apart by commas, as a list and as /proc/PID/cmdline holds them.
        let list = |a: &str| a.split(',').map(String::from).collect::<Vec<_>>();
        let nul = |a: &str| a.split(',').map(|a| format!("{a}\0")).collect::<String>();
        let inv = Invocation {
            program: "/q/current/bin/qemu".into(),
            args: list("-name,a b,-m,8G,-device,x,-device,x,-S"),
            env: vec![],
            unset: vec![],
            dirs: vec![],
        };
        let ran = "-name,a b,-device,y,-m,8G,-device,x,-display,none";
        let apart = |cmdline: &str| command_apart(Some(cmdline.as_bytes()), Ok(&inv));
        let same = apart(&nul(&format!("/q/current/bin/qemu,{ran}")));
        assert_eq!(
            same,
            "only in the running QEMU's:\n-device y\n-display none\n\
             only in what reims-ctl start would run now:\n-device x\n-S\n"
        );
        let moved = apart(&nul(&format!("/q/old/bin/qemu,{ran}")));
        let programs = "its program: /q/old/bin/qemu\nstart's program: /q/current/bin/qemu\n";
        assert!(moved.starts_with(programs), "{moved}");
        let fewer = apart(&nul("/q/current/bin/qemu,-name,a b,-m,8G,-device,x"));
        let only = "only in the running QEMU's: none\n\
                    only in what reims-ctl start would run now:\n-device x\n-S\n";
        assert_eq!(fewer, only);
        let refused = Err("reims-ctl was updated".to_string());
        let cmdline = nul(ran);
        let unknown = command_apart(Some(cmdline.as_bytes()), refused);
        let not = "not compared: what start would run now is not known: reims-ctl was updated";
        assert_eq!(unknown, not);
        let unread = command_apart(None, Ok(&inv));
        assert!(unread.starts_with("not compared: the kernel"), "{unread}");
    }
}
