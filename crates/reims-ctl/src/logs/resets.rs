//! A Windows host's own record of display driver resets around a VM's last run, for a report's
//! `display-resets.txt`: the System log's events of the provider `Display` with id 4101, which
//! Windows writes when it reset a display driver that stopped responding (its timeout detection
//! and recovery); the Application log's reports of a live kernel dump; and the files of
//! `LiveKernelReports\WATCHDOG` in its folder, where it writes such a dump. A Vulkan device lost
//! while Windows reset the driver is not the same fault as one lost while Windows reset nothing,
//! and the library's lines cannot say which it was.
//!
//! A hang of one engine of the GPU ends the program's device with no event 4101: Windows resets
//! that engine alone and writes a dump, which the folder shows to an administrator only. Its
//! report in the Application log, `LiveKernelEvent` 141, is there for every user (**measured** on
//! Windows 11 with a UHD Graphics 630: ten dumps in a day, no event 4101).
//!
//! A lost device can also be followed by a stop of Windows itself, its blue screen, which ends the
//! VM and leaves nothing in the log. Windows records it at its next start, in the System log: the
//! file has the first ones recorded since the run's start, however late the computer came back.
//!
//! The others are read over a window around the VM's last run ([`window`]), from what the report
//! holds already: the start the head of its QEMU log names, the last time on a line of the run (QEMU's
//! own lines, which `-msg timestamp=on` stamps, and the library's, which it stamps itself) and
//! the log's last write.
//!
//! A report is attached to public bug reports, so of an event it writes its time, id, provider
//! and message, never its computer or user, and of a file its name, size and time, never what it
//! holds. It reads as the user it runs as and asks for no other rights: where Windows refuses
//! the folder's listing, it says so.

use super::{first_lines, run_limited};
use crate::build_version::civil_date;
use crate::vm::Vm;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

/// Microseconds in a second: the window's times are microseconds since 1970, UTC.
pub(super) const MICROS: i64 = 1_000_000;

/// How long before the run's start the window opens: the head's time and Windows' are the same
/// clock's, read a moment apart.
const BEFORE: i64 = 60 * MICROS;

/// How long after the run's end the window closes: Windows resets a driver 2 s after it stopped
/// responding (`TdrDelay`'s default), and writes its dump after the reset, while a VM whose
/// device was lost may write nothing more.
const AFTER: i64 = 10 * 60 * MICROS;

/// The window where the log names no time: the hour before the report.
const NO_TIME: i64 = 3_600 * MICROS;

/// How much of each end of the QEMU log the window is read from ([`ends`]): the start's head is
/// its first lines, and the run's last time among its last.
const END_BYTES: u64 = 64 << 10;

/// How long the read of the System log may take: Get-WinEvent over a large log can be slow, and
/// the report goes on without it.
const EVENTS_LIMIT: Duration = Duration::from_secs(30);

/// How many events the file holds at most: the newest.
const EVENTS_KEPT: usize = 100;

/// What Windows PowerShell runs for the System log's display driver resets in a window
/// ([`bounded`] puts the window's bounds in `@FROM@` and `@TO@`): each event on a line, its
/// time in UTC as [`utc`] writes it, its id, its provider and its message on one line, oldest
/// first, never its computer or user; `none` where none is in the window, and `not read: <why>`
/// where the log could not be read. It holds no double quote, which the quoting of a Windows
/// process's arguments would have to escape.
const EVENTS_QUERY: &str = "$ProgressPreference = 'SilentlyContinue'; \
    $q = '*[System[Provider[@Name=''Display''] and (EventID=4101) and \
    TimeCreated[@SystemTime>=''@FROM@'' and @SystemTime<=''@TO@'']]]'; \
    try { $e = @(Get-WinEvent -LogName System -FilterXPath $q -MaxEvents @KEPT@ \
    -ErrorAction Stop) } catch { if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') \
    { 'none' } else { 'not read: ' + $_.Exception.Message }; exit 0 }; \
    if ($e.Count -ge @KEPT@) { 'the newest @KEPT@ only' }; \
    $c = [Globalization.CultureInfo]::InvariantCulture; \
    $e | Sort-Object TimeCreated | ForEach-Object { $m = $_.Message; \
    if (-not $m) { $m = ($_.Properties | ForEach-Object { $_.Value }) -join ', ' }; \
    '{0} {1} {2}: {3}' -f $_.TimeCreated.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffffZ', \
    $c), $_.Id, $_.ProviderName, ($m -replace '\\s+', ' ').Trim() }";

/// What it runs for the Application log's reports of live kernel dumps in a window, with the same
/// bounds and the same words where there is none or no answer: each dump once, on a line, the time
/// of its report in UTC, its kind, a code in hexadecimal, and its file's name. Windows reports a
/// dump again and again while it is not sent, so one whose name gives a time (local, to the
/// minute) before the window is left out.
const DUMPS_QUERY: &str = "$ProgressPreference = 'SilentlyContinue'; \
    $q = '*[System[Provider[@Name=''Windows Error Reporting''] and (EventID=1001) and \
    TimeCreated[@SystemTime>=''@FROM@'' and @SystemTime<=''@TO@'']] and \
    EventData[Data=''LiveKernelEvent'']]'; \
    try { $e = @(Get-WinEvent -LogName Application -FilterXPath $q -MaxEvents @KEPT@ \
    -ErrorAction Stop) } catch { if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') \
    { 'none' } else { 'not read: ' + $_.Exception.Message }; exit 0 }; \
    if ($e.Count -ge @KEPT@) { 'the newest @KEPT@ reports only' }; \
    $c = [Globalization.CultureInfo]::InvariantCulture; $seen = @{}; \
    $from = [DateTimeOffset]::Parse('@FROM@', $c).UtcDateTime.AddMinutes(-1); \
    $e | Sort-Object TimeCreated | ForEach-Object { \
    $all = ($_.Properties | ForEach-Object { $_.Value }) -join ' '; \
    $d = [regex]::Match($all, '[^\\\\\\s]+\\.dmp').Value; \
    if (-not $d) { $d = 'no dump named' } elseif ($seen[$d]) { return }; $seen[$d] = 1; \
    $m = [regex]::Match($d, '\\d{8}-\\d{4}').Value; \
    if ($m -and [DateTime]::ParseExact($m, 'yyyyMMdd-HHmm', $c).ToUniversalTime() -lt $from) \
    { return }; \
    '{0} LiveKernelEvent {1}: {2}' -f \
    $_.TimeCreated.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffffZ', $c), \
    $_.Properties[5].Value, $d }";

/// How many records of Windows' stops the file holds at most: the first ones since the run's start.
const STOPS_KEPT: usize = 6;

/// What it runs for the System log's records of Windows' own stops since the window opened, with
/// the same words where there is none or no answer: each on a line, the time of its record, which
/// is Windows' next start, in UTC, its id and what it names: the stop's code with its parameters
/// (1001, or 1000 where Windows saved no dump), or a driver that may have caused it (1019).
const STOPS_QUERY: &str = "$ProgressPreference = 'SilentlyContinue'; \
    $q = '*[System[Provider[@Name=''Microsoft-Windows-WER-SystemErrorReporting''] and \
    (EventID=1000 or EventID=1001 or EventID=1019) and \
    TimeCreated[@SystemTime>=''@FROM@'']]]'; \
    try { $e = @(Get-WinEvent -LogName System -FilterXPath $q -Oldest -MaxEvents @STOPS@ \
    -ErrorAction Stop) } catch { if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') \
    { 'none' } else { 'not read: ' + $_.Exception.Message }; exit 0 }; \
    $c = [Globalization.CultureInfo]::InvariantCulture; \
    $e | ForEach-Object { '{0} event {1}: {2}' -f \
    $_.TimeCreated.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffffZ', $c), \
    $_.Id, $_.Properties[0].Value }";

/// The span a report reads Windows' record over ([`window`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Window {
    /// Its first microsecond since 1970, UTC.
    pub from: i64,
    /// Its last.
    pub to: i64,
    /// How it was chosen, for the file's head.
    pub rule: String,
}

/// `display-resets.txt` for `vm`, running where `running`: Windows' record of display driver
/// resets over the window around its last run ([`window`]).
pub fn report(vm: &Vm, running: bool) -> String {
    let w = around(vm, running);
    let root =
        std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    let dumps = root.join(r"LiveKernelReports\WATCHDOG");
    text(
        &w,
        &answer(&root, &bounded(EVENTS_QUERY, &w)),
        &answer(&root, &bounded(DUMPS_QUERY, &w)),
        (&dumps, &watchdog(&dumps, &w)),
        &answer(&root, &bounded(STOPS_QUERY, &w)),
    )
}

/// The window around the last run of `vm`, running where `running` ([`window`]), from an earlier
/// run on where its GPU was lost ([`from_a_loss`]).
pub(super) fn around(vm: &Vm, running: bool) -> Window {
    let log = vm.qemu_log();
    let (head, tail) = ends(&log);
    let written = std::fs::metadata(&log)
        .and_then(|m| m.modified())
        .ok()
        .and_then(micros);
    let now = micros(SystemTime::now()).unwrap_or(0);
    let w = window(&head, &tail, running, written, now);
    from_a_loss(w, &vm.logs_dir())
}

/// How a line goes that counts or tells a lost device: the library's degradation code.
const LOST: &str = "rt-device-lost";

/// `w`, open since the start of the oldest run in `logs`, the VM's kept logs, whose log's end tells
/// of a lost GPU: someone who starts the VM again after a loss and then makes the report has the
/// loss in an earlier log. The very first start's log, which is kept longest, is left out: what
/// the system wrote then is past looking through.
fn from_a_loss(w: Window, logs: &Path) -> Window {
    let lost = (1..=4).rev().find_map(|n| {
        let name = format!("qemu.{n}.log");
        let (head, tail) = ends(&logs.join(&name));
        let at = head_time(head.lines().next()?).or_else(|| head.lines().find_map(line_time))?;
        (tail.contains(LOST) && at - BEFORE < w.from).then_some((name, at))
    });
    match lost {
        Some((name, at)) => Window {
            from: at - BEFORE,
            rule: format!(
                "from a minute before the start of logs/{name}, whose run lost its GPU; the last \
                 run's own is {}",
                w.rule
            ),
            ..w
        },
        None => w,
    }
}

/// The first and the last [`END_BYTES`] of the file at `path` (all of it twice where it is no
/// longer), each as text; empty where it cannot be read.
pub(super) fn ends(path: &Path) -> (String, String) {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return (String::new(), String::new());
    };
    let mut head = Vec::new();
    let _ = f.by_ref().take(END_BYTES).read_to_end(&mut head);
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut tail = Vec::new();
    let from = SeekFrom::Start(len.saturating_sub(END_BYTES));
    if f.seek(from).is_ok() {
        let _ = f.read_to_end(&mut tail);
    }
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (text(&head), text(&tail))
}

/// The window around a VM's last run that its QEMU log, whose first lines are `head` and whose
/// last are `tail`, tells, as a report made at `now` (microseconds since 1970, UTC) reads it:
/// - it opens a minute before the run's start: the time the log's first line names, as a start
///   writes it (`reims-ctl <version> started <vm> at 2026-12-12 15:31:33 +0800`), else the
///   time of the run's first line that has one;
/// - it closes at `now` where the VM is `running`, else 10 minutes after the run's end: the
///   later of the time of its last line that has one and the log's last write, `written`; at
///   `now` at the latest;
/// - where the log names no time, it is the hour before `now`.
///
/// A line's time is the one QEMU's `-msg timestamp=on` and the library put before it
/// ([`line_time`]).
fn window(head: &str, tail: &str, running: bool, written: Option<i64>, now: i64) -> Window {
    let started = head.lines().next().and_then(head_time);
    let first = head.lines().find_map(line_time);
    let last = tail.lines().rev().find_map(line_time);
    let start = started.or(first);
    let from_why = if started.is_some() {
        "a minute before the run's start, which the log's head names"
    } else {
        "a minute before the run's first line with a time"
    };
    let end = if running { None } else { last.max(written) };
    let (to, to_why) = match end {
        _ if running => (now, "now: the VM runs"),
        Some(t) => (
            (t + AFTER).min(now),
            "10 minutes after the run's end, the later of its last line with a time and the \
             log's last write",
        ),
        None => (now, "now"),
    };
    match start {
        Some(t) => Window {
            from: t - BEFORE,
            to,
            rule: format!("from {from_why}, to {to_why}"),
        },
        None => Window {
            from: now - NO_TIME,
            to: now,
            rule: "the hour before this report: logs/qemu.log names no time".into(),
        },
    }
}

/// The time a reims-ctl start's line names, `reims-ctl <version> started <vm> at
/// 2026-12-12 15:31:33 +0800` (a local time and its offset), in microseconds since 1970, UTC.
pub(super) fn head_time(line: &str) -> Option<i64> {
    let rest = line.strip_prefix("reims-ctl ")?;
    let (_, at) = rest.split_once(" started ")?;
    let (_, when) = at.rsplit_once(" at ")?;
    let mut parts = when.trim().split(' ');
    let (date, time, zone) = (parts.next()?, parts.next()?, parts.next()?);
    let sign = match zone.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let digits = zone.get(1..)?;
    if parts.next().is_some() || digits.len() != 4 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let hours = digits[..2].parse::<i64>().ok()?;
    let minutes = digits[2..].parse::<i64>().ok()?;
    let offset = sign * (hours * 60 + minutes);
    Some((civil_secs(date, time)? - offset * 60) * MICROS)
}

/// The time a log line starts with, as QEMU's `-msg timestamp=on` and the library write it
/// before the line's text and a space: UTC, `2026-12-12T07:31:34.026882Z`, the fraction left
/// out where GLib, which writes QEMU's, has none. In microseconds since 1970.
pub(super) fn line_time(line: &str) -> Option<i64> {
    let (stamp, _) = line.split_once(' ')?;
    let (date, time) = stamp.strip_suffix('Z')?.split_once('T')?;
    let (time, fraction) = time.split_once('.').unwrap_or((time, ""));
    if fraction.len() > 9 || !fraction.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let us = format!("{fraction:0<6}")[..6].parse::<i64>().ok()?;
    Some(civil_secs(date, time)? * MICROS + us)
}

/// Seconds since 1970 of `date` (`2026-12-12`) and `time` (`07:31:34`), read as UTC.
fn civil_secs(date: &str, time: &str) -> Option<i64> {
    let num = |s: &str, at: usize, len: usize| -> Option<i64> {
        let part = s.get(at..at + len)?;
        if !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        part.parse().ok()
    };
    let (d, t) = (date.as_bytes(), time.as_bytes());
    let dashed = d.len() == 10 && d[4] == b'-' && d[7] == b'-';
    let coloned = t.len() == 8 && t[2] == b':' && t[5] == b':';
    if !dashed || !coloned {
        return None;
    }
    let (y, m, day) = (num(date, 0, 4)?, num(date, 5, 2)?, num(date, 8, 2)?);
    let (h, min, s) = (num(time, 0, 2)?, num(time, 3, 2)?, num(time, 6, 2)?);
    let fits = (1..=12).contains(&m) && (1..=31).contains(&day) && h < 24 && min < 60 && s < 61;
    fits.then(|| days_from_civil(y, m, day) * 86_400 + h * 3_600 + min * 60 + s)
}

/// Days since 1970-01-01 of the date `y`-`m`-`d` in the proleptic Gregorian calendar (Howard
/// Hinnant's `days_from_civil`).
pub(crate) fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `t`, microseconds since 1970, in UTC as the lines' times are written:
/// `2026-12-12T07:31:34.026882Z`.
pub(super) fn utc(t: i64) -> String {
    let (secs, us) = (t.div_euclid(MICROS), t.rem_euclid(MICROS));
    let (days, s) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, d) = civil_date(days);
    let (h, min, s) = (s / 3_600, s / 60 % 60, s % 60);
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{min:02}:{s:02}.{us:06}Z")
}

/// `t`, microseconds since 1970, as the System log's query compares an event's time with it:
/// UTC, to the millisecond, `2026-12-12T07:31:34.026Z`; rounded up where `up`, so a window's
/// bounds hold every event inside it.
fn query_time(t: i64, up: bool) -> String {
    let ms = if up {
        t.div_euclid(1_000) + i64::from(t.rem_euclid(1_000) != 0)
    } else {
        t.div_euclid(1_000)
    };
    let whole = utc(ms * 1_000);
    format!("{}Z", &whole[..whole.len() - 4])
}

/// `query`, [`EVENTS_QUERY`], [`DUMPS_QUERY`] or [`STOPS_QUERY`], over `w`.
fn bounded(query: &str, w: &Window) -> String {
    query
        .replace("@FROM@", &query_time(w.from, false))
        .replace("@TO@", &query_time(w.to, true))
        .replace("@KEPT@", &EVENTS_KEPT.to_string())
        .replace("@STOPS@", &STOPS_KEPT.to_string())
}

/// What Windows PowerShell under `root`, the Windows folder, which every Windows has, answers to
/// `query`, under [`EVENTS_LIMIT`]; `none` where it writes nothing.
fn answer(root: &Path, query: &str) -> String {
    let mut cmd = Command::new(root.join(r"System32\WindowsPowerShell\v1.0\powershell.exe"));
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", query]);
    let said = first_lines(run_limited(&mut cmd, EVENTS_LIMIT), "powershell");
    if said.is_empty() { "none".into() } else { said }
}

/// The files of `dir`, Windows' folder of live kernel dumps of display driver resets, last
/// written in `w`: each on a line, its time of last write in UTC as [`utc`] writes it, its size
/// and its name, oldest first, never what it holds; `none` where none is, with how many files
/// of other times it holds; a line saying why where it cannot be listed ([`unlisted`]).
fn watchdog(dir: &Path, w: &Window) -> String {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return unlisted(&e),
    };
    let mut inside = Vec::new();
    let mut others = 0;
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let at = meta.modified().ok().and_then(micros);
        match at {
            Some(at) if meta.is_file() && (w.from..=w.to).contains(&at) => {
                let name = entry.file_name().to_string_lossy().into_owned();
                inside.push((at, name, meta.len()));
            }
            _ if meta.is_file() => others += 1,
            _ => {}
        }
    }
    inside.sort();
    let mut lines: Vec<String> = inside
        .iter()
        .map(|(at, name, len)| format!("{} {len} bytes {name}", utc(*at)))
        .collect();
    if lines.is_empty() {
        lines.push("none".into());
    }
    if others > 0 {
        lines.push(format!("and {others} more, written at other times"));
    }
    lines.join("\n")
}

/// The line that says why the folder of dumps was not listed: where it is not there, Windows
/// wrote no dump there; where Windows refused the listing, it says so, as reims-ctl asks for no
/// other rights.
fn unlisted(e: &std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::NotFound => "none: the folder is not there".into(),
        std::io::ErrorKind::PermissionDenied => {
            format!("not listed: Windows refused this user its listing ({e})")
        }
        _ => format!("not listed: {e}"),
    }
}

/// `display-resets.txt`: its head, the window `w`, then `events`, the System log's resets,
/// `reports`, the Application log's of live kernel dumps, `dumps`, the listing of the folder
/// `dir`, and `stops`, the System log's stops of Windows.
fn text(
    w: &Window,
    events: &str,
    reports: &str,
    (dir, dumps): (&Path, &str),
    stops: &str,
) -> String {
    format!(
        "Windows' record of display driver resets around the VM's last run, to compare with the \
         times of logs/qemu.log's lines (UTC).\n\
         window: {} to {}, {}\n\n\
         == the System log's display driver resets (Display, event 4101)\n{events}\n\n\
         == the Application log's live kernel dumps (LiveKernelEvent; 141: an engine of the GPU \
         stopped responding and was reset, 117: the display driver was)\n{reports}\n\n\
         == live kernel dumps in {}, written in the window\n{dumps}\n\n\
         == the System log's first {STOPS_KEPT} records of a stop of Windows itself (a blue \
         screen) since the window opened, written at its next start (1000 and 1001: the stop code, 1019: a \
         driver that may have caused it)\n{stops}\n",
        utc(w.from),
        utc(w.to),
        w.rule,
        dir.display()
    )
}

/// `t` in microseconds since 1970; `None` before it.
fn micros(t: SystemTime) -> Option<i64> {
    let since = t.duration_since(SystemTime::UNIX_EPOCH).ok()?;
    i64::try_from(since.as_micros()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-12-12T07:31:34.026882Z, as QEMU stamped a line of a Windows host's log.
    const AT: i64 = 1_797_060_694_026_882;

    /// A time is written in UTC to the microsecond, as QEMU's `-msg timestamp=on` writes its
    /// lines' and the library its own; a line's time is read back with the fraction QEMU's GLib
    /// leaves out at a whole second, and with up to 9 digits; anything else is no time
    #[test]
    fn a_lines_time_is_utc_to_the_microsecond() {
        assert_eq!(utc(0), "1970-01-01T00:00:00.000000Z");
        assert_eq!(utc(AT), "2026-12-12T07:31:34.026882Z");
        assert_eq!(utc(-1), "1969-12-31T23:59:59.999999Z");
        assert_eq!(utc(951_782_400 * MICROS), "2000-02-29T00:00:00.000000Z");
        let qemu = "2026-12-12T07:31:34.026882Z qemu-system-x86_64.exe: warning: a warning";
        assert_eq!(line_time(qemu), Some(AT));
        let ours = format!("{} reims-vgpu INFO reims_vgpu::graphics: a line", utc(AT));
        assert_eq!(line_time(&ours), Some(AT));
        assert_eq!(line_time("2026-12-12T07:31:34Z x"), Some(AT - 26_882));
        assert_eq!(line_time("2026-12-12T07:31:34.0268829Z x"), Some(AT));
        for no in [
            "reims-vgpu: fatal: a death",
            "2026-12-12T07:31:34.026882 x",
            "2026-12-12 07:31:34.026882Z x",
            "2026-13-12T07:31:34Z x",
            "2026-12-12T24:00:00Z x",
            "2026-12-12T07:31:34.02688200001Z x",
            "1765524694.026 reims-vgpu INFO x: a line",
            "2026-12-12T07:31:34.026882Z",
        ] {
            assert_eq!(line_time(no), None, "{no}");
        }
    }

    /// A start's head line names its local time with its offset, which is read as UTC
    #[test]
    fn a_starts_head_names_its_time() {
        let head =
            "reims-ctl 2026-12-07.abc5591 started macos-sequoia at 2026-12-12 15:31:33 +0800";
        assert_eq!(head_time(head), Some(AT - 1_026_882));
        let west = "reims-ctl 0.1.0 started at at at 2026-12-11 23:31:33 -0800";
        assert_eq!(head_time(west), Some(AT - 1_026_882));
        for no in [
            "reims-ctl 0.1.0 started t at now",
            "reims-ctl 0.1.0 started t at 2026-12-12 15:31:33",
            "reims-ctl 0.1.0 started t at 2026-12-12 15:31:33 0800",
            "qemu 0.1.0 started t at 2026-12-12 15:31:33 +0800",
        ] {
            assert_eq!(head_time(no), None, "{no}");
        }
    }

    /// The window opens a minute before the run's start, which the log's head names, else its
    /// first line with a time; it closes 10 minutes after the run's end, the later of its last
    /// line with a time and the log's last write, at the report's time at the latest, or at the
    /// report's time where the VM runs; a log with no time gives the hour before the report
    #[test]
    fn the_window_spans_the_run_and_ten_minutes_after() {
        let s = MICROS;
        let head = "reims-ctl 2026-12-07.abc5591 started mac at 2026-12-12 15:31:33 +0800\n\
                    exec qemu-system-x86_64.exe \\\n  -msg timestamp=on\n----\n\
                    2026-12-12T07:31:34.026882Z qemu-system-x86_64.exe: warning: a warning\n";
        let start = AT - 1_026_882;
        let lost = utc(AT + 2_265 * s);
        let tail = format!(
            "reims-vgpu INFO x: an older library's line, with no time\n\
             {lost} reims-vgpu: the rt platform's device on a GPU was lost (rt-device-lost)\n\
             reims-vgpu: degradation counts: rt-device-lost 1\n"
        );
        let now = AT + 86_400 * s;
        let w = window(head, &tail, false, None, now);
        assert_eq!((w.from, w.to), (start - 60 * s, AT + 2_265 * s + 600 * s));
        assert_eq!(
            w.rule,
            "from a minute before the run's start, which the log's head names, to 10 minutes \
             after the run's end, the later of its last line with a time and the log's last write"
        );
        let later = AT + 3_000 * s;
        let w = window(head, &tail, false, Some(later), now);
        assert_eq!(w.to, later + 600 * s);
        let w = window(head, &tail, false, Some(later), later + 5 * s);
        assert_eq!(w.to, later + 5 * s, "never past the report");
        let w = window(head, &tail, true, Some(later), now);
        assert_eq!((w.from, w.to), (start - 60 * s, now));
        assert!(w.rule.ends_with("to now: the VM runs"), "{}", w.rule);
        let headless = head.split_once('\n').unwrap().1;
        let w = window(headless, &tail, false, None, now);
        assert_eq!(w.from, AT - 60 * s);
        let first = "from a minute before the run's first line with a time";
        assert!(w.rule.starts_with(first), "{}", w.rule);
        let w = window("", "", false, Some(later), now);
        assert_eq!((w.from, w.to), (now - 3_600 * s, now));
        assert_eq!(
            w.rule,
            "the hour before this report: logs/qemu.log names no time"
        );
    }

    #[test]
    fn the_window_reaches_back_to_an_earlier_run_that_lost_its_gpu() {
        let env = crate::testenv::Env::new("resets-back");
        let write = |name: &str, day: u32, end: &str| {
            let text = format!("reims-ctl 1 started mac at 2026-12-{day} 15:31:33 +0800\n{end}\n");
            std::fs::write(env.root.join(name), text).unwrap();
        };
        let last = Window {
            from: AT,
            to: AT + 600 * MICROS,
            rule: "from a, to b".into(),
        };
        write(
            "qemu.1.log",
            11,
            "reims-vgpu: degradation counts: rt-device-lost 3",
        );
        write("qemu.2.log", 10, "it ended well");
        assert_eq!(from_a_loss(last.clone(), &env.root.join("none")), last);
        let w = from_a_loss(last.clone(), &env.root);
        assert_eq!(utc(w.from), "2026-12-11T07:30:33.000000Z");
        assert_eq!(w.to, last.to);
        assert_eq!(
            w.rule,
            "from a minute before the start of logs/qemu.1.log, whose run lost its GPU; the last \
             run's own is from a, to b"
        );
    }

    /// The query reads the System log's events of Display with id 4101 between the window's
    /// bounds, to the millisecond outward, and prints no event's computer or user; it holds no
    /// double quote, which Windows' quoting of a process's arguments would escape
    #[test]
    fn the_events_query_reads_display_resets_in_the_window() {
        let w = Window {
            from: AT,
            to: AT + 1,
            rule: String::new(),
        };
        let q = bounded(EVENTS_QUERY, &w);
        assert!(
            q.contains(
                "$q = '*[System[Provider[@Name=''Display''] and (EventID=4101) and \
                 TimeCreated[@SystemTime>=''2026-12-12T07:31:34.026Z'' and \
                 @SystemTime<=''2026-12-12T07:31:34.027Z'']]]';"
            ),
            "{q}"
        );
        assert!(
            q.contains("-MaxEvents 100 ") && q.contains("'the newest 100 only'"),
            "{q}"
        );
        assert!(
            !q.contains('"') && !q.contains("@FROM@") && !q.contains("@KEPT@"),
            "{q}"
        );
        assert!(!q.contains("MachineName") && !q.contains("UserId"), "{q}");
    }

    /// The query for a hang of one GPU engine, which no event 4101 tells, reads the Application
    /// log's reports of live kernel dumps in the window, each dump once and none from before it,
    /// and prints a report's time, kind and file name alone; it holds no double quote either
    #[test]
    fn the_dumps_query_reads_engine_hangs_in_the_window() {
        let w = Window {
            from: AT,
            to: AT + 1,
            rule: String::new(),
        };
        let q = bounded(DUMPS_QUERY, &w);
        assert!(
            q.contains(
                "$q = '*[System[Provider[@Name=''Windows Error Reporting''] and (EventID=1001) \
                 and TimeCreated[@SystemTime>=''2026-12-12T07:31:34.026Z'' and \
                 @SystemTime<=''2026-12-12T07:31:34.027Z'']] and \
                 EventData[Data=''LiveKernelEvent'']]';"
            ) && q.contains("Parse('2026-12-12T07:31:34.026Z', $c)"),
            "{q}"
        );
        assert!(
            !q.contains('"') && !q.contains("@FROM@") && !q.contains("@TO@"),
            "{q}"
        );
        assert!(!q.contains("MachineName") && !q.contains("UserId"), "{q}");
    }

    /// The query for a stop of Windows reads the first records of one since the window opened, with
    /// no end, as Windows writes them at its next start, and prints a record's time,
    /// id and first value alone;
    /// it holds no double quote either
    #[test]
    fn the_stops_query_reads_blue_screens_since_the_run() {
        let w = Window {
            from: AT,
            to: AT + 1,
            rule: String::new(),
        };
        let q = bounded(STOPS_QUERY, &w);
        assert!(
            q.contains(
                "$q = '*[System[Provider[@Name=''Microsoft-Windows-WER-SystemErrorReporting''] \
                 and (EventID=1000 or EventID=1001 or EventID=1019) and \
                 TimeCreated[@SystemTime>=''2026-12-12T07:31:34.026Z'']]]';"
            ) && q.contains("-Oldest -MaxEvents 6 "),
            "{q}"
        );
        assert!(
            !q.contains('"') && !q.contains("@FROM@") && !q.contains("@STOPS@"),
            "{q}"
        );
        assert!(!q.contains("MachineName") && !q.contains("UserId"), "{q}");
    }

    /// The listing of the dumps' folder names each file last written in the window, with its
    /// time and size, oldest first, and counts the files of other times; it lists no folder, and
    /// says where there is none or it is refused
    #[test]
    fn the_dumps_listing_names_the_files_of_the_window() {
        let dir = std::env::temp_dir().join(format!("reims-ctl-watchdog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("WATCHDOG-20261212-0700")).unwrap();
        let s = MICROS;
        let w = Window {
            from: AT,
            to: AT + 600 * s,
            rule: String::new(),
        };
        assert_eq!(watchdog(&dir, &w), "none");
        let at = |t: i64| SystemTime::UNIX_EPOCH + Duration::from_micros(t as u64);
        for (name, len, t) in [
            ("WATCHDOG-20261212-0741.dmp", 7, AT + 500 * s),
            ("WATCHDOG-20261212-0735.dmp", 3, AT + 100 * s),
            ("WATCHDOG-20261211-0900.dmp", 5, AT - 86_000 * s),
        ] {
            let f = std::fs::File::create(dir.join(name)).unwrap();
            reims_restore::sys::set_len(&f, len).unwrap();
            f.set_modified(at(t)).unwrap();
        }
        let listed = watchdog(&dir, &w);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            listed,
            "2026-12-12T07:33:14.026882Z 3 bytes WATCHDOG-20261212-0735.dmp\n\
             2026-12-12T07:39:54.026882Z 7 bytes WATCHDOG-20261212-0741.dmp\n\
             and 1 more, written at other times"
        );
        assert_eq!(watchdog(&dir, &w), "none: the folder is not there");
        let refused = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert_eq!(
            unlisted(&refused),
            "not listed: Windows refused this user its listing (permission denied)"
        );
    }

    /// The file says what it is, the window and its rule, then each part under its title
    #[test]
    fn the_file_holds_the_window_and_its_parts() {
        let w = Window {
            from: AT,
            to: AT + 600 * MICROS,
            rule: "from a, to b".into(),
        };
        let dir = Path::new(r"C:\Windows\LiveKernelReports\WATCHDOG");
        assert_eq!(
            text(
                &w,
                "none",
                "2026-12-12T07:33:00.000000Z LiveKernelEvent 141: WATCHDOG-20261212-1533.dmp",
                (dir, "not listed: why"),
                "2026-12-12T07:40:12.000000Z event 1001: 0x0000007e (0x0, 0x0, 0x0, 0x0)"
            ),
            "Windows' record of display driver resets around the VM's last run, to compare with \
             the times of logs/qemu.log's lines (UTC).\n\
             window: 2026-12-12T07:31:34.026882Z to 2026-12-12T07:41:34.026882Z, from a, to b\n\
             \n\
             == the System log's display driver resets (Display, event 4101)\n\
             none\n\
             \n\
             == the Application log's live kernel dumps (LiveKernelEvent; 141: an engine of the \
             GPU stopped responding and was reset, 117: the display driver was)\n\
             2026-12-12T07:33:00.000000Z LiveKernelEvent 141: WATCHDOG-20261212-1533.dmp\n\
             \n\
             == live kernel dumps in C:\\Windows\\LiveKernelReports\\WATCHDOG, written in the \
             window\n\
             not listed: why\n\
             \n\
             == the System log's first 6 records of a stop of Windows itself (a blue screen) \
             since the window opened, written at its next start (1000 and 1001: the stop code, \
             1019: a driver that may have caused it)\n\
             2026-12-12T07:40:12.000000Z event 1001: 0x0000007e (0x0, 0x0, 0x0, 0x0)\n"
        );
    }
}
