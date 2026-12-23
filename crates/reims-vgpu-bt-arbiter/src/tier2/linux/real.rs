//! `reims-vgpu-bt-tier2 real --seconds N [--unblock] ROLE ...`: tier 3, on a machine with a real
//! adapter, as root. The roles:
//! - `take --arbiter PATH --dir DIR`: the arbiter's own binary takes the adapter and gives it
//!   back, once ended by SIGTERM and once by SIGKILL.
//! - `share --arbiter PATH --dir DIR --token HEX`: it takes the adapter; the host's stack links to
//!   an LE device through it and keeps the link while a scripted guest finds a BR/EDR device,
//!   pairs with it, and links to it again by the key; then the arbiter is told to stop, and each
//!   device hears its link end.
//! - `peer --token HEX`: those two devices, on another machine's adapter ([`super::peer`]).
//! - `serve --arbiter PATH --dir DIR --token HEX --user UID`: the arbiter as the service a virtual
//!   machine of the user's starts, the host keeping its LE device ([`super::serve`]).
//! - `mouse --token HEX`: that device and the LE mouse the virtual machine pairs, on another
//!   machine's adapter ([`super::mouse`]).
//!
//! The process that is started holds the adapter's state and nothing else: it reads the state,
//! runs the role in a process of its own, and once that has ended puts the state back and reads it
//! again. It ends the role at `N` seconds, or as soon as its standard input ends, which the job
//! holds open; so a job that is killed, and whose signals may not reach root's processes, ends it
//! too. The role's process, and the arbiter it starts, die with the process that started them, and
//! the kernel takes the adapter back as the arbiter's descriptors close.
//!
//! The lines name indexes, counts, times and statuses, and no address ([`air::hide`]); a
//! stranger's device is counted and nothing else of it is kept.

use std::fmt::Display;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use super::control::{ANSWER_MS, Control};
use super::stream::Stream;
use super::{mouse, peer, serve, sys};
use crate::ends;
use crate::hci::{self, Event as Hci, u8_at};
use crate::tier2::air::{self, Found, Key, Token};
use crate::tier2::figures;
use crate::tier2::guest;
use crate::tier2::mgmt::{self, Event, Info, Op};
use crate::tier2::peers;

/// How the command line goes.
const USAGE: &str = "usage: reims-vgpu-bt-tier2 real --seconds N [--unblock] \
     take|share|peer|serve|mouse [--arbiter PATH --dir DIR] [--token HEX] [--user UID]";
/// A second, in nanoseconds.
pub(super) const SECOND: u64 = 1_000_000_000;
/// How long the host's device is looked for: the other machine's job may start later, in
/// nanoseconds.
const PEER_NS: u64 = 300 * SECOND;
/// The frames sent and taken back on the guest's link after its pairing, and after its second
/// connect.
const FRAMES: [u32; 2] = [200, 50];

/// Prints a line, its addresses hidden. A reader that has gone is no error: what is left to undo
/// is undone all the same.
pub fn say(what: impl Display) {
    let _ = writeln!(io::stdout(), "AIR {}", air::hide(&what.to_string()));
}

/// Milliseconds from `a` to `b`, both in nanoseconds.
fn ms(a: u64, b: u64) -> u64 {
    b.saturating_sub(a).checked_div(1_000_000).unwrap_or(0)
}

/// What the command line gives.
#[derive(Clone, Debug, Default)]
pub(super) struct Args {
    role: String,
    seconds: u64,
    unblock: bool,
    pub(super) arbiter: PathBuf,
    pub(super) dir: PathBuf,
    pub(super) token: Option<Token>,
    /// The user whose virtual machine is served.
    pub(super) user: Option<u32>,
    /// The adapter: the role's process alone is given it.
    index: Option<u16>,
    /// Whether the host's Bluetooth service runs, as the role's process is told.
    service: bool,
}

/// The command line read, where it is as [`USAGE`] says.
fn read_args(given: &[String]) -> Option<Args> {
    let mut args = Args::default();
    let mut given = given.iter();
    while let Some(a) = given.next() {
        match a.as_str() {
            "--seconds" => args.seconds = given.next()?.parse().ok()?,
            "--unblock" => args.unblock = true,
            "--arbiter" => args.arbiter = PathBuf::from(given.next()?),
            "--dir" => args.dir = PathBuf::from(given.next()?),
            "--token" => args.token = Some(Token::parse(given.next()?)?),
            "--user" => args.user = Some(given.next()?.parse().ok()?),
            "--index" => args.index = Some(given.next()?.parse().ok()?),
            "--service" => args.service = true,
            role @ ("take" | "share" | "peer" | "serve" | "mouse") => args.role = role.to_owned(),
            _ => return None,
        }
    }
    let files = args.arbiter.is_absolute() && args.dir.is_absolute();
    let whole = match args.role.as_str() {
        "take" => files,
        "share" => files && args.token.is_some(),
        "serve" => files && args.token.is_some() && args.user.is_some(),
        "peer" | "mouse" => args.token.is_some(),
        _ => false,
    };
    (whole && (args.seconds > 0 || args.index.is_some())).then_some(args)
}

/// Runs the state's holder, or the role where the holder started this process.
pub fn main(given: &[String]) -> ExitCode {
    let Some(args) = read_args(given) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let done = match args.index {
        None => hold(&args, given),
        Some(index) => {
            let ran = match args.role.as_str() {
                "take" => take(&args, index),
                "share" => share(&args, index),
                "serve" => serve::run(&args, index),
                role => args
                    .token
                    .ok_or_else(|| "no token".to_owned())
                    .and_then(|t| match role {
                        "mouse" => mouse::run(index, t),
                        _ => peer::run(index, t),
                    }),
            };
            let word = if ran.is_ok() { "PASS" } else { "FAIL" };
            say(format!(
                "{word} {}: {}",
                args.role,
                ran.as_ref().unwrap_or_else(|e| e)
            ));
            ran.is_ok()
        }
    };
    if done {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// The holder: the adapter's state, read, kept and put back.

/// The adapter's state.
#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    /// The controllers, by index.
    indexes: Vec<u16>,
    /// Whether the adapter is powered.
    powered: bool,
    /// Its links.
    links: usize,
    /// Whether it is blocked, by software and by a switch.
    blocked: [bool; 2],
    /// Whether the host's Bluetooth service runs.
    service: bool,
}

/// The file of adapter `index`'s software block, where it has one.
fn block_file(index: u16) -> Option<PathBuf> {
    let dir = format!("/sys/class/bluetooth/hci{index}");
    fs::read_dir(dir).ok()?.find_map(|e| {
        let e = e.ok()?;
        let rfkill = e.file_name().to_string_lossy().starts_with("rfkill");
        rfkill.then(|| e.path().join("soft"))
    })
}

/// Whether the file at `path` says 1.
fn is_set(path: &Path) -> bool {
    fs::read_to_string(path).is_ok_and(|t| t.trim() == "1")
}

/// Adapter `index`'s state now.
fn state(index: u16) -> Result<State, String> {
    let (mut control, indexes) = Control::open().map_err(|e| format!("mgmt: {e}"))?;
    let info = read_info(&mut control, index)?;
    let links = control
        .call(Op::GetConnections, index, &[], ANSWER_MS)
        .map(|r| mgmt::connections(&r).len());
    let soft = block_file(index);
    let service = Command::new("systemctl")
        .args(["is-active", "--quiet", "bluetooth.service"])
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("systemctl: {e}"))?
        .success();
    let powered = info.current & mgmt::POWERED != 0;
    Ok(State {
        indexes,
        powered,
        // One that is off answers Not Powered: it has no link.
        links: if powered { links? } else { 0 },
        blocked: [
            soft.as_deref().is_some_and(is_set),
            soft.is_some_and(|s| is_set(&s.with_file_name("hard"))),
        ],
        service,
    })
}

/// Controller `index`'s information.
pub(super) fn read_info(control: &mut Control, index: u16) -> Result<Info, String> {
    let returns = control.call(Op::ReadInfo, index, &[], ANSWER_MS)?;
    mgmt::info(&returns).ok_or_else(|| format!("hci{index}: its information is short"))
}

/// Reads the state, runs the role, puts the state back: whether the role passed and the state is
/// what it was.
fn hold(args: &Args, given: &[String]) -> bool {
    let start = sys::now();
    let lines = sys::kernel_lines().len();
    let before = ends::chosen_real(None)
        .map_err(|e| e.to_string())
        .and_then(|(i, _)| state(i).map(|s| (i, s)));
    let (index, before) = match before {
        Ok(b) => b,
        Err(e) => {
            say(format!("NOT RUN {}: {e}", args.role));
            return false;
        }
    };
    say(format!("BEFORE hci{index} {before:?}"));
    if let Some(why) = unfit(&before, index, args) {
        say(format!("NOT RUN {}: {why}", args.role));
        return false;
    }
    if args.role == "serve" {
        let there = serve::there();
        if !there.is_empty() {
            say(format!("NOT RUN serve: there already: {there:?}"));
            return false;
        }
    }
    if before.blocked[0] {
        say(format!("unblocking hci{index}: {:?}", block(index, false)));
    }
    let passed = run_role(args, given, index, before.service, start);
    let cleared = args.role != "serve" || serve::clear();
    // The arbiter's own files: the records of the run's keys, and the socket.
    let _ = fs::remove_dir_all(args.dir.join("state"));
    let _ = fs::remove_file(args.dir.join("guests"));
    let back = put_back(index, &before);
    for line in sys::kernel_lines()
        .iter()
        .skip(lines)
        .filter(|l| l.contains("Bluetooth"))
        .take(60)
    {
        say(format!("KERNEL {line}"));
    }
    passed && cleared && back
}

/// Why the machine is not one to run on, where it is not.
fn unfit(before: &State, index: u16, args: &Args) -> Option<&'static str> {
    if before.indexes != [index] {
        Some("it has other controllers")
    } else if before.links > 0 {
        Some("the adapter has a link")
    } else if before.blocked[1] {
        Some("the adapter is switched off by a switch")
    } else if before.blocked[0] && !args.unblock {
        Some("the adapter is switched off by software, and --unblock is not given")
    } else if before.service && args.role != "take" {
        Some("the host's Bluetooth service runs, and would keep what it hears")
    } else if before.powered && matches!(args.role.as_str(), "peer" | "mouse") {
        Some("the adapter is powered")
    } else {
        None
    }
}

/// Runs the role in a process of its own until it ends, its time is up or the job is gone:
/// whether it passed.
fn run_role(args: &Args, given: &[String], index: u16, service: bool, start: u64) -> bool {
    let mut role = Command::new("/proc/self/exe");
    role.arg("real")
        .args(given)
        .args(["--index", &index.to_string()])
        .stdin(Stdio::null());
    if service {
        role.arg("--service");
    }
    dies_with_us(&mut role);
    let mut child = match role.spawn() {
        Ok(c) => c,
        Err(e) => {
            say(format!("NOT RUN {}: {e}", args.role));
            return false;
        }
    };
    let end = start.saturating_add(args.seconds.saturating_mul(SECOND));
    let why = loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {}
            Err(e) => break format!("the role's process: {e}"),
        }
        if sys::now() >= end {
            break format!("its {} s are up", args.seconds);
        }
        if job_gone() {
            break "the job is gone".to_owned();
        }
    };
    let _ = child.kill();
    let _ = child.wait();
    say(format!("FAIL {}: ended here, {why}", args.role));
    false
}

/// Whether standard input has ended, waiting for a fifth of a second.
fn job_gone() -> bool {
    let mut stdin = io::stdin();
    match sys::readable(stdin.as_raw_fd(), 200) {
        Ok(true) => !matches!(stdin.read(&mut [0u8; 64]), Ok(n) if n > 0),
        Ok(false) => false,
        Err(_) => true,
    }
}

/// Has the kernel kill `command`'s process once this one ends, however it ends.
fn dies_with_us(command: &mut Command) {
    // SAFETY: the closure runs in the child between fork and exec, and calls prctl alone, which
    // is async-signal-safe and takes no pointer here.
    unsafe {
        command.pre_exec(|| {
            let signal = libc::c_ulong::try_from(libc::SIGKILL).unwrap_or(9);
            if libc::prctl(libc::PR_SET_PDEATHSIG, signal) == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        });
    }
}

/// Blocks or unblocks adapter `index` by its own switch in sysfs, no other radio's.
fn block(index: u16, on: bool) -> io::Result<()> {
    let file = block_file(index).ok_or(io::ErrorKind::NotFound)?;
    fs::write(file, if on { "1" } else { "0" })
}

/// Puts the adapter back as `before` had it, trying for 20 s: whether it is.
fn put_back(index: u16, before: &State) -> bool {
    let end = sys::now().saturating_add(20 * SECOND);
    let mut last = Err("not read".to_owned());
    while last.as_ref() != Ok(before) && sys::now() < end {
        std::thread::sleep(Duration::from_millis(500));
        last = state(index);
        let Ok(now) = &last else { continue };
        // Its service powers it itself.
        if now.powered != before.powered && !before.service {
            let _ = set_powered(index, before.powered);
        }
        if now.blocked[0] != before.blocked[0] && now.powered == before.powered {
            let _ = block(index, before.blocked[0]);
        }
    }
    say(format!("AFTER hci{index} {last:?}"));
    let same = last.as_ref() == Ok(before);
    say(if same {
        "BACK the adapter is as it was"
    } else {
        "NOT BACK the adapter is not as it was"
    });
    same
}

/// Powers controller `index` on or off.
fn set_powered(index: u16, on: bool) -> Result<(), String> {
    let (mut control, _) = Control::open().map_err(|e| format!("mgmt: {e}"))?;
    control.call(Op::SetPowered, index, &[u8::from(on)], 30_000)?;
    Ok(())
}

// The roles that run the arbiter.

/// The arbiter's binary, running, and what mgmt tells of R and H.
#[derive(Debug)]
struct Shared {
    arbiter: Child,
    control: Control,
    r: u16,
    h: u16,
    /// H's address, which is R's.
    address: [u8; 6],
}

/// Starts the arbiter's binary over adapter `r`, which is up, with no index given, and has H
/// powered, by the host's Bluetooth service or else here as the service would.
fn start(args: &Args, r: u16) -> Result<Shared, String> {
    let (mut control, _) = Control::open().map_err(|e| format!("mgmt: {e}"))?;
    if !args.service {
        control.call(Op::SetPowered, r, &[1], 30_000)?;
    }
    let real = read_info(&mut control, r)?;
    if real.current & mgmt::POWERED == 0 {
        return Err("R is not powered before the arbiter starts".into());
    }
    let records = args.dir.join("state");
    fs::create_dir_all(&records).map_err(|e| format!("the state directory: {e}"))?;
    let from = control.mark();
    let began = sys::now();
    let mut command = Command::new(&args.arbiter);
    command
        .arg("--guests")
        .arg(args.dir.join("guests"))
        .env("STATE_DIRECTORY", &records)
        .stdin(Stdio::null())
        .stderr(Stdio::piped());
    dies_with_us(&mut command);
    let mut arbiter = command.spawn().map_err(|e| format!("the arbiter: {e}"))?;
    let lines = follow(&mut arbiter);
    let h = loop {
        let line = lines
            .recv_timeout(Duration::from_secs(40))
            .map_err(|_| "the arbiter ended or said nothing for 40 s")?;
        if let Some(h) = line
            .split_once(&format!("R is hci{r}, H is hci"))
            .and_then(|(_, rest)| rest.split(',').next()?.parse().ok())
        {
            break h;
        }
    };
    let mut when = |what: &str, i: u16, e: &dyn Fn(&Event) -> bool| {
        let at = control
            .wait(from, 30_000, |on, event| on == i && e(event))
            .and_then(|at| control.at(at))
            .ok_or_else(|| format!("{what}: not within 30 s"))?;
        Ok::<u64, String>(ms(began, at.stamp))
    };
    let taken = when("R's going", r, &|e| *e == Event::IndexRemoved)?;
    let added = when("H's coming", h, &|e| *e == Event::IndexAdded)?;
    let on = |e: &Event| matches!(e, Event::NewSettings(s) if s & mgmt::POWERED != 0);
    let powered = if args.service {
        let at = when("H powered by the host's Bluetooth service", h, &on)?;
        format!("powered by the host's service at {at} ms")
    } else {
        control.call(Op::SetLe, h, &[1], ANSWER_MS)?;
        control.call(Op::SetSsp, h, &[1], ANSWER_MS)?;
        control.call(Op::SetPowered, h, &[1], 30_000)?;
        format!("powered here at {} ms", ms(began, sys::now()))
    };
    let virtual_one = read_info(&mut control, h)?;
    if virtual_one.address != real.address {
        return Err("H's address is not R's".into());
    }
    say(format!(
        "TAKEN R hci{r} was up and went at {taken} ms; H hci{h} came at {added} ms with R's \
         address, {powered}"
    ));
    Ok(Shared {
        arbiter,
        control,
        r,
        h,
        address: real.address,
    })
}

/// The arbiter's lines, each also said as it comes.
fn follow(arbiter: &mut Child) -> Receiver<String> {
    let (tx, rx) = mpsc::channel();
    if let Some(err) = arbiter.stderr.take() {
        #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
        let _ = std::thread::Builder::new()
            .name("t3-lines".into())
            .spawn(move || {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    say(format!("A {line}"));
                    let _ = tx.send(line);
                }
            });
    }
    rx
}

impl Shared {
    /// Ends the arbiter by `signal` and waits for R to come back, powered where the host's
    /// Bluetooth service runs: the times.
    fn end(&mut self, signal: libc::c_int, service: bool) -> Result<String, String> {
        let from = self.control.mark();
        let began = sys::now();
        let pid = libc::pid_t::try_from(self.arbiter.id()).map_err(|e| e.to_string())?;
        // SAFETY: kill takes two ints; `pid` is this process's own child, not waited for yet, so
        // the number is still its own.
        if unsafe { libc::kill(pid, signal) } != 0 {
            return Err(format!("the signal: {}", io::Error::last_os_error()));
        }
        let _ = self.arbiter.wait();
        let (r, h) = (self.r, self.h);
        let mut when = |what: &str, i: u16, e: &dyn Fn(&Event) -> bool| {
            let at = self
                .control
                .wait(from, 30_000, |on, event| on == i && e(event))
                .and_then(|at| self.control.at(at))
                .ok_or_else(|| format!("{what}: not within 30 s"))?;
            Ok::<u64, String>(ms(began, at.stamp))
        };
        let gone = when("H's going", h, &|e| *e == Event::IndexRemoved)?;
        let back = when("R's coming back", r, &|e| *e == Event::IndexAdded)?;
        let mut told = format!("signal {signal}: H went at {gone} ms, R came back at {back} ms");
        if service {
            let on = |e: &Event| matches!(e, Event::NewSettings(s) if s & mgmt::POWERED != 0);
            let at = when("R powered by the host's Bluetooth service", r, &on)?;
            told.push_str(&format!(", powered by the host's service at {at} ms"));
        }
        Ok(told)
    }
}

/// The role `take`.
fn take(args: &Args, r: u16) -> Result<String, String> {
    let mut told = Vec::new();
    for signal in [libc::SIGTERM, libc::SIGKILL] {
        let mut shared = start(args, r)?;
        std::thread::sleep(Duration::from_secs(5));
        told.push(shared.end(signal, args.service)?);
    }
    Ok(told.join("; "))
}

/// The role `share`.
fn share(args: &Args, r: u16) -> Result<String, String> {
    let token = args.token.ok_or("no token")?;
    let mut shared = start(args, r)?;
    let (device, tried) = link(shared.address, token)?;
    let linked = sys::now();
    let reports = listen(device)?;
    let mut got: Vec<(u64, u32)> = Vec::new();
    std::thread::sleep(Duration::from_secs(10));
    got.extend(reports.try_iter());
    let alone = air::reports(&got, linked, sys::now());
    say(format!(
        "HOST LINK up at try {tried}; alone for 10 s: {}",
        text(&alone)
    ));
    let began = sys::now();
    let guest = play(&args.dir.join("guests"), token);
    let ended = sys::now();
    std::thread::sleep(Duration::from_secs(1));
    got.extend(reports.try_iter());
    let beside = air::reports(&got, began, ended);
    say(format!(
        "HOST LINK beside the guest for {} ms: {}",
        ms(began, ended),
        text(&beside)
    ));
    let mut guest = guest?;
    let connections = shared
        .control
        .call(Op::GetConnections, shared.h, &[], ANSWER_MS)
        .map(|c| mgmt::connections(&c).len())?;
    let given_back = shared.end(libc::SIGTERM, args.service)?;
    let guest_ended = guest.ends_within(5000);
    say(format!(
        "GIVEN BACK {given_back}; the guest's stream ended {guest_ended}"
    ));
    let kept = connections == 1 && beside.lost == 0 && alone.lost == 0 && beside.came > 0;
    if !kept {
        return Err(format!(
            "the host's device was not kept: {connections} links on H, {}",
            text(&beside)
        ));
    }
    if !guest_ended {
        return Err("the guest's stream did not end with the arbiter".into());
    }
    Ok("the host kept its device while the guest paired one, and the adapter came back".into())
}

/// A stretch of reports in words.
pub(super) fn text(r: &air::Reports) -> String {
    format!(
        "{} reports, {} lost, at most {} ms with none",
        r.came,
        r.lost,
        ms(0, r.quiet)
    )
}

/// The host's link to its device through H, as BlueZ opens one, tried until the device is on the
/// air: its ATT channel, and at which try it came.
fn link(local: [u8; 6], token: Token) -> Result<(fs::File, u32), String> {
    let end = sys::now().saturating_add(PEER_NS);
    for tried in 1.. {
        match sys::att(local, token.address(), mgmt::LE_RANDOM) {
            Ok(f) => return Ok((f, tried)),
            Err(e) if sys::now() >= end => {
                return Err(format!("the host's device: not linked, {e}"));
            }
            Err(_) => std::thread::sleep(Duration::from_secs(1)),
        }
    }
    Err("the host's device: not linked".into())
}

/// The reports that come on `device`, each with when, until the link ends.
pub(super) fn listen(mut device: fs::File) -> Result<Receiver<(u64, u32)>, String> {
    let (tx, rx) = mpsc::channel();
    #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
    std::thread::Builder::new()
        .name("t3-reports".into())
        .spawn(move || {
            let mut buf = [0u8; 512];
            while let Ok(n) = device.read(&mut buf) {
                let report = air::report_number(buf.get(..n).unwrap_or(&[]));
                if n == 0 || report.is_some_and(|r| tx.send((sys::now(), r)).is_err()) {
                    return;
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(rx)
}

// The guest.

/// Waits at most `ms` milliseconds for an event `done` takes, answering what pairing asks on the
/// way: the event, and whether a new pairing was asked for meanwhile.
fn until(
    s: &mut Stream,
    key: &mut Option<Key>,
    wait: u64,
    what: &str,
    done: impl Fn(&Hci) -> bool,
) -> Result<(Hci, bool), String> {
    let end = sys::now().saturating_add(wait.saturating_mul(1_000_000));
    let mut asked = false;
    while sys::now() < end {
        let packet = s.next(100).map_err(|e| format!("{what}: {e}"))?;
        let Some(event) = packet.and_then(|p| p.event()) else {
            continue;
        };
        asked |= event.code == hci::IO_CAPABILITY_REQUEST;
        s.pair(&event, key, false)?;
        if done(&event) {
            return Ok((event, asked));
        }
    }
    Err(format!("{what}: not within {wait} ms"))
}

/// The guest's part, over its stream from the arbiter's socket at `path`: it scans, finds its
/// device, pairs, sends frames and has them back, lets the link go, and links again by the key.
fn play(path: &Path, token: Token) -> Result<Stream, String> {
    let socket = UnixStream::connect(path).map_err(|e| format!("the guests' socket: {e}"))?;
    let mut s = Stream::new(OwnedFd::from(socket)).map_err(|e| e.to_string())?;
    s.send(&guest::hello(peers::IDENTITY))?;
    s.command(hci::RESET, &[])?;
    s.command(0x0c01, &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xbf, 0x3d])?;
    s.command(0x2001, &guest::LE_MASK)?;
    s.command(0x0c56, &[1])?;
    s.command(0x0c45, &[2])?;
    s.command(0x200b, &guest::PASSIVE_SCAN)?;
    s.command(0x200c, &[1, 0])?;
    let mut key = None;
    let found = find(&mut s, &mut key, token)?;
    let handle = connect(&mut s, &mut key, &found, true)?;
    frames(&mut s, handle, token, FRAMES[0])?;
    s.command(0x0406, &[handle.to_le_bytes().as_slice(), &[0x13]].concat())?;
    until(&mut s, &mut key, 10_000, "the link's end", |e| {
        e.code == hci::DISCONNECTION_COMPLETE && hci::handle_at(&e.params, 1) == handle
    })?;
    let handle = connect(&mut s, &mut key, &found, false)?;
    frames(&mut s, handle, token, FRAMES[1])?;
    Ok(s)
}

/// The guest's device, in at most three inquiries of 10 s. The devices a scan hears meanwhile are
/// counted.
fn find(s: &mut Stream, key: &mut Option<Key>, token: Token) -> Result<Found, String> {
    let began = sys::now();
    let mut heard = 0u32;
    for tried in 1..=3u32 {
        s.command(0x0401, &[air::IAC.as_slice(), &[8, 0]].concat())?;
        loop {
            let (event, _) = until(s, key, 20_000, "the inquiry", |e| {
                matches!(e.code, 0x01 | 0x2f) || is_report(e)
            })?;
            if is_report(&event) {
                heard = heard.saturating_add(1);
            } else if let Some(found) = Found::read(&event, token) {
                s.command(0x0402, &[])?;
                s.command(0x200c, &[0, 0])?;
                say(format!(
                    "GUEST found its device in inquiry {tried}, {} ms; its scan heard {heard} \
                     advertisements beside it",
                    ms(began, sys::now())
                ));
                return Ok(found);
            } else if event.code == 0x01 {
                break;
            }
        }
    }
    Err("the guest's device: not found in three inquiries".into())
}

/// Whether `event` is an LE advertising report, legacy or extended.
fn is_report(event: &Hci) -> bool {
    event.code == hci::LE_META && matches!(u8_at(&event.params, 0), 0x02 | 0x0d)
}

/// Links to `found`, authenticates, by a new pairing where `new` and else by the key, and
/// encrypts: the link.
fn connect(s: &mut Stream, key: &mut Option<Key>, found: &Found, new: bool) -> Result<u16, String> {
    let began = sys::now();
    s.command(0x0405, &found.create())?;
    let (event, _) = until(s, key, 30_000, "the connection", |e| {
        e.code == hci::CONNECTION_COMPLETE
    })?;
    succeeded("the connection", &event)?;
    let up = sys::now();
    let handle = hci::handle_at(&event.params, 1);
    let of_link = |e: &Hci, code: u8| e.code == code && hci::handle_at(&e.params, 1) == handle;
    s.command(0x0411, &handle.to_le_bytes())?;
    let (event, asked) = until(s, key, 40_000, "the authentication", |e| {
        of_link(e, hci::AUTHENTICATION_COMPLETE)
    })?;
    succeeded("the authentication", &event)?;
    if asked != new || key.is_none() {
        return Err(format!(
            "the authentication: a new pairing asked for {asked}, a key kept {}",
            key.is_some()
        ));
    }
    let known = sys::now();
    s.command(0x0413, &[handle.to_le_bytes().as_slice(), &[1]].concat())?;
    let (event, _) = until(s, key, 10_000, "the encryption", |e| {
        of_link(e, hci::ENCRYPTION_CHANGE)
    })?;
    succeeded("the encryption", &event)?;
    if u8_at(&event.params, 3) == 0 {
        return Err("the encryption: off".into());
    }
    say(format!(
        "GUEST linked in {} ms, {} in {} ms, encrypted in {} ms",
        ms(began, up),
        if new { "paired" } else { "known by its key" },
        ms(up, known),
        ms(known, sys::now())
    ));
    Ok(handle)
}

/// An error where `event`, whose first parameter is its status, tells of a failure.
fn succeeded(what: &str, event: &Hci) -> Result<(), String> {
    match u8_at(&event.params, 0) {
        0 => Ok(()),
        status => Err(format!("{what}: status {status:#04x}")),
    }
}

/// Sends `n` numbered frames on `handle`, each once the last has come back, and tells how long
/// they took.
fn frames(s: &mut Stream, handle: u16, token: Token, n: u32) -> Result<(), String> {
    let mut times = Vec::new();
    for seq in 0..n {
        let sent = sys::now();
        s.send(&air::acl(handle, &token.frame(seq)))?;
        let end = sent.saturating_add(3 * SECOND);
        loop {
            let packet = s.next(100)?;
            let back = packet
                .as_ref()
                .and_then(|p| p.data().map(|(h, f)| (p.at, h, token.number(f))));
            if let Some((at, h, number)) = back {
                if h != handle || number != Some(seq) {
                    return Err(format!("frame {seq}: something else came back"));
                }
                times.push(at.saturating_sub(sent));
                break;
            }
            if sys::now() >= end {
                return Err(format!("frame {seq}: not back within 3 s"));
            }
        }
    }
    let Some(spread) = figures::spread(&times) else {
        return Ok(());
    };
    say(format!(
        "GUEST frames {n} of {n} back, p50 {} us, p99 {} us, longest {} us",
        figures::us(spread.p50),
        figures::us(spread.p99),
        figures::us(spread.max)
    ));
    Ok(())
}
