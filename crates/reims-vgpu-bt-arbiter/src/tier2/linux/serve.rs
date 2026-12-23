//! The role `serve` of tier 3: the arbiter as the service reims-ctl installs, for a virtual
//! machine of an ordinary user's on this machine, while the host keeps an LE device of its own.
//!
//! The socket unit and the service are transient ones, which systemd keeps in /run alone, with
//! the properties of the installed units but three: the program is a copy in /run, its state is
//! in a runtime directory, and nothing is enabled. The virtual machine's first packet starts the
//! service; the role then has the host's stack take the virtual adapter up and link to the host's
//! device, as a host's Bluetooth service does with a device it knows, and counts its reports until
//! the job makes the file `done`.
//!
//! The units and their files are the state's holder's to remove ([`clear`]), however the role
//! ended.

use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Duration;

use super::control::{ANSWER_MS, Control};
use super::real::{Args, SECOND, listen, read_info, say, text};
use super::sys;
use crate::ends;
use crate::tier2::air;
use crate::tier2::mgmt::{self, Event, Op};

/// The units' name, the installed ones'.
const NAME: &str = "reims-vgpu-bt-arbiter";
/// The guests' socket, and its directory, which systemd makes and does not remove.
const SOCKET: &str = reims_vgpu_wireless::bluetooth::sharing::SOCKET;
const SOCKET_DIR: &str = "/run/reims-vgpu-bt-arbiter";
/// Where the program's copy is.
const PROGRAM_DIR: &str = "/run/rvg-bt-h2";
/// The service's state, under /run.
const STATE: &str = "rvg-bt-h2-state";
/// The time between two lines on the host's device.
const LINE_NS: u64 = 20 * SECOND;

/// The service's properties, as the installed unit has them, its state's directory apart.
const PROPERTIES: [&str; 15] = [
    "StartLimitIntervalSec=60",
    "StartLimitBurst=5",
    "Type=notify",
    "RuntimeDirectory=rvg-bt-h2-state",
    "RuntimeDirectoryMode=0700",
    "CapabilityBoundingSet=CAP_NET_ADMIN",
    "NoNewPrivileges=yes",
    "DevicePolicy=closed",
    "DeviceAllow=/dev/vhci rw",
    "DeviceAllow=/dev/rfkill rw",
    "RestrictAddressFamilies=AF_UNIX AF_BLUETOOTH",
    "ProtectSystem=strict",
    "ProtectHome=yes",
    "PrivateTmp=yes",
    "Environment=STATE_DIRECTORY=/run/rvg-bt-h2-state",
];

/// Runs systemctl with `args`, its words kept to itself: whether it succeeded.
fn systemctl(args: &[&str]) -> bool {
    Command::new("systemctl")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// What there is of the service on this machine, installed or left by a run.
pub(super) fn there() -> Vec<String> {
    let mut found = Vec::new();
    for unit in ["socket", "service"] {
        let unit = format!("{NAME}.{unit}");
        let state = Command::new("systemctl")
            .args(["show", "--property=LoadState", "--value", &unit])
            .stdin(Stdio::null())
            .output();
        let state = state.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
        if state.as_deref().unwrap_or("unknown") != "not-found" {
            found.push(unit);
        }
    }
    let state = format!("/run/{STATE}");
    for path in [SOCKET_DIR, PROGRAM_DIR, &state] {
        if Path::new(path).exists() {
            found.push(path.to_owned());
        }
    }
    found
}

/// Stops the units and removes every file of theirs: whether none is left.
pub(super) fn clear() -> bool {
    let (socket, service) = (format!("{NAME}.socket"), format!("{NAME}.service"));
    systemctl(&["stop", &socket, &service]);
    systemctl(&["reset-failed", &socket, &service]);
    let _ = fs::remove_file(SOCKET);
    let _ = fs::remove_dir(SOCKET_DIR);
    let _ = fs::remove_dir_all(PROGRAM_DIR);
    let _ = fs::remove_dir_all(format!("/run/{STATE}"));
    let left = there();
    say(if left.is_empty() {
        "UNITS none is left, and no file of theirs".to_owned()
    } else {
        format!("UNITS LEFT {left:?}")
    });
    left.is_empty()
}

/// Makes the program's copy, and the two units, the socket listening for the user `user` alone.
fn make(arbiter: &Path, user: u32) -> Result<(), String> {
    let program = format!("{PROGRAM_DIR}/{NAME}");
    let mode = |path: &str| fs::set_permissions(path, fs::Permissions::from_mode(0o755));
    fs::create_dir(PROGRAM_DIR)
        .and_then(|()| mode(PROGRAM_DIR))
        .and_then(|()| fs::copy(arbiter, &program))
        .and_then(|_| mode(&program))
        .map_err(|e| format!("the program's copy: {e}"))?;
    let mut command = Command::new("systemd-run");
    command.args(["--quiet", &format!("--unit={NAME}")]);
    for p in [
        format!("ListenStream={SOCKET}"),
        "FileDescriptorName=guests".into(),
        format!("SocketUser={user}"),
        "SocketMode=0600".into(),
        "RemoveOnStop=yes".into(),
    ] {
        command.arg(format!("--socket-property={p}"));
    }
    for p in PROPERTIES {
        command.arg(format!("--property={p}"));
    }
    let made = command
        .arg(&program)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("systemd-run: {e}"))?;
    if made.status.success() {
        return Ok(());
    }
    let why = String::from_utf8_lossy(&made.stderr);
    Err(format!("systemd-run: {}", why.trim()))
}

/// The host's side while the service runs: the virtual adapter, and its link to the host's
/// device.
#[derive(Debug, Default)]
struct Host {
    /// The virtual adapter's index and address.
    adapter: Option<(u16, [u8; 6])>,
    /// The device's reports, while it is linked.
    reports: Option<Receiver<(u64, u32)>>,
    /// Every report, with when it came.
    got: Vec<(u64, u32)>,
    /// How many links to the device were made.
    links: u32,
    /// When the device was linked first.
    since: Option<u64>,
}

/// The role: see the module's documentation.
pub(super) fn run(args: &Args, r: u16) -> Result<String, String> {
    let token = args.token.ok_or("no token")?;
    let user = args.user.ok_or("no user")?;
    let (mut control, _) = Control::open().map_err(|e| format!("mgmt: {e}"))?;
    control.call(Op::SetPowered, r, &[1], 30_000)?;
    let mut seen = control.mark();
    let told_before = ends::address(r).ok().flatten();
    let began = sys::now();
    make(&args.arbiter, user)?;
    say("SOCKET ready");
    let done = args.dir.join("done");
    let mut host = Host::default();
    let mut line_due = began.saturating_add(LINE_NS);
    while !done.exists() {
        let news: Vec<(u16, Event)> = control
            .since(seen)
            .iter()
            .map(|l| (l.index, l.event.clone()))
            .collect();
        seen = seen.saturating_add(news.len());
        for (index, event) in news {
            if event == Event::IndexAdded && index != r {
                for op in [Op::SetLe, Op::SetSsp] {
                    control.call(op, index, &[1], ANSWER_MS)?;
                }
                control.call(Op::SetPowered, index, &[1], 30_000)?;
                let own = read_info(&mut control, index)?.address;
                host.adapter = Some((index, own));
                // The virtual adapter's is what the adapter answered Read BD_ADDR with.
                let judged = |told: Option<[u8; 6]>| match told {
                    Some(address) if address == own => "the adapter's own",
                    Some(_) => "ANOTHER",
                    None => "none",
                };
                say(format!(
                    "ADDRESS the kernel tells any user of hci{r}: {} before the service took it, \
                     {} while it holds it",
                    judged(told_before),
                    judged(ends::address(r).ok().flatten())
                ));
                say(format!(
                    "SERVICE the virtual adapter hci{index} came {} s after the socket and is up",
                    seconds(began, sys::now())
                ));
            } else if event == Event::IndexRemoved && host.adapter.is_some_and(|(h, _)| h == index)
            {
                host.adapter = None;
                say(format!("SERVICE the virtual adapter hci{index} went"));
            }
        }
        host.listen(token)?;
        let now = sys::now();
        if now >= line_due {
            line_due = now.saturating_add(LINE_NS);
            say(host.line(now));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let ended = sys::now();
    let line = host.line(ended);
    let journal = journal(began);
    let starts = journal.iter().filter(|l| l.contains("R is hci")).count();
    for l in journal.iter().take(80) {
        say(format!("JOURNAL {l}"));
    }
    let whole = air::reports(&host.got, host.since.unwrap_or(ended), ended);
    let told = format!("the service started {starts} times; {line}");
    if starts == 1 && host.links == 1 && whole.lost == 0 && whole.came > 0 {
        Ok(told)
    } else {
        Err(told)
    }
}

impl Host {
    /// Takes in the device's reports, and links to it where the virtual adapter is up and the
    /// link is not.
    fn listen(&mut self, token: air::Token) -> Result<(), String> {
        while let Some(reports) = &self.reports {
            match reports.try_recv() {
                Ok(report) => self.got.push(report),
                Err(TryRecvError::Empty) => return Ok(()),
                Err(TryRecvError::Disconnected) => {
                    say("HOST LINK ended");
                    self.reports = None;
                }
            }
        }
        let Some((_, address)) = self.adapter else {
            return Ok(());
        };
        match sys::att(address, token.address(), mgmt::LE_RANDOM) {
            Ok(device) => {
                self.reports = Some(listen(device)?);
                self.links = self.links.saturating_add(1);
                self.since.get_or_insert(sys::now());
                say("HOST LINK up");
            }
            Err(e) if e.kind() == ErrorKind::NotFound => return Err(e.to_string()),
            // Not on the air yet, or let go for the mouse.
            Err(_) => std::thread::sleep(Duration::from_millis(500)),
        }
        Ok(())
    }

    /// The host's device so far, at `now`, in words.
    fn line(&self, now: u64) -> String {
        let Some(since) = self.since else {
            return "HOST LINK none yet".into();
        };
        format!(
            "HOST LINK {} made, for {} s: {}",
            self.links,
            seconds(since, now),
            text(&air::reports(&self.got, since, now))
        )
    }
}

/// Whole seconds from `a` to `b`, both in nanoseconds.
fn seconds(a: u64, b: u64) -> u64 {
    b.saturating_sub(a).checked_div(SECOND).unwrap_or(0)
}

/// The service's lines since `began`.
fn journal(began: u64) -> Vec<String> {
    let since = began.checked_div(SECOND).unwrap_or(0);
    let read = Command::new("journalctl")
        .args(["--no-pager", "--output=cat"])
        .arg(format!("--unit={NAME}.service"))
        .arg(format!("--since=@{since}"))
        .stdin(Stdio::null())
        .output();
    match read {
        Ok(o) => String::from_utf8_lossy(&o.stdout)
            .lines()
            .map(str::to_owned)
            .collect(),
        Err(e) => vec![format!("not read: {e}")],
    }
}
