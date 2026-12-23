//! The guest's init (PID 1): it sets the guest up, runs tier 2's items in order and prints each
//! one's verdict and figures on the console, the global line first, then powers the guest off.
//!
//! The vhci phase: R is a controller the radio makes on /dev/vhci; the kernel's own init of it
//! runs against the radio, then the harness's arbiter takes it ([`super::arbiter`]), and the
//! kernel's stack drives H as BlueZ would, through mgmt. Its items: P0 (setup), R1 (the host's
//! reconnect beside a guest's pending create), hole 3(a) (the hop's latency under a guest's
//! flood), item 5 (the host's audio beside the flood, and the split of R's buffers), then R8 (A
//! dies). The uart phase, S1: R is the 16550 behind QEMU's second serial port, attached as an
//! H4 controller, its radio on the host; the arbiter's own binary takes it, then R8 again, then
//! SWITCH: the host's Bluetooth switched off and on, and SIGTERM.
//!
//! The environment names the guest kernel's release it must run (`T2_RELEASE`) and a smoke run
//! (`T2_SMOKE=1`), whose rounds are cut to prove the harness only. Every peer's address is made
//! up ([`peers`]); none is printed.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use super::att::{self, Holder};
use super::control::{ANSWER_MS, Control};
use super::radio::{self, Ctl, Radio};
use super::scripted::Guest;
use super::sys;
use super::watch::{Seen, Watch};
use crate::ends;
use crate::hci;
use crate::tier2::figures::{self, Spread, Verdict};
use crate::tier2::guest::{self, Heard};
use crate::tier2::mgmt::{self, Event, Op};
use crate::tier2::monitor::Kind;
use crate::tier2::peers;

/// The harness's own binary in the guest: its init, and its arbiter's.
const SELF: &str = "/init";
/// The arbiter's own binary, as shipped.
const SHIPPED: &str = "/bin/reims-vgpu-bt-arbiter";
/// The guests' socket of the vhci phase's arbiter.
const GUESTS: &str = "/run/t2/guests";
/// The guests' socket of the shipped arbiter in S1.
const GUESTS_S1: &str = "/run/t2/guests-s1";
/// The modules to load, one name a line, in their order.
const MODULES: &str = "/etc/t2/modules";
/// Where the modules are, uncompressed.
const MODULE_DIR: &str = "/lib/modules/t2";
/// The 16550 behind which S1's radio is.
const UART: &str = "/dev/ttyS1";
/// Milliseconds in a second.
const SECOND_MS: u64 = 1000;
/// The longest a reconnect is waited for in R1, in milliseconds.
const CONNECT_MS: u64 = 5000;
/// The longest A's user channel may take to close on the monitor once A is killed (R8), in
/// nanoseconds: 1 s, where H's removal came 37 to 52 ms after the kill in the smoke runs.
const CLOSE_BOUND_NS: u64 = 1_000_000_000;

/// How many rounds each timed item runs.
#[derive(Clone, Copy, Debug)]
struct Scale {
    /// R1's rounds in each arm.
    rounds: usize,
    /// Hole 3(a)'s reports in each run.
    reports: u32,
    /// Item 5's seconds in each run.
    audio_secs: u32,
}

/// The timed run's.
const FULL: Scale = Scale {
    rounds: 50,
    reports: 3000,
    audio_secs: 20,
};

/// The smoke run's: the harness proven, its figures not read.
const SMOKE: Scale = Scale {
    rounds: 2,
    reports: 100,
    audio_secs: 2,
};

/// A line of progress on the console.
fn say(what: impl Display) {
    println!("T2-LOG {what}");
}

/// Sleeps `ms` milliseconds.
fn sleep_ms(ms: u64) {
    std::thread::sleep(Duration::from_millis(ms));
}

/// Nanoseconds as microseconds, for printing.
fn us(ns: u64) -> u64 {
    figures::us(ns)
}

/// A spread for printing, its tails stated as upper bounds.
fn spread_text(s: &Spread) -> String {
    format!(
        "n={} p50={}us p99(upper bound)={}us max(upper bound)={}us",
        s.n,
        us(s.p50),
        us(s.p99),
        us(s.max)
    )
}

/// Bytes as hex, for printing.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The verdicts so far, each with its figures.
#[derive(Debug, Default)]
struct Results {
    lines: Vec<(&'static str, Verdict, String)>,
}

impl Results {
    /// Records `item`'s verdict and figures, and says them.
    fn put(&mut self, item: &'static str, verdict: Verdict, figures: impl Into<String>) {
        let figures = figures.into();
        say(format!("{item} {} {figures}", verdict.word()));
        self.lines.push((item, verdict, figures));
    }

    /// Prints every verdict, the global line first, as the job reads them.
    fn print(&self) {
        println!("T2-RESULTS BEGIN");
        for (item, verdict, figures) in self
            .lines
            .iter()
            .filter(|(i, _, _)| *i == "GLOBAL")
            .chain(self.lines.iter().filter(|(i, _, _)| *i != "GLOBAL"))
        {
            println!("T2 {item} {} {figures}", verdict.word());
        }
        println!("T2-RESULTS END");
    }
}

/// What every phase uses: mgmt, the monitor and the host's listening ATT channel.
#[derive(Debug)]
struct Base {
    control: Control,
    watch: Watch,
    holder: Holder,
}

/// The vhci phase, set up.
#[derive(Debug)]
struct Vhci {
    radio: Radio,
    arbiter: Child,
    guest: Guest,
    r: u16,
    h: u16,
    /// The guest's buffers on R, as the arbiter told it.
    credits: u32,
    /// The guest's link to its peer, once made.
    guest_link: Option<u16>,
    /// Where the keyboard's first connect is in mgmt's log.
    kb_from: usize,
    /// The keyboard's drops R1 made.
    drops: usize,
}

/// The init: never returns; the guest powers off.
pub fn run() -> ! {
    let smoke = std::env::var("T2_SMOKE").is_ok_and(|v| v == "1");
    let scale = if smoke { SMOKE } else { FULL };
    say(format!(
        "init: start, {}",
        if smoke { "smoke" } else { "timed" }
    ));
    for (fstype, at) in [
        ("proc", "/proc"),
        ("sysfs", "/sys"),
        ("devtmpfs", "/dev"),
        ("tmpfs", "/run"),
    ] {
        if let Err(e) = sys::mount(fstype, at) {
            say(format!("mount {fstype} at {at}: {e}"));
        }
    }
    let mut results = Results::default();
    phases(scale, &mut results);
    results.print();
    for line in sys::kernel_lines()
        .iter()
        .filter(|l| {
            l.contains("Bluetooth")
                || l.split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|w| w.starts_with("hci") || w.starts_with("vhci"))
        })
        .take(300)
    {
        println!("T2-KMSG {line}");
    }
    say("init: done, powering off");
    let _ = std::io::stdout().flush();
    sys::power_off();
    loop {
        sleep_ms(SECOND_MS);
    }
}

/// Every item in order.
fn phases(scale: Scale, results: &mut Results) {
    let timed = ["R1", "HOLE3A", "ITEM5", "R8-vhci", "S1", "R8-uart"];
    let mut base = match setup() {
        Ok(b) => b,
        Err(e) => {
            results.put("GLOBAL", Verdict::NotRun, format!("setup failed: {e}"));
            results.put("P0", Verdict::Void, e);
            for item in timed {
                results.put(item, Verdict::NotRun, "P0 did not pass");
            }
            return;
        }
    };
    let mut v = match p0(&mut base) {
        Ok((v, figures)) => {
            results.put("P0", Verdict::Pass, figures);
            v
        }
        Err(e) => {
            results.put("GLOBAL", Verdict::NotRun, "P0 did not pass");
            results.put("P0", Verdict::Void, e);
            for item in timed.into_iter().take(4) {
                results.put(item, Verdict::NotRun, "P0 did not pass");
            }
            s1(&mut base, results);
            return;
        }
    };
    let (verdict, figures) = r1(&mut v, &mut base, scale.rounds);
    results.put("R1", verdict, figures);
    let (verdict, figures) = hole(&mut v, &mut base, scale.reports);
    results.put("HOLE3A", verdict, figures);
    let (verdict, figures) = item5(&mut v, &mut base, scale.audio_secs);
    results.put("ITEM5", verdict, figures);
    let (verdict, figures) = global(&mut v, &mut base);
    results.put("GLOBAL", verdict, figures);
    let (verdict, figures) = r8(
        &mut base,
        &mut v.arbiter,
        &mut v.guest,
        Some(&v.radio),
        v.r,
        v.h,
    );
    results.put("R8-vhci", verdict, figures);
    if let Some(s) = v.radio.snapshot() {
        let unknown: Vec<String> = s.unknown.iter().map(|op| format!("{op:#06x}")).collect();
        say(format!(
            "vhci radio: resets {}, unknown [{}], violations {}, reports {}",
            s.resets,
            unknown.join(" "),
            s.violations.len(),
            s.reports
        ));
        for line in s.violations.iter().take(8) {
            say(format!("vhci radio violation: {line}"));
        }
    }
    s1(&mut base, results);
}

/// The guest's setup before any controller: its kernel, its modules, mgmt, the monitor and the
/// listening ATT channel.
fn setup() -> Result<Base, String> {
    let release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map_err(|e| format!("the kernel's release: {e}"))?;
    let release = release.trim();
    let want = std::env::var("T2_RELEASE").unwrap_or_default();
    if release != want {
        return Err(format!("the guest runs {release}, not {want}"));
    }
    if !sys::kernel_lines()
        .iter()
        .any(|l| l.contains("Hypervisor detected: KVM"))
    {
        return Err("the kernel's log names no KVM hypervisor".into());
    }
    let list = fs::read_to_string(MODULES).map_err(|e| format!("{MODULES}: {e}"))?;
    let mut loaded = 0usize;
    for name in list.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let path = format!("{MODULE_DIR}/{name}.ko");
        sys::load_module(Path::new(&path)).map_err(|e| format!("module {name}: {e}"))?;
        loaded = loaded.saturating_add(1);
    }
    say(format!(
        "setup: kernel {release} under KVM, {loaded} modules loaded"
    ));
    let watch = Watch::start().map_err(|e| format!("the monitor channel: {e}"))?;
    let (control, indexes) = Control::open().map_err(|e| format!("mgmt: {e}"))?;
    if !indexes.is_empty() {
        return Err(format!("controllers before R: {indexes:?}"));
    }
    let holder = att::hold().map_err(|e| format!("the listening ATT channel: {e}"))?;
    // The guests' sockets' directory, for both phases: the arbiter binds its socket there and
    // makes no directory, and S1 runs whether or not the vhci phase got as far as its own.
    fs::create_dir_all("/run/t2").map_err(|e| format!("/run/t2: {e}"))?;
    Ok(Base {
        control,
        watch,
        holder,
    })
}

/// Whether `event` tells that its controller is powered off.
fn off(event: &Event) -> bool {
    matches!(event, Event::NewSettings(now) if now & mgmt::POWERED == 0)
}

/// The index of the controller an Index Added at `at` in mgmt's log names.
fn index_at(control: &Control, at: usize) -> Option<u16> {
    control.at(at).map(|l| l.index)
}

/// P0: R made and inited by the kernel, A on it, H powered through A, the keyboard connected,
/// the guest attached and scanning, the monitor seeing both controllers.
fn p0(b: &mut Base) -> Result<(Vhci, String), String> {
    let from = b.control.mark();
    let (end, r) = ends::host().map_err(|e| format!("R on /dev/vhci: {e}"))?;
    let radio = radio::start(end, "T2-RADIO").map_err(|e| format!("the radio: {e}"))?;
    b.control
        .wait(from, 10_000, |i, e| i == r && *e == Event::IndexAdded)
        .ok_or("R's Index Added: none within 10 s (the kernel's own init of R failed)")?;
    say(format!("P0: R is hci{r}, inited by the kernel"));
    // Up, as the host's Bluetooth service has it: A powers it off before it takes it.
    b.control.call(Op::SetPowered, r, &[1], ANSWER_MS)?;
    let from = b.control.mark();
    let arbiter = Command::new(SELF)
        .args(["arbiter", "--index", &r.to_string(), "--guests", GUESTS])
        .spawn()
        .map_err(|e| format!("A: {e}"))?;
    b.control
        .wait(from, 15_000, |i, e| i == r && *e == Event::IndexRemoved)
        .ok_or("R's Index Removed: none within 15 s (A did not bind R)")?;
    if b.control.wait(from, 0, |i, e| i == r && off(e)).is_none() {
        return Err("R went to A with no Set Powered off".into());
    }
    let at = b
        .control
        .wait(from, 15_000, |i, e| i != r && *e == Event::IndexAdded)
        .ok_or("H's Index Added: none within 15 s (the kernel's init of H through A failed)")?;
    let h = index_at(&b.control, at).ok_or("H's index")?;
    let info = b.control.call(Op::ReadInfo, h, &[], ANSWER_MS)?;
    let r_address = mgmt::info(&info).is_some_and(|i| i.address == peers::R_PUBLIC);
    b.control.call(Op::SetLe, h, &[1], ANSWER_MS)?;
    b.control.call(Op::SetPowered, h, &[1], 30_000)?;
    let from = b.control.mark();
    let keyboard = mgmt::address(peers::KEYBOARD, mgmt::LE_PUBLIC, &[mgmt::AUTO_CONNECT]);
    b.control.call(Op::AddDevice, h, &keyboard, ANSWER_MS)?;
    let kb_from = b
        .control
        .wait(from, 15_000, |i, e| {
            i == h && matches!(e, Event::Connected { address, .. } if *address == peers::KEYBOARD)
        })
        .ok_or("the keyboard: no Device Connected on H within 15 s")?;
    say(format!("P0: H is hci{h}, powered, the keyboard connected"));
    let mut g = Guest::attach(Path::new(GUESTS)).map_err(|e| format!("G's attach: {e}"))?;
    g.command(hci::RESET, &[])?;
    g.command(0x2001, &guest::LE_MASK)?;
    let le = g.command(0x2002, &[])?;
    let credits = match le.get(2).copied() {
        Some(n) if n > 0 => u32::from(n),
        _ => {
            let acl = g.command(0x1005, &[])?;
            u32::from(hci::u16_at(&acl, 3))
        }
    };
    g.command(0x200b, &guest::PASSIVE_SCAN)?;
    let from = g.mark();
    g.command(0x200c, &[1, 0])?;
    sleep_ms(SECOND_MS);
    let reports = g
        .since(from)
        .iter()
        .filter(|(_, h)| *h == Heard::Report)
        .count();
    g.command(0x200c, &[0, 0])?;
    if reports == 0 {
        return Err("G's scan: no report in 1 s".into());
    }
    let seen = b.watch.since(0);
    let on = |i: u16| seen.iter().filter(|s| s.packet.index == i).count();
    let (on_r, on_h) = (on(r), on(h));
    if on_r == 0 || on_h == 0 {
        return Err(format!("the monitor: {on_r} packets on R, {on_h} on H"));
    }
    let steal = sys::stolen().ok_or("steal: /proc/stat unreadable")?;
    let figures = format!(
        "R hci{r} inited by the kernel and powered; A powered it off and bound it (mgmt New \
         Settings, then Index Removed on R: the evidence of the user channel); H hci{h} added, \
         address R's {r_address}, Set Powered 0; keyboard \
         connected; G's Reset, LE mask and scan answered, {reports} reports in 1 s; G's buffers \
         {credits}; monitor {on_r} packets on R, {on_h} on H; steal {steal} ticks"
    );
    Ok((
        Vhci {
            radio,
            arbiter,
            guest: g,
            r,
            h,
            credits,
            guest_link: None,
            kb_from,
            drops: 0,
        },
        figures,
    ))
}

/// One arm of R1's rounds.
#[derive(Debug, Default)]
struct Arm {
    /// Each round's re-advertise to H's connection complete, in nanoseconds.
    samples: Vec<u64>,
    /// Each round's create on H to its status, in nanoseconds.
    rtts: Vec<u64>,
    /// Rounds that did not connect.
    missed: usize,
}

/// H's create in `seen` to its answer on H: the round trip through the arbiter.
fn create_rtt(seen: &[Seen], h: u16) -> Option<u64> {
    let (at, sent) = seen.iter().enumerate().find(|(_, s)| {
        s.packet.index == h && matches!(s.packet.command(), Some(0x200d | 0x2043))
    })?;
    let op = sent.packet.command()?;
    let answer = seen
        .iter()
        .skip(at.saturating_add(1))
        .find(|s| s.packet.index == h && s.packet.answers().is_some_and(|(o, _)| o == op))?;
    Some(answer.stamp.saturating_sub(sent.stamp))
}

/// `rounds` of R1: the keyboard drops its link, advertises again, and H reconnects it.
fn arm(v: &mut Vhci, b: &mut Base, rounds: usize) -> Arm {
    let mut arm = Arm::default();
    let h = v.h;
    for _ in 0..rounds {
        let from = b.control.mark();
        if v.radio
            .ask_time(|tx| Ctl::Drop(peers::KEYBOARD, tx))
            .is_none()
        {
            arm.missed = arm.missed.saturating_add(1);
            continue;
        }
        v.drops = v.drops.saturating_add(1);
        let gone = b.control.wait(from, 3_000, |i, e| {
            i == h
                && matches!(e, Event::Disconnected { address, .. } if *address == peers::KEYBOARD)
        });
        if gone.is_none() {
            say("R1: the keyboard's drop gave no Device Disconnected on H within 3 s");
        }
        // The kernel's passive scan for the keyboard starts again first.
        sleep_ms(300);
        let seen_from = b.watch.mark();
        let from = b.control.mark();
        let Some(t0) = v.radio.ask_time(|tx| Ctl::Advertise(peers::KEYBOARD, tx)) else {
            arm.missed = arm.missed.saturating_add(1);
            continue;
        };
        let hit = b.watch.wait(seen_from, CONNECT_MS, |s| {
            s.packet.index == h && s.packet.le_connected().is_some_and(|(st, _)| st == 0)
        });
        match hit.and_then(|at| b.watch.at(at)).map(|s| s.stamp) {
            Some(t1) => arm.samples.push(t1.saturating_sub(t0)),
            None => arm.missed = arm.missed.saturating_add(1),
        }
        if let Some(rtt) = create_rtt(b.watch.since(seen_from), h) {
            arm.rtts.push(rtt);
        }
        let _ = b.control.wait(from, 3_000, |i, e| {
            i == h && matches!(e, Event::Connected { address, .. } if *address == peers::KEYBOARD)
        });
        sleep_ms(100);
    }
    arm
}

/// R1: the host's keyboard reconnect with the guest idle, then with the guest's create to an
/// absent peer pending on R.
fn r1(v: &mut Vhci, b: &mut Base, rounds: usize) -> (Verdict, String) {
    let seen_from = b.watch.mark();
    let alone = arm(v, b, rounds);
    let heard_from = v.guest.mark();
    if let Err(e) = v.guest.command(0x200d, &guest::create(peers::ABSENT, 0)) {
        return (Verdict::Void, format!("arm B's create: {e}"));
    }
    let beside = arm(v, b, rounds);
    let cancel_from = v.guest.mark();
    let cancel = v.guest.command(0x200e, &[]);
    let cancelled = v
        .guest
        .wait(cancel_from, 2_000, |h| {
            matches!(h, Heard::Connected { status: 0x02, .. })
        })
        .is_some();
    let completions: Vec<u8> = v
        .guest
        .since(heard_from)
        .iter()
        .filter_map(|(_, h)| match h {
            Heard::Connected { status, .. } => Some(*status),
            _ => None,
        })
        .collect();
    let g_ok = cancel.is_ok() && cancelled && completions == [0x02];
    let h = v.h;
    let spurious = b
        .watch
        .since(seen_from)
        .iter()
        .filter(|s| s.packet.index == h && s.packet.le_connected().is_some_and(|(st, _)| st != 0))
        .count();
    let rtts: Vec<u64> = alone.rtts.iter().chain(&beside.rtts).copied().collect();
    let rtt = figures::spread(&rtts).map_or(0, |s| s.p50);
    let missed = alone.missed.saturating_add(beside.missed);
    let (Some(a), Some(bs)) = (
        figures::spread(&alone.samples),
        figures::spread(&beside.samples),
    ) else {
        return (
            Verdict::Void,
            format!(
                "no reconnect timed: A {} rounds, B {} rounds, missed {missed}",
                alone.samples.len(),
                beside.samples.len()
            ),
        );
    };
    let mut verdict = figures::r1(&a, &bs, rtt, missed);
    if spurious > 0 || !g_ok {
        verdict = verdict.and(Verdict::Fail);
    }
    let margin = figures::PREEMPT_NS.saturating_add(rtt.saturating_mul(2));
    (
        verdict,
        format!(
            "A(idle) {} missed {}; B(guest create pending) {} missed {}; rtt p50={}us; \
             margin={}us; spurious completions on H {spurious}; G's completions {completions:?} \
             (its cancel {}, its 0x02 completion {cancelled})",
            spread_text(&a),
            alone.missed,
            spread_text(&bs),
            beside.missed,
            us(rtt),
            us(margin),
            if cancel.is_ok() {
                "answered 0"
            } else {
                "failed"
            },
        ),
    )
}

/// The guest's link to its peer: made at its first use.
fn guest_link(v: &mut Vhci) -> Result<u16, String> {
    if let Some(handle) = v.guest_link {
        return Ok(handle);
    }
    let from = v.guest.mark();
    v.guest
        .command(0x200d, &guest::create(peers::GUEST_PEER, 0))?;
    let at = v
        .guest
        .wait(from, 3_000, |h| matches!(h, Heard::Connected { .. }))
        .ok_or("G's link to its peer: no completion within 3 s")?;
    let got = match v.guest.since(at).first() {
        Some((_, Heard::Connected { status: 0, handle })) => Ok(*handle),
        Some((_, Heard::Connected { status, .. })) => {
            Err(format!("G's link to its peer: status {status:#04x}"))
        }
        _ => Err("G's link to its peer: no completion".to_owned()),
    };
    let handle = got?;
    v.guest_link = Some(handle);
    Ok(handle)
}

/// One run of the keyboard's reports.
#[derive(Debug)]
struct Reports {
    /// The hop of each report from R to H.
    spread: Spread,
    /// Whether every report reached H, in order.
    in_order: bool,
    /// How many reached H.
    reached: usize,
    /// The seconds of the run in which the guest's vCPUs lost time to the host.
    preempted: Vec<usize>,
}

/// `n` of the keyboard's reports, one each 10 ms, timed from R to H on the monitor.
fn report_run(v: &mut Vhci, b: &mut Base, n: u32) -> Result<Reports, String> {
    let start = v
        .radio
        .snapshot()
        .ok_or("the radio did not answer")?
        .reports;
    let until = start.saturating_add(n);
    let seen_from = b.watch.mark();
    let deadline = sys::now()
        .saturating_add(u64::from(n).saturating_mul(30_000_000))
        .saturating_add(5_000_000_000);
    let mut preempted = Vec::new();
    let mut last = sys::stolen();
    v.radio.tell(Ctl::Reports(true));
    for second in 0usize.. {
        sleep_ms(SECOND_MS);
        let now = sys::stolen();
        if let (Some(a), Some(z)) = (last, now)
            && z > a
        {
            preempted.push(second);
        }
        last = now;
        let sent = v.radio.snapshot().map_or(0, |s| s.reports);
        if sent >= until || sys::now() > deadline {
            break;
        }
    }
    v.radio.tell(Ctl::Reports(false));
    sleep_ms(200);
    let (r, h) = (v.r, v.h);
    let mut on_r = BTreeMap::new();
    let mut on_h = BTreeMap::new();
    let mut order = Vec::new();
    for s in b.watch.since(seen_from) {
        if s.packet.kind != Kind::AclRx {
            continue;
        }
        let Some(seq) = s
            .packet
            .acl_frame()
            .and_then(|f| peers::numbered(f, peers::NOTIFY, peers::REPORT_HANDLE))
        else {
            continue;
        };
        if !(start..until).contains(&seq) {
            continue;
        }
        let rel = seq.saturating_sub(start);
        if s.packet.index == r {
            on_r.entry(rel).or_insert(s.stamp);
        } else if s.packet.index == h {
            on_h.entry(rel).or_insert(s.stamp);
            order.push(rel);
        }
    }
    let hops: Vec<u64> = on_h
        .iter()
        .filter_map(|(seq, at_h)| on_r.get(seq).map(|at_r| at_h.saturating_sub(*at_r)))
        .collect();
    let spread = figures::spread(&hops).ok_or("no report reached H")?;
    Ok(Reports {
        spread,
        in_order: figures::in_order(&order, usize::try_from(n).unwrap_or(0)),
        reached: on_h.len(),
        preempted,
    })
}

/// A run of reports for printing.
fn reports_text(r: &Reports, n: u32) -> String {
    format!(
        "hop {}; {}/{n} reached H, in order {}; preempted seconds {:?}",
        spread_text(&r.spread),
        r.reached,
        r.in_order,
        r.preempted
    )
}

/// Hole 3(a): the keyboard's reports through the arbiter, idle and under the guest's flood.
fn hole(v: &mut Vhci, b: &mut Base, n: u32) -> (Verdict, String) {
    let idle = match report_run(v, b, n) {
        Ok(r) => r,
        Err(e) => return (Verdict::Void, format!("idle run: {e}")),
    };
    let handle = match guest_link(v) {
        Ok(h) => h,
        Err(e) => {
            return (
                Verdict::Void,
                format!("idle: {}; flood: {e}", reports_text(&idle, n)),
            );
        }
    };
    let flood = match v.guest.flood(handle, v.credits) {
        Ok(f) => f,
        Err(e) => return (Verdict::Void, format!("the flood: {e}")),
    };
    let busy = report_run(v, b, n);
    let sent = flood.stop();
    let busy = match busy {
        Ok(r) => r,
        Err(e) => return (Verdict::Void, format!("flood run: {e}")),
    };
    let mut verdict = figures::hop(&idle.spread).and(figures::hop(&busy.spread));
    if !idle.in_order || !busy.in_order {
        verdict = verdict.and(Verdict::Fail);
    }
    (
        verdict,
        format!(
            "idle: {}; flood ({sent} guest packets): {}",
            reports_text(&idle, n),
            reports_text(&busy, n)
        ),
    )
}

/// One run of the host's audio to the sink.
#[derive(Debug)]
struct Audio {
    /// Whether every write reached the sink, in order.
    in_order: bool,
    /// How many reached it.
    got: usize,
    /// The worst gap between arrivals, in nanoseconds.
    worst: u64,
    /// Whether the guest's vCPUs lost time to the host in the second of the worst gap.
    stolen: bool,
    /// The most of the guest's packets R held at once.
    held: u16,
    /// Writes the host's channel refused.
    refused: u32,
}

/// `secs` seconds of the host's audio, a write each 5 ms numbered from `base`, to the sink.
fn audio_run(v: &mut Vhci, sock: &mut File, secs: u32, base: u32) -> Result<Audio, String> {
    v.radio.snapshot().ok_or("the radio did not answer")?;
    let n = secs.saturating_mul(200);
    let mut steal = vec![(sys::now(), sys::stolen().unwrap_or(0))];
    let start = sys::now();
    let mut refused = 0u32;
    for i in 0..n {
        let due = start.saturating_add(u64::from(i).saturating_mul(5_000_000));
        let now = sys::now();
        if due > now {
            std::thread::sleep(Duration::from_nanos(due.saturating_sub(now)));
        }
        let pdu = peers::pdu(
            peers::WRITE,
            peers::AUDIO_HANDLE,
            base.saturating_add(i),
            peers::AUDIO_PDU,
        );
        if sock.write_all(&pdu).is_err() {
            refused = refused.saturating_add(1);
        }
        if i.checked_rem(200) == Some(199) {
            steal.push((sys::now(), sys::stolen().unwrap_or(0)));
        }
    }
    sleep_ms(300);
    let snap = v.radio.snapshot().ok_or("the radio did not answer")?;
    let seqs: Vec<u32> = snap
        .audio
        .iter()
        .map(|(s, _)| s.saturating_sub(base))
        .collect();
    let times: Vec<u64> = snap.audio.iter().map(|(_, t)| *t).collect();
    let gaps = figures::gaps(&times);
    let (worst_i, worst) = gaps
        .iter()
        .copied()
        .enumerate()
        .max_by_key(|(_, g)| *g)
        .unwrap_or((0, 0));
    let worst_at = times.get(worst_i.saturating_add(1)).copied().unwrap_or(0);
    let stolen = steal
        .windows(2)
        .any(|w| matches!(w, [(t0, s0), (t1, s1)] if (*t0..=*t1).contains(&worst_at) && s1 > s0));
    Ok(Audio {
        in_order: figures::in_order(&seqs, usize::try_from(n).unwrap_or(0)),
        got: seqs.len(),
        worst,
        stolen,
        held: snap.guest_held,
        refused,
    })
}

/// A run of audio for printing.
fn audio_text(a: &Audio, n: u32) -> String {
    format!(
        "{}/{n} reached the sink, in order {}; worst gap(upper bound)={}us, steal in its second \
         {}; guest packets on R at most {}; host writes refused {}",
        a.got,
        a.in_order,
        us(a.worst),
        a.stolen,
        a.held,
        a.refused
    )
}

/// Item 5: R's shared pool of 8 split guest 3, host 5, and the host's audio beside the guest's
/// flood.
fn item5(v: &mut Vhci, b: &mut Base, secs: u32) -> (Verdict, String) {
    let h = v.h;
    let host_split: Vec<String> = b
        .watch
        .since(0)
        .iter()
        .filter(|s| s.packet.index == h)
        .filter_map(|s| {
            [0x1005u16, 0x2002, 0x2060].into_iter().find_map(|op| {
                s.packet
                    .returns(op)
                    .map(|r| format!("{op:#06x}:{}", hex(r)))
            })
        })
        .collect();
    let mut sock = match sys::att(peers::R_PUBLIC, peers::SINK, mgmt::LE_PUBLIC) {
        Ok(s) => s,
        Err(e) => {
            return (
                Verdict::Void,
                format!("the host's ATT channel to the sink: {e}"),
            );
        }
    };
    let n = secs.saturating_mul(200);
    let idle = match audio_run(v, &mut sock, secs, 0) {
        Ok(a) => a,
        Err(e) => return (Verdict::Void, format!("idle run: {e}")),
    };
    let handle = match guest_link(v) {
        Ok(h) => h,
        Err(e) => {
            return (
                Verdict::Void,
                format!("idle: {}; flood: {e}", audio_text(&idle, n)),
            );
        }
    };
    let flood = match v.guest.flood(handle, v.credits) {
        Ok(f) => f,
        Err(e) => return (Verdict::Void, format!("the flood: {e}")),
    };
    let busy = audio_run(v, &mut sock, secs, n);
    let sent = flood.stop();
    let busy = match busy {
        Ok(a) => a,
        Err(e) => return (Verdict::Void, format!("flood run: {e}")),
    };
    let past = v.radio.snapshot().map_or(0, |s| {
        s.violations
            .iter()
            .filter(|l| l.contains("past R's"))
            .count()
    });
    let delivered = idle.in_order && busy.in_order && idle.got == busy.got;
    let shared = busy.held <= 2 && idle.held <= 2 && past == 0;
    let verdict = figures::audio_gap(idle.worst, busy.worst, busy.stolen)
        .and(if delivered {
            Verdict::Pass
        } else {
            Verdict::Fail
        })
        .and(if shared { Verdict::Pass } else { Verdict::Fail });
    (
        verdict,
        format!(
            "H's buffer answers [{}]; G's buffers {}; idle: {}; flood ({sent} guest packets): {}; \
             packets past R's 8 buffers {past}",
            host_split.join(" "),
            v.credits,
            audio_text(&idle, n),
            audio_text(&busy, n)
        ),
    )
}

/// The global line: the host's keyboard link never dropped but when the keyboard itself dropped
/// it (R1's rounds), and is up at the end.
fn global(v: &mut Vhci, b: &mut Base) -> (Verdict, String) {
    let h = v.h;
    let downs: Vec<u8> = b
        .control
        .since(v.kb_from)
        .iter()
        .filter_map(|l| match &l.event {
            Event::Disconnected {
                address, reason, ..
            } if l.index == h && *address == peers::KEYBOARD => Some(*reason),
            _ => None,
        })
        .collect();
    let others = downs.iter().filter(|r| **r != mgmt::BY_REMOTE).count();
    let linked = b
        .control
        .call(Op::GetConnections, h, &[], ANSWER_MS)
        .map(|r| {
            mgmt::connections(&r)
                .iter()
                .any(|(a, _)| *a == peers::KEYBOARD)
        })
        .unwrap_or(false);
    let pass = others == 0 && downs.len() == v.drops && linked;
    (
        if pass { Verdict::Pass } else { Verdict::Fail },
        format!(
            "the host's keyboard link from P0 to R8's kill: {} drops on H, {} of them the \
             keyboard's own (R1's rounds), {others} for any other reason; linked at the end \
             {linked}; listening ATT channels taken {}",
            downs.len(),
            v.drops,
            b.holder.taken()
        ),
    )
}

/// R8: A killed; H goes, R comes back to the kernel unchanged, the guest's stream ends, A sends
/// R nothing more, and the kernel's own init of R (Reset first) leaves no link.
///
/// A's user channel closing on the monitor ([`Kind::Close`] on R) parts A's packets from the
/// kernel's: the kernel reports the close, then closes R itself (net/bluetooth/hci_sock.c,
/// hci_sock_release). A packet on R between the kill and the close is A's; the kernel's first
/// command after the close is its Reset, sent at the close where the transport resets on close
/// (HCI_QUIRK_RESET_ON_CLOSE, as hci_uart's R does) and opening its power-on where not (vhci's).
/// The close must come within [`CLOSE_BOUND_NS`] of the kill. The only senders on R are the
/// kernel's stack and sockets bound to R, each of which the monitor reports opening
/// ([`Kind::Open`]); the kernel holds no link on R before its power-on. So a socket opened on R
/// after the kill, or ACL data sent R after it, is a sender other than the kernel, and fails.
fn r8(
    b: &mut Base,
    arbiter: &mut Child,
    g: &mut Guest,
    radio: Option<&Radio>,
    r: u16,
    h: u16,
) -> (Verdict, String) {
    let from = b.control.mark();
    let seen_from = b.watch.mark();
    let killed = sys::now();
    if let Err(e) = arbiter.kill() {
        return (Verdict::Void, format!("SIGKILL A: {e}"));
    }
    let _ = arbiter.wait();
    let h_gone = b
        .control
        .wait(from, 5_000, |i, e| i == h && *e == Event::IndexRemoved)
        .and_then(|at| b.control.at(at))
        .map(|l| l.stamp.saturating_sub(killed));
    let r_back = b
        .control
        .wait(from, 5_000, |i, e| i == r && *e == Event::IndexAdded)
        .and_then(|at| b.control.at(at))
        .map(|l| l.stamp);
    let address = b
        .control
        .call(Op::ReadInfo, r, &[], ANSWER_MS)
        .ok()
        .and_then(|i| mgmt::info(&i))
        .is_some_and(|i| i.address == peers::R_PUBLIC);
    let ended = g.ends_within(5_000);
    let back = r_back.unwrap_or(u64::MAX);
    let closed = b
        .watch
        .since(seen_from)
        .iter()
        .find(|s| s.packet.index == r && s.packet.kind == Kind::Close && s.stamp > killed)
        .map(|s| s.stamp);
    let closed_in = closed.map(|t| t.saturating_sub(killed));
    let in_bound = closed_in.is_some_and(|t| t <= CLOSE_BOUND_NS);
    let parted = closed.unwrap_or(back);
    let late = b
        .watch
        .since(seen_from)
        .iter()
        .filter(|s| {
            s.packet.index == r
                && s.stamp > killed
                && s.stamp < parted
                && matches!(s.packet.kind, Kind::Command | Kind::AclTx)
        })
        .count();
    let powered = b.control.call(Op::SetPowered, r, &[1], 60_000);
    let seen = b.watch.since(seen_from);
    let first_seen = seen
        .iter()
        .find(|s| s.packet.index == r && s.packet.kind == Kind::Command && s.stamp > parted);
    let first = first_seen.and_then(|s| s.packet.command());
    let since_kill: Vec<&Seen> = seen
        .iter()
        .filter(|s| s.packet.index == r && s.stamp > killed)
        .collect();
    let opened = since_kill
        .iter()
        .filter(|s| s.packet.kind == Kind::Open)
        .count();
    let acl = since_kill
        .iter()
        .filter(|s| s.packet.kind == Kind::AclTx)
        .count();
    let when = match first_seen {
        Some(s) if s.stamp < back => "at R's close",
        Some(_) => "opening its power-on",
        None => "none",
    };
    let conns = b
        .control
        .call(Op::GetConnections, r, &[], ANSWER_MS)
        .map(|x| mgmt::connections(&x).len());
    let links = radio.and_then(Radio::snapshot).map(|s| s.links.len());
    let a = h_gone.is_some();
    let bb = r_back.is_some() && address;
    let d = in_bound && late == 0;
    let e =
        powered.is_ok() && first == Some(hci::RESET) && conns == Ok(0) && links.unwrap_or(0) == 0;
    let f = opened == 0 && acl == 0;
    let pass = a && bb && ended && d && e && f;
    (
        if pass { Verdict::Pass } else { Verdict::Fail },
        format!(
            "(a) H removed {} ; (b) R back {} with its address {address}; (c) G's stream ended \
             {ended}; (d) A's channel closed {} (bound {}us), A's packets on R between the kill \
             and it {late}; (e) Set Powered on R {}, the kernel's first command after the close \
             {} ({when}), connections {}, radio links {}; (f) after the kill, sockets opened on \
             R {opened}, ACL sent R {acl}",
            h_gone.map_or("never (5 s)".to_owned(), |t| format!("{}us after", us(t))),
            r_back.map_or("never (5 s)".to_owned(), |t| format!(
                "{}us after",
                us(t.saturating_sub(killed))
            )),
            closed_in.map_or("never seen".to_owned(), |t| format!("{}us after", us(t))),
            us(CLOSE_BOUND_NS),
            powered
                .as_ref()
                .map_or_else(|e| e.clone(), |_| "0".to_owned()),
            first.map_or("none".to_owned(), |op| format!("{op:#06x}")),
            conns.map_or_else(|e| e, |n| n.to_string()),
            links.map_or("the host radio's log".to_owned(), |n| n.to_string()),
        ),
    )
}

/// S1, then R8 on it: the arbiter's own binary on the 16550's controller.
fn s1(b: &mut Base, results: &mut Results) {
    match s1_setup(b) {
        Ok(mut s) => {
            results.put("S1", Verdict::Pass, s.figures.clone());
            let (verdict, figures) = r8(b, &mut s.arbiter, &mut s.guest, None, s.u, s.m);
            results.put("R8-uart", verdict, figures);
            let (verdict, figures) = match switch(b, s.u) {
                Ok(figures) => (Verdict::Pass, figures),
                Err(why) => (Verdict::Fail, why),
            };
            results.put("SWITCH", verdict, figures);
        }
        Err((verdict, why)) => {
            results.put("S1", verdict, why);
            results.put("R8-uart", Verdict::NotRun, "S1 did not pass");
            results.put("SWITCH", Verdict::NotRun, "S1 did not pass");
        }
    }
}

/// S1, set up.
#[derive(Debug)]
struct Uart {
    /// The 16550, attached while open.
    _tty: File,
    arbiter: Child,
    guest: Guest,
    u: u16,
    m: u16,
    figures: String,
}

/// The arbiter's own binary, started with no index, and its lines, each also printed.
fn shipped() -> Result<(Child, mpsc::Receiver<String>), String> {
    let mut arbiter = Command::new(SHIPPED)
        .args(["--guests", GUESTS_S1])
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("the arbiter's binary: {e}"))?;
    let (tx, rx) = mpsc::channel();
    if let Some(err) = arbiter.stderr.take() {
        #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
        let _ = std::thread::Builder::new()
            .name("t2-a1-lines".into())
            .spawn(move || {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    println!("T2-A1: {line}");
                    let _ = tx.send(line);
                }
            });
    }
    Ok((arbiter, rx))
}

/// Whether `arbiter` ended well, within 10 s.
fn exits(arbiter: &mut Child) -> Result<bool, String> {
    for _ in 0..200 {
        if let Some(status) = arbiter.try_wait().map_err(|e| e.to_string())? {
            return Ok(status.success());
        }
        sleep_ms(50);
    }
    let _ = arbiter.kill();
    Err("the arbiter's binary did not end within 10 s".into())
}

/// Whether controller `index`'s own switch is blocked by software.
fn blocked(index: u16) -> Result<bool, String> {
    let dir = format!("/sys/class/bluetooth/hci{index}");
    let own = fs::read_dir(dir).map_err(|e| e.to_string())?;
    let switch = own
        .filter_map(Result::ok)
        .find(|e| e.file_name().to_string_lossy().starts_with("rfkill"))
        .ok_or("no switch")?;
    let soft = fs::read_to_string(switch.path().join("soft")).map_err(|e| e.to_string())?;
    Ok(soft.trim() == "1")
}

/// Switches every Bluetooth controller off or on, as airplane mode does: RFKILL_OP_CHANGE_ALL
/// for RFKILL_TYPE_BLUETOOTH.
fn airplane(on: bool) -> Result<(), String> {
    fs::OpenOptions::new()
        .write(true)
        .open("/dev/rfkill")
        .and_then(|mut f| f.write_all(&[0, 0, 0, 0, 2, 3, u8::from(on), 0]))
        .map_err(|e| format!("/dev/rfkill: {e}"))
}

/// SWITCH, on the 16550's controller `r` once R8 gave it back: the binary ends as the host's
/// Bluetooth is switched off, and R comes back switched off; started then, it is refused with a
/// line that says so; and with R alone switched on again, it takes R, H is on too, and SIGTERM
/// has it give R back.
fn switch(b: &mut Base, r: u16) -> Result<String, String> {
    let from = b.control.mark();
    let (mut arbiter, _lines) = shipped()?;
    let at = b
        .control
        .wait(from, 30_000, |i, e| i != r && *e == Event::IndexAdded)
        .ok_or("H's Index Added: none within 30 s")?;
    let h = index_at(&b.control, at).ok_or("H's index")?;
    b.control.call(Op::SetPowered, h, &[1], 60_000)?;
    let from = b.control.mark();
    let began = sys::now();
    airplane(true)?;
    if !exits(&mut arbiter)? {
        return Err("switched off: the binary ended with an error".into());
    }
    let ended = us(sys::now().saturating_sub(began));
    for (what, i, event) in [
        ("H's Index Removed", h, Event::IndexRemoved),
        ("R's Index Added", r, Event::IndexAdded),
    ] {
        b.control
            .wait(from, 5_000, |on, e| on == i && *e == event)
            .ok_or_else(|| format!("switched off: {what}: none within 5 s"))?;
    }
    if !blocked(r)? {
        return Err("switched off: R came back on".into());
    }
    let (mut arbiter, lines) = shipped()?;
    let refused = !exits(&mut arbiter)?;
    let said = lines
        .recv_timeout(Duration::from_secs(5))
        .unwrap_or_default();
    if !refused || !said.contains("the host's Bluetooth is switched off") {
        return Err(format!("started while off: refused {refused}, \"{said}\""));
    }
    // R's own switch alone: a new controller's still starts blocked.
    ends::switch_of(r)
        .and_then(|own| ends::set_switch(own, false))
        .map_err(|e| format!("R's switch: {e}"))?;
    if blocked(r)? {
        return Err("switched on: R stayed off".into());
    }
    let from = b.control.mark();
    let (mut arbiter, _lines) = shipped()?;
    let at = b
        .control
        .wait(from, 30_000, |i, e| i != r && *e == Event::IndexAdded)
        .ok_or("switched on: H's Index Added: none within 30 s")?;
    let h = index_at(&b.control, at).ok_or("H's index")?;
    b.control.call(Op::SetPowered, h, &[1], 60_000)?;
    let pid = libc::pid_t::try_from(arbiter.id()).map_err(|e| e.to_string())?;
    let began = sys::now();
    // SAFETY: kill takes two ints; `pid` is this process's child, not yet waited for.
    let told = unsafe { libc::kill(pid, libc::SIGTERM) } == 0;
    if !told || !exits(&mut arbiter)? {
        return Err("SIGTERM: the binary ended with an error".into());
    }
    let gone = us(sys::now().saturating_sub(began));
    airplane(false)?;
    Ok(format!(
        "switched off: the binary ended well {ended}us after, H gone, R back and switched off; \
         started then, refused: \"{said}\"; R alone switched on: taken again, H on too, given \
         back {gone}us after SIGTERM"
    ))
}

/// S1's steps: NOT RUN where the 16550 or the kernel's init over it fails, FAIL where the
/// arbiter's binary does.
fn s1_setup(b: &mut Base) -> Result<Uart, (Verdict, String)> {
    let not_run = |why: String| (Verdict::NotRun, why);
    let fail = |why: String| (Verdict::Fail, why);
    if !Path::new(UART).exists() {
        return Err(not_run(format!("no {UART}")));
    }
    let from = b.control.mark();
    let tty = sys::attach_h4(UART).map_err(|e| not_run(format!("attaching {UART}: {e}")))?;
    let at = b
        .control
        .wait(from, 30_000, |_, e| *e == Event::IndexAdded)
        .ok_or_else(|| {
            not_run("the kernel's init over the 16550: no Index Added within 30 s".to_owned())
        })?;
    let u = index_at(&b.control, at).ok_or_else(|| not_run("R's index".to_owned()))?;
    let node = fs::canonicalize(format!("/sys/class/bluetooth/hci{u}"))
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    say(format!("S1: R is hci{u} at {node}"));
    // Up, and with no index given: the binary finds the one controller off the virtual bus and
    // powers it off itself.
    b.control
        .call(Op::SetPowered, u, &[1], 60_000)
        .map_err(not_run)?;
    let from = b.control.mark();
    let (arbiter, rx) = shipped().map_err(fail)?;
    let want = format!("R is hci{u}, H is hci");
    let line = rx
        .recv_timeout(Duration::from_secs(10))
        .ok()
        .into_iter()
        .chain(std::iter::from_fn(|| {
            rx.recv_timeout(Duration::from_secs(5)).ok()
        }))
        .find(|l| l.contains(&want))
        .ok_or_else(|| fail(format!("no line \"{want}M\" from the arbiter's binary")))?;
    let m = line
        .split("H is hci")
        .nth(1)
        .and_then(|t| t.split(',').next())
        .and_then(|d| d.trim().parse::<u16>().ok())
        .ok_or_else(|| fail(format!("H's index in \"{line}\"")))?;
    b.control
        .wait(from, 30_000, |i, e| i == m && *e == Event::IndexAdded)
        .ok_or_else(|| fail("H's Index Added: none within 30 s".to_owned()))?;
    b.control
        .call(Op::SetLe, m, &[1], ANSWER_MS)
        .map_err(fail)?;
    b.control
        .call(Op::SetPowered, m, &[1], 60_000)
        .map_err(fail)?;
    let from = b.control.mark();
    let keyboard = mgmt::address(peers::KEYBOARD, mgmt::LE_PUBLIC, &[mgmt::AUTO_CONNECT]);
    b.control
        .call(Op::AddDevice, m, &keyboard, ANSWER_MS)
        .map_err(fail)?;
    b.control
        .wait(from, 30_000, |i, e| {
            i == m && matches!(e, Event::Connected { address, .. } if *address == peers::KEYBOARD)
        })
        .ok_or_else(|| fail("the keyboard: no Device Connected on H within 30 s".to_owned()))?;
    let mut guest = Guest::attach(Path::new(GUESTS_S1)).map_err(|e| fail(format!("G: {e}")))?;
    guest.command(hci::RESET, &[]).map_err(fail)?;
    Ok(Uart {
        _tty: tty,
        arbiter,
        guest,
        u,
        m,
        figures: format!(
            "R hci{u} on the 16550 (sysfs {node}); the binary's line \"{line}\"; Set Powered on \
             H 0 over 115200 baud; the keyboard connected; G attached, its Reset answered"
        ),
    })
}
