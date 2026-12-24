//! The radio: the virtual controller ([`crate::virt`]) on a thread of its own, answering a real
//! kernel's controller on the wall clock, with tier 2's [`peers`] on its air.
//!
//! R is either a controller the radio makes on /dev/vhci itself (inside the guest), or the H4
//! byte stream behind QEMU's second 16550, which the guest's kernel attaches as hci_uart (the
//! radio then runs on the host, outside the guest). Either way:
//! - every 10 ms is one round of the radio ([`TICK_NS`]): scans report, a pending create
//!   connects to a present peer, held ACL packets complete, and the keyboard sends its numbered
//!   report while its reports are on;
//! - a peer stops advertising once linked, and advertises again only when told, but the mouse,
//!   which does once its link ended, answers its central itself ([`OnRadio`]), and has what
//!   happened printed, as the classic headset ([`Headset`]) does;
//! - what the sink and the guest's peer receive is kept with the time it came, and how many of
//!   the guest peer's packets the radio held at most.

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::JoinHandle;

use super::sys;
use crate::hci;
use crate::tier2::headset::Headset;
use crate::tier2::mouse::on_radio::OnRadio;
use crate::tier2::peers;
use crate::virt::Virt;

/// One round of the radio, in nanoseconds.
pub const TICK_NS: u64 = 10_000_000;

/// What the radio is told.
#[derive(Debug)]
pub enum Ctl {
    /// The peer at this address ends its link from its side and stops advertising; the time is
    /// sent back.
    Drop([u8; 6], Sender<u64>),
    /// The peer at this address advertises again; the time it began is sent back.
    Advertise([u8; 6], Sender<u64>),
    /// The keyboard's reports on or off.
    Reports(bool),
    /// What the radio saw since the last snapshot is sent back.
    Snapshot(Sender<Snapshot>),
}

/// What the radio saw.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Its links now: each handle and its peer's address.
    pub links: Vec<(u16, [u8; 6])>,
    /// The keyboard's reports sent so far, numbered from 0.
    pub reports: u32,
    /// The sink's audio since the last snapshot: each write's number and when it came.
    pub audio: Vec<(u32, u64)>,
    /// The most of the guest peer's packets it held at once since the last snapshot.
    pub guest_held: u16,
    /// What R was sent that a controller does not allow, so far.
    pub violations: Vec<String>,
    /// The opcodes it answered Unknown HCI Command, so far.
    pub unknown: Vec<u16>,
    /// The Resets R took so far.
    pub resets: usize,
}

/// The running radio.
#[derive(Debug)]
pub struct Radio {
    ctl: Sender<Ctl>,
    thread: Option<JoinHandle<()>>,
}

impl Radio {
    /// Tells the radio `ctl`; false where it has stopped.
    pub fn tell(&self, ctl: Ctl) -> bool {
        self.ctl.send(ctl).is_ok()
    }

    /// The time the radio did what `make` asks, where it answered within a second.
    pub fn ask_time(&self, make: impl FnOnce(Sender<u64>) -> Ctl) -> Option<u64> {
        let (tx, rx) = mpsc::channel();
        self.tell(make(tx)).then_some(())?;
        rx.recv_timeout(std::time::Duration::from_secs(1)).ok()
    }

    /// What the radio saw since the last snapshot, where it answered within a second.
    pub fn snapshot(&self) -> Option<Snapshot> {
        let (tx, rx) = mpsc::channel();
        self.tell(Ctl::Snapshot(tx)).then_some(())?;
        rx.recv_timeout(std::time::Duration::from_secs(1)).ok()
    }

    /// Waits until the radio stops: R's end closed or failed.
    pub fn join(mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Radio {
    fn drop(&mut self) {
        // Its thread ends at its next round, the channel gone; the controller goes with it.
        let (tx, _) = mpsc::channel();
        self.ctl = tx;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A radio on `end`, a controller's descriptor: one R made on /dev/vhci, or the stream behind a
/// 16550, with tier 2's peers on its air. `say` prints each new opcode it answers Unknown and
/// each Reset, prefixed.
pub fn start(end: OwnedFd, say: &'static str) -> io::Result<Radio> {
    let mut virt = Virt::new(peers::caps());
    virt.air.peers = peers::peers();
    start_with(end, say, virt, None, None)
}

/// As [`start`], the radio being `virt`, with what it has on its air, `mouse` and `headset`
/// among it.
pub fn start_with(
    end: OwnedFd,
    say: &'static str,
    virt: Virt,
    mouse: Option<OnRadio>,
    headset: Option<Headset>,
) -> io::Result<Radio> {
    let (tx, rx) = mpsc::channel();
    let file = File::from(end);
    #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
    let thread = std::thread::Builder::new()
        .name("t2-radio".into())
        .spawn(move || run(file, &rx, say, virt, mouse, headset))?;
    Ok(Radio {
        ctl: tx,
        thread: Some(thread),
    })
}

/// The radio's state beside the controller.
struct Air {
    virt: Virt,
    reports_on: bool,
    reports: u32,
    audio: Vec<(u32, u64)>,
    guest_held: u16,
    resets: usize,
    told_unknown: usize,
    /// The mouse, where one is on the air.
    mouse: Option<OnRadio>,
    /// The headset, where one is that answers.
    headset: Option<Headset>,
}

impl Air {
    /// The handle of the link to `peer`, where there is one.
    fn link_of(&self, peer: [u8; 6]) -> Option<u16> {
        self.virt
            .links
            .iter()
            .find(|(_, l)| l.peer == peer)
            .map(|(h, _)| *h)
    }

    /// Linked peers stop advertising, as a device does once connected.
    fn quiet_linked(&mut self) {
        let linked: Vec<[u8; 6]> = self.virt.links.values().map(|l| l.peer).collect();
        for p in &mut self.virt.air.peers {
            if linked.contains(&p.address) {
                p.advertising = false;
            }
        }
    }

    /// Takes what the peers received: the sink's audio with `now`, and the guest peer's held
    /// count.
    fn take_data(&mut self, now: u64) {
        let sink = self.link_of(peers::SINK);
        while let Some((handle, frame)) = self.virt.data.pop_front() {
            if let Some(mouse) = self.mouse.as_mut().filter(|m| m.has(handle)) {
                mouse.data(&mut self.virt, handle, &frame);
                continue;
            }
            if let Some(headset) = self.headset.as_mut().filter(|h| h.has(handle)) {
                headset.data(&mut self.virt, handle, &frame);
                continue;
            }
            if Some(handle) == sink
                && let Some(seq) = peers::numbered(&frame, peers::WRITE, peers::AUDIO_HANDLE)
            {
                self.audio.push((seq, now));
            }
        }
        if let Some(g) = self.link_of(peers::GUEST_PEER) {
            self.guest_held = self.guest_held.max(self.virt.held_on(g));
        }
    }
}

/// The radio's thread: until R's descriptor fails or the radio is dropped; then its last line:
/// why it stopped, R's Resets, the opcodes it answered Unknown and what R was sent that a
/// controller does not allow.
fn run(
    mut file: File,
    rx: &Receiver<Ctl>,
    say: &'static str,
    virt: Virt,
    mouse: Option<OnRadio>,
    headset: Option<Headset>,
) {
    let mut air = Air {
        virt,
        reports_on: false,
        reports: 0,
        audio: Vec::new(),
        guest_held: 0,
        resets: 0,
        told_unknown: 0,
        mouse,
        headset,
    };
    let why = serve(&mut file, rx, say, &mut air);
    let unknown: Vec<String> = air
        .virt
        .unknown
        .iter()
        .map(|op| format!("{op:#06x}"))
        .collect();
    println!(
        "{say} END {why}: resets {}, unknown [{}], violations {}, most held {}",
        air.resets,
        unknown.join(" "),
        air.virt.violations.len(),
        air.virt.most_held
    );
    if let Some(mouse) = &air.mouse {
        println!("{say} MOUSE movements {}", mouse.moves);
    }
    if let Some(headset) = &air.headset {
        println!("{say} HEADSET stream packets {}", headset.media);
    }
    for v in air.virt.violations.iter().take(8) {
        println!("{say} VIOLATION {v}");
    }
}

/// Serves R until its end fails or the radio is dropped: why it stopped.
fn serve(file: &mut File, rx: &Receiver<Ctl>, say: &str, air: &mut Air) -> &'static str {
    let mut buf = vec![0u8; crate::runner::READ_BYTES];
    let mut next = sys::now().saturating_add(TICK_NS);
    loop {
        loop {
            match rx.try_recv() {
                Ok(ctl) => obey(air, ctl),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return "dropped",
            }
        }
        while let Some(p) = air.virt.next_packet() {
            if file.write_all(&p).is_err() {
                return "R's end failed to take a packet";
            }
        }
        let now = sys::now();
        let wait = next.saturating_sub(now).min(5_000_000);
        match sys::readable(file.as_raw_fd(), wait.checked_div(1_000_000).unwrap_or(0)) {
            Ok(true) => match file.read(&mut buf) {
                Ok(0) | Err(_) => return "R's end closed",
                Ok(n) => {
                    let before = air.virt.commands.len();
                    let links = air.virt.links.len();
                    air.virt.input(buf.get(..n).unwrap_or(&[]));
                    let resets = air
                        .virt
                        .commands
                        .get(before..)
                        .unwrap_or(&[])
                        .iter()
                        .filter(|op| **op == hci::RESET)
                        .count();
                    if resets > 0 {
                        air.resets = air.resets.saturating_add(resets);
                        let after = air.virt.links.len();
                        println!("{say} R reset (links {links} -> {after})");
                    }
                    air.take_data(sys::now());
                    if let Some(mouse) = &mut air.mouse {
                        mouse.encrypt(&mut air.virt);
                    }
                }
            },
            Ok(false) => {}
            Err(_) => return "R's end failed to poll",
        }
        if sys::now() >= next {
            next = next.saturating_add(TICK_NS);
            air.virt.tick();
            if let Some(mouse) = &mut air.mouse {
                mouse.round(&mut air.virt);
            }
            if let Some(headset) = &mut air.headset {
                headset.round(&mut air.virt);
            }
            if air.reports_on
                && let Some(k) = air.link_of(peers::KEYBOARD)
                && air.virt.peer_sends(k, &peers::report(air.reports))
            {
                air.reports = air.reports.saturating_add(1);
            }
        }
        air.quiet_linked();
        if let Some(mouse) = &mut air.mouse {
            mouse.look(&mut air.virt);
            for line in mouse.told() {
                println!("{say} MOUSE {line}");
            }
        }
        if let Some(headset) = &mut air.headset {
            headset.look(&air.virt);
            for line in headset.told() {
                println!("{say} HEADSET {line}");
            }
        }
        if air.virt.unknown.len() > air.told_unknown {
            for op in air.virt.unknown.iter().skip(air.told_unknown) {
                println!("{say} UNKNOWN {op:#06x}");
            }
            air.told_unknown = air.virt.unknown.len();
        }
    }
}

/// Does what the radio was told.
fn obey(air: &mut Air, ctl: Ctl) {
    match ctl {
        Ctl::Drop(peer, reply) => {
            if let Some(h) = air.link_of(peer) {
                air.virt.peer_disconnects(h);
            }
            if let Some(p) = air.virt.air.peers.iter_mut().find(|p| p.address == peer) {
                p.advertising = false;
            }
            let _ = reply.send(sys::now());
        }
        Ctl::Advertise(peer, reply) => {
            if let Some(p) = air.virt.air.peers.iter_mut().find(|p| p.address == peer) {
                p.advertising = true;
            }
            let _ = reply.send(sys::now());
        }
        Ctl::Reports(on) => air.reports_on = on,
        Ctl::Snapshot(reply) => {
            let s = Snapshot {
                links: air.virt.links.iter().map(|(h, l)| (*h, l.peer)).collect(),
                reports: air.reports,
                audio: std::mem::take(&mut air.audio),
                guest_held: std::mem::take(&mut air.guest_held),
                violations: air.virt.violations.clone(),
                unknown: air.virt.unknown.iter().copied().collect(),
                resets: air.resets,
            };
            let _ = reply.send(s);
        }
    }
}
