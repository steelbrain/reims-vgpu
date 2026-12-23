//! Tier 3's devices, on the second machine's adapter, which this drives alone over its user
//! channel: the host's device, an LE one that sends numbered reports while it is linked, and the
//! guest's, a BR/EDR one that is found, pairs and gives back each frame of the run's.
//!
//! It takes one LE link and one BR/EDR link at a time. Only this run's inquiry finds the BR/EDR
//! side ([`air::IAC`]), and it sends back the run's own frames alone.

use super::stream::{Packet, Stream};
use super::{real::say, sys};
use crate::ends;
use crate::hci::{self, Event, u8_at};
use crate::tier2::air::{self, Key, Token};
use crate::tier2::peers;

/// The time between two reports, in nanoseconds.
const REPORT_NS: u64 = 50_000_000;
/// The most reports on the adapter at once.
const REPORTS_MOST: u16 = 2;
/// How long it waits with no link, once each side has had one, before it is done, in
/// nanoseconds.
const DONE_NS: u64 = 30_000_000_000;

/// The adapter's setup: each command with its parameters, in order.
fn setup(token: Token) -> Vec<(u16, Vec<u8>)> {
    // An advertising report's data: that the device is LE alone.
    let mut data = vec![3, 2, 1, 4];
    data.resize(32, 0);
    let [lap, lap_mid, lap_hi] = air::IAC;
    vec![
        (hci::RESET, vec![]),
        // Every event, the LE ones among them.
        (0x0c01, vec![0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xbf, 0x3d]),
        // LE connections completed, in both forms.
        (0x2001, vec![0x01, 0x02, 0, 0, 0, 0, 0, 0]),
        // The BR/EDR side: simple pairing, its answer to an inquiry, the access code it answers,
        // then its inquiry and page scans, each as often and as long as 1.28 s and 11.25 ms.
        (0x0c56, vec![1]),
        (0x0c52, token.eir()),
        (0x0c3a, vec![1, lap, lap_mid, lap_hi]),
        (0x0c1a, vec![3]),
        // The LE side: its address, then its advertising, every 30 ms, connectable.
        (0x2005, token.address().to_vec()),
        (
            0x2006,
            vec![0x30, 0, 0x30, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 7, 0],
        ),
        (0x2008, data),
        (0x200a, vec![1]),
    ]
}

/// The devices' state and counts.
#[derive(Debug, Default)]
struct Devices {
    /// The LE link.
    le: Option<u16>,
    /// The BR/EDR link.
    classic: Option<u16>,
    /// The key the guest's pairing made.
    key: Option<Key>,
    /// The next report's number.
    report: u32,
    /// The reports on the adapter.
    held: u16,
    /// The frames given back.
    returned: u32,
    /// The links each side has had.
    links: [u32; 2],
}

/// Runs the devices on adapter `index` until both sides have had their links and lost them:
/// what they did, or what went wrong.
pub fn run(index: u16, token: Token) -> Result<String, String> {
    let adapter = ends::real(index).map_err(|e| format!("the adapter: {e}"))?;
    let mut s = Stream::new(adapter).map_err(|e| format!("the adapter's reader: {e}"))?;
    for (opcode, params) in setup(token) {
        s.command(opcode, &params)?;
    }
    say("the devices are on the air");
    let mut d = Devices::default();
    let (mut due, mut linked) = (0u64, sys::now());
    loop {
        let now = sys::now();
        if d.le.is_some() || d.classic.is_some() {
            linked = now;
        }
        let both = d.links.iter().all(|n| *n > 0);
        if both && now.saturating_sub(linked) > DONE_NS {
            return Ok(format!(
                "LE links {}, reports {}; BR/EDR links {}, frames given back {}",
                d.links[0], d.report, d.links[1], d.returned
            ));
        }
        if let Some(handle) = d.le
            && now >= due
            && d.held < REPORTS_MOST
        {
            s.send(&air::acl(handle, &peers::report(d.report)))?;
            d.report = d.report.wrapping_add(1);
            d.held = d.held.saturating_add(1);
            due = now.saturating_add(REPORT_NS);
        }
        if let Some(packet) = s.next(5)? {
            d.take(&mut s, &packet, token)?;
        }
    }
}

impl Devices {
    /// Handles `packet` from the adapter.
    fn take(&mut self, s: &mut Stream, packet: &Packet, token: Token) -> Result<(), String> {
        if let Some((handle, frame)) = packet.data() {
            if token.number(frame).is_some() {
                s.send(&air::acl(handle, frame))?;
                self.returned = self.returned.saturating_add(1);
            }
            return Ok(());
        }
        let Some(e) = packet.event() else {
            return Ok(());
        };
        let p = &e.params;
        match e.code {
            hci::LE_META if matches!(u8_at(p, 0), 0x01 | 0x0a) && u8_at(p, 1) == 0 => {
                self.le = Some(hci::handle_at(p, 2));
                self.held = 0;
                self.links[0] = self.links[0].saturating_add(1);
                say("the host's device is linked");
            }
            hci::CONNECTION_COMPLETE if u8_at(p, 0) == 0 => {
                self.classic = Some(hci::handle_at(p, 1));
                self.links[1] = self.links[1].saturating_add(1);
                say("the guest's device is linked");
            }
            hci::ENCRYPTION_CHANGE if self.classic == Some(hci::handle_at(p, 1)) => say(format!(
                "the guest's device's link: encryption {}, status {:#04x}",
                u8_at(p, 3),
                u8_at(p, 0)
            )),
            hci::NUMBER_OF_COMPLETED_PACKETS => self.completed(&e),
            hci::DISCONNECTION_COMPLETE => self.ended(s, &e)?,
            _ => s.pair(&e, &mut self.key, true)?,
        }
        Ok(())
    }

    /// The reports the adapter has sent, off its count.
    fn completed(&mut self, e: &Event) {
        for i in 0..usize::from(u8_at(&e.params, 0)) {
            let at = i.saturating_mul(4).saturating_add(1);
            if self.le == Some(hci::handle_at(&e.params, at)) {
                let n = hci::u16_at(&e.params, at.saturating_add(2));
                self.held = self.held.saturating_sub(n);
            }
        }
    }

    /// A link's end, with its reason; the host's device then advertises again.
    fn ended(&mut self, s: &mut Stream, e: &Event) -> Result<(), String> {
        let (handle, reason) = (hci::handle_at(&e.params, 1), u8_at(&e.params, 3));
        if self.le == Some(handle) {
            self.le = None;
            say(format!(
                "the host's device's link ended, reason {reason:#04x}"
            ));
            s.command(0x200a, &[1])?;
        } else if self.classic == Some(handle) {
            self.classic = None;
            say(format!(
                "the guest's device's link ended, reason {reason:#04x}"
            ));
        }
        Ok(())
    }
}
