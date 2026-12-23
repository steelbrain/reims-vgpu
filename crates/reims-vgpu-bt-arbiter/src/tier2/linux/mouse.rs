//! Tier 3's devices for a virtual machine, on the second machine's adapter, which this drives
//! alone over its user channel: the host's device, an LE one that sends numbered reports while it
//! is linked, and the LE mouse a guest pairs ([`Mouse`]), which moves while the guest asks for its
//! reports.
//!
//! Each has a random address of its own, as one adapter links once to one address. The adapter
//! advertises one of them at a time: the one that is not linked, or both in turns. Where it can't
//! advertise beside a link, the mouse comes first, and the host's device is let go.

use std::fs::File;
use std::io::Read;

use super::stream::{Packet, Stream};
use super::{real::say, sys};
use crate::ends;
use crate::hci::{self, Event, u8_at};
use crate::runner::RANDOM_SOURCE;
use crate::tier2::air::{self, Token};
use crate::tier2::mouse::{self, Block, Chip, Mouse};
use crate::tier2::peers;

/// A second, in nanoseconds.
const SECOND: u64 = 1_000_000_000;
/// The time between two of the host's device's reports.
const REPORT_NS: u64 = 50_000_000;
/// The time between two of the mouse's movements.
const MOVE_NS: u64 = 100_000_000;
/// The most reports of each on the adapter at once.
const REPORTS_MOST: u16 = 2;
/// How long one of them is advertised while neither is linked.
const TURN_NS: u64 = SECOND;
/// How long nothing is advertised between two turns.
const QUIET_NS: u64 = 50_000_000;
/// How long it waits with no link, once the guest has had one, before it is done.
const DONE_NS: u64 = 45 * SECOND;

/// The adapter's setup: its reset, every event, and LE's connections, their updates and the
/// requests for a key, none of them in a later form.
const SETUP: [(u16, &[u8]); 3] = [
    (hci::RESET, &[]),
    (0x0c01, &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xbf, 0x3d]),
    (0x2001, &[0x15, 0, 0, 0, 0, 0, 0, 0]),
];
/// LE Set Random Address.
const ADDRESS: u16 = 0x2005;
/// LE Set Advertising Parameters, and advertising every 30 ms, connectable, under the random
/// address.
const PARAMETERS: u16 = 0x2006;
const EVERY_30_MS: [u8; 15] = [0x30, 0, 0x30, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 7, 0];
/// LE Set Advertising Data, and LE Set Advertising Enable.
const DATA: u16 = 0x2008;
const ENABLE: u16 = 0x200a;
/// LE Encrypt.
const ENCRYPT: u16 = 0x2017;

/// The adapter's AES-128 and the machine's random numbers.
impl Chip for Stream {
    fn encrypt(&mut self, key: &Block, text: &Block) -> Result<Block, String> {
        let returns = self.command(ENCRYPT, &[*key, *text].concat())?;
        let short = |_| "LE Encrypt's answer is short".to_owned();
        Block::try_from(returns.as_slice()).map_err(short)
    }

    fn random(&mut self) -> Result<Block, String> {
        let mut out = [0; 16];
        File::open(RANDOM_SOURCE)
            .and_then(|mut f| f.read_exact(&mut out))
            .map_err(|e| format!("{RANDOM_SOURCE}: {e}"))?;
        Ok(out)
    }
}

/// Which of the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Which {
    Host,
    Guest,
}

impl Which {
    /// The other one.
    fn other(self) -> Which {
        match self {
            Which::Host => Which::Guest,
            Which::Guest => Which::Host,
        }
    }
}

/// One device's link.
#[derive(Clone, Copy, Debug, Default)]
struct Link {
    handle: Option<u16>,
    /// The packets the adapter holds for it.
    held: u16,
    /// The links it has had.
    links: u32,
}

/// The devices.
#[derive(Debug)]
struct Devices {
    token: Token,
    mouse: Mouse,
    host: Link,
    guest: Link,
    /// The one advertised, and since when.
    on_air: Option<(Which, u64)>,
    /// The one advertised last, whose a new link is.
    last: Which,
    /// Until when nothing is advertised anew, so that a link made as the last advertising ended
    /// is heard of first.
    quiet: u64,
    /// Whether the mouse is alone, the adapter not advertising beside a link.
    alone: bool,
    /// The next report's number.
    report: u32,
    /// The mouse's movements sent.
    moves: u32,
}

/// Runs the devices on adapter `index` until the guest has had its mouse and no link has been
/// there for a while: what they did, or what went wrong.
pub fn run(index: u16, token: Token) -> Result<String, String> {
    let adapter = ends::real(index).map_err(|e| format!("the adapter: {e}"))?;
    let mut s = Stream::new(adapter).map_err(|e| format!("the adapter's reader: {e}"))?;
    for (opcode, params) in SETUP {
        s.command(opcode, params)?;
    }
    let mut d = Devices {
        token,
        mouse: Mouse::new(token.mouse()),
        host: Link::default(),
        guest: Link::default(),
        on_air: None,
        // So the host's device is first.
        last: Which::Guest,
        quiet: 0,
        alone: false,
        report: 0,
        moves: 0,
    };
    let (mut report_due, mut move_due, mut linked) = (0u64, 0u64, sys::now());
    let mut tick = 0u64;
    loop {
        let now = sys::now();
        d.advertise(&mut s, now)?;
        if d.host.handle.is_some() || d.guest.handle.is_some() {
            linked = now;
        }
        if d.guest.links > 0 && now.saturating_sub(linked) > DONE_NS {
            let paired = if d.mouse.paired() {
                "paired"
            } else {
                "not paired"
            };
            return Ok(format!(
                "the mouse {paired}, links {}, movements {}; the host's device links {}, reports \
                 {}{}",
                d.guest.links,
                d.moves,
                d.host.links,
                d.report,
                if d.alone {
                    ", let go for the mouse"
                } else {
                    ""
                }
            ));
        }
        if now >= report_due
            && let Some(handle) = d.host.handle.filter(|_| d.host.held < REPORTS_MOST)
        {
            s.send(&air::acl(handle, &peers::report(d.report)))?;
            d.report = d.report.wrapping_add(1);
            d.host.held = d.host.held.saturating_add(1);
            report_due = now.saturating_add(REPORT_NS);
        }
        if now >= move_due {
            move_due = now.saturating_add(MOVE_NS);
            tick = tick.wrapping_add(1);
            let ready = d.guest.handle.filter(|_| d.guest.held < REPORTS_MOST);
            if let Some(handle) = ready
                && let Some(moved) = mouse::movement(tick).and_then(|m| d.mouse.moved(m))
            {
                d.guest.held = d.guest.held.saturating_add(1);
                d.moves = d.moves.wrapping_add(1);
                s.send(&air::acl(handle, &moved))?;
            }
        }
        if let Some(packet) = s.next(5)? {
            d.take(&mut s, &packet)?;
        }
        for line in d.mouse.told.drain(..) {
            say(line);
        }
    }
}

impl Devices {
    fn link(&mut self, which: Which) -> &mut Link {
        match which {
            Which::Host => &mut self.host,
            Which::Guest => &mut self.guest,
        }
    }

    /// The device whose link `handle` is.
    fn of(&self, handle: u16) -> Option<Which> {
        if self.host.handle == Some(handle) {
            Some(Which::Host)
        } else {
            (self.guest.handle == Some(handle)).then_some(Which::Guest)
        }
    }

    /// Has the adapter advertise what it is to at `now`: the device that is not linked, or each
    /// in its turn.
    fn advertise(&mut self, s: &mut Stream, now: u64) -> Result<(), String> {
        let turn_over = |at: u64| now.saturating_sub(at) >= TURN_NS;
        let want = match (self.host.handle.is_some(), self.guest.handle.is_some()) {
            _ if self.alone && self.guest.handle.is_some() => None,
            _ if self.alone => Some(Which::Guest),
            (true, true) => None,
            (true, false) => Some(Which::Guest),
            (false, true) => Some(Which::Host),
            (false, false) => match self.on_air {
                Some((which, at)) if !turn_over(at) => Some(which),
                Some((which, _)) => Some(which.other()),
                None => Some(self.last.other()),
            },
        };
        if want == self.on_air.map(|(which, _)| which) || now < self.quiet {
            return Ok(());
        }
        if self.on_air.take().is_some() {
            // Refused where a link has just ended it.
            let _ = s.command(ENABLE, &[0]);
            self.quiet = now.saturating_add(QUIET_NS);
            return Ok(());
        }
        let Some(which) = want else {
            return Ok(());
        };
        let (address, data) = match which {
            Which::Host => {
                // That the device is LE alone.
                let mut data = vec![3, 2, 1, 4];
                data.resize(32, 0);
                (self.token.address(), data)
            }
            Which::Guest => (self.token.mouse(), mouse::advertising()),
        };
        s.command(ADDRESS, &address)?;
        s.command(PARAMETERS, &EVERY_30_MS)?;
        s.command(DATA, &data)?;
        match s.command(ENABLE, &[1]) {
            Ok(_) => {
                self.on_air = Some((which, now));
                self.last = which;
                Ok(())
            }
            Err(why) if self.host.handle.is_none() && self.guest.handle.is_none() => Err(why),
            Err(why) => {
                say(format!(
                    "the adapter does not advertise beside a link ({why}): the mouse alone from \
                     here on"
                ));
                self.alone = true;
                if let Some(handle) = self.host.handle {
                    let [lo, hi] = handle.to_le_bytes();
                    s.command(0x0406, &[lo, hi, 0x13])?;
                }
                Ok(())
            }
        }
    }

    /// Handles `packet` from the adapter.
    fn take(&mut self, s: &mut Stream, packet: &Packet) -> Result<(), String> {
        if let Some((handle, frame)) = packet.data() {
            if self.of(handle) == Some(Which::Guest) {
                self.data(s, handle, frame)?;
            }
            return Ok(());
        }
        let Some(e) = packet.event() else {
            return Ok(());
        };
        let p = &e.params;
        match e.code {
            hci::LE_META if u8_at(p, 0) == 0x01 && u8_at(p, 1) == 0 => {
                self.on_air = None;
                let which = self.last;
                let link = self.link(which);
                link.handle = Some(hci::handle_at(p, 2));
                link.held = 0;
                link.links = link.links.saturating_add(1);
                if which == Which::Guest {
                    self.mouse.linked(u8_at(p, 5), hci::peer_at(p, 6));
                    say("the mouse is linked");
                } else {
                    say("the host's device is linked");
                }
            }
            hci::LE_META if u8_at(p, 0) == 0x05 => {
                let handle = hci::handle_at(p, 1);
                let mut name = [0; 10];
                for (i, x) in name.iter_mut().enumerate() {
                    *x = u8_at(p, i.saturating_add(3));
                }
                let mut reply = handle.to_le_bytes().to_vec();
                match self.mouse.key(name) {
                    Some(key) if self.of(handle) == Some(Which::Guest) => {
                        reply.extend_from_slice(&key);
                        s.command(0x201a, &reply)?;
                    }
                    _ => {
                        say("a key asked for that the mouse does not have");
                        s.command(0x201b, &reply)?;
                    }
                }
            }
            hci::ENCRYPTION_CHANGE if self.of(hci::handle_at(p, 1)) == Some(Which::Guest) => {
                let handle = hci::handle_at(p, 1);
                if u8_at(p, 0) != 0 || u8_at(p, 3) == 0 {
                    say(format!(
                        "the mouse's encryption: status {:#04x}",
                        u8_at(p, 0)
                    ));
                    return Ok(());
                }
                for pdu in self.mouse.encrypted(s)? {
                    self.send(s, handle, mouse::SECURITY, &pdu)?;
                }
            }
            hci::NUMBER_OF_COMPLETED_PACKETS => self.completed(&e),
            hci::DISCONNECTION_COMPLETE => {
                let Some(which) = self.of(hci::handle_at(p, 1)) else {
                    return Ok(());
                };
                self.link(which).handle = None;
                say(format!(
                    "{} link ended, reason {:#04x}",
                    match which {
                        Which::Host => "the host's device's",
                        Which::Guest => "the mouse's",
                    },
                    u8_at(p, 3)
                ));
            }
            _ => {}
        }
        Ok(())
    }

    /// Sends `pdu` on channel `cid` of the guest's link.
    fn send(&mut self, s: &mut Stream, handle: u16, cid: u16, pdu: &[u8]) -> Result<(), String> {
        self.guest.held = self.guest.held.saturating_add(1);
        s.send(&air::acl(handle, &mouse::frame(cid, pdu)))
    }

    /// Handles a frame of the guest's to the mouse.
    fn data(&mut self, s: &mut Stream, handle: u16, frame: &[u8]) -> Result<(), String> {
        let Some((cid, pdu)) = mouse::unframe(frame) else {
            say(format!(
                "a frame in parts from the guest, {} bytes",
                frame.len()
            ));
            return Ok(());
        };
        match cid {
            mouse::ATT => {
                if let Some(answer) = self.mouse.attribute(pdu) {
                    self.send(s, handle, cid, &answer)?;
                }
            }
            mouse::SECURITY => {
                for answer in self.mouse.pair(pdu, s)? {
                    self.send(s, handle, cid, &answer)?;
                }
            }
            // A signalling request, and not a reply: Command Reject, not understood.
            mouse::SIGNALLING if matches!(u8_at(pdu, 0), 0x06 | 0x12 | 0x14 | 0x17 | 0x19) => {
                self.send(s, handle, cid, &[0x01, u8_at(pdu, 1), 2, 0, 0, 0])?;
            }
            _ => {}
        }
        Ok(())
    }

    /// The packets the adapter has sent, off its count.
    fn completed(&mut self, e: &Event) {
        for i in 0..usize::from(u8_at(&e.params, 0)) {
            let at = i.saturating_mul(4).saturating_add(1);
            if let Some(which) = self.of(hci::handle_at(&e.params, at)) {
                let n = hci::u16_at(&e.params, at.saturating_add(2));
                let link = self.link(which);
                link.held = link.held.saturating_sub(n);
            }
        }
    }
}
