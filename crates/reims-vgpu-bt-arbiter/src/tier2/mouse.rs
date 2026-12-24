//! Tier 3's LE mouse, a HID over GATT device as a guest pairs one: what it advertises, its
//! attributes, its side of a pairing and of a later link's encryption, and its movements. Plain
//! data: the adapter it is on, which also does the pairing's AES-128, is `tier2::linux::mouse`'s,
//! or the virtual controller, for a machine with no real one (`on_radio`).
//!
//! It pairs as the many mice do that have no screen and no keys and no secure connections: LE
//! legacy pairing, Just Works (volume 3, part H, 2.3.5.2). Each check value of that pairing is made
//! from both devices' addresses, so a central that is on the air under another address than its
//! host knows as its own fails it ([`Mouse::pair`] says so).

use crate::hci::{u8_at, u16_at};

#[cfg(unix)]
pub mod on_radio;

/// The mouse's name, as the scripted devices are named.
pub const NAME: &[u8] = b"Scripted mouse";
/// The attribute protocol's channel.
pub const ATT: u16 = 0x0004;
/// LE's signalling channel.
pub const SIGNALLING: u16 = 0x0005;
/// The security manager's channel.
pub const SECURITY: u16 = 0x0006;

/// The appearance of a mouse.
const APPEARANCE: [u8; 2] = [0xc2, 0x03];
/// The longest attribute PDU: the protocol's least, so every one fits the smallest LE packet.
const MTU: usize = 23;

/// A mouse of three buttons with a wheel, its report the buttons, the two movements and the
/// wheel's (HID 1.11, appendix E.10's mouse with a wheel beside).
const REPORT_MAP: [u8; 52] = [
    0x05, 0x01, 0x09, 0x02, 0xa1, 0x01, 0x09, 0x01, 0xa1, 0x00, 0x05, 0x09, 0x19, 0x01, 0x29, 0x03,
    0x15, 0x00, 0x25, 0x01, 0x95, 0x03, 0x75, 0x01, 0x81, 0x02, 0x95, 0x01, 0x75, 0x05, 0x81, 0x01,
    0x05, 0x01, 0x09, 0x30, 0x09, 0x31, 0x09, 0x38, 0x15, 0x81, 0x25, 0x7f, 0x75, 0x08, 0x95, 0x03,
    0x81, 0x06, 0xc0, 0xc0,
];

/// A primary service's declaration.
const SERVICE: u16 = 0x2800;
/// A characteristic's declaration.
const CHARACTERISTIC: u16 = 0x2803;
/// A client's configuration of a characteristic.
const CONFIGURATION: u16 = 0x2902;

// Attribute protocol error codes (volume 3, part F, 3.4.1.1).
const INVALID_HANDLE: u8 = 0x01;
const WRITE_NOT_PERMITTED: u8 = 0x03;
const NOT_AUTHENTICATED: u8 = 0x05;
const NOT_SUPPORTED: u8 = 0x06;
const INVALID_OFFSET: u8 = 0x07;
const NOT_FOUND: u8 = 0x0a;
const NOT_ENCRYPTED: u8 = 0x0f;
const NO_SUCH_GROUP: u8 = 0x10;

/// A key, a random number or a block of the pairing's, least significant byte first, as the
/// security manager's PDUs and HCI carry them.
pub type Block = [u8; 16];

/// What the pairing needs of the adapter and the machine.
pub trait Chip {
    /// `text` encrypted with `key` by AES-128.
    fn encrypt(&mut self, key: &Block, text: &Block) -> Result<Block, String>;
    /// A random block.
    fn random(&mut self) -> Result<Block, String>;
}

/// The advertising data, as LE Set Advertising Data takes it: general discoverable, LE alone,
/// the appearance, the HID service, the name.
pub fn advertising() -> Vec<u8> {
    let mut data = vec![2, 0x01, 0x06, 3, 0x19];
    data.extend_from_slice(&APPEARANCE);
    data.extend_from_slice(&[3, 0x03, 0x12, 0x18]);
    data.push(length(NAME.len().saturating_add(1)));
    data.push(0x09);
    data.extend_from_slice(NAME);
    let mut out = vec![length(data.len())];
    out.append(&mut data);
    out.resize(32, 0);
    out
}

/// `n` as a length's one byte.
fn length(n: usize) -> u8 {
    u8::try_from(n).unwrap_or(u8::MAX)
}

/// An L2CAP basic frame on channel `cid` carrying `pdu`.
pub fn frame(cid: u16, pdu: &[u8]) -> Vec<u8> {
    let len = u16::try_from(pdu.len()).unwrap_or(u16::MAX);
    let mut f = len.to_le_bytes().to_vec();
    f.extend_from_slice(&cid.to_le_bytes());
    f.extend_from_slice(pdu);
    f
}

/// The channel and the PDU of `frame`, where it is a whole one.
pub fn unframe(frame: &[u8]) -> Option<(u16, &[u8])> {
    let pdu = frame.get(4..)?;
    (usize::from(u16_at(frame, 0)) == pdu.len()).then(|| (u16_at(frame, 2), pdu))
}

/// The movement at tick `n`, ten a second: every 10 s, 2 s to the right and 2 s back, then none.
pub fn movement(n: u64) -> Option<(i8, i8)> {
    match n.checked_rem(100).unwrap_or(0) {
        0..20 => Some((4, 2)),
        20..40 => Some((-4, -2)),
        _ => None,
    }
}

/// One attribute; its handle is its place in the table, from 1.
#[derive(Clone, Debug)]
struct Attribute {
    kind: u16,
    value: Vec<u8>,
    /// Whether it is read and written on an encrypted link alone.
    guarded: bool,
    writable: bool,
}

/// The attributes, as they are declared.
#[derive(Clone, Debug, Default)]
struct Table(Vec<Attribute>);

impl Table {
    /// Adds an attribute: its handle.
    fn add(&mut self, kind: u16, value: &[u8], guarded: bool, writable: bool) -> u16 {
        self.0.push(Attribute {
            kind,
            value: value.to_vec(),
            guarded,
            writable,
        });
        u16::try_from(self.0.len()).unwrap_or(u16::MAX)
    }

    fn service(&mut self, uuid: u16) {
        self.add(SERVICE, &uuid.to_le_bytes(), false, false);
    }

    /// Adds a characteristic of `properties`: its value's handle.
    fn characteristic(&mut self, properties: u8, uuid: u16, value: &[u8], guarded: bool) -> u16 {
        let at = u16::try_from(self.0.len()).unwrap_or(u16::MAX);
        let mut declaration = vec![properties];
        declaration.extend_from_slice(&at.saturating_add(2).to_le_bytes());
        declaration.extend_from_slice(&uuid.to_le_bytes());
        self.add(CHARACTERISTIC, &declaration, false, false);
        // Write, and write without an answer.
        self.add(uuid, value, guarded, properties & 0x0c != 0)
    }

    /// The attributes with handles `start` to `end`, each with its handle.
    fn range(&self, start: u16, end: u16) -> impl Iterator<Item = (u16, &Attribute)> {
        (1..=u16::MAX)
            .zip(&self.0)
            .filter(move |(h, _)| (start..=end).contains(h))
    }

    fn at(&self, handle: u16) -> Option<&Attribute> {
        self.0.get(usize::from(handle).checked_sub(1)?)
    }

    fn at_mut(&mut self, handle: u16) -> Option<&mut Attribute> {
        self.0.get_mut(usize::from(handle).checked_sub(1)?)
    }

    /// The last handle of the service declared at `handle`.
    fn service_end(&self, handle: u16) -> u16 {
        let next = self
            .range(handle.saturating_add(1), u16::MAX)
            .find(|(_, a)| a.kind == SERVICE);
        let last = u16::try_from(self.0.len()).unwrap_or(u16::MAX);
        next.map_or(last, |(h, _)| h.saturating_sub(1))
    }
}

/// A pairing's key for the links after it, and the number the central names it by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bond {
    key: Block,
    /// EDIV and Rand, as LE Long Term Key Request gives them: Rand, then EDIV.
    name: [u8; 10],
}

/// A pairing under way.
#[derive(Clone, Copy, Debug, Default)]
struct Pairing {
    request: [u8; 7],
    response: [u8; 7],
    /// The central's check value.
    confirm: Block,
    /// This side's random number.
    random: Block,
    /// The key the link is first encrypted with, once both numbers are told.
    short: Option<Block>,
}

/// The mouse.
#[derive(Debug)]
pub struct Mouse {
    /// Its address, a static random one.
    address: [u8; 6],
    table: Table,
    /// The handles of its report and of the report's configuration.
    report: u16,
    configuration: u16,
    /// The linked central's address type and address.
    central: (u8, [u8; 6]),
    encrypted: bool,
    pairing: Option<Pairing>,
    bond: Option<Bond>,
    /// What happened, in words, for the harness to say.
    pub told: Vec<String>,
}

impl Mouse {
    /// A mouse at `address` that has paired with no one.
    pub fn new(address: [u8; 6]) -> Mouse {
        let mut t = Table::default();
        t.service(0x1800);
        t.characteristic(0x02, 0x2a00, NAME, false);
        t.characteristic(0x02, 0x2a01, &APPEARANCE, false);
        t.service(0x1801);
        t.service(0x180a);
        // The PnP ID: the number kept for tests as the company's, product 1, version 1.0.
        t.characteristic(0x02, 0x2a50, &[1, 0xff, 0xff, 1, 0, 0, 1], false);
        t.service(0x180f);
        t.characteristic(0x12, 0x2a19, &[100], false);
        t.add(CONFIGURATION, &[0, 0], false, true);
        t.service(0x1812);
        // The report protocol; HID 1.11, no country, connectable when it is not linked.
        t.characteristic(0x06, 0x2a4e, &[1], true);
        t.characteristic(0x02, 0x2a4a, &[0x11, 0x01, 0, 0x02], true);
        t.characteristic(0x04, 0x2a4c, &[0], true);
        t.characteristic(0x02, 0x2a4b, &REPORT_MAP, true);
        let report = t.characteristic(0x12, 0x2a4d, &[0; 4], true);
        let configuration = t.add(CONFIGURATION, &[0, 0], true, true);
        // The report's number, none, and its type, input.
        t.add(0x2908, &[0, 1], true, false);
        Mouse {
            address,
            table: t,
            report,
            configuration,
            central: (0, [0; 6]),
            encrypted: false,
            pairing: None,
            bond: None,
            told: Vec::new(),
        }
    }

    /// A central linked: its address type and address on the air. The bond, and what a bonded
    /// central asked for, stay.
    pub fn linked(&mut self, kind: u8, central: [u8; 6]) {
        self.central = (kind & 0x01, central);
        self.encrypted = false;
        self.pairing = None;
        if self.bond.is_none()
            && let Some(c) = self.table.at_mut(self.configuration)
        {
            c.value = vec![0, 0];
        }
    }

    /// What the mouse keeps of its pairing while it is off, where it has paired: the key, what
    /// names it, and whether the central asked for its reports.
    pub fn kept(&self) -> Option<[u8; 27]> {
        let bond = self.bond?;
        let asked = self
            .table
            .at(self.configuration)
            .map_or(0, |c| u8_at(&c.value, 0));
        let mut all = bond.key.into_iter().chain(bond.name).chain([asked]);
        Some(std::array::from_fn(|_| all.next().unwrap_or(0)))
    }

    /// The mouse has the pairing `kept`, of [`Mouse::kept`].
    pub fn keep(&mut self, kept: &[u8; 27]) {
        let byte = |i: usize| u8_at(kept, i);
        self.bond = Some(Bond {
            key: std::array::from_fn(byte),
            name: std::array::from_fn(|i| byte(i.saturating_add(16))),
        });
        if let Some(c) = self.table.at_mut(self.configuration) {
            c.value = vec![byte(26), 0];
        }
    }

    /// Whether it has paired.
    pub fn paired(&self) -> bool {
        self.bond.is_some()
    }

    /// The report of a movement, where the central is to be sent reports.
    pub fn moved(&self, (x, y): (i8, i8)) -> Option<Vec<u8>> {
        let asked = self
            .table
            .at(self.configuration)
            .is_some_and(|c| u8_at(&c.value, 0) & 1 != 0);
        if !asked || !self.encrypted {
            return None;
        }
        let mut pdu = vec![0x1b];
        pdu.extend_from_slice(&self.report.to_le_bytes());
        let [x] = x.to_le_bytes();
        let [y] = y.to_le_bytes();
        pdu.extend_from_slice(&[0, x, y, 0]);
        Some(frame(ATT, &pdu))
    }

    /// Why attribute `a` is not the central's to read or write yet, where it is not.
    fn barred(&self, a: &Attribute) -> Option<u8> {
        (a.guarded && !self.encrypted).then_some(if self.bond.is_some() {
            NOT_ENCRYPTED
        } else {
            NOT_AUTHENTICATED
        })
    }

    /// The frames the mouse answers `whole` with, a frame of the central's.
    pub fn take(&mut self, whole: &[u8], chip: &mut impl Chip) -> Result<Vec<Vec<u8>>, String> {
        let Some((cid, pdu)) = unframe(whole) else {
            let parts = format!("a frame in parts from the guest, {} bytes", whole.len());
            self.told.push(parts);
            return Ok(Vec::new());
        };
        let answers = match cid {
            ATT => self.attribute(pdu).into_iter().collect(),
            SECURITY => self.pair(pdu, chip)?,
            // A signalling request, and not a reply: Command Reject, not understood.
            SIGNALLING if matches!(u8_at(pdu, 0), 0x06 | 0x12 | 0x14 | 0x17 | 0x19) => {
                vec![vec![0x01, u8_at(pdu, 1), 2, 0, 0, 0]]
            }
            _ => Vec::new(),
        };
        Ok(answers.iter().map(|answer| frame(cid, answer)).collect())
    }

    /// The answer to the attribute PDU `pdu`, where it asks for one (volume 3, part F, 3.4).
    pub fn attribute(&mut self, pdu: &[u8]) -> Option<Vec<u8>> {
        let op = u8_at(pdu, 0);
        let handle = u16_at(pdu, 1);
        let answer = match op {
            0x02 => Ok(vec![0x03, length(MTU), 0]),
            0x04 | 0x06 | 0x08 | 0x10 => {
                let end = u16_at(pdu, 3);
                if handle == 0 || handle > end {
                    Err((handle, INVALID_HANDLE))
                } else {
                    self.search(op, handle, end, pdu.get(5..).unwrap_or(&[]))
                }
            }
            0x0a | 0x0c => self.read(op, handle, usize::from(u16_at(pdu, 3))),
            0x12 | 0x52 => {
                let wrote = self.write(handle, pdu.get(3..).unwrap_or(&[]));
                if op == 0x52 {
                    return None;
                }
                wrote.map(|()| vec![0x13])
            }
            // Every other request has an even opcode; a confirmation (0x1e) and the commands
            // (0x40) ask for no answer.
            _ if op & 0x41 == 0 && op != 0x1e => Err((handle, NOT_SUPPORTED)),
            _ => return None,
        };
        Some(answer.unwrap_or_else(|(at, why)| {
            let [lo, hi] = at.to_le_bytes();
            vec![0x01, op, lo, hi, why]
        }))
    }

    /// Find Information, Find By Type Value, Read By Type and Read By Group Type, over handles
    /// `start` to `end`, `what` being the PDU's rest.
    fn search(&self, op: u8, start: u16, end: u16, what: &[u8]) -> Result<Vec<u8>, (u16, u8)> {
        let kind = u16_at(what, 0);
        let mut out = match op {
            0x04 => vec![0x05, 1],
            0x06 => vec![0x07],
            0x08 => vec![0x09, 0],
            _ if kind != SERVICE => return Err((start, NO_SUCH_GROUP)),
            _ => vec![0x11, 6],
        };
        let head = out.len();
        for (h, a) in self.table.range(start, end) {
            let mut item = h.to_le_bytes().to_vec();
            match op {
                0x04 => item.extend_from_slice(&a.kind.to_le_bytes()),
                0x06 if a.kind == kind && Some(a.value.as_slice()) == what.get(2..) => {
                    item.extend_from_slice(&self.table.service_end(h).to_le_bytes());
                }
                0x08 if a.kind == kind && what.len() == 2 => {
                    if let Some(why) = self.barred(a) {
                        if out.len() == head {
                            return Err((h, why));
                        }
                        break;
                    }
                    item.extend(a.value.iter().take(MTU - 4));
                    let size = length(item.len());
                    match out.get_mut(1) {
                        Some(s) if *s == 0 => *s = size,
                        Some(s) if *s == size => {}
                        _ => break,
                    }
                }
                0x10 if a.kind == SERVICE => {
                    item.extend_from_slice(&self.table.service_end(h).to_le_bytes());
                    item.extend_from_slice(&a.value);
                }
                _ => continue,
            }
            if out.len().saturating_add(item.len()) > MTU {
                break;
            }
            out.append(&mut item);
        }
        if out.len() == head {
            Err((start, NOT_FOUND))
        } else {
            Ok(out)
        }
    }

    /// Read, and Read Blob from `offset`.
    fn read(&self, op: u8, handle: u16, offset: usize) -> Result<Vec<u8>, (u16, u8)> {
        let a = self.table.at(handle).ok_or((handle, INVALID_HANDLE))?;
        if let Some(why) = self.barred(a) {
            return Err((handle, why));
        }
        let from = if op == 0x0c { offset } else { 0 };
        let rest = a.value.get(from..).ok_or((handle, INVALID_OFFSET))?;
        let mut out = vec![op.saturating_add(1)];
        out.extend(rest.iter().take(MTU - 1));
        Ok(out)
    }

    fn write(&mut self, handle: u16, value: &[u8]) -> Result<(), (u16, u8)> {
        let a = self.table.at(handle).ok_or((handle, INVALID_HANDLE))?;
        if let Some(why) = self.barred(a) {
            return Err((handle, why));
        }
        if !a.writable {
            return Err((handle, WRITE_NOT_PERMITTED));
        }
        if handle == self.configuration {
            let on = u8_at(value, 0) & 1 != 0;
            self.told.push(format!(
                "the guest asked for the mouse's reports: {}",
                if on { "on" } else { "off" }
            ));
        }
        if let Some(a) = self.table.at_mut(handle) {
            a.value = value.to_vec();
        }
        Ok(())
    }

    /// The PDUs the mouse answers the security manager's `pdu` with (volume 3, part H, 3.5).
    pub fn pair(&mut self, pdu: &[u8], chip: &mut impl Chip) -> Result<Vec<Vec<u8>>, String> {
        let block = |from: usize| -> Block {
            let mut b = [0; 16];
            for (i, x) in b.iter_mut().enumerate() {
                *x = u8_at(pdu, from.saturating_add(i));
            }
            b
        };
        let fail = |why: u8| Ok(vec![vec![0x05, why]]);
        match (u8_at(pdu, 0), self.pairing) {
            (0x01, _) => {
                let mut request = [0; 7];
                for (i, x) in request.iter_mut().enumerate() {
                    *x = u8_at(pdu, i);
                }
                // No input and no output, no key told beside, a bond with no check of the other;
                // the central's identity, and this side's key for the links after.
                let (theirs, ours) = (u8_at(pdu, 5) & 0x02, u8_at(pdu, 6) & 0x01);
                let response = [0x02, 0x03, 0, 0x01, 16, theirs, ours];
                self.pairing = Some(Pairing {
                    request,
                    response,
                    ..Pairing::default()
                });
                self.told.push(format!(
                    "the guest asks to pair, from an address of type {}, its options {:#04x}",
                    self.central.0,
                    u8_at(pdu, 3)
                ));
                Ok(vec![response.to_vec()])
            }
            (0x03, Some(mut p)) => {
                p.confirm = block(1);
                p.random = chip.random()?;
                let ours = self.check(chip, &p, p.random, self.central.0)?;
                self.pairing = Some(p);
                Ok(vec![[&[0x03][..], &ours].concat()])
            }
            (0x04, Some(mut p)) => {
                let theirs = block(1);
                if self.check(chip, &p, theirs, self.central.0)? != p.confirm {
                    let other = self.check(chip, &p, theirs, self.central.0 ^ 1)? == p.confirm;
                    self.told.push(format!(
                        "PAIRING FAILED: the guest's check value is not made from its address on \
                         the air{}",
                        if other {
                            ", but from the same one of the other type"
                        } else {
                            ""
                        }
                    ));
                    self.pairing = None;
                    return fail(0x04);
                }
                // The low halves: the central's, then this side's.
                let halves = theirs
                    .into_iter()
                    .take(8)
                    .chain(p.random.into_iter().take(8));
                let mut text = [0; 16];
                for (x, half) in text.iter_mut().zip(halves) {
                    *x = half;
                }
                p.short = Some(chip.encrypt(&[0; 16], &text)?);
                self.pairing = Some(p);
                Ok(vec![[&[0x04][..], &p.random].concat()])
            }
            (0x05, _) => {
                self.pairing = None;
                self.told.push(format!(
                    "PAIRING FAILED at the guest, reason {:#04x}",
                    u8_at(pdu, 1)
                ));
                Ok(Vec::new())
            }
            (0x03 | 0x04, None) => fail(0x08),
            // Secure connections' own, which the response did not offer.
            (0x0c..=0x0e, _) => fail(0x07),
            // The central's keys, which a mouse has no use for.
            _ => Ok(Vec::new()),
        }
    }

    /// The check value c1 of `random` with the key of no digits, the central's address type taken
    /// as `kind` (volume 3, part H, 2.2.3).
    fn check(
        &self,
        chip: &mut impl Chip,
        p: &Pairing,
        random: Block,
        kind: u8,
    ) -> Result<Block, String> {
        let (first, second) = blocks(p, (kind, self.central.1), (1, self.address));
        let once = chip.encrypt(&[0; 16], &xor(random, first))?;
        chip.encrypt(&[0; 16], &xor(once, second))
    }

    /// The key for LE Long Term Key Request with `name`, its Rand and EDIV: the pairing's own
    /// while it is under way, or the bond's.
    pub fn key(&self, name: [u8; 10]) -> Option<Block> {
        if let Some(short) = self.pairing.and_then(|p| p.short)
            && name == [0; 10]
        {
            return Some(short);
        }
        self.bond.filter(|b| b.name == name).map(|b| b.key)
    }

    /// The link is encrypted: at a pairing's end, the PDUs that tell the central the key for the
    /// links after.
    pub fn encrypted(&mut self, chip: &mut impl Chip) -> Result<Vec<Vec<u8>>, String> {
        self.encrypted = true;
        let Some(p) = self.pairing.take() else {
            self.told
                .push("the guest's link is encrypted by the pairing's key".into());
            return Ok(Vec::new());
        };
        if u8_at(&p.response, 6) & 0x01 == 0 {
            self.told.push("PAIRED, with no key for later links".into());
            return Ok(Vec::new());
        }
        let key = chip.random()?;
        let mut name = [0; 10];
        for (x, r) in name.iter_mut().zip(chip.random()?) {
            *x = r;
        }
        self.bond = Some(Bond { key, name });
        self.told.push("PAIRED".into());
        let (rand, ediv) = name.split_at(8);
        Ok(vec![
            [&[0x06][..], &key].concat(),
            [&[0x07][..], ediv, rand].concat(),
        ])
    }
}

/// `a` xor `b`.
fn xor(mut a: Block, b: Block) -> Block {
    for (x, y) in a.iter_mut().zip(b) {
        *x ^= y;
    }
    a
}

/// The blocks p1 and p2 of c1 for a pairing between `central` and `peripheral`, each an address
/// type and an address (volume 3, part H, 2.2.3).
fn blocks(p: &Pairing, central: (u8, [u8; 6]), peripheral: (u8, [u8; 6])) -> (Block, Block) {
    let mut first = [0; 16];
    let of = [central.0, peripheral.0]
        .into_iter()
        .chain(p.request)
        .chain(p.response);
    for (x, b) in first.iter_mut().zip(of) {
        *x = b;
    }
    let mut second = [0; 16];
    for (x, b) in second
        .iter_mut()
        .zip(peripheral.1.into_iter().chain(central.1))
    {
        *x = b;
    }
    (first, second)
}

#[cfg(test)]
mod tests;
