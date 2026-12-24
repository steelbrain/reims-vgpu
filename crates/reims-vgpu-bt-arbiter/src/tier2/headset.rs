//! The classic headset on the virtual controller's air, for a virtual machine to pair with no real
//! adapter. The virtual controller pairs for it ([`crate::virt::bredr`]); this is what speaks over
//! its links: L2CAP's signalling, a service record of an audio sink that a search finds, and the
//! signalling of its one stream (AVDTP), which a host configures, opens and starts. It plays
//! nothing: the packets of the stream are counted and dropped. It offers no calls (HFP).
//!
//! It keeps its link key in a file, as a headset does while it is off, and pages its host when it
//! is turned on, as one does that was paired before: a few times, until it is linked. On a link it
//! made so, it has the host prove the key, turns encryption on and opens its stream's signalling.
//! While a file of its key's name, ending in `quiet`, is there, it pages no one, as one whose user
//! has the host connect it.
//!
//! The parts of the specifications it speaks: L2CAP (volume 3, part A, 4), SDP (volume 3, part B,
//! 3 and 4), AVDTP 1.3 (8) and A2DP 1.3 (4.3, the SBC codec's element).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use super::mouse::{frame, unframe};
use crate::hci::{u8_at, u16_at};
use crate::virt::Virt;

/// L2CAP's signalling channel on a classic link.
const SIGNALLING: u16 = 0x0001;
/// The first channel of its own.
const FIRST_CHANNEL: u16 = 0x0040;
/// The service discovery's protocol number (PSM).
const SDP: u16 = 0x0001;
/// The audio stream's (AVDTP).
const AVDTP: u16 = 0x0019;
/// The most bytes of a service search's answer in one PDU, which L2CAP's default MTU (672) holds.
const CHUNK: usize = 512;
/// The rounds between two pages of its host, of 10 ms each, and how many it makes.
const PAGE_EVERY: u32 = 500;
const PAGES: u32 = 6;
/// Its stream's endpoint number.
const ENDPOINT: u8 = 1;
/// What its stream takes: media transport, and the SBC codec at every rate, channel mode and
/// block length, with a bit pool of 2 to 53.
const CAPABILITIES: [u8; 10] = [0x01, 0x00, 0x07, 0x06, 0x00, 0x00, 0xff, 0xff, 2, 53];

/// What it does itself on a link it made by its page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Opens {
    /// Nothing: the host's link, or done.
    #[default]
    Nothing,
    /// It asks the host for the key.
    Key,
    /// The host's answer is under way; then its stream's signalling opens.
    Stream,
}

/// A channel between a host and it.
#[derive(Clone, Copy, Debug)]
struct Channel {
    /// The host's end.
    theirs: u16,
    psm: u16,
    /// Whether it carries the stream's packets, not its signalling.
    media: bool,
}

/// The headset as a classic peer of the virtual controller's.
#[derive(Debug)]
pub struct Headset {
    address: [u8; 6],
    /// The file it keeps its key in, and the key.
    file: PathBuf,
    kept: Option<[u8; 16]>,
    /// Its link's handle.
    link: Option<u16>,
    /// The first packets of a frame that is not whole yet.
    parts: Vec<u8>,
    channels: BTreeMap<u16, Channel>,
    /// What the host configured its stream with.
    stream: Vec<u8>,
    rounds: u32,
    pages: u32,
    /// Whether it paged its host for the link to come.
    paged: bool,
    opens: Opens,
    /// The stream's packets it took.
    pub media: u32,
    told: Vec<String>,
}

impl Headset {
    /// The headset at `address`, with the key `file` keeps, where it is there.
    pub fn new(address: [u8; 6], file: PathBuf) -> Headset {
        let kept = fs::read(&file).ok();
        Headset {
            address,
            file,
            kept: kept.and_then(|b| <[u8; 16]>::try_from(b.as_slice()).ok()),
            link: None,
            parts: Vec::new(),
            channels: BTreeMap::new(),
            stream: Vec::new(),
            rounds: 0,
            pages: 0,
            paged: false,
            opens: Opens::Nothing,
            media: 0,
            told: Vec::new(),
        }
    }

    /// Gives the controller's headset the key it kept.
    pub fn wakes(&self, virt: &mut Virt) {
        let host = virt.caps().public;
        let mut classic = virt.air.classic.iter_mut();
        if let Some(key) = self.kept
            && let Some(c) = classic.find(|c| c.address == self.address)
        {
            c.keys.insert(host, key);
        }
    }

    /// Whether `handle` is its link's.
    pub fn has(&self, handle: u16) -> bool {
        self.link == Some(handle)
    }

    /// Sees whether it is linked and which key it holds, after anything the controller did.
    pub fn look(&mut self, virt: &Virt) {
        let link = virt.classic_link(self.address);
        if link != self.link {
            self.link = link;
            self.parts.clear();
            self.channels.clear();
            self.stream.clear();
            self.opens = if link.is_some() && self.paged {
                Opens::Key
            } else {
                Opens::Nothing
            };
            self.paged = false;
            let said = if link.is_some() {
                "linked"
            } else {
                "the link ended"
            };
            self.told.push(said.to_owned());
        }
        let host = virt.caps().public;
        let mut classic = virt.air.classic.iter();
        let key = classic
            .find(|c| c.address == self.address)
            .and_then(|c| c.keys.get(&host).copied());
        if key != self.kept {
            self.kept = key;
            self.told.push("PAIRED: it holds a new key".to_owned());
            if let Some(Err(e)) = key.map(|key| fs::write(&self.file, key)) {
                self.told.push(format!("the key is not kept: {e}"));
            }
        }
    }

    /// One round of the radio: a headset with a key and no link pages its host, a few times, and
    /// goes on with a link it made so.
    pub fn round(&mut self, virt: &mut Virt) {
        if let Some(handle) = self.link {
            self.pages = PAGES;
            self.goes_on(virt, handle);
        }
        if self.kept.is_none() || self.pages >= PAGES {
            return;
        }
        self.rounds = self.rounds.saturating_add(1);
        if self.rounds < PAGE_EVERY {
            return;
        }
        self.rounds = 0;
        if self.file.with_extension("quiet").exists() {
            return;
        }
        if virt.classic_pages(self.address) {
            self.pages = self.pages.saturating_add(1);
            self.paged = true;
            self.told.push("it pages its host".to_owned());
        }
    }

    /// The next step on a link it made by its page ([`Opens`]).
    fn goes_on(&mut self, virt: &mut Virt, handle: u16) {
        match self.opens {
            Opens::Key if virt.classic_authenticates(handle) => self.opens = Opens::Stream,
            Opens::Stream if virt.classic_authenticated(handle) => {
                self.opens = Opens::Nothing;
                self.told.push("THE HOST HAS ITS KEY".to_owned());
                virt.encrypts(handle, true);
                let channel = Channel {
                    theirs: 0,
                    psm: AVDTP,
                    media: false,
                };
                self.channels.insert(FIRST_CHANNEL, channel);
                let [p0, p1] = AVDTP.to_le_bytes();
                let [c0, c1] = FIRST_CHANNEL.to_le_bytes();
                let asks = [0x02, 1, 4, 0, p0, p1, c0, c1];
                virt.peer_sends(handle, &frame(SIGNALLING, &asks));
            }
            _ => {}
        }
    }

    /// What happened since the last time, in words.
    pub fn told(&mut self) -> Vec<String> {
        std::mem::take(&mut self.told)
    }

    /// Answers a frame of the host's, once `packet` is its last.
    pub fn data(&mut self, virt: &mut Virt, handle: u16, packet: &[u8]) {
        self.parts.extend_from_slice(packet);
        let whole = usize::from(u16_at(&self.parts, 0)).saturating_add(4);
        if self.parts.len() < whole {
            return;
        }
        let all = std::mem::take(&mut self.parts);
        for answer in self.take(&all) {
            virt.peer_sends(handle, &answer);
        }
    }

    /// The frames that answer `all`, one of the host's.
    fn take(&mut self, all: &[u8]) -> Vec<Vec<u8>> {
        let Some((cid, pdu)) = unframe(all) else {
            self.told.push("a frame of another length".to_owned());
            return Vec::new();
        };
        if cid == SIGNALLING {
            return self.signals(pdu);
        }
        let Some(channel) = self.channels.get(&cid).copied() else {
            self.told
                .push(format!("data on channel {cid:#06x}, not open"));
            return Vec::new();
        };
        let answer = match channel.psm {
            SDP => search(pdu),
            _ if channel.media => {
                if self.media == 0 {
                    self.told.push("the stream's first packet".to_owned());
                }
                self.media = self.media.saturating_add(1);
                None
            }
            _ => self.stream_signal(pdu),
        };
        answer
            .map(|a| frame(channel.theirs, &a))
            .into_iter()
            .collect()
    }

    /// The answers to the L2CAP signalling commands of `pdu`.
    fn signals(&mut self, pdu: &[u8]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut rest = pdu;
        while rest.len() >= 4 {
            let (code, id) = (u8_at(rest, 0), u8_at(rest, 1));
            let end = usize::from(u16_at(rest, 2)).saturating_add(4);
            let data = rest.get(4..end).unwrap_or(&[]).to_vec();
            rest = rest.get(end..).unwrap_or(&[]);
            self.signal(code, id, &data, &mut out);
        }
        out
    }

    /// The answers to one L2CAP signalling command.
    fn signal(&mut self, code: u8, id: u8, data: &[u8], out: &mut Vec<Vec<u8>>) {
        let mut say = |code: u8, id: u8, words: &[u16], more: &[u8]| {
            let mut body: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            body.extend_from_slice(more);
            let len = u16::try_from(body.len()).unwrap_or(u16::MAX);
            let mut p = vec![code, id];
            p.extend_from_slice(&len.to_le_bytes());
            p.extend_from_slice(&body);
            out.push(frame(SIGNALLING, &p));
        };
        let (first, second) = (u16_at(data, 0), u16_at(data, 2));
        match code {
            // Connection Request: the service discovery's and the stream's are taken, the first
            // of the stream's being its signalling; and its own configuration asked for.
            0x02 if matches!(first, SDP | AVDTP) => {
                let mut free = FIRST_CHANNEL;
                while self.channels.contains_key(&free) {
                    free = free.saturating_add(1);
                }
                let media = first == AVDTP && self.channels.values().any(|c| c.psm == AVDTP);
                let channel = Channel {
                    theirs: second,
                    psm: first,
                    media,
                };
                self.channels.insert(free, channel);
                self.told.push(match (first, media) {
                    (SDP, _) => "a service search opens".to_owned(),
                    (_, false) => "the stream's signalling opens".to_owned(),
                    (_, true) => "THE STREAM'S CHANNEL OPENS".to_owned(),
                });
                say(0x03, id, &[free, second, 0, 0], &[]);
                say(0x04, 1, &[second, 0], &[]);
            }
            0x02 => {
                self.told.push(format!("refuses the service {first:#06x}"));
                say(0x03, id, &[0, second, 0x0002, 0], &[]);
            }
            // Connection Response: to its own request; a pending one is answered once more.
            0x03 => match (self.channels.get_mut(&second), u16_at(data, 4)) {
                (Some(channel), 0) => {
                    channel.theirs = first;
                    self.told.push("the host takes its signalling".to_owned());
                    say(0x04, 2, &[first, 0], &[]);
                }
                (Some(_), 1) | (None, _) => {}
                (Some(_), why) => {
                    self.channels.remove(&second);
                    self.told
                        .push(format!("the host refuses its signalling: {why:#06x}"));
                }
            },
            // Configuration Request: taken as it is.
            0x04 => {
                let theirs = self.channels.get(&first).map_or(0, |c| c.theirs);
                say(0x05, id, &[theirs, 0, 0], &[]);
            }
            // Disconnection Request.
            0x06 => {
                self.channels.remove(&first);
                say(0x07, id, &[first, second], &[]);
            }
            // Echo Request.
            0x08 => say(0x09, id, &[], data),
            // Information Request: the fixed channels are told of, and only signalling is one.
            0x0a => match first {
                0x0002 => say(0x0b, id, &[first, 0], &[0x80, 0, 0, 0]),
                0x0003 => say(0x0b, id, &[first, 0], &[0x02, 0, 0, 0, 0, 0, 0, 0]),
                _ => say(0x0b, id, &[first, 1], &[]),
            },
            // Answers to its own.
            0x01 | 0x05 | 0x07 | 0x09 | 0x0b => {}
            // Command Reject: not understood.
            _ => {
                self.told.push(format!("L2CAP command {code:#04x} unknown"));
                say(0x01, id, &[0], &[]);
            }
        }
    }

    /// The answer to a command of the stream's signalling (AVDTP 1.3, 8.4 to 8.19).
    fn stream_signal(&mut self, pdu: &[u8]) -> Option<Vec<u8>> {
        let (head, signal) = (u8_at(pdu, 0), u8_at(pdu, 1) & 0x3f);
        if head & 0x0f != 0 {
            // An answer, or a command in parts, which none this short comes in.
            self.told.push(format!("a stream packet {head:#04x}"));
            return None;
        }
        let accept = |body: &[u8]| {
            let mut p = vec![head | 0x02, signal];
            p.extend_from_slice(body);
            Some(p)
        };
        let configured = pdu.get(4..).unwrap_or(&[]);
        let (name, answer) = match signal {
            // One audio sink, not in use.
            0x01 => ("discovered", accept(&[ENDPOINT << 2, 0x08])),
            0x02 | 0x0c => ("capabilities read", accept(&CAPABILITIES)),
            0x03 => {
                self.stream = configured.to_vec();
                ("CONFIGURED", accept(&[]))
            }
            0x04 => ("configuration read", accept(&self.stream)),
            0x05 => ("configured anew", accept(&[])),
            0x06 => ("OPENED", accept(&[])),
            0x07 => ("STARTED", accept(&[])),
            0x08 => ("closed", accept(&[])),
            0x09 => ("suspended", accept(&[])),
            0x0a => ("aborted", accept(&[])),
            // General Reject: it knows no other.
            _ => (
                "asked what it does not know",
                Some(vec![head | 0x01, signal]),
            ),
        };
        self.told
            .push(format!("the stream is {name} ({signal:#04x})"));
        answer
    }
}

/// A data element of SDP's (volume 3, part B, 3): its type and size byte, then `body`, at most
/// 255 bytes.
fn sized(kind: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![kind, u8::try_from(body.len()).unwrap_or(u8::MAX)];
    out.extend_from_slice(body);
    out
}

/// A sequence of data elements.
fn sequence(elements: &[Vec<u8>]) -> Vec<u8> {
    sized(0x35, &elements.concat())
}

/// An unsigned number of 16 bits.
fn number(n: u16) -> Vec<u8> {
    let [hi, lo] = n.to_be_bytes();
    vec![0x09, hi, lo]
}

/// A service's or a protocol's number, a UUID of 16 bits.
fn uuid(n: u16) -> Vec<u8> {
    let [hi, lo] = n.to_be_bytes();
    vec![0x19, hi, lo]
}

/// One service record: its handle, the UUIDs a search finds it by, and its attributes.
struct Record {
    handle: u32,
    uuids: &'static [u16],
    attributes: Vec<(u16, Vec<u8>)>,
}

/// Its records: the audio sink, and the device's own identification, whose company is the one
/// kept for tests.
fn records() -> [Record; 2] {
    let handle = |h: u32| {
        let mut e = vec![0x0a];
        e.extend_from_slice(&h.to_be_bytes());
        e
    };
    let browse = sequence(&[uuid(0x1002)]);
    let protocols = sequence(&[
        sequence(&[uuid(0x0100), number(AVDTP)]),
        sequence(&[uuid(0x0019), number(0x0103)]),
    ]);
    let profile = |class, version| sequence(&[sequence(&[uuid(class), number(version)])]);
    [
        Record {
            handle: 0x0001_0000,
            uuids: &[0x110b, 0x0100, 0x0019, 0x1002, 0x110d],
            attributes: vec![
                (0x0000, handle(0x0001_0000)),
                (0x0001, sequence(&[uuid(0x110b)])),
                (0x0004, protocols),
                (0x0005, browse.clone()),
                (0x0009, profile(0x110d, 0x0103)),
                (0x0100, sized(0x25, b"Scripted audio")),
                (0x0311, number(0x0001)),
            ],
        },
        Record {
            handle: 0x0001_0001,
            uuids: &[0x1200, 0x1002],
            attributes: vec![
                (0x0000, handle(0x0001_0001)),
                (0x0001, sequence(&[uuid(0x1200)])),
                (0x0005, browse),
                (0x0009, profile(0x1200, 0x0103)),
                (0x0200, number(0x0103)),
                (0x0201, number(0xffff)),
                (0x0202, number(0x0001)),
                (0x0203, number(0x0100)),
                (0x0204, vec![0x28, 1]),
                (0x0205, number(0x0001)),
            ],
        },
    ]
}

/// The first data element of `p`, a type byte with its size and then its body: the type's byte,
/// the body, and what follows.
fn element(p: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&kind, rest) = p.split_first()?;
    let (len, rest) = match kind & 0x07 {
        n @ 0..=4 => (1usize.checked_shl(n.into()).unwrap_or(0), rest),
        5 => (usize::from(u8_at(rest, 0)), rest.get(1..)?),
        6 => {
            let len = u16::from_be_bytes([u8_at(rest, 0), u8_at(rest, 1)]);
            (usize::from(len), rest.get(2..)?)
        }
        _ => return None,
    };
    Some((kind, rest.get(..len)?, rest.get(len..)?))
}

/// The 16 bits a UUID of any length says, where it is one of the Bluetooth numbers.
fn short(body: &[u8]) -> Option<u16> {
    const BASE: [u8; 12] = [0, 0, 0x10, 0, 0x80, 0, 0, 0x80, 0x5f, 0x9b, 0x34, 0xfb];
    let at = match body.len() {
        2 => 0,
        4 => 2,
        16 if body.get(4..) == Some(BASE.as_slice()) => 2,
        _ => return None,
    };
    let after = usize::saturating_add(at, 1);
    Some(u16::from_be_bytes([u8_at(body, at), u8_at(body, after)]))
}

/// Whether a search's pattern `wanted`, a sequence's body, finds `record`: it has every UUID.
fn finds(record: &Record, mut wanted: &[u8]) -> bool {
    while let Some((_, body, rest)) = element(wanted) {
        if !short(body).is_some_and(|u| record.uuids.contains(&u)) {
            return false;
        }
        wanted = rest;
    }
    true
}

/// The attributes of `record` that `ids`, a sequence's body of numbers and ranges, names, as a
/// sequence.
fn attributes(record: &Record, ids: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for (id, value) in &record.attributes {
        let mut rest = ids;
        while let Some((_, body, after)) = element(rest) {
            let at =
                |n| u16::from_be_bytes([u8_at(body, n), u8_at(body, usize::saturating_add(n, 1))]);
            let named = match body.len() {
                2 => at(0) == *id,
                4 => (at(0)..=at(2)).contains(id),
                _ => false,
            };
            if named {
                out.push(number(*id));
                out.push(value.clone());
                break;
            }
            rest = after;
        }
    }
    sequence(&out)
}

/// The answer to a service discovery request (volume 3, part B, 4.5 to 4.7); None for what is no
/// request.
fn search(pdu: &[u8]) -> Option<Vec<u8>> {
    let (kind, transaction) = (u8_at(pdu, 0), pdu.get(1..3)?);
    let params = pdu.get(5..)?;
    let be = |p: &[u8]| u16::from_be_bytes([u8_at(p, 0), u8_at(p, 1)]);
    let answer = |kind: u8, body: &[u8]| {
        let mut out = vec![kind];
        out.extend_from_slice(transaction);
        out.extend_from_slice(&u16::try_from(body.len()).unwrap_or(u16::MAX).to_be_bytes());
        out.extend_from_slice(body);
        Some(out)
    };
    // Error Response: the request's syntax.
    let wrong = || answer(0x01, &[0x00, 0x03]);
    let all = records();
    let (list, most, state) = match kind {
        0x02 => {
            let Some((_, wanted, _)) = element(params) else {
                return wrong();
            };
            let found: Vec<&Record> = all.iter().filter(|r| finds(r, wanted)).collect();
            let [hi, lo] = u16::try_from(found.len()).unwrap_or(0).to_be_bytes();
            let mut body = vec![hi, lo, hi, lo];
            for r in found {
                body.extend_from_slice(&r.handle.to_be_bytes());
            }
            body.push(0);
            return answer(0x03, &body);
        }
        0x04 => {
            let mut handle = [0; 4];
            for (h, p) in handle.iter_mut().zip(params) {
                *h = *p;
            }
            let rest = params.get(4..).unwrap_or(&[]);
            let Some((_, ids, state)) = rest.get(2..).and_then(element) else {
                return wrong();
            };
            let Some(r) = all.iter().find(|r| r.handle == u32::from_be_bytes(handle)) else {
                // Invalid Service Record Handle.
                return answer(0x01, &[0x00, 0x02]);
            };
            (attributes(r, ids), be(rest), state)
        }
        0x06 => {
            let Some((_, wanted, rest)) = element(params) else {
                return wrong();
            };
            let Some((_, ids, state)) = rest.get(2..).and_then(element) else {
                return wrong();
            };
            let found = all.iter().filter(|r| finds(r, wanted));
            let lists: Vec<Vec<u8>> = found.map(|r| attributes(r, ids)).collect();
            // The two records' lists together pass one byte's length.
            let lists = lists.concat();
            let mut body = vec![0x36];
            body.extend_from_slice(&u16::try_from(lists.len()).unwrap_or(0).to_be_bytes());
            body.extend_from_slice(&lists);
            (body, be(rest), state)
        }
        _ => return None,
    };
    // The bytes from where the last answer ended, which its continuation state says.
    let from = if u8_at(state, 0) == 2 {
        usize::from(be(state.get(1..).unwrap_or(&[])))
    } else {
        0
    };
    let to = from.saturating_add(usize::from(most).min(CHUNK));
    let part = list.get(from..to.min(list.len())).unwrap_or(&[]);
    let mut body = u16::try_from(part.len())
        .unwrap_or(0)
        .to_be_bytes()
        .to_vec();
    body.extend_from_slice(part);
    if to < list.len() {
        body.push(2);
        body.extend_from_slice(&u16::try_from(to).unwrap_or(0).to_be_bytes());
    } else {
        body.push(0);
    }
    answer(kind.saturating_add(1), &body)
}

#[cfg(test)]
mod tests;
