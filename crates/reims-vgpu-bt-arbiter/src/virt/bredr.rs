//! The virtual controller's BR/EDR, beside its LE ([`super::Virt`]): classic peers on its air,
//! which it pages and which page it, which answer its inquiries, and which pair with it. It keeps
//! the rules of a controller that the arbiter must work within (volume 4, part E, 7.1 and 7.7):
//! - one page at a time: a Create Connection while another pages gets Command Disallowed, and so
//!   does one while an inquiry runs, as many controllers answer it;
//! - one link to a peer: a create to a linked peer gets ACL Connection Already Exists;
//! - a peer that pages it is offered to the host (Connection Request) only while its page scan is
//!   on (Write Scan Enable), and waits for Accept or Reject Connection Request within the accept
//!   timeout;
//! - a link's authentication asks the host for the peer's key (Link Key Request) and checks the
//!   host's key against the one the peer holds for the controller's address, failing with PIN or
//!   Key Missing where they differ; without a key it pairs, by secure simple pairing where the
//!   host turned it on and by PIN otherwise, and the peer keeps the new key in place of any it
//!   held for that address;
//! - each reply of the host's names the peer whose step it answers, and a reply no link waits
//!   for gets Unknown Connection Identifier.
//!
//! Its peers ([`Classic`]): an audio sink, a classic keyboard, and a game controller that pairs
//! only in its pairing mode and clears its keys on entering it. Every page on the air, the
//! controller's and a peer's to it, is logged with the addresses it carried
//! ([`super::Frame::Page`]).
//!
//! Its time is its radio's rounds ([`super::Virt::tick`]): a page reaches a present peer at the
//! next round, and one to a peer that does not answer times out after [`PAGE_ROUNDS`]; an offered
//! connection waits [`ACCEPT_ROUNDS`]; an inquiry reports each discoverable peer once, and runs a
//! round for each unit of its length. The events that follow a command's answer (a link's
//! completion after the host accepts it, a pairing's steps) come at the next round.

use std::collections::{BTreeMap, BTreeSet};

use reims_vgpu_wireless::bluetooth::h4;

use super::{Frame, Virt};
use crate::hci::{self, u8_at};

/// Inquiry Complete.
const INQUIRY_COMPLETE: u8 = 0x01;
/// Inquiry Result.
const INQUIRY_RESULT: u8 = 0x02;
/// Connection Request.
const CONNECTION_REQUEST: u8 = 0x04;
/// Authentication Complete.
const AUTHENTICATION_COMPLETE: u8 = 0x06;
/// Role Change.
const ROLE_CHANGE: u8 = 0x12;
/// PIN Code Request.
const PIN_CODE_REQUEST: u8 = 0x16;
/// Link Key Request.
const LINK_KEY_REQUEST: u8 = 0x17;
/// Link Key Notification.
const LINK_KEY_NOTIFICATION: u8 = 0x18;
/// Inquiry Result with RSSI.
const INQUIRY_RESULT_RSSI: u8 = 0x22;
/// Extended Inquiry Result.
const EXTENDED_INQUIRY_RESULT: u8 = 0x2f;
/// IO Capability Request.
const IO_CAPABILITY_REQUEST: u8 = 0x31;
/// IO Capability Response.
const IO_CAPABILITY_RESPONSE: u8 = 0x32;
/// User Confirmation Request.
const USER_CONFIRMATION_REQUEST: u8 = 0x33;
/// Simple Pairing Complete.
const SIMPLE_PAIRING_COMPLETE: u8 = 0x36;

/// Page Timeout.
pub const PAGE_TIMEOUT: u8 = 0x04;
/// Authentication Failure.
pub const AUTHENTICATION_FAILURE: u8 = 0x05;
/// PIN or Key Missing.
pub const KEY_MISSING: u8 = 0x06;
/// ACL Connection Already Exists.
pub const ALREADY_EXISTS: u8 = 0x0b;
/// Connection Accept Timeout Exceeded.
pub const ACCEPT_TIMEOUT: u8 = 0x10;
/// Pairing Not Allowed.
pub const PAIRING_NOT_ALLOWED: u8 = 0x18;

/// An ACL link's type, in Connection Request and Connection Complete.
const ACL: u8 = 0x01;
/// Accept Connection Request's role that makes the controller the link's central.
const BECOME_CENTRAL: u8 = 0x00;

/// The general inquiry access code's LAP, 0x9E8B33, in HCI's byte order.
pub const GIAC: [u8; 3] = [0x33, 0x8b, 0x9e];
/// The limited inquiry access code's LAP, 0x9E8B00, in HCI's byte order.
pub const LIAC: [u8; 3] = [0x00, 0x8b, 0x9e];
/// The class of device's limited discoverable mode bit (bit 13), in its second byte.
const LIMITED: u8 = 0x20;

/// The rounds a page to a peer that does not answer runs before it ends in Page Timeout.
pub const PAGE_ROUNDS: u32 = 4;
/// The rounds an offered connection waits for the host's answer before it ends in Connection
/// Accept Timeout Exceeded.
pub const ACCEPT_ROUNDS: u32 = 20;
/// The numeric value every secure simple pairing shows.
pub const NUMERIC: u32 = 123_456;
/// The authentication requirements a peer answers in its IO capability: general bonding, no
/// protection from a man in the middle.
const PEER_AUTH: u8 = 0x04;

/// A classic peer on the air.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classic {
    /// Its address.
    pub address: [u8; 6],
    /// Its class of device, in HCI's byte order.
    pub class: [u8; 3],
    /// Its name, which its extended inquiry response carries.
    pub name: Vec<u8>,
    /// Its IO capability (volume 4, part E, 7.7.41): 0x00 display only, 0x01 display with yes
    /// and no, 0x02 keyboard only, 0x03 no input and no output.
    pub io: u8,
    /// Whether it answers pages (its page scan is on).
    pub connectable: bool,
    /// Whether it answers inquiries (its inquiry scan is on).
    pub discoverable: bool,
    /// Whether it takes a new pairing.
    pub pairable: bool,
    /// Whether its pairing mode clears every key it holds, as some game controllers do.
    pub clears_keys: bool,
    /// The PIN it pairs with by legacy pairing.
    pub pin: Vec<u8>,
    /// The link keys it holds, by the remote address each is for: one for each address.
    pub keys: BTreeMap<[u8; 6], [u8; 16]>,
    /// The RSSI it is heard at.
    pub rssi: u8,
}

impl Classic {
    /// A peer of `class`, named `name`, with IO capability `io`: connectable, not discoverable,
    /// pairable, with PIN 0000 and no key.
    fn new(address: [u8; 6], class: [u8; 3], name: &[u8], io: u8) -> Classic {
        Classic {
            address,
            class,
            name: name.to_vec(),
            io,
            connectable: true,
            discoverable: false,
            pairable: true,
            clears_keys: false,
            pin: b"0000".to_vec(),
            keys: BTreeMap::new(),
            rssi: 0xc4,
        }
    }

    /// An audio sink, a headset: class 0x240404 (audio and rendering; audio and video, a
    /// wearable headset), with no input or output.
    pub fn sink(address: [u8; 6]) -> Classic {
        Classic::new(address, [0x04, 0x04, 0x24], b"sink", 0x03)
    }

    /// A classic keyboard: class 0x000540 (a peripheral, a keyboard), which types a passkey.
    pub fn keyboard(address: [u8; 6]) -> Classic {
        Classic::new(address, [0x40, 0x05, 0x00], b"keyboard", 0x02)
    }

    /// A game controller: class 0x000508 (a peripheral, a gamepad), with no input or output. It
    /// pairs only in its pairing mode ([`Classic::pairing_mode`]), which clears the keys it holds.
    pub fn controller(address: [u8; 6]) -> Classic {
        let mut c = Classic::new(address, [0x08, 0x05, 0x00], b"pad", 0x03);
        c.pairable = false;
        c.clears_keys = true;
        c
    }

    /// Its pairing mode, as its button enters it: discoverable and pairable, and its keys
    /// cleared where it clears them.
    pub fn pairing_mode(&mut self) {
        self.discoverable = true;
        self.pairable = true;
        if self.clears_keys {
            self.keys.clear();
        }
    }

    /// Its extended inquiry response: its complete local name, then zeros to the response's
    /// 240 bytes.
    pub fn eir(&self) -> Vec<u8> {
        let len = self.name.len().saturating_add(1);
        let mut eir = vec![u8::try_from(len).unwrap_or(u8::MAX), 0x09];
        eir.extend_from_slice(&self.name);
        eir.resize(240, 0);
        eir
    }
}

/// What a link's authentication waits for from the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    /// Link Key Request Reply or its Negative Reply.
    Key,
    /// IO Capability Request Reply or its Negative Reply.
    Io,
    /// User Confirmation Request Reply or its Negative Reply.
    Confirm,
    /// PIN Code Request Reply or its Negative Reply.
    Pin,
}

/// A link's authentication under way: whether the host asked for it (Authentication Requested),
/// which it is told the end of, and what it waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Auth {
    by_host: bool,
    wait: Wait,
}

/// A classic link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClassicLink {
    /// The peer's address.
    peer: [u8; 6],
    /// Its authentication under way.
    auth: Option<Auth>,
    /// Whether it was authenticated.
    authenticated: bool,
}

/// The page under way: the peer, and the rounds it has paged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Page {
    peer: [u8; 6],
    rounds: u32,
}

/// The inquiry under way.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Inquiry {
    /// The inquiry access code's LAP.
    lap: [u8; 3],
    /// The rounds left.
    rounds: u32,
    /// The most responses it takes, 0 for no limit.
    limit: u8,
    /// The peers it reported.
    reported: BTreeSet<[u8; 6]>,
}

/// The controller's BR/EDR state, which its Reset clears.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Bredr {
    /// Write Scan Enable's value: bit 0 inquiry scan, bit 1 page scan.
    scan: u8,
    /// Write Inquiry Mode's value: 0 standard results, 1 with RSSI, 2 extended.
    inquiry_mode: u8,
    /// Write Simple Pairing Mode's value.
    simple_pairing: u8,
    /// Write Secure Connections Host Support's value.
    secure_connections: u8,
    /// The page under way.
    page: Option<Page>,
    /// The connections offered to the host and not answered, by peer, with the rounds each
    /// waited.
    offered: BTreeMap<[u8; 6], u32>,
    /// The inquiry under way.
    inquiry: Option<Inquiry>,
    /// The classic links, by handle.
    links: BTreeMap<u16, ClassicLink>,
    /// The pairings made, which number their keys.
    pairings: u8,
}

impl Bredr {
    /// Whether `handle` is a classic link's.
    pub(super) fn has(&self, handle: u16) -> bool {
        self.links.contains_key(&handle)
    }
}

/// The BR/EDR commands the controller answers ([`Virt::classic_command`]).
const COMMANDS: [u16; 23] = [
    0x0401, // Inquiry
    0x0402, // Inquiry Cancel
    0x0405, // Create Connection
    0x0408, // Create Connection Cancel
    0x0409, // Accept Connection Request
    0x040a, // Reject Connection Request
    0x040b, // Link Key Request Reply
    0x040c, // Link Key Request Negative Reply
    0x040d, // PIN Code Request Reply
    0x040e, // PIN Code Request Negative Reply
    0x0411, // Authentication Requested
    0x042b, // IO Capability Request Reply
    0x042c, // User Confirmation Request Reply
    0x042d, // User Confirmation Request Negative Reply
    0x0434, // IO Capability Request Negative Reply
    0x0c19, // Read Scan Enable
    0x0c1a, // Write Scan Enable
    0x0c44, // Read Inquiry Mode
    0x0c45, // Write Inquiry Mode
    0x0c55, // Read Simple Pairing Mode
    0x0c56, // Write Simple Pairing Mode
    0x0c79, // Read Secure Connections Host Support
    0x0c7a, // Write Secure Connections Host Support
];

/// Whether the controller's BR/EDR answers `op` ([`COMMANDS`]).
pub(super) fn takes(op: u16) -> bool {
    COMMANDS.contains(&op)
}

impl Virt {
    /// The handle of the classic link to `peer`, where it has one.
    pub fn classic_link(&self, peer: [u8; 6]) -> Option<u16> {
        self.bredr
            .links
            .iter()
            .find(|(h, l)| l.peer == peer && self.links.contains_key(*h))
            .map(|(h, _)| *h)
    }

    /// Whether `handle` is a classic link's.
    pub fn is_classic(&self, handle: u16) -> bool {
        self.bredr.has(handle) && self.links.contains_key(&handle)
    }

    /// Whether the classic link `handle` was authenticated.
    pub fn classic_authenticated(&self, handle: u16) -> bool {
        let link = self.bredr.links.get(&handle);
        self.is_classic(handle) && link.is_some_and(|l| l.authenticated)
    }

    /// The classic peer at `address` pages the controller, as a keyboard reconnecting does: it
    /// is offered to the host (Connection Request) where the controller's page scan is on and no
    /// link to it or offer of it stands. Whether it was offered.
    pub fn classic_pages(&mut self, address: [u8; 6]) -> bool {
        self.prune_classic();
        let Some(class) = self.peer(address).map(|c| c.class) else {
            return false;
        };
        let stands =
            self.classic_link(address).is_some() || self.bredr.offered.contains_key(&address);
        if self.bredr.scan & 0x02 == 0 || stands {
            return false;
        }
        let to = self.caps.public;
        self.air.log.push(Frame::Page { from: address, to });
        self.bredr.offered.insert(address, 0);
        let mut p = address.to_vec();
        p.extend_from_slice(&class);
        p.push(ACL);
        self.event(CONNECTION_REQUEST, &p);
        true
    }

    /// The peer on the classic link `handle` authenticates it, as a keyboard does on
    /// reconnecting: the controller asks the host for the peer's key (Link Key Request), and the
    /// host is not told the end (it did not ask). Whether it asked.
    pub fn classic_authenticates(&mut self, handle: u16) -> bool {
        self.prune_classic();
        let Some(link) = self.bredr.links.get_mut(&handle) else {
            return false;
        };
        if link.auth.is_some() {
            return false;
        }
        link.auth = Some(Auth {
            by_host: false,
            wait: Wait::Key,
        });
        let peer = link.peer;
        self.event(LINK_KEY_REQUEST, &peer);
        true
    }

    /// One round of the BR/EDR radio ([`Virt::tick`]): the page goes on, offered connections
    /// wait, and the inquiry reports.
    pub(super) fn classic_round(&mut self) {
        self.prune_classic();
        self.page_round();
        self.offer_round();
        self.inquiry_round();
    }

    /// A BR/EDR command ([`takes`]).
    pub(super) fn classic_command(&mut self, op: u16, p: &[u8]) {
        self.prune_classic();
        match op {
            0x0401 => self.inquiry(p),
            0x0402 => {
                let status = if self.bredr.inquiry.take().is_some() {
                    0
                } else {
                    hci::COMMAND_DISALLOWED
                };
                self.complete(op, &[status]);
            }
            0x0405 => self.create(p),
            0x0408 => self.create_cancel(p),
            0x0409 | 0x040a => self.answer_offer(op, p),
            0x0411 => self.authentication_requested(p),
            0x040b..=0x040e | 0x042b..=0x042d | 0x0434 => self.pairing_reply(op, p),
            0x0c19 => self.complete(op, &[0, self.bredr.scan]),
            0x0c1a => {
                self.bredr.scan = u8_at(p, 0);
                self.complete(op, &[0]);
            }
            0x0c44 => self.complete(op, &[0, self.bredr.inquiry_mode]),
            0x0c45 => {
                let mode = u8_at(p, 0);
                let status = if mode <= 2 {
                    self.bredr.inquiry_mode = mode;
                    0
                } else {
                    hci::INVALID_PARAMETERS
                };
                self.complete(op, &[status]);
            }
            0x0c55 => self.complete(op, &[0, self.bredr.simple_pairing]),
            0x0c56 => {
                self.bredr.simple_pairing = u8_at(p, 0);
                self.complete(op, &[0]);
            }
            0x0c79 => self.complete(op, &[0, self.bredr.secure_connections]),
            0x0c7a => {
                self.bredr.secure_connections = u8_at(p, 0);
                self.complete(op, &[0]);
            }
            _ => self.complete(op, &[hci::UNKNOWN_COMMAND]),
        }
    }

    /// Forgets the classic state of links that ended (Disconnect, the peer's leaving, a Reset).
    fn prune_classic(&mut self) {
        let links = &self.links;
        self.bredr.links.retain(|h, _| links.contains_key(h));
    }

    /// The classic peer at `address`, where it is on the air.
    fn peer(&self, address: [u8; 6]) -> Option<&Classic> {
        self.air.classic.iter().find(|c| c.address == address)
    }

    /// An event that comes at the next round.
    fn soon(&mut self, code: u8, params: &[u8]) {
        self.later.push(h4::event(code, params));
    }

    /// A new classic link to `peer`, of which the controller is the central or not.
    fn classic_opened(&mut self, peer: [u8; 6], central: bool) -> u16 {
        let handle = self.new_link(peer, central);
        let link = ClassicLink {
            peer,
            auth: None,
            authenticated: false,
        };
        self.bredr.links.insert(handle, link);
        handle
    }

    /// Inquiry: refused while one runs; else it starts, reporting from the next round.
    fn inquiry(&mut self, p: &[u8]) {
        if self.bredr.inquiry.is_some() {
            self.status(0x0401, hci::COMMAND_DISALLOWED);
            return;
        }
        self.bredr.inquiry = Some(Inquiry {
            lap: [u8_at(p, 0), u8_at(p, 1), u8_at(p, 2)],
            rounds: u32::from(u8_at(p, 3)).max(1),
            limit: u8_at(p, 4),
            reported: BTreeSet::new(),
        });
        self.status(0x0401, 0);
    }

    /// Create Connection: refused toward a linked peer, and while a page or an inquiry runs;
    /// else the page starts, on the air at once.
    fn create(&mut self, p: &[u8]) {
        let peer = addr_at(p, 0);
        let status = if self.classic_link(peer).is_some() {
            ALREADY_EXISTS
        } else if self.bredr.page.is_some() || self.bredr.inquiry.is_some() {
            hci::COMMAND_DISALLOWED
        } else {
            self.bredr.page = Some(Page { peer, rounds: 0 });
            let from = self.caps.public;
            self.air.log.push(Frame::Page { from, to: peer });
            0
        };
        self.status(0x0405, status);
    }

    /// Create Connection Cancel: the page to the peer ends, and its Connection Complete says
    /// Unknown Connection Identifier; with no page to it, the answer says why.
    fn create_cancel(&mut self, p: &[u8]) {
        let peer = addr_at(p, 0);
        let paging = self.bredr.page.is_some_and(|page| page.peer == peer);
        let status = if paging {
            self.bredr.page = None;
            0
        } else if self.classic_link(peer).is_some() {
            ALREADY_EXISTS
        } else {
            hci::UNKNOWN_CONNECTION
        };
        let mut r = vec![status];
        r.extend_from_slice(&peer);
        self.complete(0x0408, &r);
        if paging {
            let e = connection_complete(hci::UNKNOWN_CONNECTION, 0, peer);
            self.event(hci::CONNECTION_COMPLETE, &e);
        }
    }

    /// Accept or Reject Connection Request: for a peer offered and not answered; the link
    /// completes, or fails with the host's reason, at the next round. A host that takes the
    /// central's role gets the Role Change first.
    fn answer_offer(&mut self, op: u16, p: &[u8]) {
        let peer = addr_at(p, 0);
        if self.bredr.offered.remove(&peer).is_none() {
            self.status(op, hci::UNKNOWN_CONNECTION);
            return;
        }
        self.status(op, 0);
        if op == 0x040a {
            let e = connection_complete(u8_at(p, 6), 0, peer);
            self.soon(hci::CONNECTION_COMPLETE, &e);
            return;
        }
        let central = u8_at(p, 6) == BECOME_CENTRAL;
        let handle = self.classic_opened(peer, central);
        if central {
            let mut r = vec![0];
            r.extend_from_slice(&peer);
            r.push(BECOME_CENTRAL);
            self.soon(ROLE_CHANGE, &r);
        }
        let e = connection_complete(0, handle, peer);
        self.soon(hci::CONNECTION_COMPLETE, &e);
    }

    /// Authentication Requested: on a classic link with none under way, the controller asks
    /// the host for the peer's key at the next round.
    fn authentication_requested(&mut self, p: &[u8]) {
        let handle = hci::handle_at(p, 0);
        let Some(link) = self.bredr.links.get_mut(&handle) else {
            self.status(0x0411, hci::UNKNOWN_CONNECTION);
            return;
        };
        if link.auth.is_some() {
            self.status(0x0411, hci::COMMAND_DISALLOWED);
            return;
        }
        link.auth = Some(Auth {
            by_host: true,
            wait: Wait::Key,
        });
        let peer = link.peer;
        self.status(0x0411, 0);
        self.soon(LINK_KEY_REQUEST, &peer);
    }

    /// The host's reply to a step of a link's authentication, naming its peer: answered with its
    /// status and the address, Unknown Connection Identifier where no link to the peer waits for
    /// that reply; then the authentication's next step, at the next round.
    fn pairing_reply(&mut self, op: u16, p: &[u8]) {
        let peer = addr_at(p, 0);
        let want = match op {
            0x040b | 0x040c => Wait::Key,
            0x040d | 0x040e => Wait::Pin,
            0x042b | 0x0434 => Wait::Io,
            _ => Wait::Confirm,
        };
        let found = self
            .bredr
            .links
            .iter()
            .find(|(_, l)| l.peer == peer && l.auth.is_some_and(|a| a.wait == want))
            .and_then(|(h, l)| l.auth.map(|a| (*h, a)));
        let Some((handle, auth)) = found else {
            let mut r = vec![hci::UNKNOWN_CONNECTION];
            r.extend_from_slice(&peer);
            self.complete(op, &r);
            return;
        };
        let mut r = vec![0];
        r.extend_from_slice(&peer);
        self.complete(op, &r);
        let local = self.caps.public;
        // What the peer brings to this step: whether it pairs, its IO capability, whether the
        // host's PIN is its own, and the key it holds for the controller's address.
        let pin = {
            let len = usize::from(u8_at(p, 6)).min(16);
            p.get(7..).and_then(|rest| rest.get(..len)).unwrap_or(&[])
        };
        let (pairable, io, pin_ok, held) = match self.peer(peer) {
            Some(c) => (
                c.pairable,
                c.io,
                c.pin.as_slice() == pin,
                c.keys.get(&local).copied(),
            ),
            None => (false, 0x03, false, None),
        };
        match op {
            0x040b => {
                let status = if held == Some(key_at(p, 6)) {
                    0
                } else {
                    KEY_MISSING
                };
                self.authenticated(handle, auth, status);
            }
            0x040c if self.bredr.simple_pairing != 0 => {
                self.waits(handle, Wait::Io);
                self.soon(IO_CAPABILITY_REQUEST, &peer);
            }
            0x040c => {
                self.waits(handle, Wait::Pin);
                self.soon(PIN_CODE_REQUEST, &peer);
            }
            0x042b if !pairable => self.unpaired(handle, auth, peer, PAIRING_NOT_ALLOWED, true),
            0x042b => {
                let mut r = peer.to_vec();
                r.extend_from_slice(&[io, 0x00, PEER_AUTH]);
                self.soon(IO_CAPABILITY_RESPONSE, &r);
                let mut c = peer.to_vec();
                c.extend_from_slice(&NUMERIC.to_le_bytes());
                self.soon(USER_CONFIRMATION_REQUEST, &c);
                self.waits(handle, Wait::Confirm);
            }
            0x0434 => self.unpaired(handle, auth, peer, u8_at(p, 6), true),
            0x042c => self.bonded(handle, auth, peer, true),
            0x042d => self.unpaired(handle, auth, peer, AUTHENTICATION_FAILURE, true),
            0x040d if !pairable => self.unpaired(handle, auth, peer, PAIRING_NOT_ALLOWED, false),
            0x040d if pin_ok => self.bonded(handle, auth, peer, false),
            0x040d => self.unpaired(handle, auth, peer, AUTHENTICATION_FAILURE, false),
            _ => self.unpaired(handle, auth, peer, KEY_MISSING, false),
        }
    }

    /// The link `handle`'s authentication now waits for `wait`.
    fn waits(&mut self, handle: u16, wait: Wait) {
        let link = self.bredr.links.get_mut(&handle);
        if let Some(a) = link.and_then(|l| l.auth.as_mut()) {
            a.wait = wait;
        }
    }

    /// The link `handle`'s authentication ends with `status`: the link is authenticated on
    /// success, and the host told where it asked (Authentication Complete).
    fn authenticated(&mut self, handle: u16, auth: Auth, status: u8) {
        if let Some(link) = self.bredr.links.get_mut(&handle) {
            link.auth = None;
            link.authenticated |= status == 0;
        }
        if auth.by_host {
            let [lo, hi] = handle.to_le_bytes();
            self.soon(AUTHENTICATION_COMPLETE, &[status, lo, hi]);
        }
    }

    /// A pairing with `peer` ends without a key, with `status`: Simple Pairing Complete where it
    /// was secure simple pairing, then the authentication's end.
    fn unpaired(&mut self, handle: u16, auth: Auth, peer: [u8; 6], status: u8, simple: bool) {
        if simple {
            let mut r = vec![status];
            r.extend_from_slice(&peer);
            self.soon(SIMPLE_PAIRING_COMPLETE, &r);
        }
        self.authenticated(handle, auth, status);
    }

    /// A pairing with `peer` makes a new key: the peer keeps it for the controller's address, in
    /// place of any it held, and the host is told it (Link Key Notification) with the type the
    /// pairing made: a combination key by PIN, and an unauthenticated one by secure simple
    /// pairing, from P-256 where the host turned secure connections on and from P-192 else.
    fn bonded(&mut self, handle: u16, auth: Auth, peer: [u8; 6], simple: bool) {
        self.bredr.pairings = self.bredr.pairings.wrapping_add(1);
        let local = self.caps.public;
        let key = new_key(peer, local, self.bredr.pairings);
        if let Some(c) = self.air.classic.iter_mut().find(|c| c.address == peer) {
            c.keys.insert(local, key);
        }
        if simple {
            let mut r = vec![0];
            r.extend_from_slice(&peer);
            self.soon(SIMPLE_PAIRING_COMPLETE, &r);
        }
        let kind = match (simple, self.bredr.secure_connections != 0) {
            (false, _) => 0x00,
            (true, true) => 0x07,
            (true, false) => 0x04,
        };
        let mut n = peer.to_vec();
        n.extend_from_slice(&key);
        n.push(kind);
        self.soon(LINK_KEY_NOTIFICATION, &n);
        self.authenticated(handle, auth, 0);
    }

    /// The page goes on: it connects to its peer where the peer answers pages, and ends in Page
    /// Timeout after [`PAGE_ROUNDS`] where it does not.
    fn page_round(&mut self) {
        let Some(page) = self.bredr.page else {
            return;
        };
        if self.peer(page.peer).is_some_and(|c| c.connectable) {
            self.bredr.page = None;
            let handle = self.classic_opened(page.peer, true);
            let e = connection_complete(0, handle, page.peer);
            self.event(hci::CONNECTION_COMPLETE, &e);
            return;
        }
        let rounds = page.rounds.saturating_add(1);
        if rounds >= PAGE_ROUNDS {
            self.bredr.page = None;
            let e = connection_complete(PAGE_TIMEOUT, 0, page.peer);
            self.event(hci::CONNECTION_COMPLETE, &e);
        } else {
            self.bredr.page = Some(Page { rounds, ..page });
        }
    }

    /// The offered connections wait: one the host has not answered in [`ACCEPT_ROUNDS`] ends in
    /// Connection Accept Timeout Exceeded.
    fn offer_round(&mut self) {
        let mut ended = Vec::new();
        for (peer, rounds) in &mut self.bredr.offered {
            *rounds = rounds.saturating_add(1);
            if *rounds >= ACCEPT_ROUNDS {
                ended.push(*peer);
            }
        }
        for peer in ended {
            self.bredr.offered.remove(&peer);
            let e = connection_complete(ACCEPT_TIMEOUT, 0, peer);
            self.event(hci::CONNECTION_COMPLETE, &e);
        }
    }

    /// The inquiry reports each discoverable peer it has not reported (only those in limited
    /// discoverable mode for the limited code), up to its limit, and completes once its rounds
    /// or its responses are done.
    fn inquiry_round(&mut self) {
        let Some(mut inquiry) = self.bredr.inquiry.take() else {
            return;
        };
        let limited = inquiry.lap == LIAC;
        let found: Vec<Classic> = self
            .air
            .classic
            .iter()
            .filter(|c| c.discoverable && !inquiry.reported.contains(&c.address))
            .filter(|c| !limited || c.class[1] & LIMITED != 0)
            .cloned()
            .collect();
        let full = |i: &Inquiry| i.limit != 0 && i.reported.len() >= usize::from(i.limit);
        for c in found {
            if full(&inquiry) {
                break;
            }
            inquiry.reported.insert(c.address);
            let (code, p) = self.inquiry_result(&c);
            self.event(code, &p);
        }
        inquiry.rounds = inquiry.rounds.saturating_sub(1);
        if inquiry.rounds == 0 || full(&inquiry) {
            self.event(INQUIRY_COMPLETE, &[0]);
        } else {
            self.bredr.inquiry = Some(inquiry);
        }
    }

    /// An inquiry's result for the peer `c`, in the form Write Inquiry Mode asked for: its code
    /// and parameters, one response each.
    fn inquiry_result(&self, c: &Classic) -> (u8, Vec<u8>) {
        // One response, its address and page scan repetition mode R1.
        let mut p = vec![1];
        p.extend_from_slice(&c.address);
        p.push(0x01);
        if self.bredr.inquiry_mode == 0 {
            p.extend_from_slice(&[0, 0]);
            p.extend_from_slice(&c.class);
            p.extend_from_slice(&[0, 0]);
            return (INQUIRY_RESULT, p);
        }
        p.push(0);
        p.extend_from_slice(&c.class);
        p.extend_from_slice(&[0, 0]);
        p.push(c.rssi);
        if self.bredr.inquiry_mode == 2 {
            p.extend_from_slice(&c.eir());
            (EXTENDED_INQUIRY_RESULT, p)
        } else {
            (INQUIRY_RESULT_RSSI, p)
        }
    }
}

/// The parameters of a Connection Complete for an ACL link to `peer`, unencrypted.
fn connection_complete(status: u8, handle: u16, peer: [u8; 6]) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    let mut p = vec![status, lo, hi];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[ACL, 0x00]);
    p
}

/// The address at `at` of `p`, zeros past its end.
fn addr_at(p: &[u8], at: usize) -> [u8; 6] {
    let mut a = [0u8; 6];
    for (i, b) in a.iter_mut().enumerate() {
        *b = u8_at(p, i.saturating_add(at));
    }
    a
}

/// The link key at `at` of `p`, zeros past its end.
fn key_at(p: &[u8], at: usize) -> [u8; 16] {
    let mut k = [0u8; 16];
    for (i, b) in k.iter_mut().enumerate() {
        *b = u8_at(p, i.saturating_add(at));
    }
    k
}

/// A stand-in for the key a pairing makes, from the two addresses and the pairing's number:
/// sixteen bytes that differ from one pairing to the next, never all zeros.
fn new_key(peer: [u8; 6], local: [u8; 6], n: u8) -> [u8; 16] {
    let mut key = [0u8; 16];
    for (i, k) in key.iter_mut().enumerate() {
        let a = u8_at(&peer, i.checked_rem(6).unwrap_or(0));
        let b = u8_at(&local, i.wrapping_add(1).checked_rem(6).unwrap_or(0));
        let step = u8::try_from(i).unwrap_or(0);
        *k = a ^ b.rotate_left(u32::from(step)) ^ n.wrapping_add(step);
    }
    if key == [0; 16] {
        key[0] = 1;
    }
    key
}

#[cfg(test)]
mod tests;
