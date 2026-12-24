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
//! - secure simple pairing confirms the peer by the association model both IO capabilities
//!   give (Just Works, Numeric Comparison, or Passkey Entry by either side), and its key is an
//!   authenticated one where the model protects from a man in the middle;
//! - each reply of the host's names the peer whose step it answers, and a reply no link waits
//!   for gets Unknown Connection Identifier;
//! - while its connection setup filters (Set Event Filter) stand, a page they name with
//!   auto-accept connects with no Connection Request, and one none names is refused; its inquiry
//!   result filters keep the results they name;
//! - a Remote Name Request pages a peer it has no link to, and times out as a page does;
//! - the host's role switch and sniff mode are refused toward the role or mode the link has, and
//!   a peer's own requests for them are taken only where the link's policy enables them;
//! - encryption goes on only on an authenticated link;
//! - a synchronous (SCO or eSCO) link opens only on a classic link to a peer that takes calls,
//!   carries SCO data on its own handle alone, and ends before the classic link it rides on.
//!
//! Its peers ([`Classic`]): an audio sink that takes calls and takes ACL data at a set rate, a
//! classic keyboard, and a game controller that pairs only in its pairing mode and clears its keys
//! on entering it. Every page on the air, the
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
/// Remote Name Request Complete.
const REMOTE_NAME_COMPLETE: u8 = 0x07;
/// Role Change.
const ROLE_CHANGE: u8 = 0x12;
/// Mode Change.
const MODE_CHANGE: u8 = 0x14;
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
/// User Passkey Request.
const USER_PASSKEY_REQUEST: u8 = 0x34;
/// Simple Pairing Complete.
const SIMPLE_PAIRING_COMPLETE: u8 = 0x36;
/// User Passkey Notification.
const USER_PASSKEY_NOTIFICATION: u8 = 0x3b;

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
/// Unsupported Remote Feature.
pub const UNSUPPORTED_REMOTE: u8 = 0x1a;

/// An ACL link's type, in Connection Request and Connection Complete.
const ACL: u8 = 0x01;
/// Accept Connection Request's role that makes the controller the link's central.
const BECOME_CENTRAL: u8 = 0x00;
/// Set Event Filter's auto-accept flag that keeps the controller the link's peripheral.
const AUTO_ACCEPT: u8 = 0x02;
/// Set Event Filter's auto-accept flag that lets the controller become the link's central.
const AUTO_ACCEPT_SWITCH: u8 = 0x03;
/// The link policy bit that enables role switch.
const SWITCH_POLICY: u16 = 0x0001;
/// The link policy bit that enables sniff mode.
const SNIFF_POLICY: u16 = 0x0004;
/// A remote name's field in Remote Name Request Complete.
const NAME_FIELD: usize = 248;
/// A SCO link's type, in Connection Request and Synchronous Connection Complete.
const SCO_LINK: u8 = 0x00;
/// An eSCO link's type, in Connection Request and Synchronous Connection Complete.
const ESCO_LINK: u8 = 0x02;
/// The eSCO packet types' bits (EV3, EV4 and EV5) in a synchronous link's packet types.
const ESCO_TYPES: u16 = 0x0038;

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
/// The passkey a peer's user types, or reads from the peer's display, in Passkey Entry.
pub const PASSKEY: u32 = 654_321;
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
    /// Whether it supports secure connections (P-256 pairing and AES-CCM encryption).
    pub secure_connections: bool,
    /// Whether it takes calls: SCO and eSCO links.
    pub takes_calls: bool,
    /// The ACL packets it takes a round, where it takes a set number; every packet held else.
    pub rate: Option<u16>,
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
            secure_connections: false,
            takes_calls: false,
            rate: None,
        }
    }

    /// An audio sink, a headset: class 0x240404 (audio and rendering; audio and video, a
    /// wearable headset), with no input or output, and secure connections; it takes calls, and
    /// takes two ACL packets a round.
    pub fn sink(address: [u8; 6]) -> Classic {
        let mut c = Classic::new(address, [0x04, 0x04, 0x24], b"sink", 0x03);
        c.secure_connections = true;
        c.takes_calls = true;
        c.rate = Some(2);
        c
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
    /// User Passkey Request Reply or its Negative Reply.
    Passkey,
    /// Nothing of the host's: the peer types the passkey the host shows, by the next round.
    Typing,
}

/// How a secure simple pairing confirms the peer, from the host's IO capability and the peer's
/// (the specification's mapping of IO capabilities to association models).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Association {
    /// Just Works: a confirmation with no protection from a man in the middle.
    JustWorks,
    /// Numeric Comparison: both show the number, and the host confirms it.
    Numeric,
    /// Passkey Entry, the host typing the passkey.
    HostTypes,
    /// Passkey Entry, the host showing the passkey and the peer typing it.
    HostShows,
}

impl Association {
    /// The model for a host of IO capability `host` and a peer of `peer`.
    fn of(host: u8, peer: u8) -> Association {
        match (host, peer) {
            (0x03, _) | (_, 0x03) => Association::JustWorks,
            (0x02, _) => Association::HostTypes,
            (_, 0x02) => Association::HostShows,
            (0x01, 0x01) => Association::Numeric,
            _ => Association::JustWorks,
        }
    }
}

/// A Set Event Filter condition: every device, a class of device under a mask, or an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Condition {
    /// Every device.
    All,
    /// A class of device: the bits the mask sets must match; a class of zero matches every
    /// device.
    Class { class: [u8; 3], mask: [u8; 3] },
    /// One address.
    Address([u8; 6]),
}

impl Condition {
    /// The condition of type `kind` whose parameters start `p`, and their length; None for an
    /// unknown type.
    fn parse(kind: u8, p: &[u8]) -> Option<(Condition, usize)> {
        match kind {
            0x00 => Some((Condition::All, 0)),
            0x01 => {
                let class = [u8_at(p, 0), u8_at(p, 1), u8_at(p, 2)];
                let mask = [u8_at(p, 3), u8_at(p, 4), u8_at(p, 5)];
                Some((Condition::Class { class, mask }, 6))
            }
            0x02 => Some((Condition::Address(addr_at(p, 0)), 6)),
            _ => None,
        }
    }

    /// Whether the peer `c` meets it.
    fn meets(&self, c: &Classic) -> bool {
        match *self {
            Condition::All => true,
            Condition::Class { class, .. } if class == [0; 3] => true,
            Condition::Class { class, mask } => {
                let mut bits = class.into_iter().zip(mask).zip(c.class);
                bits.all(|((want, m), have)| have & m == want & m)
            }
            Condition::Address(a) => a == c.address,
        }
    }
}

/// A link's authentication under way: whether the host asked for it (Authentication Requested),
/// which it is told the end of, and what it waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Auth {
    by_host: bool,
    wait: Wait,
    /// Whether its pairing's association model protects from a man in the middle.
    mitm: bool,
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
    /// Its sniff interval while it is in sniff mode.
    sniff: Option<u16>,
    /// Its link policy settings.
    policy: u16,
}

/// A synchronous (SCO or eSCO) link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SyncLink {
    /// The classic link it rides on.
    acl: u16,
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
    /// The connection setup filters, each with its auto-accept flag, in the order set.
    setup: Vec<(Condition, u8)>,
    /// The inquiry result filters.
    inquiry_filters: Vec<Condition>,
    /// The Remote Name Requests under way, by peer, with the rounds each has paged.
    names: BTreeMap<[u8; 6], u32>,
    /// The default link policy settings, which new links take.
    default_policy: u16,
    /// The synchronous links, by handle.
    sync: BTreeMap<u16, SyncLink>,
    /// The calls peers offered the host and it has not answered, by peer: whether each is
    /// eSCO, and the rounds it waited.
    calls: BTreeMap<[u8; 6], (bool, u32)>,
}

impl Bredr {
    /// Whether `handle` is a classic link's.
    pub(super) fn has(&self, handle: u16) -> bool {
        self.links.contains_key(&handle)
    }

    /// Whether `handle` is a synchronous link's.
    pub(super) fn is_sync(&self, handle: u16) -> bool {
        self.sync.contains_key(&handle)
    }
}

/// The BR/EDR commands the controller answers ([`Virt::classic_command`]).
const COMMANDS: [u16; 41] = [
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
    0x0413, // Set Connection Encryption
    0x0419, // Remote Name Request
    0x041a, // Remote Name Request Cancel
    0x0428, // Setup Synchronous Connection
    0x0429, // Accept Synchronous Connection Request
    0x042a, // Reject Synchronous Connection Request
    0x042b, // IO Capability Request Reply
    0x042c, // User Confirmation Request Reply
    0x042d, // User Confirmation Request Negative Reply
    0x042e, // User Passkey Request Reply
    0x042f, // User Passkey Request Negative Reply
    0x0434, // IO Capability Request Negative Reply
    0x043d, // Enhanced Setup Synchronous Connection
    0x0803, // Sniff Mode
    0x0804, // Exit Sniff Mode
    0x0809, // Role Discovery
    0x080b, // Switch Role
    0x080c, // Read Link Policy Settings
    0x080d, // Write Link Policy Settings
    0x080e, // Read Default Link Policy Settings
    0x080f, // Write Default Link Policy Settings
    0x0c05, // Set Event Filter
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

    /// Whether an inquiry runs.
    pub fn inquires(&self) -> bool {
        self.bredr.inquiry.is_some()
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

    /// The classic peer at `address` pages the controller, as a keyboard reconnecting does,
    /// where the controller's page scan is on and no link to it or offer of it stands: with no
    /// connection setup filter, it is offered to the host (Connection Request); with filters, the
    /// first that names it decides (auto-accept connects it at once, else it is offered), and a
    /// page none names is refused. Whether the host heard of it.
    pub fn classic_pages(&mut self, address: [u8; 6]) -> bool {
        self.prune_classic();
        let Some(peer) = self.peer(address).cloned() else {
            return false;
        };
        let stands =
            self.classic_link(address).is_some() || self.bredr.offered.contains_key(&address);
        if self.bredr.scan & 0x02 == 0 || stands {
            return false;
        }
        let to = self.caps.public;
        self.air.log.push(Frame::Page { from: address, to });
        let setup = &self.bredr.setup;
        let flag = setup.iter().find(|(c, _)| c.meets(&peer)).map(|(_, f)| *f);
        match flag {
            None if !self.bredr.setup.is_empty() => return false,
            Some(flag @ (AUTO_ACCEPT | AUTO_ACCEPT_SWITCH)) => {
                self.auto_accepted(address, flag == AUTO_ACCEPT_SWITCH);
                return true;
            }
            _ => {}
        }
        let class = peer.class;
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
            mitm: false,
        });
        let peer = link.peer;
        self.event(LINK_KEY_REQUEST, &peer);
        true
    }

    /// The peer on the classic link `handle` asks for sniff mode at `interval`, as an idle
    /// keyboard does: taken where the link's policy enables sniff mode and the link is active
    /// (Mode Change), refused with no event else. Whether it was taken.
    pub fn classic_sniffs(&mut self, handle: u16, interval: u16) -> bool {
        self.prune_classic();
        let Some(link) = self.bredr.links.get_mut(&handle) else {
            return false;
        };
        if link.policy & SNIFF_POLICY == 0 || link.sniff.is_some() {
            return false;
        }
        link.sniff = Some(interval);
        self.event(MODE_CHANGE, &mode_change(handle, Some(interval)));
        true
    }

    /// The peer on the classic link `handle` asks to switch roles: taken where the link's policy
    /// enables role switch (Role Change), refused with no event else. Whether it was taken.
    pub fn classic_switches(&mut self, handle: u16) -> bool {
        self.prune_classic();
        let link = self.bredr.links.get(&handle);
        let allowed = link.is_some_and(|l| l.policy & SWITCH_POLICY != 0);
        let Some(link) = self.links.get_mut(&handle).filter(|_| allowed) else {
            return false;
        };
        link.central = !link.central;
        let (peer, role) = (link.peer, u8::from(!link.central));
        self.event(ROLE_CHANGE, &role_change(peer, role));
        true
    }

    /// The peer at `peer` calls over its classic link, as a headset taking a call does: an eSCO
    /// call (SCO where not `esco`) offered to the host (Connection Request), where the peer takes
    /// calls, a classic link to it stands and no call of its does. Whether it was offered.
    pub fn classic_calls(&mut self, peer: [u8; 6], esco: bool) -> bool {
        self.prune_classic();
        let Some(class) = self.peer(peer).filter(|c| c.takes_calls).map(|c| c.class) else {
            return false;
        };
        if self.classic_link(peer).is_none() || self.bredr.calls.contains_key(&peer) {
            return false;
        }
        self.bredr.calls.insert(peer, (esco, 0));
        let mut p = peer.to_vec();
        p.extend_from_slice(&class);
        p.push(if esco { ESCO_LINK } else { SCO_LINK });
        self.event(CONNECTION_REQUEST, &p);
        true
    }

    /// The peer on the synchronous link `handle` sends `payload` in one SCO packet: false where
    /// no synchronous link has the handle or the payload is longer than a packet's length field.
    pub fn peer_sends_sco(&mut self, handle: u16, payload: &[u8]) -> bool {
        let Ok(len) = u8::try_from(payload.len()) else {
            return false;
        };
        if !self.bredr.is_sync(handle) || !self.links.contains_key(&handle) {
            return false;
        }
        let mut p = handle.to_le_bytes().to_vec();
        p.push(len);
        p.extend_from_slice(payload);
        self.out.push_back(h4::packet(hci::SCO, &p));
        true
    }

    /// SCO data from the host: kept as the peer's ([`Virt::sco_data`]) where its handle is a
    /// synchronous link's, a violation else.
    pub(super) fn sco(&mut self, bytes: &[u8]) {
        let handle = hci::handle_at(bytes, 0);
        if !self.bredr.is_sync(handle) || !self.links.contains_key(&handle) {
            let v = format!("SCO to R on no synchronous link {handle:#06x}");
            self.violations.push(v);
            return;
        }
        let payload = bytes.get(3..).unwrap_or(&[]).to_vec();
        self.sco_data.push_back((handle, payload));
    }

    /// The synchronous links on the classic link `acl`, which end before it: each forgotten, and
    /// its Disconnection Complete with `reason` sent now where `now`, at the next round else.
    pub(super) fn syncs_end(&mut self, acl: u16, reason: u8, now: bool) {
        let on = |(h, s): (&u16, &SyncLink)| (s.acl == acl).then_some(*h);
        let ended: Vec<u16> = self.bredr.sync.iter().filter_map(on).collect();
        for handle in ended {
            self.bredr.sync.remove(&handle);
            self.links.remove(&handle);
            let [lo, hi] = handle.to_le_bytes();
            let e = [0, lo, hi, reason];
            if now {
                self.event(hci::DISCONNECTION_COMPLETE, &e);
            } else {
                self.soon(hci::DISCONNECTION_COMPLETE, &e);
            }
        }
    }

    /// The ACL packets a round the peer on the classic link `handle` takes, where it takes a set
    /// number.
    pub(super) fn classic_rate(&self, handle: u16) -> Option<u16> {
        let peer = self.bredr.links.get(&handle)?.peer;
        self.peer(peer)?.rate
    }

    /// One round of the BR/EDR radio ([`Virt::tick`]): the page goes on, offered connections
    /// wait, the inquiry reports, name requests go on, peers type the passkeys the host shows, and
    /// offered calls wait.
    pub(super) fn classic_round(&mut self) {
        self.prune_classic();
        self.page_round();
        self.offer_round();
        self.inquiry_round();
        self.name_round();
        self.typing_round();
        self.call_round();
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
            0x040b..=0x040e | 0x042b..=0x042f | 0x0434 => self.pairing_reply(op, p),
            0x0413 => self.encryption(p),
            0x0419 => self.remote_name(p),
            0x041a => self.remote_name_cancel(p),
            0x0803 => self.sniff(p),
            0x0804 => self.exit_sniff(p),
            0x0809 => self.role_discovery(p),
            0x080b => self.switch_role(p),
            0x080c | 0x080d => self.link_policy(op, p),
            0x080e => {
                let [lo, hi] = self.bredr.default_policy.to_le_bytes();
                self.complete(op, &[0, lo, hi]);
            }
            0x080f => {
                self.bredr.default_policy = hci::u16_at(p, 0);
                self.complete(op, &[0]);
            }
            0x0c05 => self.set_event_filter(p),
            0x0428 | 0x043d => self.setup_sync(op, p),
            0x0429 | 0x042a => self.answer_call(op, p),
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

    /// Forgets the classic state of links that ended (Disconnect, the peer's leaving, a Reset):
    /// their synchronous links, and the calls of peers left with no classic link.
    fn prune_classic(&mut self) {
        let links = &self.links;
        self.bredr.links.retain(|h, _| links.contains_key(h));
        self.bredr.sync.retain(|h, _| links.contains_key(h));
        let peers: BTreeSet<[u8; 6]> = self.bredr.links.values().map(|l| l.peer).collect();
        self.bredr.calls.retain(|p, _| peers.contains(p));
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
            sniff: None,
            policy: self.bredr.default_policy,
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
            mitm: false,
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
            0x042e | 0x042f => Wait::Passkey,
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
                self.waits(handle, Wait::Io, false);
                self.soon(IO_CAPABILITY_REQUEST, &peer);
            }
            0x040c => {
                self.waits(handle, Wait::Pin, false);
                self.soon(PIN_CODE_REQUEST, &peer);
            }
            0x042b if !pairable => self.unpaired(handle, auth, peer, PAIRING_NOT_ALLOWED, true),
            0x042b => {
                let mut r = peer.to_vec();
                r.extend_from_slice(&[io, 0x00, PEER_AUTH]);
                self.soon(IO_CAPABILITY_RESPONSE, &r);
                self.associate(handle, peer, Association::of(u8_at(p, 6), io));
            }
            0x0434 => self.unpaired(handle, auth, peer, u8_at(p, 6), true),
            0x042c => self.bonded(handle, auth, peer, true),
            0x042d => self.unpaired(handle, auth, peer, AUTHENTICATION_FAILURE, true),
            0x042e if u32_at(p, 6) == PASSKEY => self.bonded(handle, auth, peer, true),
            0x042e | 0x042f => self.unpaired(handle, auth, peer, AUTHENTICATION_FAILURE, true),
            0x040d if !pairable => self.unpaired(handle, auth, peer, PAIRING_NOT_ALLOWED, false),
            0x040d if pin_ok => self.bonded(handle, auth, peer, false),
            0x040d => self.unpaired(handle, auth, peer, AUTHENTICATION_FAILURE, false),
            _ => self.unpaired(handle, auth, peer, KEY_MISSING, false),
        }
    }

    /// The link `handle`'s authentication now waits for `wait`, its pairing's model protecting
    /// from a man in the middle or not.
    fn waits(&mut self, handle: u16, wait: Wait, mitm: bool) {
        let link = self.bredr.links.get_mut(&handle);
        if let Some(a) = link.and_then(|l| l.auth.as_mut()) {
            a.wait = wait;
            a.mitm = mitm;
        }
    }

    /// The pairing on `handle` with `peer` takes its association model's step, at the next
    /// round: a confirmation of the number, the host's passkey to type, or the passkey it shows
    /// the peer.
    fn associate(&mut self, handle: u16, peer: [u8; 6], model: Association) {
        let mut shown = peer.to_vec();
        match model {
            Association::JustWorks | Association::Numeric => {
                shown.extend_from_slice(&NUMERIC.to_le_bytes());
                self.soon(USER_CONFIRMATION_REQUEST, &shown);
                let mitm = model == Association::Numeric;
                self.waits(handle, Wait::Confirm, mitm);
            }
            Association::HostTypes => {
                self.soon(USER_PASSKEY_REQUEST, &peer);
                self.waits(handle, Wait::Passkey, true);
            }
            Association::HostShows => {
                shown.extend_from_slice(&PASSKEY.to_le_bytes());
                self.soon(USER_PASSKEY_NOTIFICATION, &shown);
                self.waits(handle, Wait::Typing, true);
            }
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
    /// pairing made: a combination key by PIN; by secure simple pairing, an authenticated key
    /// where its model protected from a man in the middle and an unauthenticated one else, from
    /// P-256 where the host's secure connections support and the peer's are both on and from
    /// P-192 else.
    fn bonded(&mut self, handle: u16, auth: Auth, peer: [u8; 6], simple: bool) {
        self.bredr.pairings = self.bredr.pairings.wrapping_add(1);
        let local = self.caps.public;
        let key = new_key(peer, local, self.bredr.pairings);
        let mut theirs = false;
        if let Some(c) = self.air.classic.iter_mut().find(|c| c.address == peer) {
            c.keys.insert(local, key);
            theirs = c.secure_connections;
        }
        if simple {
            let mut r = vec![0];
            r.extend_from_slice(&peer);
            self.soon(SIMPLE_PAIRING_COMPLETE, &r);
        }
        let secure = self.bredr.secure_connections != 0 && theirs;
        let kind = match (simple, auth.mitm, secure) {
            (false, _, _) => 0x00,
            (true, false, false) => 0x04,
            (true, true, false) => 0x05,
            (true, false, true) => 0x07,
            (true, true, true) => 0x08,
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
    /// discoverable mode for the limited code, and only those the inquiry result filters name
    /// where there are any), up to its limit, and completes once its rounds or its responses are
    /// done.
    fn inquiry_round(&mut self) {
        let Some(mut inquiry) = self.bredr.inquiry.take() else {
            return;
        };
        let limited = inquiry.lap == LIAC;
        let filters = &self.bredr.inquiry_filters;
        let found: Vec<Classic> = self
            .air
            .classic
            .iter()
            .filter(|c| c.discoverable && !inquiry.reported.contains(&c.address))
            .filter(|c| !limited || c.class[1] & LIMITED != 0)
            .filter(|c| filters.is_empty() || filters.iter().any(|f| f.meets(c)))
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

    /// The name requests go on: each answers the peer's name where the peer answers pages or a
    /// link to it stands, and ends in Page Timeout after [`PAGE_ROUNDS`] else.
    fn name_round(&mut self) {
        let names: Vec<([u8; 6], u32)> = self.bredr.names.iter().map(|(a, n)| (*a, *n)).collect();
        for (peer, rounds) in names {
            let linked = self.classic_link(peer).is_some();
            let answers = linked || self.peer(peer).is_some_and(|c| c.connectable);
            let rounds = rounds.saturating_add(1);
            if answers {
                let name = self.peer(peer).map(|c| c.name.clone()).unwrap_or_default();
                self.bredr.names.remove(&peer);
                self.event(REMOTE_NAME_COMPLETE, &name_complete(0, peer, &name));
            } else if rounds >= PAGE_ROUNDS {
                self.bredr.names.remove(&peer);
                let e = name_complete(PAGE_TIMEOUT, peer, &[]);
                self.event(REMOTE_NAME_COMPLETE, &e);
            } else {
                self.bredr.names.insert(peer, rounds);
            }
        }
    }

    /// The peers typing the passkey the host shows finish: each pairing makes its key.
    fn typing_round(&mut self) {
        let typing: Vec<(u16, Auth, [u8; 6])> = self
            .bredr
            .links
            .iter()
            .filter_map(|(h, l)| Some((*h, l.auth?, l.peer)))
            .filter(|(_, a, _)| a.wait == Wait::Typing)
            .collect();
        for (handle, auth, peer) in typing {
            self.bonded(handle, auth, peer, true);
        }
    }

    /// The peer at `address` is connected with no Connection Request, its page auto-accepted:
    /// the controller its peripheral, or its central after a Role Change where `central`.
    fn auto_accepted(&mut self, address: [u8; 6], central: bool) {
        let handle = self.classic_opened(address, central);
        if central {
            self.event(ROLE_CHANGE, &role_change(address, BECOME_CENTRAL));
        }
        let e = connection_complete(0, handle, address);
        self.event(hci::CONNECTION_COMPLETE, &e);
    }

    /// Set Event Filter: clears every filter, or adds an inquiry result filter or a connection
    /// setup filter; an unknown filter or condition type, or an auto-accept flag outside 0x01 to
    /// 0x03, gets Invalid HCI Command Parameters.
    fn set_event_filter(&mut self, p: &[u8]) {
        let rest = p.get(2..).unwrap_or(&[]);
        let condition = Condition::parse(u8_at(p, 1), rest);
        let status = match (u8_at(p, 0), condition) {
            (0x00, _) => {
                self.bredr.inquiry_filters.clear();
                self.bredr.setup.clear();
                0
            }
            (0x01, Some((c, _))) => {
                self.bredr.inquiry_filters.push(c);
                0
            }
            (0x02, Some((c, len))) => match u8_at(rest, len) {
                flag @ 0x01..=0x03 => {
                    self.bredr.setup.push((c, flag));
                    0
                }
                _ => hci::INVALID_PARAMETERS,
            },
            _ => hci::INVALID_PARAMETERS,
        };
        self.complete(0x0c05, &[status]);
    }

    /// Remote Name Request: refused while one to the peer runs; else it pages the peer where no
    /// link to it stands, and the name comes from the next round ([`Virt::name_round`]).
    fn remote_name(&mut self, p: &[u8]) {
        let peer = addr_at(p, 0);
        if self.bredr.names.contains_key(&peer) {
            self.status(0x0419, hci::COMMAND_DISALLOWED);
            return;
        }
        if self.classic_link(peer).is_none() {
            let from = self.caps.public;
            self.air.log.push(Frame::Page { from, to: peer });
        }
        self.bredr.names.insert(peer, 0);
        self.status(0x0419, 0);
    }

    /// Remote Name Request Cancel: the request to the peer ends, and its Remote Name Request
    /// Complete says Unknown Connection Identifier; with none to the peer, the cancel gets
    /// Unknown Connection Identifier itself, as Create Connection Cancel's does.
    fn remote_name_cancel(&mut self, p: &[u8]) {
        let peer = addr_at(p, 0);
        let pending = self.bredr.names.remove(&peer).is_some();
        let status = if pending { 0 } else { hci::UNKNOWN_CONNECTION };
        let mut r = vec![status];
        r.extend_from_slice(&peer);
        self.complete(0x041a, &r);
        if pending {
            let e = name_complete(hci::UNKNOWN_CONNECTION, peer, &[]);
            self.event(REMOTE_NAME_COMPLETE, &e);
        }
    }

    /// Switch Role: on the classic link to the peer, toward the role it does not have, the role
    /// changes at the next round (Role Change); toward the role it has, Command Disallowed.
    fn switch_role(&mut self, p: &[u8]) {
        let peer = addr_at(p, 0);
        let role = u8_at(p, 6);
        let Some(handle) = self.classic_link(peer) else {
            self.status(0x080b, hci::UNKNOWN_CONNECTION);
            return;
        };
        let Some(link) = self.links.get_mut(&handle).filter(|_| role <= 1) else {
            self.status(0x080b, hci::INVALID_PARAMETERS);
            return;
        };
        let central = role == BECOME_CENTRAL;
        if link.central == central {
            self.status(0x080b, hci::COMMAND_DISALLOWED);
            return;
        }
        link.central = central;
        self.status(0x080b, 0);
        self.soon(ROLE_CHANGE, &role_change(peer, role));
    }

    /// Role Discovery: the classic link's role, 0x00 central and 0x01 peripheral.
    fn role_discovery(&mut self, p: &[u8]) {
        let handle = hci::handle_at(p, 0);
        let [lo, hi] = handle.to_le_bytes();
        let link = self.links.get(&handle).filter(|_| self.bredr.has(handle));
        match link.map(|l| u8::from(!l.central)) {
            Some(role) => self.complete(0x0809, &[0, lo, hi, role]),
            None => self.complete(0x0809, &[hci::UNKNOWN_CONNECTION, lo, hi, 0]),
        }
    }

    /// Read or Write Link Policy Settings of a classic link.
    fn link_policy(&mut self, op: u16, p: &[u8]) {
        let handle = hci::handle_at(p, 0);
        let [lo, hi] = handle.to_le_bytes();
        let Some(link) = self.bredr.links.get_mut(&handle) else {
            let mut r = vec![hci::UNKNOWN_CONNECTION, lo, hi];
            if op == 0x080c {
                r.extend_from_slice(&[0, 0]);
            }
            self.complete(op, &r);
            return;
        };
        if op == 0x080d {
            link.policy = hci::u16_at(p, 2);
            self.complete(op, &[0, lo, hi]);
        } else {
            let [a, b] = link.policy.to_le_bytes();
            self.complete(op, &[0, lo, hi, a, b]);
        }
    }

    /// Sniff Mode: on an active classic link, with a sniff interval range whose minimum is not
    /// zero nor above its maximum, the link goes to sniff mode at its maximum interval at the
    /// next round (Mode Change); a link already in sniff mode gets Command Disallowed.
    fn sniff(&mut self, p: &[u8]) {
        let handle = hci::handle_at(p, 0);
        let (max, min) = (hci::u16_at(p, 2), hci::u16_at(p, 4));
        let status = match self.bredr.links.get_mut(&handle) {
            None => hci::UNKNOWN_CONNECTION,
            Some(l) if l.sniff.is_some() => hci::COMMAND_DISALLOWED,
            Some(_) if min == 0 || min > max => hci::INVALID_PARAMETERS,
            Some(l) => {
                l.sniff = Some(max);
                0
            }
        };
        self.status(0x0803, status);
        if status == 0 {
            self.soon(MODE_CHANGE, &mode_change(handle, Some(max)));
        }
    }

    /// Exit Sniff Mode: a classic link in sniff mode goes back to active mode at the next round
    /// (Mode Change); an active one gets Command Disallowed.
    fn exit_sniff(&mut self, p: &[u8]) {
        let handle = hci::handle_at(p, 0);
        let status = match self.bredr.links.get_mut(&handle) {
            None => hci::UNKNOWN_CONNECTION,
            Some(l) if l.sniff.is_none() => hci::COMMAND_DISALLOWED,
            Some(l) => {
                l.sniff = None;
                0
            }
        };
        self.status(0x0804, status);
        if status == 0 {
            self.soon(MODE_CHANGE, &mode_change(handle, None));
        }
    }

    /// Set Connection Encryption: on an authenticated classic link, encryption goes on or off at
    /// the next round (Encryption Change), on with AES-CCM where the host's secure connections
    /// support and the peer's are both on and with E0 else; a link not authenticated gets Command
    /// Disallowed.
    fn encryption(&mut self, p: &[u8]) {
        let handle = hci::handle_at(p, 0);
        let on = u8_at(p, 2);
        let link = self.bredr.links.get(&handle).copied();
        let status = match link {
            None => hci::UNKNOWN_CONNECTION,
            Some(_) if on > 1 => hci::INVALID_PARAMETERS,
            Some(l) if !l.authenticated => hci::COMMAND_DISALLOWED,
            Some(_) => 0,
        };
        self.status(0x0413, status);
        let Some(l) = link.filter(|_| status == 0) else {
            return;
        };
        let theirs = self.peer(l.peer).is_some_and(|c| c.secure_connections);
        let secure = self.bredr.secure_connections != 0 && theirs;
        let kind = match (on, secure) {
            (0, _) => 0x00,
            (_, true) => 0x02,
            (_, false) => 0x01,
        };
        let [lo, hi] = handle.to_le_bytes();
        self.soon(hci::ENCRYPTION_CHANGE, &[0, lo, hi, kind]);
    }

    /// The calls offered wait: one the host has not answered in [`ACCEPT_ROUNDS`] ends in
    /// Connection Accept Timeout Exceeded.
    fn call_round(&mut self) {
        let mut ended = Vec::new();
        for (peer, (esco, rounds)) in &mut self.bredr.calls {
            *rounds = rounds.saturating_add(1);
            if *rounds >= ACCEPT_ROUNDS {
                ended.push((*peer, *esco));
            }
        }
        for (peer, esco) in ended {
            self.bredr.calls.remove(&peer);
            let e = sync_complete(ACCEPT_TIMEOUT, 0, peer, esco, 0);
            self.event(hci::SYNC_CONNECTION_COMPLETE, &e);
        }
    }

    /// Setup Synchronous Connection and its enhanced form: on a classic link, a synchronous link
    /// opens at the next round where the peer takes calls ([`Virt::sync_opens`]), eSCO where the
    /// packet types name an eSCO type, with the air mode the voice setting or the transmit coding
    /// format names.
    fn setup_sync(&mut self, op: u16, p: &[u8]) {
        let acl = hci::handle_at(p, 0);
        let Some(peer) = self.bredr.links.get(&acl).map(|l| l.peer) else {
            self.status(op, hci::UNKNOWN_CONNECTION);
            return;
        };
        self.status(op, 0);
        let (types, air) = if op == 0x0428 {
            (hci::u16_at(p, 15), air_of_voice(hci::u16_at(p, 12)))
        } else {
            (hci::u16_at(p, 56), air_of_format(u8_at(p, 10)))
        };
        self.sync_opens(acl, peer, types & ESCO_TYPES != 0, air);
    }

    /// A synchronous link to `peer` on the classic link `acl` opens at the next round, with its
    /// Synchronous Connection Complete; a peer that takes no call ends it with Unsupported Remote
    /// Feature.
    fn sync_opens(&mut self, acl: u16, peer: [u8; 6], esco: bool, air: u8) {
        let takes = self.peer(peer).is_some_and(|c| c.takes_calls);
        if !takes {
            let e = sync_complete(UNSUPPORTED_REMOTE, 0, peer, esco, air);
            self.soon(hci::SYNC_CONNECTION_COMPLETE, &e);
            return;
        }
        let central = self.links.get(&acl).is_some_and(|l| l.central);
        let handle = self.new_link(peer, central);
        self.bredr.sync.insert(handle, SyncLink { acl });
        let e = sync_complete(0, handle, peer, esco, air);
        self.soon(hci::SYNC_CONNECTION_COMPLETE, &e);
    }

    /// Accept or Reject Synchronous Connection Request: for a peer's call offered and not
    /// answered, the synchronous link opens with the air mode of the host's voice setting, or
    /// fails with the host's reason, at the next round.
    fn answer_call(&mut self, op: u16, p: &[u8]) {
        let peer = addr_at(p, 0);
        let Some((esco, _)) = self.bredr.calls.remove(&peer) else {
            self.status(op, hci::UNKNOWN_CONNECTION);
            return;
        };
        self.status(op, 0);
        match self.classic_link(peer) {
            Some(acl) if op == 0x0429 => {
                let air = air_of_voice(hci::u16_at(p, 16));
                self.sync_opens(acl, peer, esco, air);
            }
            _ => {
                let reason = if op == 0x042a {
                    u8_at(p, 6)
                } else {
                    hci::UNKNOWN_CONNECTION
                };
                let e = sync_complete(reason, 0, peer, esco, 0);
                self.soon(hci::SYNC_CONNECTION_COMPLETE, &e);
            }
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

/// The parameters of a Synchronous Connection Complete for an eSCO link (SCO where not
/// `esco`) to `peer`: an opened eSCO link's timing and packet lengths, zeros else.
fn sync_complete(status: u8, handle: u16, peer: [u8; 6], esco: bool, air: u8) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    let mut p = vec![status, lo, hi];
    p.extend_from_slice(&peer);
    p.push(if esco { ESCO_LINK } else { SCO_LINK });
    let timing = if status == 0 && esco {
        [0x0c, 0x06, 0x3c, 0x00, 0x3c, 0x00]
    } else {
        [0; 6]
    };
    p.extend_from_slice(&timing);
    p.push(air);
    p
}

/// The air mode a voice setting's air coding format names: CVSD, u-law, A-law or transparent.
fn air_of_voice(voice: u16) -> u8 {
    match voice & 0x0003 {
        0 => 0x02,
        1 => 0x00,
        2 => 0x01,
        _ => 0x03,
    }
}

/// The air mode a coding format names: u-law, A-law and CVSD their own, and transparent for the
/// rest (transparent data, mSBC and the others the controller sends as they come).
fn air_of_format(format: u8) -> u8 {
    match format {
        0x00 => 0x00,
        0x01 => 0x01,
        0x02 => 0x02,
        _ => 0x03,
    }
}

/// The parameters of a Remote Name Request Complete: the name, then zeros to its field's end.
fn name_complete(status: u8, peer: [u8; 6], name: &[u8]) -> Vec<u8> {
    let mut p = vec![status];
    p.extend_from_slice(&peer);
    p.extend(name.iter().take(NAME_FIELD));
    p.resize(NAME_FIELD.saturating_add(7), 0);
    p
}

/// The parameters of a successful Role Change to `role` on the link to `peer`.
fn role_change(peer: [u8; 6], role: u8) -> Vec<u8> {
    let mut p = vec![0];
    p.extend_from_slice(&peer);
    p.push(role);
    p
}

/// The parameters of a successful Mode Change of link `handle`: to sniff mode at its interval,
/// or to active mode.
fn mode_change(handle: u16, sniff: Option<u16>) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    let [a, b] = sniff.unwrap_or(0).to_le_bytes();
    let mode = if sniff.is_some() { 0x02 } else { 0x00 };
    vec![0, lo, hi, mode, a, b]
}

/// The little-endian u32 at `at` of `p`, zeros past its end.
fn u32_at(p: &[u8], at: usize) -> u32 {
    let mut b = [0u8; 4];
    for (i, o) in b.iter_mut().enumerate() {
        *o = u8_at(p, i.saturating_add(at));
    }
    u32::from_le_bytes(b)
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
