//! Tier 1's R: a virtual LE controller and the air around it, for the arbiter's tests. It keeps
//! the rules of a controller that the arbiter must work within (volume 4, part E, 7.8, each
//! command's text), so a test sees where the arbiter breaks one:
//! - one pending create at a time: a second LE (Extended) Create Connection gets Command
//!   Disallowed (7.8.12, 7.8.66);
//! - LE Set Random Address refused while scanning, legacy advertising or initiating is on
//!   (7.8.4);
//! - the filter accept list refused while an operation uses it, and the resolving list while
//!   address resolution is on and advertising, scanning or initiating is (7.8.14-16, 7.8.38-41);
//! - legacy and extended advertising, scanning and creation commands never mixed until a reset
//!   (3.1.1): the first of either kind locks the controller to it (but for a chip whose
//!   extended scanning or creation is broken, which takes the legacy ones beside its extended
//!   advertising, as the kernel's quirks for such chips assume);
//! - with address resolution on, an advertiser's resolvable private address reported as the
//!   identity its resolving entry names;
//! - an LE event's form decided by the LE event mask the host set (7.8.1), so a host that did
//!   not ask for the enhanced connection events gets the legacy one;
//! - at most its ACL buffers held: data past them is a violation the test sees.
//!
//! Its driver packets are answered as the kernel answers them on a user channel, at once and
//! ahead of its answers to the commands after them: by btusb's HCI Drv where its driver is
//! btusb, and Unknown Command where its driver has none.
//!
//! The air holds virtual peers: advertisers (a keyboard reconnecting, a phone), each with an
//! address and whether it takes connections. Every frame the controller puts on the air is
//! logged with the address it carries (its advertising sets', its scan requests', its connection
//! requests'), so a test sees which identity went out. Resolvable private addresses are made by a
//! stand-in for the specification's hash (enough to tell identities apart, not to resolve them).
//!
//! Beside its LE, it is a BR/EDR controller ([`bredr`]): classic peers on the air, which it
//! pages and which page it, which answer its inquiries and pair with it, each keeping one link
//! key per remote address.
//!
//! Time is the test's: each [`Virt::tick`] is one round of the radio, in which scans report,
//! pending creates connect to present peers, pages and inquiries go on, and held ACL packets
//! complete (a classic peer that takes a set number a round leaves the rest held).
//!
//! Tier 2 runs the same controller as the radio behind a real kernel's controller, under the
//! kernel's own stack ([`crate::tier2`]): with [`Caps::kernel`] it also answers the commands that
//! stack sends beyond the arbiter's ([`kernel`]), keeps what its peers receive
//! ([`Virt::data`]) and lets a peer send ([`Virt::peer_sends`]), and records each opcode it
//! still answers Unknown HCI Command ([`Virt::unknown`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use reims_vgpu_wireless::bluetooth::h4::{self, Limits, Split, Splitter};

use crate::hci::{self, Command, u8_at, u16_at};

/// Command Disallowed.
const DISALLOWED: u8 = hci::COMMAND_DISALLOWED;
/// Memory Capacity Exceeded.
const CAPACITY: u8 = 0x07;
/// Invalid HCI Command Parameters.
const INVALID: u8 = 0x12;
/// Unknown Advertising Identifier.
const UNKNOWN_SET: u8 = 0x42;

/// What the virtual controller can do: the answers a real one gives at its init.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    /// Its public address.
    pub public: [u8; 6],
    /// Whether it has LE Extended Advertising (and so the extended scanning and creation
    /// commands); without, it is legacy-only.
    pub extended: bool,
    /// Its advertising sets (LE Read Number of Supported Advertising Sets).
    pub sets: u8,
    /// Whether it sends LE Enhanced Connection Complete v2, which names the advertising set.
    pub v2: bool,
    /// On a v1 controller, whether Advertising Set Terminated comes before the connection's
    /// event (the specification fixes no order).
    pub terminated_first: bool,
    /// LE Read Buffer Size: the LE ACL packets' length and number; a number of 0 says LE shares
    /// the BR/EDR buffers.
    pub le_buffers: (u16, u8),
    /// Read Buffer Size's ACL packets' length and number.
    pub acl_buffers: (u16, u16),
    /// The filter accept list's size.
    pub accept_list: u8,
    /// The resolving list's size.
    pub resolving_list: u8,
    /// The commands it takes at once (every answer's Num_HCI_Command_Packets).
    pub credits: u8,
    /// Read Local Version Information's return parameters: HCI version, revision, LMP version,
    /// company and LMP subversion.
    pub version: [u8; 8],
    /// LMP features page 0.
    pub features: [u8; 8],
    /// The highest extended features page it names.
    pub max_page: u8,
    /// The highest page it answers; a higher one gets Invalid HCI Command Parameters, as a chip
    /// that names a page it does not have.
    pub pages: u8,
    /// Commands it claims and answers with Unknown HCI Command, as a chip that claims what it
    /// does not do.
    pub unimplemented: &'static [u16],
    /// Whether it claims LE Coded (LE features bit 11).
    pub coded: bool,
    /// Whether it scans on LE Coded; a chip that claims LE Coded without doing it refuses a
    /// scan on it with Unsupported Feature or Parameter Value.
    pub coded_scan: bool,
    /// Whether it takes the legacy scanning and creation commands beside its extended
    /// advertising, as a chip whose extended scanning or creation is broken does.
    pub legacy_in_extended: bool,
    /// The name its driver answers HCI Drv's Read Info with; empty for a driver with no HCI
    /// Drv, which the kernel answers Unknown Command.
    pub driver: &'static str,
    /// The alternate settings of its USB isochronous interface, as btusb tells them (Supported
    /// Altsettings), where its driver is btusb.
    pub alts: &'static [u8],
    /// Whether it answers as a whole controller under a kernel's own stack (tier 2): the
    /// commands that stack's init, power-on and link setup send beyond the arbiter's
    /// ([`kernel`]); it then also keeps the data its peers receive ([`Virt::data`]) and records
    /// each opcode it still answers Unknown HCI Command ([`Virt::unknown`]). Off for tier 1,
    /// whose tests see a controller's answers as they were.
    pub kernel: bool,
}

impl Default for Caps {
    fn default() -> Caps {
        Caps {
            public: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
            extended: true,
            sets: 4,
            v2: true,
            terminated_first: false,
            le_buffers: (251, 8),
            acl_buffers: (1021, 8),
            accept_list: 8,
            resolving_list: 8,
            credits: 1,
            version: [0x0c, 0x00, 0x01, 0x0c, 0x02, 0x00, 0x00, 0x01],
            features: [0xff, 0xff, 0x8f, 0xfe, 0xdb, 0xff, 0x5b, 0x87],
            max_page: 2,
            pages: 2,
            unimplemented: &[],
            coded: false,
            coded_scan: false,
            legacy_in_extended: false,
            driver: "",
            alts: &[],
            kernel: false,
        }
    }
}

/// A frame the controller put on the air, with the address it carried.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Frame {
    /// An advertisement of a set (`None` for legacy advertising), from `address`.
    Advert {
        /// The set's handle.
        set: Option<u8>,
        /// The advertiser's address.
        address: [u8; 6],
    },
    /// An active scan's request, from `address`.
    ScanRequest {
        /// The scanner's address.
        address: [u8; 6],
    },
    /// A connection request to `peer`, from `initiator`.
    Connect {
        /// The initiator's address.
        initiator: [u8; 6],
        /// The peer's address.
        peer: [u8; 6],
    },
    /// A BR/EDR page to `to`, from `from`: the controller's own, or a classic peer's to it.
    Page {
        /// The pager's address.
        from: [u8; 6],
        /// The paged device's address.
        to: [u8; 6],
    },
}

/// A virtual peer on the air.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peer {
    /// Its address type (0 public, 1 random).
    pub kind: u8,
    /// Its address.
    pub address: [u8; 6],
    /// Whether it advertises now.
    pub advertising: bool,
    /// Whether its advertisements take connections.
    pub connectable: bool,
    /// Its advertising data.
    pub data: Vec<u8>,
    /// Its scan response's data, where it answers scan requests.
    pub response: Option<Vec<u8>>,
    /// The RSSI it is heard at.
    pub rssi: u8,
    /// Whether it advertises with extended PDUs, which only an extended scan reports.
    pub extended_pdu: bool,
    /// Whether it knows its keys: a link to it is encrypted once the controller's caller has
    /// judged the key ([`Virt::encrypting`]), and with any key where it does not.
    pub keyed: bool,
}

/// A key the host gave with LE Enable Encryption for a link to a peer that knows its keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Encrypting {
    /// The link's handle.
    pub handle: u16,
    /// What names the key: its random number, then its diversifier.
    pub name: [u8; 10],
    /// The key.
    pub key: aes::Block,
}

impl Peer {
    /// A peer advertising connectably, as a keyboard asking to reconnect does.
    pub fn connectable(kind: u8, address: [u8; 6]) -> Peer {
        Peer {
            kind,
            address,
            advertising: true,
            connectable: true,
            data: vec![0x02, 0x01, 0x06],
            response: None,
            rssi: 0xc4,
            extended_pdu: false,
            keyed: false,
        }
    }

    /// A peer advertising without taking connections, as a beacon does.
    pub fn beacon(kind: u8, address: [u8; 6], data: &[u8]) -> Peer {
        Peer {
            kind,
            address,
            advertising: true,
            connectable: false,
            data: data.to_vec(),
            response: None,
            rssi: 0xc4,
            extended_pdu: false,
            keyed: false,
        }
    }
}

/// The air: the peers on it and every frame the controller put on it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Air {
    /// The peers.
    pub peers: Vec<Peer>,
    /// The classic (BR/EDR) peers.
    pub classic: Vec<bredr::Classic>,
    /// The controller's frames, oldest first.
    pub log: Vec<Frame>,
}

/// Which family of commands the controller is locked to (3.1.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Legacy,
    Extended,
}

/// An extended advertising set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Set {
    properties: u16,
    own: u8,
    peer_kind: u8,
    peer: [u8; 6],
    random: Option<[u8; 6]>,
    enabled: bool,
    filter: u8,
    data: Vec<u8>,
    response: Vec<u8>,
}

impl Set {
    /// Takes LE Set Extended Advertising Data's (or Scan Response Data's) parameters `p` into its
    /// data or, for `response`, its scan response (7.8.54, 7.8.55).
    fn take_data(&mut self, response: bool, p: &[u8]) {
        let kept = if response {
            &mut self.response
        } else {
            &mut self.data
        };
        // The first fragment and complete data replace what it had; the others go on.
        if matches!(u8_at(p, 1), 0x01 | 0x03) {
            kept.clear();
        }
        let len = usize::from(u8_at(p, 3));
        kept.extend(p.iter().skip(4).take(len));
    }
}

/// A resolving list entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Resolving {
    kind: u8,
    peer: [u8; 6],
    peer_irk: [u8; 16],
    local_irk: [u8; 16],
}

/// The pending create.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Create {
    policy: u8,
    own: u8,
    kind: u8,
    peer: [u8; 6],
}

/// A connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    /// The peer's address.
    pub peer: [u8; 6],
    /// Whether the controller is its central.
    pub central: bool,
}

/// The virtual controller.
#[derive(Clone, Debug)]
pub struct Virt {
    caps: Caps,
    split: Splitter,
    out: VecDeque<Vec<u8>>,
    /// The air around it.
    pub air: Air,
    /// Every command it took, by opcode, in order.
    pub commands: Vec<u16>,
    /// Every driver command it took, by opcode, in order.
    pub drv: Vec<u16>,
    /// What the arbiter did that a controller does not allow, in order.
    pub violations: Vec<String>,
    credits: u8,
    mode: Option<Mode>,
    random: Option<[u8; 6]>,
    le_mask: u64,
    legacy_adv: bool,
    legacy_own: u8,
    legacy_filter: u8,
    sets: BTreeMap<u8, Set>,
    scanning: bool,
    scan_active: bool,
    scan_policy: u8,
    scan_own: u8,
    scan_dups: bool,
    seen: BTreeSet<[u8; 6]>,
    accept: Vec<(u8, [u8; 6])>,
    resolving: Vec<Resolving>,
    resolution: bool,
    creating: Option<Create>,
    /// The connections, by handle.
    pub links: BTreeMap<u16, Link>,
    next_handle: u16,
    held: BTreeMap<u16, u16>,
    /// The most ACL packets it held at once.
    pub most_held: usize,
    later: Vec<Vec<u8>>,
    /// Each opcode it answered Unknown HCI Command that its capabilities do not name as
    /// unimplemented, where it answers a kernel's stack ([`Caps::kernel`]).
    pub unknown: BTreeSet<u16>,
    /// The ACL data its peers received, oldest first, each with its link's handle and the
    /// payload (the L2CAP frame), where it answers a kernel's stack ([`Caps::kernel`]): its
    /// caller takes them as they come.
    pub data: VecDeque<(u16, Vec<u8>)>,
    /// The keys that wait for its caller's judgement ([`Virt::encrypts`]), oldest first.
    pub encrypting: VecDeque<Encrypting>,
    /// Its BR/EDR state ([`bredr`]).
    bredr: bredr::Bredr,
    /// The SCO data its peers received, oldest first, each with its synchronous link's handle
    /// and the payload: its caller takes them as they come.
    pub sco_data: VecDeque<(u16, Vec<u8>)>,
}

impl Virt {
    /// A controller after power-on.
    pub fn new(caps: Caps) -> Virt {
        Virt {
            caps,
            split: Splitter::new(Limits::SPEC),
            out: VecDeque::new(),
            air: Air::default(),
            commands: Vec::new(),
            drv: Vec::new(),
            violations: Vec::new(),
            credits: 1,
            mode: None,
            random: None,
            le_mask: 0x1f,
            legacy_adv: false,
            legacy_own: 0,
            legacy_filter: 0,
            sets: BTreeMap::new(),
            scanning: false,
            scan_active: false,
            scan_policy: 0,
            scan_own: 0,
            scan_dups: false,
            seen: BTreeSet::new(),
            accept: Vec::new(),
            resolving: Vec::new(),
            resolution: false,
            creating: None,
            links: BTreeMap::new(),
            next_handle: 0x0040,
            held: BTreeMap::new(),
            most_held: 0,
            later: Vec::new(),
            unknown: BTreeSet::new(),
            data: VecDeque::new(),
            encrypting: VecDeque::new(),
            bredr: bredr::Bredr::default(),
            sco_data: VecDeque::new(),
        }
    }

    /// Its capabilities.
    pub fn caps(&self) -> Caps {
        self.caps
    }

    /// The bytes the arbiter wrote to it.
    pub fn input(&mut self, bytes: &[u8]) {
        for split in self.split.feed(bytes) {
            match split {
                Split::Packet { kind, bytes } => match kind {
                    hci::COMMAND => self.command(Command::parse(&bytes)),
                    hci::ACL => self.acl(&bytes),
                    hci::SCO => self.sco(&bytes),
                    h4::DRV => self.driver(&bytes),
                    k => self
                        .violations
                        .push(format!("a packet of kind {k:#04x} to R")),
                },
                other => self
                    .violations
                    .push(format!("unframed input to R: {other:?}")),
            }
        }
    }

    /// The oldest packet it has for the arbiter.
    pub fn next_packet(&mut self) -> Option<Vec<u8>> {
        self.out.pop_front()
    }

    /// One round of the radio: what was answered for later comes now, scans report, a pending
    /// create connects to a present peer, a page and an inquiry go on, and held ACL packets
    /// complete.
    pub fn tick(&mut self) {
        let later = std::mem::take(&mut self.later);
        self.out.extend(later);
        self.classic_round();
        if self.scanning {
            self.scan_round();
        }
        if let Some(create) = self.creating {
            self.try_connect(create);
        }
        if !self.held.is_empty() {
            // A classic peer that takes a set number of packets a round leaves the rest held.
            let held = std::mem::take(&mut self.held);
            let mut completed = Vec::new();
            for (handle, n) in held {
                let now = self.classic_rate(handle).map_or(n, |rate| n.min(rate));
                if n > now {
                    self.held.insert(handle, n.saturating_sub(now));
                }
                if now > 0 {
                    completed.push((handle, now));
                }
            }
            if !completed.is_empty() {
                let mut params = vec![u8::try_from(completed.len()).unwrap_or(u8::MAX)];
                for (handle, n) in completed {
                    params.extend_from_slice(&handle.to_le_bytes());
                    params.extend_from_slice(&n.to_le_bytes());
                }
                self.event(hci::NUMBER_OF_COMPLETED_PACKETS, &params);
            }
        }
    }

    /// What its enabled sets put on the air, as the peers another controller hears them as, in
    /// the order of their handles.
    pub fn on_air(&self) -> Vec<Peer> {
        let enabled = self.sets.values().filter(|s| s.enabled);
        enabled
            .map(|s| {
                let address = self.set_address(s);
                let mut peer =
                    Peer::beacon(u8::from(address != self.caps.public), address, &s.data);
                peer.connectable = s.properties & 0x01 != 0;
                peer.response = (s.properties & 0x02 != 0).then(|| s.response.clone());
                peer.extended_pdu = s.properties & 0x10 == 0;
                peer
            })
            .collect()
    }

    /// A peer central connects to the advertising set `set`, from `peer`: the connection's event
    /// and the set's end, in the order the controller sends them. Nothing when the set is not
    /// advertising connectably.
    pub fn central_connects(&mut self, set: u8, peer: [u8; 6]) -> Option<u16> {
        let s = self.sets.get(&set)?.clone();
        if !s.enabled || s.properties & 0x0001 == 0 {
            return None;
        }
        let handle = self.new_link(peer, false);
        let local = self.set_address(&s);
        let connection = if self.caps.v2 && self.le_mask & (1 << 40) != 0 {
            enhanced_complete(0x29, handle, false, 0, peer, local, Some(set))
        } else {
            enhanced_complete(0x0a, handle, false, 0, peer, local, None)
        };
        let [lo, hi] = handle.to_le_bytes();
        let terminated = vec![0x12, 0x00, set, lo, hi, 0x00];
        if let Some(s) = self.sets.get_mut(&set) {
            s.enabled = false;
        }
        if !self.caps.v2 && self.caps.terminated_first {
            self.event(hci::LE_META, &terminated);
            self.event(hci::LE_META, &connection);
        } else {
            self.event(hci::LE_META, &connection);
            self.event(hci::LE_META, &terminated);
        }
        Some(handle)
    }

    /// A peer central connects to the legacy advertisement, from `peer`.
    pub fn central_connects_legacy(&mut self, peer: [u8; 6]) -> Option<u16> {
        if !self.legacy_adv {
            return None;
        }
        let handle = self.new_link(peer, false);
        self.legacy_adv = false;
        let [lo, hi] = handle.to_le_bytes();
        let mut p = vec![0x01, 0x00, lo, hi, 0x01, 0x00];
        p.extend_from_slice(&peer);
        p.extend_from_slice(&[0x18, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00]);
        self.event(hci::LE_META, &p);
        Some(handle)
    }

    /// R as the kernel leaves it once A's user channel is released: closed, and handed back to
    /// the kernel's own stack, whose init resets it (net/bluetooth/hci_sock.c:934-952,
    /// hci_sync.c:3873), so its links end. The runner's tests release it ([`crate::runner`]).
    #[cfg(unix)]
    pub fn released(&mut self) {
        *self = Virt::new(self.caps);
    }

    /// The peer on link `handle` sends `payload`, an L2CAP frame, in one ACL packet that starts
    /// it (packet boundary 0b10, first automatically flushable): false where no ACL link has the
    /// handle (a synchronous link's carries no ACL data) or the payload is longer than a packet's
    /// length field.
    pub fn peer_sends(&mut self, handle: u16, payload: &[u8]) -> bool {
        let Ok(len) = u16::try_from(payload.len()) else {
            return false;
        };
        if !self.links.contains_key(&handle) || self.bredr.is_sync(handle) {
            return false;
        }
        let mut p = Vec::with_capacity(payload.len().saturating_add(4));
        p.extend_from_slice(&(handle | 0x2000).to_le_bytes());
        p.extend_from_slice(&len.to_le_bytes());
        p.extend_from_slice(payload);
        self.out.push_back(h4::packet(hci::ACL, &p));
        true
    }

    /// Link `handle` is encrypted, or not, the peer having no such key (PIN or Key Missing).
    pub fn encrypts(&mut self, handle: u16, right: bool) {
        let [lo, hi] = handle.to_le_bytes();
        let status = if right { 0 } else { 0x06 };
        self.event(hci::ENCRYPTION_CHANGE, &[status, lo, hi, u8::from(right)]);
    }

    /// How many of link `handle`'s ACL packets it holds now, not yet completed.
    pub fn held_on(&self, handle: u16) -> u16 {
        self.held.get(&handle).copied().unwrap_or(0)
    }

    /// The link `handle` ends from the peer's side, after its synchronous links.
    pub fn peer_disconnects(&mut self, handle: u16) {
        self.syncs_end(handle, 0x13, true);
        if self.links.remove(&handle).is_some() {
            let [lo, hi] = handle.to_le_bytes();
            self.event(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, 0x13]);
        }
    }

    /// Whether the controller is scanning.
    pub fn scanning(&self) -> bool {
        self.scanning
    }

    /// Whether a create is pending.
    pub fn creating(&self) -> bool {
        self.creating.is_some()
    }

    /// The address the controller puts on the air for its own address type `own` toward
    /// `(kind, peer)`: public, its random address, or a resolvable private address from the
    /// resolving list's local IRK for the peer, when resolution is on and the entry has one
    /// (else public for 0x02, random for 0x03).
    pub fn own_address(
        &self,
        own: u8,
        kind: u8,
        peer: [u8; 6],
        random: Option<[u8; 6]>,
    ) -> [u8; 6] {
        let private = if own >= 2 && self.resolution {
            self.resolving
                .iter()
                .find(|r| r.kind == kind && r.peer == peer && r.local_irk != [0; 16])
                .map(|r| rpa(&r.local_irk))
        } else {
            None
        };
        match (private, own) {
            (Some(a), _) => a,
            (None, 0 | 2) => self.caps.public,
            (None, _) => random.unwrap_or([0; 6]),
        }
    }

    fn set_address(&self, s: &Set) -> [u8; 6] {
        self.own_address(s.own, s.peer_kind, s.peer, s.random)
    }

    fn new_link(&mut self, peer: [u8; 6], central: bool) -> u16 {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1) & 0x0eff;
        self.links.insert(handle, Link { peer, central });
        handle
    }

    fn event(&mut self, code: u8, params: &[u8]) {
        self.out.push_back(h4::event(code, params));
    }

    fn complete(&mut self, opcode: u16, returns: &[u8]) {
        let mut p = vec![self.caps.credits];
        p.extend_from_slice(&opcode.to_le_bytes());
        p.extend_from_slice(returns);
        self.credits = self.caps.credits;
        self.event(hci::COMMAND_COMPLETE, &p);
    }

    fn status(&mut self, opcode: u16, status: u8) {
        let [lo, hi] = opcode.to_le_bytes();
        self.credits = self.caps.credits;
        self.event(hci::COMMAND_STATUS, &[status, self.caps.credits, lo, hi]);
    }

    /// A driver packet, answered at once as the kernel answers it (net/bluetooth/hci_drv.c,
    /// hci_drv_process_cmd), by btusb's HCI Drv where its driver is btusb (btusb.c:3962-4045).
    fn driver(&mut self, bytes: &[u8]) {
        const UNSPECIFIED: u8 = 0x01;
        const UNKNOWN: u8 = 0x02;
        const INVALID_PARAMETERS: u8 = 0x03;
        let opcode = u16_at(bytes, 0);
        let params = bytes.get(4..).unwrap_or(&[]);
        self.drv.push(opcode);
        let btusb = self.caps.driver == "btusb";
        let fits = |want: usize| params.len() == want;
        let (status, data) = match opcode {
            _ if self.caps.driver.is_empty() => (UNKNOWN, None),
            0x0000 if !fits(0) => (INVALID_PARAMETERS, None),
            0x0000 => {
                let mut info = self.caps.driver.as_bytes().to_vec();
                info.resize(32, 0);
                let commands: &[u16] = if btusb {
                    &[0x0000, 0x0400, 0x0401]
                } else {
                    &[0x0000]
                };
                info.extend_from_slice(&u16::try_from(commands.len()).unwrap_or(0).to_le_bytes());
                for c in commands {
                    info.extend_from_slice(&c.to_le_bytes());
                }
                (0, Some(info))
            }
            0x0400 if btusb && fits(0) => {
                let mut r = vec![u8::try_from(self.caps.alts.len()).unwrap_or(0)];
                r.extend_from_slice(self.caps.alts);
                (0, Some(r))
            }
            0x0401 if btusb && fits(1) => match u8_at(params, 0) {
                alt if alt > 6 => (INVALID_PARAMETERS, None),
                alt if self.caps.alts.contains(&alt) => (0, None),
                _ => (UNSPECIFIED, None),
            },
            0x0400 | 0x0401 if btusb => (INVALID_PARAMETERS, None),
            _ => (UNKNOWN, None),
        };
        // Command Complete (0x0001) with return data, Command Status (0x0000) without.
        let event: u16 = if data.is_some() { 0x0001 } else { 0x0000 };
        let data = data.unwrap_or_default();
        let mut p = event.to_le_bytes().to_vec();
        let len = u16::try_from(data.len().saturating_add(3)).unwrap_or(u16::MAX);
        p.extend_from_slice(&len.to_le_bytes());
        p.extend_from_slice(&opcode.to_le_bytes());
        p.push(status);
        p.extend_from_slice(&data);
        self.out.push_back(h4::packet(h4::DRV, &p));
    }

    /// Whether it takes a legacy scanning or creation command: it does beside its extended
    /// advertising where its caps say so, else as [`Virt::lock`] says.
    fn legacy_ok(&mut self) -> bool {
        self.caps.legacy_in_extended || self.lock(Mode::Legacy)
    }

    /// Locks the controller to `mode`, or says it is locked to the other.
    fn lock(&mut self, mode: Mode) -> bool {
        match self.mode {
            Some(m) if m != mode => false,
            _ => {
                self.mode = Some(mode);
                true
            }
        }
    }

    fn advertising(&self) -> bool {
        self.legacy_adv || self.sets.values().any(|s| s.enabled)
    }

    fn accept_in_use(&self) -> bool {
        (self.scanning && self.scan_policy & 1 != 0)
            || self.creating.is_some_and(|c| c.policy & 1 != 0)
            || self.sets.values().any(|s| s.enabled && s.filter != 0)
            || (self.legacy_adv && self.legacy_filter != 0)
    }

    fn accept_room(&self) -> usize {
        usize::from(self.caps.accept_list)
    }

    fn resolving_room(&self) -> usize {
        usize::from(self.caps.resolving_list)
    }

    fn resolving_in_use(&self) -> bool {
        self.resolution && (self.advertising() || self.scanning || self.creating.is_some())
    }

    fn acl(&mut self, bytes: &[u8]) {
        let handle = hci::handle_at(bytes, 0);
        if !self.links.contains_key(&handle) {
            self.violations
                .push(format!("ACL to R on no link {handle:#06x}"));
            return;
        }
        if self.bredr.is_sync(handle) {
            let v = format!("ACL to R on synchronous link {handle:#06x}");
            self.violations.push(v);
            return;
        }
        let n = self.held.entry(handle).or_insert(0);
        *n = n.saturating_add(1);
        // LE's own pool, where it has one, holds its LE links' packets; the BR/EDR pool holds
        // its classic links', and its LE links' too where LE shares it.
        let shared = self.caps.le_buffers.1 == 0;
        let classic = self.is_classic(handle);
        let bredr = &self.bredr;
        let held: usize = self
            .held
            .iter()
            .filter(|(h, _)| shared || bredr.has(**h) == classic)
            .map(|(_, n)| usize::from(*n))
            .sum();
        self.most_held = self.most_held.max(held);
        let buffers = if shared || classic {
            usize::from(self.caps.acl_buffers.1)
        } else {
            usize::from(self.caps.le_buffers.1)
        };
        if held > buffers {
            self.violations
                .push(format!("ACL past R's {buffers} buffers: {held} held"));
        }
        if self.caps.kernel {
            let payload = bytes.get(4..).unwrap_or(&[]).to_vec();
            self.data.push_back((handle, payload));
        }
    }

    fn command(&mut self, c: Command) {
        if self.credits == 0 {
            self.violations
                .push(format!("command {:#06x} sent without R's credit", c.opcode));
        }
        self.credits = self.credits.saturating_sub(1);
        self.commands.push(c.opcode);
        let p = &c.params;
        let op = c.opcode;
        match op {
            _ if self.caps.unimplemented.contains(&op) => {
                if hci::answered_by_status(op) {
                    self.status(op, hci::UNKNOWN_COMMAND);
                } else {
                    self.complete(op, &[hci::UNKNOWN_COMMAND]);
                }
            }
            hci::RESET => {
                let caps = self.caps;
                let air = std::mem::take(&mut self.air);
                let commands = std::mem::take(&mut self.commands);
                let drv = std::mem::take(&mut self.drv);
                let violations = std::mem::take(&mut self.violations);
                let unknown = std::mem::take(&mut self.unknown);
                // What it sent before the reset is sent: the kernel's answers to driver packets
                // among it.
                let out = std::mem::take(&mut self.out);
                *self = Virt::new(caps);
                self.air = air;
                self.commands = commands;
                self.drv = drv;
                self.violations = violations;
                self.unknown = unknown;
                self.out = out;
                self.complete(op, &[0]);
            }
            _ if bredr::takes(op) => self.classic_command(op, p),
            0x0c01 | 0x0c63 | 0x0c6d | 0x202e | 0x204e | 0x2024 | 0x2031 => {
                self.complete(op, &[0]);
            }
            0x1001 => {
                let mut r = vec![0];
                r.extend_from_slice(&self.caps.version);
                self.complete(op, &r);
            }
            0x1002 => {
                let mut map = [0xffu8; 64];
                if !self.caps.extended {
                    if let Some(o) = map.get_mut(36) {
                        *o &= 0x01;
                    }
                    if let Some(o) = map.get_mut(37) {
                        *o = 0;
                    }
                }
                let mut r = vec![0];
                r.extend_from_slice(&map);
                self.complete(op, &r);
            }
            0x1003 => {
                let mut r = vec![0];
                r.extend_from_slice(&self.caps.features);
                self.complete(op, &r);
            }
            0x1004 => {
                let page = u8_at(p, 0);
                let (st, features) = match page {
                    _ if page > self.caps.pages => (INVALID, [0; 8]),
                    1 => (0, [0x0f, 0, 0, 0, 0, 0, 0, 0]),
                    2 => (0, [0x05, 0x03, 0, 0, 0, 0, 0, 0]),
                    _ => (0, [0; 8]),
                };
                let mut r = vec![st, page, self.caps.max_page];
                r.extend_from_slice(&features);
                self.complete(op, &r);
            }
            0x0c25 => self.complete(op, &[0, 0x60, 0x00]),
            0x0c46 | 0x0c5a => self.complete(op, &[0, 0x00]),
            0x0c5b => self.complete(op, &[0]),
            0x204b => self.complete(op, &[0, 0xf6, 0x0a]),
            0x1408 | 0x0c7c => {
                let handle = hci::handle_at(p, 0);
                let [lo, hi] = handle.to_le_bytes();
                let linked = self.links.contains_key(&handle);
                let st = if linked { 0 } else { hci::UNKNOWN_CONNECTION };
                if op == 0x1408 {
                    self.complete(op, &[st, lo, hi, if linked { 16 } else { 0 }]);
                } else {
                    self.complete(op, &[st, lo, hi]);
                }
            }
            0x1005 => {
                let (len, n) = self.caps.acl_buffers;
                let mut r = vec![0];
                r.extend_from_slice(&len.to_le_bytes());
                r.push(64);
                r.extend_from_slice(&n.to_le_bytes());
                r.extend_from_slice(&1u16.to_le_bytes());
                self.complete(op, &r);
            }
            0x1009 => {
                let mut r = vec![0];
                r.extend_from_slice(&self.caps.public);
                self.complete(op, &r);
            }
            0x2001 => {
                let mut m = [0u8; 8];
                for (i, b) in m.iter_mut().enumerate() {
                    *b = u8_at(p, i);
                }
                self.le_mask = u64::from_le_bytes(m);
                self.complete(op, &[0]);
            }
            0x2002 => {
                let (len, n) = self.caps.le_buffers;
                let mut r = vec![0];
                r.extend_from_slice(&len.to_le_bytes());
                r.push(n);
                self.complete(op, &r);
            }
            0x2003 => {
                // Encryption, data length, privacy, 2M, and extended advertising and LE Coded
                // where it has them.
                let f1 = if self.caps.extended { 0x51 } else { 0x41 };
                let f1 = if self.caps.coded { f1 | 0x08 } else { f1 };
                self.complete(op, &[0, 0x61, f1, 0, 0, 0, 0, 0, 0]);
            }
            0x2005 => {
                let st = if self.scanning || self.legacy_adv || self.creating.is_some() {
                    DISALLOWED
                } else {
                    let mut a = [0u8; 6];
                    for (i, b) in a.iter_mut().enumerate() {
                        *b = u8_at(p, i);
                    }
                    self.random = Some(a);
                    0
                };
                self.complete(op, &[st]);
            }
            0x2006 => {
                let st = if !self.lock(Mode::Legacy) || self.legacy_adv {
                    DISALLOWED
                } else {
                    self.legacy_own = u8_at(p, 5);
                    self.legacy_filter = u8_at(p, 14);
                    0
                };
                self.complete(op, &[st]);
            }
            0x2008 | 0x2009 => {
                let st = if self.lock(Mode::Legacy) {
                    0
                } else {
                    DISALLOWED
                };
                self.complete(op, &[st]);
            }
            0x200a => {
                if !self.lock(Mode::Legacy) {
                    self.complete(op, &[DISALLOWED]);
                    return;
                }
                let on = u8_at(p, 0) != 0;
                if on && !self.legacy_adv {
                    let address = self.own_address(self.legacy_own, 0, [0; 6], self.random);
                    self.air.log.push(Frame::Advert { set: None, address });
                }
                self.legacy_adv = on;
                self.complete(op, &[0]);
            }
            0x200b => {
                let st = if !self.legacy_ok() || self.scanning {
                    DISALLOWED
                } else {
                    self.scan_active = u8_at(p, 0) == 1;
                    self.scan_own = u8_at(p, 5);
                    self.scan_policy = u8_at(p, 6);
                    0
                };
                self.complete(op, &[st]);
            }
            0x200c => {
                if !self.legacy_ok() {
                    self.complete(op, &[DISALLOWED]);
                    return;
                }
                self.scan_enable(u8_at(p, 0) != 0, u8_at(p, 1) != 0);
                self.complete(op, &[0]);
            }
            0x200d => {
                if !self.legacy_ok() || self.creating.is_some() {
                    self.status(op, DISALLOWED);
                    return;
                }
                let mut peer = [0u8; 6];
                for (i, b) in peer.iter_mut().enumerate() {
                    *b = u8_at(p, i.saturating_add(6));
                }
                self.creating = Some(Create {
                    policy: u8_at(p, 4),
                    kind: u8_at(p, 5),
                    peer,
                    own: u8_at(p, 12),
                });
                self.status(op, 0);
            }
            0x200e => {
                if self.creating.take().is_none() {
                    self.complete(op, &[DISALLOWED]);
                    return;
                }
                self.complete(op, &[0]);
                let mut e = self.connection_event(0x0000, true, 0, [0; 6], [0; 6]);
                if let Some(s) = e.get_mut(1) {
                    *s = hci::UNKNOWN_CONNECTION;
                }
                self.event(hci::LE_META, &e);
            }
            0x200f => self.complete(op, &[0, self.caps.accept_list]),
            0x2010..=0x2012 => {
                let st = if self.accept_in_use() {
                    DISALLOWED
                } else {
                    let mut a = [0u8; 6];
                    for (i, b) in a.iter_mut().enumerate() {
                        *b = u8_at(p, i.saturating_add(1));
                    }
                    let entry = (u8_at(p, 0), a);
                    match op {
                        0x2010 => {
                            self.accept.clear();
                            0
                        }
                        0x2011 if self.accept.contains(&entry) => 0,
                        0x2011 if self.accept.len() >= self.accept_room() => CAPACITY,
                        0x2011 => {
                            self.accept.push(entry);
                            0
                        }
                        _ => {
                            self.accept.retain(|e| *e != entry);
                            0
                        }
                    }
                };
                self.complete(op, &[st]);
            }
            0x2017 => {
                let block = |from: usize| -> aes::Block {
                    std::array::from_fn(|i| u8_at(p, from.saturating_add(i)))
                };
                let mut r = vec![0];
                r.extend_from_slice(&aes::encrypt(&block(0), &block(16)));
                self.complete(op, &r);
            }
            0x2018 => self.complete(op, &[0, 1, 2, 3, 4, 5, 6, 7, 8]),
            0x2019 => {
                let handle = hci::handle_at(p, 0);
                let Some(peer) = self.links.get(&handle).map(|l| l.peer) else {
                    self.status(op, hci::UNKNOWN_CONNECTION);
                    return;
                };
                self.status(op, 0);
                if self.air.peers.iter().any(|x| x.keyed && x.address == peer) {
                    self.encrypting.push_back(Encrypting {
                        handle,
                        name: std::array::from_fn(|i| u8_at(p, i.saturating_add(2))),
                        key: std::array::from_fn(|i| u8_at(p, i.saturating_add(12))),
                    });
                    return;
                }
                let [lo, hi] = handle.to_le_bytes();
                self.later
                    .push(h4::event(hci::ENCRYPTION_CHANGE, &[0, lo, hi, 1]));
            }
            0x201a | 0x201b => {
                let mut r = vec![0];
                r.extend_from_slice(&u16_at(p, 0).to_le_bytes());
                self.complete(op, &r);
            }
            0x2027..=0x2029 => {
                let st = if self.resolving_in_use() {
                    DISALLOWED
                } else {
                    let kind = u8_at(p, 0);
                    let mut peer = [0u8; 6];
                    for (i, b) in peer.iter_mut().enumerate() {
                        *b = u8_at(p, i.saturating_add(1));
                    }
                    let mut peer_irk = [0u8; 16];
                    for (i, b) in peer_irk.iter_mut().enumerate() {
                        *b = u8_at(p, i.saturating_add(7));
                    }
                    let mut local_irk = [0u8; 16];
                    for (i, b) in local_irk.iter_mut().enumerate() {
                        *b = u8_at(p, i.saturating_add(23));
                    }
                    let same = |r: &Resolving| r.kind == kind && r.peer == peer;
                    match op {
                        0x2027 if self.resolving.iter().any(same) => INVALID,
                        0x2027 if self.resolving.len() >= self.resolving_room() => CAPACITY,
                        0x2027 => {
                            self.resolving.push(Resolving {
                                kind,
                                peer,
                                peer_irk,
                                local_irk,
                            });
                            0
                        }
                        0x2028 => {
                            self.resolving.retain(|r| !same(r));
                            0
                        }
                        _ => {
                            self.resolving.clear();
                            0
                        }
                    }
                };
                self.complete(op, &[st]);
            }
            0x202a => self.complete(op, &[0, self.caps.resolving_list]),
            0x202b | 0x202c => {
                // The resolvable private address the entry's peer or local IRK makes.
                let kind = u8_at(p, 0);
                let mut peer = [0u8; 6];
                for (i, b) in peer.iter_mut().enumerate() {
                    *b = u8_at(p, i.saturating_add(1));
                }
                let found = self
                    .resolving
                    .iter()
                    .find(|r| r.kind == kind && r.peer == peer)
                    .map(|r| {
                        if op == 0x202b {
                            r.peer_irk
                        } else {
                            r.local_irk
                        }
                    });
                match found {
                    Some(irk) => {
                        let mut r = vec![0];
                        r.extend_from_slice(&rpa(&irk));
                        self.complete(op, &r);
                    }
                    None => self.complete(op, &[hci::UNKNOWN_CONNECTION]),
                }
            }
            0x202d => {
                let st = if self.advertising() || self.scanning || self.creating.is_some() {
                    DISALLOWED
                } else {
                    self.resolution = u8_at(p, 0) != 0;
                    0
                };
                self.complete(op, &[st]);
            }
            0x202f => self.complete(op, &[0, 0xfb, 0, 0x48, 0x08, 0xfb, 0, 0x48, 0x08]),
            0x2035..=0x203d if !self.caps.extended => self.complete(op, &[hci::UNKNOWN_COMMAND]),
            0x2041..=0x2043 if !self.caps.extended => {
                if op == 0x2043 {
                    self.status(op, hci::UNKNOWN_COMMAND);
                } else {
                    self.complete(op, &[hci::UNKNOWN_COMMAND]);
                }
            }
            0x2035..=0x203d => self.extended_advertising(op, p),
            0x2041 => {
                let st = if !self.lock(Mode::Extended) || self.scanning {
                    DISALLOWED
                } else if u8_at(p, 2) & 0x04 != 0 && !self.caps.coded_scan {
                    0x11
                } else {
                    self.scan_own = u8_at(p, 0);
                    self.scan_policy = u8_at(p, 1);
                    self.scan_active = u8_at(p, 3) == 1;
                    0
                };
                self.complete(op, &[st]);
            }
            0x2042 => {
                if !self.lock(Mode::Extended) {
                    self.complete(op, &[DISALLOWED]);
                    return;
                }
                self.scan_enable(u8_at(p, 0) != 0, u8_at(p, 1) != 0);
                self.complete(op, &[0]);
            }
            0x2043 => {
                if !self.lock(Mode::Extended) || self.creating.is_some() {
                    self.status(op, DISALLOWED);
                    return;
                }
                let mut peer = [0u8; 6];
                for (i, b) in peer.iter_mut().enumerate() {
                    *b = u8_at(p, i.saturating_add(3));
                }
                self.creating = Some(Create {
                    policy: u8_at(p, 0),
                    own: u8_at(p, 1),
                    kind: u8_at(p, 2),
                    peer,
                });
                self.status(op, 0);
            }
            0x0406 => {
                let handle = hci::handle_at(p, 0);
                if self.links.remove(&handle).is_none() {
                    self.status(op, hci::UNKNOWN_CONNECTION);
                    return;
                }
                self.status(op, 0);
                self.syncs_end(handle, 0x16, false);
                let [lo, hi] = handle.to_le_bytes();
                self.later
                    .push(h4::event(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, 0x16]));
            }
            0x1405 => {
                let handle = u16_at(p, 0);
                let st = if self.links.contains_key(&(handle & 0x0fff)) {
                    0
                } else {
                    hci::UNKNOWN_CONNECTION
                };
                let [lo, hi] = handle.to_le_bytes();
                self.complete(op, &[st, lo, hi, 0xc4]);
            }
            _ if self.caps.kernel => self.kernel_command(op, p),
            _ => self.complete(op, &[hci::UNKNOWN_COMMAND]),
        }
    }

    /// A command its own answers do not take, from a kernel's stack: answered as [`kernel`]
    /// answers it, else Unknown HCI Command, recorded.
    fn kernel_command(&mut self, op: u16, p: &[u8]) {
        match kernel::answer(&self.caps, &self.links, op, p) {
            Some(kernel::Answer::Complete(r)) => self.complete(op, &r),
            Some(kernel::Answer::Status(status, then)) => {
                self.status(op, status);
                self.out.extend(then);
            }
            None => {
                self.unknown.insert(op);
                if hci::answered_by_status(op) {
                    self.status(op, hci::UNKNOWN_COMMAND);
                } else {
                    self.complete(op, &[hci::UNKNOWN_COMMAND]);
                }
            }
        }
    }

    fn extended_advertising(&mut self, op: u16, p: &[u8]) {
        if !self.lock(Mode::Extended) {
            self.complete(op, &[DISALLOWED]);
            return;
        }
        let handle = u8_at(p, 0);
        match op {
            0x2035 => {
                let st = match self.sets.get_mut(&handle) {
                    None => UNKNOWN_SET,
                    Some(s) if s.enabled => DISALLOWED,
                    Some(s) => {
                        let mut a = [0u8; 6];
                        for (i, b) in a.iter_mut().enumerate() {
                            *b = u8_at(p, i.saturating_add(1));
                        }
                        s.random = Some(a);
                        0
                    }
                };
                self.complete(op, &[st]);
            }
            0x2036 => {
                let full = !self.sets.contains_key(&handle)
                    && self.sets.len() >= usize::from(self.caps.sets);
                let st = if handle > 0xef {
                    INVALID
                } else if self.sets.get(&handle).is_some_and(|s| s.enabled) {
                    DISALLOWED
                } else if full {
                    CAPACITY
                } else {
                    let s = self.sets.entry(handle).or_default();
                    s.properties = u16_at(p, 1);
                    s.own = u8_at(p, 10);
                    s.peer_kind = u8_at(p, 11);
                    for (i, b) in s.peer.iter_mut().enumerate() {
                        *b = u8_at(p, i.saturating_add(12));
                    }
                    s.filter = u8_at(p, 18);
                    0
                };
                self.complete(op, &[st, 0x00]);
            }
            0x2037 | 0x2038 => {
                let st = match self.sets.get_mut(&handle) {
                    Some(s) => {
                        s.take_data(op == 0x2038, p);
                        0
                    }
                    None => UNKNOWN_SET,
                };
                self.complete(op, &[st]);
            }
            0x2039 => {
                let on = u8_at(p, 0) != 0;
                let n = usize::from(u8_at(p, 1));
                if n == 0 {
                    if on {
                        self.complete(op, &[INVALID]);
                        return;
                    }
                    for s in self.sets.values_mut() {
                        s.enabled = false;
                    }
                    self.complete(op, &[0]);
                    return;
                }
                let handles: Vec<u8> = (0..n)
                    .map(|i| u8_at(p, 2usize.saturating_add(i.saturating_mul(4))))
                    .collect();
                for h in &handles {
                    let Some(s) = self.sets.get(h) else {
                        self.complete(op, &[UNKNOWN_SET]);
                        return;
                    };
                    if on && s.own == 1 && s.random.is_none() {
                        self.complete(op, &[INVALID]);
                        return;
                    }
                }
                for h in handles {
                    let address = match self.sets.get(&h) {
                        Some(s) => self.set_address(s),
                        None => continue,
                    };
                    if let Some(s) = self.sets.get_mut(&h) {
                        if on && !s.enabled {
                            self.air.log.push(Frame::Advert {
                                set: Some(h),
                                address,
                            });
                        }
                        s.enabled = on;
                    }
                }
                self.complete(op, &[0]);
            }
            0x203a => self.complete(op, &[0, 0x72, 0x06]),
            0x203b => self.complete(op, &[0, self.caps.sets]),
            0x203c => {
                let st = match self.sets.get(&handle) {
                    None => UNKNOWN_SET,
                    Some(s) if s.enabled => DISALLOWED,
                    Some(_) => {
                        self.sets.remove(&handle);
                        0
                    }
                };
                self.complete(op, &[st]);
            }
            _ => {
                let st = if self.sets.values().any(|s| s.enabled) {
                    DISALLOWED
                } else {
                    self.sets.clear();
                    0
                };
                self.complete(op, &[st]);
            }
        }
    }

    fn scan_enable(&mut self, on: bool, dups: bool) {
        if on && !self.scanning {
            self.seen.clear();
        }
        self.scanning = on;
        self.scan_dups = dups;
    }

    fn scan_round(&mut self) {
        let peers = self.air.peers.clone();
        let extended = self.mode == Some(Mode::Extended);
        for peer in peers.iter().filter(|p| p.advertising) {
            if peer.extended_pdu && !extended {
                continue;
            }
            // With resolution on, an address a resolving entry's peer IRK makes is reported as
            // that entry's identity (type 0x02 or 0x03).
            let resolved = self
                .resolving
                .iter()
                .find(|r| {
                    self.resolution && r.peer_irk != [0; 16] && rpa(&r.peer_irk) == peer.address
                })
                .map(|r| (r.kind | 0x02, r.peer));
            let (kind, address) = resolved.unwrap_or((peer.kind, peer.address));
            if self.scan_policy & 1 != 0 && !self.accept.contains(&(kind & 0x01, address)) {
                continue;
            }
            if self.scan_dups && !self.seen.insert(address) {
                continue;
            }
            let mut reports = vec![(false, peer.data.clone())];
            if self.scan_active {
                let own = self.own_address(self.scan_own, peer.kind, peer.address, self.random);
                self.air.log.push(Frame::ScanRequest { address: own });
                if let Some(response) = &peer.response {
                    reports.push((true, response.clone()));
                }
            }
            for (response, data) in reports {
                let report = if extended {
                    let event_type: u16 = match (peer.extended_pdu, response, peer.connectable) {
                        (true, _, true) => 0x0001,
                        (true, _, false) => 0x0000,
                        (false, true, _) => 0x001b,
                        (false, false, true) => 0x0013,
                        (false, false, false) => 0x0010,
                    };
                    let mut r = vec![0x0d, 1];
                    r.extend_from_slice(&event_type.to_le_bytes());
                    r.push(kind);
                    r.extend_from_slice(&address);
                    r.extend_from_slice(&[1, 0, 0xff, 0x7f, peer.rssi, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
                    r.push(u8::try_from(data.len()).unwrap_or(0));
                    r.extend_from_slice(&data);
                    r
                } else {
                    let legacy_type = match (response, peer.connectable) {
                        (true, _) => 4,
                        (false, true) => 0,
                        (false, false) => 3,
                    };
                    let mut r = vec![0x02, 1, legacy_type, kind];
                    r.extend_from_slice(&address);
                    r.push(u8::try_from(data.len()).unwrap_or(0));
                    r.extend_from_slice(&data);
                    r.push(peer.rssi);
                    r
                };
                self.event(hci::LE_META, &report);
            }
        }
    }

    fn try_connect(&mut self, create: Create) {
        let target = self.air.peers.iter().find(|p| {
            p.advertising
                && p.connectable
                && if create.policy & 1 != 0 {
                    self.accept.contains(&(p.kind, p.address))
                } else {
                    p.kind == create.kind && p.address == create.peer
                }
        });
        let Some(peer) = target.cloned() else {
            return;
        };
        self.creating = None;
        let initiator = self.own_address(create.own, peer.kind, peer.address, self.random);
        self.air.log.push(Frame::Connect {
            initiator,
            peer: peer.address,
        });
        let handle = self.new_link(peer.address, true);
        let e = self.connection_event(handle, true, peer.kind, peer.address, initiator);
        self.event(hci::LE_META, &e);
    }

    /// The connection's event in the form the LE event mask asks for: v2, enhanced v1, or the
    /// legacy LE Connection Complete.
    fn connection_event(
        &self,
        handle: u16,
        central: bool,
        kind: u8,
        peer: [u8; 6],
        local: [u8; 6],
    ) -> Vec<u8> {
        if self.caps.v2 && self.le_mask & (1 << 40) != 0 {
            enhanced_complete(0x29, handle, central, kind, peer, local, None)
        } else if self.le_mask & (1 << 9) != 0 {
            enhanced_complete(0x0a, handle, central, kind, peer, local, None)
        } else {
            let [lo, hi] = handle.to_le_bytes();
            let mut p = vec![0x01, 0x00, lo, hi, u8::from(!central), kind];
            p.extend_from_slice(&peer);
            p.extend_from_slice(&[0x18, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00]);
            p
        }
    }
}

/// The parameters of an LE Enhanced Connection Complete, v1 (`code` 0x0a) or v2 (0x29, which
/// names the advertising set, 0xFF for none).
fn enhanced_complete(
    code: u8,
    handle: u16,
    central: bool,
    kind: u8,
    peer: [u8; 6],
    local: [u8; 6],
    set: Option<u8>,
) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    let mut p = vec![code, 0x00, lo, hi, u8::from(!central), kind];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&local);
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[0x18, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00]);
    if code == 0x29 {
        p.push(set.unwrap_or(0xff));
        p.extend_from_slice(&[0xff, 0xff]);
    }
    p
}

/// A stand-in for a resolvable private address made from `irk`: the top two bits 0b01, as an
/// RPA's are, the rest from the IRK's bytes. Two IRKs give two addresses; none is a public one.
pub fn rpa(irk: &[u8; 16]) -> [u8; 6] {
    let mut a = [0u8; 6];
    for (i, b) in irk.iter().enumerate() {
        if let Some(slot) = a.get_mut(i.checked_rem(6).unwrap_or(0)) {
            *slot ^= b.rotate_left(u32::try_from(i).unwrap_or(0));
        }
    }
    a[5] = (a[5] & 0x3f) | 0x40;
    a
}

pub mod aes;
pub mod bredr;
pub mod kernel;

#[cfg(test)]
mod tests;
