//! Tier 1's rig: the arbiter between the virtual controller ([`crate::virt`]) and two scripted
//! stacks, whose packets the rig moves until nothing more moves; and the packets and the scripted
//! answers of R that the tests of an arbiter with no virtual controller share.

use crate::arbiter::{Arbiter, Config, End, Stack};
use crate::hci::{self, Command, Event};
use crate::virt::{Caps, Virt};

/// The arbiter, R, and what each stack received and has not taken yet.
pub struct Rig {
    /// The arbiter.
    pub a: Arbiter,
    /// R.
    pub r: Virt,
    /// The host's packets, oldest first.
    pub host: Vec<Vec<u8>>,
    /// The guest's packets, oldest first.
    pub guest: Vec<Vec<u8>>,
    /// The time the arbiter was last told, in milliseconds.
    pub now: u64,
}

/// The opcode a Command Complete or Command Status packet answers, or None for any other
/// packet.
pub fn answers(packet: &[u8]) -> Option<u16> {
    if packet.first() != Some(&hci::EVENT) {
        return None;
    }
    let e = Event::parse(packet.get(1..).unwrap_or(&[]));
    match e.code {
        hci::COMMAND_COMPLETE => Some(hci::u16_at(&e.params, 1)),
        hci::COMMAND_STATUS => Some(hci::u16_at(&e.params, 2)),
        _ => None,
    }
}

/// An answer's status and return parameters: a Command Complete's after its opcode, a Command
/// Status's status alone.
pub fn returns(packet: &[u8]) -> Vec<u8> {
    let e = Event::parse(packet.get(1..).unwrap_or(&[]));
    match e.code {
        hci::COMMAND_COMPLETE => e.params.get(3..).unwrap_or(&[]).to_vec(),
        _ => vec![hci::u8_at(&e.params, 0)],
    }
}

impl Rig {
    /// The default arbiter over R with `caps`.
    pub fn new(caps: Caps) -> Rig {
        Rig::with(Config::default(), caps)
    }

    /// An arbiter made with `config` over R with `caps`.
    pub fn with(config: Config, caps: Caps) -> Rig {
        Rig {
            a: Arbiter::new(config),
            r: Virt::new(caps),
            host: Vec::new(),
            guest: Vec::new(),
            now: 0,
        }
    }

    /// `ms` milliseconds pass: the arbiter is told, and everything it makes moves.
    pub fn wait(&mut self, ms: u64) {
        self.now += ms;
        self.a.at(self.now);
        self.settle();
    }

    /// Moves packets between the arbiter, R and the stacks until none moves.
    pub fn settle(&mut self) {
        loop {
            let mut moved = false;
            while let Some(p) = self.a.next_packet(End::Real) {
                self.r.input(&p);
                moved = true;
            }
            while let Some(p) = self.r.next_packet() {
                self.a.input(End::Real, &p);
                moved = true;
            }
            while let Some(p) = self.a.next_packet(End::Host) {
                self.host.push(p);
                moved = true;
            }
            while let Some(p) = self.a.next_packet(End::Guest) {
                self.guest.push(p);
                moved = true;
            }
            if !moved {
                break;
            }
        }
    }

    /// One round of R's radio, then everything it makes moves.
    pub fn tick(&mut self) {
        self.r.tick();
        self.settle();
    }

    /// `stack` sends a packet's bytes.
    pub fn put(&mut self, stack: Stack, bytes: &[u8]) {
        self.a.input(stack.end(), bytes);
        self.settle();
    }

    /// `stack` sends a command and takes its answer: the status and return parameters.
    pub fn send(&mut self, stack: Stack, opcode: u16, params: &[u8]) -> Vec<u8> {
        let command = Command {
            opcode,
            params: params.to_vec(),
        };
        self.put(stack, &command.h4());
        let inbox = self.inbox(stack);
        let i = inbox
            .iter()
            .position(|p| answers(p) == Some(opcode))
            .unwrap_or_else(|| panic!("no answer to {opcode:#06x} for {stack:?}"));
        returns(&inbox.remove(i))
    }

    /// The host sends a command and takes its answer.
    pub fn host(&mut self, opcode: u16, params: &[u8]) -> Vec<u8> {
        self.send(Stack::Host, opcode, params)
    }

    /// Takes every event `stack` received that answers no command, in order.
    pub fn events(&mut self, stack: Stack) -> Vec<Event> {
        let inbox = self.inbox(stack);
        let mut out = Vec::new();
        inbox.retain(|p| {
            if p.first() == Some(&hci::EVENT) && answers(p).is_none() {
                out.push(Event::parse(p.get(1..).unwrap_or(&[])));
                false
            } else {
                true
            }
        });
        out
    }

    /// Takes every LE Meta event `stack` received, as its subevent's parameters, subevent code
    /// first.
    pub fn le_events(&mut self, stack: Stack) -> Vec<Vec<u8>> {
        self.events(stack)
            .into_iter()
            .filter(|e| e.code == hci::LE_META)
            .map(|e| e.params)
            .collect()
    }

    /// Takes every packet `stack` received, answers and events alike, in order.
    pub fn take_all(&mut self, stack: Stack) -> Vec<Vec<u8>> {
        std::mem::take(self.inbox(stack))
    }

    fn inbox(&mut self, stack: Stack) -> &mut Vec<Vec<u8>> {
        match stack {
            Stack::Host => &mut self.host,
            Stack::Guest => &mut self.guest,
        }
    }
}

/// The H4 bytes of a command.
pub fn command(opcode: u16, params: &[u8]) -> Vec<u8> {
    hci::Command {
        opcode,
        params: params.to_vec(),
    }
    .h4()
}

/// The H4 bytes of an event.
pub fn event(code: u8, params: &[u8]) -> Vec<u8> {
    hci::Event {
        code,
        params: params.to_vec(),
    }
    .h4()
}

/// The H4 bytes of a Command Status for `opcode` with `status`, allowing one command.
pub fn status(opcode: u16, status: u8) -> Vec<u8> {
    hci::command_status(opcode, status)
}

/// The H4 bytes of a Command Complete for `opcode` with `returns`, as a stack gets it.
pub fn complete(opcode: u16, returns: &[u8]) -> Vec<u8> {
    hci::command_complete(opcode, returns)
}

/// Every packet waiting for `end`.
pub fn drain(a: &mut Arbiter, end: End) -> Vec<Vec<u8>> {
    std::iter::from_fn(|| a.next_packet(end)).collect()
}

/// The opcode of an H4 command packet.
pub fn opcode(packet: &[u8]) -> u16 {
    assert_eq!(packet[0], hci::COMMAND, "a command: {packet:02x?}");
    u16::from_le_bytes([packet[1], packet[2]])
}

/// The opcodes of the commands in `sent`, in order.
pub fn opcodes(sent: &[Vec<u8>]) -> Vec<u16> {
    let mut out = Vec::new();
    for p in sent {
        out.push(opcode(p));
    }
    out
}

/// R's answer of success to `opcode`, as [`answer_r`] gives it and a stack hears it: a Command
/// Status where a controller answers the command so, else a Command Complete.
pub fn r_answered(opcode: u16) -> Vec<u8> {
    let [lo, hi] = opcode.to_le_bytes();
    if hci::answered_by_status(opcode) {
        event(hci::COMMAND_STATUS, &[0, 1, lo, hi])
    } else {
        event(hci::COMMAND_COMPLETE, &[1, lo, hi, 0])
    }
}

/// R, scripted: answers each command waiting for it with success, and gives back the commands
/// in order.
pub fn answer_r(a: &mut Arbiter) -> Vec<Vec<u8>> {
    let mut sent = Vec::new();
    while let Some(p) = a.next_packet(End::Real) {
        a.input(End::Real, &r_answered(opcode(&p)));
        sent.push(p);
    }
    sent
}

/// The H4 bytes of R's event `code` naming `peer` first, then `rest`.
pub fn about(code: u8, peer: [u8; 6], rest: &[u8]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(rest);
    event(code, &p)
}

/// The H4 bytes of a command `opcode` naming `peer` first, then `rest`.
pub fn naming(opcode: u16, peer: [u8; 6], rest: &[u8]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(rest);
    command(opcode, &p)
}

/// The H4 bytes of an ACL packet on `handle` carrying `data`.
pub fn acl(handle: u16, data: &[u8]) -> Vec<u8> {
    let mut out = vec![hci::ACL];
    out.extend_from_slice(&(handle | 0x2000).to_le_bytes());
    out.extend_from_slice(&u16::try_from(data.len()).unwrap().to_le_bytes());
    out.extend_from_slice(data);
    out
}

/// The H4 bytes of R's Connection Complete with `status` for an ACL link to `peer` on
/// `handle`.
pub fn connection_complete(status: u8, handle: u16, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![status];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x01, 0x00]);
    event(hci::CONNECTION_COMPLETE, &p)
}

/// The H4 bytes of R's Connection Request from `peer` for an ACL link.
pub fn connection_request(peer: [u8; 6]) -> Vec<u8> {
    about(hci::CONNECTION_REQUEST, peer, &[0x04, 0x04, 0x24, 0x01])
}

/// Create Connection's parameters toward `peer`.
pub fn create_connection(peer: [u8; 6]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(&[0x18, 0xcc, 0x01, 0x00, 0x00, 0x00, 0x01]);
    p
}

/// The H4 bytes of R's Disconnection Complete of success for `handle`.
pub fn disconnected(handle: u16) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    event(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, 0x13])
}

/// The H4 bytes of R's Link Key Request for `peer`, which is also the probe H hears.
pub fn key_request(peer: [u8; 6]) -> Vec<u8> {
    about(hci::LINK_KEY_REQUEST, peer, &[])
}

/// The H4 bytes of a Link Key Request Reply with `key` for `peer`.
pub fn key_reply(peer: [u8; 6], key: [u8; 16]) -> Vec<u8> {
    naming(0x040b, peer, &key)
}

/// The H4 bytes of a Link Key Request Negative Reply for `peer`.
pub fn negative(peer: [u8; 6]) -> Vec<u8> {
    naming(0x040c, peer, &[])
}

/// The H4 bytes of the Command Complete of success for `opcode` naming `peer`, as R answers a
/// reply naming a peer.
pub fn replied(opcode: u16, peer: [u8; 6]) -> Vec<u8> {
    let mut returns = vec![hci::SUCCESS];
    returns.extend_from_slice(&peer);
    hci::command_complete(opcode, &returns)
}

/// The H4 bytes of the Reset's Command Complete.
pub fn reset_done() -> Vec<u8> {
    event(hci::COMMAND_COMPLETE, &[1, 0x03, 0x0c, 0])
}

/// The guest named `identity` holds `peer`'s key, H holding `host_key` at its claim.
pub fn claimed(a: &mut Arbiter, identity: [u8; 6], peer: [u8; 6], host_key: Option<[u8; 16]>) {
    let mut records = a.records().clone();
    let key = host_key.map(|k| records.hash(&k));
    records.guest_paired(identity, peer, key);
    a.load_records(records);
}

/// The H4 bytes of a SCO packet on `handle`.
pub fn audio(handle: u16) -> Vec<u8> {
    let mut out = vec![hci::SCO];
    out.extend_from_slice(&handle.to_le_bytes());
    out.extend_from_slice(&[2, 0x55, 0xaa]);
    out
}

/// LE Extended Create Connection's parameters: one PHY, the rest the specification's typical.
pub fn ext_create(policy: u8, own: u8, kind: u8, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![policy, own, kind];
    p.extend_from_slice(&peer);
    p.push(0x01);
    p.extend_from_slice(&[
        0x60, 0, 0x60, 0, 0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0,
    ]);
    p
}

/// LE Set Extended Scan Parameters' for LE 1M.
pub fn ext_scan(own: u8, policy: u8, active: bool) -> Vec<u8> {
    vec![own, policy, 0x01, u8::from(active), 0x60, 0, 0x30, 0]
}

/// LE Set Scan Parameters'.
pub fn legacy_scan(own: u8, policy: u8, active: bool) -> Vec<u8> {
    vec![u8::from(active), 0x60, 0, 0x30, 0, own, policy]
}

/// An accept list command's parameters for public address `address`.
pub fn entry(address: [u8; 6]) -> Vec<u8> {
    let mut p = vec![0x00];
    p.extend_from_slice(&address);
    p
}

/// How many of `opcode` R took.
pub fn count(commands: &[u16], opcode: u16) -> usize {
    commands.iter().filter(|&&c| c == opcode).count()
}
