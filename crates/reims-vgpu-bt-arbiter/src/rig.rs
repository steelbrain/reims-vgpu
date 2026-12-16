//! Tier 1's rig: the arbiter between the virtual controller ([`crate::virt`]) and two scripted
//! stacks, whose packets the rig moves until nothing more moves.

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
