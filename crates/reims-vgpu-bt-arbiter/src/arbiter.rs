//! The arbiter's core: the three ends' streams, R's one command in flight, the stacks' queued
//! commands, the handles' owners, and the packets waiting for each end.
//!
//! Commands go onto R one at a time, whatever credit R allows, so R's every Command Complete or
//! Command Status answers the one command in flight and goes back to the stack that sent it.
//! Each stack is given one command credit: every answer the arbiter forwards or makes allows one
//! more command (its Num_HCI_Command_Packets is 1), so a stack has at most one command queued
//! here, and one past that is refused at once ([`Config::stack_commands`]). When R can take a
//! command, the host's goes first: the host's stack gives each command 2 seconds before it
//! takes the controller for dead, so a guest that floods commands may hold the host's back by
//! one command on R at most.

use reims_vgpu_wireless::bluetooth::h4::{self, Limits, Split, Splitter};

use crate::bounded::{Fifo, Packets};
use crate::classify::{self, Class};
use crate::counts::Counts;
use crate::hci::{self, Command, Event};
use crate::owners::{MAX_OWNED, Owners};

/// One of the arbiter's three ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum End {
    /// R, the real controller.
    Real,
    /// H, the host's stack.
    Host,
    /// G, the guest's stack.
    Guest,
}

impl End {
    /// The three ends.
    pub const ALL: [End; 3] = [End::Real, End::Host, End::Guest];
}

/// One of the two stacks the arbiter answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stack {
    /// The host's.
    Host,
    /// The guest's.
    Guest,
}

impl Stack {
    /// The end the stack is at.
    pub fn end(self) -> End {
        match self {
            Stack::Host => End::Host,
            Stack::Guest => End::Guest,
        }
    }
}

/// One value for each end.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PerEnd<T> {
    real: T,
    host: T,
    guest: T,
}

impl<T> PerEnd<T> {
    fn get(&self, end: End) -> &T {
        match end {
            End::Real => &self.real,
            End::Host => &self.host,
            End::Guest => &self.guest,
        }
    }

    fn get_mut(&mut self, end: End) -> &mut T {
        match end {
            End::Real => &mut self.real,
            End::Host => &mut self.host,
            End::Guest => &mut self.guest,
        }
    }
}

/// One value for each stack.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PerStack<T> {
    host: T,
    guest: T,
}

impl<T> PerStack<T> {
    fn get(&self, stack: Stack) -> &T {
        match stack {
            Stack::Host => &self.host,
            Stack::Guest => &self.guest,
        }
    }

    fn get_mut(&mut self, stack: Stack) -> &mut T {
        match stack {
            Stack::Host => &mut self.host,
            Stack::Guest => &mut self.guest,
        }
    }
}

/// The command credits the arbiter gives each stack: one, in every answer's
/// Num_HCI_Command_Packets. A stack that keeps to its credits has at most this many commands
/// queued here.
pub const STACK_CREDITS: usize = 1;

/// The most bytes of packets that wait for one end: two of the longest H4 packets the
/// specification allows (an ACL packet's kind byte, 4-byte header and 65535-byte payload:
/// volume 4, part E, 5.4.2), so one whole packet always fits behind another. A packet that does
/// not fit is dropped whole and counted.
pub const OUT_BYTES: usize = 2 * (1 + 4 + 0xffff);

/// What the arbiter is made with: its bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The most handles with an owner ([`MAX_OWNED`]).
    pub owners: usize,
    /// The most commands queued for each stack ([`STACK_CREDITS`]).
    pub stack_commands: usize,
    /// The most bytes of packets waiting for each end ([`OUT_BYTES`]).
    pub out_bytes: usize,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            owners: MAX_OWNED,
            stack_commands: STACK_CREDITS,
            out_bytes: OUT_BYTES,
        }
    }
}

/// R's one command in flight, and the stack it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InFlight {
    opcode: u16,
    origin: Stack,
}

/// The arbiter.
#[derive(Clone, Debug)]
pub struct Arbiter {
    splitters: PerEnd<Splitter>,
    out: PerEnd<Packets>,
    owners: Owners,
    queued: PerStack<Fifo<Command>>,
    in_flight: Option<InFlight>,
    /// The commands R said it can take, in its last Command Complete or Command Status
    /// (Num_HCI_Command_Packets). A controller can take one after its reset (volume 4, part E,
    /// 4.4).
    real_credits: u8,
    counts: Counts,
}

impl Arbiter {
    /// An arbiter with nothing in flight, nothing queued and no handle owned.
    pub fn new(config: Config) -> Arbiter {
        let splitter = Splitter::new(Limits::SPEC);
        Arbiter {
            splitters: PerEnd {
                real: splitter.clone(),
                host: splitter.clone(),
                guest: splitter,
            },
            out: PerEnd {
                real: Packets::new(config.out_bytes),
                host: Packets::new(config.out_bytes),
                guest: Packets::new(config.out_bytes),
            },
            owners: Owners::new(config.owners),
            queued: PerStack {
                host: Fifo::new(config.stack_commands),
                guest: Fifo::new(config.stack_commands),
            },
            in_flight: None,
            real_credits: 1,
            counts: Counts::default(),
        }
    }

    /// The bytes `end` sent, in order: their whole packets are acted on at once, one after
    /// another as if each came alone (R takes a command as soon as it can, before the next packet
    /// is read), and what they make waits for [`Arbiter::next_packet`].
    pub fn input(&mut self, end: End, bytes: &[u8]) {
        let splits = self.splitters.get_mut(end).feed(bytes);
        for split in splits {
            self.split(end, split);
            self.pump();
        }
    }

    /// The oldest packet waiting for `end`, in H4 framing (one packet, as a packet-at-a-time
    /// end such as an HCI socket takes it).
    pub fn next_packet(&mut self, end: End) -> Option<Vec<u8>> {
        self.out.get_mut(end).pop()
    }

    /// How many bytes of packets wait for `end`.
    pub fn waiting(&self, end: End) -> usize {
        self.out.get(end).bytes()
    }

    /// How many of `kind` the arbiter has counted.
    pub fn count(&self, kind: &str) -> u64 {
        self.counts.get(kind)
    }

    /// Every kind the arbiter has counted, with its count.
    pub fn counts(&self) -> Vec<(&'static str, u64)> {
        self.counts.all()
    }

    /// One thing `end`'s splitter gave.
    fn split(&mut self, end: End, split: Split) {
        match split {
            Split::Packet { kind, bytes } => match end {
                End::Real => self.real_packet(kind, &bytes),
                End::Host => self.stack_packet(Stack::Host, kind, &bytes),
                End::Guest => self.stack_packet(Stack::Guest, kind, &bytes),
            },
            Split::Oversize { .. } => self.counts.note(match end {
                End::Real => "a packet from R past its kind's limit, skipped",
                End::Host => "a packet from H past its kind's limit, skipped",
                End::Guest => "a packet from G past its kind's limit, skipped",
            }),
            Split::Unframed(_) => self.counts.note(match end {
                End::Real => "a byte from R that names no packet kind, dropped",
                End::Host => "a byte from H that names no packet kind, dropped",
                End::Guest => "a byte from G that names no packet kind, dropped",
            }),
        }
    }

    /// Queues `packet` for `end`, or drops it whole and counts it where it does not fit.
    fn send(&mut self, end: End, packet: Vec<u8>) -> bool {
        if self.out.get_mut(end).push(packet).is_ok() {
            return true;
        }
        self.counts.note(match end {
            End::Real => "a packet for R dropped: its queue was full",
            End::Host => "a packet for H dropped: its queue was full",
            End::Guest => "a packet for G dropped: its queue was full",
        });
        false
    }

    /// A packet from a stack.
    fn stack_packet(&mut self, stack: Stack, kind: u8, bytes: &[u8]) {
        match kind {
            hci::COMMAND => self.command(stack, Command::parse(bytes)),
            hci::ACL => {
                if self.owners.may_name(stack, hci::handle_at(bytes, 0)) {
                    self.send(End::Real, h4::packet(kind, bytes));
                } else {
                    self.counts.note(match stack {
                        Stack::Host => "ACL data from H on a handle not its own, dropped",
                        Stack::Guest => "ACL data from G on a handle not its own, dropped",
                    });
                }
            }
            hci::SCO | hci::ISO => match stack {
                Stack::Host => {
                    self.send(End::Real, h4::packet(kind, bytes));
                }
                Stack::Guest => self
                    .counts
                    .note("SCO or ISO data from G, dropped: the host's alone"),
            },
            _ => self.counts.note(match stack {
                Stack::Host => "an event from H, dropped",
                Stack::Guest => "an event from G, dropped",
            }),
        }
    }

    /// A command from a stack: refused at once by its class, or queued for R.
    fn command(&mut self, stack: Stack, command: Command) {
        let refusal = match classify::class(command.opcode) {
            Class::Never => Some((
                hci::UNKNOWN_COMMAND,
                match stack {
                    Stack::Host => "a vendor or stored-key command from H, refused",
                    Stack::Guest => "a vendor or stored-key command from G, refused",
                },
            )),
            Class::Handle(at) => {
                let handle = hci::handle_at(&command.params, at);
                (!self.owners.may_name(stack, handle)).then_some((
                    hci::UNKNOWN_CONNECTION,
                    match stack {
                        Stack::Host => "a command from H on a handle not its own, refused",
                        Stack::Guest => "a command from G on a handle not its own, refused",
                    },
                ))
            }
            Class::Le | Class::HostOwned => (stack == Stack::Guest).then_some((
                hci::COMMAND_DISALLOWED,
                "a command from G of the host's state, refused",
            )),
        };
        if let Some((status, kind)) = refusal {
            self.counts.note(kind);
            self.send(stack.end(), hci::refusal(command.opcode, status));
            return;
        }
        let opcode = command.opcode;
        if self.queued.get_mut(stack).push(command).is_err() {
            self.counts.note(match stack {
                Stack::Host => "a command from H past its credit, refused",
                Stack::Guest => "a command from G past its credit, refused",
            });
            self.send(stack.end(), hci::refusal(opcode, hci::COMMAND_DISALLOWED));
        }
    }

    /// Puts the next queued command onto R, if R can take one: the host's first.
    fn pump(&mut self) {
        if self.in_flight.is_some() || self.real_credits == 0 {
            return;
        }
        let stack = if !self.queued.get(Stack::Host).is_empty() {
            Stack::Host
        } else if !self.queued.get(Stack::Guest).is_empty() {
            Stack::Guest
        } else {
            return;
        };
        let Some(command) = self.queued.get_mut(stack).pop() else {
            return;
        };
        if self.send(End::Real, command.h4()) {
            self.in_flight = Some(InFlight {
                opcode: command.opcode,
                origin: stack,
            });
        } else {
            self.send(
                stack.end(),
                hci::refusal(command.opcode, hci::COMMAND_DISALLOWED),
            );
        }
    }

    /// A packet from R.
    fn real_packet(&mut self, kind: u8, bytes: &[u8]) {
        match kind {
            hci::EVENT => self.event(Event::parse(bytes)),
            hci::ACL => {
                let owner = self.owners.owner(hci::handle_at(bytes, 0));
                self.send(owner.end(), h4::packet(kind, bytes));
            }
            hci::SCO | hci::ISO => {
                self.send(End::Host, h4::packet(kind, bytes));
            }
            _ => self.counts.note("a command from R, dropped"),
        }
    }

    /// An event from R.
    fn event(&mut self, event: Event) {
        match event.code {
            hci::COMMAND_COMPLETE => self.answered(event, 0, 1),
            hci::COMMAND_STATUS => self.answered(event, 1, 2),
            _ => {
                let handle = handle_of(&event);
                let to = handle.map_or(Stack::Host, |h| self.owners.owner(h));
                if event.code == hci::DISCONNECTION_COMPLETE
                    && hci::u8_at(&event.params, 0) == hci::SUCCESS
                    && let Some(h) = handle
                {
                    self.owners.free(h);
                }
                self.send(to.end(), event.h4());
            }
        }
    }

    /// R's Command Complete or Command Status, whose Num_HCI_Command_Packets is at `num_at` of
    /// its parameters and whose opcode at `opcode_at`: R's credit, and the answer of the command
    /// in flight, which goes to the stack that sent it, allowing it one more command.
    fn answered(&mut self, mut event: Event, num_at: usize, opcode_at: usize) {
        self.real_credits = hci::u8_at(&event.params, num_at);
        let opcode = hci::u16_at(&event.params, opcode_at);
        if opcode == 0 {
            // Credit alone, as a controller says after its reset: no command answered.
            return;
        }
        match self.in_flight {
            Some(f) if f.opcode == opcode => {
                self.in_flight = None;
                if let Some(num) = event.params.get_mut(num_at) {
                    *num = 1;
                }
                self.send(f.origin.end(), event.h4());
            }
            _ => self
                .counts
                .note("an answer from R to no command in flight, dropped"),
        }
    }
}

/// The connection handle an event of R's is about, where it names one (volume 4, part E, 7.7:
/// each event's parameters): the events of a link the guest may own, BR/EDR's own left to the
/// host.
fn handle_of(event: &Event) -> Option<u16> {
    let at = match event.code {
        hci::DISCONNECTION_COMPLETE
        | hci::ENCRYPTION_CHANGE
        | hci::ENCRYPTION_CHANGE_V2
        | hci::READ_REMOTE_FEATURES_COMPLETE
        | hci::READ_REMOTE_VERSION_COMPLETE
        | hci::ENCRYPTION_KEY_REFRESH_COMPLETE => 1,
        hci::AUTHENTICATED_PAYLOAD_TIMEOUT_EXPIRED => 0,
        hci::LE_META => match hci::u8_at(&event.params, 0) {
            // Connection Update Complete, Read Remote Features Complete, PHY Update Complete,
            // Request Peer SCA Complete, Transmit Power Reporting, Subrate Change: a status,
            // then the handle.
            0x03 | 0x04 | 0x0c | 0x21 | 0x23 | 0x26 => 2,
            // Long Term Key Request, Remote Connection Parameter Request, Data Length Change,
            // Channel Selection Algorithm, Path Loss Threshold: the handle first.
            0x05 | 0x06 | 0x07 | 0x14 | 0x22 => 1,
            _ => return None,
        },
        _ => return None,
    };
    Some(hci::handle_at(&event.params, at))
}

#[cfg(test)]
mod tests;
