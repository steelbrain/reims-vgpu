//! H4, the byte stream between a host and a controller on a serial port (Core specification,
//! volume 4, part A): each packet follows one byte naming its kind ([`COMMAND`], [`ACL`],
//! [`SCO`], [`EVENT`], [`ISO`]), and its header says how long it is. The stream has no other
//! framing, so a byte that names no kind where a packet should start cannot be framed: the
//! framer drops it ([`Packet::Unframed`]) and reads the next byte as a packet's start.

/// The kind byte of a command, host to controller.
pub const COMMAND: u8 = 0x01;
/// The kind byte of ACL data.
pub const ACL: u8 = 0x02;
/// The kind byte of SCO data.
pub const SCO: u8 = 0x03;
/// The kind byte of an event, controller to host.
pub const EVENT: u8 = 0x04;
/// The kind byte of ISO data.
pub const ISO: u8 = 0x05;

/// A packet the host sent, as far as the model reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Packet {
    /// A command: its opcode and its parameters.
    Command {
        /// The opcode: the group in its top 6 bits, the command in its low 10.
        opcode: u16,
        /// The parameters.
        params: Vec<u8>,
    },
    /// A packet of another kind (data, or an event, which no host sends), whose payload the
    /// framer skipped.
    Skipped {
        /// Its kind byte.
        kind: u8,
        /// The length of its payload, which its header gave.
        len: usize,
    },
    /// A byte that names no kind, where a packet should start.
    Unframed(u8),
}

/// The length of the header that follows the kind byte `kind`, or None for a byte that names no
/// kind.
fn header_len(kind: u8) -> Option<usize> {
    match kind {
        COMMAND | SCO => Some(3),
        ACL | ISO => Some(4),
        EVENT => Some(2),
        _ => None,
    }
}

/// The length of the payload a header of `kind` gives.
fn payload_len(kind: u8, header: &[u8]) -> usize {
    let byte = |i: usize| usize::from(header.get(i).copied().unwrap_or(0));
    match kind {
        COMMAND | SCO => byte(2),
        ACL => byte(2) | (byte(3) << 8),
        // An ISO header's length is its low 14 bits.
        ISO => (byte(2) | (byte(3) << 8)) & 0x3fff,
        _ => byte(1),
    }
}

/// Where the framer is in the stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum State {
    /// Between packets.
    #[default]
    Idle,
    /// In a packet's header: its kind, and the header's bytes so far.
    Header {
        /// The kind byte.
        kind: u8,
        /// The header's bytes so far.
        have: Vec<u8>,
    },
    /// In a command's parameters.
    Params {
        /// The command's opcode.
        opcode: u16,
        /// How many parameter bytes its header gave.
        want: usize,
        /// The parameters so far.
        have: Vec<u8>,
    },
    /// Skipping the payload of a packet of another kind.
    Skip {
        /// Its kind byte.
        kind: u8,
        /// The payload's length.
        len: usize,
        /// The bytes still to skip.
        left: usize,
    },
}

/// The framer: it takes the host's bytes one at a time and gives each packet once its last byte
/// came. It keeps a command's bytes, at most 255 parameters, and none of any other packet.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Framer {
    state: State,
}

impl Framer {
    /// The packets `bytes` end, in order.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Packet> {
        bytes.iter().filter_map(|&b| self.push(b)).collect()
    }

    /// Whether the framer is between packets.
    pub fn idle(&self) -> bool {
        self.state == State::Idle
    }

    /// Takes one byte; the packet it ends, if it ends one.
    pub fn push(&mut self, byte: u8) -> Option<Packet> {
        match std::mem::take(&mut self.state) {
            State::Idle => match header_len(byte) {
                Some(_) => {
                    self.state = State::Header {
                        kind: byte,
                        have: Vec::with_capacity(4),
                    };
                    None
                }
                None => Some(Packet::Unframed(byte)),
            },
            State::Header { kind, mut have } => {
                have.push(byte);
                if have.len() < header_len(kind).unwrap_or(0) {
                    self.state = State::Header { kind, have };
                    return None;
                }
                let len = payload_len(kind, &have);
                if kind == COMMAND {
                    let opcode = u16::from_le_bytes([have[0], have[1]]);
                    if len == 0 {
                        return Some(Packet::Command {
                            opcode,
                            params: Vec::new(),
                        });
                    }
                    self.state = State::Params {
                        opcode,
                        want: len,
                        have: Vec::with_capacity(len),
                    };
                    return None;
                }
                if len == 0 {
                    return Some(Packet::Skipped { kind, len });
                }
                self.state = State::Skip {
                    kind,
                    len,
                    left: len,
                };
                None
            }
            State::Params {
                opcode,
                want,
                mut have,
            } => {
                have.push(byte);
                if have.len() < want {
                    self.state = State::Params { opcode, want, have };
                    return None;
                }
                Some(Packet::Command {
                    opcode,
                    params: have,
                })
            }
            State::Skip { kind, len, left } => {
                let left = left.saturating_sub(1);
                if left > 0 {
                    self.state = State::Skip { kind, len, left };
                    return None;
                }
                Some(Packet::Skipped { kind, len })
            }
        }
    }
}

/// The H4 bytes of an event: its kind byte, its code, its parameters' length and the parameters,
/// at most 255 bytes of them (a longer list is cut).
pub fn event(code: u8, params: &[u8]) -> Vec<u8> {
    let params = params.get(..params.len().min(255)).unwrap_or(params);
    let mut out = Vec::with_capacity(params.len() + 3);
    out.push(EVENT);
    out.push(code);
    out.push(u8::try_from(params.len()).unwrap_or(u8::MAX));
    out.extend_from_slice(params);
    out
}
