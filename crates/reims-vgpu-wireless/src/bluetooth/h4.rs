//! H4, the Core specification's byte stream between a host and a controller (volume 4, part A),
//! which the device's host and the arbiter speak: each packet follows one byte naming its kind
//! ([`COMMAND`], [`ACL`], [`SCO`], [`EVENT`], [`ISO`]), and its header says how long it is. The
//! stream has no other framing, so a byte that names no kind where a packet should start cannot
//! be framed: the framer drops it ([`Packet::Unframed`]) and reads the next byte as a packet's
//! start.
//!
//! A Linux HCI user channel carries one kind more, [`DRV`], between its user and the
//! controller's driver; only the [`Splitter`], which frames an arbiter's streams, takes it.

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
/// The kind byte of a driver packet on a Linux HCI user channel (HCI_DRV_PKT, Linux's
/// include/net/bluetooth/hci.h): a command to the controller's driver, which the kernel answers
/// itself, or its answer. Its header is a two-byte opcode and a two-byte length. It is no kind of
/// H4 between a host and a controller.
pub const DRV: u8 = 0xf1;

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

/// The length of the header that follows the kind byte `kind` in a [`Splitter`]'s stream, which
/// takes driver packets too.
fn split_header_len(kind: u8) -> Option<usize> {
    match kind {
        DRV => Some(4),
        _ => header_len(kind),
    }
}

/// The length of the payload a header of `kind` gives.
fn payload_len(kind: u8, header: &[u8]) -> usize {
    let byte = |i: usize| usize::from(header.get(i).copied().unwrap_or(0));
    match kind {
        COMMAND | SCO => byte(2),
        ACL | DRV => byte(2) | (byte(3) << 8),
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

/// The longest payload a [`Splitter`] keeps of each kind of packet, in bytes. Each is at most what
/// its kind's header can give (volume 4, part E, 5.4; a driver packet's, Linux's
/// include/net/bluetooth/hci_drv.h): [`Limits::SPEC`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// A command's parameters.
    pub command: usize,
    /// An ACL data packet's payload.
    pub acl: usize,
    /// A SCO data packet's payload.
    pub sco: usize,
    /// An event's parameters.
    pub event: usize,
    /// An ISO data packet's payload.
    pub iso: usize,
    /// A driver packet's payload.
    pub drv: usize,
}

impl Limits {
    /// The most each kind's header can give: a command's, a SCO packet's and an event's one-byte
    /// length (255), an ACL packet's and a driver packet's two-byte length (65535), and an ISO
    /// packet's 14-bit length (16383).
    pub const SPEC: Limits = Limits {
        command: 255,
        acl: 0xffff,
        sco: 255,
        event: 255,
        iso: 0x3fff,
        drv: 0xffff,
    };

    /// The limit for packets of `kind`, or 0 for a byte that names no kind.
    pub fn of(&self, kind: u8) -> usize {
        match kind {
            COMMAND => self.command,
            ACL => self.acl,
            SCO => self.sco,
            EVENT => self.event,
            ISO => self.iso,
            DRV => self.drv,
            _ => 0,
        }
    }
}

impl Default for Limits {
    fn default() -> Limits {
        Limits::SPEC
    }
}

/// What a [`Splitter`] gives for the bytes it took.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Split {
    /// A whole packet: its kind byte, then its header and payload.
    Packet {
        /// Its kind byte.
        kind: u8,
        /// Its header and payload, the kind byte left out.
        bytes: Vec<u8>,
    },
    /// A packet whose payload was longer than the splitter's limit for its kind: skipped whole by
    /// its header's length, none of it kept.
    Oversize {
        /// Its kind byte.
        kind: u8,
        /// Its payload's length, which its header gave.
        len: usize,
    },
    /// A byte that names no kind, where a packet should start.
    Unframed(u8),
}

/// Where a [`Splitter`] is in the stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum SplitState {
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
    /// In a kept packet's payload.
    Payload {
        /// The kind byte.
        kind: u8,
        /// The header's bytes and the payload's so far.
        bytes: Vec<u8>,
        /// The header's and payload's length together.
        want: usize,
    },
    /// Skipping the payload of a packet past its kind's limit.
    Skip {
        /// Its kind byte.
        kind: u8,
        /// Its payload's length.
        len: usize,
        /// The bytes still to skip.
        left: usize,
    },
}

/// The framer of a stream that carries every kind of packet both ways (an arbiter's, between a
/// controller and its hosts), a Linux user channel's driver packets ([`DRV`]) among them: it
/// keeps each whole packet whose payload is within its kind's limit, and skips any longer one by
/// its header's length. It holds at most one packet: a header (at most 4 bytes) and a payload of
/// at most its kind's limit, which is at most what the header can give ([`Limits::SPEC`]), so no
/// stream grows it further.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Splitter {
    limits: Limits,
    state: SplitState,
}

impl Splitter {
    /// A splitter between packets, keeping payloads within `limits`.
    pub fn new(limits: Limits) -> Splitter {
        Splitter {
            limits,
            state: SplitState::Idle,
        }
    }

    /// The limits it keeps payloads within.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Keeps payloads within `limits` from the next packet's header on.
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    /// Whether the splitter is between packets.
    pub fn idle(&self) -> bool {
        self.state == SplitState::Idle
    }

    /// What `bytes` end, in order.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Split> {
        bytes.iter().filter_map(|&b| self.push(b)).collect()
    }

    /// Takes one byte; what it ends, if it ends something.
    pub fn push(&mut self, byte: u8) -> Option<Split> {
        match std::mem::take(&mut self.state) {
            SplitState::Idle => match split_header_len(byte) {
                Some(_) => {
                    self.state = SplitState::Header {
                        kind: byte,
                        have: Vec::with_capacity(4),
                    };
                    None
                }
                None => Some(Split::Unframed(byte)),
            },
            SplitState::Header { kind, mut have } => {
                have.push(byte);
                let header = split_header_len(kind).unwrap_or(0);
                if have.len() < header {
                    self.state = SplitState::Header { kind, have };
                    return None;
                }
                let len = payload_len(kind, &have);
                if len > self.limits.of(kind) {
                    // Past a limit, so at least one byte long.
                    self.state = SplitState::Skip {
                        kind,
                        len,
                        left: len,
                    };
                    return None;
                }
                if len == 0 {
                    return Some(Split::Packet { kind, bytes: have });
                }
                let want = header.saturating_add(len);
                let mut bytes = Vec::with_capacity(want);
                bytes.extend_from_slice(&have);
                self.state = SplitState::Payload { kind, bytes, want };
                None
            }
            SplitState::Payload {
                kind,
                mut bytes,
                want,
            } => {
                bytes.push(byte);
                if bytes.len() < want {
                    self.state = SplitState::Payload { kind, bytes, want };
                    return None;
                }
                Some(Split::Packet { kind, bytes })
            }
            SplitState::Skip { kind, len, left } => {
                let left = left.saturating_sub(1);
                if left > 0 {
                    self.state = SplitState::Skip { kind, len, left };
                    return None;
                }
                Some(Split::Oversize { kind, len })
            }
        }
    }
}

/// The H4 bytes of a packet of `kind` whose header and payload are `bytes`.
pub fn packet(kind: u8, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len().saturating_add(1));
    out.push(kind);
    out.extend_from_slice(bytes);
    out
}

#[cfg(test)]
mod tests;
