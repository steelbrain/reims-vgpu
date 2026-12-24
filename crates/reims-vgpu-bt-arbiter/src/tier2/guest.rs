//! Tier 2's scripted guest: what it writes on the arbiter's guests' socket, as a guest's
//! controller model does (its hello naming the guest's identity, then the guest's H4 stream),
//! and how it reads what the arbiter sends back.

use reims_vgpu_wireless::bluetooth::h4::{Limits, Split, Splitter};
use reims_vgpu_wireless::bluetooth::sharing;

use crate::hci::{self, Command, Event};

/// Its first packet: the hello naming `identity`, of a guest that uses no advertising sets.
pub fn hello(identity: [u8; 6]) -> Vec<u8> {
    sharing::hello(identity, false)
}

/// The H4 bytes of command `opcode` with `params`.
pub fn command(opcode: u16, params: &[u8]) -> Vec<u8> {
    Command {
        opcode,
        params: params.to_vec(),
    }
    .h4()
}

/// LE Set Event Mask's parameters: the LE events a guest's stack of the legacy commands takes
/// (connection complete, advertising report, connection update, remote features, LTK request).
pub const LE_MASK: [u8; 8] = [0x1f, 0, 0, 0, 0, 0, 0, 0];

/// LE Set Scan Parameters' for a passive scan of every advertiser, under the public (identity)
/// address type.
pub const PASSIVE_SCAN: [u8; 7] = [0x00, 0x60, 0x00, 0x30, 0x00, 0x00, 0x00];

/// LE Create Connection's parameters to `peer` of address type `kind`, under the guest's
/// public (identity) address type, with the specification's typical intervals.
pub fn create(peer: [u8; 6], kind: u8) -> Vec<u8> {
    let mut p = vec![0x60, 0x00, 0x60, 0x00, 0x00, kind];
    p.extend_from_slice(&peer);
    p.push(0x00);
    p.extend_from_slice(&[
        0x18, 0x00, 0x28, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]);
    p
}

/// The H4 bytes of ACL data on link `handle` carrying `frame`, one packet that starts it.
pub fn acl(handle: u16, frame: &[u8]) -> Vec<u8> {
    let len = u16::try_from(frame.len()).unwrap_or(u16::MAX);
    let mut out = Vec::with_capacity(frame.len().saturating_add(5));
    out.push(hci::ACL);
    out.extend_from_slice(&(handle | 0x2000).to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(frame);
    out
}

/// What the guest heard, from one packet of the arbiter's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Heard {
    /// A command's answer: its opcode, status and, for a Command Complete, its return
    /// parameters after the status.
    Answer {
        /// The command's opcode.
        opcode: u16,
        /// Its status.
        status: u8,
        /// Its return parameters after the status (none for a Command Status).
        returns: Vec<u8>,
    },
    /// An LE advertising report, legacy or extended.
    Report,
    /// An LE connection's completion: its status and handle.
    Connected {
        /// Its status, 0 for success.
        status: u8,
        /// Its handle.
        handle: u16,
    },
    /// Number Of Completed Packets: each handle with its count.
    Completed(Vec<(u16, u16)>),
    /// A link ended: its handle.
    Disconnected(u16),
    /// Anything else.
    Other,
}

/// What one packet of kind `kind` with header and payload `bytes` told the guest.
pub fn heard(kind: u8, bytes: &[u8]) -> Heard {
    if kind != hci::EVENT {
        return Heard::Other;
    }
    let e = Event::parse(bytes);
    let p = &e.params;
    match e.code {
        hci::COMMAND_COMPLETE => Heard::Answer {
            opcode: hci::u16_at(p, 1),
            status: hci::u8_at(p, 3),
            returns: p.get(4..).unwrap_or(&[]).to_vec(),
        },
        hci::COMMAND_STATUS => Heard::Answer {
            opcode: hci::u16_at(p, 2),
            status: hci::u8_at(p, 0),
            returns: Vec::new(),
        },
        hci::NUMBER_OF_COMPLETED_PACKETS => {
            let n = usize::from(hci::u8_at(p, 0));
            Heard::Completed(
                (0..n)
                    .filter_map(|i| {
                        let at = i.checked_mul(4)?.checked_add(1)?;
                        let count_at = at.checked_add(2)?;
                        (p.len() >= count_at.checked_add(2)?)
                            .then(|| (hci::handle_at(p, at), hci::u16_at(p, count_at)))
                    })
                    .collect(),
            )
        }
        hci::DISCONNECTION_COMPLETE => Heard::Disconnected(hci::handle_at(p, 1)),
        hci::LE_META => match hci::u8_at(p, 0) {
            0x02 | 0x0d => Heard::Report,
            0x01 | 0x0a | 0x29 => Heard::Connected {
                status: hci::u8_at(p, 1),
                handle: hci::handle_at(p, 2),
            },
            _ => Heard::Other,
        },
        _ => Heard::Other,
    }
}

/// The guest's reading of its stream: H4 bytes in, what it heard out.
#[derive(Debug)]
pub struct Reader {
    split: Splitter,
}

impl Default for Reader {
    fn default() -> Reader {
        Reader {
            split: Splitter::new(Limits::SPEC),
        }
    }
}

impl Reader {
    /// What `bytes`, the next of the stream, told the guest, packet by packet.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Heard> {
        self.split
            .feed(bytes)
            .into_iter()
            .map(|s| match s {
                Split::Packet { kind, bytes } => heard(kind, &bytes),
                Split::Oversize { .. } | Split::Unframed(_) => Heard::Other,
            })
            .collect()
    }
}
