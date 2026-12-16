//! The kernel's Bluetooth monitor channel as tier 2 reads it: every controller's packets, each
//! with the controller's index, in the layout of the guest kernel's own
//! include/net/bluetooth/hci_mon.h (a header of opcode, index and length, little-endian, then the
//! packet without its H4 kind byte). The kernel stamps each packet as it enters or leaves the
//! controller's queue, on one clock for every controller, so a packet R gave and the same packet
//! H gave the host are timed against each other.

use crate::hci;

/// What a monitor packet is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A controller was registered.
    NewIndex,
    /// A controller was unregistered.
    DelIndex,
    /// A command the host sent the controller.
    Command,
    /// An event the controller gave the host.
    Event,
    /// ACL data the host sent.
    AclTx,
    /// ACL data the controller gave.
    AclRx,
    /// A socket bound to the index opened (HCI_MON_CTRL_OPEN): one that can send the controller
    /// packets beside the kernel's own stack (net/bluetooth/hci_sock.c, hci_sock_bind).
    Open,
    /// A socket bound to the index closed (HCI_MON_CTRL_CLOSE): for R, an arbiter's user
    /// channel let go, which the kernel reports before it closes R itself
    /// (net/bluetooth/hci_sock.c, hci_sock_release).
    Close,
    /// Anything else, by its opcode.
    Other(u16),
}

impl Kind {
    /// The kind of monitor opcode `code` (`HCI_MON_*`).
    pub fn of(code: u16) -> Kind {
        match code {
            0 => Kind::NewIndex,
            1 => Kind::DelIndex,
            2 => Kind::Command,
            3 => Kind::Event,
            4 => Kind::AclTx,
            5 => Kind::AclRx,
            14 => Kind::Open,
            15 => Kind::Close,
            other => Kind::Other(other),
        }
    }
}

/// One monitor packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// What it is.
    pub kind: Kind,
    /// The controller's index.
    pub index: u16,
    /// The packet, its H4 kind byte left out.
    pub payload: Vec<u8>,
}

/// The packet in `bytes`, one read of the monitor channel: None where it is shorter than its
/// header says.
pub fn parse(bytes: &[u8]) -> Option<Packet> {
    let code = hci::u16_at(bytes, 0);
    let index = hci::u16_at(bytes, 2);
    let len = usize::from(hci::u16_at(bytes, 4));
    let payload = bytes.get(6..6usize.checked_add(len)?)?.to_vec();
    Some(Packet {
        kind: Kind::of(code),
        index,
        payload,
    })
}

impl Packet {
    /// A command's opcode.
    pub fn command(&self) -> Option<u16> {
        (self.kind == Kind::Command).then(|| hci::u16_at(&self.payload, 0))
    }

    /// An event's code.
    pub fn event(&self) -> Option<u8> {
        (self.kind == Kind::Event).then(|| hci::u8_at(&self.payload, 0))
    }

    /// The opcode a Command Complete or Command Status answers, with its status.
    pub fn answers(&self) -> Option<(u16, u8)> {
        let p = self.payload.get(2..)?;
        match self.event()? {
            hci::COMMAND_COMPLETE => Some((hci::u16_at(p, 1), hci::u8_at(p, 3))),
            hci::COMMAND_STATUS => Some((hci::u16_at(p, 2), hci::u8_at(p, 0))),
            _ => None,
        }
    }

    /// A Command Complete's return parameters after its status, for `opcode`.
    pub fn returns(&self, opcode: u16) -> Option<&[u8]> {
        if self.event()? != hci::COMMAND_COMPLETE || self.answers()?.0 != opcode {
            return None;
        }
        self.payload.get(6..)
    }

    /// An LE connection's completion, in any of its forms (LE Connection Complete, LE Enhanced
    /// Connection Complete v1 or v2): its status and handle.
    pub fn le_connected(&self) -> Option<(u8, u16)> {
        if self.event()? != hci::LE_META {
            return None;
        }
        let p = self.payload.get(2..)?;
        matches!(hci::u8_at(p, 0), 0x01 | 0x0a | 0x29)
            .then(|| (hci::u8_at(p, 1), hci::handle_at(p, 2)))
    }

    /// ACL data's L2CAP frame (its 4-byte header left out), sent or received.
    pub fn acl_frame(&self) -> Option<&[u8]> {
        matches!(self.kind, Kind::AclTx | Kind::AclRx)
            .then(|| self.payload.get(4..))
            .flatten()
    }
}
