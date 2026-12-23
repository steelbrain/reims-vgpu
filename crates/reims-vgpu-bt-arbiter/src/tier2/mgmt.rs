//! The kernel's Bluetooth management interface as tier 2 speaks it, standing in for BlueZ: the
//! commands it sends and the events it reads, in the layout of the guest kernel's own
//! include/net/bluetooth/mgmt.h. Each packet is a header (opcode or event, controller index,
//! parameters' length, all little-endian) and the parameters.

/// The index of no controller: commands about the interface itself.
pub const NO_INDEX: u16 = 0xffff;

/// Current settings' bit for a controller that is powered (`MGMT_SETTING_POWERED`).
pub const POWERED: u32 = 1 << 0;

/// Current settings' bit for LE on (`MGMT_SETTING_LE`).
pub const LE: u32 = 1 << 9;

/// A device's address type in mgmt: LE public (`BDADDR_LE_PUBLIC`).
pub const LE_PUBLIC: u8 = 0x01;

/// LE random (`BDADDR_LE_RANDOM`).
pub const LE_RANDOM: u8 = 0x02;

/// Add Device's action that keeps reconnecting the device whenever it advertises.
pub const AUTO_CONNECT: u8 = 0x02;

/// Device Disconnected's reason for a link the remote side ended (`MGMT_DEV_DISCONN_REMOTE`).
pub const BY_REMOTE: u8 = 0x03;

/// The commands tier 2 sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Read Controller Index List.
    ReadIndexList,
    /// Read Controller Information.
    ReadInfo,
    /// Set Powered.
    SetPowered,
    /// Set Secure Simple Pairing.
    SetSsp,
    /// Set Low Energy.
    SetLe,
    /// Get Connections.
    GetConnections,
    /// Add Device.
    AddDevice,
    /// Remove Device.
    RemoveDevice,
}

impl Op {
    /// The command's opcode.
    pub fn code(self) -> u16 {
        match self {
            Op::ReadIndexList => 0x0003,
            Op::ReadInfo => 0x0004,
            Op::SetPowered => 0x0005,
            Op::SetSsp => 0x000b,
            Op::SetLe => 0x000d,
            Op::GetConnections => 0x0015,
            Op::AddDevice => 0x0033,
            Op::RemoveDevice => 0x0034,
        }
    }
}

/// What the interface told, by event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A command completed: its opcode, status and return parameters.
    Complete {
        /// The command's opcode.
        opcode: u16,
        /// Its status, 0 for success.
        status: u8,
        /// Its return parameters.
        returns: Vec<u8>,
    },
    /// A command failed before it ran: its opcode and status.
    Status {
        /// The command's opcode.
        opcode: u16,
        /// Its status.
        status: u8,
    },
    /// A controller came (Index Added).
    IndexAdded,
    /// A controller went (Index Removed).
    IndexRemoved,
    /// An unconfigured controller came.
    UnconfiguredIndexAdded,
    /// A controller's settings changed: the new ones.
    NewSettings(u32),
    /// A device's link came up: its address and type.
    Connected {
        /// The device's address.
        address: [u8; 6],
        /// Its address type.
        kind: u8,
    },
    /// A device's link went: its address, type and the reason.
    Disconnected {
        /// The device's address.
        address: [u8; 6],
        /// Its address type.
        kind: u8,
        /// Why, as mgmt tells it ([`BY_REMOTE`] for the remote side).
        reason: u8,
    },
    /// Any other event, by its code.
    Other(u16),
}

/// The bytes of command `op` for controller `index` with `params`.
pub fn command(op: Op, index: u16, params: &[u8]) -> Vec<u8> {
    let len = u16::try_from(params.len()).unwrap_or(u16::MAX);
    let mut out = Vec::with_capacity(params.len().saturating_add(6));
    out.extend_from_slice(&op.code().to_le_bytes());
    out.extend_from_slice(&index.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(params);
    out
}

/// An address and its type, as mgmt's commands take them, with `tail` after.
pub fn address(address: [u8; 6], kind: u8, tail: &[u8]) -> Vec<u8> {
    let mut p = address.to_vec();
    p.push(kind);
    p.extend_from_slice(tail);
    p
}

/// The little-endian u16 at `at`, zero past the end.
fn u16_at(b: &[u8], at: usize) -> u16 {
    let lo = b.get(at).copied().unwrap_or(0);
    let hi = b.get(at.saturating_add(1)).copied().unwrap_or(0);
    u16::from_le_bytes([lo, hi])
}

/// The little-endian u32 at `at`, zero past the end.
fn u32_at(b: &[u8], at: usize) -> u32 {
    let lo = u32::from(u16_at(b, at));
    let hi = u32::from(u16_at(b, at.saturating_add(2)));
    lo | hi.wrapping_shl(16)
}

/// The six bytes of an address at `at`, zeros past the end.
fn address_at(b: &[u8], at: usize) -> [u8; 6] {
    let mut a = [0u8; 6];
    for (i, x) in a.iter_mut().enumerate() {
        *x = b.get(at.saturating_add(i)).copied().unwrap_or(0);
    }
    a
}

/// An event's controller index and what it told, where `bytes` hold a whole one.
pub fn parse(bytes: &[u8]) -> Option<(u16, Event)> {
    let code = u16_at(bytes, 0);
    let index = u16_at(bytes, 2);
    let len = usize::from(u16_at(bytes, 4));
    let p = bytes.get(6..6usize.checked_add(len)?)?;
    let event = match code {
        0x0001 => Event::Complete {
            opcode: u16_at(p, 0),
            status: p.get(2).copied().unwrap_or(0),
            returns: p.get(3..).unwrap_or(&[]).to_vec(),
        },
        0x0002 => Event::Status {
            opcode: u16_at(p, 0),
            status: p.get(2).copied().unwrap_or(0),
        },
        0x0004 => Event::IndexAdded,
        0x0005 => Event::IndexRemoved,
        0x001d => Event::UnconfiguredIndexAdded,
        0x0006 => Event::NewSettings(u32_at(p, 0)),
        0x000b => Event::Connected {
            address: address_at(p, 0),
            kind: p.get(6).copied().unwrap_or(0),
        },
        0x000c => Event::Disconnected {
            address: address_at(p, 0),
            kind: p.get(6).copied().unwrap_or(0),
            reason: p.get(7).copied().unwrap_or(0),
        },
        other => Event::Other(other),
    };
    Some((index, event))
}

/// Read Controller Information's answer, the parts tier 2 reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    /// The controller's address.
    pub address: [u8; 6],
    /// The settings it supports.
    pub supported: u32,
    /// The settings it has now.
    pub current: u32,
}

/// The [`Info`] in Read Controller Information's return parameters: the address (6 bytes), the
/// version (1) and the manufacturer (2), then the supported and the current settings (4 each).
pub fn info(returns: &[u8]) -> Option<Info> {
    if returns.len() < 17 {
        return None;
    }
    Some(Info {
        address: address_at(returns, 0),
        supported: u32_at(returns, 9),
        current: u32_at(returns, 13),
    })
}

/// The indexes in Read Controller Index List's return parameters.
pub fn indexes(returns: &[u8]) -> Vec<u16> {
    let n = usize::from(u16_at(returns, 0));
    (0..n)
        .filter_map(|i| {
            let at = i.checked_mul(2)?.checked_add(2)?;
            (returns.len() >= at.checked_add(2)?).then(|| u16_at(returns, at))
        })
        .collect()
}

/// The addresses and types in Get Connections' return parameters.
pub fn connections(returns: &[u8]) -> Vec<([u8; 6], u8)> {
    let n = usize::from(u16_at(returns, 0));
    (0..n)
        .filter_map(|i| {
            let at = i.checked_mul(7)?.checked_add(2)?;
            let kind = *returns.get(at.checked_add(6)?)?;
            Some((address_at(returns, at), kind))
        })
        .collect()
}
