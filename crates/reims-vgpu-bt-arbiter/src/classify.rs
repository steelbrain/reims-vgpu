//! What the arbiter does with each command a stack sends, by its class.
//!
//! - [`Class::Never`] reaches R from neither stack: vendor commands (group 0x3f, which carry a
//!   chip's patch download, its address writes and whatever else its vendor defines) and the
//!   writes of the stored link keys a controller keeps (Write Stored Link Key and Delete Stored
//!   Link Key). The arbiter answers them as a controller that does not know them.
//! - [`Class::Handle`] names a connection handle: it reaches R only from the handle's owner
//!   ([`crate::owners`]).
//! - [`Class::Le`] is LE state with no handle: scanning, advertising, the lists, LE connections'
//!   creation. The host's goes to R; the guest's is refused until the arbiter shares that
//!   state between the stacks.
//! - [`Class::HostOwned`] is the rest, R's single-valued state and all of BR/EDR, which the host
//!   owns: the host's goes to R, and the guest's is refused (its controller model answers those
//!   itself).

use crate::hci::{LE_GROUP, VENDOR_GROUP, group};

/// Write Stored Link Key.
pub const WRITE_STORED_LINK_KEY: u16 = 0x0c11;
/// Delete Stored Link Key.
pub const DELETE_STORED_LINK_KEY: u16 = 0x0c12;

/// A command's class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Reaches R from neither stack.
    Never,
    /// Names a connection handle at this offset of its parameters.
    Handle(usize),
    /// LE state with no handle.
    Le,
    /// R's single-valued state and BR/EDR: the host's.
    HostOwned,
}

/// The commands that name a connection handle, with the handle's offset in their parameters
/// (volume 4, part E, 7: each command's parameters), outside BR/EDR's own, which the host owns
/// whatever their handle.
const HANDLES: &[(u16, usize)] = &[
    (0x0406, 0), // Disconnect
    (0x041d, 0), // Read Remote Version Information
    (0x0c2d, 0), // Read Transmit Power Level
    (0x0c7b, 0), // Read Authenticated Payload Timeout
    (0x0c7c, 0), // Write Authenticated Payload Timeout
    (0x1405, 0), // Read RSSI
    (0x1408, 0), // Read Encryption Key Size
    (0x2013, 0), // LE Connection Update
    (0x2015, 0), // LE Read Channel Map
    (0x2016, 0), // LE Read Remote Features
    (0x2019, 0), // LE Enable Encryption
    (0x201a, 0), // LE Long Term Key Request Reply
    (0x201b, 0), // LE Long Term Key Request Negative Reply
    (0x2020, 0), // LE Remote Connection Parameter Request Reply
    (0x2021, 0), // LE Remote Connection Parameter Request Negative Reply
    (0x2022, 0), // LE Set Data Length
    (0x2030, 0), // LE Read PHY
    (0x2032, 0), // LE Set PHY
];

/// The class of `opcode`.
pub fn class(opcode: u16) -> Class {
    if group(opcode) == VENDOR_GROUP
        || opcode == WRITE_STORED_LINK_KEY
        || opcode == DELETE_STORED_LINK_KEY
    {
        return Class::Never;
    }
    if let Some((_, at)) = HANDLES.iter().find(|(op, _)| *op == opcode) {
        return Class::Handle(*at);
    }
    if group(opcode) == LE_GROUP {
        return Class::Le;
    }
    Class::HostOwned
}

#[cfg(test)]
mod tests {
    use super::{Class, DELETE_STORED_LINK_KEY, WRITE_STORED_LINK_KEY, class};

    /// Every vendor opcode, and the stored-key writes, are of the class that never reaches R.
    #[test]
    fn vendor_and_stored_key_writes_are_never() {
        for opcode in 0xfc00..=0xffff {
            assert_eq!(class(opcode), Class::Never, "{opcode:#06x}");
        }
        assert_eq!(class(WRITE_STORED_LINK_KEY), Class::Never);
        assert_eq!(class(DELETE_STORED_LINK_KEY), Class::Never);
    }

    /// LE commands with a handle, without one, and the host's own.
    #[test]
    fn classes_by_opcode() {
        assert_eq!(class(0x0406), Class::Handle(0));
        assert_eq!(class(0x2019), Class::Handle(0));
        assert_eq!(class(0x200c), Class::Le);
        assert_eq!(class(0x0c03), Class::HostOwned);
        assert_eq!(class(0x0c13), Class::HostOwned);
    }
}
