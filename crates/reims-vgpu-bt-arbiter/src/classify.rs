//! What the arbiter does with each command a stack sends, by its class.
//!
//! - [`Class::Never`] reaches R from neither stack: vendor commands (group 0x3f, which carry a
//!   chip's patch download, its address writes and whatever else its vendor defines) and the
//!   writes of the stored link keys a controller keeps (Write Stored Link Key and Delete Stored
//!   Link Key). The arbiter answers them as a controller that does not know them.
//! - [`Class::Handle`] names a connection handle: it reaches R only from the handle's owner
//!   ([`crate::owners`]).
//! - [`Class::Link`] names a BR/EDR link's handle: it reaches R only from the handle's owner, and
//!   from the guest only where the arbiter carries that command for it.
//! - [`Class::Peer`] names a BR/EDR peer's address: it reaches R only from the stack whose link,
//!   or pending link, to the peer it is; a peer no stack has one to is the host's, and the
//!   guest may name it only to create a link to it or ask its name.
//! - [`Class::Le`] is LE state with no handle: scanning, advertising, the lists, LE connections'
//!   creation. The host's goes to R; the guest's is refused until the arbiter shares that
//!   state between the stacks.
//! - [`Class::HostOwned`] is the rest, R's single-valued state and BR/EDR's, which the host
//!   owns: the host's goes to R, and the guest's is refused (its controller model answers those
//!   itself), but where the arbiter carries that command for it.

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
    /// Names a BR/EDR link's handle at this offset of its parameters.
    Link(usize),
    /// Names a BR/EDR peer's address at this offset of its parameters.
    Peer(usize),
    /// LE state with no handle.
    Le,
    /// R's single-valued state and BR/EDR's: the host's.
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

/// The commands that name a BR/EDR link's handle, each at offset 0 of its parameters (volume
/// 4, part E, 7.1, 7.2, 7.3 and 7.5).
const LINKS: &[u16] = &[
    0x040f, // Change Connection Packet Type
    0x0411, // Authentication Requested
    0x0413, // Set Connection Encryption
    0x0415, // Change Connection Link Key
    0x041b, // Read Remote Supported Features
    0x041c, // Read Remote Extended Features
    0x041f, // Read Clock Offset
    0x0428, // Setup Synchronous Connection
    0x043d, // Enhanced Setup Synchronous Connection
    0x0801, // Hold Mode
    0x0803, // Sniff Mode
    0x0804, // Exit Sniff Mode
    0x0805, // Park State
    0x0806, // Exit Park State
    0x0807, // QoS Setup
    0x0809, // Role Discovery
    0x080c, // Read Link Policy Settings
    0x080d, // Write Link Policy Settings
    0x0810, // Flow Specification
    0x0811, // Sniff Subrating
    0x0c08, // Flush
    0x0c27, // Read Automatic Flush Timeout
    0x0c28, // Write Automatic Flush Timeout
    0x0c36, // Read Link Supervision Timeout
    0x0c37, // Write Link Supervision Timeout
    0x0c53, // Refresh Encryption Key
    0x0c5f, // Enhanced Flush
    0x1401, // Read Failed Contact Counter
    0x1402, // Reset Failed Contact Counter
    0x1403, // Read Link Quality
    0x1406, // Read AFH Channel Map
    0x1407, // Read Clock
];

/// The commands that name a BR/EDR peer's address, each at offset 0 of its parameters.
const PEERS: &[u16] = &[
    0x0405, // Create Connection
    0x0408, // Create Connection Cancel
    0x0409, // Accept Connection Request
    0x040a, // Reject Connection Request
    0x040b, // Link Key Request Reply
    0x040c, // Link Key Request Negative Reply
    0x040d, // PIN Code Request Reply
    0x040e, // PIN Code Request Negative Reply
    0x0419, // Remote Name Request
    0x041a, // Remote Name Request Cancel
    0x0429, // Accept Synchronous Connection Request
    0x042a, // Reject Synchronous Connection Request
    0x042b, // IO Capability Request Reply
    0x042c, // User Confirmation Request Reply
    0x042d, // User Confirmation Request Negative Reply
    0x042e, // User Passkey Request Reply
    0x042f, // User Passkey Request Negative Reply
    0x0430, // Remote OOB Data Request Reply
    0x0433, // Remote OOB Data Request Negative Reply
    0x0434, // IO Capability Request Negative Reply
    0x043e, // Enhanced Accept Synchronous Connection Request
    0x0445, // Remote OOB Extended Data Request Reply
    0x080b, // Switch Role
    0x0c60, // Send Keypress Notification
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
    if LINKS.contains(&opcode) {
        return Class::Link(0);
    }
    if PEERS.contains(&opcode) {
        return Class::Peer(0);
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

    /// LE commands with a handle, without one, BR/EDR's with a link's handle or a peer's
    /// address, and the host's own.
    #[test]
    fn classes_by_opcode() {
        assert_eq!(class(0x0406), Class::Handle(0));
        assert_eq!(class(0x2019), Class::Handle(0));
        assert_eq!(class(0x200c), Class::Le);
        assert_eq!(class(0x0803), Class::Link(0));
        assert_eq!(class(0x0405), Class::Peer(0));
        assert_eq!(class(0x040b), Class::Peer(0));
        assert_eq!(class(0x0c03), Class::HostOwned);
        assert_eq!(class(0x0c13), Class::HostOwned);
    }
}
