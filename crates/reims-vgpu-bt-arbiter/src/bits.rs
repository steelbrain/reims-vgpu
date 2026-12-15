//! Where a command's bit lies in the 64 octets of Read Local Supported Commands (volume 4,
//! part E, 6.27), for the commands whose bits the arbiter keeps, clears or tells a stack.
//!
//! Each position is one the Linux host stack itself tests (net/bluetooth), or lies inside a run
//! of LE opcodes whose bits follow one another and whose stack-tested positions fix both ends.
//! A command with no position here is never told to the guest, and never cleared for the host.

/// The first run: LE Set Event Mask (0x2001) to LE Test End (0x201f), from bit 200 (octet 25,
/// bit 0), one bit each, the reserved opcode 0x2004 keeping its own. The stack tests 0x2007
/// (octet 25, 0x40), 0x200c, 0x200d, 0x200f and 0x2010 (octet 26: 0x08, 0x10, 0x40, 0x80),
/// 0x2013 and 0x2016 (octet 27: 0x04, 0x20).
const RUN_1: (u16, u16, usize) = (0x2001, 0x201f, 200);

/// The second run: LE Read Local P-256 Public Key (0x2025) to LE Set Privacy Mode (0x204e), from
/// bit 273 (octet 34, bit 1). The stack tests 0x2025 and 0x2026 (octet 34: 0x02, 0x04), 0x2029
/// and 0x202a (octet 34: 0x20, 0x40), 0x202e (octet 35: 0x04), 0x2041 to 0x2043 (octet 37:
/// 0x20, 0x40, 0x80), 0x204b (octet 38: 0x80) and 0x204e (octet 39: 0x04).
const RUN_2: (u16, u16, usize) = (0x2025, 0x204e, 273);

/// Single commands, at the octet and bit the stack tests.
const SINGLE: &[(u16, usize, u8)] = &[
    (0x0406, 0, 0x20),  // Disconnect
    (0x041d, 2, 0x80),  // Read Remote Version Information
    (0x043d, 29, 0x08), // Enhanced Setup Synchronous Connection
    (0x0c0d, 6, 0x20),  // Read Stored Link Key
    (0x0c11, 6, 0x40),  // Write Stored Link Key: between the read's bit and the delete's
    (0x0c12, 6, 0x80),  // Delete Stored Link Key
    (0x0c25, 9, 0x04),  // Read Voice Setting
    (0x0c46, 13, 0x01), // Read Page Scan Type
    (0x0c5a, 18, 0x04), // Read Default Erroneous Data Reporting
    (0x0c5b, 18, 0x08), // Write Default Erroneous Data Reporting
    (0x1408, 20, 0x10), // Read Encryption Key Size
];

/// The octet and the bit's mask of `opcode` in Read Local Supported Commands, where it is known.
pub fn position(opcode: u16) -> Option<(usize, u8)> {
    if let Some(&(_, octet, mask)) = SINGLE.iter().find(|(op, ..)| *op == opcode) {
        return Some((octet, mask));
    }
    let bit = [RUN_1, RUN_2].into_iter().find_map(|(first, last, at)| {
        if !(first..=last).contains(&opcode) {
            return None;
        }
        at.checked_add(usize::from(opcode.checked_sub(first)?))
    })?;
    let shift = u32::try_from(bit & 7).ok()?;
    Some((bit.wrapping_shr(3), 1u8.checked_shl(shift)?))
}

/// Whether `commands` (Read Local Supported Commands' octets) has `opcode`'s bit; false where its
/// position is not known.
pub fn has(commands: &[u8; 64], opcode: u16) -> bool {
    position(opcode)
        .and_then(|(octet, mask)| commands.get(octet).map(|o| o & mask != 0))
        .unwrap_or(false)
}

/// Clears `opcode`'s bit in `commands`, where its position is known.
pub fn clear(commands: &mut [u8; 64], opcode: u16) {
    if let Some((octet, mask)) = position(opcode)
        && let Some(o) = commands.get_mut(octet)
    {
        *o &= !mask;
    }
}

/// Sets `opcode`'s bit in `commands`, where its position is known.
pub fn set(commands: &mut [u8; 64], opcode: u16) {
    if let Some((octet, mask)) = position(opcode)
        && let Some(o) = commands.get_mut(octet)
    {
        *o |= mask;
    }
}

#[cfg(test)]
mod tests {
    use super::position;

    /// Every position the Linux host stack tests, read from its source, is where this module
    /// puts it.
    #[test]
    fn positions_match_the_ones_the_host_stack_tests() {
        let tested: &[(u16, usize, u8)] = &[
            (0x0406, 0, 0x20),
            (0x041d, 2, 0x80),
            // enhanced_sync_conn_capable (include/net/bluetooth/hci_core.h:2010-2012).
            (0x043d, 29, 0x08),
            (0x0c0d, 6, 0x20),
            (0x0c12, 6, 0x80),
            (0x0c25, 9, 0x04),
            (0x0c46, 13, 0x01),
            (0x0c5a, 18, 0x04),
            (0x0c5b, 18, 0x08),
            (0x1408, 20, 0x10),
            (0x2007, 25, 0x40),
            (0x200c, 26, 0x08),
            (0x200d, 26, 0x10),
            (0x200f, 26, 0x40),
            (0x2010, 26, 0x80),
            (0x2013, 27, 0x04),
            (0x2016, 27, 0x20),
            (0x2025, 34, 0x02),
            (0x2026, 34, 0x04),
            (0x2029, 34, 0x20),
            (0x202a, 34, 0x40),
            (0x202e, 35, 0x04),
            (0x2041, 37, 0x20),
            (0x2042, 37, 0x40),
            (0x2043, 37, 0x80),
            (0x204b, 38, 0x80),
            (0x204e, 39, 0x04),
        ];
        for &(op, octet, mask) in tested {
            assert_eq!(position(op), Some((octet, mask)), "{op:#06x}");
        }
    }

    /// Outside the runs and the single commands, no position is guessed.
    #[test]
    fn unknown_positions_are_none() {
        for op in [0x0c03_u16, 0x1001, 0x2020, 0x2024, 0x204f, 0x2060, 0xfc01] {
            assert_eq!(position(op), None, "{op:#06x}");
        }
    }
}
