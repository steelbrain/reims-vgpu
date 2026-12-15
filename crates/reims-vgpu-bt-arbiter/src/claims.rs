//! What the arbiter learned of R at its init ([`crate::init`]), and what it tells each stack of
//! it.
//!
//! The arbiter answers the stacks' reads of R's identity and capabilities itself, from these
//! claims, without a trip to R: both stacks see R's features and buffers, the host its address
//! too. What it tells each stack R can do is R's own answer less what that stack may not send:
//! - neither stack is told of the stored link keys' commands, which the arbiter never sends R
//!   ([`crate::classify`]);
//! - neither is told of a command R claims and then fails at the arbiter's init, which is how
//!   the arbiter learns, from R's own answers, what the kernel's driver keeps from a chip by a
//!   quirk;
//! - the guest is told only of the commands it may send: the reads answered here and the
//!   commands on a link of its own.
//!
//! Everything here has a fixed size: three feature pages and the specification's 64 octets of
//! supported commands.

use crate::arbiter::Stack;
use crate::bits;
use crate::hci::{self, Command, u8_at, u16_at};

/// The LMP feature pages the arbiter reads and keeps: page 0 and the extended pages 1 and 2, as
/// many as the Linux host stack keeps (HCI_MAX_PAGES). A controller that names a higher page has
/// 2 told as its highest.
pub const PAGES: usize = 3;

/// Invalid HCI Command Parameters, the answer to a feature page past the highest.
const INVALID_PARAMETERS: u8 = 0x12;

/// The stored link keys' read, write and delete: the arbiter never sends them R (R keeps no key
/// of either stack's) and tells neither stack of them, so neither stack's init sends one.
pub const STORED_KEYS: [u16; 3] = [0x0c0d, 0x0c11, 0x0c12];

/// The commands an unbranded clone of a CSR controller locks up on, which the kernel's driver
/// keeps from one by its quirks (btusb.c, the fake-CSR quirks): Read Voice Setting, Read Page
/// Scan Type, and the default erroneous data reporting's read and write.
pub const CLONE_LOCKS: [u16; 4] = [0x0c25, 0x0c46, 0x0c5a, 0x0c5b];

/// The reads the arbiter answers the host from its claims.
const HOST_READS: [u16; 10] = [
    0x1001, // Read Local Version Information
    0x1002, // Read Local Supported Commands
    0x1003, // Read Local Supported Features
    0x1004, // Read Local Extended Features
    0x1005, // Read Buffer Size
    0x1009, // Read BD_ADDR
    0x2002, // LE Read Buffer Size
    0x2003, // LE Read Local Supported Features
    0x200f, // LE Read Filter Accept List Size
    0x202a, // LE Read Resolving List Size
];

/// The reads the arbiter answers the guest: the host's but R's address, which is never the
/// guest's (the guest has an identity of its own).
const GUEST_READS: [u16; 9] = [
    0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x2002, 0x2003, 0x200f, 0x202a,
];

/// The commands the guest is told R has, where R has them and their bits are known
/// ([`bits`]): the reads answered here and the commands on a link of its own. Each later share
/// of LE state with the guest adds its commands here.
const GUEST_COMMANDS: [u16; 15] = [
    0x2002, // LE Read Buffer Size
    0x2003, // LE Read Local Supported Features
    0x200f, // LE Read Filter Accept List Size
    0x202a, // LE Read Resolving List Size
    0x0406, // Disconnect
    0x041d, // Read Remote Version Information
    0x1408, // Read Encryption Key Size
    0x2013, // LE Connection Update
    0x2015, // LE Read Channel Map
    0x2016, // LE Read Remote Features
    0x2019, // LE Enable Encryption
    0x201a, // LE Long Term Key Request Reply
    0x201b, // LE Long Term Key Request Negative Reply
    0x2030, // LE Read PHY
    0x2032, // LE Set PHY
];

/// Whether `opcode` is an advertising command: legacy advertising's, and the extended and
/// periodic advertising sets' (volume 4, part E, 7.8.5 to 7.8.9 and 7.8.53 to 7.8.63).
pub fn advertising(opcode: u16) -> bool {
    matches!(opcode, 0x2006..=0x200a | 0x2035..=0x2040)
}

/// Whether R's version answer (Read Local Version Information's return parameters) is an
/// unbranded clone's of a CSR controller, by the kernel's own rule (btusb.c, the fake-CSR
/// check): a controller that says it is CSR's (company 10) and whose HCI revision and LMP
/// subversion, both CSR's firmware build, differ, or whose build predates the Bluetooth version
/// it claims.
pub fn csr_clone(version: &[u8]) -> bool {
    let hci_version = u8_at(version, 0);
    let revision = u16_at(version, 1);
    let company = u16_at(version, 4);
    let build = u16_at(version, 6);
    // The last build of each version: 1.1, 1.2, 2.0, 2.1 and 4.0.
    let lasts: [(u16, u8); 5] = [
        (0x034e, 1),
        (0x0529, 2),
        (0x0c5c, 3),
        (0x1899, 4),
        (0x22bb, 6),
    ];
    company == 10
        && (revision != build
            || lasts
                .iter()
                .any(|&(last, version)| build <= last && hci_version > version))
}

/// `returns` as `N` bytes, zero past its end.
pub(crate) fn take<const N: usize>(returns: &[u8]) -> [u8; N] {
    let mut out = [0; N];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8_at(returns, i);
    }
    out
}

/// What the arbiter learned of R, each field R's answer's return parameters after its status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    /// Read Local Version Information's.
    pub(crate) version: [u8; 8],
    /// Read Local Supported Commands', less the commands the arbiter learned R fails and the
    /// ones it never sends.
    pub(crate) commands: [u8; 64],
    /// The LMP feature pages 0 to 2.
    pub(crate) features: [[u8; 8]; PAGES],
    /// The highest page R answered, at most `PAGES - 1`.
    pub(crate) max_page: u8,
    /// Read BD_ADDR's.
    pub(crate) address: [u8; 6],
    /// Read Buffer Size's.
    pub(crate) buffers: [u8; 7],
    /// LE Read Buffer Size's.
    pub(crate) le_buffers: [u8; 3],
    /// LE Read Local Supported Features'.
    pub(crate) le_features: [u8; 8],
    /// The filter accept list's size, where R gave it.
    pub(crate) accept_list: Option<u8>,
    /// The resolving list's size, where R gave it.
    pub(crate) resolving_list: Option<u8>,
    /// Whether R does no Write Authenticated Payload Timeout: the arbiter then answers a stack's
    /// itself, as the kernel skips it for such a chip (hci_event.c, its quirk).
    pub(crate) answers_payload_timeout: bool,
}

impl Default for Claims {
    fn default() -> Claims {
        Claims {
            version: [0; 8],
            commands: [0; 64],
            features: [[0; 8]; PAGES],
            max_page: 0,
            address: [0; 6],
            buffers: [0; 7],
            le_buffers: [0; 3],
            le_features: [0; 8],
            accept_list: None,
            resolving_list: None,
            answers_payload_timeout: false,
        }
    }
}

impl Claims {
    /// Whether R has LE (LMP features page 0, LE Supported (Controller)).
    pub fn has_le(&self) -> bool {
        self.feature(0, 4) & 0x40 != 0
    }

    /// Whether R has extended LMP feature pages (page 0, Extended features).
    pub fn extended_features(&self) -> bool {
        self.feature(0, 7) & 0x80 != 0
    }

    /// Whether R has LE Extended Advertising (LE features bit 12), and with it advertising sets
    /// of their own addresses, which the stacks can share; without, R advertises only legacy
    /// advertising's one set under its one random address.
    pub fn extended_advertising(&self) -> bool {
        u8_at(&self.le_features, 1) & 0x10 != 0
    }

    /// Whether R is an unbranded clone of a CSR controller ([`csr_clone`]).
    pub fn csr_clone(&self) -> bool {
        csr_clone(&self.version)
    }

    /// Whether R has `opcode`, as the arbiter now knows: R said so and has not failed it.
    pub fn has(&self, opcode: u16) -> bool {
        bits::has(&self.commands, opcode)
    }

    /// Takes `opcode` out of what R has.
    pub(crate) fn clear(&mut self, opcode: u16) {
        bits::clear(&mut self.commands, opcode);
    }

    /// Byte `at` of feature page `page`, zero past what R gave.
    fn feature(&self, page: usize, at: usize) -> u8 {
        self.features.get(page).map_or(0, |p| u8_at(p, at))
    }

    /// What `stack` is told R can do: Read Local Supported Commands' octets.
    pub fn commands_for(&self, stack: Stack) -> [u8; 64] {
        match stack {
            Stack::Host => self.commands,
            Stack::Guest => {
                let mut out = [0; 64];
                for op in GUEST_COMMANDS {
                    if self.has(op) {
                        bits::set(&mut out, op);
                    }
                }
                out
            }
        }
    }

    /// Whether the arbiter answers `stack`'s `opcode` itself, from its claims, once it has them.
    pub fn reads(stack: Stack, opcode: u16) -> bool {
        match stack {
            Stack::Host => HOST_READS.contains(&opcode),
            Stack::Guest => GUEST_READS.contains(&opcode),
        }
    }

    /// The arbiter's own answer to `stack`'s `command`, its status first, where it answers it
    /// without R: a read of R's claims, or a command R was learned not to do and the kernel
    /// would not send it.
    pub fn answer(&self, stack: Stack, command: &Command) -> Option<Vec<u8>> {
        let with = |returns: &[u8]| {
            let mut out = vec![hci::SUCCESS];
            out.extend_from_slice(returns);
            Some(out)
        };
        if command.opcode == 0x0c7c && self.answers_payload_timeout {
            let [lo, hi] = hci::handle_at(&command.params, 0).to_le_bytes();
            return with(&[lo, hi]);
        }
        if !Claims::reads(stack, command.opcode) {
            return None;
        }
        match command.opcode {
            0x1001 => with(&self.version),
            0x1002 => with(&self.commands_for(stack)),
            0x1003 => with(self.features.first().unwrap_or(&[0; 8])),
            0x1004 => {
                let page = u8_at(&command.params, 0);
                let kept = self
                    .features
                    .get(usize::from(page))
                    .filter(|_| page <= self.max_page);
                let mut out = vec![
                    if kept.is_some() {
                        hci::SUCCESS
                    } else {
                        INVALID_PARAMETERS
                    },
                    page,
                    self.max_page,
                ];
                out.extend_from_slice(kept.unwrap_or(&[0; 8]));
                Some(out)
            }
            0x1005 => with(&self.buffers),
            0x1009 => with(&self.address),
            0x2002 => with(&self.le_buffers),
            0x2003 => with(&self.le_features),
            0x200f => self.accept_list.and_then(|n| with(&[n])),
            0x202a => self.resolving_list.and_then(|n| with(&[n])),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
