//! The arbiter's own init of R.
//!
//! The user channel's bind runs R's driver setup (its firmware) and none of the kernel's own
//! init (hci_sync.c), so R comes to the arbiter as the kernel last left it. The arbiter resets
//! it, reads what it needs to answer both stacks ([`crate::claims`]), and probes the commands
//! that a stack's init or links send and that a chip may claim without doing: each one R fails
//! is taken out of both stacks' claims, so neither stack's init stops on it. That is how the
//! arbiter learns from R's own answers what the kernel's driver keeps from such a chip by a
//! quirk, with no table of chips.
//!
//! Probes are reads, writes of R's default and commands on handle 0x0000, which names no link
//! after the reset, so a controller that does the command answers Unknown Connection
//! Identifier and one that does not answers Unknown HCI Command. A CSR clone is sent none of
//! the commands it locks up on ([`crate::claims::CLONE_LOCKS`]). On R with LE extended
//! advertising, the scan's parameters are probed too: on LE Coded where R claims it, which a
//! chip that fails it has taken out of both stacks' LE features, and on LE 1M, which a chip
//! that fails it has its scans made with the legacy commands.
//!
//! Beside its commands, the arbiter asks R's driver about R's USB alternate settings
//! ([`crate::drv`]); the kernel answers that at once, and the init ends once it did.
//!
//! The init is a fixed list of steps, one command each at most, so it ends after at most
//! [`STEPS`] of R's answers.

use crate::claims::{CLONE_LOCKS, Claims, MAX_SETS, PAGES, STORED_KEYS, take};
use crate::hci::{self, Command, u8_at};

/// One step of the init.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Reset.
    Reset,
    /// Read Local Version Information.
    Version,
    /// Read Local Supported Commands.
    Commands,
    /// Read Local Supported Features.
    Features,
    /// Read Local Extended Features, of a page.
    Page(u8),
    /// Read BD_ADDR.
    Address,
    /// Read Buffer Size.
    Buffers,
    /// LE Read Local Supported Features.
    LeFeatures,
    /// LE Read Buffer Size.
    LeBuffers,
    /// LE Read Number of Supported Advertising Sets, on R with LE extended advertising.
    Sets,
    /// LE Read Maximum Advertising Data Length, on R with LE extended advertising.
    AdvertisingData,
    /// LE Read Filter Accept List Size.
    AcceptList,
    /// LE Read Resolving List Size.
    ResolvingList,
    /// Read Voice Setting, which the host's init reads (a CSR clone's lock-up).
    VoiceSetting,
    /// Read Page Scan Type, which the host's init reads (a CSR clone's lock-up).
    PageScanType,
    /// Read Default Erroneous Data Reporting, which the host's init reads (a CSR clone's
    /// lock-up; an Actions ATS2851's claimed and not done).
    ErrorReporting,
    /// LE Read Transmit Power, which the host's init reads (some Broadcom chips' broken read).
    TransmitPower,
    /// Read Encryption Key Size on no link, which the host sends on each encrypted link (an
    /// ATS2851's claimed and not done).
    KeySize,
    /// Write Authenticated Payload Timeout on no link, which the host sends on each encrypted LE
    /// link (an ATS2851's claimed and not done).
    PayloadTimeout,
    /// LE Set Resolvable Private Address Timeout to its default, which the host's init writes
    /// (an ATS2851's claimed and not done).
    RpaTimeout,
    /// LE Set Extended Scan Parameters on LE 1M and LE Coded, where R claims LE Coded (some
    /// Intel chips claim it and do not scan on it, which the kernel's driver keeps from them
    /// by a quirk).
    ScanCoded,
    /// LE Set Extended Scan Parameters on LE 1M, where the Coded probe did not pass (an
    /// ATS2851's and an RTL8761B's extended scanning, which the kernel skips by a quirk).
    Scan1M,
}

/// How many steps the init has: it ends after at most this many of R's answers.
pub const STEPS: usize = 23;

/// The steps, in order.
const ORDER: [Step; STEPS] = [
    Step::Reset,
    Step::Version,
    Step::Commands,
    Step::Features,
    Step::Page(1),
    Step::Page(2),
    Step::Address,
    Step::Buffers,
    Step::LeFeatures,
    Step::LeBuffers,
    Step::Sets,
    Step::AdvertisingData,
    Step::AcceptList,
    Step::ResolvingList,
    Step::VoiceSetting,
    Step::PageScanType,
    Step::ErrorReporting,
    Step::TransmitPower,
    Step::KeySize,
    Step::PayloadTimeout,
    Step::RpaTimeout,
    Step::ScanCoded,
    Step::Scan1M,
];

/// The Resolvable Private Address timeout after a reset: 900 seconds (volume 4, part E, 7.8.45).
const RPA_TIMEOUT: [u8; 2] = 0x0384u16.to_le_bytes();

/// An Authenticated Payload Timeout of 30 seconds, in 10 ms units: the default (7.3.94).
const PAYLOAD_TIMEOUT: [u8; 2] = 0x0bb8u16.to_le_bytes();

/// LE Set Extended Scan Parameters' start for the probes, public and unfiltered, then LE 1M's
/// passive scan of 30 ms every 60 ms: on LE 1M alone.
const SCAN_1M: [u8; 8] = [0x00, 0x00, 0x01, 0x00, 0x60, 0x00, 0x30, 0x00];

/// The Coded probe's LE Coded scan, after [`SCAN_1M`]'s (whose PHYs octet then says both).
const SCAN_CODED: [u8; 5] = [0x00, 0x60, 0x00, 0x30, 0x00];

impl Step {
    /// The step's command, or None where it does not apply to R as known so far.
    fn command(self, c: &Claims) -> Option<Command> {
        let (opcode, params) = match self {
            Step::Reset => (hci::RESET, Vec::new()),
            Step::Version => (0x1001, Vec::new()),
            Step::Commands => (0x1002, Vec::new()),
            Step::Features => (0x1003, Vec::new()),
            Step::Page(page) => {
                let wanted = match page {
                    1 => c.extended_features(),
                    _ => page <= c.max_page,
                };
                if !wanted {
                    return None;
                }
                (0x1004, vec![page])
            }
            Step::Address => (0x1009, Vec::new()),
            Step::Buffers => (0x1005, Vec::new()),
            Step::LeFeatures => (0x2003, Vec::new()),
            Step::LeBuffers => (0x2002, Vec::new()),
            Step::Sets | Step::AdvertisingData if !c.extended_advertising() => return None,
            Step::Sets => (0x203b, Vec::new()),
            Step::AdvertisingData => (0x203a, Vec::new()),
            Step::AcceptList => (0x200f, Vec::new()),
            Step::ResolvingList => (0x202a, Vec::new()),
            Step::VoiceSetting => (0x0c25, Vec::new()),
            Step::PageScanType => (0x0c46, Vec::new()),
            Step::ErrorReporting => (0x0c5a, Vec::new()),
            Step::TransmitPower => (0x204b, Vec::new()),
            Step::KeySize => (0x1408, vec![0, 0]),
            Step::PayloadTimeout => {
                let [lo, hi] = PAYLOAD_TIMEOUT;
                (0x0c7c, vec![0, 0, lo, hi])
            }
            Step::RpaTimeout => (0x202e, RPA_TIMEOUT.to_vec()),
            Step::ScanCoded | Step::Scan1M if !c.extended_advertising() => return None,
            Step::ScanCoded if !c.coded() => return None,
            Step::Scan1M if c.ext_scan => return None,
            Step::ScanCoded => {
                let mut p = SCAN_1M.to_vec();
                if let Some(phys) = p.get_mut(2) {
                    *phys = 0x05;
                }
                p.extend_from_slice(&SCAN_CODED);
                (0x2041, p)
            }
            Step::Scan1M => (0x2041, SCAN_1M.to_vec()),
        };
        // A probe goes only where R says it has the command (Write Authenticated Payload
        // Timeout, whose bit is not known here, always).
        let probed = !matches!(
            self,
            Step::Reset
                | Step::Version
                | Step::Commands
                | Step::Features
                | Step::Page(_)
                | Step::Address
                | Step::Buffers
                | Step::LeFeatures
                | Step::LeBuffers
                | Step::Sets
                | Step::AdvertisingData
                | Step::PayloadTimeout
        );
        if probed && !c.has(opcode) {
            return None;
        }
        Some(Command { opcode, params })
    }

    /// R's answer to the step: its status and return parameters after the status. Err names
    /// why R cannot be shared.
    fn answered(self, c: &mut Claims, status: u8, returns: &[u8]) -> Result<(), &'static str> {
        let failed = status != hci::SUCCESS;
        let needed = |why: &'static str| if failed { Err(why) } else { Ok(()) };
        match self {
            Step::Reset => needed("R refused the arbiter's Reset")?,
            Step::Version => {
                needed("R answered no version")?;
                c.version = take(returns);
            }
            Step::Commands => {
                needed("R answered no supported commands")?;
                c.commands = take(returns);
                for op in STORED_KEYS {
                    c.clear(op);
                }
                if c.csr_clone() {
                    for op in CLONE_LOCKS {
                        c.clear(op);
                    }
                }
                // R's version came before: its company's rules apply.
                c.company_rules();
            }
            Step::Features => {
                needed("R answered no features")?;
                if let Some(p) = c.features.first_mut() {
                    *p = take(returns);
                }
                if !c.has_le() {
                    return Err("R has no LE");
                }
            }
            Step::Page(page) => {
                if failed {
                    c.max_page = page.saturating_sub(1);
                    return Ok(());
                }
                if page == 1 {
                    let highest = u8::try_from(PAGES.saturating_sub(1)).unwrap_or(u8::MAX);
                    c.max_page = u8_at(returns, 1).min(highest);
                }
                if let Some(p) = c.features.get_mut(usize::from(page)) {
                    *p = take(returns.get(2..).unwrap_or(&[]));
                }
            }
            Step::Address => {
                needed("R answered no address")?;
                c.address = take(returns);
            }
            Step::Buffers => {
                needed("R answered no buffer size")?;
                c.buffers = take(returns);
            }
            Step::LeFeatures => {
                needed("R answered no LE features")?;
                c.le_features = take(returns);
            }
            Step::LeBuffers => {
                needed("R answered no LE buffer size")?;
                c.le_buffers = take(returns);
            }
            Step::Sets => {
                c.sets = if failed {
                    0
                } else {
                    u8_at(returns, 0).min(MAX_SETS)
                };
            }
            Step::AdvertisingData => {
                c.max_advertising_data = take(returns);
            }
            Step::AcceptList => {
                c.accept_list = (!failed).then(|| u8_at(returns, 0));
                if failed {
                    c.clear(0x200f);
                }
            }
            Step::ResolvingList => {
                c.resolving_list = (!failed).then(|| u8_at(returns, 0));
                if failed {
                    c.clear(0x202a);
                }
            }
            Step::VoiceSetting => {
                if failed {
                    c.clear(0x0c25);
                }
            }
            Step::PageScanType => {
                if failed {
                    c.clear(0x0c46);
                }
            }
            Step::TransmitPower => {
                if failed {
                    c.clear(0x204b);
                }
            }
            Step::RpaTimeout => {
                if failed {
                    c.clear(0x202e);
                }
            }
            Step::ErrorReporting => {
                if failed {
                    c.clear(0x0c5a);
                    c.clear(0x0c5b);
                }
            }
            Step::KeySize => {
                if !matches!(status, hci::SUCCESS | hci::UNKNOWN_CONNECTION) {
                    c.clear(0x1408);
                }
            }
            Step::PayloadTimeout => {
                c.answers_payload_timeout =
                    !matches!(status, hci::SUCCESS | hci::UNKNOWN_CONNECTION);
            }
            Step::ScanCoded | Step::Scan1M => {
                if failed {
                    c.clear_coded();
                } else {
                    c.ext_scan = true;
                }
            }
        }
        Ok(())
    }
}

/// The init in progress: the step R has in flight, and what it learned so far.
#[derive(Clone, Debug)]
pub struct Init {
    at: usize,
    claims: Claims,
}

impl Default for Init {
    fn default() -> Init {
        Init::new()
    }
}

impl Init {
    /// An init at its first step.
    pub fn new() -> Init {
        Init {
            at: 0,
            claims: Claims::default(),
        }
    }

    /// The command of the next step that applies, which stays in flight until
    /// [`Init::answered`]; None once every step is done.
    pub fn next_command(&mut self) -> Option<Command> {
        while let Some(step) = ORDER.get(self.at) {
            if let Some(command) = step.command(&self.claims) {
                return Some(command);
            }
            self.at = self.at.saturating_add(1);
        }
        None
    }

    /// R's answer to the step in flight: its status and the return parameters after it. Err
    /// names why R cannot be shared.
    pub fn answered(&mut self, status: u8, returns: &[u8]) -> Result<(), &'static str> {
        let Some(&step) = ORDER.get(self.at) else {
            return Ok(());
        };
        self.at = self.at.saturating_add(1);
        step.answered(&mut self.claims, status, returns)
    }

    /// What the init learned.
    pub fn claims(self) -> Claims {
        self.claims
    }
}

#[cfg(test)]
mod tests;
