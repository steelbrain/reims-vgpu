//! The host's switch of its radios (rfkill): airplane mode, or Bluetooth off in a desktop's
//! settings.
//!
//! The kernel gives each controller a switch of its own, and refuses to block one whose user
//! channel is taken (net/bluetooth/hci_core.c, hci_rfkill_set_block). So while A holds R, the
//! host's switch blocks H and leaves R on the air for the guest. A watches H's switch
//! ([`Switch`]) and, once it is blocked, ends as where it is told to stop ([`crate::runner`]);
//! R's own switch is then blocked ([`set`]), as it would have been. Turning the switch back on
//! unblocks R as any controller, and the next guest that connects starts A again.
//!
//! The kernel gives a new switch the last state that was set for every Bluetooth controller at
//! once (rfkill_sync), which can still be blocked where the user has since switched R alone back
//! on. R was on as A took it, so A unblocks H's switch before it watches it
//! ([`crate::ends::switches`]).
//!
//! /dev/rfkill gives one event a read: first each switch there is, then each change
//! (net/rfkill/core.c). H's comes once the host's stack has powered H off, through A. A ends
//! within its bound after it ([`crate::runner::END_MS`]), before systemd-rfkill keeps H's state
//! for the next virtual controller, 5 s after the last change (src/rfkill/rfkill.c in systemd).

use std::fs::File;
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};

/// The bytes of an event, struct rfkill_event's (include/uapi/linux/rfkill.h): the switch's
/// index, a little-endian u32 on every host A runs on, then its type, the operation, and whether
/// it is blocked by software and by hardware.
const EVENT: usize = 8;
/// RFKILL_TYPE_BLUETOOTH.
const BLUETOOTH: u8 = 2;
/// RFKILL_OP_DEL: the switch goes.
const DEL: u8 = 1;
/// RFKILL_OP_CHANGE: the switch's state.
const CHANGE: u8 = 2;

/// H's switch, watched.
#[derive(Debug)]
pub struct Switch {
    events: File,
    host: u32,
}

impl Switch {
    /// The switch of index `host`, by the events `events` gives, non-blocking.
    pub fn new(events: OwnedFd, host: u32) -> Switch {
        Switch {
            events: File::from(events),
            host,
        }
    }

    /// Reads one event: whether it tells that H is blocked. Err where the events ended or failed.
    pub fn blocked(&mut self) -> io::Result<bool> {
        let mut event = [0u8; EVENT];
        match self.events.read(&mut event) {
            Ok(EVENT) => Ok(blocks(event, self.host)),
            Ok(_) => Err(ErrorKind::UnexpectedEof.into()),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }
}

impl AsRawFd for Switch {
    fn as_raw_fd(&self) -> RawFd {
        self.events.as_raw_fd()
    }
}

/// Whether `event` tells that switch `index` is blocked, by software or hardware.
fn blocks(event: [u8; EVENT], index: u32) -> bool {
    let [a, b, c, d, _, op, soft, hard] = event;
    u32::from_le_bytes([a, b, c, d]) == index && op != DEL && (soft != 0 || hard != 0)
}

/// Blocks switch `index`, a controller's, by software, or unblocks it: one event written to
/// `switches`, /dev/rfkill.
pub fn set(switches: &mut impl Write, index: u32, blocked: bool) -> io::Result<()> {
    let [a, b, c, d] = index.to_le_bytes();
    switches.write_all(&[a, b, c, d, BLUETOOTH, CHANGE, u8::from(blocked), 0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// H is blocked where its own switch is there or changes blocked, by software or by hardware;
    /// another's block, its own unblock and its going are none.
    #[test]
    fn hs_own_block_alone_counts() {
        let event = |index: u8, op, soft, hard| [index, 0, 0, 0, BLUETOOTH, op, soft, hard];
        assert!(blocks(event(3, CHANGE, 1, 0), 3));
        assert!(blocks(event(3, CHANGE, 0, 1), 3));
        assert!(blocks(event(3, 0, 1, 0), 3));
        assert!(!blocks(event(3, CHANGE, 0, 0), 3));
        assert!(!blocks(event(4, CHANGE, 1, 0), 3));
        assert!(!blocks(event(3, DEL, 1, 0), 3));
    }

    /// A block is written as the event that tells of it is read, one of 8 bytes, and so is an
    /// unblock.
    #[test]
    fn a_switch_is_set_by_one_event() {
        for blocked in [true, false] {
            let mut written = Vec::new();
            set(&mut written, 0x0102, blocked).unwrap();
            assert_eq!(
                written,
                [2, 1, 0, 0, BLUETOOTH, CHANGE, u8::from(blocked), 0]
            );
            assert_eq!(blocks(written.try_into().unwrap(), 0x0102), blocked);
        }
    }
}
