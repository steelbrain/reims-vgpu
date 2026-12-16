//! The arbiter's part in R's synchronous links ([`crate::sco`]): it follows them from R's
//! events, asks R's driver for the USB alternate setting they want as they come and go, and
//! carries their SCO data, which is the host's alone.

use reims_vgpu_wireless::bluetooth::h4;

use super::{Arbiter, End, GUEST_SYNC_DATA, Stack};
use crate::drv::{self, SWITCH_ALTSETTING};
use crate::hci::{self, Command, Event};
use crate::sco::Air;

/// The kind counted for each setting R's synchronous links want that R's driver did not tell
/// R has: not asked.
pub(super) const NO_SETTING: &str =
    "an alternate setting R lacks, for its synchronous links: not asked";

/// The kind counted for each of R's synchronous links past the links table ([`crate::sco`]),
/// left out of the setting.
pub(super) const SCO_FULL: &str = "a synchronous link of R's past the links table, not kept";

/// The kind counted for each of the host's SCO packets on a link its Reset ended, dropped.
pub(super) const SCO_ENDED: &str = "SCO data from H on a link its Reset ended, dropped";

/// Synchronous Connection Complete's air mode, after the status, the handle, the peer's
/// address, the link type, two intervals and two lengths (volume 4, part E, 7.7.35).
const AIR_MODE_AT: usize = 16;

/// Whether the guest may send `opcode`, one of BR/EDR's synchronous link commands
/// ([`crate::classify`]): none.
pub(super) fn guest_may(_opcode: u16) -> bool {
    false
}

impl Arbiter {
    /// SCO data from `stack`, its packet `bytes` (its kind byte left out): the host's goes to
    /// R, but on a link its Reset ended; the guest's is dropped.
    pub(super) fn stack_sco(&mut self, stack: Stack, bytes: &[u8]) {
        match stack {
            Stack::Host if self.sco.forgotten(hci::handle_at(bytes, 0)) => {
                self.counts.note(SCO_ENDED);
            }
            Stack::Host => {
                self.send(End::Real, h4::packet(hci::SCO, bytes));
            }
            Stack::Guest => self.counts.note(GUEST_SYNC_DATA),
        }
    }

    /// SCO data from R, its packet `bytes`: to the host, but on a link the host's Reset ended,
    /// which goes to neither stack.
    pub(super) fn real_sco(&mut self, bytes: &[u8]) {
        if !self.sco.forgotten(hci::handle_at(bytes, 0)) {
            self.send(End::Host, h4::packet(hci::SCO, bytes));
        }
    }

    /// R's Synchronous Connection Complete: a link where it succeeded, the host's, or neither
    /// stack's where the host resets, the link then forgotten.
    pub(super) fn sync_completed(&mut self, event: Event) {
        let p = &event.params;
        let handle = hci::handle_at(p, 1);
        if hci::u8_at(p, 0) == hci::SUCCESS {
            self.sco_opened(handle, Air::of(hci::u8_at(p, AIR_MODE_AT)));
        }
        if self.resetting(Stack::Host) {
            self.sco.forget(handle);
            return;
        }
        self.send(End::Host, event.h4());
    }

    /// R made a synchronous link on `handle` with `air`: R's driver is asked for the setting
    /// the links want.
    pub(super) fn sco_opened(&mut self, handle: u16, air: Air) {
        if self.sco.opened(handle, air).is_err() {
            return self.counts.note(SCO_FULL);
        }
        self.switch_setting();
    }

    /// Asks R's driver for the alternate setting R's synchronous links want, where it changed:
    /// where the driver is btusb and told R's settings, and R has the setting.
    pub(super) fn switch_setting(&mut self) {
        let Some(alts) = self.driver.alts().filter(|&set| set != 0) else {
            return;
        };
        match self.sco.switch(alts) {
            Some(Ok(alt)) => {
                self.send(End::Real, drv::command(SWITCH_ALTSETTING, &[alt]));
            }
            Some(Err(_)) => self.counts.note(NO_SETTING),
            None => {}
        }
    }

    /// An event of R's that the arbiter routes no other way, offered to the module: true where
    /// it took it. It takes none.
    pub(super) fn sco_event(&mut self, _event: &Event) -> bool {
        false
    }

    /// Plans `stack`'s command `c` where the module answers it or makes its steps: true where
    /// it did. It does for none.
    pub(super) fn plan_sco(&mut self, _stack: Stack, _c: &Command) -> bool {
        false
    }
}

#[cfg(test)]
mod tests;
