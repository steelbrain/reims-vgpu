//! The arbiter's part in R's synchronous links ([`crate::sco`]): each is the stack's whose ACL
//! link to the peer it rides on, and the arbiter follows them from R's events, asks R's driver
//! for the USB alternate setting they want as they come and go, and carries their SCO data
//! between R and that stack alone:
//! - A stack's Setup Synchronous Connection and its Enhanced form name an ACL link of its own
//!   ([`super::classic`] refuses one on a link of the other's). R's Connection Request of a SCO
//!   or eSCO link goes to the stack whose ACL link to the peer it is, the host where none is,
//!   and that stack's Accept or Reject Synchronous Connection Request answers it.
//! - R's voice setting is the host's ([`super::bredr_state`]), so the guest's Accept Connection
//!   Request of such a request goes to R as Accept Synchronous Connection Request carrying the
//!   guest's own voice setting, with every packet type allowed, and its Reject Connection
//!   Request as Reject Synchronous Connection Request; each is answered here with Command
//!   Status of success, and R's refusal of it is counted, R then ending the request at its
//!   accept timeout. The host's go to R as they are.
//! - R's Synchronous Connection Complete gives the link's handle to that stack, and goes to it.
//!   Each link's sample size is the one its setup or accept named, where one did: a stack's
//!   setups are taken one at a time, as the Linux host stack sends them (inferred).
//! - The guest's Enhanced setup or accept with an audio data path other than HCI is refused
//!   with Invalid HCI Command Parameters: the VM has no PCM bus.
//! - R's erroneous data reporting is the host's: in R's SCO packets to the guest, the packet
//!   status bits are cleared unless the guest turned its own reporting on, as R's off leaves
//!   them clear.
//! - The guest has synchronous links only where it has a share of R's SCO buffers
//!   ([`crate::claims`]): without one, its setups and accepts are refused with Command
//!   Disallowed, counted.

use reims_vgpu_wireless::bluetooth::h4;

use super::{Arbiter, End, Stack, Step, Then};
use crate::drv::{self, SWITCH_ALTSETTING};
use crate::hci::{self, Command, Event, u8_at, u16_at};
use crate::sco::{Air, SIXTEEN_BIT};

/// Accept Connection Request.
const ACCEPT_CONNECTION: u16 = 0x0409;
/// Reject Connection Request.
const REJECT_CONNECTION: u16 = 0x040a;
/// Setup Synchronous Connection.
const SETUP_SYNC: u16 = 0x0428;
/// Accept Synchronous Connection Request.
const ACCEPT_SYNC: u16 = 0x0429;
/// Reject Synchronous Connection Request.
const REJECT_SYNC: u16 = 0x042a;
/// Enhanced Setup Synchronous Connection.
const ENHANCED_SETUP: u16 = 0x043d;
/// Enhanced Accept Synchronous Connection Request.
const ENHANCED_ACCEPT: u16 = 0x043e;

/// Connection Request's link type of an ACL link (volume 4, part E, 7.7.4).
const ACL_LINK: u8 = 0x01;
/// Where Setup Synchronous Connection carries its Voice_Setting: after the handle, the two
/// bandwidths and the latency (7.1.26).
const SETUP_VOICE_AT: usize = 12;
/// Where Accept Synchronous Connection Request carries its Voice_Setting: after the address,
/// the two bandwidths and the latency (7.1.27).
const ACCEPT_VOICE_AT: usize = 16;
/// Where Enhanced Setup Synchronous Connection carries its Input_Coded_Data_Size: after the
/// handle, the two bandwidths, the two coding formats, the two codec frame sizes, the two
/// local bandwidths and the two local coding formats (7.1.45).
const CODED_SIZE_AT: usize = 42;
/// Where it carries its Input_Data_Path and Output_Data_Path, after the coded data sizes, the
/// PCM data formats and the PCM sample payload positions.
const PATHS_AT: usize = 50;
/// How much further on Enhanced Accept Synchronous Connection Request carries the same fields:
/// it names the peer's address where the setup names a handle (7.1.46).
const ACCEPT_SHIFT: usize = 4;
/// The HCI audio data path (7.1.45).
const HCI_PATH: u8 = 0x00;
/// An Enhanced setup's coded input size, in bits, of 16-bit samples.
const SIXTEEN_BITS: u16 = 16;
/// The packet status bits of a SCO packet's handle field (5.4.3), in its second octet.
const STATUS_BITS: u8 = 0x30;

/// The kind counted for each setting R's synchronous links want that R's driver did not tell
/// R has: not asked.
pub(super) const NO_SETTING: &str =
    "an alternate setting R lacks, for its synchronous links: not asked";

/// The kind counted for each of R's synchronous links past the links table ([`crate::sco`]),
/// left out of the setting.
pub(super) const SCO_FULL: &str = "a synchronous link of R's past the links table, not kept";

/// The kind counted for each of a stack's SCO packets on a link its Reset ended, dropped.
pub(super) const SCO_ENDED: &str = "SCO data from a stack on a link its Reset ended, dropped";

/// The kind counted for each of the guest's SCO packets on no synchronous link of its own,
/// dropped.
pub(super) const GUEST_SCO_DROPPED: &str = "SCO data from G on no synchronous link of its own";

/// The kind counted for each of the host's SCO packets on a synchronous link of the guest's,
/// dropped.
pub(super) const HOST_SCO_ON_GUESTS: &str = "SCO data from H on a synchronous link of G's";

/// The kind counted for each synchronous link of the guest's whose handle the owners table had
/// no room for: the guest cannot name it.
pub(super) const SCO_NOT_GIVEN: &str = "a synchronous link of G's past the owners table";

/// The kind counted for each of R's synchronous connection requests past the ones kept: its
/// completion goes by the ACL link's owner alone.
pub(super) const REQUESTS_FULL: &str = "a synchronous connection request past the ones kept";

/// The kind counted for each of the guest's setups or accepts of a synchronous link refused
/// for want of a share of R's SCO buffers.
pub(super) const NO_GUEST_SCO: &str = "a synchronous link of G's refused: no SCO share for G";

/// The kind counted for each of the guest's Enhanced setups or accepts refused for an audio
/// data path other than HCI.
pub(super) const NOT_HCI_PATH: &str = "an enhanced synchronous link of G's not over HCI, refused";

/// The kind counted for each Accept or Reject Synchronous Connection Request the arbiter sent
/// for the guest's Accept or Reject Connection Request that R refused.
pub(super) const ANSWER_REFUSED: &str = "G's answer to a synchronous request, refused by R";

/// Synchronous Connection Complete's air mode, after the status, the handle, the peer's
/// address, the link type, two intervals and two lengths (volume 4, part E, 7.7.35).
const AIR_MODE_AT: usize = 16;

/// Whether the guest may send `opcode`, one of BR/EDR's synchronous link commands
/// ([`crate::classify`]): the setups, accepts and rejects of a synchronous link.
pub(super) fn guest_may(opcode: u16) -> bool {
    matches!(
        opcode,
        SETUP_SYNC | ACCEPT_SYNC | REJECT_SYNC | ENHANCED_SETUP | ENHANCED_ACCEPT
    )
}

/// Accept Synchronous Connection Request's parameters toward `peer` with `voice`: 8000 bytes a
/// second each way, any latency and retransmission effort, and every packet type.
fn accept_sync(peer: [u8; 6], voice: u16) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(&0x0000_1f40_u32.to_le_bytes());
    p.extend_from_slice(&0x0000_1f40_u32.to_le_bytes());
    p.extend_from_slice(&0xffff_u16.to_le_bytes());
    p.extend_from_slice(&voice.to_le_bytes());
    p.push(0xff);
    p.extend_from_slice(&0x003f_u16.to_le_bytes());
    p
}

impl Arbiter {
    /// SCO data from `stack`, its packet `bytes` (its kind byte left out): to R on a link of
    /// the stack's own, the host's on any link but a forgotten one or the guest's; else
    /// dropped and counted.
    pub(super) fn stack_sco(&mut self, stack: Stack, bytes: &[u8]) {
        let handle = hci::handle_at(bytes, 0);
        let given = self.owners.given(handle);
        let kind = match stack {
            _ if self.sco.forgotten(handle) => Some(SCO_ENDED),
            Stack::Host if given == Some(Stack::Guest) => Some(HOST_SCO_ON_GUESTS),
            Stack::Guest if !self.sco.contains(handle) || given != Some(Stack::Guest) => {
                Some(GUEST_SCO_DROPPED)
            }
            _ => None,
        };
        match kind {
            Some(kind) => self.counts.note(kind),
            None => {
                self.send(End::Real, h4::packet(hci::SCO, bytes));
            }
        }
    }

    /// SCO data from R, its packet `bytes`: to the link's stack, the host for a handle given
    /// to none, but on a link a Reset ended, which goes to neither stack. The guest's has its
    /// packet status bits cleared where its erroneous data reporting is off.
    pub(super) fn real_sco(&mut self, bytes: &[u8]) {
        let Some(to) = self.to_of(hci::handle_at(bytes, 0)) else {
            return;
        };
        let mut packet = bytes.to_vec();
        if to == Stack::Guest
            && !self.bredr.erroneous_reporting(to)
            && let Some(flags) = packet.get_mut(1)
        {
            *flags &= !STATUS_BITS;
        }
        self.send(to.end(), h4::packet(hci::SCO, &packet));
    }

    /// R's Synchronous Connection Complete: the stack's whose request or ACL link it is, the
    /// host where neither is; a link where it succeeded, given to that stack, or forgotten
    /// where that stack resets, which then hears nothing of it.
    pub(super) fn sync_completed(&mut self, event: Event) {
        let p = &event.params;
        let handle = hci::handle_at(p, 1);
        let peer = hci::peer_at(p, 3);
        let stack = self
            .sco
            .offer_to(peer)
            .or_else(|| self.peer_owner(peer))
            .unwrap_or(Stack::Host);
        let named = self.sco.completed(peer, stack);
        if u8_at(p, 0) == hci::SUCCESS {
            if stack == Stack::Guest && self.owners.give(handle, stack).is_err() {
                self.counts.note(SCO_NOT_GIVEN);
            }
            let sixteen = named.unwrap_or_else(|| self.sco.voice() & SIXTEEN_BIT != 0);
            self.sync_opened(handle, Air::of(u8_at(p, AIR_MODE_AT)), sixteen, stack);
            if self.resetting(stack) {
                self.sco.forget(handle);
            } else if stack == Stack::Guest && self.bredr.asleep {
                self.sleep_end(handle);
            }
        }
        if !self.resetting(stack) {
            self.send(stack.end(), event.h4());
        }
    }

    /// R made the host's synchronous link on `handle` with `air`, its sample size R's voice
    /// setting's: R's driver is asked for the setting the links want.
    pub(super) fn sco_opened(&mut self, handle: u16, air: Air) {
        let sixteen = self.sco.voice() & SIXTEEN_BIT != 0;
        self.sync_opened(handle, air, sixteen, Stack::Host);
    }

    /// R made `stack`'s synchronous link on `handle` with `air`, with 16-bit samples where
    /// `sixteen`: R's driver is asked for the setting the links want.
    fn sync_opened(&mut self, handle: u16, air: Air, sixteen: bool, stack: Stack) {
        if self.sco.opened_as(handle, air, sixteen, stack).is_err() {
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
    /// it took it. R's Connection Request of a SCO or eSCO link goes to the stack whose ACL
    /// link to the peer it is, the host where none is, and to neither where that stack's Reset
    /// ended its link.
    pub(super) fn sco_event(&mut self, event: &Event) -> bool {
        let p = &event.params;
        if event.code != hci::CONNECTION_REQUEST || u8_at(p, 9) == ACL_LINK {
            return false;
        }
        let peer = hci::peer_at(p, 0);
        let Some(to) = self.peer_event_to(peer) else {
            return true;
        };
        if !self.sco.offered(peer, to) {
            self.counts.note(REQUESTS_FULL);
        }
        self.send(to.end(), event.h4());
        true
    }

    /// Plans `stack`'s command `c` where the module answers it or makes its steps: true where
    /// it did. It answers the guest's Accept and Reject Connection Request of a synchronous
    /// request, and refuses the guest's setups and accepts it may not make; it notes each
    /// setup's and accept's sample size, which then goes to R as it is.
    pub(super) fn plan_sco(&mut self, stack: Stack, c: &Command) -> bool {
        let op = c.opcode;
        let p = &c.params;
        let (at, sixteen) = match op {
            ACCEPT_CONNECTION | REJECT_CONNECTION => return self.sco_answered(stack, c),
            SETUP_SYNC => (None, u16_at(p, SETUP_VOICE_AT) & SIXTEEN_BIT != 0),
            ACCEPT_SYNC => (Some(0), u16_at(p, ACCEPT_VOICE_AT) & SIXTEEN_BIT != 0),
            ENHANCED_SETUP => (None, u16_at(p, CODED_SIZE_AT) == SIXTEEN_BITS),
            ENHANCED_ACCEPT => {
                let size = u16_at(p, CODED_SIZE_AT.saturating_add(ACCEPT_SHIFT));
                (Some(ACCEPT_SHIFT), size == SIXTEEN_BITS)
            }
            _ => return false,
        };
        if stack == Stack::Guest {
            if !self.guest_has_sco() {
                self.refuse(stack, op, hci::COMMAND_DISALLOWED, NO_GUEST_SCO);
                return true;
            }
            let enhanced = matches!(op, ENHANCED_SETUP | ENHANCED_ACCEPT);
            let paths = PATHS_AT.saturating_add(at.unwrap_or(0));
            let not_hci =
                u8_at(p, paths) != HCI_PATH || u8_at(p, paths.saturating_add(1)) != HCI_PATH;
            if enhanced && not_hci {
                self.refuse(stack, op, hci::INVALID_PARAMETERS, NOT_HCI_PATH);
                return true;
            }
        }
        match at {
            Some(_) => {
                if !self.sco.accepting(hci::peer_at(p, 0), sixteen) {
                    self.counts.note(REQUESTS_FULL);
                }
            }
            None => self.sco.setting_up(stack, sixteen),
        }
        false
    }

    /// Whether the guest has a share of R's SCO buffers ([`crate::claims`]).
    fn guest_has_sco(&self) -> bool {
        self.claims
            .as_ref()
            .is_some_and(|claims| claims.guest_sco())
    }

    /// `stack`'s Accept or Reject Connection Request `c`: where R's synchronous request from
    /// its peer went to the guest, it goes to R as the synchronous form, answered here; else
    /// it is left to the classic links' module.
    fn sco_answered(&mut self, stack: Stack, c: &Command) -> bool {
        let peer = hci::peer_at(&c.params, 0);
        if stack != Stack::Guest || self.sco.offer_to(peer) != Some(stack) {
            return false;
        }
        let command = if c.opcode == ACCEPT_CONNECTION {
            if !self.guest_has_sco() {
                self.refuse(stack, c.opcode, hci::COMMAND_DISALLOWED, NO_GUEST_SCO);
                return true;
            }
            let voice = self.bredr.voice(stack).unwrap_or_else(|| self.sco.voice());
            if !self.sco.accepting(peer, voice & SIXTEEN_BIT != 0) {
                self.counts.note(REQUESTS_FULL);
            }
            Command {
                opcode: ACCEPT_SYNC,
                params: accept_sync(peer, voice),
            }
        } else {
            // Reject Synchronous Connection Request takes the same address and reason.
            Command {
                opcode: REJECT_SYNC,
                params: c.params.clone(),
            }
        };
        let step = Step::new(command, Then::Quiet(ANSWER_REFUSED));
        let status = if self.script(stack, vec![step]) {
            hci::SUCCESS
        } else {
            hci::COMMAND_DISALLOWED
        };
        self.reply(stack, c.opcode, status);
        true
    }
}

#[cfg(test)]
mod tests;
