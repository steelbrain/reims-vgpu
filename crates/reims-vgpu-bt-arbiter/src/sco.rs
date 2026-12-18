//! R's synchronous links (SCO and eSCO), whose audio runs over R's USB isochronous interface at
//! an alternate setting sized for them. Where the kernel's own stack drives R, btusb takes the
//! setting as the kernel tells it of each synchronous link (drivers/bluetooth/btusb.c:2289-2300
//! and 2404-2465); under the user channel the arbiter holds R by, the kernel sees none of R's
//! links, so the arbiter asks R's driver for the setting itself, by HCI Drv's Switch Altsetting
//! (btusb.c:4029-4045; [`crate::drv`]):
//! - a link counts from R's Synchronous Connection Complete, or its Connection Complete of a
//!   SCO link, and goes at its Disconnection Complete;
//! - the setting is btusb's for the links' count and the air mode of the latest link of the two
//!   the kernel tells btusb of: CVSD and transparent from Synchronous Connection Complete
//!   (net/bluetooth/hci_event.c:5086-5098), and CVSD from a SCO link's Connection Complete
//!   where R's voice setting's air coding is CVSD (hci_event.c:3251-3257) ([`Sco::wanted`]),
//!   with CVSD's 16-bit settings where any link has 16-bit samples;
//! - where one of two links ends, the setting is the one left's. btusb takes 0 then, as the air
//!   mode it keeps is the end's notice (btusb.c:2295-2297), and the call left loses its audio;
//! - btusb's setting 3 for transparent, which it takes only on adapters it marks by their USB
//!   ids (BTUSB_USE_ALT3_FOR_WBS, btusb.c:2446-2449), is never taken: such an adapter without
//!   setting 6 gets 1.
//!
//! Each link's sample size is its own, as both stacks' links run on R at once with their own
//! voice settings: the one its setup or accept named (its Voice_Setting, or an enhanced one's
//! 16-bit coded input), and R's voice setting for a link none named, such as a SCO link the
//! host accepted with Accept Connection Request. R's voice setting is the last R told or took:
//! its answer to a Read Voice Setting (the init's or a stack's), or a Write Voice Setting it
//! took. Before any it is 0, as the kernel's is before its read.
//!
//! The links table holds at most one entry for each valid handle
//! ([`crate::owners::MAX_OWNED`]), with the stack whose link it is: a link past it is counted,
//! and left out of the setting. A link its stack's Reset ended is kept, forgotten, until its
//! Disconnection Complete: R's events and data for it go to neither stack.

use crate::arbiter::Stack;
use crate::bounded::{Full, Table};
use crate::drv::WIDEBAND;
use crate::hci::u16_at;

/// Read Voice Setting.
pub const READ_VOICE_SETTING: u16 = 0x0c25;
/// Write Voice Setting.
pub const WRITE_VOICE_SETTING: u16 = 0x0c26;
/// The voice setting's Input Sample Size bit, set for 16-bit samples (btusb.c:2424).
pub const SIXTEEN_BIT: u16 = 0x0020;
/// The voice setting's Air Coding Format bits, 0 for CVSD (include/net/bluetooth/hci_core.h:
/// 2507-2508).
const AIR_CODING: u16 = 0x0003;
/// btusb's settings for CVSD with 16-bit samples: for one link, two, and three or more
/// (btusb.c:2425-2430).
const SIXTEEN_BIT_SETTINGS: [u8; 3] = [2, 4, 5];
/// The most of R's synchronous connection requests kept, and of the accepts waiting for their
/// links.
const PENDING_MOST: usize = 4;

/// A link's air mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Air {
    /// CVSD (0x02).
    Cvsd,
    /// Transparent data (0x03), wideband speech's.
    Transparent,
    /// One the kernel tells btusb nothing of (u-law, A-law).
    Other,
}

impl Air {
    /// The air mode Synchronous Connection Complete names `mode` (volume 4, part E, 7.7.35).
    pub fn of(mode: u8) -> Air {
        match mode {
            0x02 => Air::Cvsd,
            0x03 => Air::Transparent,
            _ => Air::Other,
        }
    }
}

/// A link: whose it is, its air mode and sample size, the order it came in, and, where its
/// stack's Reset ended it, whether its Disconnect went to R.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link {
    stack: Stack,
    air: Air,
    sixteen: bool,
    order: u32,
    forgotten: Option<bool>,
}

/// R's synchronous links, R's voice setting, the setting last asked of R's driver, and what
/// makes the next links: R's requests and the stacks' setups and accepts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sco {
    links: Table<u16, Link>,
    next: u32,
    voice: u16,
    asked: u8,
    /// R's synchronous connection requests waiting for their links, by peer, with the stack
    /// each went to, at most [`PENDING_MOST`].
    offers: Vec<([u8; 6], Stack)>,
    /// The accepts toward peers waiting for their links, with 16-bit samples where true, at
    /// most [`PENDING_MOST`].
    accepts: Vec<([u8; 6], bool)>,
    /// The host's setup waiting for its link, with 16-bit samples where true.
    host_setup: Option<bool>,
    /// The guest's.
    guest_setup: Option<bool>,
}

impl Sco {
    /// No links, room for `capacity` ([`crate::owners::MAX_OWNED`] in use; a test fills a
    /// smaller one), R's voice setting 0, and setting 0 taken as R's until one is asked.
    pub fn new(capacity: usize) -> Sco {
        Sco {
            links: Table::new(capacity),
            next: 0,
            voice: 0,
            asked: 0,
            offers: Vec::new(),
            accepts: Vec::new(),
            host_setup: None,
            guest_setup: None,
        }
    }

    /// `stack`'s setup waiting for its link.
    fn setup_mut(&mut self, stack: Stack) -> &mut Option<bool> {
        match stack {
            Stack::Host => &mut self.host_setup,
            Stack::Guest => &mut self.guest_setup,
        }
    }

    /// R's synchronous connection request from `peer` went to `stack`: false where the requests
    /// kept are full, and it is not kept.
    pub fn offered(&mut self, peer: [u8; 6], stack: Stack) -> bool {
        self.offers.retain(|(p, _)| *p != peer);
        if self.offers.len() >= PENDING_MOST {
            return false;
        }
        self.offers.push((peer, stack));
        true
    }

    /// The stack R's synchronous connection request from `peer` went to, while it waits.
    pub fn offer_to(&self, peer: [u8; 6]) -> Option<Stack> {
        self.offers
            .iter()
            .find(|(p, _)| *p == peer)
            .map(|&(_, stack)| stack)
    }

    /// `stack` set up a link, with 16-bit samples where `sixteen`: a stack sets up one at a
    /// time, and its last setup is the one its next link takes.
    pub fn setting_up(&mut self, stack: Stack, sixteen: bool) {
        *self.setup_mut(stack) = Some(sixteen);
    }

    /// A stack accepted R's request from `peer`, with 16-bit samples where `sixteen`: false
    /// where the accepts kept are full, and it is not kept.
    pub fn accepting(&mut self, peer: [u8; 6], sixteen: bool) -> bool {
        self.accepts.retain(|(p, _)| *p != peer);
        if self.accepts.len() >= PENDING_MOST {
            return false;
        }
        self.accepts.push((peer, sixteen));
        true
    }

    /// R's Synchronous Connection Complete toward `peer`, `stack`'s: R's request from the peer
    /// ends, and the accept toward it, else the stack's setup; with 16-bit samples where the
    /// one that ended named them, None where none did.
    pub fn completed(&mut self, peer: [u8; 6], stack: Stack) -> Option<bool> {
        self.offers.retain(|(p, _)| *p != peer);
        if let Some(i) = self.accepts.iter().position(|(p, _)| *p == peer) {
            return Some(self.accepts.swap_remove(i).1);
        }
        self.setup_mut(stack).take()
    }

    /// `stack` reset: R's requests that went to it and its setup end.
    pub fn reset(&mut self, stack: Stack) {
        self.offers.retain(|&(_, s)| s != stack);
        *self.setup_mut(stack) = None;
    }

    /// R's voice setting.
    pub fn voice(&self) -> u16 {
        self.voice
    }

    /// R took `opcode` with `params`, answering `returns` after its status: R's voice setting,
    /// where that was Read Voice Setting or Write Voice Setting.
    pub fn answered(&mut self, opcode: u16, params: &[u8], returns: &[u8]) {
        match opcode {
            READ_VOICE_SETTING => self.voice = u16_at(returns, 0),
            WRITE_VOICE_SETTING => self.voice = u16_at(params, 0),
            _ => {}
        }
    }

    /// The air mode of a SCO link R's Connection Complete makes: CVSD where R's voice setting's
    /// air coding is.
    pub fn legacy_air(&self) -> Air {
        if self.voice & AIR_CODING == 0 {
            Air::Cvsd
        } else {
            Air::Other
        }
    }

    /// R made the host's link on `handle` with `air`, whose setup named no sample size: R's
    /// voice setting's ([`Sco::opened_as`]).
    pub fn opened(&mut self, handle: u16, air: Air) -> Result<(), Full> {
        let sixteen = self.voice & SIXTEEN_BIT != 0;
        self.opened_as(handle, air, sixteen, Stack::Host)
    }

    /// R made `stack`'s link on `handle` with `air`, with 16-bit samples where `sixteen`; a link
    /// it held on the handle is gone.
    pub fn opened_as(
        &mut self,
        handle: u16,
        air: Air,
        sixteen: bool,
        stack: Stack,
    ) -> Result<(), Full> {
        let link = Link {
            stack,
            air,
            sixteen,
            order: self.next,
            forgotten: None,
        };
        self.links.insert(handle, link)?;
        self.next = self.next.saturating_add(1);
        Ok(())
    }

    /// The handles of `stack`'s links that its Reset has not ended.
    pub fn of(&self, stack: Stack) -> Vec<u16> {
        self.links
            .iter()
            .filter(|(_, l)| l.stack == stack && l.forgotten.is_none())
            .map(|(h, _)| *h)
            .collect()
    }

    /// Whether `handle` is one of R's synchronous links.
    pub fn contains(&self, handle: u16) -> bool {
        self.links.contains_key(&handle)
    }

    /// `handle`'s link ended: true where it was one of R's synchronous links.
    pub fn closed(&mut self, handle: u16) -> bool {
        self.links.remove(&handle).is_some()
    }

    /// `stack`'s Reset ended its links: each is forgotten, to be disconnected.
    pub fn forget_all(&mut self, stack: Stack) {
        for (_, l) in self.links.iter_mut() {
            if l.stack == stack {
                l.forgotten = l.forgotten.or(Some(false));
            }
        }
    }

    /// `handle`'s link, which R made as the host reset, is forgotten, to be disconnected.
    pub fn forget(&mut self, handle: u16) {
        if let Some(l) = self.links.get_mut(&handle) {
            l.forgotten = l.forgotten.or(Some(false));
        }
    }

    /// Whether `handle`'s link was forgotten.
    pub fn forgotten(&self, handle: u16) -> bool {
        self.links
            .get(&handle)
            .is_some_and(|l| l.forgotten.is_some())
    }

    /// A forgotten link of `stack`'s whose Disconnect has not gone to R, marked as gone.
    pub fn to_disconnect(&mut self, stack: Stack) -> Option<u16> {
        let mut links = self.links.iter_mut();
        let (handle, link) = links.find(|(_, l)| l.stack == stack && l.forgotten == Some(false))?;
        link.forgotten = Some(true);
        Some(*handle)
    }

    /// The setting btusb takes for R's links where R has the settings `alts`, bit n for setting
    /// n (btusb.c:2423-2452), by the latest link of an air mode it is told of: for CVSD, the
    /// links' count, or where any link has 16-bit samples 2, 4 or 5 for one, two, or three links
    /// or more; for transparent, 6 where R has it, else 1; with no such link, 0.
    pub fn wanted(&self, alts: u8) -> u8 {
        let n = self.links.len();
        let told = self.links.iter().filter(|(_, l)| l.air != Air::Other);
        let latest = told.max_by_key(|(_, l)| l.order);
        let Some((_, link)) = latest else {
            return 0;
        };
        let sixteen = self.links.iter().any(|(_, l)| l.sixteen);
        match link.air {
            Air::Cvsd if sixteen => {
                let at = n.min(SIXTEEN_BIT_SETTINGS.len()).saturating_sub(1);
                SIXTEEN_BIT_SETTINGS.get(at).copied().unwrap_or(0)
            }
            Air::Cvsd => u8::try_from(n).unwrap_or(u8::MAX),
            Air::Transparent if alts & WIDEBAND != 0 => 6,
            Air::Transparent => 1,
            Air::Other => 0,
        }
    }

    /// The setting to ask R's driver for, where the one R's links want ([`Sco::wanted`]) is not
    /// the one last asked: Ok where R has it (`alts`, bit n for setting n; 0 always), which is
    /// then the one asked, and Err where R does not. None where it is the one last asked.
    pub fn switch(&mut self, alts: u8) -> Option<Result<u8, u8>> {
        let alt = self.wanted(alts);
        if alt == self.asked {
            return None;
        }
        let bit = 1u8.checked_shl(u32::from(alt)).unwrap_or(0);
        if alt != 0 && alts & bit == 0 {
            return Some(Err(alt));
        }
        self.asked = alt;
        Some(Ok(alt))
    }

    /// How many links it holds.
    pub fn len(&self) -> usize {
        self.links.len()
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }
}

#[cfg(test)]
mod tests;
