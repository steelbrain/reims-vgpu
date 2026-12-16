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
//!   where R's voice setting's air coding is CVSD (hci_event.c:3251-3257) ([`Sco::wanted`]);
//! - where one of two links ends, the setting is the one left's. btusb takes 0 then, as the air
//!   mode it keeps is the end's notice (btusb.c:2295-2297), and the call left loses its audio;
//! - btusb's setting 3 for transparent, which it takes only on adapters it marks by their USB
//!   ids (BTUSB_USE_ALT3_FOR_WBS, btusb.c:2446-2449), is never taken: such an adapter without
//!   setting 6 gets 1.
//!
//! R's voice setting, whose sample size picks among CVSD's settings, is the last R told or
//! took: its answer to a Read Voice Setting (the init's or a stack's), or a Write Voice Setting
//! it took. Before any it is 0, as the kernel's is before its read.
//!
//! The links table holds at most one entry for each valid handle
//! ([`crate::owners::MAX_OWNED`]): a link past it is counted, and left out of the setting. A
//! link the host's Reset ended is kept, forgotten, until its Disconnection Complete: R's events
//! and data for it go to neither stack.

use crate::bounded::{Full, Table};
use crate::drv::WIDEBAND;
use crate::hci::u16_at;

/// Read Voice Setting.
pub const READ_VOICE_SETTING: u16 = 0x0c25;
/// Write Voice Setting.
pub const WRITE_VOICE_SETTING: u16 = 0x0c26;
/// The voice setting's Input Sample Size bit, set for 16-bit samples (btusb.c:2424).
const SIXTEEN_BIT: u16 = 0x0020;
/// The voice setting's Air Coding Format bits, 0 for CVSD (include/net/bluetooth/hci_core.h:
/// 2507-2508).
const AIR_CODING: u16 = 0x0003;
/// btusb's settings for CVSD with 16-bit samples: for one link, two, and three or more
/// (btusb.c:2425-2430).
const SIXTEEN_BIT_SETTINGS: [u8; 3] = [2, 4, 5];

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

/// A link: its air mode, the order it came in, and, where the host's Reset ended it, whether
/// its Disconnect went to R.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link {
    air: Air,
    order: u32,
    forgotten: Option<bool>,
}

/// R's synchronous links, R's voice setting, and the setting last asked of R's driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sco {
    links: Table<u16, Link>,
    next: u32,
    voice: u16,
    asked: u8,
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
        }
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

    /// R made a link on `handle` with `air`; a link it held on the handle is gone.
    pub fn opened(&mut self, handle: u16, air: Air) -> Result<(), Full> {
        let link = Link {
            air,
            order: self.next,
            forgotten: None,
        };
        self.links.insert(handle, link)?;
        self.next = self.next.saturating_add(1);
        Ok(())
    }

    /// `handle`'s link ended: true where it was one of R's synchronous links.
    pub fn closed(&mut self, handle: u16) -> bool {
        self.links.remove(&handle).is_some()
    }

    /// The host's Reset ended its links: each is forgotten, to be disconnected.
    pub fn forget_all(&mut self) {
        for (_, l) in self.links.iter_mut() {
            l.forgotten = l.forgotten.or(Some(false));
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

    /// A forgotten link whose Disconnect has not gone to R, marked as gone.
    pub fn to_disconnect(&mut self) -> Option<u16> {
        let mut links = self.links.iter_mut();
        let (handle, link) = links.find(|(_, l)| l.forgotten == Some(false))?;
        link.forgotten = Some(true);
        Some(*handle)
    }

    /// The setting btusb takes for R's links where R has the settings `alts`, bit n for setting
    /// n (btusb.c:2423-2452), by the latest link of an air mode it is told of: for CVSD, the
    /// links' count, or with 16-bit samples 2, 4 or 5 for one, two, or three links or more; for
    /// transparent, 6 where R has it, else 1; with no such link, 0.
    pub fn wanted(&self, alts: u8) -> u8 {
        let n = self.links.len();
        let told = self.links.iter().filter(|(_, l)| l.air != Air::Other);
        let latest = told.max_by_key(|(_, l)| l.order);
        let Some((_, link)) = latest else {
            return 0;
        };
        match link.air {
            Air::Cvsd if self.voice & SIXTEEN_BIT != 0 => {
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
