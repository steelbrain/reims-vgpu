//! The radio while a guest has it, or while a card is tried: the two interfaces beside the host's
//! connection, and the nodes the card knows for them.

use std::io;

use reims_vgpu_awdl::Address;

use crate::card::{Card, Interface, STATION, keeps};
use crate::flights::Flights;
use crate::kernel::Wifi;
use crate::near::Near;
use crate::pace::Pace;
use crate::packet::Packets;
use crate::stamp::Stamp;

/// The most nodes the card knows for the guest at once, the most a guest's end keeps.
const MOST_KNOWN: usize = 16;
/// How long the host's connection may be away, in microseconds, before the card is asked whether
/// it still works. One that moves to another access point is back before.
const AWAY: u64 = 5_000_000;

/// How soon after the interfaces were made, in microseconds, a connection that goes away went
/// because of them.
const EARLY: u64 = 20_000_000;

/// A node the card knows for the guest.
struct Known {
    address: Address,
    place: u16,
    used: u64,
}

/// Why a radio doesn't stand any more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fell {
    /// The kernel doesn't say how its Wi-Fi is.
    Unknown,
    /// The card, or someone, stopped it.
    Stopped,
    /// The host's own connection needs its channel.
    Channel,
    /// The host's own connection is gone.
    Connection,
}

impl std::fmt::Display for Fell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Fell::Unknown => "the kernel doesn't say how its Wi-Fi is",
            Fell::Stopped => "the card stopped it",
            Fell::Channel => "the host's own connection needs its channel",
            Fell::Connection => "the host's own connection is gone",
        })
    }
}

/// A place for the link on a card, as its connection is now.
pub struct Place {
    /// The socket that the interfaces will belong to.
    pub wifi: Wifi,
    /// The card.
    pub card: Card,
    /// What it has.
    pub there: Vec<Interface>,
    /// The channel's number.
    pub channel: u8,
    /// Its frequency.
    pub mhz: u32,
}

/// The radio. The two interfaces go with `wifi`, which made them.
pub struct Radio {
    wifi: Wifi,
    card: Card,
    mhz: u32,
    owner: u32,
    listener: u32,
    /// The guest's address, which both have.
    pub address: Address,
    known: Vec<Known>,
    /// The nodes heard of late.
    pub near: Near,
    /// The frames the card has.
    pub flights: Flights,
    /// When its frames go.
    pub pace: Pace,
    /// The card's clock against the service's.
    pub stamp: Stamp,
    /// When it was made.
    since: u64,
    /// When it was last looked after.
    pub looked: u64,
    /// Whether the host had a connection on the card.
    connected: bool,
    /// Since when that is gone.
    away: Option<u64>,
}

impl Radio {
    /// Makes the two interfaces at `address` in the place given.
    ///
    /// # Errors
    /// The kernel's. Nothing is left then.
    pub fn make(place: Place, address: Address, packets: &Packets, now: u64) -> io::Result<Radio> {
        let Place {
            mut wifi,
            card,
            there,
            channel,
            mhz,
        } = place;
        // On an error `wifi` goes, and what it made with it.
        let owner = wifi.group_owner(card.number, address, channel, mhz)?;
        let listener = wifi.listener(card.number, address)?;
        packets.bind(listener)?;
        Ok(Radio {
            connected: connected(&card, &there),
            wifi,
            card,
            mhz,
            owner,
            listener,
            address,
            known: Vec::new(),
            near: Near::default(),
            flights: Flights::default(),
            pace: Pace::default(),
            stamp: Stamp::default(),
            since: now,
            looked: now,
            away: None,
        })
    }

    /// How long the card has sent so far, in milliseconds, where its driver says so.
    pub fn sent_for(&mut self) -> Option<u64> {
        self.wifi.sent_for(self.owner)
    }

    /// Has the card know the node at `to`, the one not used for the longest making room where the
    /// guest or the card has no more.
    ///
    /// # Errors
    /// The kernel's.
    pub fn know(&mut self, to: Address, now: u64) -> io::Result<()> {
        if let Some(known) = self.known.iter_mut().find(|k| k.address == to) {
            known.used = now;
            return Ok(());
        }
        if self.known.len() >= MOST_KNOWN {
            self.forget_one()?;
        }
        let mut place = self.free();
        // Each driver has its own error for a card that knows as many as it can.
        if let Err(e) = self.wifi.know(self.owner, to, place) {
            if !self.forget_one()? {
                return Err(e);
            }
            place = self.free();
            self.wifi.know(self.owner, to, place)?;
        }
        self.known.push(Known {
            address: to,
            place,
            used: now,
        });
        Ok(())
    }

    /// The first number no node has.
    fn free(&self) -> u16 {
        let free = (1..).find(|place| self.known.iter().all(|k| k.place != *place));
        free.unwrap_or(1)
    }

    /// Has the card forget the node not used for the longest, and says whether there was one.
    fn forget_one(&mut self) -> io::Result<bool> {
        let nodes = self.known.iter().enumerate();
        let Some((n, _)) = nodes.min_by_key(|(_, k)| k.used) else {
            return Ok(false);
        };
        let oldest = self.known.swap_remove(n);
        self.wifi.forget(self.owner, oldest.address)?;
        Ok(true)
    }

    /// Whether both interfaces are there and the group owner is on its channel, which the host's
    /// connection leaves it.
    ///
    /// # Errors
    /// What is not so.
    pub fn stands(&mut self, now: u64) -> Result<(), Fell> {
        let Ok(there) = self.wifi.interfaces() else {
            return Err(Fell::Unknown);
        };
        let is = |index: u32| there.iter().find(|i| i.index == Some(index));
        if is(self.listener).is_none() || is(self.owner).is_none_or(|i| !i.on.contains(&self.mhz)) {
            return Err(Fell::Stopped);
        }
        if !keeps(&self.card, &there, self.mhz) {
            return Err(Fell::Channel);
        }
        if connected(&self.card, &there) {
            (self.connected, self.away) = (true, None);
        } else if self.connected && now.saturating_sub(*self.away.get_or_insert(now)) >= AWAY {
            return Err(Fell::Connection);
        }
        Ok(())
    }

    /// Whether the host's connection went away because of the interfaces, None where none went and
    /// it is too soon to say.
    pub fn cost_the_connection(&self, now: u64) -> Option<bool> {
        match self.away {
            Some(away) => Some(away.saturating_sub(self.since) < EARLY),
            None => (now.saturating_sub(self.since) >= EARLY).then_some(false),
        }
    }

    /// Deletes both interfaces, the listener first. The kernel does so too as `wifi` goes.
    pub fn end(mut self) {
        for index in [self.listener, self.owner] {
            if let Err(e) = self.wifi.delete(index)
                && e.raw_os_error() != Some(libc::ENODEV)
            {
                log::warn!("an interface is left to the kernel to delete: {e}");
            }
        }
    }
}

/// An address of no device's.
///
/// # Errors
/// The kernel's.
pub fn random() -> io::Result<Address> {
    let mut b = [0_u8; 6];
    // SAFETY: the buffer is live and of the length given.
    let got = unsafe { libc::getrandom(b.as_mut_ptr().cast(), b.len(), 0) };
    if usize::try_from(got) != Ok(b.len()) {
        return Err(io::Error::last_os_error());
    }
    let [first, ..] = &mut b;
    *first = *first & 0xfc | 2;
    Ok(Address(b))
}

/// Whether the host has a connection on `card`.
pub fn connected(card: &Card, there: &[Interface]) -> bool {
    (there.iter()).any(|i| i.card == card.number && i.kind == STATION && !i.on.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_made_up_address_is_one_a_guest_may_have() {
        let (a, b) = (random().unwrap(), random().unwrap());
        assert_ne!(a, b);
        assert!(crate::gate::is_guests(a, &[]) && crate::gate::is_guests(b, &[]));
    }
}
