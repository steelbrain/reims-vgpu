//! The radio while a guest has it, or while a card is tried: the two interfaces beside the host's
//! connection, and the nodes the card knows for them.

use std::io;

use reims_vgpu_awdl::Address;

use crate::card::{Card, Interface, STATION, keeps};
use crate::flights::Flights;
use crate::gate::Share;
use crate::kernel::Wifi;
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
    /// The frames the card has.
    pub flights: Flights,
    /// The guest's share of the air.
    pub share: Share,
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
            flights: Flights::default(),
            share: Share::default(),
            stamp: Stamp::default(),
            since: now,
            looked: now,
            away: None,
        })
    }

    /// Has the card know the node at `to`, the one not used for the longest making room.
    ///
    /// # Errors
    /// The kernel's.
    pub fn know(&mut self, to: Address, now: u64) -> io::Result<()> {
        if let Some(known) = self.known.iter_mut().find(|k| k.address == to) {
            known.used = now;
            return Ok(());
        }
        if self.known.len() >= MOST_KNOWN
            && let Some(n) =
                (0..self.known.len()).min_by_key(|n| self.known.get(*n).map(|k| k.used))
        {
            let oldest = self.known.swap_remove(n);
            self.wifi.forget(self.owner, oldest.address)?;
        }
        let free = (1..).find(|place| self.known.iter().all(|k| k.place != *place));
        let place = free.unwrap_or(1);
        self.wifi.know(self.owner, to, place)?;
        self.known.push(Known {
            address: to,
            place,
            used: now,
        });
        Ok(())
    }

    /// Whether both interfaces are there and the group owner is on its channel, which the host's
    /// connection leaves it.
    ///
    /// # Errors
    /// What is not so, in words.
    pub fn stands(&mut self, now: u64) -> Result<(), &'static str> {
        let Ok(there) = self.wifi.interfaces() else {
            return Err("the kernel doesn't say how its Wi-Fi is");
        };
        let is = |index: u32| there.iter().find(|i| i.index == Some(index));
        if is(self.listener).is_none() || is(self.owner).is_none_or(|i| !i.on.contains(&self.mhz)) {
            return Err("the card stopped it");
        }
        if !keeps(&self.card, &there, self.mhz) {
            return Err("the host's own connection needs its channel");
        }
        if connected(&self.card, &there) {
            (self.connected, self.away) = (true, None);
        } else if self.connected && now.saturating_sub(*self.away.get_or_insert(now)) >= AWAY {
            return Err("the host's own connection is gone");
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

/// Whether the host has a connection on `card`.
pub fn connected(card: &Card, there: &[Interface]) -> bool {
    (there.iter()).any(|i| i.card == card.number && i.kind == STATION && !i.on.is_empty())
}
