//! The radio while a guest has it, or while a card is tried: the two interfaces beside the host's
//! connection, and the nodes the card knows for them.

use std::io;

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::airtime::UNKNOWN;
use reims_vgpu_awdl::frame::write_data;

use crate::busy::Busy;
use crate::card::{Card, Interface, LeftOut, STATION, carries, connections, keeps};
use crate::flights::{Flight, Flights};
use crate::gate::{self, Often};
use crate::host;
use crate::kernel::{self, Wifi};
use crate::near::Near;
use crate::owner::Owner;
use crate::pace::{Frame, Pace};
use crate::packet::Packets;
use crate::radiotap::{self, Got};
use crate::searches::{self, Search};
use crate::session;
use crate::stamp::Stamp;

/// How many frames in a row a node may leave without an acknowledgement before it counts as not
/// there, as the card sends each of them many times over.
const MISSES: u8 = 6;
/// The most frames the card has for a node at once, where their outcomes come soon, and where they
/// come late: a card may keep what it has for seconds, and goes on with it although the guest has
/// long given it up.
const MANY: usize = 8;
const FEW: usize = 2;
/// How long an outcome may take, in microseconds, before it is late. They come within a few
/// thousand from a card that sends at once.
const LATE: u64 = 100_000;
/// How often such a node gets a frame still, in microseconds.
const ASKS: u64 = 200_000;
/// How often the card is told of a new node, in microseconds, and of how many at once: each has it
/// do something, and a guest could name another with each frame.
const NEW: u64 = 50_000;
const NEW_AT_ONCE: u64 = 16;
/// How often a node that asks for block acknowledgement is answered, in microseconds, and how many
/// times at once: a Mac may ask for each of its eight priorities, and anyone near can ask.
const DECLINES: u64 = 50_000;
const DECLINES_AT_ONCE: u64 = 16;
/// How long the card may say nothing of any frame on a channel above this frequency, in
/// microseconds, before it is asked by one of the service's own whether frames go out there. The
/// rules may let it send nothing any more, and the kernel then drops each without a word. A frame
/// for no node in particular has no outcome with some drivers, so a guest that finds no node is
/// not told by its own.
const QUIET: u64 = 10_000_000;
const SLOW: u32 = 5_000;
/// How long the host's connection may be away, in microseconds, before the link ends for
/// that. One that moves to another access point is back before.
const AWAY: u64 = 5_000_000;

/// How soon after the interfaces were made, or went to another channel, in microseconds, a
/// connection that nobody ended went because of them.
const EARLY: u64 = 20_000_000;

/// A node the card knows for the guest.
struct Known {
    address: Address,
    /// A number that no other had while the radio is there, nor it itself before the card forgot it.
    number: u64,
    place: u16,
    used: u64,
    /// How many frames in a row it didn't acknowledge.
    misses: u8,
    /// Whether the last outcome of a frame for it came late, or none has come yet.
    late: bool,
    /// How fast it gets its data, in kbit/s, by the frames so far.
    kbits: u32,
    /// When it last got one although it didn't.
    asked: u64,
    /// Whether the card is to forget it, and didn't when it was told to.
    leaves: bool,
    /// Whether that was the last time that one was to make room.
    just: bool,
}

impl Known {
    /// One the card is just told of. Until it acknowledges a frame it counts as nearly not there:
    /// anyone near can say that there are many.
    fn new(address: Address, number: u64, place: u16, now: u64) -> Known {
        Known {
            address,
            number,
            place,
            used: now,
            misses: MISSES.saturating_sub(1),
            late: true,
            kbits: UNKNOWN,
            asked: now,
            leaves: false,
            just: false,
        }
    }

    /// Whether it is to get a frame at `now`.
    fn answers(&mut self, now: u64) -> bool {
        if self.misses < MISSES {
            return true;
        }
        let asks = now.saturating_sub(self.asked) >= ASKS;
        if asks {
            self.asked = now;
        }
        asks
    }

    /// A frame of the guest's data went at `kbits` a second. The next ones go about as fast: a card
    /// tries another rate now and then, so each moves this by an eighth.
    fn went(&mut self, kbits: u32) {
        let (now, new) = (u64::from(self.kbits), u64::from(kbits));
        let new = now.saturating_mul(7).saturating_add(new) / 8;
        self.kbits = u32::try_from(new).unwrap_or(self.kbits);
    }

    /// It acknowledged a frame, or didn't.
    fn outcome(&mut self, heard: bool) {
        self.misses = if heard {
            0
        } else {
            self.misses.saturating_add(1)
        };
    }

    /// It was heard: it is there, and gets one more frame at least.
    fn heard(&mut self) {
        self.misses = self.misses.min(MISSES.saturating_sub(1));
    }
}

/// Whether the card may have one more frame for `to`.
fn takes(flights: &Flights, known: &[Known], to: Address) -> bool {
    let late = known.iter().any(|k| k.address == to && k.late);
    flights.room() && flights.of(to) < if late { FEW } else { MANY }
}

/// How fast the node at `to` gets its data, in kbit/s.
fn kbits(known: &[Known], to: Address) -> u32 {
    let of = known.iter().find(|k| k.address == to);
    of.map_or(UNKNOWN, |k| k.kbits)
}

/// What became of `flight` at `now`, whether its node `heard` it or not. It says nothing of a node
/// that the card was told of since, though it may have the same address.
fn came(known: &mut [Known], flight: &Flight, heard: bool, now: u64) {
    if let Some(known) = known.iter_mut().find(|k| k.number == flight.node) {
        known.outcome(heard);
        known.late = now.saturating_sub(flight.since) >= LATE;
    }
}

/// Has the card `forget` the node numbered `number`, where it still knows it. One that it doesn't
/// forget gets nothing more, and stays here until it does: the kernel takes no other at its address.
/// It counts as the one used last, so the others have their turn to make room before it is told again.
///
/// # Errors
/// The kernel's, for one that the card still knows.
fn leave(
    known: &mut Vec<Known>,
    number: u64,
    forget: impl FnOnce(Address) -> io::Result<()>,
) -> io::Result<()> {
    let Some(at) = known.iter().position(|k| k.number == number) else {
        return Ok(());
    };
    let last = known.iter().map(|k| k.used).max();
    if let Some(node) = known.get_mut(at) {
        (node.leaves, node.just) = (true, true);
        node.used = last.unwrap_or(node.used).saturating_add(1);
        match forget(node.address) {
            Err(e) if e.raw_os_error() == Some(libc::ENOENT) => {}
            forgotten => forgotten?,
        }
    }
    known.swap_remove(at);
    Ok(())
}

/// The number of the node that is to make room: the one not used for the longest, one the card has no
/// frame for before the others, and one that it has just failed to forget after all of them.
fn makes_room(known: &mut [Known], flights: &Flights) -> Option<u64> {
    let busy = |k: &Known| flights.of(k.address) > 0;
    let next = known.iter().min_by_key(|k| (k.just, busy(k), k.used));
    let next = next.map(|k| k.number);
    known.iter_mut().for_each(|k| k.just = false);
    next
}

/// The first number that none of the `known` has, None where each that a node may get is taken.
fn free(known: &[Known]) -> Option<u16> {
    let mut all = 1..=kernel::MOST_PLACE;
    all.find(|place| known.iter().all(|k| k.place != *place))
}

/// Whether the kernel may know a node though it said `e` to being told of it: the answer got lost, as
/// nothing came in time or the socket had no room for it, or one is there at that address. Some drivers
/// say the same where they have no room for a node.
fn may_know(e: &io::Error) -> bool {
    matches!(
        e.raw_os_error(),
        None | Some(libc::ENOBUFS | libc::ENOMEM | libc::EEXIST)
    )
}

/// Has the card know `node`, by `tell`. Where no number is free, one of the `known` makes room first. Each
/// driver has its own error for a card that knows as many as it can: another makes room then, and it is told
/// once more. Where the card may know the node all the same, it is to `forget` it first, as it takes no second
/// one at an address. If it did know it, no other makes room. If nobody can say, it is kept as one that is to
/// be forgotten.
///
/// # Errors
/// The kernel's.
fn enter<T>(
    wifi: &mut T,
    known: &mut Vec<Known>,
    flights: &Flights,
    mut node: Known,
    tell: impl Fn(&mut T, Address, u16) -> io::Result<()>,
    forget: impl Fn(&mut T, Address) -> io::Result<()>,
) -> io::Result<()> {
    let (mut again, mut room) = (true, true);
    loop {
        let Some(place) = free(known) else {
            let number = makes_room(known, flights).ok_or(io::ErrorKind::StorageFull)?;
            leave(known, number, |to| forget(wifi, to))?;
            continue;
        };
        node.place = place;
        let Err(e) = tell(wifi, node.address, node.place) else {
            known.push(node);
            return Ok(());
        };
        if may_know(&e) {
            match forget(wifi, node.address) {
                Ok(()) if std::mem::take(&mut again) => continue,
                Ok(()) => return Err(e),
                Err(none) if none.raw_os_error() == Some(libc::ENOENT) => {}
                Err(_) => {
                    (node.leaves, node.just) = (true, true);
                    known.push(node);
                    return Err(e);
                }
            }
        }
        if !std::mem::take(&mut room) {
            return Err(e);
        }
        let Some(number) = makes_room(known, flights) else {
            return Err(e);
        };
        leave(known, number, |to| forget(wifi, to))?;
    }
}

/// Whether a group owner that didn't stop for the reason `e` goes on as it was, as the kernel refused.
/// Else there is none, or no interface for one, or the answer got lost, and it may have stopped:
/// nothing came in time, or the socket had no room for it.
fn goes_on(e: &io::Error) -> bool {
    !matches!(
        e.raw_os_error(),
        None | Some(libc::ENOENT | libc::ENODEV | libc::ENOBUFS | libc::ENOMEM)
    )
}

/// Where a group owner is that was to go another way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Went<W> {
    /// It goes on this way.
    On(W),
    /// The kernel refused to stop it, so it goes on as it was.
    As,
    /// It is stopped, and the host joins a network.
    Off,
}

/// Has a group owner `stop`, and `begin` in the first of `ways` that the card takes, but none where the
/// host `joins` a network by then, which is asked right before each. One that failed to
/// begin may have begun all the same, as there is more to it than the start, and the kernel starts
/// none twice: it is stopped before the next, and after the last.
///
/// # Errors
/// The last one's, or that of a group owner that wasn't there or may not have stopped. Nothing is known
/// to be right with it then, though it may be on one of the channels.
fn go_on<T, W: Copy>(
    wifi: &mut T,
    ways: &[W],
    begin: impl Fn(&mut T, W) -> io::Result<()>,
    stop: impl Fn(&mut T) -> io::Result<()>,
    mut joins: impl FnMut() -> bool,
) -> io::Result<Went<W>> {
    if let Err(e) = stop(wifi) {
        log::warn!("the direct link doesn't leave its channel: {e}");
        return if goes_on(&e) { Ok(Went::As) } else { Err(e) };
    }
    let mut last = io::Error::from(io::ErrorKind::InvalidInput);
    for way in ways {
        if joins() {
            return Ok(Went::Off);
        }
        match begin(wifi, *way) {
            Ok(()) => return Ok(Went::On(*way)),
            Err(e) => last = e,
        }
        match stop(wifi) {
            // It never began.
            Err(e) if e.raw_os_error() == Some(libc::ENOENT) => {}
            stopped => stopped?,
        }
    }
    Err(last)
}

/// The names of the interfaces that have the host's connections on `card`.
fn names_of(card: &Card, there: &[Interface]) -> Vec<String> {
    let all = connections(card, there).into_iter();
    all.map(|i| i.name).collect()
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
    /// It failed to go to a channel, and nobody knows how it is now.
    Nowhere,
}

impl std::fmt::Display for Fell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Fell::Unknown => "the kernel doesn't say how its Wi-Fi is",
            Fell::Stopped => "the card stopped it",
            Fell::Channel => "the host's own connection needs its channel",
            Fell::Connection => "the host's own connection is gone",
            Fell::Nowhere => "it failed to go to a channel",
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
    /// The channel it is on, by its number and frequency.
    at: (u8, u32),
    owner: u32,
    listener: u32,
    /// Whether the group owner takes a frame.
    up: Owner,
    /// The guest's address, which both have.
    pub address: Address,
    known: Vec<Known>,
    /// When to check again for a silent listener on channel 6.
    listen_again: Option<u64>,
    /// How many nodes the card was told of.
    told: u64,
    new: Often,
    /// Its answers to nodes that ask for block acknowledgement.
    pub declines: Often,
    /// How often they did.
    pub sessions: session::Counts,
    /// The addresses that are no node's of the link's: the host's own, and those of the access
    /// points in reach, the one it is connected to among them.
    others: Vec<Address>,
    /// The nodes heard of late.
    pub near: Near,
    /// The frames the card has.
    pub flights: Flights,
    /// When its frames go.
    pub pace: Pace,
    /// The card's clock against the service's.
    pub stamp: Stamp,
    /// When it was made, or went to its channel.
    since: u64,
    /// When it was last looked after.
    pub looked: u64,
    /// Whether the host had a connection on the card.
    connected: bool,
    /// Since when that is gone.
    away: Option<u64>,
    /// The interfaces that have it, and whether the host uses it.
    own: Vec<String>,
    busy: Busy,
    /// When the card last said what became of a frame, or began on its channel.
    said: u64,
    /// The service's own frame is for this address, which no node has.
    asks: Option<Address>,
    /// Whether one is to go now.
    doubts: bool,
    /// Why no frame goes out on the channel, where that is so.
    mute: Option<LeftOut>,
    /// Whether it failed to go to a channel, and to come back to its old one.
    nowhere: bool,
}

impl Radio {
    /// Makes the two interfaces at `address` in the place given. None where the host `joins` a network
    /// meanwhile, which is asked between the steps: nothing is left then.
    ///
    /// # Errors
    /// The kernel's. Nothing is left then either.
    pub fn make(
        place: Place,
        address: Address,
        packets: &Packets,
        now: u64,
        mut joins: impl FnMut() -> bool,
    ) -> io::Result<Option<Radio>> {
        let mut place = place;
        let (card, wifi) = (place.card.number, &mut place.wifi);
        // On an error `wifi` goes, and what it made with it.
        let owner = wifi.group_owner(card, address, place.channel, place.mhz, &mut joins)?;
        let Some(owner) = owner else { return Ok(None) };
        let listener = wifi.listener(card, address)?;
        packets.bind(listener)?;
        let [name, _] = kernel::names(card);
        let radio = Radio::over(place, address, [owner, listener], Owner::new(&name)?, now);
        if joins() {
            radio.end();
            return Ok(None);
        }
        Ok(Some(radio))
    }

    /// The radio over the two interfaces with the numbers given, which are there.
    fn over(
        place: Place,
        address: Address,
        [owner, listener]: [u32; 2],
        up: Owner,
        now: u64,
    ) -> Radio {
        let Place {
            wifi,
            card,
            there,
            channel,
            mhz,
        } = place;
        Radio {
            connected: connected(&card, &there),
            own: names_of(&card, &there),
            busy: Busy::default(),
            wifi,
            card,
            at: (channel, mhz),
            owner,
            listener,
            up,
            address,
            known: Vec::new(),
            listen_again: None,
            told: 0,
            new: Often::new(NEW, NEW_AT_ONCE),
            declines: Often::new(DECLINES, DECLINES_AT_ONCE),
            sessions: session::Counts::default(),
            others: Vec::new(),
            near: Near::default(),
            flights: Flights::default(),
            pace: Pace::default(),
            stamp: Stamp::default(),
            since: now,
            looked: now,
            away: None,
            said: now,
            asks: None,
            doubts: mhz > SLOW,
            mute: None,
            nowhere: false,
        }
    }

    /// For tests: the group of `address` on channel 6, whose card was told of `node`, over a kernel
    /// that has none of it.
    #[cfg(test)]
    pub fn made_up(address: Address, node: Address) -> Radio {
        let place = Place {
            wifi: Wifi::of_none(),
            card: Card::made_up(2, &[2437]),
            there: Vec::new(),
            channel: 6,
            mhz: 2437,
        };
        let mut radio = Radio::over(place, address, [1, 2], Owner::made_up(), 0);
        radio.known.push(Known::new(node, 1, 1, 0));
        radio
    }

    /// For tests: what gives its next questions for the interfaces their answers, by what is left of
    /// that.
    #[cfg(test)]
    pub fn lists(&mut self) -> &mut std::collections::VecDeque<kernel::Answers> {
        &mut self.wifi.lists
    }

    /// For tests: its card.
    #[cfg(test)]
    pub fn card(&mut self) -> &mut Card {
        &mut self.card
    }

    /// For tests: the commands that it gives the kernel from now on.
    #[cfg(test)]
    pub fn given(&mut self) -> std::sync::mpsc::Receiver<u8> {
        let (tells, given) = std::sync::mpsc::channel();
        self.wifi.given = Some(Box::new(move |command| tells.send(command).unwrap()));
        given
    }

    /// For tests: its card takes every command from now on, of which `each` is told first.
    #[cfg(test)]
    pub fn takes_all(&mut self, each: impl FnMut(u8) + Send + 'static) {
        self.wifi.given = Some(Box::new(each));
        self.wifi.takes = true;
    }

    /// Where it is, by the channel's number and frequency.
    pub fn at(&self) -> (u8, u32) {
        self.at
    }

    /// Why the link is to leave its channel, where no frame of its goes out there.
    pub fn mute(&self) -> Option<LeftOut> {
        self.mute
    }

    /// Every interface there is but its own two.
    ///
    /// # Errors
    /// The kernel's.
    pub fn there(&mut self) -> io::Result<Vec<Interface>> {
        let mut there = self.wifi.interfaces()?;
        self.leave_its_own_out(&mut there);
        Ok(there)
    }

    /// The numbers of its own two interfaces.
    pub fn its_own(&self) -> [u32; 2] {
        [self.owner, self.listener]
    }

    /// Takes its own two out of the interfaces `there`: they are no part of what the host does.
    pub fn leave_its_own_out(&self, there: &mut Vec<Interface>) {
        let own = [self.owner, self.listener].map(Some);
        there.retain(|i| !own.contains(&i.index));
    }

    /// Gives the card `frame`, `whole` with its radiotap header, unless its driver is not made for it
    /// ([`gate::unfit`]), or the group owner is down ([`crate::owner`]). All that goes out by the radio goes
    /// through here.
    ///
    /// # Errors
    /// That, or the kernel's ([`Packets::send`]).
    pub fn send(&self, packets: &Packets, frame: &[u8], whole: &[u8]) -> io::Result<()> {
        let known = |to: Address| self.known.iter().any(|k| k.address == to && !k.leaves);
        match gate::unfit(frame, known) {
            Some(why) => Err(io::Error::other(why)),
            None => {
                self.up.takes()?;
                packets.send(whole)
            }
        }
    }

    /// How fast the node at `to` gets its data, in kbit/s, as far as the card said.
    pub fn kbits(&self, to: Address) -> u32 {
        kbits(&self.known, to)
    }

    /// The card has `frame`, which the guest calls `number`, for a node it knows, and which was taken
    /// for keeping the air for `lasts`.
    pub fn has(&mut self, number: Option<u64>, frame: Vec<u8>, lasts: u64, now: u64) {
        let to = frame.get(4..10);
        let node = self.known.iter().find(|k| Some(&k.address.0[..]) == to);
        let node = node.map_or(0, |k| k.number);
        self.flights.add(number, frame, lasts, now, node);
    }

    /// Sends a frame for a node that isn't there, where it is not known whether any goes out: a card
    /// that sends says within a moment that no one acknowledged it, and the kernel, where it drops
    /// the frames, says nothing.
    pub fn ask(&mut self, packets: &Packets, now: u64) {
        let (_, mhz) = self.at;
        self.doubts |= mhz > SLOW && now.saturating_sub(self.said) >= QUIET;
        if !self.doubts || self.asks.is_some() || !self.flights.room() {
            return;
        }
        self.doubts = false;
        // Counted from here where it can't be asked.
        self.said = now;
        let Ok(nobody) = random() else { return };
        if self.know(nobody, now).is_err() {
            return;
        }
        let frame = write_data(nobody, self.address, 0, &[0x60; 40]);
        let whole = radiotap::for_one(&frame);
        if self.send(packets, &frame, &whole).is_ok() {
            let lasts = gate::airtime(frame.len());
            self.has(None, frame, lasts, now);
            self.asks = Some(nobody);
        }
    }

    /// Has the group owner go on on the channel `to`, by its number and frequency, and says whether
    /// it did: where the card doesn't take that, it is on its old one again, and None where the host
    /// `joins` a network by the time it would begin: it is on none then, and is to end. The listener
    /// stays, as it hears whatever channel the group owner is on. What the card still had is given
    /// back, as it sends none of that any more, whatever became of the way.
    ///
    /// # Errors
    /// The kernel's, where the group owner is on none, or may be on one and not as it has to be. The
    /// radio doesn't stand from then on ([`Fell::Nowhere`]).
    pub fn go(
        &mut self,
        to: (u8, u32),
        now: u64,
        joins: impl FnMut() -> bool,
    ) -> (io::Result<Option<bool>>, Vec<Flight>) {
        // The nodes first, and with them what waits for them, as in [`Radio::end`].
        while let Ok(true) = self.forget_one() {}
        let lost = self.flights.all();
        for flight in &lost {
            // It is paid for as sent once.
            self.pace.share.settle(flight.lasts, flight.lasts, now);
        }
        let (owner, address) = (self.owner, self.address);
        let went = go_on(
            &mut self.wifi,
            &[to, self.at],
            |wifi, (channel, mhz)| {
                let began = wifi.begin(owner, address, channel, mhz);
                began.inspect_err(|e| {
                    log::warn!(
                        "the Wi-Fi card doesn't take the direct link to channel {channel}: {e}"
                    );
                })
            },
            |wifi| wifi.stop(owner),
            joins,
        );
        self.nowhere = !matches!(went, Ok(Went::On(_) | Went::As));
        let at = match went {
            Ok(Went::On(at)) => at,
            Ok(Went::As) => return (Ok(Some(false)), lost),
            Ok(Went::Off) => return (Ok(None), lost),
            Err(e) => return (Err(e), lost),
        };
        self.at = at;
        self.up.begins();
        self.known.clear();
        self.listen_again = None;
        (self.said, self.asks, self.mute) = (now, None, None);
        // Some cards start their clock again.
        self.stamp = Stamp::default();
        self.since = now;
        self.doubts = self.at.1 > SLOW;
        (Ok(Some(self.at == to)), lost)
    }

    /// Has the card know the node at `to`, the one not used for the longest making room where the
    /// guest or the card has no more.
    ///
    /// # Errors
    /// The kernel's.
    pub fn know(&mut self, to: Address, now: u64) -> io::Result<()> {
        let mut leaves = None;
        if let Some(known) = self.known.iter_mut().find(|k| k.address == to) {
            known.used = now;
            if !known.leaves {
                return Ok(());
            }
            leaves = Some(known.number);
        }
        if !self.new.may(now) {
            return Err(io::Error::other("they are too many in too short a time"));
        }
        if let Some(number) = leaves {
            self.forget(number)?;
        }
        self.told = self.told.saturating_add(1);
        let owner = self.owner;
        enter(
            &mut self.wifi,
            &mut self.known,
            &self.flights,
            Known::new(to, self.told, 0, now),
            |wifi, to, place| wifi.know(owner, to, place),
            |wifi, to| wifi.forget(owner, to),
        )
    }

    /// Whether a frame for the node at `to` may go at `now`: not where it left the last ones
    /// without an acknowledgement, but for one now and then.
    pub fn answers(&mut self, to: Address, now: u64) -> bool {
        let mut known = self.known.iter_mut();
        let known = known.find(|k| k.address == to);
        known.is_none_or(|k| k.answers(now))
    }

    /// A frame of the link's came from the node at `from`.
    pub fn heard(&mut self, from: Address) {
        let known = self.known.iter_mut().find(|k| k.address == from);
        known.into_iter().for_each(Known::heard);
    }

    /// The frame that came back with the outcome `got`, which is paid for as it was sent.
    pub fn outcome(&mut self, got: &Got<'_>, now: u64) -> Option<Flight> {
        let flight = self.flights.back(got.frame)?;
        self.settle(&flight, Some(got), now);
        self.said = now;
        if self.asks == Some(flight.to()) {
            self.asks = None;
            self.drop_node_of(&flight);
            return None;
        }
        Some(flight)
    }

    /// Whether the card may have one more frame for the node at `to`.
    pub fn takes(&self, to: Address) -> bool {
        takes(&self.flights, &self.known, to)
    }

    /// The next of the guest's frames that waited, where its turn is now, and whether it may still
    /// go.
    pub fn next(&mut self, now: u64) -> Option<(Frame, bool)> {
        let (flights, known) = (&self.flights, &self.known);
        let fits = |f: &Frame| takes(flights, known, f.to());
        self.pace.next(fits, |to| kbits(known, to), now)
    }

    /// How long until that, in microseconds.
    pub fn wait(&self, now: u64) -> Option<u64> {
        let fits = |f: &Frame| self.takes(f.to());
        self.pace.wait(fits, |to| self.kbits(to), now)
    }

    /// Has the guest's share of the air go by whether the host uses its own connection.
    pub fn shares(&mut self, now: u64) {
        if self.busy.is_due(now) {
            let sent = self.own.iter().map(|name| host::sent(name));
            self.busy.count(sent.sum(), now);
        }
        let alone = self.own.is_empty() || !self.busy.is(now);
        self.pace.share.is_alone(alone);
    }

    /// Lets go of the frames the card never said anything of. They are paid for as ones no node
    /// heard, and the card forgets their nodes, and with them what the kernel still keeps for one
    /// that is said to sleep. Where nothing was said of any frame meanwhile, the service sends one of
    /// its own ([`Radio::ask`]), and where nothing is said of that either, none goes out.
    pub fn count_the_lost(&mut self, now: u64) {
        let (_, mhz) = self.at;
        while let Some(flight) = self.flights.lost(now) {
            self.settle(&flight, None, now);
            let quiet = mhz > SLOW && self.said <= flight.since;
            if self.asks == Some(flight.to()) {
                self.asks = None;
                if quiet {
                    self.mute = Some(LeftOut::Silent);
                }
            } else if quiet {
                self.doubts = true;
            }
            self.drop_node_of(&flight);
        }
    }

    /// Has the card forget the node that `flight` was for, unless it did before.
    fn drop_node_of(&mut self, flight: &Flight) {
        if let Err(e) = self.forget(flight.node) {
            log::warn!("a node is not forgotten: {e}");
        }
    }

    /// Has the card forget the node numbered `number`, where it knows it.
    fn forget(&mut self, number: u64) -> io::Result<()> {
        let (wifi, owner) = (&mut self.wifi, self.owner);
        leave(&mut self.known, number, |to| wifi.forget(owner, to))
    }

    fn settle(&mut self, flight: &Flight, got: Option<&Got<'_>>, now: u64) {
        let len = flight.frame.len();
        let heard = got.and_then(|g| g.sent) == Some(true);
        let (said, retries) = got.map_or((None, None), |g| (g.speed, g.retries));
        let known = self.known.iter_mut().find(|k| k.number == flight.node);
        let kbits = said.or(known.as_ref().map(|k| k.kbits));
        let kept = gate::kept(len, kbits.unwrap_or(UNKNOWN), retries, heard);
        self.pace.share.settle(flight.lasts, kept, now);
        // An action frame goes at a rate of its own.
        if let (Some(known), Some(kbits), false) = (known, said, Frame::acts(&flight.frame)) {
            known.went(kbits);
        }
        came(&mut self.known, flight, heard, now);
    }

    /// Finds out whose addresses are no node's, where the computer's interfaces are `there`.
    pub fn look_around(&mut self, there: &[Interface]) {
        self.others = [self.wifi.networks(there), kernel::addresses(false)].concat();
    }

    /// On an AX200 already connected on channel 6, the listener received no broadcast
    /// action frames for a minute in each of two trials. Registering a station brought
    /// them in within a second both times, and they continued after its removal.
    /// With the host off Wi-Fi, six of ten starts heard no broadcasts from a Mac
    /// for eleven seconds. With a station registered and removed, all ten heard it
    /// in the first second. No frame goes to this address. Both commands run
    /// before the next guest request.
    ///
    /// # Errors
    /// The kernel's when it cannot supply an address, add the station or remove it.
    pub(crate) fn listen_beside(&mut self, now: u64) -> io::Result<()> {
        if self.away.is_some()
            || self.at != (6, 2437)
            || self.listen_again.is_some_and(|at| now < at)
        {
            return Ok(());
        }
        self.listen_again = Some(now.saturating_add(QUIET));
        if !self.known.is_empty() || !self.near.now(now).is_empty() {
            return Ok(());
        }
        let address = random()?;
        if address == self.address || !gate::is_guests(address, &self.others) {
            return Err(io::ErrorKind::AddrInUse.into());
        }
        let place = free(&self.known).ok_or(io::ErrorKind::StorageFull)?;
        self.wifi.know(self.owner, address, place)?;
        self.wifi.forget(self.owner, address)
    }

    /// Whether an address may be a node's of the link's.
    pub fn is_node(&self, address: Address) -> bool {
        !self.others.contains(&address)
    }

    /// Has the card forget the node that is to make room, and says whether there was one.
    fn forget_one(&mut self) -> io::Result<bool> {
        let Some(number) = makes_room(&mut self.known, &self.flights) else {
            return Ok(false);
        };
        self.forget(number).map(|()| true)
    }

    /// Whether both interfaces are there and the group owner is on its channel, which the host's
    /// connection leaves it.
    ///
    /// # Errors
    /// What is not so.
    pub fn stands(&mut self, now: u64) -> Result<(), Fell> {
        let there = self.interfaces().ok();
        self.stands_by(there.as_deref(), now)
    }

    /// Every interface there is, its own two among them. One that is nowhere has no use for them.
    ///
    /// # Errors
    /// The kernel's.
    pub fn interfaces(&mut self) -> io::Result<Vec<Interface>> {
        if self.nowhere {
            return Err(io::ErrorKind::NotConnected.into());
        }
        self.wifi.interfaces()
    }

    /// [`Radio::stands`] where the computer's interfaces are `there`, None where the kernel doesn't say.
    ///
    /// # Errors
    /// What is not so.
    pub fn stands_by(&mut self, there: Option<&[Interface]>, now: u64) -> Result<(), Fell> {
        if self.nowhere {
            return Err(Fell::Nowhere);
        }
        let Some(there) = there else {
            return Err(Fell::Unknown);
        };
        let is = |index: u32| there.iter().find(|i| i.index == Some(index));
        let (_, mhz) = self.at;
        if is(self.listener).is_none() || is(self.owner).is_none_or(|i| !i.on.contains(&mhz)) {
            return Err(Fell::Stopped);
        }
        if !keeps(&self.card, there, mhz) {
            return Err(Fell::Channel);
        }
        // The connection may have come to its channel, or be wider there than before.
        if mhz > SLOW && !carries(&self.card, there, mhz) {
            self.mute = Some(LeftOut::Wide);
        }
        self.own = names_of(&self.card, there);
        if connected(&self.card, there) {
            (self.connected, self.away) = (true, None);
        } else if self.connected && now.saturating_sub(*self.away.get_or_insert(now)) >= AWAY {
            return Err(Fell::Connection);
        }
        Ok(())
    }

    /// Whether one of the interfaces `there` came to the card after the group owner. Where the card's
    /// driver begins anew after a fault, the kernel gives it back its interfaces in their order. If it
    /// refuses one, the kernel takes those before it away again, and a group owner among them, whose own
    /// link the driver has not got back yet, crashed it (measured on Linux 7.3 with simulated cards). So it has to be the youngest.
    pub fn has_a_younger(&self, there: &[Interface]) -> bool {
        let owner = there.iter().find(|i| i.index == Some(self.owner));
        let is = |i: &Interface| {
            let other = !self.its_own().map(Some).contains(&i.index);
            other && owner.is_some_and(|o| i.card == o.card && i.device > o.device)
        };
        there.iter().any(is)
    }

    /// Whether the host has a connection on the card, or had one that is gone since the radio was made.
    pub fn is_beside_a_connection(&self) -> bool {
        !self.own.is_empty() || self.away.is_some()
    }

    /// What an event says of the host's searches and joins on this card.
    pub fn word(&self, event: &[u8]) -> Option<searches::Word> {
        searches::word(event, self.card.number, [self.owner, self.listener])
    }

    /// Has the card give up a search of the host's.
    ///
    /// # Errors
    /// The kernel's.
    pub fn stop_search(&mut self, search: Search) -> io::Result<()> {
        self.wifi.stop_search(search.device)
    }

    /// Whether it began on its channel so lately that a connection of the host's which is lost now
    /// went because of it.
    pub fn is_new(&self, now: u64) -> bool {
        now.saturating_sub(self.since) < EARLY
    }

    /// Takes the link off the card. The group owner stops first: its channel is the host's again with
    /// that, which may be joining a network, and the kernel has the card forget all of its nodes at
    /// once. With a node goes what still waits for it, which a card else goes on sending for seconds,
    /// so they go one by one where the kernel doesn't stop it. Then both interfaces are deleted. The kernel
    /// does so too as `wifi` goes. It gives the numbers of those of which nobody said that they are gone.
    ///
    /// The listener goes down before that, and is deleted last. As a search of the host's ends, the kernel
    /// has something to do for each interface that is up, and forgets to call it off for a listener that is
    /// deleted meanwhile: it warns of that in its log ("WARNING: net/mac80211/iface.c ... at
    /// ieee80211_teardown_sdata", `ieee80211_do_stop`, read up to Linux 7.4), and a computer that is set to
    /// stop at a warning stops. For one that is down nothing is added, and what there was is done while the
    /// group owner goes. With another program busy with the card, deleting the listener at once brought the
    /// warning 11 times of 300 around a search's end (simulated cards, 7.3.1), and this 0 times of 300 (half
    /// of them on 7.3.1, and half this service on 7.3.8).
    pub fn end(mut self) -> Vec<u32> {
        if self.wifi.stop(self.owner).is_err() {
            while let Ok(true) = self.forget_one() {}
        }
        // One that doesn't is deleted all the same.
        let _ = self.wifi.lower(self.listener);
        let mut left = Vec::new();
        for index in [self.owner, self.listener] {
            if let Err(e) = self.wifi.delete(index)
                && e.raw_os_error() != Some(libc::ENODEV)
            {
                log::warn!("an interface is left to the kernel to delete: {e}");
                left.push(index);
            }
        }
        left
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
    use std::collections::VecDeque;

    use super::*;
    use crate::card::LISTENER;
    use crate::pace::{Turn, Waited};
    use crate::radiotap;

    /// Whatever the kernel says to each step. A listener that is up as it is deleted can have work waiting,
    /// of which the kernel then warns.
    #[test]
    fn the_listener_is_down_before_it_is_deleted_last() {
        const STOP_AP: u8 = 16;
        const DEL_INTERFACE: u8 = 8;
        for takes in [true, false] {
            let own = Address([2, 0, 0, 0, 0, 1]);
            let mut radio = Radio::made_up(own, Address([2, 0, 0, 0, 0, 2]));
            radio.known.clear();
            let given = radio.given();
            radio.wifi.takes = takes;
            let (owner, listener) = (radio.owner, radio.listener);
            let left = radio.end();
            assert_eq!(
                given.try_iter().collect::<Vec<_>>(),
                [STOP_AP, kernel::LOWERS, DEL_INTERFACE, DEL_INTERFACE]
            );
            let last = if takes { vec![] } else { vec![owner, listener] };
            assert_eq!(left, last);
        }
    }

    /// Another program can take the group owner down at any time, and iwlmvm crashes the computer's kernel at
    /// a frame of the link's then ([`crate::owner`]).
    #[test]
    fn nothing_goes_out_once_the_group_owner_is_down() {
        let (own, node) = (Address([2, 0, 0, 0, 0, 1]), Address([2, 0, 0, 0, 0, 2]));
        let (up, carries) = (libc::IFF_UP, libc::IFF_UP | libc::IFF_RUNNING);
        let radio = Radio::made_up(own, node);
        let (ours, card) = std::os::unix::net::UnixDatagram::pair().unwrap();
        card.set_nonblocking(true).unwrap();
        let packets = Packets::made_up(ours);
        let frame = write_data(node, own, 0, &[0x60; 40]);
        let whole = radiotap::for_one(&frame);
        for (flags, goes) in [
            (up, true),
            (carries, true),
            (up, false),
            (0, false),
            (carries, true),
        ] {
            radio.up.flags.set(Some(flags));
            let sent = radio.send(&packets, &frame, &whole);
            let why = sent.err().and_then(|e| e.raw_os_error());
            assert_eq!(why, (!goes).then_some(libc::ENETDOWN), "{flags}");
            assert_eq!(card.recv(&mut [0; 512]).is_ok(), goes, "{flags}");
        }
    }

    #[test]
    fn an_idle_ax200_needs_a_station_to_start_hearing_on_six_too() {
        let own = Address([2, 0, 0, 0, 0, 1]);
        let mut radio = Radio::made_up(own, Address([2, 0, 0, 0, 0, 2]));
        radio.known.clear();
        radio.wifi.takes = true;
        let given = radio.given();
        assert!(!radio.connected);
        radio.listen_beside(0).unwrap();
        radio.listen_beside(1).unwrap();
        assert_eq!(given.try_iter().collect::<Vec<_>>(), [19, 20]);
        assert!(radio.known.is_empty());
        // When the host loses a connection, leave the radio alone until it settles.
        radio.connected = true;
        radio.away = Some(QUIET);
        radio.listen_beside(QUIET).unwrap();
        assert!(given.try_recv().is_err());
    }

    #[test]
    fn listening_beside_a_connection_needs_one_station_but_no_recipient() {
        let own = Address([2, 0, 0, 0, 0, 1]);
        let mut radio = Radio::made_up(own, Address([2, 0, 0, 0, 0, 2]));
        radio.known.clear();
        radio.wifi.takes = true;
        let given = radio.given();
        radio.connected = true;
        radio.at = (44, 5220);
        radio.listen_beside(1).unwrap();
        assert!(given.try_recv().is_err());
        assert!(radio.known.is_empty());
        radio.at = (6, 2437);
        radio.listen_beside(2).unwrap();
        radio.listen_beside(3).unwrap();
        assert_eq!(given.try_iter().collect::<Vec<_>>(), [19, 20]);
        assert!(radio.known.is_empty());
        assert!(radio.near.now(4).is_empty());
        radio.listen_beside(QUIET + 2).unwrap();
        assert_eq!(given.try_iter().collect::<Vec<_>>(), [19, 20]);
        let peer = Address([2, 0, 0, 0, 1, 1]);
        radio.near.heard(peer, None, 2 * QUIET + 2);
        radio.listen_beside(2 * QUIET + 2).unwrap();
        assert!(given.try_recv().is_err());
        radio.know(peer, 3 * QUIET).unwrap();
        radio.listen_beside(3 * QUIET + 2).unwrap();
        assert_eq!(given.try_iter().collect::<Vec<_>>(), [19]);
        assert_eq!(radio.known[0].place, 1);
        assert_eq!(radio.known[0].address, peer);
    }

    #[test]
    fn however_many_are_near_each_node_has_a_number_of_its_own_that_the_card_takes() {
        const DEL_STATION: u8 = 20;
        let node = |n: u8| Address([2, 0, 0, 0, 1, n]);
        let mut radio = Radio::made_up(Address([2, 0, 0, 0, 0, 1]), Address([2, 0, 0, 0, 0, 2]));
        radio.known.clear();
        radio.wifi.takes = true;
        let given = radio.given();
        for n in 0..=u8::MAX {
            radio.know(node(n), u64::from(n) * NEW).unwrap();
            let mut places: Vec<_> = radio.known.iter().map(|k| k.place).collect();
            places.sort_unstable();
            let most = u16::from(n).saturating_add(1).min(15);
            assert!(places.into_iter().eq(1..=most), "after {n}");
            assert!(radio.known.iter().any(|k| k.address == node(n)));
        }
        let gone = given.try_iter().filter(|command| *command == DEL_STATION);
        assert_eq!(
            gone.count(),
            256 - 15,
            "one makes room for each of the others"
        );
    }

    #[test]
    fn the_card_has_few_frames_for_a_node_and_fewer_for_a_slow_one() {
        let (one, two) = (Address([2, 0, 0, 0, 0, 1]), Address([2, 0, 0, 0, 0, 2]));
        let mut known = vec![Known::new(one, 1, 1, 0)];
        (known[0].misses, known[0].late) = (0, false);
        let mut flights = Flights::default();
        let frame = |to: Address| [&[0x08, 0, 0, 0][..], &to.0, &[0; 30]].concat();
        for n in 0..MANY {
            assert!(takes(&flights, &known, one), "{n}");
            flights.add(None, frame(one), 0, 0, 1);
        }
        assert!(!takes(&flights, &known, one));
        assert!(takes(&flights, &known, two));
        for _ in 0..MANY - FEW {
            flights.back(&frame(one));
        }
        assert!(takes(&flights, &known, one));
        known[0].late = true;
        assert!(!takes(&flights, &known, one));
        flights.back(&frame(one));
        assert!(takes(&flights, &known, one));
    }

    /// A kernel with a group owner on channel 1. A start or a stop that `fails` has the error given
    /// for its turn, 0 for an answer that got lost, and is done all the same where it says so.
    struct Kernel {
        on: Option<u8>,
        starts: Vec<u8>,
        fails: Vec<(&'static str, i32, bool)>,
    }

    impl Kernel {
        fn does(&mut self, what: &str) -> (io::Result<()>, bool) {
            let next = self.fails.first().copied();
            let Some((_, error, done)) = next.filter(|(turn, ..)| *turn == what) else {
                return (Ok(()), true);
            };
            self.fails.remove(0);
            let lost = || io::Error::from(io::ErrorKind::TimedOut);
            let e = Some(error).filter(|e| *e != 0);
            (Err(e.map_or_else(lost, io::Error::from_raw_os_error)), done)
        }

        fn begin(&mut self, way: u8) -> io::Result<()> {
            assert_eq!(self.on, None, "the kernel starts none twice");
            self.starts.push(way);
            let (answer, done) = self.does("start");
            self.on = done.then_some(way);
            answer
        }

        fn stop(&mut self) -> io::Result<()> {
            if self.on.is_none() {
                return Err(io::Error::from_raw_os_error(libc::ENOENT));
            }
            let (answer, done) = self.does("stop");
            self.on = self.on.filter(|_| !done);
            answer
        }
    }

    /// Where a link on channel 1 that is to go to 2 comes, None for nowhere for certain, and what the
    /// kernel has on the air then, after the starts it was asked for.
    fn goes(fails: &[(&'static str, i32, bool)]) -> (Option<Option<u8>>, Option<u8>, Vec<u8>) {
        let mut kernel = Kernel {
            on: Some(1),
            starts: Vec::new(),
            fails: fails.to_vec(),
        };
        let went = go_on(&mut kernel, &[2, 1], Kernel::begin, Kernel::stop, || false);
        assert!(kernel.fails.is_empty(), "each had its turn");
        let went = went.ok().map(|went| match went {
            Went::On(way) => Some(way),
            Went::As => None,
            Went::Off => panic!("nobody joins a network"),
        });
        (went, kernel.on, kernel.starts)
    }

    /// The host may begin to join a network while the group owner stops, or while the card refuses the
    /// first way.
    #[test]
    fn a_group_owner_begins_no_way_once_the_host_joins_a_network() {
        for (n, starts) in [(0, &[][..]), (1, &[2])] {
            let mut kernel = Kernel {
                on: Some(1),
                starts: Vec::new(),
                fails: vec![("start", libc::EINVAL, true)],
            };
            let mut asked = 0..;
            let joins = || asked.next() == Some(n);
            let went = go_on(&mut kernel, &[2, 1], Kernel::begin, Kernel::stop, joins);
            assert_eq!(went.unwrap(), Went::Off, "{n}");
            assert_eq!((kernel.on, &kernel.starts[..]), (None, starts), "{n}");
        }
    }

    #[test]
    fn a_group_owner_begins_another_way_only_once_it_is_stopped() {
        assert_eq!(goes(&[]), (Some(Some(2)), Some(2), vec![2]));
        // The card doesn't take the other channel, or only what comes after the start fails.
        for done in [false, true] {
            let went = goes(&[("start", libc::EINVAL, done)]);
            assert_eq!(went, (Some(Some(1)), Some(1), vec![2, 1]));
        }
        // It takes neither: it is on none.
        let both = [("start", libc::EINVAL, false), ("start", libc::EIO, true)];
        assert_eq!(goes(&both), (None, None, vec![2, 1]));
        // It fails, and may be on the air: nothing begins beside it.
        let stays = [("start", libc::EIO, true), ("stop", libc::EBUSY, false)];
        assert_eq!(goes(&stays), (None, Some(2), vec![2]));
    }

    #[test]
    fn a_link_whose_way_back_fails_is_nowhere_though_it_may_be_on_its_channel() {
        let back = [
            ("start", libc::EINVAL, false),
            ("start", libc::EIO, true),
            ("stop", libc::EIO, false),
        ];
        assert_eq!(goes(&back), (None, Some(1), vec![2, 1]));
    }

    #[test]
    fn a_radio_that_is_nowhere_doesn_t_stand_whatever_the_kernel_says_of_its_channel() {
        let place = Place {
            wifi: Wifi::of_none(),
            card: Card::default(),
            there: Vec::new(),
            channel: 6,
            mhz: 2437,
        };
        let address = Address([2, 0, 0, 0, 0, 1]);
        let mut radio = Radio::over(place, address, [1, 2], Owner::made_up(), 0);
        assert_eq!(radio.stands(0), Err(Fell::Unknown), "it is asked for");
        radio.go((149, 5745), 0, || false).0.unwrap_err();
        assert_eq!(radio.stands(0), Err(Fell::Nowhere));
    }

    #[test]
    fn a_link_stays_where_the_kernel_refuses_to_stop_it_and_not_where_no_answer_came() {
        let refuses = goes(&[("stop", libc::EBUSY, false)]);
        assert_eq!(refuses, (Some(None), Some(1), vec![]));
        // Nor where there was none to stop: someone else did.
        for error in [libc::ENOENT, libc::ENODEV] {
            assert_eq!(goes(&[("stop", error, true)]), (None, None, vec![]));
        }
        for error in [0, libc::ENOBUFS] {
            for (done, on) in [(true, None), (false, Some(1))] {
                assert_eq!(goes(&[("stop", error, done)]), (None, on, vec![]));
            }
        }
    }

    #[test]
    fn a_new_node_gets_one_frame_and_then_few_until_it_acknowledges_one() {
        let (address, now) = (Address([2, 0, 0, 0, 0, 1]), 5_000_000);
        let mut node = Known::new(address, 1, 1, now);
        let mut flights = Flights::default();
        let frame = [&[0x08, 0, 0, 0][..], &address.0, &[0; 30]].concat();
        for _ in 0..FEW {
            assert!(takes(&flights, std::slice::from_ref(&node), address));
            flights.add(None, frame.clone(), 0, now, 1);
        }
        assert!(!takes(&flights, std::slice::from_ref(&node), address));
        assert!(node.answers(now));
        node.outcome(false);
        assert!(!node.answers(now + ASKS - 1));
        assert!(node.answers(now + ASKS) && !node.answers(now + ASKS + 1));
        node.outcome(true);
        assert!((0..100).all(|n| node.answers(now + ASKS + n)));
    }

    #[test]
    fn a_late_word_says_nothing_of_a_node_that_the_card_was_told_of_since() {
        let address = Address([2, 0, 0, 0, 0, 1]);
        let mut known = vec![Known::new(address, 1, 1, 0)];
        let mut flights = Flights::default();
        for n in 0..3 {
            let frame = [&[0x08, 0, 0, 0][..], &address.0, &[n; 30]].concat();
            flights.add(None, frame, 0, 0, 1);
        }
        let now = 5_000_000;
        let first = flights.lost(now).unwrap();
        came(&mut known, &first, false, now);
        assert_eq!(known[0].misses, MISSES);
        // The kernel doesn't delete it: it is kept, as one that gets nothing.
        let failed = leave(&mut known, first.node, |_| {
            Err(io::Error::from_raw_os_error(libc::EIO))
        });
        assert_eq!(failed.unwrap_err().raw_os_error(), Some(libc::EIO));
        assert!(known.len() == 1 && known[0].leaves);
        // Then it says that there is none.
        let none = |_| Err(io::Error::from_raw_os_error(libc::ENOENT));
        leave(&mut known, first.node, none).unwrap();
        assert!(known.is_empty());
        // The same node once more, while the card still has two of the old frames.
        known.push(Known::new(address, 2, 1, now));
        known[0].outcome(true);
        known[0].late = false;
        let answered = flights.all();
        assert_eq!(answered.len(), 2);
        for flight in answered {
            came(&mut known, &flight, false, now);
            leave(&mut known, flight.node, |_| {
                panic!("the new one is told to go")
            })
            .unwrap();
        }
        assert!(known.len() == 1 && known[0].misses == 0 && !known[0].late);
    }

    #[test]
    fn a_node_that_the_card_fails_to_forget_is_not_the_only_one_to_make_room() {
        let node = |n: u8| Address([2, 0, 0, 0, 0, n]);
        let mut known: Vec<_> = (1..=3)
            .map(|n| Known::new(node(n), n.into(), n.into(), 7))
            .collect();
        let mut flights = Flights::default();
        let fails = |_| Err(io::ErrorKind::TimedOut.into());
        // Node 1 never goes: all the others have their turn before it is told again.
        let mut told = Vec::new();
        for _ in 0..6 {
            let number = makes_room(&mut known, &flights).unwrap();
            told.push(number);
            leave(&mut known, number, fails).unwrap_err();
        }
        assert_eq!(told, [1, 2, 3, 1, 2, 3]);
        // The card has frames for all but node 1, which is told every other time then.
        for n in 2..=3 {
            let frame = [&[0x08, 0, 0, 0][..], &node(n).0, &[0; 30]].concat();
            flights.add(None, frame, 0, 0, n.into());
        }
        assert_eq!(makes_room(&mut known, &flights), Some(1));
        leave(&mut known, 1, fails).unwrap_err();
        assert_eq!(makes_room(&mut known, &flights), Some(2));
        leave(&mut known, 2, |_| Ok(())).unwrap();
        assert_eq!(makes_room(&mut known, &flights), Some(1));
        // One alone is told each time.
        known.retain(|k| k.number == 1);
        leave(&mut known, 1, fails).unwrap_err();
        assert_eq!(makes_room(&mut known, &flights), Some(1));
    }

    /// What becomes of node 9 where the card knows 1 to 3, the first of them not used for the longest, and
    /// each thing it is told `fails` as said there: with that error, 0 for a lost answer, and done all the
    /// same or not. Whether it worked, what is known here, the ones to be forgotten below 0, and what the
    /// card knows.
    fn enters(fails: &[(&'static str, i32, bool)]) -> (bool, Vec<i16>, Vec<u8>) {
        enters_where(&[1, 2, 3], fails)
    }

    /// The same where the card `has` others than are known here.
    fn enters_where(has: &[u8], fails: &[(&'static str, i32, bool)]) -> (bool, Vec<i16>, Vec<u8>) {
        type Card = (Vec<(&'static str, i32, bool)>, Vec<u8>);
        fn does(card: &mut Card, what: &str) -> (io::Result<()>, bool) {
            let next = card.0.first().copied().filter(|(turn, ..)| *turn == what);
            let Some((_, error, done)) = next else {
                return (Ok(()), true);
            };
            card.0.remove(0);
            let e = match error {
                0 => io::ErrorKind::TimedOut.into(),
                error => io::Error::from_raw_os_error(error),
            };
            (Err(e), done)
        }
        let node = |n: u8| Address([2, 0, 0, 0, 0, n]);
        let known = |n: u8| Known::new(node(n), n.into(), n.into(), n.into());
        let mut all: Vec<_> = (1..=3).map(known).collect();
        let mut card: Card = (fails.to_vec(), has.to_vec());
        let tell = |card: &mut Card, to: Address, place: u16| {
            assert!(place > 0);
            if card.1.contains(&to.0[5]) {
                return Err(io::Error::from_raw_os_error(libc::EEXIST));
            }
            let (answer, done) = does(card, "tell");
            card.1.extend(done.then_some(to.0[5]));
            answer
        };
        let forget = |card: &mut Card, to: Address| {
            if !card.1.contains(&to.0[5]) {
                return Err(io::Error::from_raw_os_error(libc::ENOENT));
            }
            let (answer, done) = does(card, "forget");
            card.1.retain(|n| !done || *n != to.0[5]);
            answer
        };
        let went = enter(
            &mut card,
            &mut all,
            &Flights::default(),
            known(9),
            tell,
            forget,
        );
        assert!(card.0.is_empty(), "each had its turn");
        let mut places: Vec<_> = all.iter().map(|k| k.place).collect();
        places.sort_unstable();
        places.dedup();
        assert_eq!(places.len(), all.len(), "each has its own number");
        let known = |k: &Known| i16::from(k.address.0[5]) * if k.leaves { -1 } else { 1 };
        (went.is_ok(), all.iter().map(known).collect(), card.1)
    }

    /// The nodes 1 to 15 with their numbers, the first not used for the longest.
    fn full() -> Vec<Known> {
        let known = |n: u8| {
            let node = Address([2, 0, 0, 0, 0, n]);
            Known::new(node, n.into(), n.into(), n.into())
        };
        (1..=15).map(known).collect()
    }

    /// Has a card with the `known` told of node 99, where it answers in turn what `tells` and `forgets`
    /// say, and takes all after that. Whether it knows the node, and what it was told: of 99 with which
    /// number, and below 0 of the nodes it is to forget.
    fn one_more(known: &mut Vec<Known>, tells: &[i32], forgets: &[i32]) -> (bool, Vec<i32>) {
        let mut card = (tells.to_vec(), forgets.to_vec(), Vec::new());
        let next = |errors: &mut Vec<i32>| match errors.first() {
            Some(_) => Err(io::Error::from_raw_os_error(errors.remove(0))),
            None => Ok(()),
        };
        let node = Known::new(Address([2, 0, 0, 0, 0, 99]), 99, 0, 99);
        let went = enter(
            &mut card,
            known,
            &Flights::default(),
            node,
            |card, _, place| {
                card.2.push(i32::from(place));
                next(&mut card.0)
            },
            |card, to| {
                card.2.push(-i32::from(to.0[5]));
                next(&mut card.1)
            },
        );
        let mut places: Vec<_> = known.iter().map(|k| k.place).collect();
        places.sort_unstable();
        places.dedup();
        assert_eq!(places.len(), known.len(), "each has its own number");
        assert!(places.iter().all(|place| (1..=15).contains(place)));
        (went.is_ok(), card.2)
    }

    #[test]
    fn where_every_number_is_taken_one_node_makes_room_and_the_next_has_its_number() {
        let mut known = full();
        assert_eq!(one_more(&mut known, &[], &[]), (true, vec![-1, 1]));
        assert_eq!(known.len(), 15);
        // The numbers in between are given first, the lowest before the others.
        let mut known = full();
        known.retain(|k| ![3, 9, 14].contains(&k.place));
        for place in [3, 9, 14] {
            assert_eq!(one_more(&mut known, &[], &[]), (true, vec![place]));
        }
        assert_eq!(one_more(&mut known, &[], &[]), (true, vec![-1, 1]));
    }

    #[test]
    fn a_node_that_the_card_fails_to_forget_keeps_its_number() {
        let mut known = full();
        // The card is told of no other as long as none went.
        let went = one_more(&mut known, &[], &[libc::EBUSY]);
        assert_eq!(went, (false, vec![-1]));
        assert_eq!(known.len(), 15);
        assert!(known.iter().any(|k| k.place == 1 && k.leaves));
        // The next time another makes room.
        assert_eq!(one_more(&mut known, &[], &[]), (true, vec![-2, 2]));
        assert!(known.iter().any(|k| k.place == 1 && k.leaves));
    }

    #[test]
    fn a_node_that_is_told_of_again_gets_no_number_past_the_most_either() {
        // The card has less room than there are numbers.
        let mut known = full();
        let went = one_more(&mut known, &[libc::ENOSPC], &[]);
        assert_eq!(went, (true, vec![-1, 1, -2, 1]));
        assert_eq!(known.len(), 14);
        // An answer that got lost: it is forgotten first, and told of with the same number.
        let mut known = full();
        let went = one_more(&mut known, &[libc::ENOBUFS], &[]);
        assert_eq!(went, (true, vec![-1, 1, -99, 1]));
        assert_eq!(known.len(), 15);
        // Nobody knows whether the card has it: its number is taken until it is forgotten.
        let mut known = full();
        known.retain(|k| k.place != 15);
        let went = one_more(&mut known, &[libc::ENOBUFS], &[libc::EBUSY]);
        assert_eq!(went, (false, vec![15, -99]));
        assert_eq!(free(&known), None);
    }

    #[test]
    fn a_node_whose_answer_got_lost_costs_no_other_its_place() {
        assert_eq!(enters(&[]), (true, vec![1, 2, 3, 9], vec![1, 2, 3, 9]));
        // The card knew it: it is told anew.
        for lost in [0, libc::ENOBUFS, libc::ENOMEM] {
            let went = enters(&[("tell", lost, true)]);
            assert_eq!(went, (true, vec![1, 2, 3, 9], vec![1, 2, 3, 9]), "{lost}");
        }
        // The answer gets lost each time: the card knows it no more, and the others still.
        let went = enters(&[("tell", 0, true), ("tell", 0, true)]);
        assert_eq!(went, (false, vec![1, 2, 3], vec![1, 2, 3]));
        // Nor is it known whether the card forgot it: it is told so again before the node is used.
        let went = enters(&[("tell", 0, true), ("forget", 0, false)]);
        assert_eq!(went, (false, vec![1, 2, 3, -9], vec![1, 2, 3, 9]));
        // And so where it did forget it, and that answer got lost: the next time it says that it knows none.
        let went = enters(&[("tell", 0, true), ("forget", 0, true)]);
        assert_eq!(went, (false, vec![1, 2, 3, -9], vec![1, 2, 3]));
        let mut left = Known::new(Address([2, 0, 0, 0, 0, 9]), 9, 4, 9);
        left.leaves = true;
        let mut known = vec![left];
        let none = |_| Err(io::Error::from_raw_os_error(libc::ENOENT));
        assert!(leave(&mut known, 9, none).is_ok() && known.is_empty());
    }

    #[test]
    fn a_node_that_the_card_has_and_nobody_knows_of_here_is_told_anew() {
        let went = enters_where(&[1, 2, 3, 9], &[]);
        assert_eq!(went, (true, vec![1, 2, 3, 9], vec![1, 2, 3, 9]));
    }

    #[test]
    fn a_card_that_has_no_room_for_a_node_gets_it_by_one_that_goes() {
        // Drivers say so by different errors, two of which could be a lost answer.
        for full in [libc::ENOSPC, libc::EINVAL, libc::ENOBUFS, libc::ENOMEM] {
            let (went, known, card) = enters(&[("tell", full, false)]);
            assert!(
                went && known.len() == 3 && !known.contains(&1),
                "{full}: {known:?}"
            );
            assert_eq!(card, [2, 3, 9]);
        }
        // One goes and no more.
        let twice = [("tell", libc::ENOSPC, false), ("tell", libc::ENOSPC, false)];
        let (went, _, card) = enters(&twice);
        assert_eq!((went, card), (false, vec![2, 3]));
    }

    #[test]
    fn a_node_that_never_goes_doesn_t_keep_its_place_while_the_others_are_in_use() {
        let node = |n: u8| Address([2, 0, 0, 0, 0, n]);
        let mut known: Vec<_> = (1..=3)
            .map(|n| Known::new(node(n), n.into(), n.into(), 7))
            .collect();
        let flights = Flights::default();
        leave(&mut known, 1, |_| Err(io::ErrorKind::TimedOut.into())).unwrap_err();
        known.iter_mut().skip(1).for_each(|k| k.used = 100);
        assert_eq!(makes_room(&mut known, &flights), Some(2), "one goes first");
        assert_eq!(makes_room(&mut known, &flights), Some(1), "then it is told");
    }

    #[test]
    fn a_node_that_is_not_there_gets_few_frames() {
        let mut node = Known::new(Address([0; 6]), 1, 1, 0);
        (node.misses, node.late) = (0, false);
        let mut go = |from: u64, heard: bool| {
            let mut sent = 0;
            for now in (from..from + 10_000_000).step_by(1_000) {
                if node.answers(now) {
                    sent += 1;
                    node.outcome(heard);
                }
            }
            sent
        };
        assert_eq!(go(1_000_000, false), u32::from(MISSES) + 50);
        // The next that is due finds it, and all go from then on.
        assert!(go(11_000_000, true) > 9_700);
        assert_eq!(go(21_000_000, false), u32::from(MISSES) + 50);
        node.heard();
        assert!(node.answers(31_000_000), "one for each that is heard of it");
        node.outcome(false);
        assert!(!node.answers(31_000_001));
    }

    #[test]
    fn a_made_up_address_is_one_a_guest_may_have() {
        let (a, b) = (random().unwrap(), random().unwrap());
        assert_ne!(a, b);
        assert!(crate::gate::is_guests(a, &[]) && crate::gate::is_guests(b, &[]));
    }

    #[test]
    fn what_a_driver_is_not_made_for_never_reaches_the_card() {
        let [own, node, other] = [1, 2, 3].map(|last| Address([2, 0, 0, 0, 0, last]));
        let (packets, card) = std::os::unix::net::UnixDatagram::pair().unwrap();
        card.set_nonblocking(true).unwrap();
        let (radio, packets) = (Radio::made_up(own, node), Packets::made_up(packets));
        for (to, goes) in [(node, true), (other, false)] {
            let frame = write_data(to, own, 0, &[0x60; 40]);
            let sent = radio.send(&packets, &frame, &radiotap::for_one(&frame));
            let came = card.recv(&mut [0; 256]).is_ok();
            assert_eq!((sent.is_ok(), came), (goes, goes), "{to:?}");
        }
    }

    /// Off channel 6 the rules of the place may keep the card from sending there.
    #[test]
    fn a_card_with_no_word_of_a_question_is_silent_there_but_not_on_channel_6() {
        let [own, nobody] = [1, 2].map(|last| Address([2, 0, 0, 0, 0, last]));
        for (at, mute) in [((44, 5220), Some(LeftOut::Silent)), ((6, 2437), None)] {
            let mut radio = Radio::made_up(own, nobody);
            radio.at = at;
            radio.asks = Some(nobody);
            radio.has(None, write_data(nobody, own, 0, &[0x60; 40]), 0, 0);
            radio.count_the_lost(1_000_000);
            assert_eq!(radio.mute(), None, "it may still come");
            radio.count_the_lost(2_000_000);
            assert_eq!((radio.mute(), radio.asks), (mute, None), "{at:?}");
        }
    }

    #[test]
    fn the_host_comes_first_as_long_as_its_connection_has_no_count() {
        let [own, node] = [1, 2].map(|last| Address([2, 0, 0, 0, 0, last]));
        let mut radio = Radio::made_up(own, node);
        // As one that has just gone, or has another name now.
        radio.own = vec!["rvg-not-there".into()];
        for now in (0..2_000_000).step_by(20_000) {
            radio.shares(now);
            assert!(radio.busy.is(now), "at {now}");
        }
    }

    /// One that comes back is told to the card anew, and gets one frame until it acknowledges it.
    #[test]
    fn a_node_whose_frame_the_card_never_spoke_of_is_forgotten() {
        let [own, node] = [1, 2].map(|last| Address([2, 0, 0, 0, 0, last]));
        let mut radio = Radio::made_up(own, node);
        radio.has(None, write_data(node, own, 0, &[0x60; 40]), 0, 0);
        radio.count_the_lost(1_000_000);
        assert_eq!(radio.known.len(), 1);
        radio.count_the_lost(2_000_000);
        assert_eq!(radio.known.len(), 0);
    }

    /// A card may know fewer nodes than a guest's end keeps, and refuses the next one.
    #[test]
    fn a_card_that_refuses_a_node_forgets_the_oldest_for_it() {
        let [own, node, other] = [1, 2, 3].map(|last| Address([2, 0, 0, 0, 0, last]));
        let mut radio = Radio::made_up(own, node);
        assert!(radio.know(other, 0).is_err(), "this one refuses all");
        assert_eq!(radio.known.len(), 0);
    }

    /// The card is on all of the connection's channel then, and may not begin to send on each part.
    #[test]
    fn the_link_leaves_its_channel_once_the_connection_there_is_wider() {
        let [own, node] = [1, 2].map(|last| Address([2, 0, 0, 0, 0, last]));
        let mut radio = Radio::made_up(own, node);
        (radio.at, radio.card) = ((44, 5220), Card::made_up(2, &[5220]));
        let one = |index, kind, parts: &[u32]| Interface {
            index: Some(index),
            name: format!("made-up{index}"),
            kind,
            card: radio.card.number,
            device: 0,
            on: vec![5220],
            parts: parts.iter().map(|part| (5220, *part)).collect(),
            width: crate::shown::Width::Other,
            network: crate::card::Name::default(),
        };
        let links = [1, 2].map(|index| one(index, LISTENER, &[5220]));
        let narrow = [&links[..], &[one(3, STATION, &[5220])]].concat();
        let wide = [&links[..], &[one(3, STATION, &[5180, 5200, 5220, 5240])]].concat();
        for (there, mute) in [(narrow, None), (wide, Some(LeftOut::Wide))] {
            assert_eq!(radio.stands_by(Some(&there), 0), Ok(()));
            assert_eq!(radio.mute(), mute);
        }
    }

    /// A node that gets 802.11n at 65 Mbit/s from a card that sends one frame after the other: each is
    /// charged for as it was sent, and counted on as the last ones went.
    #[test]
    fn a_fast_node_s_data_is_charged_for_at_its_own_rate() {
        let [own, node] = [1, 2].map(|last| Address([2, 0, 0, 0, 0, last]));
        // How many bytes go in a second, and whether the host uses its connection meanwhile.
        let sends = |head: &[u8], alone: bool| {
            let mut radio = Radio::made_up(own, node);
            radio.pace.share.is_alone(alone);
            let (mut now, mut free, mut sent, mut with_card) = (0, 0, 0, VecDeque::new());
            let bytes = write_data(node, own, 0, &[0x60; 1400]);
            while now < 1_000_000 {
                while radio.takes(node) {
                    let frame = Frame {
                        number: 0,
                        one: true,
                        bytes: bytes.clone(),
                        lasts: 0,
                        waited: Waited::default(),
                    };
                    let turn = radio.pace.given(frame, true, radio.kbits(node), now);
                    let Turn::Now(frame) = turn else {
                        while radio.pace.next(|_| true, |_| UNKNOWN, u64::MAX).is_some() {}
                        break;
                    };
                    radio.has(None, frame.bytes, frame.lasts, now);
                    // With the pauses and the acknowledgement, 330 us at 65 Mbit/s.
                    free = now.max(free) + 330;
                    with_card.push_back(free);
                }
                now += 10;
                while with_card.pop_front_if(|out| *out <= now).is_some() {
                    let got = [head, &bytes].concat();
                    let got = radiotap::read(&got).unwrap();
                    assert!(got.sent == Some(true) && radio.outcome(&got, now).is_some());
                    sent += bytes.len();
                }
            }
            sent * 8 / 1_000_000
        };
        // The transmit flags, no retry, and 802.11n's MCS 7 with all known.
        let there: u32 = 1 << 15 | 1 << 17 | 1 << 19;
        let ht = [
            &[0, 0, 14, 0][..],
            &there.to_le_bytes(),
            &[0, 0, 0, 7, 0, 7],
        ]
        .concat();
        let (alone, beside) = (sends(&ht, true), sends(&ht, false));
        assert!(
            alone >= 29 && (16..=18).contains(&beside),
            "{alone} and {beside} Mbit/s"
        );
    }
}
