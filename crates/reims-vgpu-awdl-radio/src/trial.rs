//! One try of a card nobody asked before: the link's two interfaces beside the host's connection, a
//! few frames, and everything given back. No driver says whether its card can do this, and one that
//! can't may stop altogether, so the card is asked for a scan at the end, which one that works
//! always answers.
//!
//! A try shows that frames go out and that the host's connection stands it. That another node's
//! frames are heard and acknowledged it can't show, with no other node there.

use std::io;
use std::thread::sleep;
use std::time::Duration;

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::frame::{begin_body, write_action, write_data};

use crate::card::{Card, Interface, STATION};
use crate::host::{self, Seat};
use crate::kernel::Wifi;
use crate::memory::Found;
use crate::packet::{LONGEST, Packets};
use crate::radio::{Place, Radio, connected};
use crate::radiotap;
use crate::serve::{self, now};

/// How long the frames may take to come back with their outcomes.
const FRAMES: Duration = Duration::from_secs(3);
/// How long the interfaces stay beside a connection, which takes a while to be found lost.
const STANDS: Duration = Duration::from_secs(3);
/// How long a card that doesn't answer may take to come back to itself: a driver starts one that
/// stopped again.
const RECOVERS: Duration = Duration::from_secs(5);
/// The longest a scan of one channel is waited for.
const SCAN: Duration = Duration::from_secs(3);

/// What a card is once it was used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum After {
    /// It works, or nothing says otherwise.
    Works,
    /// Its interface was up, and is down with no switch off.
    Down,
    /// It answers nothing any more.
    Hung,
    /// Wi-Fi was switched off.
    Off,
    /// It was taken out of the computer.
    Gone,
}

/// The host's own interface on `card`, where it is up.
pub fn station(card: &Card, there: &[Interface]) -> Option<Interface> {
    let mut of = there.iter().filter(|i| i.card == card.number);
    of.find(|i| i.kind == STATION && host::up(&i.name)).cloned()
}

/// Asks the card at `seat` whether it still works, by a scan of the channel at `mhz` on the host's
/// `station`, whose results no one reads. It waits for a card that is starting again.
pub fn after(seat: &Seat, card: &Card, station: Option<&Interface>, mhz: u32) -> After {
    let end = serve::after(RECOVERS);
    loop {
        let after = look(seat, card, station, mhz);
        if !matches!(after, After::Down | After::Hung) || now() >= end {
            return after;
        }
        sleep(Duration::from_millis(300));
    }
}

fn look(seat: &Seat, card: &Card, station: Option<&Interface>, mhz: u32) -> After {
    if !seat.there() {
        return After::Gone;
    }
    if seat.off() {
        return After::Off;
    }
    let cards = Wifi::new().and_then(|mut wifi| Ok((wifi.cards()?, wifi)));
    let Ok((cards, mut wifi)) = cards else {
        return After::Hung;
    };
    // A driver that started its card again from nothing gives it another number.
    if Seat::of(card.number).is_none_or(|s| s.name != seat.name)
        || cards.iter().all(|c| c.number != card.number)
    {
        return After::Hung;
    }
    let Some((name, index)) = station.and_then(|s| Some((&s.name, s.index?))) else {
        return After::Works;
    };
    if !host::up(name) {
        return After::Down;
    }
    match wifi.scan(index, mhz, SCAN) {
        Ok(()) => After::Works,
        // It is busy with another scan, or with joining a network.
        Err(e) if e.raw_os_error() == Some(libc::EBUSY) => After::Works,
        Err(_) => After::Hung,
    }
}

/// An address of no device's, for one try.
fn random() -> io::Result<Address> {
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

/// Sends frames for all and for a node that isn't there, and says whether they went: whether the
/// outcome of one for the node came, as not every driver tells that of a group's.
fn frames(place: Place, packets: &Packets) -> io::Result<bool> {
    let (own, nobody) = (random()?, random()?);
    let beside = connected(&place.card, &place.there);
    let mut radio = Radio::make(place, own, packets, 0)?;
    radio.know(nobody, 0)?;
    // The version of the link's and the kind of a node, which every node's frame has.
    let body = [begin_body(0), vec![0x15, 2, 0, 0x34, 1]].concat();
    let group = radiotap::write(&write_action(Address::ALL, own, &body), true);
    let mut taken = true;
    for number in 0..4 {
        let one = write_data(nobody, own, number, &[0x60; 40]);
        taken &= packets.send(&group) && packets.send(&radiotap::write(&one, false));
        radio.flights.add(number.into(), one, 0);
    }
    let end = serve::after(FRAMES);
    let mut buffer = [0; LONGEST];
    let mut came = false;
    while taken && !came && now() < end {
        if let Some(got) = packets.next(&mut buffer) {
            let got = radiotap::read(got).filter(|g| g.sent.is_some());
            came = got.and_then(|g| radio.flights.back(g.frame)).is_some();
        } else {
            sleep(Duration::from_millis(5));
        }
    }
    if came && beside {
        sleep(STANDS);
    }
    let stands = radio.stands(0).is_ok();
    radio.end();
    Ok(came && stands)
}

/// Whether an error of the kernel's says nothing about the card: Wi-Fi that is switched off, or a
/// card that has something else to do.
fn passes(e: &io::Error) -> bool {
    let passing = [
        libc::EBUSY,
        libc::ERFKILL,
        libc::ENETDOWN,
        libc::EINTR,
        libc::EAGAIN,
        libc::ENOMEM,
        libc::EPERM,
        libc::EACCES,
    ];
    e.raw_os_error().is_some_and(|e| passing.contains(&e))
}

/// Tries the card at `seat` in the place given. The error is why it couldn't be tried now, in words.
pub fn run(seat: &Seat, place: Place, packets: &Packets) -> Result<Found, String> {
    let (card, there, mhz) = (place.card.clone(), place.there.clone(), place.mhz);
    let own = station(&card, &there);
    let sent = frames(place, packets);
    match after(seat, &card, own.as_ref(), mhz) {
        After::Off => return Err("Wi-Fi was switched off".into()),
        After::Gone => return Err("the card was taken out".into()),
        After::Hung => return Ok(Found::Hung),
        After::Down => return Ok(Found::Lost),
        After::Works => {}
    }
    let there_now = Wifi::new().and_then(|mut wifi| wifi.interfaces());
    if connected(&card, &there) && there_now.is_ok_and(|now| !connected(&card, &now)) {
        return Ok(Found::Lost);
    }
    match sent {
        Ok(true) => Ok(Found::Can),
        Ok(false) => Ok(Found::Cannot),
        Err(e) if passes(&e) => Err(e.to_string()),
        Err(e) => {
            log::warn!("the Wi-Fi card doesn't take the direct link: {e}");
            Ok(Found::Cannot)
        }
    }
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

    #[test]
    fn an_error_that_passes_is_not_the_card_s() {
        let of = |e| passes(&io::Error::from_raw_os_error(e));
        assert!(of(libc::EBUSY) && of(libc::ERFKILL));
        assert!(!of(libc::EOPNOTSUPP) && !of(libc::EIO) && !of(libc::EINVAL));
        assert!(!passes(&io::ErrorKind::TimedOut.into()));
    }
}
