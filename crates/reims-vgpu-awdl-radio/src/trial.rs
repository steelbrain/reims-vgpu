//! One try of a card nobody asked before: the link's two interfaces beside the host's connection, a
//! few frames, and everything given back. No driver says whether its card can do this, and one that
//! can't may stop altogether, so the card is asked for a scan at the end, which one that works
//! always answers.
//!
//! A try shows that the driver takes the link and that the host's connection stands it. Whether
//! other nodes hear the frames it can't show, with none there: a card may drop frames for all and
//! call them sent, and the time a driver says it has spent sending tells nothing either (one card's
//! stood still over 40 such frames that were all heard). So a card is refused for what its driver
//! refuses, and for good for the connection it costs, for its stops, and for nothing else.
//!
//! A card whose driver was not shown to keep a connection beside the link ([`crate::shown`]) is tried
//! only while the computer uses it for nothing.

use std::io;
use std::thread::sleep;
use std::time::Duration;

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::frame::{begin_body, write_action, write_data};

use crate::card::{Card, Interface, STATION};
use crate::ends::end;
use crate::host::{self, Seat};
use crate::joins::{self, Sign};
use crate::kernel::{self, Wifi};
use crate::memory::Found;
use crate::netlink::Socket;
use crate::packet::{LONGEST, Packets};
use crate::radio::{Fell, Place, Radio, connected, random};
use crate::radiotap;
use crate::serve::{self, now};

/// How long the frames may take to come back with their outcomes.
const FRAMES: Duration = Duration::from_secs(3);
/// How long the interfaces stay after that: a connection takes a while to be found lost, and a card
/// may stop only then.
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
    /// It answers nothing any more, each time it is asked.
    Hung,
    /// Its driver started it again from nothing: it stopped, and works now.
    Again,
    /// Something else is in the way of an answer.
    Unknown,
    /// The host joins a network with it, or is about to, so it isn't asked.
    Joins,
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
/// `station`, whose results no one reads. It waits for a card that is starting again. A join that
/// `events` tell of comes first.
pub fn after(
    seat: &Seat,
    card: &Card,
    station: Option<&Interface>,
    mhz: u32,
    events: Option<&Socket>,
) -> After {
    let end = serve::after(RECOVERS);
    loop {
        let after = look(seat, card, station, mhz, events);
        if !matches!(after, After::Down | After::Hung | After::Unknown) || now() >= end {
            return after;
        }
        sleep(Duration::from_millis(300));
    }
}

/// Whether the `events` that wait tell that the interface numbered `station` joins a network, or is
/// about to.
pub fn joins(events: &Socket, station: u32) -> bool {
    let mut joins = false;
    events.take(|event| {
        let sign = joins::sign(event).filter(|(_, interface, _)| *interface == station);
        joins |= sign.is_some_and(|(_, _, sign)| sign != Sign::Searched);
    });
    joins
}

fn look(
    seat: &Seat,
    card: &Card,
    station: Option<&Interface>,
    mhz: u32,
    events: Option<&Socket>,
) -> After {
    if !seat.there() {
        return After::Gone;
    }
    if seat.off() {
        return After::Off;
    }
    let cards = Wifi::new().and_then(|mut wifi| Ok((wifi.cards()?, wifi)));
    let (cards, mut wifi) = match cards {
        Ok(got) => got,
        Err(e) if passes(&e) => return After::Unknown,
        Err(_) => return After::Hung,
    };
    match seat.number() {
        Some(n) if n != card.number => return After::Again,
        Some(n) if cards.iter().any(|c| c.number == n) => {}
        _ => return After::Hung,
    }
    let Some((name, index)) = station.and_then(|s| Some((&s.name, s.index?))) else {
        return After::Works;
    };
    if !host::up(name) {
        return After::Down;
    }
    if events.is_some_and(|events| joins(events, index)) {
        return After::Joins;
    }
    match wifi.scan(index, mhz, SCAN) {
        Ok(()) => After::Works,
        // It is busy with another scan, or with joining a network.
        Err(e) if e.raw_os_error() == Some(libc::EBUSY) => After::Works,
        // It took the question, and didn't end what it was asked for.
        Err(e) if e.kind() == io::ErrorKind::TimedOut => After::Hung,
        Err(e) if passes(&e) => After::Unknown,
        Err(_) => After::Hung,
    }
}

/// Why a card couldn't be tried to the end.
enum Failed {
    /// Nothing that says something about the card, in words.
    Passing(String),
    /// The card, or its driver, doesn't take it.
    Card(io::Error),
}

impl From<io::Error> for Failed {
    fn from(e: io::Error) -> Failed {
        if passes(&e) {
            Failed::Passing(e.to_string())
        } else {
            Failed::Card(e)
        }
    }
}

/// Sends frames for all and for a node that isn't there beside the connection, and waits for the
/// outcome of one for the node, as not every driver tells that of a group's.
fn frames(place: Place, packets: &Packets) -> Result<Found, Failed> {
    let (own, nobody) = (random()?, random()?);
    let (antennas, mhz) = (place.card.antennas, place.mhz);
    let mut radio = Radio::make(place, own, packets, 0)?;
    radio.know(nobody, 0)?;
    // The version of the link's and the kind of a node, which every node's frame has.
    let body = [begin_body(0), vec![0x15, 2, 0, 0x34, 1]].concat();
    let all = write_action(Address::ALL, own, &body);
    let group = radiotap::for_all(&all, antennas, mhz);
    let mut taken = true;
    for number in 0..4 {
        let one = write_data(nobody, own, number, &[0x60; 40]);
        let whole = radiotap::for_one(&one);
        taken &= radio.send(packets, &all, &group).is_ok();
        taken &= radio.send(packets, &one, &whole).is_ok();
        radio.has(Some(number.into()), one, 0);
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
    let stood = serve::after(STANDS);
    if came {
        sleep(stood.saturating_duration_since(now()));
    }
    let stands = radio.stands(0);
    radio.end();
    judged(stands, came)
}

/// What a try found, whose link `stands` at its end or not, and of whose frames a word `came` or not.
fn judged(stands: Result<(), Fell>, came: bool) -> Result<Found, Failed> {
    match stands {
        // The host's connection moved, or the kernel has no word: that is not the card's fault.
        Err(why @ (Fell::Channel | Fell::Unknown)) => Err(Failed::Passing(why.to_string())),
        // Someone may have taken the interfaces away, or the driver did.
        Err(Fell::Stopped | Fell::Nowhere) => Ok(Found::Silent),
        Err(Fell::Connection) => Ok(Found::Lost),
        Ok(()) if !came => Ok(Found::Silent),
        Ok(()) => Ok(Found::Can),
    }
}

/// Whether an error of the kernel's says nothing about the card: Wi-Fi that is switched off, a card
/// that has something else to do, or one that is just being taken out or started again.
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
        libc::ENODEV,
        libc::EEXIST,
        libc::ETIMEDOUT,
    ];
    match e.raw_os_error() {
        Some(e) => passing.contains(&e),
        None => matches!(
            e.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::Interrupted | io::ErrorKind::Unsupported
        ),
    }
}

/// What a try came to, as it is seen from outside it.
struct Saw {
    /// How the card is.
    after: After,
    /// Whether its driver left what a crash leaves.
    crashed: bool,
    /// Whether the host's connection is gone, or was for some seconds, and whether one side chose
    /// that.
    lost: bool,
    chosen: bool,
}

/// What `saw` says against the card, or why it says nothing. None where the frames have the word.
fn verdict(saw: &Saw) -> Option<Result<Found, String>> {
    let left = || Err("the computer's connection ended meanwhile".into());
    Some(match saw.after {
        After::Off => Err("Wi-Fi was switched off".into()),
        After::Gone => Err("the card was taken out".into()),
        After::Again => Ok(Found::Lost),
        _ if saw.crashed => Ok(Found::Lost),
        After::Hung => Ok(Found::Hung),
        After::Down | After::Works | After::Joins
            if saw.chosen && (saw.lost || saw.after == After::Down) =>
        {
            left()
        }
        After::Down => Ok(Found::Lost),
        After::Unknown => Err("the card couldn't be asked whether it still works".into()),
        After::Works | After::Joins if saw.lost => Ok(Found::Lost),
        After::Joins => Err("the computer joins a network".into()),
        After::Works => return None,
    })
}

/// Tries the card at `seat` in the place given. The error is why it couldn't be tried now, in words.
pub fn run(seat: &Seat, place: Place, packets: &Packets) -> Result<Found, String> {
    let (card, there, mhz) = (place.card.clone(), place.there.clone(), place.mhz);
    let own = station(&card, &there);
    let (dumps, events) = (seat.dumps(), kernel::events().ok());
    let joins = kernel::events().ok();
    let sent = frames(place, packets);
    let after = after(seat, &card, own.as_ref(), mhz, joins.as_ref());
    let there_now = Wifi::new().and_then(|mut wifi| wifi.interfaces());
    let gone = connected(&card, &there) && there_now.is_ok_and(|now| !connected(&card, &now));
    let mut chosen = false;
    if let Some(events) = events {
        events.take(|event| {
            chosen = end(event)
                .filter(|e| e.card == card.number)
                .map_or(chosen, |e| e.chosen);
        });
    }
    let saw = Saw {
        after,
        crashed: !seat.dumps().is_subset(&dumps),
        lost: gone || matches!(sent, Ok(Found::Lost)),
        chosen,
    };
    if let Some(verdict) = verdict(&saw) {
        return verdict;
    }
    match sent {
        Ok(found) => Ok(found),
        Err(Failed::Passing(why)) => Err(why),
        Err(Failed::Card(e)) => {
            log::warn!("the Wi-Fi card doesn't take the direct link: {e}");
            Ok(Found::Cannot)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_that_stops_or_costs_the_connection_is_told_from_a_user_who_leaves() {
        let of = |after, crashed, lost, chosen| {
            let saw = Saw {
                after,
                crashed,
                lost,
                chosen,
            };
            verdict(&saw).map(Result::ok)
        };
        // The driver starts the card again, which ends the connection as a user who leaves does.
        for (crashed, lost, chosen) in [(false, true, true), (true, true, true)] {
            let again = of(After::Again, crashed, lost, chosen);
            assert_eq!(again, Some(Some(Found::Lost)));
        }
        // Its crash was mended within the connection.
        for after in [After::Works, After::Hung, After::Unknown] {
            assert_eq!(of(after, true, false, false), Some(Some(Found::Lost)));
        }
        assert_eq!(of(After::Hung, false, true, true), Some(Some(Found::Hung)));
        // Nobody chose the end.
        assert_eq!(
            of(After::Works, false, true, false),
            Some(Some(Found::Lost))
        );
        assert_eq!(of(After::Down, false, true, false), Some(Some(Found::Lost)));
        // Somebody did, or switched Wi-Fi off, or took the card out.
        assert_eq!(of(After::Works, false, true, true), Some(None));
        assert_eq!(of(After::Down, false, true, true), Some(None));
        assert_eq!(of(After::Off, false, true, false), Some(None));
        assert_eq!(of(After::Gone, true, true, false), Some(None));
        // Another access point's, by the computer's choice.
        assert_eq!(of(After::Works, false, false, true), None);
        assert_eq!(of(After::Works, false, false, false), None);
        // The computer joins again, or for the first time.
        assert_eq!(
            of(After::Joins, false, true, false),
            Some(Some(Found::Lost))
        );
        for (lost, chosen) in [(true, true), (false, true), (false, false)] {
            assert_eq!(of(After::Joins, false, lost, chosen), Some(None));
        }
    }

    #[test]
    fn an_error_that_passes_is_not_the_card_s() {
        let of = |e| passes(&io::Error::from_raw_os_error(e));
        assert!(of(libc::EBUSY) && of(libc::ERFKILL) && of(libc::ENODEV) && of(libc::EEXIST));
        assert!(!of(libc::EOPNOTSUPP) && !of(libc::EIO) && !of(libc::EINVAL));
        // No answer of the kernel's in time, and a scan that something else ended.
        assert!(passes(&io::ErrorKind::TimedOut.into()));
        assert!(passes(&io::ErrorKind::Interrupted.into()));
        // A kernel without what closes the link's interface to the host.
        assert!(passes(&io::ErrorKind::Unsupported.into()));
        assert!(!passes(&io::ErrorKind::InvalidData.into()));
    }

    #[test]
    fn a_card_that_says_nothing_of_its_frames_or_ends_the_link_is_found_silent() {
        let of = |stands, came| judged(stands, came).ok();
        assert_eq!(of(Ok(()), true), Some(Found::Can));
        for (stands, came) in [
            (Ok(()), false),
            (Err(Fell::Stopped), true),
            (Err(Fell::Stopped), false),
            (Err(Fell::Nowhere), true),
        ] {
            assert_eq!(of(stands, came), Some(Found::Silent), "{stands:?}, {came}");
        }
        assert_eq!(of(Err(Fell::Connection), true), Some(Found::Lost));
        // What the host did meanwhile is no finding about the card.
        for passes in [Fell::Channel, Fell::Unknown] {
            assert_eq!(of(Err(passes), false), None, "{passes:?}");
        }
    }
}
