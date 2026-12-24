//! One try of a card nobody asked before: the link's two interfaces beside the host's connection, a
//! few frames, and everything given back. No driver says whether its card can do this, and one that
//! can't may stop altogether, so the card is asked for a scan at the end, which one that works
//! always answers.
//!
//! A try shows that frames go out and that the host's connection stands it. Whether those for all
//! went, no outcome says: a card may drop them and call them sent. The time that the card has spent
//! sending does say it, where its driver counts that. That another node's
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
use crate::radio::{Fell, Place, Radio, connected, random};
use crate::radiotap;
use crate::serve::{self, now};

/// How long the frames may take to come back with their outcomes.
const FRAMES: Duration = Duration::from_secs(3);
/// How long the interfaces stay beside a connection, which takes a while to be found lost.
const STANDS: Duration = Duration::from_secs(3);
/// The frames by which the card's time is looked at: how many go one after the other, how far
/// apart, how long each is, and how long a card has for them, which may keep those for all until a
/// beacon.
const MANY: u16 = 14;
const APART: Duration = Duration::from_millis(10);
const LONG: usize = 1400;
const WINDOW: Duration = Duration::from_millis(350);
/// The least time, in milliseconds, that sending them takes: half of what they take at 12 Mbit/s.
const LEAST: u64 = 6;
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
        if !matches!(after, After::Down | After::Hung | After::Unknown) || now() >= end {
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

/// What the card sent for in the same time with nothing to send, with action frames for all, and
/// with frames for one node, in milliseconds.
#[derive(Debug, Default)]
struct Sent {
    nothing: Vec<u64>,
    action: Vec<u64>,
    one: u64,
}

impl Sent {
    /// Whether the action frames for all go out, by which nodes find each other. None where nothing
    /// says so: a count that frames for one node don't move says nothing of those for all. Data for
    /// all doesn't count, as it goes to each node by itself ([`crate::near`]).
    fn goes_out(&self) -> Option<bool> {
        // The one in the middle, as the host's own frames count too.
        let middle = |of: &[u64]| {
            let mut of = of.to_vec();
            of.sort_unstable();
            of.get(of.len() / 2).copied().unwrap_or(0)
        };
        let least = middle(&self.nothing).saturating_add(LEAST);
        if middle(&self.action) >= least {
            return Some(true);
        }
        (self.one >= least).then_some(false)
    }
}

/// Looks at how long the card sends for with frames for all and for `nobody`. None where its driver
/// doesn't say.
fn time(radio: &mut Radio, packets: &Packets, nobody: Address) -> Option<Sent> {
    let own = radio.address;
    // Of no maker's kind, and no packet: a node that hears them leaves them.
    let action = [&[127, 2, 0, 0][..], &[0; LONG]].concat();
    let action = radiotap::write(&write_action(Address::ALL, own, &action), true);
    let one = radiotap::write(&write_data(nobody, own, 0, &[0; LONG]), false);
    let mut window = |frame: Option<&[u8]>| {
        let end = serve::after(WINDOW);
        let before = radio.sent_for()?;
        for _ in 0..MANY {
            if let Some(frame) = frame {
                packets.send(frame);
            }
            sleep(APART);
        }
        sleep(end.saturating_duration_since(now()));
        Some(radio.sent_for()?.saturating_sub(before))
    };
    let mut sent = Sent::default();
    for _ in 0..3 {
        sent.nothing.push(window(None)?);
        sent.action.push(window(Some(&action))?);
    }
    // Last, as a card tries each of these for long.
    sent.one = window(Some(&one))?;
    log::info!("the Wi-Fi card sent for, in ms in {WINDOW:?} each: {sent:?}");
    Some(sent)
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

/// Sends frames for all and for a node that isn't there, and says what the card can: whether the
/// outcome of one for the node came, as not every driver tells that of a group's, and whether those
/// for all go out.
fn frames(place: Place, packets: &Packets) -> Result<Found, Failed> {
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
        radio.flights.add(Some(number.into()), one, 0);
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
    // Asked twice before it is no: the host may have sent much just then.
    let mut goes = || time(&mut radio, packets, nobody)?.goes_out();
    let unheard = came && goes() == Some(false) && goes() == Some(false);
    if came && beside {
        sleep(stood.saturating_duration_since(now()));
    }
    let stands = radio.stands(0);
    radio.end();
    match stands {
        // The host's connection moved, or the kernel has no word: that is not the card's fault.
        Err(why @ (Fell::Channel | Fell::Unknown)) => Err(Failed::Passing(why.to_string())),
        Err(Fell::Connection) => Ok(Found::Lost),
        Err(Fell::Stopped) => Ok(Found::Cannot),
        Ok(()) if !came => Ok(Found::Cannot),
        Ok(()) if unheard => Ok(Found::Unheard),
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

/// Tries the card at `seat` in the place given. The error is why it couldn't be tried now, in words.
pub fn run(seat: &Seat, place: Place, packets: &Packets) -> Result<Found, String> {
    let (card, there, mhz) = (place.card.clone(), place.there.clone(), place.mhz);
    let own = station(&card, &there);
    let sent = frames(place, packets);
    match after(seat, &card, own.as_ref(), mhz) {
        After::Off => return Err("Wi-Fi was switched off".into()),
        After::Gone => return Err("the card was taken out".into()),
        After::Unknown => return Err("the card couldn't be asked whether it still works".into()),
        After::Hung => return Ok(Found::Hung),
        After::Down | After::Again => return Ok(Found::Lost),
        After::Works => {}
    }
    let there_now = Wifi::new().and_then(|mut wifi| wifi.interfaces());
    if connected(&card, &there) && there_now.is_ok_and(|now| !connected(&card, &now)) {
        return Ok(Found::Lost);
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
    fn action_frames_for_all_that_take_no_time_do_not_go_out() {
        let goes = |nothing: [u64; 3], action: [u64; 3], one| {
            let (nothing, action) = (nothing.into(), action.into());
            let sent = Sent {
                nothing,
                action,
                one,
            };
            sent.goes_out()
        };
        let (none, some) = ([0, 1, 0], [13, 14, 13]);
        assert_eq!(goes(none, some, 90), Some(true));
        assert_eq!(goes(none, none, 90), Some(false));
        assert_eq!(goes(none, none, 1), None, "a count that stands");
        // The host's own frames, all the while and for a moment.
        assert_eq!(goes([80; 3], [94; 3], 170), Some(true));
        assert_eq!(goes([80; 3], [80; 3], 170), Some(false));
        assert_eq!(goes([0, 70, 0], [0, 0, 70], 90), Some(false));
        assert_eq!(goes([0, 70, 0], some, 90), Some(true));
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
}
