//! One try of a card nobody asked before: the link's two interfaces beside the host's connection, a
//! few frames, and everything given back. No driver says whether its card can do this, and one that
//! can't may stop altogether, so the card is asked for a scan at the end, which one that works
//! always answers.
//!
//! Where the host has a connection by it, there is no scan of ours, as that takes the card off the
//! connection's channel for a moment: the card is asked for the state of the connection instead, which
//! says less, and where the driver doesn't say it either, the try has found nothing. Such a try is made up for ([`Found::Beside`]) once the host has none.
//!
//! A try shows that the driver takes the link and that the host's connection stands it. Whether
//! other nodes hear the frames it can't show, with none there: a card may drop frames for all and
//! call them sent, and the time a driver says it has spent sending tells nothing either (one card's
//! stood still over 40 such frames that were all heard). So a card is refused for what its driver
//! refuses, for good for its stops, and for nothing else. A connection that is lost meanwhile counts
//! as one that is lost right after the link came beside it does ([`Nothing::Lost`]): the network may
//! have gone by itself.
//!
//! A good card is tried again before it gets the link once more, where that ended by a fault. Nothing
//! is asked of the card as it does: the computer may be joining a network with it. Where that begins
//! during a try, the try ends at once and has found nothing.
//!
//! A card whose driver was not shown to keep a connection beside the link ([`crate::shown`]) is tried
//! only while the computer uses it for nothing.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::io;
use std::sync::Arc;
use std::thread::sleep;
use std::time::{Duration, Instant};

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::frame::{begin_body, write_action, write_data};

use crate::card::{Card, Interface, STATION};
use crate::ends::end;
use crate::host::{self, Seat};
use crate::joins;
use crate::kernel::{self, Wifi};
use crate::memory::Found;
use crate::netlink::Socket;
use crate::own_time::OwnTime;
use crate::packet::{LONGEST, Packets};
use crate::radio::{Fell, Place, Radio, connected, random};
use crate::radiotap;
use crate::serve::{self, ANSWERS, now};

/// How long the frames may take to come back with their outcomes.
const FRAMES: Duration = Duration::from_secs(3);
/// How long the interfaces stay after that: a connection takes a while to be found lost, and a card
/// may stop only then.
const STANDS: Duration = Duration::from_secs(3);
/// How long a card that doesn't answer may take to come back to itself: a driver starts one that
/// stopped again.
const RECOVERS: Duration = Duration::from_secs(5);
/// Why a try that a join ended came to nothing.
const JOINS: &str = "the computer joins a network";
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
    /// It has another number, and works: its driver started it again from nothing, or it was taken
    /// out and plugged in again.
    Again,
    /// Something else is in the way of an answer.
    Unknown,
    /// The host joins a network with it, or is about to, so it isn't asked.
    Joins,
    /// It has no connection any more, where the host had one by it.
    Apart,
    /// Wi-Fi was switched off.
    Off,
    /// It was taken out of the computer.
    Gone,
}

/// What the kernel tells of the host's Wi-Fi during a try.
pub struct Watch {
    events: Socket,
    card: u32,
    /// The try's own interfaces.
    own: Vec<u32>,
    /// Whether the host joins a network with the card, or is about to. It stays so.
    joins: bool,
    /// Whether the try has begun with the card.
    touched: bool,
    /// Whether one side chose the last end of the host's connection.
    chosen: bool,
    /// The interfaces as the try began.
    there: Vec<Interface>,
    /// The time that the try had, by which it waits for the card and is held against it.
    time: Arc<OwnTime>,
}

impl Watch {
    /// From now on, of the card with this number.
    ///
    /// # Errors
    /// The kernel's: with nothing heard of a join there is no try.
    pub fn new(card: u32) -> io::Result<Watch> {
        Ok(Watch::over(kernel::events()?, card, OwnTime::begin()?))
    }

    /// The time that the try had, for whoever waits for it.
    pub fn time(&self) -> Arc<OwnTime> {
        Arc::clone(&self.time)
    }

    fn over(events: Socket, card: u32, time: Arc<OwnTime>) -> Watch {
        Watch {
            events,
            card,
            own: Vec::new(),
            joins: false,
            touched: false,
            chosen: false,
            there: Vec::new(),
            time,
        }
    }

    /// Whether the host joins a network with the card, or is about to, as far as was told until now. It
    /// may where some of that was lost.
    fn joins(&mut self) -> bool {
        self.events.take(|event| {
            let its = |card: u32| card == self.card;
            let sign = joins::sign(event, &self.there).is_some_and(|(card, interface, sign)| {
                its(card) && !sign.is_an_end() && !self.own.contains(&interface)
            });
            self.joins |= event.is_empty() || sign;
            if let Some(end) = end(event).filter(|end| its(end.card)) {
                self.chosen = end.chosen;
            }
        });
        self.joins
    }

    /// Waits until `end`, or for a join. Whether none came.
    fn rests(&mut self, end: Instant) -> bool {
        while !self.joins() {
            let left = end.saturating_duration_since(now());
            if left.is_zero() {
                return true;
            }
            sleep(left.min(Duration::from_millis(5)));
        }
        false
    }
}

/// The host's own interface on `card`, where it is up: one with a connection, where one has.
fn station(card: &Card, there: &[Interface]) -> Option<Interface> {
    let of = |i: &&Interface| i.card == card.number && i.kind == STATION && host::up(&i.name);
    there
        .iter()
        .filter(of)
        .min_by_key(|i| i.on.is_empty())
        .cloned()
}

/// Asks the card at `seat` whether it still works, by a scan of the channel at `mhz` on the host's
/// `station`, whose results no one reads, or where the host has connections by the card by what it has of
/// those. It waits for a card that is starting again. A join comes first.
fn after(
    seat: &Seat,
    card: &Card,
    station: Option<&Interface>,
    mhz: u32,
    watch: &mut Watch,
) -> After {
    let end = watch.time.had().saturating_add(RECOVERS);
    loop {
        let after = look(seat, card, station, mhz, watch);
        if !matches!(after, After::Down | After::Hung | After::Unknown) || watch.time.had() >= end {
            return after;
        }
        sleep(Duration::from_millis(300));
    }
}

fn look(
    seat: &Seat,
    card: &Card,
    station: Option<&Interface>,
    mhz: u32,
    watch: &mut Watch,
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
    if watch.joins() {
        return After::Joins;
    }
    let Some(station) = station else {
        return After::Works;
    };
    if !host::up(&station.name) {
        return After::Down;
    }
    asks(&mut wifi, card, station, mhz, watch)
}

/// Has the `card` do something for the host, whose `station` was there as the try began, and says how it
/// is by that. A scan is for a card with no connection now, whichever interface that would be of. What the
/// kernel can't say of a connection is no word against the card, and none for it.
fn asks(wifi: &mut Wifi, card: &Card, station: &Interface, mhz: u32, watch: &mut Watch) -> After {
    let Ok(there) = wifi.interfaces() else {
        return After::Unknown;
    };
    if connected(card, &there) {
        let of = |i: &&Interface| i.card == card.number && i.kind == STATION && !i.on.is_empty();
        for index in there.iter().filter(of).map(|i| i.index) {
            if watch.joins() {
                return After::Joins;
            }
            let its = index.and_then(|index| wifi.joined(index).ok()?);
            if its.and_then(|its| its.let_in) != Some(true) {
                return After::Unknown;
            }
        }
        return After::Works;
    }
    let Some(index) = station.index.filter(|_| station.on.is_empty()) else {
        return After::Apart;
    };
    match wifi.scan(index, mhz, SCAN, || watch.joins()) {
        Ok(true) => After::Works,
        Ok(false) => After::Joins,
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
fn frames(place: Place, packets: &Packets, watch: &mut Watch) -> Result<Found, Failed> {
    let (own, nobody) = (random()?, random()?);
    let (antennas, mhz) = (place.card.antennas, place.mhz);
    if watch.joins() {
        return Err(Failed::Passing(JOINS.into()));
    }
    watch.touched = true;
    let radio = Radio::make(place, own, packets, 0, || watch.joins())?;
    let Some(mut radio) = radio else {
        return Err(Failed::Passing(JOINS.into()));
    };
    watch.own = radio.its_own().to_vec();
    radio.know(nobody, 0)?;
    // The version of the link's and the kind of a node, which every node's frame has.
    let body = [begin_body(0), vec![0x15, 2, 0, 0x34, 1]].concat();
    let all = write_action(Address::ALL, own, &body);
    let group = radiotap::for_all(&all, antennas, mhz);
    let mut taken = true;
    for number in 0..4 {
        // Nothing goes out any more once the host needs the card.
        if watch.joins() {
            break;
        }
        let one = write_data(nobody, own, number, &[0x60; 40]);
        let whole = radiotap::for_one(&one);
        taken &= radio.send(packets, &all, &group).is_ok();
        taken &= radio.send(packets, &one, &whole).is_ok();
        radio.has(Some(number.into()), one, 0, 0);
    }
    // The outcomes wait for a try that the computer held up.
    let end = watch.time.had().saturating_add(FRAMES);
    let mut buffer = [0; LONGEST];
    let mut came = false;
    while taken && !came && watch.time.had() < end && !watch.joins() {
        if let Some(got) = packets.next(&mut buffer) {
            let got = radiotap::read(got).filter(|g| g.sent.is_some());
            came = got.and_then(|g| radio.flights.back(g.frame)).is_some();
        } else {
            sleep(Duration::from_millis(5));
        }
    }
    if came {
        watch.rests(serve::after(STANDS));
    }
    // Where the host waits for the card, the kernel isn't asked how the link is.
    let stands = (!watch.joins()).then(|| radio.stands(0));
    radio.end();
    let Some(stands) = stands else {
        return Err(Failed::Passing(JOINS.into()));
    };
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
    /// Whether the host joins a network, or was about to at any time of the try.
    joins: bool,
    /// Whether the try had begun with the card.
    touched: bool,
}

impl Saw {
    /// Whether the host joined a network meanwhile, or somebody ended its connection, switched Wi-Fi off
    /// or took the card out: that may hold a try up, whatever the card.
    fn is_the_host_s(&self) -> bool {
        self.joins || self.chosen || matches!(self.after, After::Off | After::Gone)
    }
}

/// Why a try has found nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Nothing {
    /// The card couldn't be tried now, for this reason.
    Now(String),
    /// It took so long that the card must have held a command up, and came to nothing for this reason.
    Held(String),
    /// The host lost its connection meanwhile by nobody's choice, and nothing says that the card
    /// stopped: it may be the link's doing, or the network's.
    Lost,
}

/// What `saw` says against the card, or why it says nothing. None where the frames have the word. A try
/// that a join ended finds nothing but a stop, or a connection that was lost with the link on the card.
fn verdict(saw: &Saw) -> Option<Result<Found, Nothing>> {
    let now = |why: &str| Err(Nothing::Now(why.into()));
    let left = || now("the computer's connection ended meanwhile");
    let lost = saw.lost && !saw.chosen;
    Some(match saw.after {
        After::Off => now("Wi-Fi was switched off"),
        After::Gone => now("the card was taken out"),
        _ if saw.crashed => Ok(Found::Lost),
        _ if !saw.touched => return None,
        After::Hung => Ok(Found::Hung),
        _ if saw.joins && !lost => now(JOINS),
        After::Down | After::Works | After::Apart
            if saw.chosen && (saw.lost || saw.after == After::Down) =>
        {
            left()
        }
        After::Down => Ok(Found::Lost),
        // Its driver's fault, or its user's who plugged it in again.
        After::Again if lost => Ok(Found::Lost),
        _ if lost => Err(Nothing::Lost),
        After::Unknown => now("the card couldn't be asked whether it still works"),
        // Whose doing that was nobody knows.
        After::Again => Ok(Found::Anew),
        After::Joins => now(JOINS),
        After::Apart => left(),
        After::Works => return None,
    })
}

/// Tries the card at `seat` in the place given, as `watch` hears the host. The card's crashes had left
/// `dumps` before the try, and before a link that just ended.
pub fn run(
    seat: &Seat,
    place: Place,
    packets: &Packets,
    dumps: &BTreeSet<OsString>,
    watch: Watch,
) -> Result<Found, Nothing> {
    let time = watch.time();
    timed(|| time.had(), || tried(seat, place, packets, dumps, watch))
}

/// What a try finds, by the time it `had` too, without what the computer kept from it ([`OwnTime`]). Its own
/// waits are over well before [`ANSWERS`], so that the card held a command up in one that took longer: where it then came to nothing, and nothing that the host did says
/// why ([`Saw::is_the_host_s`]), that is held against the card.
fn timed(
    had: impl Fn() -> Duration,
    tries: impl FnOnce() -> (Result<Found, Nothing>, bool),
) -> Result<Found, Nothing> {
    let begins = had();
    let (found, is_the_host_s) = tries();
    let took = had().saturating_sub(begins);
    match found {
        Err(Nothing::Now(why)) if took >= Duration::from_micros(ANSWERS) && !is_the_host_s => {
            let seconds = took.as_secs();
            log::warn!("a try of the Wi-Fi card took {seconds} seconds and came to nothing: {why}");
            Err(Nothing::Held(format!(
                "trying it took {seconds} seconds, and came to nothing: {why}"
            )))
        }
        found => found,
    }
}

/// The try, and [`Saw::is_the_host_s`].
fn tried(
    seat: &Seat,
    place: Place,
    packets: &Packets,
    dumps: &BTreeSet<OsString>,
    mut watch: Watch,
) -> (Result<Found, Nothing>, bool) {
    let (card, there, mhz) = (place.card.clone(), place.there.clone(), place.mhz);
    let own = station(&card, &there);
    watch.there.clone_from(&there);
    let sent = frames(place, packets, &mut watch);
    let after = after(seat, &card, own.as_ref(), mhz, &mut watch);
    let there_now = Wifi::new().and_then(|mut wifi| wifi.interfaces());
    let is_on = there_now.map(|now| connected(&card, &now));
    let gone = after == After::Apart || connected(&card, &there) && matches!(is_on, Ok(false));
    let joins = watch.joins();
    let saw = Saw {
        after,
        crashed: !seat.dumps().is_subset(dumps),
        lost: gone || matches!(sent, Ok(Found::Lost)),
        chosen: watch.chosen,
        joins,
        touched: watch.touched,
    };
    let found = verdict(&saw).unwrap_or_else(|| match sent {
        // The connection may have ended since, and nobody searched all the same.
        Ok(Found::Can) if connected(&card, &there) || !matches!(is_on, Ok(false)) => {
            Ok(Found::Beside)
        }
        Ok(found) => Ok(found),
        Err(Failed::Passing(why)) => Err(Nothing::Now(why)),
        Err(Failed::Card(e)) => {
            log::warn!("the Wi-Fi card doesn't take the direct link: {e}");
            Ok(Found::Cannot)
        }
    });
    (found, saw.is_the_host_s())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::os::unix::net::UnixDatagram;

    use super::*;
    use crate::attributes::Attributes;

    /// The kernel's word `command` of the interface numbered `interface` of a card.
    fn event(command: u8, card: u32, interface: u32) -> Vec<u8> {
        let of = Attributes::default().number(1, card).number(3, interface);
        let len = u32::try_from(20 + of.bytes().len()).unwrap();
        // Its length, a kind, no flags, two numbers, and the command.
        let head = [len, 16, 0, 0, u32::from_ne_bytes([command, 1, 0, 0])];
        [head.map(u32::to_ne_bytes).as_flattened(), of.bytes()].concat()
    }

    fn watch(card: u32) -> (Watch, UnixDatagram) {
        let (ours, kernel) = UnixDatagram::pair().unwrap();
        let time = OwnTime::begin().unwrap();
        let mut watch = Watch::over(Socket::made_up(ours.into()), card, time);
        watch.own = vec![1, 2];
        (watch, kernel)
    }

    /// A card is one, whichever of its interfaces joins.
    #[test]
    fn a_join_on_any_of_the_host_s_interfaces_of_the_card_ends_a_try() {
        // An access point enters, a step, the end of a search and of a connection.
        for (command, card, interface, joins) in [
            (19, 7, 3, true),
            (37, 7, 3, true),
            (37, 7, 4, true),
            (48, 7, 3, true),
            (34, 7, 3, false),
            (37, 8, 3, false),
            (19, 7, 1, false),
            (19, 7, 2, false),
        ] {
            let (mut watch, kernel) = watch(7);
            assert!(!watch.joins());
            kernel.send(&event(command, card, interface)).unwrap();
            let what = format!("{command} of {card}, {interface}");
            assert_eq!(watch.joins(), joins, "{what}");
            assert_eq!(watch.joins(), joins, "{what}: it stays so");
            let begins = now();
            assert_eq!(
                watch.rests(begins + Duration::from_millis(50)),
                !joins,
                "{what}"
            );
            assert_eq!(
                begins.elapsed() < Duration::from_millis(50),
                joins,
                "{what}"
            );
        }
    }

    #[test]
    fn a_card_that_stops_or_costs_the_connection_is_told_from_a_user_who_leaves() {
        let saw = |after, crashed, lost, chosen| Saw {
            after,
            crashed,
            lost,
            chosen,
            joins: after == After::Joins,
            touched: true,
        };
        let of = |after, crashed, lost, chosen| {
            verdict(&saw(after, crashed, lost, chosen)).map(Result::ok)
        };
        let loses = |after| verdict(&saw(after, false, true, false)) == Some(Err(Nothing::Lost));
        // The driver starts the card again, which ends the connection as a user who leaves does. Or
        // the user plugged it in again.
        for (crashed, lost, chosen, found) in [
            (false, false, false, Found::Anew),
            (false, true, true, Found::Anew),
            (false, true, false, Found::Lost),
            (true, true, true, Found::Lost),
        ] {
            let again = of(After::Again, crashed, lost, chosen);
            assert_eq!(again, Some(Some(found)));
        }
        // Its crash was mended within the connection.
        for after in [After::Works, After::Hung, After::Unknown] {
            assert_eq!(of(after, true, false, false), Some(Some(Found::Lost)));
        }
        assert_eq!(of(After::Hung, false, true, true), Some(Some(Found::Hung)));
        // Nobody chose the end.
        assert_eq!(of(After::Down, false, true, false), Some(Some(Found::Lost)));
        for after in [After::Works, After::Apart, After::Unknown] {
            assert!(loses(after), "{after:?}");
            assert_eq!(of(after, true, true, false), Some(Some(Found::Lost)));
        }
        for after in [After::Apart, After::Unknown] {
            assert_eq!(of(after, false, true, true), Some(None));
        }
        assert_eq!(of(After::Unknown, false, false, false), Some(None));
        // Somebody did, or switched Wi-Fi off, or took the card out.
        assert_eq!(of(After::Works, false, true, true), Some(None));
        assert_eq!(of(After::Down, false, true, true), Some(None));
        assert_eq!(of(After::Off, false, true, false), Some(None));
        assert_eq!(of(After::Gone, true, true, false), Some(None));
        // Another access point's, by the computer's choice.
        assert_eq!(of(After::Works, false, false, true), None);
        assert_eq!(of(After::Works, false, false, false), None);
        // The computer joins again, or for the first time.
        assert!(loses(After::Joins));
        for (lost, chosen) in [(true, true), (false, true), (false, false)] {
            assert_eq!(of(After::Joins, false, lost, chosen), Some(None));
        }
    }

    /// A card that holds a command up for so long is not to be tried again and again.
    #[test]
    fn a_try_that_took_too_long_and_came_to_nothing_is_a_sign_against_the_card() {
        let nothing = || Err(Nothing::Now("the card couldn't be asked".into()));
        let long = Duration::from_micros(ANSWERS);
        let short = long - Duration::from_millis(1);
        let of = |found: Result<Found, Nothing>, took, is_the_host_s| {
            let clock = Cell::new(Duration::ZERO);
            timed(
                || clock.get(),
                || {
                    clock.set(clock.get() + took);
                    (found, is_the_host_s)
                },
            )
        };
        assert!(matches!(of(nothing(), long, false), Err(Nothing::Held(why))
            if why == "trying it took 17 seconds, and came to nothing: the card couldn't be asked"));
        assert_eq!(of(nothing(), short, false), nothing());
        assert_eq!(of(nothing(), long, true), nothing());
        for found in [Ok(Found::Can), Ok(Found::Hung), Err(Nothing::Lost)] {
            assert_eq!(of(found.clone(), long, false), found);
        }
        // Its own waits leave it a while for the commands.
        assert!(FRAMES + STANDS + RECOVERS + SCAN < short);
    }

    /// Both take 20 seconds, 6 of them in a command. A thread beside it woke in time all along where the card
    /// held that, and was held up as well where the computer did.
    #[test]
    fn a_try_that_the_computer_held_up_is_not_held_against_the_card() {
        for (held, is_the_card_s) in [(0, true), (6000, false)] {
            let nothing = || Err(Nothing::Now("the card couldn't be asked".into()));
            let time = Cell::new(Duration::ZERO);
            let tries = || {
                let (of, end) = crate::own_time::tests::held_up(20_000, held);
                time.set(of.until(end));
                (nothing(), false)
            };
            let found = timed(|| time.get(), tries);
            assert_eq!(matches!(found, Err(Nothing::Held(_))), is_the_card_s);
            assert!(is_the_card_s || found == nothing());
        }
    }

    #[test]
    fn what_the_host_or_its_user_did_may_hold_a_try_up() {
        let of = |after, chosen, joins| {
            let saw = Saw {
                after,
                crashed: true,
                lost: true,
                chosen,
                joins,
                touched: true,
            };
            saw.is_the_host_s()
        };
        for after in [
            After::Works,
            After::Down,
            After::Hung,
            After::Again,
            After::Unknown,
            After::Joins,
            After::Apart,
        ] {
            assert!(!of(after, false, false), "{after:?}");
            assert!(
                of(after, true, false) && of(after, false, true),
                "{after:?}"
            );
        }
        assert!(of(After::Off, false, false) && of(After::Gone, false, false));
    }

    /// The host's own station may go down and come up as the join begins, whoever sees it first.
    #[test]
    fn a_try_that_a_join_ended_finds_a_crash_and_nothing_else() {
        let of = |after, crashed, lost, touched| {
            let saw = Saw {
                after,
                crashed,
                lost,
                chosen: false,
                joins: true,
                touched,
            };
            verdict(&saw).map(Result::ok)
        };
        for after in [
            After::Works,
            After::Down,
            After::Unknown,
            After::Joins,
            After::Again,
        ] {
            assert_eq!(of(after, false, false, true), Some(None), "{after:?}");
            // Nothing had been done with the card, so the frames say why: none was sent.
            for lost in [false, true] {
                assert_eq!(of(after, false, lost, false), None, "{after:?}");
            }
            for touched in [false, true] {
                let crashed = of(after, true, false, touched);
                assert_eq!(crashed, Some(Some(Found::Lost)), "{after:?}");
            }
        }
        assert_eq!(of(After::Hung, false, false, true), Some(Some(Found::Hung)));
        for after in [After::Works, After::Unknown] {
            assert_eq!(of(after, false, true, true), Some(None));
        }
        assert_eq!(of(After::Down, false, true, true), Some(Some(Found::Lost)));
    }

    /// Each command waits for the kernel, and a join may begin in any of them.
    #[test]
    fn a_join_that_begins_during_a_step_of_a_try_is_followed_by_none_but_the_taking_down() {
        use std::sync::mpsc::channel;
        // Both interfaces are made with one command, and stopped and deleted with two.
        const MAKES: u8 = 7;
        const DELETES: u8 = 8;
        const LOWERS: u8 = crate::kernel::LOWERS;
        const STARTS: u8 = 15;
        const STOPS: u8 = 16;
        const KNOWS: u8 = 19;
        let whole = [MAKES, STARTS, 25, 25, 2, MAKES, KNOWS];
        // During which of them it begins, and what the kernel is given after that.
        for (nth, then) in [
            (0, &[DELETES][..]),
            (1, &[25, 25, 2, STOPS, DELETES]),
            (4, &[STOPS, DELETES]),
            (5, &[STOPS, LOWERS, DELETES, DELETES]),
            (6, &[STOPS, LOWERS, DELETES, DELETES]),
        ] {
            let (mut watch, kernel) = watch(7);
            watch.own.clear();
            let (packets, card) = UnixDatagram::pair().unwrap();
            card.set_nonblocking(true).unwrap();
            let (tells, given) = channel();
            let mut wifi = Wifi::of_none();
            wifi.takes = true;
            let mut commands = 0..;
            wifi.given = Some(Box::new(move |command| {
                tells.send(command).unwrap();
                if commands.next() == Some(nth) {
                    kernel.send(&event(37, 7, 4)).unwrap();
                }
            }));
            let place = Place {
                wifi,
                card: Card::made_up(2, &[2437]),
                there: Vec::new(),
                channel: 6,
                mhz: 2437,
            };
            let found = frames(place, &Packets::made_up(packets), &mut watch);
            assert!(matches!(found, Err(Failed::Passing(why)) if why == JOINS));
            let given: Vec<_> = given.try_iter().collect();
            assert_eq!(given, [&whole[..=nth], then].concat(), "in the {nth}th");
            assert!(card.recv(&mut [0; 512]).is_err(), "in the {nth}th");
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

    /// The host's interface numbered `index` of the card, on the channel at `on` or on none.
    fn of_the_host(index: u32, on: &[u32]) -> Interface {
        Interface {
            index: Some(index),
            name: format!("made-up{index}"),
            kind: STATION,
            card: 7,
            device: 0,
            on: on.to_vec(),
            parts: Vec::new(),
            width: crate::shown::Width::Other,
            network: crate::card::Name::default(),
        }
    }

    /// How a card is, whose interface numbered 3 was `on` a channel or on none as the try began, and what
    /// the kernel is asked for that, which refuses all but the list.
    fn asked(on: &[u32], there: io::Result<Vec<Interface>>) -> (After, Vec<u8>) {
        let mut card = Card::made_up(2, &[2437]);
        card.number = 7;
        let (tells, commands) = std::sync::mpsc::channel();
        let mut wifi = Wifi::of_none();
        wifi.lists.push_back(Box::new(|| there));
        wifi.given = Some(Box::new(move |command| tells.send(command).unwrap()));
        let (mut watch, _kernel) = watch(7);
        let after = asks(&mut wifi, &card, &of_the_host(3, on), 2437, &mut watch);
        (after, commands.try_iter().collect())
    }

    /// NL80211_CMD_GET_STATION and NL80211_CMD_TRIGGER_SCAN.
    const ASKS: u8 = 17;
    const SEARCHES: u8 = 33;

    /// Its search would take the card off the connection's channel, whichever interface that is of. And what
    /// the kernel can't say of a connection is no word against the card, and none for it.
    #[test]
    fn a_connected_computer_s_card_is_asked_for_no_search_and_not_held_to_hang() {
        let (idle, on) = (of_the_host(3, &[]), of_the_host(4, &[5180]));
        for there in [
            vec![of_the_host(3, &[5180])],
            vec![idle.clone(), on.clone()],
            vec![on.clone(), idle.clone()],
        ] {
            for before in [&[][..], &[5180]] {
                let (after, commands) = asked(before, Ok(there.clone()));
                assert_eq!((after, &commands[..]), (After::Unknown, &[ASKS][..]));
            }
        }
        let fails = || Err(io::ErrorKind::TimedOut.into());
        for (before, there, after) in [
            (&[][..], fails(), After::Unknown),
            (&[5180], fails(), After::Unknown),
            (&[5180], Ok(vec![idle.clone()]), After::Apart),
        ] {
            assert_eq!(asked(before, there), (after, Vec::new()));
        }
        // Where the machine has no Wi-Fi, a search ends before the command.
        let (_, commands) = asked(&[], Ok(vec![idle]));
        assert!(commands.is_empty() || commands == [SEARCHES]);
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
