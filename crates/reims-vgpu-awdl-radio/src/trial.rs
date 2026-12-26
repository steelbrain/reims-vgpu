//! One try of a card nobody asked before: the link's two interfaces beside the host's connection, a
//! few frames, and everything given back. No driver says whether its card can do this, and one that
//! can't may stop altogether, so the card is asked for a scan at the end, which one that works
//! always answers.
//!
//! Where the host has a connection by it, there is no scan of ours, as that takes the card off the
//! connection's channel for a moment: the card is asked for the state of the connection instead, which
//! says less. Such a try is made up for ([`Found::Beside`]) once the host has none.
//!
//! A try shows that the driver takes the link and that the host's connection stands it. Whether
//! other nodes hear the frames it can't show, with none there: a card may drop frames for all and
//! call them sent, and the time a driver says it has spent sending tells nothing either (one card's
//! stood still over 40 such frames that were all heard). So a card is refused for what its driver
//! refuses, and for good for the connection it costs, for its stops, and for nothing else.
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
}

impl Watch {
    /// From now on, of the card with this number.
    ///
    /// # Errors
    /// The kernel's: with nothing heard of a join there is no try.
    pub fn new(card: u32) -> io::Result<Watch> {
        Ok(Watch::over(kernel::events()?, card))
    }

    fn over(events: Socket, card: u32) -> Watch {
        Watch {
            events,
            card,
            own: Vec::new(),
            joins: false,
            touched: false,
            chosen: false,
            there: Vec::new(),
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

/// The host's own interface on `card`, where it is up.
fn station(card: &Card, there: &[Interface]) -> Option<Interface> {
    let mut of = there.iter().filter(|i| i.card == card.number);
    of.find(|i| i.kind == STATION && host::up(&i.name)).cloned()
}

/// Asks the card at `seat` whether it still works, by a scan of the channel at `mhz` on the host's
/// `station`, whose results no one reads, or where that was on a network as the try began by what it has
/// of that. It waits for a card that is starting again. A join comes first.
fn after(
    seat: &Seat,
    card: &Card,
    station: Option<&Interface>,
    mhz: u32,
    watch: &mut Watch,
) -> After {
    let end = serve::after(RECOVERS);
    loop {
        let after = look(seat, card, station, mhz, watch);
        if !matches!(after, After::Down | After::Hung | After::Unknown) || now() >= end {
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
    let Some((station, index)) = station.and_then(|s| Some((s, s.index?))) else {
        return After::Works;
    };
    if !host::up(&station.name) {
        return After::Down;
    }
    asks(&mut wifi, station, index, mhz, watch)
}

/// Has the card do something for the host's `station`, numbered `index`, and says how it is by that.
fn asks(wifi: &mut Wifi, station: &Interface, index: u32, mhz: u32, watch: &mut Watch) -> After {
    let answer = if station.on.is_empty() {
        wifi.scan(index, mhz, SCAN, || watch.joins())
    } else {
        wifi.joined(index).map(|_| true)
    };
    match answer {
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
    let end = serve::after(FRAMES);
    let mut buffer = [0; LONGEST];
    let mut came = false;
    while taken && !came && now() < end && !watch.joins() {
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

/// What `saw` says against the card, or why it says nothing. None where the frames have the word. A try
/// that a join ended finds nothing but a stop, or a connection that was lost with the link on the card.
fn verdict(saw: &Saw) -> Option<Result<Found, String>> {
    let left = || Err("the computer's connection ended meanwhile".into());
    let lost = saw.lost && !saw.chosen;
    Some(match saw.after {
        After::Off => Err("Wi-Fi was switched off".into()),
        After::Gone => Err("the card was taken out".into()),
        _ if saw.crashed => Ok(Found::Lost),
        _ if !saw.touched => return None,
        After::Hung => Ok(Found::Hung),
        _ if saw.joins && !lost => Err(JOINS.into()),
        After::Down | After::Works if saw.chosen && (saw.lost || saw.after == After::Down) => {
            left()
        }
        After::Unknown => Err("the card couldn't be asked whether it still works".into()),
        After::Down => Ok(Found::Lost),
        _ if lost => Ok(Found::Lost),
        // Whose doing that was nobody knows.
        After::Again => Ok(Found::Anew),
        After::Joins => Err(JOINS.into()),
        After::Works => return None,
    })
}

/// Tries the card at `seat` in the place given, as `watch` hears the host. The card's crashes had left
/// `dumps` before the try, and before a link that just ended. The error is why it couldn't be tried now,
/// in words.
pub fn run(
    seat: &Seat,
    place: Place,
    packets: &Packets,
    dumps: &BTreeSet<OsString>,
    mut watch: Watch,
) -> Result<Found, String> {
    let (card, there, mhz) = (place.card.clone(), place.there.clone(), place.mhz);
    let own = station(&card, &there);
    watch.there.clone_from(&there);
    let sent = frames(place, packets, &mut watch);
    let after = after(seat, &card, own.as_ref(), mhz, &mut watch);
    let there_now = Wifi::new().and_then(|mut wifi| wifi.interfaces());
    let gone = connected(&card, &there) && there_now.is_ok_and(|now| !connected(&card, &now));
    let joins = watch.joins();
    let saw = Saw {
        after,
        crashed: !seat.dumps().is_subset(dumps),
        lost: gone || matches!(sent, Ok(Found::Lost)),
        chosen: watch.chosen,
        joins,
        touched: watch.touched,
    };
    if let Some(verdict) = verdict(&saw) {
        return verdict;
    }
    match sent {
        // The connection may have ended since, and nobody searched all the same.
        Ok(Found::Can) if connected(&card, &there) => Ok(Found::Beside),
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
        let mut watch = Watch::over(Socket::made_up(ours.into()), card);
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
        let of = |after, crashed, lost, chosen| {
            let saw = Saw {
                after,
                crashed,
                lost,
                chosen,
                joins: after == After::Joins,
                touched: true,
            };
            verdict(&saw).map(Result::ok)
        };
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
        assert_eq!(of(After::Works, false, true, true), Some(Some(Found::Lost)));
    }

    /// Each command waits for the kernel, and a join may begin in any of them.
    #[test]
    fn a_join_that_begins_during_a_step_of_a_try_is_followed_by_none_but_the_taking_down() {
        use std::sync::mpsc::channel;
        // Both interfaces are made with one command, and stopped and deleted with two.
        const MAKES: u8 = 7;
        const DELETES: u8 = 8;
        const STARTS: u8 = 15;
        const STOPS: u8 = 16;
        const KNOWS: u8 = 19;
        let whole = [MAKES, STARTS, 25, 25, 2, MAKES, KNOWS];
        // During which of them it begins, and what the kernel is given after that.
        for (nth, then) in [
            (0, &[DELETES][..]),
            (1, &[25, 25, 2, STOPS, DELETES]),
            (4, &[STOPS, DELETES]),
            (5, &[STOPS, DELETES, DELETES]),
            (6, &[STOPS, DELETES, DELETES]),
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

    /// Its search would take the card off the connection's channel.
    #[test]
    fn a_connected_computer_s_card_is_asked_for_no_search() {
        // NL80211_CMD_GET_STATION and NL80211_CMD_TRIGGER_SCAN.
        const ASKS: u8 = 17;
        const SEARCHES: u8 = 33;
        for (on, given) in [(vec![5180], ASKS), (vec![], SEARCHES)] {
            let (tells, commands) = std::sync::mpsc::channel();
            // It refuses each, as no driver does.
            let mut wifi = Wifi::of_none();
            wifi.given = Some(Box::new(move |command| tells.send(command).unwrap()));
            let station = Interface {
                index: Some(3),
                name: "made-up3".into(),
                kind: STATION,
                card: 7,
                on,
                parts: Vec::new(),
                network: crate::card::Name::default(),
            };
            let (mut watch, _kernel) = watch(7);
            asks(&mut wifi, &station, 3, 2437, &mut watch);
            let commands: Vec<_> = commands.try_iter().collect();
            // Where the machine has no Wi-Fi, a search ends before the command.
            assert!(
                commands == [given] || given == SEARCHES && commands.is_empty(),
                "{commands:?}"
            );
        }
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
