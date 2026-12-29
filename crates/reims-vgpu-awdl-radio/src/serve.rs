//! The service's one loop: the guests' streams, the radio one of them has, and the host's Wi-Fi
//! events. One thread does it all, so that nothing is made while something is given back. What may
//! take seconds, a card's try, runs on a second one, during which no guest gets the radio: a guest's
//! process waits for no answer longer than some seconds, and is told at once that the radio is busy.
//!
//! On an AX200 connected on channel 6 at 20 MHz, a MacBook sent 32 MB files to
//! a VM by AirDrop. With two receive streams advertised, uploads took 299 and
//! 267 seconds and 99.5% of incoming unicast data frames had the retry bit set.
//! With only HT MCS 0 through 7 from discovery, the three uploads between those
//! two took 41 to 46 seconds and 6.9% had the bit set (**measured**). Limit the
//! offer on the way to the radio. The guest reads its capabilities once and
//! can later use a different channel without starting again.
//!
//! On primary 149 with the same card connected at 80 MHz, the direct
//! link's group owner stayed at 20 MHz. With class 128 in both sequences
//! and VHT MCS 0 through 7 offered on two streams, the card received
//! 71,486 of 72,662 unicast data frames at VHT MCS 7 on two streams
//! at 80 MHz during three 32 MB AirDrop uploads (**measured**). The
//! station supplies the width. Check it again before each offer.
//!
//! # What may happen during each step with a card
//!
//! A join is any sign of one on the card, and so are events that the kernel lost during a try. A dump
//! is what a crash of the card leaves. That alone tells of a stop here: another number has a card too
//! that its user plugged in again. A join is looked for between the stages of a step, each of which is
//! a few requests to the kernel, and one that begins during a stage waits for its end.
//!
//! | step | a join | a fault or a dump | the service's end |
//! |---|---|---|---|
//! | the card is chosen ([`Service::place`]) | no link and no try, and the guest waits | what the last link or try left is looked at first: a crash is for good | nothing is begun |
//! | a try is decided on ([`Service::try_card`]) | it is watched for from before the last question | the try goes on with what was to be seen before the last link | the file says that a try is on, which a start of the computer's after it takes for a hang |
//! | its interfaces are made, the node is made known, the frames go | looked for before each, and before each two of the eight frames: what is there is taken down, and nothing more goes out | the try says so at its end | the kernel deletes the interfaces |
//! | its frames come back, the link stands for 3 s | looked for every 5 ms: the link is taken down | the same | the same |
//! | the link is taken down | it waits for that, some 10 ms | the same | the same |
//! | the card is asked how it is, and searches | the last look is right before the search, which takes 0.1 s | a crash or a hang is for good. A new number is no stop by itself, and a second one leaves the card alone for this start | the same |
//! | the try's result is taken ([`Service::finish`]) | it came to nothing, and the next waits for the join alone. A crash counts all the same, and a connection lost with the link on the card | looked at now and 5 s later. What is for good stays so | a result that waits is taken, else the try was none |
//! | a guest gets the link ([`Service::join`]) | looked for between the stages, as in a try: the guest waits, and the card is looked at as after a link | where the card doesn't take it, the guest is told, and the card is looked at too. The last look goes on, and a crash takes the link away | the kernel deletes the interfaces |
//! | the link is on the card ([`Service::look`]) | it leaves at the first sign, as the next event is read, and before each frame and move | a dump: it leaves for good. A fault: it leaves, and a try is due | it leaves, as below |
//! | the card is given back ([`Service::give_back`]) | the group owner stops first, and nothing is asked of the card | looked at now and 5 s later. The due try is in the file only after the card is free | looked at once. The due try is kept, and a dump that comes later isn't seen |

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, sync_channel};
use std::time::{Duration, Instant};

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::airtime;
use reims_vgpu_awdl::element;
use reims_vgpu_awdl::flow::Flow;
use reims_vgpu_awdl::follow::Follow;
use reims_vgpu_awdl::frame::{self, Is, copy_for};
use reims_vgpu_awdl::sequence::{Sequence, Slots};
use reims_vgpu_awdl::service::{Channels, Inbox, Order, Plan, Report};
use reims_vgpu_awdl::template::Served;

use crate::card::{
    self, Card, Interface, LeftOut, MEETING, No, connections, others, own, place, plan, planned,
    too_wide,
};
use crate::check;
use crate::ends;
use crate::gate::{self, Often};
use crate::host::{self, Seat};
use crate::joins::{self, For, Joins, Sign};
use crate::kernel::{self, Wifi, names};
use crate::memory::{Found, Memory};
use crate::near;
use crate::netlink::Socket;
use crate::own_time::OwnTime;
use crate::pace::{Frame, Turn, Waited};
use crate::packet::{self, Packets};
use crate::radio::{Fell, Place, Radio};
use crate::radiotap::{self, How};
use crate::searches::{self, Searches};
use crate::session::{self, Asked};
use crate::shown::{self, Band, Use};
use crate::transfer::Transfers;
use crate::trial::{self, Nothing, Watch};

/// The most guests' processes at once. One has the radio, and the others are told so.
const MOST_GUESTS: usize = 4;
/// The most bytes that wait for a guest's process that doesn't read, half a second of the fastest
/// the link gets. It is let go of then.
const MOST_UNREAD: usize = 1 << 21;
/// The most frames taken from the listener in one turn, so that the guest has its turn too.
const MOST_TAKEN: usize = 64;
/// How long the service goes on with no guest, in microseconds.
const IDLE: u64 = 30_000_000;
/// How often the radio is looked after with no event about it, in microseconds.
const LOOKS: u64 = 2_000_000;
/// How often it asks the kernel for the interfaces in one look, and how fast a question has to fail to
/// be asked again, in microseconds: the service does nothing else meanwhile.
const QUESTIONS: u32 = 2;
const QUICK: u64 = 500_000;

/// How long a card whose driver was not shown to keep a connection on each band it has is left alone,
/// in microseconds, after the computer was last seen to use it: a network that comes back finds the card
/// free.
const QUIET: u64 = 60_000_000;
/// How many connections that the host lost right after the link came beside them keep the link off for
/// now ([`Memory::broke`]). One alone says little: a computer that is carried
/// out of its network's reach loses it too, and just before it looks for a better access point again
/// and again, with the link back after each time.
const EARLY_ENOUGH: usize = 2;
/// How long a card is left alone, in microseconds, after a try that came to nothing.
const AGAIN: u64 = 30_000_000;
/// How long a guest or a user that asked whether the card can waits at the most, in microseconds: a
/// try takes less, and the asker has to have its answer before it gives up ([`check`]).
pub const ANSWERS: u64 = 17_000_000;

/// How often the host's searches are looked after while the link has a radio, in microseconds.
const SEARCHES: u64 = 20_000;
/// How often the addresses in reach that are no node's are looked up again, in microseconds.
const LOOKS_AROUND: u64 = 10_000_000;
/// How often a guest gets the radio, in microseconds, and how many times at once: each has the card
/// make and delete two interfaces.
const JOINS: u64 = 3_000_000;
const JOINS_AT_ONCE: u64 = 6;
/// How long a guest that asks for the radio while the host joins a network is kept waiting for its
/// answer, in microseconds: less than its process waits (`JOINS` in crates/reims-vgpu-wireless/src/
/// awdl.rs), and a guest told "busy" is back only after five seconds or more.
const WAITS: u64 = 12_000_000;
/// And one that had it before, whose process waits for no answer: longer than a join holds, an access
/// point's move to another channel that takes the usual time, and the join after the computer slept, in
/// which 44 seconds were measured. After one that takes longer it asks again, and then up to 80 seconds
/// late (`rwlnAwdlAgainMs` in guest/wlan/src/RwlnAwdl.hpp).
const PAUSED: u64 = 120_000_000;
/// How long after a card gave the link up it is looked at whether it crashed, in microseconds: a driver
/// may take a moment to leave what tells of that. A try that begins meanwhile goes on with that.
const LOOKS_BACK: u64 = 5_000_000;
/// How often a guest that waits for the end of a join is looked after, in milliseconds.
const WAITS_LOOKS: i32 = 200;

/// The file of what was found out about the cards.
const CARDS: &str = "cards";

/// What the service is given.
pub struct Given {
    /// The guests' socket.
    pub listener: UnixListener,
    /// The one packet socket.
    pub packets: Arc<Packets>,
    /// Readable once the service is to stop.
    pub stop: OwnedFd,
    /// The card to use, by its number, or whichever has a place for the link.
    pub card: Option<u32>,
    /// The folder to keep what is found out about the cards in.
    pub state: Option<PathBuf>,
    /// Whether to end some time after the last guest left, as systemd starts the service again.
    pub ends: bool,
}

/// What was left out, by its cause.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    /// Frames of a guest's that are none of the link's, or not from its own address.
    refused: u64,
    /// Those past its share of the air, or past what the card holds.
    crowded: u64,
    /// Those longer than the kernel takes for the listener.
    longer: u64,
    /// Those the kernel took none of for another reason.
    unsent: u64,
    /// Those for a node the card would not know.
    unknown: u64,
    /// Those for a node that acknowledged none of the last ones.
    absent: u64,
    /// Frames heard that no message can carry.
    long: u64,
}

impl std::fmt::Display for Counts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} refused, {} past the share, {} longer than the kernel takes, {} not sent, \
             {} to nodes the card won't know, {} to nodes that aren't there, {} too long to hear",
            self.refused,
            self.crowded,
            self.longer,
            self.unsent,
            self.unknown,
            self.absent,
            self.long
        )
    }
}

/// Frames for this VM that the link's reader could not take. Count the reasons
/// separately from frames too large to pass to the guest at all.
#[derive(Debug, Default, PartialEq, Eq)]
struct Unread {
    header: u64,
    short: u64,
    elements: u64,
    long: u64,
    protocol: u64,
}

impl Unread {
    fn note(&mut self, why: frame::Refused) {
        let count = match why {
            frame::Refused::NotTheLinks => &mut self.header,
            frame::Refused::Short => &mut self.short,
            frame::Refused::Elements => &mut self.elements,
            frame::Refused::Long => &mut self.long,
            frame::Refused::Protocol => &mut self.protocol,
        };
        *count = count.saturating_add(1);
    }
}

impl std::fmt::Display for Unread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} with another header, {} short, {} with broken elements, {} long, {} with another protocol",
            self.header, self.short, self.elements, self.long, self.protocol
        )
    }
}

/// A meeting channel of a card's, and the host's connections on that card at the time.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Spot {
    card: u32,
    channel: u8,
    mhz: u32,
    connections: Vec<Interface>,
}

impl Spot {
    /// Whether it may be the rules of the place that keep a card silent here, as off channel 6. That says
    /// nothing about the card, which is tried on another channel before anything is held against it.
    fn may_be_silent(&self) -> bool {
        self.mhz != MEETING[0].1
    }
}

/// The radio a guest has.
struct InUse {
    radio: Radio,
    card: Card,
    seat: Option<Seat>,
    /// Whether the host's connection was lost since, by nobody's choice, or the link ends by a fault.
    /// Whose that is nobody knows, so the card is tried before it gets the link again.
    lost: bool,
    /// What the card's crashes had left before ([`Seat::dumps`]).
    dumps: BTreeSet<OsString>,
    /// What the guest was told of as it started.
    channels: Channels,
    /// When the addresses in reach were looked up.
    around: u64,
    /// The channels it may be on in turn, by their numbers and frequencies, none where it stays, and
    /// which of them is best now.
    may: Vec<(u8, u32)>,
    /// And those of the session that the guest plans now ([`planned`]).
    planned: Vec<(u8, u32)>,
    /// The frequency it started on.
    first: u32,
    follow: Follow,
    /// Whether a file goes, and the host's searches beside it: how they are heard of, when that was
    /// last, and how many were stopped. None where they aren't, or a card doesn't stop.
    flow: Flow,
    searches: Searches,
    heard_of: Option<Socket>,
    searched: u64,
    stopped: u64,
    sent: Sent,
    came: Came,
    unread: Unread,
    transfers: Transfers,
    /// The frames by which the nodes near find each other.
    presence: Came,
}

/// Why a card gets no link because of what the computer does with it, by its `driver`, the `bands` it
/// has and what is `known` of it: `uses` are the computer's now, and `lately` says that it had one a
/// moment ago, which may come back on a band that the driver was not shown for. `beside` is what speaks
/// against a connection beside the link for now, whatever the driver ([`Service::beside`]). A verdict
/// that is against the card is another reason.
fn kept_off(
    driver: &str,
    mhz: u32,
    bands: &[Band],
    known: Option<Found>,
    uses: &[Use],
    lately: bool,
    beside: Option<&str>,
) -> Option<Why> {
    let bad = known.is_some_and(|found| found != Found::Can);
    if bad {
        None
    } else if !uses.is_empty() {
        if shown::beside(driver, uses, mhz) {
            beside.map(|says| Why::Now(says.into()))
        } else {
            Some(Why::InUse(driver.into()))
        }
    } else if lately && !shown::on_each_of(driver, bands) {
        let says = "the computer used it a moment ago. Wait a minute, and start the VM again";
        Some(Why::Now(says.into()))
    } else {
        None
    }
}

impl InUse {
    /// Whether the link may stay on the card beside these uses of the host's.
    fn stays(&self, uses: &[Use], mhz: u32) -> bool {
        let driver = self.seat.as_ref().map(|seat| &*seat.driver);
        shown::beside(driver.unwrap_or_default(), uses, mhz)
    }

    /// Whether the card crashed since it has the link.
    fn crashed(&self) -> bool {
        let dumps = self.seat.as_ref().map(Seat::dumps);
        dumps.is_some_and(|dumps| !dumps.is_subset(&self.dumps))
    }

    /// Takes the channels of the session that the guest plans now, where there is one.
    fn takes_the_plan(&mut self) {
        if self.follow.session().is_none() {
            self.planned.clear();
        } else if let Ok(there) = self.radio.there() {
            self.takes_the_plan_beside(&there);
        }
    }

    /// The same where the host's own interfaces are `there`.
    fn takes_the_plan_beside(&mut self, there: &[Interface]) {
        let plan = self.follow.session();
        let plan = plan.map(|plan| planned(&self.card, there, &plan, self.first));
        self.planned = plan.unwrap_or_default();
    }
}

/// Says what a transfer was like that is over at `now`, or that `ends` with the link.
fn tell(transfers: &mut Transfers, now: u64, ends: bool) {
    if let Some(transfer) = transfers.over(now, ends) {
        log::info!("a transfer over the direct link: {transfer}");
    }
}

/// What became of the frames for one node, for the log: how fast the link was, and why.
#[derive(Clone, Debug, Default)]
struct Sent {
    frames: u64,
    heard: u64,
    /// How many more times they were sent.
    retries: u64,
    /// Those with a rate, and the sum of the rates in kbit/s.
    rated: u64,
    speeds: u64,
    /// The sum of the times until their outcomes, in microseconds.
    took: u64,
    /// The rates themselves, by the last try of each.
    rates: Rates,
}

impl Sent {
    fn add(&mut self, got: &radiotap::Got<'_>, took: u64) {
        let more = |of: &mut u64, by: u64| *of = of.saturating_add(by);
        more(&mut self.frames, 1);
        more(&mut self.heard, u64::from(got.sent == Some(true)));
        more(&mut self.retries, got.retries.unwrap_or(0).into());
        more(&mut self.rated, u64::from(got.speed.is_some()));
        more(&mut self.speeds, got.speed.unwrap_or(0).into());
        self.rates.add(got);
        more(&mut self.took, took);
    }
}

impl std::fmt::Display for Sent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mean = |sum: u64, of: u64| sum.checked_div(of).unwrap_or(0);
        write!(
            f,
            "{} frames for one node, {} acknowledged, {} sent again, {} Mbit/s and {} us each{}",
            self.frames,
            self.heard,
            self.retries,
            mean(self.speeds, self.rated) / 1000,
            mean(self.took, self.frames),
            self.rates
        )
    }
}

/// How many frames came or went at each rate, and on a channel of which width.
#[derive(Clone, Debug, Default)]
struct Rates(BTreeMap<(How, Option<u32>), u64>);

impl Rates {
    fn add(&mut self, got: &radiotap::Got<'_>) {
        if let Some(how) = got.how {
            let of = self.0.entry((how, got.wide)).or_default();
            *of = of.saturating_add(1);
        }
    }
}

impl std::fmt::Display for Rates {
    /// The four that most had, the first of them the one with the most.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut all: Vec<_> = self.0.iter().collect();
        all.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
        let mut all = all.into_iter().take(4);
        all.try_for_each(|((how, wide), count)| {
            write!(f, ", {count} by {how}")?;
            wide.map_or(Ok(()), |mhz| write!(f, " at {mhz} MHz"))
        })
    }
}

/// How frames of the nodes' came, for the log.
#[derive(Clone, Debug, Default)]
struct Came {
    frames: u64,
    /// Those marked as sent before.
    again: u64,
    rates: Rates,
}

impl Came {
    fn add(&mut self, got: &radiotap::Got<'_>) {
        const AGAIN: u8 = 0x08;
        self.frames = self.frames.saturating_add(1);
        let again = got.frame.get(1).is_some_and(|flags| flags & AGAIN != 0);
        self.again = self.again.saturating_add(u64::from(again));
        self.rates.add(got);
    }
}

impl std::fmt::Display for Came {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Came {
            frames,
            again,
            rates,
        } = self;
        write!(f, "{frames} frames, {again} sent again{rates}")
    }
}

/// Why there is no radio.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Why {
    /// No card has a place for it.
    No(No),
    /// It was tried, and is not to be used.
    Tried(Found),
    /// The computer uses it, and its driver, of this name where the kernel tells it, was not shown to
    /// stand that.
    InUse(String),
    /// Its driver, of this name, gets no link ([`shown::stops`]).
    Stops(String),
    /// It is being tried.
    Trying,
    /// The host joins a network with it.
    Joins,
    /// The host's interfaces are not those any more that a place was found by, or can't be listed.
    Changed,
    /// Its driver doesn't say whether the host's connection is ready.
    Unsaid,
    /// Something that may pass.
    Now(String),
}

impl Why {
    /// Whether it may pass, so that a guest does well to ask again.
    fn may_pass(&self) -> bool {
        match self {
            Why::No(no) => *no == No::Now,
            Why::Now(_) | Why::Trying | Why::InUse(_) => true,
            Why::Joins | Why::Changed | Why::Unsaid => true,
            Why::Tried(_) | Why::Stops(_) => false,
        }
    }

    /// The reason to give where the cards before gave this one and another gives `next`: one that may
    /// pass before one that doesn't, whichever card comes first.
    fn or(self, next: Why) -> Why {
        let says_more = !matches!(next, Why::No(_)) || self == Why::No(No::Card);
        if next.may_pass() || !self.may_pass() && says_more {
            next
        } else {
            self
        }
    }
}

impl std::fmt::Display for Why {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Why::No(no) => write!(f, "{no}"),
            Why::Tried(Found::Hung) => f.write_str("the Wi-Fi card stopped working with it"),
            Why::Tried(Found::Silent | Found::Anew) => f.write_str(
                "the Wi-Fi card doesn't answer in time, doesn't say what becomes of its frames, or ends \
                 it by itself",
            ),
            Why::Tried(Found::Lost) => f.write_str(
                "the Wi-Fi card stopped with it once, or the host's own connection was lost",
            ),
            Why::Tried(_) => f.write_str("the Wi-Fi card's driver refuses it"),
            Why::InUse(driver) => {
                let named = check::named(driver);
                write!(
                    f,
                    "the host uses the Wi-Fi card itself, and its driver{named} wasn't shown to \
                     stand both"
                )
            }
            Why::Stops(driver) => write!(
                f,
                "a Wi-Fi card with the driver {driver} may stop for good with it"
            ),
            Why::Trying => f.write_str("the Wi-Fi card is being tried"),
            Why::Joins => f.write_str("the host joins a network, or is about to"),
            Why::Changed => f.write_str("the host's Wi-Fi just changed, or can't be asked"),
            Why::Unsaid => f.write_str(
                "the Wi-Fi card's driver doesn't say whether the computer's connection is ready",
            ),
            Why::Now(why) => f.write_str(why),
        }
    }
}

/// What one bad try of a card came to, in words.
fn once(found: Found) -> &'static str {
    match found {
        Found::Can | Found::Beside => "it can",
        Found::Cannot => "its driver refused",
        Found::Lost => "it stopped, or the connection was lost",
        Found::Silent | Found::Anew => {
            "it didn't say what became of its frames, or ended the direct link by itself"
        }
        Found::Hung => "it stopped working",
    }
}

/// The card's seat, where its driver is one that may have the link at all.
fn seated(seat: Option<Seat>) -> Result<Seat, Why> {
    // The kernel names every real card's driver while the card has one, so there is no name as the
    // card comes or goes. Without it nothing says whether the link may be on the card.
    let Some(seat) = seat.filter(|seat| !seat.driver.is_empty()) else {
        let says = "the kernel doesn't name the Wi-Fi card's driver";
        return Err(Why::Now(says.into()));
    };
    if shown::stops(&seat.driver) {
        return Err(Why::Stops(seat.driver));
    }
    Ok(seat)
}

/// The kernel's `e` about `what`, which may pass.
fn passing(what: &str) -> impl Fn(io::Error) -> Why {
    move |e| Why::Now(format!("{what}: {e}"))
}

/// What there is to `take` of a try, and whether that still goes on for longer than one does. The time that it
/// `had` is asked for before the look: a try may end just after that, and the service may be held up between
/// the two.
fn taken<T>(
    had: impl FnOnce() -> Duration,
    take: impl FnOnce() -> Result<T, TryRecvError>,
) -> (Result<T, TryRecvError>, bool) {
    let late = had() >= Duration::from_micros(ANSWERS);
    let found = take();
    let hangs = late && matches!(found, Err(TryRecvError::Empty));
    (found, hangs)
}

/// What the second thread is at.
struct Work {
    seat: Seat,
    /// Where it tries the card, and the time it had for that.
    at: Spot,
    time: Arc<OwnTime>,
    /// Its stream's other end goes with the thread.
    ends: UnixStream,
    done: Receiver<Result<Found, Nothing>>,
    /// What the card is looked at by once the try is over.
    left: Left,
}

/// What a card that just gave the link up, or was tried, is looked at by, at once and when its driver had a moment to
/// leave what tells of a crash. Nothing is asked of the card for that: the host may be joining.
#[derive(Clone, Debug, Default, PartialEq)]
struct Left {
    /// When it did.
    since: u64,
    /// What its crashes had left before the link came.
    dumps: BTreeSet<OsString>,
}

impl Left {
    /// This, with what is still to be seen of the `older` time before: that a crash of then left
    /// something only once the link was back.
    fn after(self, older: Option<Left>) -> Left {
        let dumps = older.map_or(self.dumps, |older| older.dumps);
        Left { dumps, ..self }
    }
}

/// What a guest that waits for the radio asked for.
#[derive(Clone, Debug)]
struct Waits {
    since: u64,
    address: Address,
    channels: Channels,
    /// Where its link was, for one that had it until the host began to join a network. It is told that
    /// its radio is on no slot meanwhile, and nothing of the join.
    before: Option<Follow>,
}

impl Waits {
    /// Whether it may go on to wait at `now`.
    fn may_wait(&self, now: u64) -> bool {
        let most = if self.before.is_some() { PAUSED } else { WAITS };
        now.saturating_sub(self.since) < most
    }

    /// Whether it waits for what keeps the radio from it. One that had it before is told of nothing that
    /// may pass by itself: between two access points the host is on none, and one that has weak ones has a
    /// link that comes and goes too often for a moment.
    fn waits_for(&self, why: &Why) -> bool {
        let passes = matches!(why, Why::Now(_) | Why::Trying | Why::No(No::Now));
        let soon = matches!(why, Why::Joins | Why::Changed | Why::Unsaid);
        soon || self.before.is_some() && passes
    }
}

struct Guest {
    stream: UnixStream,
    inbox: Inbox,
    unread: Vec<u8>,
    has_radio: bool,
    /// Since when it waits for the radio while the host joins a network, and what it asked for.
    waits: Option<Waits>,
    /// Since when it waits to be told whether the card can, None where it doesn't.
    asks: Option<u64>,
    gone: bool,
}

/// What becomes of the link once it was looked at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    /// It goes on, if the host leaves it the card.
    GoesOn,
    /// It ends for this, and the card is tried before it gets another.
    Ends(Fell),
    /// It ends as the host joins a network, or is about to.
    Joins,
    /// It ends, and there is none on this card any more.
    LeavesTheCard,
}

impl Next {
    /// By whether the card `crashed`, how the radio `stands`, and, where it does, whether the host
    /// `joins` a network.
    fn of(crashed: bool, stands: Result<(), Fell>, joins: impl FnOnce() -> bool) -> Next {
        match stands {
            _ if crashed => Next::LeavesTheCard,
            Err(why) => Next::Ends(why),
            Ok(()) if joins() => Next::Joins,
            Ok(()) => Next::GoesOn,
        }
    }
}

struct Service {
    given: Given,
    events: Option<Socket>,
    guests: Vec<Guest>,
    radio: Option<InUse>,
    work: Option<Work>,
    memory: Memory,
    /// From when on a card may be tried.
    tries: u64,
    /// The channels on which a card was silent, each left out while the host's connections on the
    /// card stay as they were.
    silent: Vec<Spot>,
    /// Whether nodes meet on 149, as a link found that was beside a connection there: the card's number, the
    /// host's connections on it then, and the answer, which holds for as long as they are the same.
    second: Option<(u32, Vec<Interface>, bool)>,
    /// What a guest was told last to plan for.
    plan: Plan,
    counts: Counts,
    start: Instant,
    /// Since when there is no guest.
    alone: u64,
    joins: Often,
    /// The joins of each card's host, by the card's number.
    hosts: BTreeMap<u32, Joins>,
    /// The cards that just gave the link up, by the names of their seats.
    left: BTreeMap<String, (Seat, Left)>,
    /// When the computer was last seen to use each card, by its number.
    seen: BTreeMap<u32, u64>,
    /// The host's own interfaces, as the kernel last listed them.
    there: Vec<Interface>,
    /// The signs of joins that nobody has judged yet, by the numbers of a card and its interface, in
    /// the order they came.
    signs: Vec<(u32, u32, Sign)>,
    /// Whether the kernel said anything since the last look that another may find.
    changed: bool,
    /// Why there was no radio for a guest, as the log last said so: a guest asks every few seconds.
    no: String,
    /// When the kernel last lost some of what it says, or nobody listened: that may have been a join.
    gap: Option<u64>,
    /// The link while it goes to another channel, which the card's radio does by itself.
    goes: Option<Goes>,
    /// How far apart the beacons of the access point of each interface are, by the interface's number.
    every: BTreeMap<u32, u16>,
    /// The cards whose driver didn't say whether the host's connection is ready, as it was last asked.
    unsaid: BTreeSet<u32>,
    /// The interfaces of the last link of which nobody said that they are gone. The kernel gives no number
    /// to a second one.
    leaving: Vec<u32>,
    /// For tests: what the kernel says of the interfaces' networks, and one that is in order after that.
    #[cfg(test)]
    joined: std::collections::VecDeque<io::Result<Option<kernel::Joined>>>,
}

/// A link that is on its way to another channel.
struct Goes {
    card: u32,
    its_own: [u32; 2],
    /// Whether the host lost its connection meanwhile, by nobody's choice.
    lost: bool,
}

#[allow(
    clippy::disallowed_methods,
    reason = "the frames' time on the air, which goes on whatever a guest does"
)]
pub(crate) fn now() -> Instant {
    Instant::now()
}

/// When `wait` from now is over.
pub(crate) fn after(wait: Duration) -> Instant {
    let now = now();
    now.checked_add(wait).unwrap_or(now)
}

/// Counts one, and says the first of its kind.
fn count(of: &mut u64, what: &str) {
    if *of == 0 {
        log::warn!("left out: {what}");
    }
    *of = of.saturating_add(1);
}

/// Counts a frame of `len` bytes, its radiotap header included, that the kernel didn't take.
fn untaken(counts: &mut Counts, len: usize, e: &io::Error) {
    if e.raw_os_error() == Some(libc::EMSGSIZE) {
        let what = format!("a VM's frames longer than the kernel takes, the first of {len} bytes");
        count(&mut counts.longer, &what);
    } else {
        let what = format!("frames the kernel didn't take: {e}");
        count(&mut counts.unsent, &what);
    }
}

/// Serves guests until the service is told to stop, or has none for long enough.
///
/// # Errors
/// The kernel's, of the wait for what comes next.
pub fn run(given: Given) -> io::Result<()> {
    given.listener.set_nonblocking(true)?;
    let events = kernel::events()
        .inspect_err(|e| log::warn!("the host's Wi-Fi is not watched: {e}"))
        .ok();
    let file = given
        .state
        .as_ref()
        .map(|s| std::fs::read_to_string(s.join(CARDS)));
    let memory = file.map_or_else(Memory::default, |f| {
        Memory::read(&f.unwrap_or_default(), &host::start())
    });
    // While the service runs. A second one, started by hand, leaves the first one's alone.
    let _alone = given.state.as_deref().and_then(|state| {
        let lock = std::fs::File::create(state.join("lock")).ok()?;
        lock.try_lock().ok()?;
        clean_up(given.card);
        Some(lock)
    });
    let mut service = Service {
        given,
        events,
        guests: Vec::new(),
        radio: None,
        work: None,
        memory,
        tries: 0,
        silent: Vec::new(),
        second: None,
        plan: Plan::default(),
        counts: Counts::default(),
        start: now(),
        alone: 0,
        joins: Often::new(JOINS, JOINS_AT_ONCE),
        hosts: BTreeMap::new(),
        left: BTreeMap::new(),
        seen: BTreeMap::new(),
        there: Vec::new(),
        signs: Vec::new(),
        changed: false,
        no: String::new(),
        gap: None,
        goes: None,
        every: BTreeMap::new(),
        unsaid: BTreeSet::new(),
        leaving: Vec::new(),
        #[cfg(test)]
        joined: std::collections::VecDeque::new(),
    };
    let result = service.serve();
    service.give_back("the service ends");
    service.leave_the_try();
    service.look_at_the_left(true);
    result
}

/// Deletes what a service before this one could have left on the cards, by the exact names. The
/// kernel deletes such itself, so there is none but on a kernel that doesn't.
fn clean_up(only: Option<u32>) {
    let Ok(mut wifi) = Wifi::new() else { return };
    for i in wifi.interfaces().unwrap_or_default() {
        if only.is_none_or(|n| n == i.card)
            && names(i.card).contains(&i.name)
            && let Some(index) = i.index
            && wifi.delete(index).is_ok()
        {
            log::warn!("an interface of an earlier run was still there");
        }
    }
}

/// What to wait for on a descriptor.
fn wait(fd: RawFd, events: libc::c_short) -> libc::pollfd {
    libc::pollfd {
        fd,
        events,
        revents: 0,
    }
}

impl Service {
    fn now(&self) -> u64 {
        u64::try_from(now().saturating_duration_since(self.start).as_micros()).unwrap_or(u64::MAX)
    }

    fn serve(&mut self) -> io::Result<()> {
        loop {
            let mut waits = vec![
                wait(self.given.stop.as_raw_fd(), libc::POLLIN),
                wait(self.given.listener.as_raw_fd(), libc::POLLIN),
                wait(self.events.as_ref().map_or(-1, Socket::fd), libc::POLLIN),
                wait(
                    self.radio.as_ref().map_or(-1, |_| self.given.packets.fd()),
                    libc::POLLIN,
                ),
                wait(
                    self.work.as_ref().map_or(-1, |w| w.ends.as_raw_fd()),
                    libc::POLLIN,
                ),
            ];
            for guest in &self.guests {
                let writes = if guest.unread.is_empty() {
                    0
                } else {
                    libc::POLLOUT
                };
                waits.push(wait(guest.stream.as_raw_fd(), libc::POLLIN | writes));
            }
            let count = libc::nfds_t::try_from(waits.len()).unwrap_or(0);
            // Until the next frame's turn, rounded up.
            let turn = self.radio.as_ref();
            let turn = turn.and_then(|r| r.radio.wait(self.now()));
            let turn = turn.map_or(1000, |us| (us / 1000).saturating_add(1).min(1000));
            let mut until = libc::c_int::try_from(turn).unwrap_or(1000);
            if self.guests.iter().any(|g| g.waits.is_some()) {
                until = until.min(WAITS_LOOKS);
            }
            if self.changed && self.radio.is_some() {
                until = 0;
            }
            // SAFETY: the list is live and of the length given.
            let ready = unsafe { libc::poll(waits.as_mut_ptr(), count, until) };
            if ready < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            let came: Vec<bool> = waits.iter().map(|w| w.revents != 0).collect();
            let came = |n: usize| came.get(n).copied().unwrap_or(false);
            if came(0) {
                return Ok(());
            }
            if came(2) {
                self.events();
            }
            self.look(false);
            if came(3) {
                self.hear();
            }
            let guests = self.guests.len();
            if came(4) {
                self.finish();
            }
            for n in 0..guests {
                if came(n.saturating_add(5)) {
                    self.listen(n);
                }
            }
            self.stop_searches();
            self.send_held();
            self.leave_the_silent();
            self.follow();
            if came(1) {
                self.accept();
            }
            self.part();
            self.answer_the_late();
            self.join_the_waiting();
            self.look_at_the_left(false);
            if self.given.ends
                && self.guests.is_empty()
                && self.work.is_none()
                && self.now().saturating_sub(self.alone) >= IDLE
            {
                return Ok(());
            }
        }
    }

    fn accept(&mut self) {
        while let Ok((stream, _)) = self.given.listener.accept() {
            if self.guests.len() >= MOST_GUESTS || stream.set_nonblocking(true).is_err() {
                continue;
            }
            self.guests.push(Guest {
                stream,
                inbox: Inbox::default(),
                unread: Vec::new(),
                has_radio: false,
                waits: None,
                asks: None,
                gone: false,
            });
        }
    }

    /// Lets go of the guests that are gone, and of the radio with the one that had it.
    fn part(&mut self) {
        let had = self.guests.iter().any(|g| g.has_radio && g.gone);
        let before = self.guests.len();
        self.guests.retain(|g| !g.gone);
        if had {
            self.give_back("its VM left the link");
        }
        if before > 0 && self.guests.is_empty() {
            self.alone = self.now();
        }
    }

    /// Reads what the guest numbered `n` says.
    fn listen(&mut self, n: usize) {
        let mut buffer = [0; 4096];
        for _ in 0..MOST_TAKEN {
            let Some(guest) = self.guests.get_mut(n) else {
                return;
            };
            guest.write(&[]);
            let len = match guest.stream.read(&mut buffer) {
                Ok(len) if len > 0 => len,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => return,
                _ => {
                    guest.gone = true;
                    return;
                }
            };
            guest.inbox.take(buffer.get(..len).unwrap_or_default());
            loop {
                let Some(guest) = self.guests.get_mut(n) else {
                    return;
                };
                let message = guest.inbox.message().map(|m| m.map(|m| Order::read(&m)));
                match message {
                    Ok(None) => break,
                    Ok(Some(Some(order))) => self.order(n, order),
                    Ok(Some(None)) | Err(_) => {
                        log::warn!("a VM's process sent what is no message");
                        guest.gone = true;
                        return;
                    }
                }
            }
        }
    }

    fn order(&mut self, n: usize, order: Order) {
        let answer = match order {
            Order::Which => {
                // While a card is tried the kernel may be long about any question.
                if self.work.is_none() {
                    let place = self.place(Channels::ALL, false);
                    let of = |p: Place| plan(&p.card, &p.there);
                    self.plan = place.map_or_else(|_| Plan::default(), of);
                }
                Report::May(self.plan)
            }
            Order::Can => {
                let now = self.now();
                if let Some(guest) = self.guests.get_mut(n) {
                    guest.asks.get_or_insert(now);
                }
                self.say_can(None);
                return;
            }
            Order::Join(address, channels) => {
                let waits = Waits {
                    since: self.now(),
                    address,
                    channels,
                    before: None,
                };
                match self.join(n, waits) {
                    Some(report) => report,
                    None => return,
                }
            }
            Order::Send { number, one, bytes } => {
                let has_radio = self.guests.get(n).is_some_and(|g| g.has_radio);
                let frame = Frame {
                    number,
                    one,
                    bytes,
                    lasts: 0,
                    waited: Waited::default(),
                };
                let outcome = if has_radio {
                    self.send(frame)
                } else {
                    Some(false)
                };
                let Some(heard) = outcome else { return };
                Report::Sent { number, heard }
            }
            Order::Plans(channels) => {
                let has_radio = self.guests.get(n).is_some_and(|g| g.has_radio);
                let waits = self.guests.get_mut(n).and_then(|g| g.waits.as_mut());
                if let Some(before) = waits.and_then(|w| w.before.as_mut()) {
                    before.plans(Sequence::over(channels));
                }
                if let Some(used) = self.radio.as_mut().filter(|_| has_radio) {
                    used.follow.plans(Sequence::over(channels));
                    used.takes_the_plan();
                }
                return;
            }
        };
        if let Some(guest) = self.guests.get_mut(n) {
            guest.write(&answer.bytes());
        }
    }

    /// The place a guest that was told of `channels` has now, or would have were the link free. Where
    /// `tries`, a card nobody tried, or whose last link ended by a fault, is tried first: there is no
    /// place until that is done.
    fn place(&mut self, channels: Channels, tries: bool) -> Result<Place, Why> {
        self.look_at_the_left(true);
        let asks = "the host's Wi-Fi can't be asked";
        let mut wifi = Wifi::new().map_err(passing(asks))?;
        let mut cards = wifi.cards().map_err(passing(asks))?;
        cards.retain(|c| self.given.card.is_none_or(|n| n == c.number));
        if !self.listens() {
            let says = "what the host's Wi-Fi does can't be watched";
            return Err(Why::Now(says.into()));
        }
        let mut why = Why::No(No::Card);
        for mut card in cards {
            let seat = match seated(Seat::of(card.number)) {
                Ok(seat) => seat,
                Err(no) => {
                    why = why.or(no);
                    continue;
                }
            };
            let mut there = wifi.interfaces().map_err(passing(asks))?;
            if !self.is_given_back(&there) {
                return Err(Why::Now("the last link is still on its card".into()));
            }
            // A guest that starts while another has the link is told what the card can do, and not of
            // the one channel the link is on just then.
            if let Some(used) = &self.radio {
                used.radio.leave_its_own_out(&mut there);
            }
            // Whatever left it there: the kernel lets none of the same name in beside it.
            if there.iter().any(|i| names(card.number).contains(&i.name)) {
                why = why.or(Why::Now("the last link is still on its card".into()));
                continue;
            }
            self.leave_out(&mut card, &there);
            let (channel, mhz) = match place(&card, &there, channels) {
                Ok(at) => at,
                Err(no) => {
                    why = why.or(Why::No(no));
                    continue;
                }
            };
            let here = Place {
                wifi: Wifi::new().map_err(passing(asks))?,
                card: card.clone(),
                there,
                channel,
                mhz,
            };
            let known = self.known(&seat);
            let seat_card = here.card.number;
            let now = self.now();
            let uses = card::uses(&here.card, &here.there);
            let lately =
                (self.seen.get(&seat_card)).is_some_and(|at| now.saturating_sub(*at) < QUIET);
            let beside = self.beside(&seat);
            if let Some(off) = kept_off(
                &seat.driver,
                here.mhz,
                &here.card.bands,
                known,
                &uses,
                lately,
                beside,
            ) {
                if !uses.is_empty() {
                    self.seen.insert(seat_card, now);
                }
                why = why.or(off);
                continue;
            }
            // A try beside a connection said less than one without.
            let half = uses.is_empty() && self.memory.is_by_half(&seat.name);
            match known.filter(|_| !half) {
                Some(Found::Can) => return Ok(here),
                None if !tries => return Ok(here),
                None if self.now() < self.tries => {
                    let says = "it was tried a moment ago, and that came to nothing";
                    why = why.or(Why::Now(says.into()));
                }
                None => {
                    // First, so that no event is missed between the two.
                    let watch = Watch::new(seat_card).map_err(passing(asks))?;
                    if let Some(now) = self.joins_at(&here) {
                        why = why.or(now);
                    } else {
                        self.try_card(seat, here, watch)?;
                        return Err(Why::Trying);
                    }
                }
                Some(found) => why = why.or(Why::Tried(found)),
            }
        }
        Err(why)
    }

    /// Why the card at `seat` gets no link beside a connection for now, whatever its driver. The kernel
    /// keeps what one crash left for some minutes, and none of another until then, which would not be
    /// seen. And a computer that lost its connection twice, each time as the link had just come beside
    /// it, may have lost it by that.
    fn beside(&self, seat: &Seat) -> Option<&'static str> {
        let early = self.memory.broke(&seat.name, host::runs() / 1_000_000);
        if !seat.dumps().is_empty() {
            Some(
                "its driver reported a fault some minutes ago. Wait five minutes, and start the VM \
                 again",
            )
        } else if early >= EARLY_ENOUGH {
            Some(
                "the computer lost its connection twice in the last hour, right after AirDrop had \
                 begun to share the card. Connect the computer by cable and disconnect it from \
                 Wi-Fi, or start the VM again in an hour",
            )
        } else {
            None
        }
    }

    /// Has the second thread try the card at `seat`. There is one at a time.
    fn try_card(&mut self, seat: Seat, here: Place, watch: Watch) -> Result<(), Why> {
        log::info!("the Wi-Fi card is tried once");
        self.plan = plan(&here.card, &here.there);
        let at = Spot {
            card: here.card.number,
            channel: here.channel,
            mhz: here.mhz,
            connections: connections(&here.card, &here.there),
        };
        (self.memory).begins(&seat.name, &host::release(), &host::start());
        self.keep();
        let left = self.evidence(&seat);
        let (dumps, packets) = (left.dumps.clone(), Arc::clone(&self.given.packets));
        let (of, time) = (seat.clone(), watch.time());
        let (tell, done) = sync_channel(1);
        let begun = UnixStream::pair().and_then(|(ends, its)| {
            #[allow(
                clippy::disallowed_types,
                reason = "it calls no driver of a graphics card's"
            )]
            let thread = std::thread::Builder::new().name("reims-vgpu.awdl-try".into());
            thread.spawn(move || {
                let _ = tell.send(trial::run(&of, here, &packets, &dumps, watch));
                drop(its);
            })?;
            Ok(ends)
        });
        let ends = begun.map_err(|e| {
            self.memory.let_be(&seat.name);
            self.keep();
            self.leaves(seat.clone(), left.dumps.clone());
            passing("no thread to try the card on")(e)
        })?;
        self.work = Some(Work {
            seat,
            at,
            time,
            ends,
            done,
            left,
        });
        Ok(())
    }

    /// What the card at `seat` is looked at by once a try of it is over: what was to be seen before the
    /// try, and before a link that just ended. That is the try's to look for now.
    fn evidence(&mut self, seat: &Seat) -> Left {
        let left = Left {
            since: 0,
            dumps: seat.dumps(),
        };
        left.after(self.left.remove(&seat.name).map(|(_, left)| left))
    }

    /// Has the card at `seat` looked at, once it gave the link up or a try of it is over, by what its
    /// crashes had left before (`dumps`).
    fn leaves(&mut self, seat: Seat, dumps: BTreeSet<OsString>) {
        let since = self.now();
        let left = Left { since, dumps };
        let older = self.left.remove(&seat.name).map(|(_, left)| left);
        (self.left).insert(seat.name.clone(), (seat, left.after(older)));
        self.look_at_the_left(true);
    }

    /// The radio of a guest's that the card at `seat` was to make. Where there is none, as the host
    /// joins a network or the card doesn't take it, the card had it for a moment all the same.
    fn made<T>(
        &mut self,
        radio: io::Result<Option<T>>,
        seat: Option<&Seat>,
        dumps: &BTreeSet<OsString>,
    ) -> Result<T, Why> {
        let why = match radio {
            Ok(Some(radio)) => return Ok(radio),
            Ok(None) => Why::Joins,
            Err(e) => passing("the Wi-Fi card doesn't take the direct link")(e),
        };
        if let Some(seat) = seat {
            self.leaves(seat.clone(), dumps.clone());
        }
        Err(why)
    }

    /// Takes what the second thread found out.
    fn finish(&mut self) {
        let Some(work) = self.work.take() else { return };
        let seat = work.seat;
        let mut nothing = None;
        let card = work.at.card;
        match work.done.recv().map(|found| self.weighs(&seat, found)) {
            Ok(Ok(Found::Silent)) if work.at.may_be_silent() => {
                self.is_silent(work.at);
                self.memory.let_be(&seat.name);
                self.keep();
            }
            Ok(Ok(found)) => nothing = self.finds(&seat, found, once(found)),
            // Whatever the channel: no rule holds a command up.
            Ok(Err(Nothing::Held(why))) => nothing = self.finds(&seat, Found::Silent, &why),
            Ok(Err(Nothing::Now(why))) => nothing = Some(why),
            Ok(Err(Nothing::Lost)) => {
                nothing = Some("the computer's connection ended meanwhile".into());
            }
            // It ended with no word, as it broke.
            Err(_) => nothing = Some("the try broke off".into()),
        }
        if nothing.is_some() {
            // One that a join ended waits for that alone.
            if !self.joins_by_events(card) {
                self.tries = self.now().saturating_add(AGAIN);
            }
            self.memory.let_be(&seat.name);
            self.keep();
        }
        self.leaves(seat, work.left.dumps);
        self.say_can(nothing.map(Why::Now));
    }

    /// Keeps what a try of the card at `seat` `found`, which `says` in words. Gives these back where they
    /// are no verdict yet.
    fn finds(&mut self, seat: &Seat, found: Found, says: &str) -> Option<String> {
        log::info!("the Wi-Fi card was tried: {found:?}");
        self.note(seat, found);
        // One that isn't good is not tried again at once.
        if !matches!(found, Found::Can | Found::Beside) {
            self.tries = self.now().saturating_add(AGAIN);
        }
        if self.known(seat).is_none() {
            return Some(says.into());
        }
        if found.is_for_good() {
            log::warn!("the Wi-Fi card is left alone from now on: {says}");
        } else if matches!(found, Found::Silent | Found::Anew) {
            log::warn!("the Wi-Fi card is left alone until the computer starts again: {says}");
        }
        None
    }

    /// Says of a try that the service's end cuts off that it was none, but where it goes on for longer
    /// than one does: the card may be what holds it up. One that is over holds nothing up, however long
    /// nobody took what it found.
    fn leave_the_try(&mut self) {
        let Some(work) = self.work.take() else { return };
        // It may be over, and nobody took what it found yet.
        let (found, hangs) = taken(|| work.time.had(), || work.done.try_recv());
        match found.map(|found| self.weighs(&work.seat, found)) {
            Ok(Ok(found)) if found != Found::Silent || !work.at.may_be_silent() => {
                self.note(&work.seat, found);
            }
            Ok(Err(Nothing::Held(_))) => self.note(&work.seat, Found::Silent),
            Err(_) if hangs => {}
            _ => {
                self.memory.let_be(&work.seat.name);
                self.keep();
            }
        }
        self.leaves(work.seat, work.left.dumps);
    }

    /// What a try of the card at `seat` `found`, once a connection that the host lost meanwhile is
    /// counted.
    fn weighs(&mut self, seat: &Seat, found: Result<Found, Nothing>) -> Result<Found, Nothing> {
        if found == Err(Nothing::Lost) && !self.is_counted(seat) {
            return Ok(Found::Lost);
        }
        found
    }

    /// Counts a connection that the host lost right after a link came beside it on the card at `seat`,
    /// where its driver was shown to keep both. Whether it was: another card is not to cost the host a
    /// second one.
    fn is_counted(&mut self, seat: &Seat) -> bool {
        let shown = shown::shares(&seat.driver);
        if shown {
            let (release, start) = (host::release(), host::start());
            let up = host::runs() / 1_000_000;
            let all = self.memory.breaks(&seat.name, &release, &start, up);
            log::warn!(
                "the host's own connection was lost soon after the Wi-Fi card took a VM's direct link, \
                 {all} times in an hour"
            );
        }
        shown
    }

    /// Answers those that asked too long ago whether the card can.
    fn answer_the_late(&mut self) {
        let now = self.now();
        let late = |since: u64| now.saturating_sub(since) >= ANSWERS;
        if self.guests.iter().any(|g| g.asks.is_some_and(late)) {
            let why = "the card is still being tried, or doesn't answer";
            self.say_can(Some(Why::Now(why.into())));
        }
    }

    /// Answers the guests that asked whether the card can, where that is known by now. `why` is what
    /// keeps it from being known.
    fn say_can(&mut self, why: Option<Why>) {
        if self.guests.iter().all(|g| g.asks.is_none()) {
            return;
        }
        let Some((says, can)) = self.can(why) else {
            return;
        };
        let answer = Report::Can(can, says).bytes();
        for guest in self.guests.iter_mut().filter(|g| g.asks.is_some()) {
            guest.asks = None;
            guest.write(&answer);
        }
    }

    /// What holds for the card at `seat`, None for one that is to be tried.
    fn known(&self, seat: &Seat) -> Option<Found> {
        (self.memory).of(&seat.name, &host::release(), &host::start())
    }

    /// Keeps what was found out about a card.
    fn note(&mut self, seat: &Seat, found: Found) {
        let (release, start) = (host::release(), host::start());
        self.memory.note(&seat.name, found, &release, &start);
        self.keep();
    }

    /// Writes down what is known of the cards.
    fn keep(&self) {
        let Some(state) = &self.given.state else {
            return;
        };
        // Whole or not at all, and on the disk before the card is touched.
        let new = state.join("cards.new");
        let written = std::fs::File::create(&new)
            .and_then(|mut f| {
                f.write_all(self.memory.text().as_bytes())
                    .and_then(|()| f.sync_all())
            })
            .and_then(|()| std::fs::rename(&new, state.join(CARDS)));
        if let Err(e) = written {
            log::warn!("what was found out about the Wi-Fi card is not kept: {e}");
        }
    }

    /// Whether the card can carry the link, and [`check::Says::lines`] for the host's user. None while
    /// it is being tried. Where `why` is given it couldn't be tried.
    fn can(&mut self, why: Option<Why>) -> Option<(String, bool)> {
        let place = if let Some(why) = why {
            Err(why)
        } else if self.radio.is_some() {
            Ok(())
        } else if self.work.is_some() {
            Err(Why::Trying)
        } else {
            let place = self.place(Channels::ALL, true);
            place.and_then(|place| match self.unsaid.contains(&place.card.number) {
                true => Err(Why::Unsaid),
                false => Ok(()),
            })
        };
        let only = self.given.card;
        let asked = |service: &mut Service| {
            let said = check::driver_s(only, |card, there| {
                if let Some(used) = &service.radio {
                    used.radio.leave_its_own_out(there);
                }
                service.leave_out(card, there);
                Seat::of(card.number).map_or_else(Default::default, |seat| check::Stands {
                    driver: seat.driver,
                })
            });
            said.map_err(passing("the kernel"))
        };
        let why = match place {
            Ok(()) | Err(Why::No(_) | Why::InUse(_) | Why::Stops(_)) => match asked(self) {
                Ok(mut said) => {
                    let of = |s: &&Spot| only.is_none_or(|n| n == s.card);
                    for spot in self.silent.iter().filter(of) {
                        said.says = format!("{} {}", said.says, LeftOut::Silent.says(spot.channel));
                    }
                    return Some((said.lines(), said.can));
                }
                Err(why) => why,
            },
            Err(Why::Trying) => return None,
            Err(why) => why,
        };
        let says = match why {
            Why::Tried(Found::Hung | Found::Lost) => {
                "AirDrop for VMs is off: this computer's Wi-Fi card stopped when it carried \
                 AirDrop's link, or lost the computer's connection, which can have interrupted it \
                 for some seconds. It isn't tried again."
                    .into()
            }
            Why::Tried(Found::Silent | Found::Anew) => {
                "This computer's Wi-Fi card was tried twice with AirDrop for a VM, and didn't \
                 answer in time, didn't say what became of its frames, or ended it by itself, so it \
                 stays off until the computer starts again."
                    .into()
            }
            Why::Tried(_) => {
                "This computer's Wi-Fi card can't carry AirDrop for a VM: it was tried, and the \
                 card's driver refused."
                    .into()
            }
            why => format!(
                "Whether this computer's Wi-Fi card can carry AirDrop for a VM couldn't be tried \
                 now: {why}."
            ),
        };
        Some((says, false))
    }

    /// Answers the guests that wait for the radio while the host joins a network, as soon as that is
    /// over, or they waited for long enough.
    fn join_the_waiting(&mut self) {
        for n in 0..self.guests.len() {
            let waits = self.guests.get_mut(n).and_then(|g| g.waits.take());
            let Some(waits) = waits else {
                continue;
            };
            if let Some(report) = self.join(n, waits)
                && let Some(guest) = self.guests.get_mut(n)
            {
                guest.write(&report.bytes());
            }
        }
    }

    /// Asks the kernel for the host's own interfaces, and judges the signs by them. Where it doesn't
    /// say, those it listed last stand. Whether it did.
    fn lists(&mut self) -> bool {
        let there = match &mut self.radio {
            Some(used) => used.radio.there(),
            None => Wifi::new().and_then(|mut wifi| wifi.interfaces()),
        };
        let listed = there.is_ok();
        if let Ok(there) = there {
            self.is_given_back(&there);
            self.there = there;
        }
        self.take_the_signs(listed);
        listed
    }

    /// Whether the last link's interfaces are gone, where these are `there`.
    fn is_given_back(&mut self, there: &[Interface]) -> bool {
        let is = |index: &u32| there.iter().any(|i| i.index == Some(*index));
        if !self.leaving.is_empty() {
            self.leaving.retain(is);
            if self.leaving.is_empty() {
                log::info!(
                    "the Wi-Fi card is the host's alone again: the kernel took the link off it"
                );
            }
        }
        self.leaving.is_empty()
    }

    /// The host's own stations, and whether the connection of each stands: None where it has none.
    fn stations(&self) -> Vec<(Interface, Option<bool>)> {
        let stands = |i: &Interface| (!i.on.is_empty()).then(|| host::carries(&i.name));
        let its = self.there.iter().filter(|i| i.kind == card::STATION);
        its.map(|i| (i.clone(), stands(i))).collect()
    }

    /// Whether the kernel tells of the host's Wi-Fi. Where it didn't until now, that is as if it had lost
    /// some of it.
    fn listens(&mut self) -> bool {
        if self.events.is_none() {
            self.events = kernel::events().ok();
            if self.events.is_some() {
                self.misses();
            }
        }
        self.events.is_some()
    }

    /// Something of what the kernel says didn't come: any of that may have been a join's first step, on
    /// any card.
    fn misses(&mut self) {
        let now = self.now();
        self.gap = Some(now);
        for host in self.hosts.values_mut() {
            host.heard(Sign::Steps, false, now);
        }
        self.every.clear();
        if let Some(used) = &mut self.radio {
            used.heard_of = None;
        }
    }

    /// The joins of the host's on the card numbered `card`.
    fn host(&mut self, card: u32) -> &mut Joins {
        let gap = self.gap;
        self.hosts.entry(card).or_insert_with(|| {
            let mut host = Joins::default();
            if let Some(gap) = gap {
                host.heard(Sign::Steps, false, gap);
            }
            host
        })
    }

    /// Judges what events said of the host's joins, in the order it came: all of it where the
    /// interfaces were just `listed`, and else what needs no list. The rest waits for the next one, but
    /// for what came before a sign that says more. The kernel may take seconds for a list, so a sign
    /// counts from now on: one as old as that would be over by the carrier of a connection that was
    /// there before it.
    fn take_the_signs(&mut self, listed: bool) {
        if self.signs.is_empty() {
            return;
        }
        let (now, stations) = (self.now(), self.stations());
        for (card, interface, sign) in std::mem::take(&mut self.signs) {
            let is_a_station = stations.iter().any(|(i, _)| i.index == Some(interface));
            // What a connected computer's search was for is known without a list, and that one is over
            // says nothing where none waits.
            let waits = self.signs.iter().any(|(of, _, _)| *of == card);
            let at_once = match sign {
                Sign::Enters | Sign::Searched(For::Own) => true,
                Sign::Searched(For::Any) => listed || !waits,
                _ => listed,
            };
            let counts = sign.is_a_join_s() || is_a_station && at_once;
            if !counts {
                if !listed {
                    self.signs.push((card, interface, sign));
                }
                continue;
            }
            if sign.says_it_all() {
                self.signs.retain(|(of, _, _)| *of != card);
            }
            let stands =
                |(i, stands): &(Interface, Option<bool>)| i.card == card && *stands == Some(true);
            let stands = stations.iter().any(stands);
            if sign == Sign::Ended {
                self.seen.insert(card, now);
            }
            // The next access point has a time of its own between its beacons.
            if matches!(sign, Sign::Ended | Sign::Steps) {
                self.every.remove(&interface);
            }
            let of = (interface, self.every.get(&interface).copied());
            self.host(card).takes(sign, of, stands, now);
        }
    }

    /// Why no link is to begin on the card numbered `card` now: the host joins a network there, or is about
    /// to, or may be. Every start of a link on a card goes by this, and by what the events tell from here
    /// until the kernel is given the command ([`Service::joins_by_events`]). The kernel is asked last whether
    /// the host was let in, as that may keep the card busy for a moment, which a join has no time for.
    fn joins_on(&mut self, card: u32) -> Option<Why> {
        let asked = self.now();
        let listed = self.lists();
        if !self.joins_as_listed(card, listed, asked) && !self.joins_by_events(card) {
            if !listed {
                return Some(Why::Changed);
            }
            if self.is_let_in(card) && !self.joins_by_events(card) {
                return None;
            }
        }
        Some(if self.unsaid.contains(&card) {
            Why::Unsaid
        } else {
            Why::Joins
        })
    }

    /// The same for the `place` that was found: it is one only while the host's interfaces on the card are
    /// those it was found by.
    fn joins_at(&mut self, place: &Place) -> Option<Why> {
        let card = place.card.number;
        let of = |there: &[Interface]| -> Vec<_> {
            (there.iter().filter(|i| i.card == card).cloned()).collect()
        };
        let why = self.joins_on(card);
        why.or_else(|| (of(&place.there) != of(&self.there)).then_some(Why::Changed))
    }

    /// Whether every network that the host is on by the card numbered `card` let it in, as far as the
    /// kernel says. An interface may carry what is sent before that ([`host::carries`]).
    fn is_let_in(&mut self, card: u32) -> bool {
        let its = |i: &&Interface| i.card == card && i.kind == card::STATION && !i.on.is_empty();
        let its: Vec<_> = self.there.iter().filter(its).map(|i| i.index).collect();
        self.unsaid.remove(&card);
        for index in its {
            let said = index.map(|index| (index, self.joined(index)));
            if let Some((index, _)) = said {
                self.every.remove(&index);
            }
            match said {
                Some((index, Ok(Some(joined)))) if joined.let_in == Some(true) => {
                    self.every.extend(joined.every.map(|every| (index, every)));
                }
                said => {
                    let is_unsaid = |joined: kernel::Joined| joined.let_in.is_none();
                    if said.is_some_and(|(_, said)| said.map_or(true, |s| s.is_some_and(is_unsaid)))
                    {
                        self.unsaid.insert(card);
                    }
                    let now = self.now();
                    self.host(card).is_shut_out(now);
                    return false;
                }
            }
        }
        self.host(card).is_let_in();
        true
    }

    /// The network that the host's interface numbered `index` is on ([`Wifi::joined`]).
    fn joined(&mut self, index: u32) -> io::Result<Option<kernel::Joined>> {
        #[cfg(test)]
        return self.joined.pop_front().unwrap_or_else(|| {
            let index = u16::try_from(index).unwrap();
            let (let_in, every) = (Some(true), Some(index));
            Ok(Some(kernel::Joined { let_in, every }))
        });
        #[cfg(not(test))]
        Wifi::new()?.joined(index)
    }

    /// Whether it does as far as the events tell until now, with no question to the kernel. It may where
    /// a sign waits for the next list. What would keep a join waiting begins only right after this.
    fn joins_by_events(&mut self, card: u32) -> bool {
        self.hears();
        self.take_the_signs(false);
        let now = self.now();
        self.host(card).go_on(false, now) || self.has_signs(card)
    }

    /// [`Service::joins_on`] by the interfaces as they were last listed, for which the kernel was `asked`
    /// at that time: no sign is over by the wait for its answer. Only where they were `listed` just then
    /// does a station with a channel and no connection make one.
    fn joins_as_listed(&mut self, card: u32, listed: bool, asked: u64) -> bool {
        let (now, stations) = (self.now(), self.stations());
        let its = |is: bool| {
            let its =
                |(i, stands): &(Interface, Option<bool>)| i.card == card && *stands == Some(is);
            stations.iter().any(its)
        };
        let (stands, made) = (its(true), listed && its(false));
        if listed && stands || made {
            self.seen.insert(card, now);
        }
        if listed {
            let there = std::mem::take(&mut self.there);
            self.host(card).sees(&there, now);
            self.there = there;
        }
        let host = self.host(card);
        // One that is being made, which no event told of: the service was not there yet. Another that
        // stands on the card says nothing of that.
        if made && !host.go_on(false, asked) {
            host.heard(Sign::Steps, false, now);
        }
        host.go_on(stands && !made, asked)
    }

    /// Whether a sign of a join on the card numbered `card` waits for the next list. The end of a search
    /// for any network is none.
    fn has_signs(&self, card: u32) -> bool {
        let is = |(of, _, sign): &(u32, u32, Sign)| *of == card && !sign.is_an_end();
        self.signs.iter().any(is)
    }

    /// Leaves a card alone that stopped as it gave the link up, by what its driver leaves of that. Each
    /// is looked at once more after a while, or `now`.
    fn look_at_the_left(&mut self, now: bool) {
        let at = self.now();
        for (name, (seat, left)) in std::mem::take(&mut self.left) {
            let over = at.saturating_sub(left.since) >= LOOKS_BACK;
            if !over && !now {
                self.left.insert(name, (seat, left));
                continue;
            }
            if self.known(&seat).is_some_and(Found::is_for_good) {
                continue;
            }
            if seat.dumps().is_subset(&left.dumps) {
                if !over {
                    self.left.insert(name, (seat, left));
                }
                continue;
            }
            log::warn!("the Wi-Fi card crashed with a VM's direct link: it gets none any more");
            self.note(&seat, Found::Lost);
            let its = |used: &InUse| used.seat.as_ref().is_some_and(|of| of.name == name);
            if self.radio.as_ref().is_some_and(its) {
                self.let_go("the card stopped it");
            }
        }
    }

    /// Gives the guest numbered `n` the radio, where there is one and no other guest has it. None where
    /// it is kept waiting, as the host joins a network. One that had it before is let go of where it
    /// gets none.
    fn join(&mut self, n: usize, waits: Waits) -> Option<Report> {
        let had = waits.before.is_some();
        let report = self.make(n, waits)?;
        Some(match report {
            report if !had => report,
            Report::Joined(served) => Report::Moved(served),
            _ => {
                if let Some(guest) = self.guests.get_mut(n) {
                    guest.gone = true;
                }
                Report::Busy
            }
        })
    }

    /// Makes the radio for the guest numbered `n`, or says why it has none ([`Service::join`]).
    fn make(&mut self, n: usize, waits: Waits) -> Option<Report> {
        let Waits {
            address, channels, ..
        } = waits;
        // One that is off the card for a join has it back before another gets it.
        let mut others_wait = (self.guests.iter().zip(0..)).filter(|(_, of)| *of != n);
        let another = |g: &Guest| (g.waits.as_ref()).is_some_and(|w| w.before.is_some());
        if self.radio.is_some() || others_wait.any(|(g, _)| another(g)) {
            return Some(Report::Busy);
        }
        // One that had it waits through a try of its card too.
        if self.work.is_some() {
            return self.has_none(n, waits, &Why::Trying);
        }
        let around = Wifi::new().and_then(|mut wifi| {
            let there = wifi.interfaces()?;
            Ok(wifi.networks(&there))
        });
        let Ok(around) = around else {
            let says = "the host's Wi-Fi can't be asked";
            return self.has_none(n, waits, &Why::Now(says.into()));
        };
        if !gate::is_guests(address, &[around, kernel::addresses(true)].concat()) {
            self.say_no("its address is not one for a VM's");
            return Some(Report::Refused);
        }
        let made = self.place(channels, true).and_then(|place| {
            if let Some(why) = self.joins_at(&place) {
                return Err(why);
            }
            let (card, mhz, channel) = (place.card.clone(), place.mhz, place.channel);
            let wide = too_wide(&card, &place.there);
            // An end that takes no move is told of none.
            let may = if channels.moves() {
                others(&card, &place.there, channels, mhz)
            } else {
                Vec::new()
            };
            let seat = Seat::of(card.number);
            let dumps = seat.as_ref().map(Seat::dumps).unwrap_or_default();
            let now = self.now();
            if !self.joins.may(now) {
                return Err(Why::Now("it is asked for too often".into()));
            }
            let its = own(&card, &place.there).map(|(channel, _)| channel);
            let there = place.there.clone();
            let packets = Arc::clone(&self.given.packets);
            let radio = Radio::make(place, address, &packets, now, || {
                self.joins_by_events(card.number)
            });
            let mut radio = self.made(radio, seat.as_ref(), &dumps)?;
            radio.look_around(&there);
            if seat
                .as_ref()
                .is_some_and(|seat| seat.driver == shown::AX200)
                && let Err(error) = radio.listen_beside(now)
            {
                radio.end();
                return self.made(Err(error), seat.as_ref(), &dumps);
            }
            let mut follow = match &waits.before {
                Some(before) => before.back(channel),
                None => Follow::new(channel),
            };
            follow.own(its);
            follow.is(address);
            let found = self.second.as_ref();
            let same = |(of, on, _): &&(u32, Vec<Interface>, bool)| {
                *of == card.number && *on == connections(&card, &there)
            };
            if let Some((_, _, meets)) = found.filter(same) {
                follow.knows(*meets);
            }
            let mut used = InUse {
                radio,
                card,
                seat,
                lost: false,
                dumps,
                channels,
                around: now,
                may,
                planned: Vec::new(),
                first: mhz,
                follow,
                flow: Flow::default(),
                searches: Searches::default(),
                heard_of: kernel::searches()
                    .inspect_err(|e| log::warn!("the host's searches are not watched: {e}"))
                    .ok(),
                searched: now,
                stopped: 0,
                sent: Sent::default(),
                came: Came::default(),
                unread: Unread::default(),
                transfers: Transfers::default(),
                presence: Came::default(),
            };
            used.takes_the_plan_beside(&there);
            Ok((used, channel, wide))
        });
        match made {
            Ok((radio, channel, wide)) => {
                self.no.clear();
                log::info!(
                    "the Wi-Fi card is shared with a VM's direct link, on channel {channel}"
                );
                if let Some(channel) = wide {
                    log::info!("the direct link: {}", LeftOut::Wide.says(channel));
                }
                self.radio = Some(radio);
                if let Some(guest) = self.guests.get_mut(n) {
                    guest.has_radio = true;
                }
                Some(Report::Joined(Served {
                    channel,
                    slots: Slots::ALL,
                }))
            }
            Err(why) => self.has_none(n, waits, &why),
        }
    }

    /// What the guest numbered `n` is told that gets no radio now because of `why`, None where it goes on
    /// to wait.
    fn has_none(&mut self, n: usize, waits: Waits, why: &Why) -> Option<Report> {
        if waits.waits_for(why) && waits.may_wait(self.now()) {
            if let Some(guest) = self.guests.get_mut(n) {
                guest.waits = Some(waits);
            }
            return None;
        }
        if *why != Why::Trying {
            self.say_no(&why.to_string());
        }
        Some(if why.may_pass() {
            Report::Busy
        } else {
            Report::Refused
        })
    }

    /// Logs why a guest has no radio, where that is news.
    fn say_no(&mut self, why: &str) {
        if self.no != why {
            why.clone_into(&mut self.no);
            log::warn!("no radio for a VM's direct link: {why}");
        }
    }

    /// Sends the guest's frame, once it is its turn. Its outcome, None where that comes later.
    fn send(&mut self, frame: Frame) -> Option<bool> {
        let now = self.now();
        let Some(InUse { radio, .. }) = &mut self.radio else {
            return Some(false);
        };
        let to = gate::passes(&frame.bytes, radio.address);
        if to.is_none_or(|to| to.is_group() == frame.one || !radio.is_node(to)) {
            count(
                &mut self.counts.refused,
                "a VM's frame that is not the link's",
            );
            return Some(false);
        }
        let bytes = gate::cleared(frame.bytes);
        let frame = Frame { bytes, ..frame };
        // What the card never said anything of makes room.
        radio.count_the_lost(now);
        radio.shares(now);
        // An action frame waits for nothing, and would be lost to its node's few.
        let takes = !frame.one
            || radio.takes(frame.to())
            || Frame::acts(&frame.bytes) && radio.flights.room();
        let kbits = radio.kbits(frame.to());
        match radio.pace.given(frame, takes, kbits, now) {
            Turn::Now(frame) => self.transmit(frame),
            Turn::Later => None,
            Turn::Never => {
                self.crowded();
                Some(false)
            }
        }
    }

    fn crowded(&mut self) {
        count(
            &mut self.counts.crowded,
            "a VM's frames past its share of the air",
        );
    }

    /// Sends the frames that waited and whose turn it is.
    fn send_held(&mut self) {
        loop {
            let now = self.now();
            let Some(used) = &mut self.radio else { return };
            used.radio.shares(now);
            let Some((frame, goes)) = used.radio.next(now) else {
                return;
            };
            used.transfers.waited(&frame, goes);
            let number = frame.number;
            let outcome = if goes {
                self.transmit(frame)
            } else {
                self.crowded();
                Some(false)
            };
            if let Some(heard) = outcome
                && let Some(guest) = self.guests.iter_mut().find(|g| g.has_radio)
            {
                guest.write(&Report::Sent { number, heard }.bytes());
            }
        }
    }

    /// Has the radio go where the node that its guest exchanges data with is most, and come back,
    /// and tells the guest.
    fn follow(&mut self) {
        let now = self.now();
        let Some(used) = &mut self.radio else { return };
        let may: Vec<_> = used.may.iter().chain(&used.planned).copied().collect();
        let numbers: Vec<_> = may.iter().map(|(channel, _)| *channel).collect();
        let from = used.follow.channel();
        let Some(channel) = used.follow.next(&numbers, now) else {
            return;
        };
        let Some(to) = may.iter().copied().find(|(c, _)| *c == channel) else {
            return;
        };
        // A move that can't share the current connection would ask the kernel for
        // the same list on every turn. Events and the regular look keep it up to date.
        // Before an allowed move, go() still checks for a join and a new connection.
        if !used.stays(&card::uses(&used.card, &self.there), to.1) {
            return;
        }
        let slots = |channel| used.follow.slots(channel, now).unwrap_or(0);
        let (there, here) = (slots(channel), slots(from));
        // A move holds the card for longer than a look at the events does.
        self.look_again();
        let went = self.go(to);
        let Some(used) = &mut self.radio else { return };
        match went {
            Some(true) => {
                log::info!(
                    "the direct link goes to channel {channel}, where its node is in {there} of 16 \
                     slots, from channel {from}, where it is in {here}"
                );
                used.follow.moved(channel, now);
            }
            // Not there again.
            Some(false) => {
                used.may.retain(|(c, _)| *c != channel);
                used.planned.retain(|(c, _)| *c != channel);
                used.card.leave_out(to.1);
            }
            None => self.look(true),
        }
    }

    /// Has the radio go to the channel `to`, by its number and frequency, and tells the guest.
    /// Whether it did, None where it is on no channel now, or off the card as the host joins a network, or
    /// where it is as it was, as the kernel doesn't say how the host's Wi-Fi is.
    fn go(&mut self, to: (u8, u32)) -> Option<bool> {
        let now = self.now();
        let card = self.radio.as_ref()?.card.number;
        match self.joins_on(card) {
            None => {}
            Some(Why::Changed) => return None,
            Some(_) => {
                self.leave_for_a_join();
                return None;
            }
        }
        // What the host does may have changed since the channel was picked. The next look ends a link that
        // is not to be beside that.
        let used = self.radio.as_ref()?;
        if !used.stays(&card::uses(&used.card, &self.there), to.1) {
            return None;
        }
        if !card::keeps(&used.card, &self.there, to.1) {
            return Some(false);
        }
        // The host may begin a join between the stop and the start. The kernel is not asked then.
        let mut used = self.radio.take()?;
        let its_own = used.radio.its_own();
        let lost = false;
        self.goes = Some(Goes {
            card,
            its_own,
            lost,
        });
        let (went, lost) = used.radio.go(to, now, || self.joins_by_events(card));
        self.radio = Some(used);
        // First, as it says why the link ends: the card is tried again then.
        if self.goes.take().is_some_and(|goes| goes.lost) {
            self.lost_the_host_s();
        }
        let numbers = lost.iter().filter_map(|f| f.number);
        let went = match went {
            Ok(Some(went)) => Some(went),
            Ok(None) => {
                self.leaves_for_a_join(numbers.collect());
                None
            }
            Err(e) => {
                log::warn!("the direct link is on no channel: {e}");
                None
            }
        };
        self.radio.as_ref()?;
        let numbers = lost.iter().filter_map(|f| f.number);
        let sent = |number| Report::Sent {
            number,
            heard: false,
        };
        let mut news: Vec<Report> = numbers.map(sent).collect();
        if went == Some(true) {
            let (channel, _) = to;
            news.push(Report::Moved(Served {
                channel,
                slots: Slots::ALL,
            }));
        }
        if let Some(guest) = self.guests.iter_mut().find(|g| g.has_radio) {
            for report in news {
                guest.write(&report.bytes());
            }
        }
        went
    }

    /// Has the link leave a channel on which none of its frames go out, for one the card has a place
    /// for it on. A guest whose end takes no move, or a card with no other place, loses the radio:
    /// the guest asks for it again.
    fn leave_the_silent(&mut self) {
        let now = self.now();
        let Some(used) = &mut self.radio else { return };
        used.radio.count_the_lost(now);
        used.radio.ask(&self.given.packets, now);
        let (Some(why), (channel, mhz)) = (used.radio.mute(), used.radio.at()) else {
            return;
        };
        // One that can't be listed is so for a moment, or the link ends for that.
        let Ok(there) = used.radio.there() else {
            return;
        };
        log::warn!(
            "the direct link leaves channel {channel}: {}",
            why.says(channel)
        );
        if why == LeftOut::Silent {
            let spot = Spot {
                card: used.card.number,
                channel,
                mhz,
                connections: connections(&used.card, &there),
            };
            used.card.leave_out(mhz);
            self.silent.push(spot);
        }
        let to = place(&used.card, &there, used.channels);
        let to = to.ok().filter(|_| used.channels.moves());
        if let Some(to) = to
            && self.go(to) == Some(true)
            && let Some(used) = &mut self.radio
        {
            let (channel, mhz) = to;
            log::info!("the direct link goes to channel {channel}");
            used.first = mhz;
            used.may = others(&used.card, &there, used.channels, mhz);
            used.follow = used.follow.again(channel);
            used.follow
                .own(own(&used.card, &there).map(|(channel, _)| channel));
            used.takes_the_plan();
            return;
        }
        self.let_go("its frames don't go out there");
    }

    /// Has the link stay off the channel at `at`, where the card was silent.
    fn is_silent(&mut self, at: Spot) {
        log::warn!(
            "the Wi-Fi card is tried again on another channel: {}",
            LeftOut::Silent.says(at.channel)
        );
        self.silent.push(at);
    }

    /// Leaves out the channels on which `card` was silent, for as long as the host's connections on
    /// it are what they were then.
    fn leave_out(&mut self, card: &mut Card, there: &[Interface]) {
        let (now, number) = (connections(card, there), card.number);
        self.silent
            .retain(|s| s.card != number || s.connections == now);
        for spot in self.silent.iter().filter(|s| s.card == number) {
            card.leave_out(spot.mhz);
        }
    }

    /// Gives the card back, and tells the guest that had it.
    fn let_go(&mut self, why: &str) {
        self.give_back(why);
        for guest in self.guests.iter_mut().filter(|g| g.has_radio) {
            guest.has_radio = false;
            guest.write(&Report::Busy.bytes());
            guest.gone = true;
        }
    }

    /// Gives a frame to the card. Its outcome, None for one node's: the card tells that later. No
    /// node acknowledges a group's frame, and some drivers never say that it is out.
    fn transmit(&mut self, frame: Frame) -> Option<bool> {
        self.look_again();
        let to = frame.to();
        let Frame {
            number,
            one,
            mut bytes,
            mut lasts,
            ..
        } = frame;
        let now = self.now();
        let Some(used) = &mut self.radio else {
            return Some(false);
        };
        // Use the host's current channel after the last check for a join.
        if Frame::acts(&bytes) && used.seat.as_ref().is_some_and(|s| s.driver == shown::AX200) {
            let at = used.radio.at();
            // Start with the first announcement. A switch during a transfer
            // left retries high for a minute. Keep both streams available
            // when the radio can follow a peer to 5 GHz.
            if at == (6, 2437) && used.may.iter().chain(&used.planned).all(|p| *p == at) {
                frame::offer_one_stream(&mut bytes);
            } else if at == (149, 5745)
                && let Some(vht) = card::eighty(&used.card, &self.there)
                && let Some(wide) = frame::offer_eighty(&bytes, vht)
                && wide.len() <= kernel::ACTION_LIMIT
            {
                // Replace the original charge with one for the whole
                // frame. Charging the extra bytes separately rounds twice.
                let share = &mut used.radio.pace.share;
                share.settle(lasts, 0, now);
                lasts = Frame::action_time(one, wide.len());
                if !share.take_ahead(lasts, now) {
                    self.crowded();
                    return Some(false);
                }
                bytes = wide;
            }
        }
        let InUse {
            radio,
            card,
            follow,
            flow,
            ..
        } = used;
        // A group's data goes to each node near, and only so: some cards never send it. It is paid
        // for by the copy.
        let data = !one && !Frame::acts(&bytes);
        if data {
            radio.pace.share.settle(lasts, 0, now);
        }
        let near = if data {
            radio.near.now(now)
        } else {
            Vec::new()
        };
        let mut copies = 0;
        for node in near {
            if copies == near::MOST {
                break;
            }
            if !radio.takes(node) || !radio.answers(node, now) {
                continue;
            }
            let Some(copy) = copy_for(&bytes, node) else {
                break;
            };
            let lasts = airtime::once(copy.len(), radio.kbits(node));
            if radio.pace.share.take_ahead(lasts, now) && radio.know(node, now).is_ok() {
                let whole = radiotap::for_one(&copy);
                if let Err(e) = radio.send(&self.given.packets, &copy, &whole) {
                    untaken(&mut self.counts, whole.len(), &e);
                    continue;
                }
                radio.has(None, copy, lasts, now);
                radio.near.copied(node, now);
                copies = copies.saturating_add(1);
            }
        }
        if data {
            return Some(copies > 0);
        }
        if one {
            follow.met(to, now);
            if !Frame::acts(&bytes) {
                follow.data(to, now);
                flow.data(now);
            }
            radio.near.written(to, now);
            if !radio.answers(to, now) {
                self.counts.absent = self.counts.absent.saturating_add(1);
                return Some(false);
            }
            if let Err(e) = radio.know(to, now) {
                count(
                    &mut self.counts.unknown,
                    &format!("frames for a node the card doesn't take: {e}"),
                );
                return Some(false);
            }
        }
        let whole = if one {
            radiotap::for_one(&bytes)
        } else {
            radiotap::for_all(&bytes, card.antennas, radio.at().1)
        };
        if let Err(e) = radio.send(&self.given.packets, &bytes, &whole) {
            untaken(&mut self.counts, whole.len(), &e);
            return Some(false);
        }
        if one {
            radio.has(Some(number), bytes, lasts, now);
            return None;
        }
        Some(true)
    }

    /// Takes what the listener has: the outcomes of the guest's frames, and the link's frames.
    fn hear(&mut self) {
        let mut buffer = [0; packet::LONGEST];
        for _ in 0..MOST_TAKEN {
            let Some(got) = self.given.packets.next(&mut buffer) else {
                return;
            };
            let now = u64::try_from(now().saturating_duration_since(self.start).as_micros());
            let now = now.unwrap_or(u64::MAX);
            let (Some(used), Some(got)) = (&mut self.radio, radiotap::read(got)) else {
                continue;
            };
            let InUse {
                radio,
                follow,
                flow,
                sent,
                came,
                unread,
                transfers,
                presence,
                ..
            } = used;
            let from = got.frame.get(10..16);
            let reports = if let Some(heard) = got.sent {
                let Some(flight) = radio.outcome(&got, now) else {
                    continue;
                };
                let time = now.saturating_sub(flight.since);
                sent.add(&got, time);
                transfers.got(&got, now);
                transfers.was_with_the_card(got.frame, time);
                let Some(number) = flight.number else {
                    continue;
                };
                vec![Report::Sent { number, heard }]
            } else if from == Some(&radio.address.0) {
                continue;
            } else if session::is(got.frame) {
                if let Some(asked) = session::asked(got.frame, radio.address) {
                    transfers.asked(&asked, now);
                    self.decline(&asked, now);
                }
                continue;
            } else {
                let frames = gate::heard(got.frame);
                if frames.is_empty() {
                    count(&mut self.counts.long, "frames longer than the link has");
                    continue;
                }
                let from = from.and_then(|a| a.try_into().ok()).map(Address);
                if let Some(from) = from.filter(|from| radio.is_node(*from)) {
                    if got.frame.get(4..10) == Some(&radio.address.0) {
                        follow.met(from, now);
                    }
                    match frame::read(got.frame).map(|f| f.is) {
                        // A whole frame by which nodes find each other, from no access point.
                        Ok(Is::Action(a)) => {
                            radio.near.heard(from, got.signal, now);
                            radio.heard(from);
                            presence.add(&got);
                            transfers.heard(from, now);
                            let said = element::first(&a.elements, element::SEQUENCE);
                            if let Some(said) = said.and_then(|e| Sequence::read(e.value)) {
                                follow.heard(from, said, now);
                                let here = follow.channel();
                                if let Some(plan) = follow.plan(here, now) {
                                    transfers.here(here, plan);
                                }
                            }
                        }
                        Ok(Is::Data(_)) if got.frame.get(4..10) == Some(&radio.address.0) => {
                            follow.data(from, now);
                            flow.data(now);
                            came.add(&got);
                            transfers.got(&got, now);
                        }
                        Err(why) if got.frame.get(4..10) == Some(&radio.address.0) => {
                            unread.note(why);
                        }
                        _ => {}
                    }
                }
                let ago = got.time.map_or(0, |time| radio.stamp.ago(time, now));
                let report = |bytes| Report::Heard {
                    ago,
                    exact: got.time.is_some(),
                    signal: got.signal,
                    bytes,
                };
                frames.into_iter().map(report).collect()
            };
            if let Some(guest) = self.guests.iter_mut().find(|g| g.has_radio) {
                for report in reports {
                    guest.write(&report.bytes());
                }
            }
        }
    }

    /// Declines the session that a node `asked` for, unless the kernel answers it.
    fn decline(&mut self, asked: &Asked, now: u64) {
        self.look_again();
        let Some(InUse { radio, .. }) = &mut self.radio else {
            return;
        };
        if radio.sessions == session::Counts::default() {
            log::info!("a node asks for block acknowledgement, which the direct link has none of");
        }
        radio.sessions.add(asked);
        let Some(answer) = &asked.answer else { return };
        let lasts = gate::airtime(answer.len());
        let frame = Frame {
            number: 0,
            one: true,
            bytes: answer.clone(),
            lasts,
            waited: Waited::default(),
        };
        let to = frame.to();
        if !radio.is_node(to)
            || !radio.declines.may(now)
            || !radio.flights.room()
            || !radio.pace.share.take_ahead(lasts, now)
            || radio.know(to, now).is_err()
        {
            return;
        }
        let whole = radiotap::for_one(answer);
        if let Err(e) = radio.send(&self.given.packets, answer, &whole) {
            untaken(&mut self.counts, whole.len(), &e);
            return;
        }
        radio.has(None, frame.bytes, lasts, now);
        radio.sessions.declined = radio.sessions.declined.saturating_add(1);
    }

    /// Has the card give up the searches for networks of a host that is on none, while a file goes.
    fn stop_searches(&mut self) {
        let now = self.now();
        let Some(used) = &mut self.radio else { return };
        if now.saturating_sub(used.searched) < SEARCHES {
            return;
        }
        used.searched = now;
        let Some(events) = &used.heard_of else { return };
        let mut lost = false;
        events.take(|event| {
            lost |= event.is_empty();
            if let Some(word) = used.radio.word(event) {
                used.searches.heard(word, now);
            }
        });
        if lost {
            // The search that goes on may be another one by now.
            used.heard_of = None;
            return;
        }
        let goes = used.flow.goes(now) && !used.radio.is_beside_a_connection();
        let (_, mhz) = used.radio.at();
        let Some(search) = used.searches.stops(goes, mhz, now) else {
            return;
        };
        if let Err(e) = used.radio.stop_search(search) {
            log::warn!("the Wi-Fi card doesn't stop the host's search for networks: {e}");
            used.heard_of = None;
            return;
        }
        if used.stopped == 0 {
            log::info!("the host's searches for networks wait while a file goes over the link");
        }
        used.stopped = used.stopped.saturating_add(1);
    }

    /// Looks whether the radio is still what it was right before a frame goes, where the kernel said
    /// anything since: once it took the group owner away, as it does when the host sleeps, the card
    /// has none of its nodes either ([`gate::unfit`]).
    fn look_again(&mut self) {
        if self.events() {
            self.look(true);
        }
    }

    /// Reads what the kernel says of the host's Wi-Fi, and says whether it said anything but that a
    /// search comes or goes. A connection that nobody ended, and that is lost right after the link came to
    /// the card or to its channel, may be the link's doing. The card gets none any more then, or where its
    /// driver was shown to keep both none beside a connection for now, once that happened twice. Signs of
    /// a join are judged at once where there is no link, and else by the look that follows.
    fn events(&mut self) -> bool {
        self.hears();
        if self.radio.is_none() && !(self.signs.is_empty() && self.leaving.is_empty()) {
            self.lists();
        }
        self.changed
    }

    /// [`Service::events`] with no question to the kernel: signs of a join wait for that.
    fn hears(&mut self) {
        let Some(events) = &self.events else {
            return;
        };
        let goes = self.goes.as_ref();
        let of = self.radio.as_ref();
        let of = of.map(|used| (used.card.number, used.radio.its_own()));
        let of = of.or(goes.map(|goes| (goes.card, goes.its_own)));
        let card = of.map(|(card, _)| card);
        let (mut lost, mut signs, mut others) = (false, Vec::new(), false);
        let mut gap = false;
        events.take(|event| {
            gap |= event.is_empty();
            let sign = joins::sign(event, &self.there);
            signs.extend(sign);
            if !searches::is_one(event) || sign.is_some_and(|(_, _, sign)| !sign.is_an_end()) {
                others = true;
            }
            let end = ends::end(event).filter(|end| Some(end.card) == card);
            let Some(end) = end else { return };
            log::info!("the host's own connection, beside a VM's direct link: {end}");
            lost |= !end.chosen;
        });
        if gap {
            log::warn!("the kernel lost some of what it said of the host's Wi-Fi");
            self.misses();
            // The hold is of a card that has the link, whatever was known of its host.
            card.map(|card| self.host(card));
            others = true;
        }
        signs.retain(|(_, interface, _)| !of.is_some_and(|(_, own)| own.contains(interface)));
        for sign in signs {
            // The last of each is enough.
            self.signs.retain(|earlier| *earlier != sign);
            self.signs.push(sign);
        }
        self.changed |= others || !self.signs.is_empty();
        if let Some(goes) = &mut self.goes {
            goes.lost |= lost;
        } else if lost {
            self.lost_the_host_s();
        }
    }

    /// The host lost its connection with the link on the card, by nobody's choice.
    fn lost_the_host_s(&mut self) {
        let now = self.now();
        if let Some(used) = &mut self.radio {
            used.lost = true;
        }
        let its = self.radio.as_ref();
        if let Some(used) = its.filter(|used| used.radio.is_new(now)) {
            let seat = used.seat.clone();
            if seat.is_some_and(|seat| self.is_counted(&seat)) {
                self.let_go("the host's own connection is gone");
                self.keep();
            } else {
                log::warn!(
                    "the host's own connection was lost as the Wi-Fi card took a VM's direct link: \
                     the card gets none any more"
                );
                self.leave_the_card("the host's own connection is gone");
            }
        }
    }

    /// Gives the card back for good, as it stopped or lost the host's connection with the link on it.
    fn leave_the_card(&mut self, why: &str) {
        if let Some(seat) = self.radio.as_ref().and_then(|used| used.seat.clone()) {
            self.note(&seat, Found::Lost);
        }
        self.let_go(why);
    }

    /// Whether the radio is still what it was, on an event of the host's Wi-Fi's and now and then. The
    /// kernel lists the interfaces once for all of it, and once more where that fails at once. A join
    /// waits for none of that: what needs no list is judged first.
    fn look(&mut self, changed: bool) {
        let now = self.now();
        let Some(used) = &mut self.radio else {
            return;
        };
        let radio = &mut used.radio;
        if !changed && !self.changed && now.saturating_sub(radio.looked) < LOOKS {
            return;
        }
        radio.looked = now;
        let number = used.card.number;
        let mut questions = 0;
        let (crashed, there, asked) = loop {
            self.take_the_signs(false);
            let now = self.now();
            // Nothing says that the rest are of no join.
            let unjudged = questions == QUESTIONS && self.has_signs(number);
            let Some(used) = &mut self.radio else { return };
            if used.crashed() {
                break (true, None, now);
            }
            let goes_on = (self.hosts.get_mut(&number)).is_some_and(|host| host.go_on(false, now));
            if goes_on || unjudged {
                self.leave_for_a_join();
                return;
            }
            if questions == QUESTIONS {
                break (false, None, now);
            }
            self.changed = false;
            if let Ok(there) = used.radio.interfaces() {
                break (false, Some(there), now);
            }
            // One failed question says nothing of the link. A join may have begun meanwhile.
            questions = match self.now().saturating_sub(now) {
                QUICK.. => QUESTIONS,
                _ => questions.saturating_add(1),
            };
            self.events();
        };
        let now = self.now();
        let Some(used) = &mut self.radio else { return };
        let stands = used.radio.stands_by(there.as_deref(), now);
        let mut younger = false;
        if let Some(mut there) = there {
            younger = used.radio.has_a_younger(&there);
            used.radio.leave_its_own_out(&mut there);
            self.there = there;
            self.take_the_signs(true);
        }
        // A join may have begun meanwhile. A sign that came after the list waits for the next.
        self.hears();
        self.take_the_signs(false);
        let next = Next::of(crashed, stands, || {
            self.joins_as_listed(number, true, asked)
        });
        if next == Next::LeavesTheCard {
            log::warn!("the Wi-Fi card crashed with a VM's direct link: it gets none any more");
            self.leave_the_card("the card stopped it");
            return;
        }
        if next == Next::Joins {
            self.leave_for_a_join();
            return;
        }
        let Some(used) = &mut self.radio else { return };
        let Next::Ends(why) = next else {
            if !used.stays(&card::uses(&used.card, &self.there), used.radio.at().1) {
                self.seen.insert(number, now);
                self.let_go("the host uses the card itself");
                return;
            }
            if younger {
                self.steps_aside("another interface came to the card", Vec::new());
                return;
            }
            if used
                .seat
                .as_ref()
                .is_some_and(|seat| seat.driver == shown::AX200)
                && used.radio.listen_beside(now).is_err()
            {
                self.let_go("the card stopped it");
                return;
            }
            used.radio.count_the_lost(now);
            tell(&mut used.transfers, now, false);
            self.look_beside();
            self.look_around(now);
            return;
        };
        // The host's connection needs the channel: that is nobody's fault.
        used.lost |= why != Fell::Channel;
        self.let_go(&why.to_string());
    }

    /// Gives the card back for as long as the host joins a network, whatever its driver: where that
    /// was not shown to keep both, the link stays off for the connection too. Where it was, on some band
    /// at least, the guest keeps its link: its radio is on no slot until the join is over, and then
    /// back. macOS asks for a link that ended again only after some ten seconds, and a computer that
    /// goes from one access point to another would end each transfer.
    fn leave_for_a_join(&mut self) {
        self.leaves_for_a_join(Vec::new());
    }

    /// The same where the card gave these frames of the guest's back before, by their numbers.
    fn leaves_for_a_join(&mut self, lost: Vec<u64>) {
        let Some(used) = &self.radio else { return };
        let host = self.hosts.get(&used.card.number);
        let why = host.map_or_else(|| Joins::default().what(), Joins::what);
        self.steps_aside(why, lost);
    }

    /// Gives the card back for now, and the guest keeps its link where the card's driver was shown to keep
    /// both: it is back as soon as nothing says that the host joins a network.
    fn steps_aside(&mut self, why: &str, mut lost: Vec<u64>) {
        let since = self.now();
        let Some(used) = &mut self.radio else { return };
        let shown = |seat: &Seat| shown::shares(&seat.driver);
        if used.lost || !used.channels.moves() || !used.seat.as_ref().is_some_and(shown) {
            self.let_go(why);
            return;
        }
        let waits = Waits {
            since,
            address: used.radio.address,
            channels: used.channels,
            before: Some(used.follow.clone()),
        };
        let nowhere = Report::Moved(Served {
            channel: used.follow.channel(),
            slots: Slots::default(),
        });
        let flights = used.radio.flights.all().into_iter();
        lost.extend(flights.filter_map(|f| f.number));
        lost.extend(used.radio.pace.all());
        self.give_back(why);
        if let Some(guest) = self.guests.iter_mut().find(|g| g.has_radio) {
            guest.has_radio = false;
            guest.waits = Some(waits);
            // First, so that it sends none of the others again.
            guest.write(&nowhere.bytes());
            for number in lost {
                let heard = false;
                guest.write(&Report::Sent { number, heard }.bytes());
            }
        }
    }

    /// Has the radio find out who is around, now and then.
    fn look_around(&mut self, now: u64) {
        if let Some(used) = &mut self.radio
            && now.saturating_sub(used.around) >= LOOKS_AROUND
        {
            used.around = now;
            used.radio.look_around(&self.there);
        }
    }

    /// Has the radio go by where the host's own connection is now.
    fn look_beside(&mut self) {
        let Some(used) = &mut self.radio else { return };
        if !used.channels.moves() {
            return;
        }
        let there = &self.there;
        let its = own(&used.card, there).map(|(channel, _)| channel);
        used.follow.own(its);
        let may = others(&used.card, there, used.channels, used.first);
        // A connection that came to the link's first channel leaves it none to choose from. A link
        // that is on another then has its way back still.
        if !may.is_empty() || used.follow.channel() == used.follow.home() {
            used.may = may;
        }
        used.takes_the_plan_beside(there);
    }

    /// Gives the card back. It is tried before it gets the link again where that ended by a fault,
    /// which a service after this one does too.
    fn give_back(&mut self, why: &str) {
        let now = self.now();
        let Some(mut used) = self.radio.take() else {
            return;
        };
        if let Some(meets) = used.follow.found() {
            let on = connections(&used.card, &self.there);
            self.second = Some((used.card.number, on, meets));
        }
        let sessions = used.radio.sessions;
        let left = used.radio.end();
        if left.is_empty() {
            log::info!("the Wi-Fi card is the host's alone again: {why}");
        } else {
            log::warn!("the direct link ends, and may still be on the Wi-Fi card: {why}");
            self.leaving.extend(left);
        }
        // Each VM's own, so its log says the whole of what it lost.
        log::info!("left out: {}", std::mem::take(&mut self.counts));
        tell(&mut used.transfers, now, true);
        if used.sent.frames > 0 {
            log::info!("sent: {}", used.sent);
        }
        if used.came.frames > 0 {
            log::info!("data heard for the VM: {}", used.came);
        }
        if used.unread != Unread::default() {
            log::info!("unread frames for the VM: {}", used.unread);
        }
        if used.presence.frames > 0 {
            log::info!("what nodes near said of themselves: {}", used.presence);
        }
        if sessions != session::Counts::default() {
            log::info!("block acknowledgement was asked for {sessions}");
        }
        if used.stopped > 0 {
            log::info!("the host's searches stopped: {}", used.stopped);
        }
        let Some(seat) = used.seat else { return };
        if used.lost && self.memory.is_due(&seat.name) {
            self.keep();
        }
        self.leaves(seat, used.dumps);
    }
}

impl Guest {
    /// Writes `bytes` after what already waits. A process that leaves too much unread is let go
    /// of.
    fn write(&mut self, bytes: &[u8]) {
        self.unread.extend(bytes);
        while !self.unread.is_empty() {
            match self.stream.write(&self.unread) {
                Ok(len) if len > 0 => {
                    self.unread.drain(..len.min(self.unread.len()));
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                _ => {
                    self.gone = true;
                    return;
                }
            }
        }
        if self.unread.len() > MOST_UNREAD {
            log::warn!("a VM's process doesn't read what its link hears");
            self.gone = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::os::unix::net::UnixDatagram;

    use reims_vgpu_awdl::frame::{begin_body, write_action};
    use reims_vgpu_awdl::sequence::SLOTS;

    use super::*;
    use crate::attributes::Attributes;
    use crate::kernel::Answers;

    const OWN: Address = Address([2, 0, 0, 0, 0, 1]);
    const NODE: Address = Address([2, 0, 0, 0, 0, 2]);

    /// The service with one guest, whose end comes back with the card's, and with no host around it.
    fn service() -> (Service, UnixStream, UnixDatagram) {
        let [(ours, guest), (stop, waits)] =
            [UnixStream::pair(), UnixStream::pair()].map(Result::unwrap);
        let (packets, card) = UnixDatagram::pair().unwrap();
        for end in [&ours, &guest] {
            end.set_nonblocking(true).unwrap();
        }
        packets.set_nonblocking(true).unwrap();
        card.set_nonblocking(true).unwrap();
        let service = Service {
            given: Given {
                listener: UnixListener::from(OwnedFd::from(waits)),
                packets: Arc::new(Packets::made_up(packets)),
                stop: stop.into(),
                card: None,
                state: None,
                ends: false,
            },
            events: None,
            guests: vec![Guest {
                stream: ours,
                inbox: Inbox::default(),
                unread: Vec::new(),
                has_radio: false,
                waits: None,
                asks: None,
                gone: false,
            }],
            radio: None,
            work: None,
            memory: Memory::default(),
            tries: 0,
            silent: Vec::new(),
            second: None,
            plan: Plan::default(),
            counts: Counts::default(),
            start: now(),
            alone: 0,
            joins: Often::new(JOINS, JOINS_AT_ONCE),
            hosts: BTreeMap::new(),
            left: BTreeMap::new(),
            seen: BTreeMap::new(),
            there: Vec::new(),
            signs: Vec::new(),
            changed: false,
            no: String::new(),
            gap: None,
            goes: None,
            every: BTreeMap::new(),
            unsaid: BTreeSet::new(),
            leaving: Vec::new(),
            joined: std::collections::VecDeque::new(),
        };
        (service, guest, card)
    }

    /// A card with the link of [`Radio::made_up`].
    fn in_use() -> InUse {
        let mut card = Card::made_up(2, &[2437]);
        card.number = 7;
        InUse {
            radio: Radio::made_up(OWN, NODE),
            card,
            seat: None,
            lost: false,
            dumps: BTreeSet::new(),
            channels: Channels::default(),
            around: 0,
            may: Vec::new(),
            planned: Vec::new(),
            first: 2437,
            follow: Follow::new(6),
            flow: Flow::default(),
            searches: Searches::default(),
            heard_of: None,
            searched: 0,
            stopped: 0,
            sent: Sent::default(),
            came: Came::default(),
            unread: Unread::default(),
            transfers: Transfers::default(),
            presence: Came::default(),
        }
    }

    /// Has the service try a card on the channel at `mhz`. What the try found goes to the end that
    /// comes back.
    fn tries(
        service: &mut Service,
        mhz: u32,
    ) -> std::sync::mpsc::SyncSender<Result<Found, Nothing>> {
        let (tell, done) = sync_channel(1);
        let (ends, _) = UnixStream::pair().unwrap();
        service.work = Some(Work {
            seat: Seat::made_up("made-up"),
            at: Spot {
                card: 7,
                channel: 6,
                mhz,
                connections: Vec::new(),
            },
            time: OwnTime::that_had(Duration::ZERO),
            ends,
            done,
            left: Left::default(),
        });
        tell
    }

    fn told(guest: &mut UnixStream) -> Vec<Report> {
        let (mut inbox, mut buffer, mut told) = (Inbox::default(), [0; 4096], Vec::new());
        while let Ok(len @ 1..) = guest.read(&mut buffer) {
            inbox.take(&buffer[..len]);
        }
        while let Some(m) = inbox.message().unwrap() {
            told.push(Report::read(&m).unwrap());
        }
        told
    }

    /// The kernel may be long about any question then.
    #[test]
    fn a_guest_is_told_the_last_plan_while_a_card_is_tried() {
        let (mut service, mut guest, _card) = service();
        let _try = tries(&mut service, 2437);
        let last = Plan {
            channels: Channels::C149,
            ht: [7; 26],
            vht: [9; 12],
        };
        service.plan = last;
        service.order(0, Order::Which);
        assert_eq!(told(&mut guest), [Report::May(last)]);
    }

    /// A node that is new gets two frames until it acknowledges one. Data waits for that, and an
    /// action frame would be lost.
    #[test]
    fn a_vm_s_action_frames_go_past_the_few_of_a_new_node() {
        let (mut service, _guest, card) = service();
        service.radio = Some(in_use());
        let body = [begin_body(0), vec![0x15, 2, 0, 0x34, 1]].concat();
        for number in 0..5 {
            let frame = Frame {
                number,
                one: true,
                bytes: write_action(NODE, OWN, &body),
                lasts: 0,
                waited: Waited::default(),
            };
            assert_eq!(service.send(frame), None, "the {number}th is on its way");
        }
        let mut buffer = [0; 512];
        let went = (0..6).map_while(|_| card.recv(&mut buffer).ok()).count();
        assert_eq!((went, service.counts.crowded), (5, 0));
    }

    #[test]
    fn the_ax200_offers_one_stream_only_while_it_stays_on_six() {
        let (mut service, _guest, card) = service();
        let mut used = in_use();
        used.card = Card::made_up(2, &[2437, 5745]);
        *used.radio.card() = used.card.clone();
        used.radio.takes_all(|_| {});
        service.radio = Some(used);
        let action = |second| {
            let mut ht = [0_u8; 20];
            ht[..7].copy_from_slice(&[0, 0, 12, 0, 0, 255, second]);
            let mut body = begin_body(frame::FULL);
            element::add(&mut body, element::HT, &ht);
            write_action(Address::ALL, OWN, &body)
        };
        let sent = |s: &mut Service| {
            let frame = Frame {
                number: 1,
                one: false,
                bytes: action(255),
                lasts: 0,
                waited: Waited::default(),
            };
            assert_eq!(s.send(frame), Some(true));
            let mut buf = [0; 512];
            let n = card.recv(&mut buf).unwrap();
            radiotap::read(&buf[..n]).unwrap().frame.to_vec()
        };
        assert_eq!(sent(&mut service), action(255));
        service.radio.as_mut().unwrap().seat = Some(Seat::made_up("iwlmvm"));
        assert_eq!(sent(&mut service), action(255));
        let used = service.radio.as_mut().unwrap();
        used.seat = Some(Seat::made_up(shown::AX200));
        used.may = vec![(6, 2437), (149, 5745)];
        assert_eq!(sent(&mut service), action(255));
        let used = service.radio.as_mut().unwrap();
        used.may.clear();
        used.planned.push((149, 5745));
        assert_eq!(sent(&mut service), action(255));
        service.radio.as_mut().unwrap().planned.clear();
        assert_eq!(sent(&mut service), action(0), "fixed on channel 6");
        let used = service.radio.as_mut().unwrap();
        assert_eq!(
            used.radio.go((149, 5745), 0, || false).0.unwrap(),
            Some(true)
        );
        assert_eq!(sent(&mut service), action(255));
    }

    #[test]
    fn the_ax200_advertises_eighty_only_while_the_station_covers_it() {
        use reims_vgpu_awdl::clock::Clock;
        use shown::Width::{Eighty, Twenty};

        let (mut service, _guest, card) = service();
        let mut used = in_use();
        let parts = [5745, 5765, 5785, 5805];
        let mut cards = vec![Card::made_up(2, &parts)];
        cards[0].number = 7;
        let band = Attributes::default()
            .with(3, &[&[255, 255][..], &[0; 14]].concat())
            .with(4, &0x19ef_u16.to_ne_bytes())
            .with(7, &[250, 255, 0, 0, 250, 255, 0, 0])
            .number(8, 0x01b0);
        let bands = Attributes::default().nest(1, &band);
        Card::take(
            &mut cards,
            Attributes::default().number(1, 7).nest(22, &bands).bytes(),
        );
        used.card = cards.remove(0);
        *used.radio.card() = used.card.clone();
        used.radio.takes_all(|_| {});
        assert_eq!(
            used.radio.go((149, 5745), 0, || false).0.unwrap(),
            Some(true)
        );
        service.radio = Some(used);
        let mut station = connected().remove(2);
        station.on = vec![5745];
        station.parts = parts.map(|mhz| (5745, mhz)).to_vec();
        station.width = Eighty(5775);
        service.there = vec![station.clone()];

        let sequence = Sequence::one(149, Slots::ALL);
        let mut body = begin_body(frame::FULL);
        element::add(&mut body, element::TIMERS, &Clock::timers(149, &sequence));
        let mut standalone = sequence.bytes();
        standalone.extend([0; 3]);
        element::add(&mut body, element::SEQUENCE, &standalone);
        let mut ht = [0; 20];
        ht[..7].copy_from_slice(&[45, 18, 0xad, 1, 0, 255, 255]);
        element::add(&mut body, element::HT, &ht);
        let ordinary = write_action(Address::ALL, OWN, &body);
        let transmit = |s: &mut Service, bytes: &[u8]| {
            let frame = Frame {
                number: 1,
                one: false,
                bytes: bytes.to_vec(),
                lasts: 0,
                waited: Waited::default(),
            };
            assert_eq!(s.send(frame), Some(true));
            let mut buf = [0; packet::LONGEST];
            let n = card.recv(&mut buf).unwrap();
            radiotap::read(&buf[..n]).unwrap().frame.to_vec()
        };
        let sent = |s: &mut Service| transmit(s, &ordinary);
        assert_eq!(sent(&mut service), ordinary);
        service.radio.as_mut().unwrap().seat = Some(Seat::made_up("iwlmvm"));
        assert_eq!(sent(&mut service), ordinary);
        service.radio.as_mut().unwrap().seat = Some(Seat::made_up(shown::AX200));
        let wide = sent(&mut service);
        let frame::Is::Action(action) = frame::read(&wide).unwrap().is else {
            panic!()
        };
        let vht = element::first(&action.elements, element::VHT);
        assert_eq!(
            vht.map(|e| e.value),
            Some(&[191, 12, 0xb0, 1, 0, 0, 240, 255, 0, 0, 240, 255, 0, 0][..])
        );
        let slots = element::first(&action.elements, element::SEQUENCE).unwrap();
        assert_eq!(slots.value[6..6 + 2 * SLOTS], [149, 128].repeat(SLOTS));
        assert_eq!(slots.value[6 + 2 * SLOTS..], [0; 3]);
        let ht = element::first(&action.elements, element::HT).unwrap();
        assert_eq!(ht.value[2], 0xef);
        service.there[0].width = Twenty;
        assert_eq!(sent(&mut service), ordinary);
        service.there.clear();
        assert_eq!(sent(&mut service), ordinary);
        service.there.push(station);
        // Keep the clock at zero. A longer announcement costs precisely
        // as much as any other frame of its new length.
        service.start = after(Duration::from_secs(60));
        service.radio.as_mut().unwrap().radio.pace = Default::default();
        assert_eq!(sent(&mut service), wide);
        let paid = service.radio.as_ref().unwrap().radio.pace.share;
        let mut expected = crate::gate::Share::default();
        expected.is_alone(true);
        assert!(expected.take_ahead(crate::gate::airtime_for_all(wide.len()), 0));
        assert_eq!(paid.wait(100_000, 0), expected.wait(100_000, 0));

        // At the smaller listener MTU the offer fits exactly. One more
        // padding byte must leave a valid, shorter announcement intact.
        let mut long = ordinary;
        let fill = kernel::ACTION_LIMIT - wide.len() - 3;
        element::add(&mut long, 99, &vec![0; fill]);
        assert_eq!(transmit(&mut service, &long).len(), kernel::ACTION_LIMIT);
        long.push(0);
        assert_eq!(transmit(&mut service, &long), long);
    }

    #[test]
    fn the_receiver_counts_unread_frames_only_for_its_guest() {
        let (mut service, _guest, card) = service();
        service.radio = Some(in_use());
        let send = |bytes: &[u8]| {
            let mut heard = vec![0, 0, 8, 0, 0, 0, 0, 0];
            heard.extend_from_slice(bytes);
            card.send(&heard).unwrap();
        };
        let mut data = frame::write_data(OWN, NODE, 3, &[0x60; 40]);
        send(&data);
        send(&data[..34]);
        data[39] = 0;
        send(&data);
        data[4..10].copy_from_slice(&NODE.0);
        send(&data);
        service.hear();
        let used = service.radio.as_ref().unwrap();
        assert_eq!(used.came.frames, 1);
        assert_eq!(
            used.unread.to_string(),
            "0 with another header, 1 short, 0 with broken elements, 0 long, 1 with another protocol"
        );
    }

    #[test]
    fn the_log_says_how_fast_the_link_was_and_by_what() {
        let got = |how, wide, speed, retries| radiotap::Got {
            time: None,
            signal: None,
            sent: Some(true),
            rate: None,
            how: Some(how),
            wide,
            speed: Some(speed),
            retries: Some(retries),
            frame: &[],
        };
        let mut sent = Sent::default();
        for _ in 0..3 {
            sent.add(&got(How::Vht(9, 2), Some(80), 780_000, 0), 100);
        }
        sent.add(&got(How::Vht(9, 2), Some(40), 360_000, 2), 100);
        sent.add(&got(How::Older(108), None, 54_000, 0), 200);
        assert_eq!(
            sent.to_string(),
            "5 frames for one node, 5 acknowledged, 2 sent again, 550 Mbit/s and 120 us each, \
             3 by 802.11ac MCS 9 x2 at 80 MHz, 1 by older rate 54, 1 by 802.11ac MCS 9 x2 at 40 MHz"
        );
    }

    /// The made-up link's two interfaces, and a station of the host's with no connection.
    fn there() -> Vec<Interface> {
        let of = |(index, kind, on): (u32, u32, &[u32])| Interface {
            index: Some(index),
            name: format!("made-up{index}"),
            kind,
            card: 7,
            device: 0,
            on: on.to_vec(),
            parts: Vec::new(),
            width: shown::Width::Other,
            network: card::Name(b"home".into()),
        };
        let all: [(u32, u32, &[u32]); 3] = [
            (1, card::GROUP_OWNER, &[2437]),
            (2, card::LISTENER, &[2437]),
            (3, card::STATION, &[]),
        ];
        all.map(of).to_vec()
    }

    /// The service beside the made-up link, whose first questions for the interfaces get these answers.
    /// What comes back with its ends gives it the kernel's events.
    fn beside_the_link(
        answers: impl IntoIterator<Item = Answers>,
    ) -> (Service, (UnixStream, UnixDatagram), UnixDatagram) {
        let (mut service, guest, card) = service();
        let (ours, kernel) = UnixDatagram::pair().unwrap();
        service.events = Some(Socket::made_up(ours.into()));
        let mut used = in_use();
        used.radio.lists().extend(answers);
        service.radio = Some(used);
        (service, (guest, card), kernel)
    }

    fn fails(kind: ErrorKind) -> Answers {
        Box::new(move || Err(kind.into()))
    }

    fn lists(there: Vec<Interface>) -> Answers {
        Box::new(move || Ok(there))
    }

    /// How many of the answers are left.
    fn left(service: &mut Service) -> Option<usize> {
        let used = service.radio.as_mut();
        used.map(|used| used.radio.lists().len())
    }

    /// The kernel's word `command` of the card and its interface numbered `interface`.
    fn event(command: u8, interface: u32) -> Vec<u8> {
        let of = Attributes::default();
        let of = match command {
            // It names the card by its device's number alone, beside the access point and a count.
            ENTERS => {
                let device = 7_u64 << 32 | u64::from(interface);
                let of = of.number(3, interface).with(153, &device.to_ne_bytes());
                of.with(6, &NODE.0).number(46, 1).with(21, &[])
            }
            BEGINS | OVER | GIVEN_UP => {
                let names = Attributes::default().with(0, b"home");
                of.number(1, 7).number(3, interface).nest(45, &names)
            }
            _ => of.number(1, 7).number(3, interface),
        };
        let len = u32::try_from(20 + of.bytes().len()).unwrap();
        // Its length, a kind, no flags, two numbers, and the command.
        let head = [len, 16, 0, 0, u32::from_ne_bytes([command, 1, 0, 0])];
        [head.map(u32::to_ne_bytes).as_flattened(), of.bytes()].concat()
    }

    /// What the kernel says as an access point enters an interface, as a join begins, and as a search
    /// for a network by its name does and is over.
    const ENTERS: u8 = 19;
    const AUTHENTICATES: u8 = 37;
    const BEGINS: u8 = 33;
    const OVER: u8 = 34;
    const GIVEN_UP: u8 = 35;

    /// An answer that comes after so many ms.
    fn late(ms: u64, answers: Answers) -> Answers {
        Box::new(move || {
            std::thread::sleep(Duration::from_millis(ms));
            answers()
        })
    }

    /// The end is a message to the VM that it has no radio, and AirDrop breaks off.
    #[test]
    fn one_question_that_fails_ends_no_link_and_one_that_gets_no_answer_does() {
        let fast = || fails(ErrorKind::Other);
        let slow = || late(600, fast());
        for (n, (answers, stays)) in (0..).zip([
            (vec![fast(), lists(there())], true),
            (vec![fast(), fast(), lists(there())], false),
            // It is not waited for again.
            (vec![slow(), lists(there())], false),
            (vec![fast(), slow(), lists(there())], false),
        ]) {
            let (mut service, _ends, _kernel) = beside_the_link(answers);
            service.look(true);
            assert_eq!(service.radio.is_some(), stays, "the {n}th");
        }
    }

    /// The kernel's answer may take seconds, and the host doesn't wait for that.
    #[test]
    fn a_step_of_a_join_frees_the_card_before_the_kernel_is_asked_anything() {
        // The station is known, but not where it came or became one since the last list. A node that
        // enters the link itself, or a hotspot, is none.
        for (command, interface, asked) in [
            (AUTHENTICATES, 3, 0),
            (ENTERS, 3, 0),
            (AUTHENTICATES, 9, 0),
            (ENTERS, 1, 1),
            (ENTERS, 9, 1),
        ] {
            let what = format!("{command} of {interface}");
            let (mut service, _ends, kernel) =
                beside_the_link([lists(there()), lists(there()), lists(there())]);
            service.look(true);
            assert_eq!(left(&mut service), Some(2), "{what}: one list is for all");
            kernel.send(&event(command, interface)).unwrap();
            let changed = service.events();
            assert_eq!(left(&mut service), Some(2), "{what}");
            service.look(changed);
            let stays = (asked == 1).then_some(1);
            assert_eq!(left(&mut service), stays, "{what}");
        }
    }

    #[test]
    fn a_shown_card_keeps_off_connections_once_two_were_lost_right_after_the_link_came() {
        let of = Attributes::default().number(1, 7).number(3, 3);
        let of = of.with(54, &4_u16.to_ne_bytes());
        let len = u32::try_from(20 + of.bytes().len()).unwrap();
        let head = [len, 16, 0, 0, u32::from_ne_bytes([48, 1, 0, 0])];
        let unheard = [head.map(u32::to_ne_bytes).as_flattened(), of.bytes()].concat();
        for (driver, first, second) in [
            ("mac80211_hwsim", None, None),
            ("iwlmld", Some(Found::Lost), Some(Found::Lost)),
        ] {
            let seat = Seat::made_up(driver);
            let (mut service, _ends, kernel) = beside_a_good_card();
            let state = std::env::temp_dir().join(format!("rvg-{driver}-{}", std::process::id()));
            std::fs::create_dir_all(&state).unwrap();
            service.given.state = Some(state.clone());
            service.note(&seat, Found::Can);
            for (known, off) in [(first, false), (second, first.is_none())] {
                let (mut other, _ends, _kernel) = beside_a_good_card();
                service.radio = other.radio.take();
                service.radio.as_mut().unwrap().seat = Some(seat.clone());
                kernel.send(&unheard).unwrap();
                service.events();
                assert!(service.radio.is_none());
                assert_eq!(service.known(&seat), known, "{driver}");
                assert_eq!(service.beside(&seat).is_some(), off, "{driver}");
                // Nor does the next service give it, as this one ends soon after its last guest.
                let (mut next, _ends, _kernel) = beside_a_good_card();
                let kept = std::fs::read_to_string(state.join(CARDS)).unwrap();
                next.memory = Memory::read(&kept, &host::start());
                assert_eq!(next.beside(&seat).is_some(), off, "{driver}");
            }
            std::fs::remove_dir_all(&state).unwrap();
        }
    }

    /// The kernel says that it lost some of its events with one that has no body here.
    #[test]
    fn events_that_the_kernel_lost_count_as_a_join() {
        let (mut service, _ends, kernel) = beside_the_link([lists(there()), lists(there())]);
        service.look(true);
        assert!(service.radio.is_some());
        let head = [16_u32, 16, 0, 0].map(u32::to_ne_bytes);
        kernel.send(head.as_flattened()).unwrap();
        let changed = service.events();
        service.look(changed);
        assert!(service.radio.is_none());
    }

    /// The carrier of the connection that was there before is no word against it.
    #[test]
    fn a_sign_is_no_older_than_the_list_that_it_waited_for() {
        // The interface's name is that of one that every Linux has, which carries.
        let connected = || {
            let mut there = there();
            (there[2].name, there[2].on) = ("lo".into(), vec![2437]);
            there
        };
        // The station is one that no list had before.
        let (mut service, _ends, kernel) =
            beside_the_link([late(400, lists(connected())), lists(connected())]);
        // Its driver was shown to keep the link beside a connection.
        service.radio.as_mut().unwrap().seat = Some(Seat::made_up("mac80211_hwsim"));
        kernel.send(&event(ENTERS, 3)).unwrap();
        let changed = service.events();
        service.look(changed);
        assert!(service.radio.is_none());
    }

    #[test]
    fn a_join_that_begins_during_a_question_that_fails_frees_the_card() {
        for takes in [0, 600] {
            let (mut service, _ends, kernel) = beside_the_link([]);
            let begins: Answers = Box::new(move || {
                kernel.send(&event(AUTHENTICATES, 3)).unwrap();
                Err(ErrorKind::Other.into())
            });
            let used = service.radio.as_mut().unwrap();
            used.seat = Some(Seat::made_up("mac80211_hwsim"));
            let answers = [late(takes, begins), lists(there()), lists(there())];
            used.radio.lists().extend(answers);
            service.look(true);
            assert!(service.radio.is_none() && service.work.is_none(), "{takes}");
        }
    }

    /// The hold of a search that is over is 2 s, and the kernel's answer may take longer.
    #[test]
    fn a_sign_is_not_over_by_the_wait_for_the_list_that_it_is_judged_by() {
        let answers = [2100, 2100].map(|ms| late(ms, lists(there())));
        let (mut service, _ends, kernel) = beside_the_link(answers);
        for command in [BEGINS, OVER] {
            kernel.send(&event(command, 3)).unwrap();
        }
        service.events();
        assert!(service.joins_on(7).is_some());
        assert!(
            service.joins_on(7).is_some(),
            "nor by the wait for the next"
        );
    }

    /// Lists the interfaces with none of the link's own: the kernel took them away.
    fn gone() -> Vec<Interface> {
        there().split_off(2)
    }

    /// The same as [`lists`], but for what the kernel says of a join while it lists them.
    fn as_a_join_begins(kernel: &UnixDatagram, there: Vec<Interface>) -> Answers {
        let kernel = kernel.try_clone().unwrap();
        Box::new(move || {
            kernel.send(&event(AUTHENTICATES, 3)).unwrap();
            Ok(there)
        })
    }

    /// The service beside the made-up link on a card that was found good.
    fn beside_a_good_card() -> (Service, (UnixStream, UnixDatagram), UnixDatagram) {
        let (mut service, ends, kernel) = beside_the_link([]);
        let seat = Seat::made_up("mac80211_hwsim");
        service.note(&seat, Found::Can);
        service.radio.as_mut().unwrap().seat = Some(seat);
        (service, ends, kernel)
    }

    /// Whether the card is to be tried before it gets the link again, for this service and for one after
    /// it in the same start of the computer.
    fn is_due(service: &Service) -> bool {
        let seat = Seat::made_up("mac80211_hwsim");
        let known = service.known(&seat);
        let (release, start) = (host::release(), host::start());
        let next = Memory::read(&service.memory.text(), &start);
        assert_eq!(next.of(&seat.name, &release, &start), known);
        assert!(matches!(known, None | Some(Found::Can)), "{known:?}");
        known.is_none()
    }

    /// The host may be joining a network with it, or do that a moment later.
    #[test]
    fn a_card_whose_link_ended_by_a_fault_is_tried_before_the_next_and_not_asked_anything() {
        // What came before the list, and whether a join begins as that is made.
        for (came, during) in [
            (&[][..], false),
            (&[], true),
            (&[BEGINS], false),
            (&[ENTERS], false),
        ] {
            let (mut service, _ends, kernel) = beside_a_good_card();
            for command in came {
                kernel.send(&event(*command, 3)).unwrap();
            }
            let answer = if during {
                as_a_join_begins(&kernel, gone())
            } else {
                lists(gone())
            };
            let used = service.radio.as_mut().unwrap();
            used.radio.lists().extend([answer]);
            service.events();
            assert!(!is_due(&service));
            service.look(true);
            let what = format!("{came:?}, {during}");
            assert!(service.radio.is_none() && service.work.is_none(), "{what}");
            assert!(is_due(&service), "{what}");
            // Nor once some time went by.
            service.start = now().checked_sub(Duration::from_secs(9)).unwrap();
            service.look_at_the_left(false);
            assert!(service.work.is_none() && is_due(&service), "{what}");
        }
    }

    #[test]
    fn a_card_that_gave_the_link_up_for_the_host_is_not_tried_for_that() {
        // Whether the host lost its connection with the link on the card, by nobody's choice.
        for lost in [false, true] {
            let ends: [fn(&mut Service); 3] = [
                Service::leave_for_a_join,
                |service| service.give_back("its VM left the link"),
                |service| {
                    // The host's connection needs the channel.
                    let used = service.radio.as_mut().unwrap();
                    used.radio.card().channels = 1;
                    used.radio.lists().extend([lists(there())]);
                    service.look(true);
                },
            ];
            for (n, end) in (0..).zip(ends) {
                let (mut service, _ends, _kernel) = beside_a_good_card();
                service.radio.as_mut().unwrap().lost = lost;
                end(&mut service);
                assert!(service.radio.is_none(), "{n}");
                assert_eq!(is_due(&service), lost, "the {n}th, {lost}");
            }
        }
    }

    /// The driver, whether the guest's end takes a move, and whether the host lost its connection by
    /// nobody's choice.
    #[test]
    fn a_guest_keeps_its_link_through_a_join_where_the_card_can_keep_both() {
        for (driver, moves, lost, keeps) in [
            ("mac80211_hwsim", true, false, true),
            ("mac80211_hwsim", false, false, false),
            ("mac80211_hwsim", true, true, false),
            ("ath11k_pci", true, false, false),
        ] {
            let what = format!("{driver}, {moves}, {lost}");
            let (mut service, mut ends, _kernel) = beside_a_good_card();
            told(&mut ends.0);
            service.guests[0].has_radio = true;
            let used = service.radio.as_mut().unwrap();
            (used.seat, used.lost) = (Some(Seat::made_up(driver)), lost);
            if moves {
                used.channels = Channels::ALL.and_moves();
            }
            used.follow.moved(149, 0);
            used.radio.has(Some(5), vec![0; 40], 0, 0);
            service.leave_for_a_join();
            assert!(service.radio.is_none(), "{what}");
            let guest = &service.guests[0];
            assert!(!guest.has_radio && guest.gone != keeps, "{what}");
            assert_eq!(guest.waits.is_some(), keeps, "{what}");
            if !keeps {
                assert_eq!(told(&mut ends.0), [Report::Busy], "{what}");
                continue;
            }
            let nowhere = Served {
                channel: 149,
                slots: Slots::default(),
            };
            let unheard = |number| Report::Sent {
                number,
                heard: false,
            };
            assert_eq!(told(&mut ends.0), [Report::Moved(nowhere), unheard(5)]);
            // What it sends or plans meanwhile.
            let send = Order::Send {
                number: 6,
                one: true,
                bytes: vec![0; 40],
            };
            service.order(0, send);
            assert_eq!(told(&mut ends.0), [unheard(6)]);
            service.order(0, Order::Plans([157; SLOTS]));
            let waits = service.guests[0].waits.clone().unwrap();
            let before = waits.before.clone().unwrap();
            assert_eq!(
                (before.channel(), before.session()),
                (149, Some([157; SLOTS]))
            );
            // Another guest doesn't get the card in between.
            let (stream, _other) = UnixStream::pair().unwrap();
            service.guests.push(Guest {
                stream,
                inbox: Inbox::default(),
                unread: Vec::new(),
                has_radio: false,
                waits: None,
                asks: None,
                gone: false,
            });
            let asks = Waits {
                before: None,
                ..waits.clone()
            };
            assert_eq!(service.join(1, asks), Some(Report::Busy));
            assert!(!service.guests[1].gone);
            // Where the card is another's by then, it is told as before.
            service.radio = Some(in_use());
            service.guests[0].waits = None;
            assert_eq!(service.join(0, waits), Some(Report::Busy));
            assert!(service.guests[0].gone);
        }
    }

    /// The kernel crashed where a card's driver began anew and refused an interface that was younger than the
    /// link's group owner. The link is given up for that long, and comes back as the youngest.
    #[test]
    fn a_link_with_an_interface_younger_than_itself_is_made_anew() {
        let of = |number: u64, card: u32| u64::from(card) << 32 | number;
        for (what, index, card, device, kind, stays) in [
            ("an older one", Some(3), 7, 4, card::STATION, true),
            ("a younger one", Some(3), 7, 8, card::STATION, false),
            ("one no program sees", None, 7, 8, 10, false),
            ("another card's", Some(3), 9, 8, card::STATION, true),
            ("its own listener", Some(2), 7, 8, card::LISTENER, true),
        ] {
            let (mut service, mut ends, _kernel) = beside_a_good_card();
            told(&mut ends.0);
            service.guests[0].has_radio = true;
            let used = service.radio.as_mut().unwrap();
            used.channels = Channels::ALL.and_moves();
            let mut there = there();
            for (i, number) in there.iter_mut().zip([5, 6, 1]) {
                i.device = of(number, 7);
            }
            there.retain(|i| i.index != index);
            there.push(Interface {
                index,
                name: String::new(),
                kind,
                card,
                device: of(device, card),
                on: Vec::new(),
                parts: Vec::new(),
                width: shown::Width::Other,
                network: card::Name::default(),
            });
            used.radio.lists().extend([lists(there)]);
            service.look(true);
            assert_eq!(service.radio.is_some(), stays, "{what}");
            let guest = &service.guests[0];
            assert_eq!(
                (guest.waits.is_none(), guest.gone),
                (stays, false),
                "{what}"
            );
            // Nobody joins a network, so nothing keeps it from coming back.
            assert!(!service.joins_as_listed(7, false, service.now()), "{what}");
            assert!(!is_due(&service), "{what}");
        }
    }

    #[test]
    fn a_card_is_looked_at_for_some_seconds_after_it_gave_the_link_up() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        service.leave_for_a_join();
        let other = Left {
            since: 3_000_000,
            ..Left::default()
        };
        let seat = Seat::made_up("mac80211_hwsim");
        service.left.insert("another".into(), (seat, other));
        for (s, left) in [(1, 2), (6, 1), (9, 0)] {
            service.start = now().checked_sub(Duration::from_secs(s)).unwrap();
            service.look_at_the_left(false);
            assert_eq!(service.left.len(), left, "after {s} s");
        }
    }

    /// A device of a card that crashed, or not yet, whose place no other test has.
    struct Device(std::path::PathBuf);

    impl Device {
        fn new(what: &str) -> Device {
            let name = format!("rvg-awdl-{what}-{}", std::process::id());
            let device = Device(std::env::temp_dir().join(name));
            for part in ["device/ieee80211/phy", "crashes"] {
                std::fs::create_dir_all(device.0.join(part)).unwrap();
            }
            device.is(7);
            device
        }

        /// The kernel gave the card this number.
        fn is(&self, number: u32) {
            let index = self.0.join("device/ieee80211/phy/index");
            std::fs::write(index, format!("{number}\n")).unwrap();
        }

        /// The card crashes, and leaves something by this name.
        fn crashes(&self, name: &str) {
            let dump = self.0.join("crashes").join(name);
            std::fs::create_dir(&dump).unwrap();
            let its = dump.join("failing_device");
            std::os::unix::fs::symlink(self.0.join("device").canonicalize().unwrap(), its).unwrap();
        }

        fn seat(&self) -> Seat {
            let device = self.0.join("device").canonicalize().unwrap();
            Seat::made_up_at("mac80211_hwsim", &device, &self.0.join("crashes"))
        }
    }

    impl Drop for Device {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The service whose link on the card at `seat` just ended by a fault.
    fn after_a_fault(seat: &Seat) -> (Service, impl Sized) {
        let (mut service, ends, kernel) = beside_a_good_card();
        let used = service.radio.as_mut().unwrap();
        (used.seat, used.lost) = (Some(seat.clone()), true);
        service.give_back("its VM left the link");
        assert_eq!(service.known(seat), None);
        (service, (ends, kernel))
    }

    /// A try would take what a crash of before left for older than the link.
    #[test]
    fn a_card_is_looked_at_once_more_before_it_is_tried() {
        let device = Device::new("before");
        let seat = device.seat();
        let (mut service, _ends) = after_a_fault(&seat);
        for (crashes, known) in [(false, None), (true, Some(Found::Lost))] {
            if crashes {
                device.crashes("a");
            }
            // The kernel has no such card, whatever it says.
            let _ = service.place(Channels::ALL, true);
            assert_eq!(service.known(&seat), known);
        }
    }

    #[test]
    fn a_try_goes_on_with_what_the_link_before_it_is_looked_at_by() {
        let device = Device::new("on");
        let seat = device.seat();
        let (mut service, _ends) = after_a_fault(&seat);
        device.crashes("a");
        let left = service.evidence(&seat);
        assert!(service.left.is_empty(), "nobody else judges it meanwhile");
        assert!(left.dumps.is_empty(), "it is of the link before");
        // With no link before it is of another time.
        assert_eq!(service.evidence(&seat).dumps.len(), 1);
    }

    /// The host's join, or the card's refusal, may come after some of it was made.
    #[test]
    fn a_link_that_was_not_made_to_the_end_leaves_the_card_to_be_looked_at_too() {
        for fails in [false, true] {
            let device = Device::new(&format!("made-{fails}"));
            let (mut service, _ends, _kernel) = beside_a_good_card();
            service.radio = None;
            let (seat, dumps) = (device.seat(), BTreeSet::new());
            let made = if fails {
                Err(ErrorKind::Other.into())
            } else {
                Ok(None::<()>)
            };
            let why = service.made(made, Some(&seat), &dumps).unwrap_err();
            assert_eq!(why == Why::Joins, !fails);
            assert_eq!(service.known(&seat), Some(Found::Can));
            device.crashes("a");
            let _ = service.place(Channels::ALL, true);
            assert_eq!(service.known(&seat), Some(Found::Lost));
        }
    }

    /// The kernel gives it another number then, as it does where a driver starts its card anew.
    #[test]
    fn a_card_that_its_user_plugs_in_again_is_not_held_to_have_stopped() {
        let device = Device::new("again");
        let seat = device.seat();
        let (mut service, _ends) = after_a_fault(&seat);
        let found = [
            Err(Nothing::Now("the card was taken out".into())),
            Ok(Found::Can),
        ];
        for (n, found) in (8..).zip(found) {
            let good = found.is_ok();
            let tell = tries(&mut service, 2437);
            service.work.as_mut().unwrap().seat = seat.clone();
            tell.send(found).unwrap();
            service.finish();
            device.is(n);
            service.look_at_the_left(true);
            assert_eq!(service.known(&seat), good.then_some(Found::Can));
        }
    }

    /// The card may stop as the try takes the link off it, or a moment later.
    #[test]
    fn a_card_that_stopped_is_left_alone_for_good_whatever_a_try_found() {
        for ends in [false, true] {
            for late in [false, true] {
                let what = format!("{ends}, {late}");
                let device = Device::new(&format!("try-{ends}-{late}"));
                let seat = device.seat();
                let (mut service, _guest, _card) = service();
                let tell = tries(&mut service, 2437);
                service.work.as_mut().unwrap().seat = seat.clone();
                tell.send(Ok(Found::Can)).unwrap();
                if !late {
                    device.crashes("a");
                }
                if ends {
                    service.leave_the_try();
                } else {
                    service.finish();
                }
                if late {
                    assert_eq!(service.known(&seat), Some(Found::Can), "{what}");
                    device.crashes("a");
                    service.start = now().checked_sub(Duration::from_secs(6)).unwrap();
                    service.look_at_the_left(false);
                }
                assert_eq!(service.known(&seat), Some(Found::Lost), "{what}");
                service.note(&seat, Found::Can);
                assert_eq!(service.known(&seat), Some(Found::Lost), "{what}");
            }
        }
    }

    /// A network that comes and goes may go just then. A card whose driver was not shown to keep both is
    /// not tried beside a connection, and one that came meanwhile and was lost is held against it.
    #[test]
    fn connections_that_are_lost_during_tries_count_as_those_lost_with_the_link() {
        for ends in [false, true] {
            for (driver, known) in [("mac80211_hwsim", None), ("other", Some(Found::Lost))] {
                let (mut service, _guest, _card) = service();
                let seat = Seat::made_up(driver);
                for all in 1..=EARLY_ENOUGH {
                    assert_eq!(service.beside(&seat), None);
                    let (release, start) = (host::release(), host::start());
                    service.memory.begins(&seat.name, &release, &start);
                    let tell = tries(&mut service, 2437);
                    service.work.as_mut().unwrap().seat = seat.clone();
                    tell.send(Err(Nothing::Lost)).unwrap();
                    if ends {
                        service.leave_the_try();
                    } else {
                        service.finish();
                    }
                    assert_eq!(service.known(&seat), known, "{driver}, {ends}");
                    let counts = if known.is_none() { all } else { 0 };
                    let up = host::runs() / 1_000_000;
                    assert_eq!(service.memory.broke(&seat.name, up), counts);
                }
                assert_eq!(service.beside(&seat).is_some(), known.is_none());
            }
        }
    }

    /// A try goes on as the service looks, ends right after that, and only then is it late.
    #[test]
    fn a_try_that_was_in_time_as_it_was_looked_at_is_not_held_to_hang() {
        for (before, hangs) in [(ANSWERS - 1, false), (ANSWERS, true)] {
            let clock = Cell::new(before);
            let look = || {
                clock.set(before + 1_000_000);
                Err::<(), _>(TryRecvError::Empty)
            };
            let found = taken(|| Duration::from_micros(clock.get()), look);
            assert_eq!(found, (Err(TryRecvError::Empty), hangs));
        }
    }

    /// The next start of the computer takes a card that is still being tried for one that stopped it.
    #[test]
    fn a_try_that_is_over_as_the_service_ends_leaves_the_card_to_be_tried_again() {
        let seat = Seat::made_up("mac80211_hwsim");
        let now_not = || Nothing::Now("the computer joins a network".into());
        // What it came to, or that it broke off or goes on, and what the next start takes the card for.
        let nothing: [(_, _, _); 5] = [
            ("nothing", Some(Err(now_not())), None),
            ("a loss", Some(Err(Nothing::Lost)), None),
            ("silent", Some(Ok(Found::Silent)), None),
            ("broke", None, None),
            ("goes on", None, Some(Found::Hung)),
        ];
        for (what, found, next) in nothing {
            for late in [false, true] {
                let (mut service, _guest, _card) = service();
                let name = what.replace(' ', "-");
                let state = format!("rvg-over-{name}-{late}-{}", std::process::id());
                let state = std::env::temp_dir().join(state);
                std::fs::create_dir_all(&state).unwrap();
                service.given.state = Some(state.clone());
                let (release, start) = (host::release(), host::start());
                service.memory.begins(&seat.name, &release, &start);
                service.keep();
                let mut tell = Some(tries(&mut service, 2437));
                service.work.as_mut().unwrap().seat = seat.clone();
                if let Some(found) = found.clone() {
                    tell.as_ref().unwrap().send(found).unwrap();
                }
                if what != "goes on" {
                    tell = None;
                }
                if late {
                    let had = OwnTime::that_had(Duration::from_secs(18));
                    service.work.as_mut().unwrap().time = had;
                }
                service.leave_the_try();
                let kept = std::fs::read_to_string(state.join(CARDS)).unwrap();
                let known = Memory::read(&kept, "another").of(&seat.name, &release, "another");
                assert_eq!(known, next.filter(|_| late), "{what}, {late}");
                let counts = Memory::read(&kept, &start);
                let up = host::runs() / 1_000_000;
                let lost = usize::from(what == "a loss");
                assert_eq!(counts.broke(&seat.name, up), lost, "{what}, {late}");
                drop(tell);
                std::fs::remove_dir_all(&state).unwrap();
            }
        }
    }

    /// Another try 30 s later would keep the link from the VM for all of that.
    #[test]
    fn a_try_that_a_join_ended_waits_for_the_join_alone() {
        for joins in [true, false] {
            let (mut service, _ends, kernel) = beside_a_good_card();
            service.radio.as_mut().unwrap().lost = true;
            service.give_back("its VM left the link");
            let tell = tries(&mut service, 2437);
            if joins {
                kernel.send(&event(AUTHENTICATES, 3)).unwrap();
            }
            tell.send(Err(Nothing::Now("a reason".into()))).unwrap();
            service.finish();
            assert_eq!(service.tries == 0, joins);
            assert!(is_due(&service));
        }
    }

    #[test]
    fn a_join_that_begins_as_the_interfaces_are_listed_frees_the_card_at_once() {
        let (mut service, _ends, kernel) = beside_the_link([]);
        let answer = as_a_join_begins(&kernel, there());
        let used = service.radio.as_mut().unwrap();
        used.radio.lists().extend([answer, lists(there())]);
        service.look(true);
        assert!(service.radio.is_none());
    }

    /// Else the search counts after the join, and none by name does for the time after that.
    #[test]
    fn a_step_leaves_nothing_of_the_search_before_it() {
        for step in [ENTERS, AUTHENTICATES] {
            let (mut service, _ends, kernel) = beside_the_link([lists(there())]);
            service.look(true);
            for command in [BEGINS, OVER, step] {
                kernel.send(&event(command, 3)).unwrap();
            }
            service.events();
            service.look(false);
            assert!(service.radio.is_none(), "{step}");
            service.take_the_signs(true);
            // The step held for 8 s, and the join came to nothing.
            for s in [3, 9] {
                service.start = now().checked_sub(Duration::from_secs(s)).unwrap();
                let now = service.now();
                service.joins_as_listed(7, true, now);
            }
            kernel.send(&event(BEGINS, 3)).unwrap();
            service.hears();
            service.take_the_signs(true);
            assert!(service.joins_by_events(7), "{step}: the next search counts");
        }
    }

    /// A search in the card's memory of what is near is over at once, and one that began before the
    /// service has but an end.
    #[test]
    fn a_search_by_name_counts_whatever_the_service_heard_of_it() {
        for heard in [
            &[BEGINS][..],
            &[BEGINS, OVER],
            &[BEGINS, GIVEN_UP],
            &[OVER],
            &[BEGINS, OVER, BEGINS],
        ] {
            for fails_first in [false, true] {
                let (mut service, _ends, kernel) = beside_the_link([lists(there())]);
                service.look(true);
                let used = service.radio.as_mut().unwrap();
                let first = fails_first.then(|| fails(ErrorKind::Other));
                (used.radio.lists()).extend(first.into_iter().chain([lists(there())]));
                for command in heard {
                    kernel.send(&event(*command, 3)).unwrap();
                }
                let changed = service.events();
                service.look(changed);
                assert!(service.radio.is_none(), "{heard:?}, {fails_first}");
                assert!(service.joins_by_events(7), "{heard:?}, {fails_first}");
            }
        }
    }

    /// Another program's may be under way at the same time, on another interface.
    #[test]
    fn the_end_of_one_search_leaves_the_others_as_they_are() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        service.there = there();
        for (interface, end) in [(3, For::Any), (3, For::Own), (9, For::Any)] {
            service.signs = vec![(7, 3, Sign::Searches), (7, interface, Sign::Searched(end))];
            service.take_the_signs(false);
            assert!(service.has_signs(7), "{interface}, {end:?}");
        }
    }

    /// The host's station, on a network by an interface that carries what is sent.
    fn connected() -> Vec<Interface> {
        let mut there = there();
        // Every Linux has one of this name, which carries.
        (there[2].name, there[2].on) = ("lo".into(), vec![2437]);
        there
    }

    fn is_in(let_in: bool) -> io::Result<Option<kernel::Joined>> {
        let (let_in, every) = (Some(let_in), Some(200));
        Ok(Some(kernel::Joined { let_in, every }))
    }

    /// An interface may carry what is sent before its keys are agreed on, and it has a channel even sooner.
    /// No event told of the join: the service came after its first steps.
    #[test]
    fn no_link_begins_before_the_access_point_let_the_computer_in() {
        type Says = fn() -> io::Result<Option<kernel::Joined>>;
        let not_yet: [Says; 3] = [
            || is_in(false),
            || Ok(None),
            || Err(ErrorKind::TimedOut.into()),
        ];
        for says in not_yet {
            let (mut service, _ends, _kernel) = beside_a_good_card();
            let used = service.radio.as_mut().unwrap();
            used.radio
                .lists()
                .extend([(); 4].map(|()| lists(connected())));
            service.joined.extend([says(), is_in(true)]);
            assert!(service.joins_on(7).is_some());
            assert!(
                service.joins_on(7).is_some(),
                "it is not asked again at once"
            );
            assert_eq!(service.joined.len(), 1);
            service.start = now().checked_sub(Duration::from_millis(1100)).unwrap();
            assert!(service.joins_on(7).is_none());
            assert_eq!(service.every.get(&3), Some(&200), "for its move");
            assert!(service.joined.is_empty());
        }
    }

    /// A list that failed says nothing of a station that came since the last, and one with no number
    /// can't be asked for.
    #[test]
    fn no_link_begins_on_a_list_that_failed_or_is_not_that_of_its_place() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        let mut unnumbered = connected();
        unnumbered[2].index = None;
        let used = service.radio.as_mut().unwrap();
        used.radio.lists().extend([
            fails(ErrorKind::TimedOut),
            lists(connected()),
            lists(connected()),
            lists(connected()),
            lists(unnumbered),
        ]);
        assert_eq!(service.joins_on(7), Some(Why::Changed), "nobody was asked");
        assert_eq!(service.joins_on(7), None);
        // What a place was found by: a computer on another channel, and on this one.
        for (mhz, why) in [(5180, Some(Why::Changed)), (2437, None)] {
            let mut there = connected();
            there.retain(|i| i.index == Some(3));
            there[0].on = vec![mhz];
            let mut card = Card::made_up(2, &[2437]);
            card.number = 7;
            let place = Place {
                wifi: Wifi::of_none(),
                card,
                there,
                channel: 6,
                mhz: 2437,
            };
            assert_eq!(service.joins_at(&place), why);
        }
        assert_eq!(service.joins_on(7), Some(Why::Joins));
    }

    /// Its user is told so, as that doesn't pass by itself.
    #[test]
    fn a_driver_that_does_not_say_whether_the_connection_is_ready_is_named_for_that() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        let used = service.radio.as_mut().unwrap();
        used.radio
            .lists()
            .extend([(); 3].map(|()| lists(connected())));
        service.joined.push_back(Ok(Some(kernel::Joined {
            let_in: None,
            every: None,
        })));
        for _ in 0..2 {
            assert_eq!(service.joins_on(7), Some(Why::Unsaid));
        }
        service.start = now().checked_sub(Duration::from_millis(1100)).unwrap();
        assert_eq!(service.joins_on(7), None);
    }

    /// The next one's beacons may be further apart, and then its move to another channel takes longer.
    #[test]
    fn an_access_point_s_time_between_beacons_is_kept_for_that_one_alone() {
        for (lost, left) in [
            (Some(event(AUTHENTICATES, 3)), None),
            (None, None),
            (Some(event(BEGINS, 3)), Some(&200)),
        ] {
            let (mut service, _ends, kernel) = beside_a_good_card();
            let used = service.radio.as_mut().unwrap();
            used.radio.lists().push_back(lists(connected()));
            service.joined.push_back(is_in(true));
            assert_eq!(service.joins_on(7), None);
            let head = [16_u32, 16, 0, 0].map(u32::to_ne_bytes);
            let event = lost.unwrap_or_else(|| head.as_flattened().to_vec());
            kernel.send(&event).unwrap();
            service.events();
            service.take_the_signs(true);
            assert_eq!(service.every.get(&3), left);
        }
    }

    /// The kernel is not asked while the join goes on: some drivers have the card answer that.
    #[test]
    fn an_access_point_is_not_asked_during_a_join() {
        let (mut service, _ends, kernel) = beside_a_good_card();
        let used = service.radio.as_mut().unwrap();
        used.radio
            .lists()
            .extend([lists(connected()), lists(connected())]);
        service.joined.push_back(is_in(true));
        kernel.send(&event(AUTHENTICATES, 3)).unwrap();
        service.events();
        assert!(service.joins_on(7).is_some());
        assert_eq!(service.joined.len(), 1);
    }

    /// Two cards in one, or a second interface that a user made.
    #[test]
    fn a_connection_that_stands_says_nothing_of_another_that_is_being_made() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        let mut there = connected();
        let second = Interface {
            index: Some(4),
            name: "made-up4".into(),
            ..there[2].clone()
        };
        there.push(second);
        let used = service.radio.as_mut().unwrap();
        used.radio
            .lists()
            .extend([lists(there), lists(connected())]);
        assert!(service.joins_on(7).is_some());
        service.start = now().checked_sub(Duration::from_secs(1)).unwrap();
        assert!(
            service.joins_on(7).is_none(),
            "it stands too, or was given up"
        );
    }

    /// There is no radio while the link is off for a join, nor as it is being made.
    #[test]
    fn events_that_the_kernel_lost_count_on_every_card_and_with_no_link_too() {
        for known in [false, true] {
            let (mut service, _ends, kernel) = beside_a_good_card();
            if known {
                assert!(!service.joins_by_events(7));
            }
            service.radio = None;
            let head = [16_u32, 16, 0, 0].map(u32::to_ne_bytes);
            kernel.send(head.as_flattened()).unwrap();
            assert!(service.joins_by_events(7), "{known}");
            assert!(service.joins_by_events(8), "{known}");
            service.start = now().checked_sub(Duration::from_secs(9)).unwrap();
            assert!(!service.joins_by_events(7), "{known}");
        }
    }

    /// The link's way to another channel beside a connection, with what the kernel says before it and as
    /// it gives each command. The commands, and whether the guest keeps its link then.
    fn goes(before: &[Vec<u8>], during: Vec<(u8, Vec<u8>)>) -> (Vec<u8>, Vec<Report>, Service) {
        goes_from(lists(connected()), is_in(true), before, during)
    }

    /// The same with the kernel's answers to what it is asked before that: for the host's interfaces, and
    /// for its connection.
    fn goes_from(
        there: Answers,
        joined: io::Result<Option<kernel::Joined>>,
        before: &[Vec<u8>],
        during: Vec<(u8, Vec<u8>)>,
    ) -> (Vec<u8>, Vec<Report>, Service) {
        let (mut service, mut ends, kernel) = beside_a_good_card();
        told(&mut ends.0);
        service.guests[0].has_radio = true;
        for event in before {
            kernel.send(event).unwrap();
        }
        let used = service.radio.as_mut().unwrap();
        used.channels = Channels::ALL.and_moves();
        used.radio.has(Some(5), vec![0; 40], 0, 0);
        used.radio.lists().push_back(there);
        service.joined.push_back(joined);
        let used = service.radio.as_mut().unwrap();
        let (tells, given) = std::sync::mpsc::channel();
        let mut during = during.into_iter().peekable();
        used.radio.takes_all(move |command| {
            let _ = tells.send(command);
            if let Some((_, event)) = during.next_if(|(at, _)| *at == command) {
                kernel.send(&event).unwrap();
            }
        });
        let went = service.go((149, 5745));
        assert!(went.is_none() || service.radio.is_some());
        (given.try_iter().collect(), told(&mut ends.0), service)
    }

    /// NL80211_CMD_START_AP and NL80211_CMD_STOP_AP.
    const STARTS: u8 = 15;
    const STOPS: u8 = 16;

    #[test]
    fn a_link_that_goes_to_another_channel_begins_on_none_once_the_host_joins_a_network() {
        let (given, says, service) = goes(&[], vec![]);
        assert!(given.contains(&STARTS) && service.guests[0].has_radio);
        let unheard = |number| Report::Sent {
            number,
            heard: false,
        };
        let moved = |channel, slots| Report::Moved(Served { channel, slots });
        assert_eq!(says, [unheard(5), moved(149, Slots::ALL)]);
        let step = || event(AUTHENTICATES, 3);
        // One that waited, and one that comes as the group owner stops.
        for (before, during) in [(vec![step()], vec![]), (vec![], vec![(STOPS, step())])] {
            let (given, says, service) = goes(&before, during);
            assert!(!given.contains(&STARTS), "{before:?}");
            assert!(given.contains(&STOPS), "{before:?}");
            assert!(service.guests[0].waits.is_some(), "it is paused");
            // Each frame has one outcome.
            assert_eq!(says, [moved(6, Slots::default()), unheard(5)]);
        }
    }

    /// No event told of any of these.
    #[test]
    fn a_link_goes_to_no_other_channel_where_the_host_s_connection_is_not_known_to_be_ready() {
        for joined in [
            is_in(false),
            Ok(None),
            Ok(Some(kernel::Joined {
                let_in: None,
                every: None,
            })),
        ] {
            let (given, _, service) = goes_from(lists(connected()), joined, &[], vec![]);
            assert!(!given.contains(&STARTS));
            assert!(service.guests[0].waits.is_some(), "it is paused");
        }
        // With no list it stays as it is.
        let (given, says, service) =
            goes_from(fails(ErrorKind::TimedOut), is_in(true), &[], vec![]);
        assert!(!given.contains(&STOPS) && says.is_empty());
        assert!(service.guests[0].has_radio && service.radio.is_some());
    }

    /// With nobody heard on 149 for three seconds, a card that may leave that channel
    /// looks on 6. The AX200 beside a connection cannot go there. It must not ask the
    /// kernel about a join on each turn of the service while it waits for a node.
    #[test]
    fn the_ax200_waits_on_149_without_polling_the_host_for_a_move_to_six() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        let used = service.radio.as_mut().unwrap();
        used.seat = Some(Seat::made_up(shown::AX200));
        used.card = Card::made_up(2, &[2437, 5745]);
        used.card.number = 7;
        *used.radio.card() = used.card.clone();
        used.radio.takes_all(|_| {});
        assert_eq!(
            used.radio.go((149, 5745), 0, || false).0.unwrap(),
            Some(true)
        );
        used.first = 5745;
        used.follow = Follow::new(149);
        used.channels = Channels::ALL.and_moves();
        let mut there = connected();
        for interface in &mut there {
            interface.on = vec![5745];
        }
        there[2].width = shown::Width::Twenty;
        used.radio
            .lists()
            .extend((0..6).map(|_| lists(there.clone())));
        service.joined.push_back(is_in(true));
        service.joined.push_back(is_in(true));
        service.look(true);
        assert_eq!(left(&mut service), Some(5));
        service.follow();
        service.start = service.start.checked_sub(Duration::from_secs(4)).unwrap();
        for _ in 0..2 {
            service.follow();
        }
        assert_eq!(left(&mut service), Some(5));
        assert_eq!(service.radio.unwrap().radio.at(), (149, 5745));
    }

    #[test]
    fn the_ax200_gives_up_the_link_when_the_host_leaves_six_or_widens_it() {
        use shown::Width::{Other, Twenty};
        for (mhz, width) in [(2412, Twenty), (5745, Twenty), (2437, Other)] {
            let (mut service, _ends, _kernel) = beside_a_good_card();
            let mut there = connected();
            there[2].width = Twenty;
            let used = service.radio.as_mut().unwrap();
            used.seat = Some(Seat::made_up(shown::AX200));
            used.radio.lists().push_back(lists(there.clone()));
            there[2].on = vec![mhz];
            there[2].width = width;
            used.radio.lists().push_back(lists(there));
            service.look(true);
            assert!(service.radio.is_some());
            service.look(true);
            assert!(service.radio.is_none(), "{mhz} MHz, width {width:?}");
        }
    }

    /// The station can narrow to its primary without moving. A change of primary,
    /// even within the same 80 MHz, or a width we can't share ends the link.
    #[test]
    fn the_ax200_follows_the_width_of_a_connection_on_149_only_on_that_primary() {
        use shown::Width::{Eighty, Other, Twenty};

        for (mhz, width) in [(5765, Eighty(5775)), (5745, Eighty(5795)), (5745, Other)] {
            let (mut service, _ends, _kernel) = beside_a_good_card();
            let used = service.radio.as_mut().unwrap();
            used.seat = Some(Seat::made_up(shown::AX200));
            used.card = Card::made_up(2, &[5745, 5765, 5785, 5805]);
            used.card.number = 7;
            *used.radio.card() = used.card.clone();
            used.radio.takes_all(|_| {});
            assert_eq!(
                used.radio.go((149, 5745), 0, || false).0.unwrap(),
                Some(true)
            );
            used.first = 5745;
            used.follow = Follow::new(149);
            let mut there = connected();
            for interface in &mut there {
                interface.on = vec![5745];
            }
            for (primary, span) in [(5745, Eighty(5775)), (5745, Twenty), (mhz, width)] {
                there[2].on = vec![primary];
                there[2].width = span;
                used.radio.lists().push_back(lists(there.clone()));
            }
            for stays in [true, true, false] {
                service.look(true);
                assert_eq!(service.radio.is_some(), stays, "{mhz} MHz, width {width:?}");
            }
        }
    }

    /// The driver was shown to keep a connection beside the link on the bands below that.
    #[test]
    fn a_link_goes_nowhere_beside_a_connection_on_a_band_not_shown() {
        for (mhz, goes) in [(5955, false), (5180, true)] {
            let (mut service, _ends, _kernel) = beside_a_good_card();
            let mut there = connected();
            there[2].on = vec![mhz];
            let used = service.radio.as_mut().unwrap();
            used.seat = Some(Seat::made_up(shown::tests::SOME));
            used.radio.lists().push_back(lists(there));
            let (tells, given) = std::sync::mpsc::channel();
            used.radio.takes_all(move |command| {
                let _ = tells.send(command);
            });
            assert_eq!(service.go((149, 5745)).is_some(), goes, "{mhz}");
            let given: Vec<_> = given.try_iter().collect();
            assert_eq!(given.contains(&STOPS), goes, "{mhz}");
        }
    }

    /// What it hears the host's searches by goes with it: another may have begun in the place of the one it
    /// knows of.
    #[test]
    fn a_link_that_goes_to_another_channel_leaves_where_the_kernel_lost_some_of_what_it_said() {
        let lost = [16_u32, 16, 0, 0].map(u32::to_ne_bytes);
        let (given, _, service) = goes(&[], vec![(STOPS, lost.as_flattened().to_vec())]);
        assert!(!given.contains(&STARTS));
        assert!(service.radio.is_none() && service.guests[0].waits.is_some());
    }

    /// The host may lose its connection as the link changes its channel, which is the link's doing as
    /// much as right after it.
    #[test]
    fn a_connection_that_is_lost_as_the_link_goes_to_another_channel_counts() {
        let of = Attributes::default().number(1, 7).number(3, 3);
        let of = of.with(54, &4_u16.to_ne_bytes());
        let len = u32::try_from(20 + of.bytes().len()).unwrap();
        let head = [len, 16, 0, 0, u32::from_ne_bytes([48, 1, 0, 0])];
        let unheard = [head.map(u32::to_ne_bytes).as_flattened(), of.bytes()].concat();
        let (given, _, service) = goes(&[], vec![(STOPS, unheard)]);
        assert!(!given.contains(&STARTS));
        assert!(service.radio.is_none() && is_due(&service));
    }

    /// The kernel took no command of these, and says nothing of whether they are done.
    #[test]
    fn a_card_is_the_host_s_again_only_once_the_kernel_lists_none_of_the_link_s_own() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        service.give_back("its VM left the link");
        assert_eq!(service.leaving, [1, 2]);
        for (listed, gone) in [
            (there(), false),
            (vec![there().remove(0)], false),
            (gone(), true),
        ] {
            assert_eq!(service.is_given_back(&listed), gone);
        }
        // Where it does say it, that is that.
        let (mut service, _ends, _kernel) = beside_a_good_card();
        service.radio.as_mut().unwrap().radio.takes_all(|_| ());
        service.give_back("its VM left the link");
        assert!(service.is_given_back(&there()));
    }

    #[test]
    fn a_guest_that_had_the_link_waits_for_all_that_may_pass_and_another_for_a_join() {
        let (mut service, _ends, _kernel) = beside_a_good_card();
        let waits = |before: bool| Waits {
            since: 0,
            address: OWN,
            channels: Channels::ALL.and_moves(),
            before: before.then(|| Follow::new(6)),
        };
        let passes = || Why::Now("made up".into());
        for (why, had, another) in [
            (Why::Joins, true, true),
            (Why::Changed, true, true),
            (Why::Unsaid, true, true),
            (passes(), true, false),
            (Why::No(No::Now), true, false),
            (Why::Trying, true, false),
            (Why::InUse("iwlmld".into()), false, false),
            (Why::No(No::Card), false, false),
            (Why::Tried(Found::Lost), false, false),
        ] {
            for (before, stays) in [(true, had), (false, another)] {
                service.guests[0].waits = None;
                let says = service.has_none(0, waits(before), &why);
                assert_eq!(says.is_none(), stays, "{why}, {before}");
                assert_eq!(service.guests[0].waits.is_some(), stays, "{why}, {before}");
            }
        }
        // The join after a sleep takes most of a minute.
        for (seconds, says) in [(60, None), (121, Some(Report::Busy))] {
            service.start = now().checked_sub(Duration::from_secs(seconds)).unwrap();
            assert_eq!(service.has_none(0, waits(true), &passes()), says);
        }
    }

    /// The card is tried in full once the computer is on no network, if it was tried beside a connection
    /// alone, and the guest whose link was there is not to break off for that.
    #[test]
    fn a_guest_that_had_the_link_waits_through_a_try_of_its_card() {
        for (before, stays) in [(true, true), (false, false)] {
            let (mut service, _ends, _kernel) = beside_a_good_card();
            service.radio = None;
            let _try = tries(&mut service, 2437);
            service.guests[0].waits = Some(Waits {
                since: 0,
                address: OWN,
                channels: Channels::ALL.and_moves(),
                before: before.then(|| Follow::new(6)),
            });
            for _ in 0..2 {
                service.join_the_waiting();
                assert_eq!(service.guests[0].waits.is_some(), stays);
                assert!(!service.guests[0].gone);
            }
            service.start = now().checked_sub(Duration::from_secs(121)).unwrap();
            service.join_the_waiting();
            assert_eq!(service.guests[0].gone, before, "it asks again after that");
        }
    }

    /// Another search may have begun in the place of the one it knows of.
    #[test]
    fn no_search_is_stopped_once_the_kernel_lost_some_of_what_it_said() {
        for on in [0, 1] {
            let (mut service, _ends, kernel) = beside_a_good_card();
            let (ours, searches) = UnixDatagram::pair().unwrap();
            let used = service.radio.as_mut().unwrap();
            used.heard_of = Some(Socket::made_up(ours.into()));
            service.start = now().checked_sub(Duration::from_secs(1)).unwrap();
            service.stop_searches();
            assert!(service.radio.as_ref().unwrap().heard_of.is_some());
            let head = [16_u32, 16, 0, 0].map(u32::to_ne_bytes);
            [&kernel, &searches][on].send(head.as_flattened()).unwrap();
            service.start = now().checked_sub(Duration::from_secs(2)).unwrap();
            service.events();
            service.stop_searches();
            assert!(service.radio.as_ref().unwrap().heard_of.is_none(), "{on}");
        }
    }

    /// What it does with the card before that may take seconds, and the host waits.
    #[test]
    fn a_join_comes_before_the_nodes_that_answer_nothing() {
        let (mut service, _ends, kernel) = beside_the_link([lists(there()), lists(there())]);
        let used = service.radio.as_mut().unwrap();
        let frame = write_action(NODE, OWN, &begin_body(0));
        used.radio.has(Some(1), frame, 0, 0);
        service.start = now().checked_sub(Duration::from_secs(4)).unwrap();
        kernel.send(&event(AUTHENTICATES, 3)).unwrap();
        service.events();
        let given = service.radio.as_mut().unwrap().radio.given();
        service.look(false);
        assert!(service.radio.is_none());
        assert_eq!(given.try_recv(), Ok(16), "the group owner stops first");
    }

    #[test]
    fn one_list_is_for_finding_out_who_is_around_too() {
        let (mut service, _ends, _kernel) = beside_the_link([lists(there()), lists(there())]);
        service.start = now().checked_sub(Duration::from_secs(11)).unwrap();
        service.look(true);
        assert_eq!(left(&mut service), Some(1));
        assert_eq!(service.radio.map(|used| used.around > 0), Some(true));
    }

    /// Its interface may be gone by then, or down.
    #[test]
    fn a_station_that_had_a_channel_makes_no_connection_once_the_kernel_lists_it_no_more() {
        let mut there = there();
        there[2].on = vec![2437];
        let (mut service, _ends, _kernel) = beside_the_link([
            lists(there),
            lists(gone()),
            fails(ErrorKind::TimedOut),
            lists(gone()),
        ]);
        assert!(
            service.joins_on(7).is_some(),
            "the list says that it makes one"
        );
        for (s, why) in [(9, None), (18, Some(Why::Changed)), (27, None)] {
            service.start = now().checked_sub(Duration::from_secs(s)).unwrap();
            assert_eq!(service.joins_on(7), why, "{s} s later");
        }
    }

    #[test]
    fn a_sign_that_no_list_judges_counts_until_one_does() {
        let (mut service, _ends, kernel) = beside_the_link([fails(ErrorKind::TimedOut)]);
        service.radio.as_mut().unwrap().seat = Some(Seat::made_up("mac80211_hwsim"));
        kernel.send(&event(ENTERS, 9)).unwrap();
        let changed = service.events();
        service.look(changed);
        assert!(service.radio.is_none() && service.work.is_none());
        assert!(service.joins_by_events(7));
        // None of the host's stations is it.
        service.there = there();
        service.take_the_signs(true);
        assert!(!service.joins_by_events(7));
    }

    #[test]
    fn a_card_whose_driver_has_no_name_or_may_stop_for_good_gets_no_link() {
        let of = |driver: &str| seated(Some(Seat::made_up(driver))).map(|seat| seat.driver);
        for driver in ["iwlmld", "mac80211_hwsim"] {
            assert_eq!(of(driver), Ok(driver.into()));
        }
        assert_eq!(of("mt7921e"), Err(Why::Stops("mt7921e".into())));
        // It comes or goes, so a guest asks again.
        for none in [of(""), seated(None).map(|seat| seat.driver)] {
            assert!(
                matches!(&none, Err(why @ Why::Now(_)) if why.may_pass()),
                "{none:?}"
            );
        }
    }

    /// Off channel 6 it may be the rules of the place that keep a card silent.
    #[test]
    fn a_card_that_says_nothing_on_a_try_is_judged_by_channel_6_alone() {
        let kept = |mhz: u32, times: usize| {
            let (mut service, _guest, _card) = service();
            for _ in 0..times {
                let tell = tries(&mut service, mhz);
                assert!(tell.send(Ok(Found::Silent)).is_ok());
                service.finish();
            }
            (
                service.known(&Seat::made_up("made-up")),
                service.silent.len(),
            )
        };
        assert_eq!(kept(5220, 2), (None, 2));
        assert_eq!(kept(2437, 1), (None, 0));
        assert_eq!(kept(2437, 2), (Some(Found::Silent), 0));
    }

    /// It says so whoever takes what the try found, on any channel, and the card isn't asked again at once.
    #[test]
    fn a_try_that_the_card_held_up_counts_on_any_channel_and_as_the_service_ends() {
        let held = || Err(Nothing::Held("trying it took 20 seconds".into()));
        for (found, mhz, known) in [
            (held(), 2437, Some(Found::Silent)),
            (held(), 5220, Some(Found::Silent)),
            (Ok(Found::Silent), 2437, Some(Found::Silent)),
            (Ok(Found::Silent), 5220, None),
        ] {
            for ends in [false, true] {
                let (mut service, mut guest, _card) = service();
                for _ in 0..2 {
                    let tell = tries(&mut service, mhz);
                    tell.send(found.clone()).unwrap();
                    service.tries = 0;
                    if ends {
                        service.leave_the_try();
                        continue;
                    }
                    service.guests[0].asks = Some(service.now());
                    service.finish();
                    let waits = found.is_err() || mhz == 2437;
                    assert_eq!(service.tries > 0, waits, "{found:?}, {mhz}");
                    assert_eq!(service.silent.is_empty(), waits, "{found:?}, {mhz}");
                    let told = format!("{:?}", told(&mut guest));
                    if found.is_err() && service.known(&Seat::made_up("made-up")).is_none() {
                        assert!(told.contains("trying it took 20 seconds"), "{told}");
                    }
                }
                let is = service.known(&Seat::made_up("made-up"));
                assert_eq!(is, known, "{found:?}, {mhz}, {ends}");
            }
        }
    }

    /// The next number is another card to what is left out by that, so each would be tried at once.
    #[test]
    fn a_card_that_is_started_again_by_two_tries_is_left_alone_whatever_the_channel() {
        for mhz in [2437, 5220] {
            let (mut service, _guest, _card) = service();
            for known in [None, Some(Found::Anew)] {
                let tell = tries(&mut service, mhz);
                assert!(tell.send(Ok(Found::Anew)).is_ok());
                service.tries = 0;
                service.finish();
                assert!(service.tries > 0 && service.silent.is_empty(), "{mhz}");
                assert_eq!(service.known(&Seat::made_up("made-up")), known, "{mhz}");
            }
        }
    }

    #[test]
    fn a_link_that_failed_to_go_to_a_channel_ends() {
        let next = |crashed, stands| Next::of(crashed, stands, || false);
        assert_eq!(next(false, Ok(())), Next::GoesOn);
        for why in [Fell::Nowhere, Fell::Stopped, Fell::Unknown] {
            assert_eq!(next(false, Err(why)), Next::Ends(why));
            assert_eq!(next(true, Err(why)), Next::LeavesTheCard);
            // The host's joins are not asked for then: the link ends for what is wrong with it.
            let asked = || panic!("{why} comes first");
            assert_eq!(Next::of(false, Err(why), asked), Next::Ends(why));
        }
        assert_eq!(next(true, Ok(())), Next::LeavesTheCard);
        assert_eq!(Next::of(false, Ok(()), || true), Next::Joins);
    }

    #[test]
    fn a_card_that_the_computer_uses_is_kept_off_unless_its_driver_was_shown() {
        let five = [Use {
            width: shown::Width::Twenty,
            connection: true,
            mhz: 5220,
        }];
        let of = |driver, known, used: bool, lately| {
            let uses: &[Use] = if used { &five } else { &[] };
            kept_off(driver, 5220, shown::EVERY, known, uses, lately, None)
        };
        let shown = "mac80211_hwsim";
        for driver in ["iwlmld", ""] {
            // Also where an earlier version tried it beside a connection, and wrote that down.
            for known in [None, Some(Found::Can)] {
                let off = of(driver, known, true, false);
                assert!(off == Some(Why::InUse(driver.into())), "{driver:?}");
                let off = of(driver, known, false, true);
                assert!(matches!(off, Some(Why::Now(_))), "{driver:?}");
                assert!(of(driver, known, false, false).is_none(), "{driver:?}");
            }
        }
        for used in [true, false] {
            assert!(of(shown, None, used, true).is_none());
            assert!(of(shown, Some(Found::Can), used, true).is_none());
            // Its verdict is the reason to tell.
            for bad in [
                Found::Lost,
                Found::Hung,
                Found::Silent,
                Found::Anew,
                Found::Cannot,
            ] {
                assert!(of("iwlmld", Some(bad), used, true).is_none());
            }
        }
        // One that was shown on some bands may come back on another, where the card has one.
        let of = |bands| kept_off(shown::tests::SOME, 2437, bands, None, &[], true, None);
        assert!(matches!(of(shown::EVERY), Some(Why::Now(_))));
        assert!(of(&[Band::Two, Band::Five]).is_none());
        // What speaks against a connection beside the link holds for that alone.
        let of = |uses: &[Use]| kept_off(shown, 5220, shown::EVERY, None, uses, false, Some("why"));
        assert!(matches!(of(&five), Some(Why::Now(_))) && of(&[]).is_none());
        let says = |driver: &str| Why::InUse(driver.into()).to_string();
        assert!(says("iwlmld").contains("its driver iwlmld wasn't shown"));
        assert!(says("").contains("its driver wasn't shown"));
        let says = Why::Stops("mt7921e".into()).to_string();
        assert!(says.contains("the driver mt7921e may stop"), "{says}");
    }

    #[test]
    fn of_two_cards_the_one_that_may_pass_gives_the_reason_in_either_order() {
        let none = || Why::No(No::Card);
        let said = |cards: [&Why; 2]| {
            cards
                .into_iter()
                .fold(none(), |why, next| why.or(next.clone()))
        };
        let passing = [
            Why::InUse("iwlmld".into()),
            Why::Now("made up".into()),
            Why::Joins,
            Why::No(No::Now),
        ];
        let lasting = [
            Why::Stops("mt7921e".into()),
            Why::Tried(Found::Lost),
            Why::No(No::Listener),
        ];
        for one in &passing {
            for other in &lasting {
                for cards in [[one, other], [other, one]] {
                    assert!(said(cards) == *one, "{cards:?}");
                    assert!(said(cards).may_pass());
                }
            }
        }
        let [stops, tried, no] = &lasting;
        for one in [stops, tried] {
            assert!(
                said([one, no]) == *one && said([no, one]) == *one,
                "{one:?}"
            );
        }
        assert!(none().or(stops.clone()) == *stops && !stops.may_pass());
    }
}
