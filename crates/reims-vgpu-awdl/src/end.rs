//! The radio's end of the link, whole: what a guest's macOS asks of its Wi-Fi card, carried out on
//! a radio that is on one channel at a time, and moves to another now and then ([`End::serve`]).
//!
//! The caller passes in the guest's orders and every frame its radio hears, takes what to send
//! ([`End::next_frame`]) and hands each one's outcome back ([`End::sent`]), and takes the events
//! for the guest ([`End::next_event`]). [`End::wakes_at`] says when to ask again.

use std::collections::VecDeque;

use crate::airtime;
use crate::bytes::Address;
use crate::clock::{Clock, Followed, ROUND, SLOT, Stay, TU, Timers, WINDOWS};
use crate::election::Standing;
use crate::element;
use crate::frame::{self, Is, Refused};
use crate::peers::{Part, Peers};
use crate::sequence::SLOTS;
use crate::template::{Served, Template};
use crate::turns::{Connection, Place, Turns};

/// How long a frame keeps clear of the start and end of a node's stay, slots in a row on one
/// channel, as nodes are still changing channel then (owly's specification, AWDL-16).
pub const GUARD: u64 = 3 * TU;
/// The most frames that wait for their time, past which no packet is taken ([`End::packet`]): what
/// a radio sends in some four slots, so that it has the next ones while the guest hears of the room.
pub const MOST_WAITING: usize = 256;
/// The action frames that find room past [`MOST_WAITING`], as a guest that sends a file keeps the
/// queue full of packets.
pub const FOR_ACTIONS: usize = 64;
/// The most frames with the radio at once. A radio may take milliseconds to say how one went, so it
/// has the next ones by then. What it holds can't be called back: at 12 Mbit/s they are out within a
/// third of a slot, and near a slot's end it gets no more than still fit.
pub const MOST_WITH_RADIO: usize = 16;
/// How long a data frame waits for its node: two rounds, so a node that visits this channel once a
/// round gets two chances.
pub const DATA_WAITS: u64 = 2 * ROUND;
/// How long a packet lets those of other connections go before it. An older one goes in the order in
/// which all came, so that it has the rest of [`DATA_WAITS`] to itself and those that came before it.
const LETS_BY: u64 = ROUND;
/// How often a packet goes to the radio, which itself sends a frame several times before it says that
/// no node acknowledged it: twice at once, and then once in each later slot its node is here in. A
/// node that left its channel early has the packet at its next stay so, and a radio that refuses each
/// frame at once is not asked without end.
const TRIES: u8 = 4;
const AT_ONCE: u8 = 2;
/// The longest an action frame waits, whatever the guest asks.
pub const ACTION_WAITS: u64 = 2_000_000;
/// The most events that wait for the guest: what 16 nodes send in a second, and as many data
/// frames again.
pub const MOST_EVENTS: usize = 512;
/// How long the second packet of a connection waits for the guest's answer to the first, in
/// microseconds. macOS has a race in how it takes a connection's first two packets: one that comes
/// while it still makes the connection for the one before is lost ("File exists", by its log), and
/// its sender repeats it a second later or more. QUIC's first message is two packets. Of 496
/// connections between two macOS 26.7.2 guests 53 lost the second, up to 3.2 ms after the first and
/// always before the guest's answer to that, and to give it both at once changed nothing, as it
/// takes each by itself. The answer came within 4.2 ms for half of them, within 28 for 99 of 100, and
/// after 77 once: the latest are to a program's first connection. A sender without an answer
/// repeated its packets after 0.35 s or more, but for 1 of 36 (all measured).
const ANSWERS: u64 = 200_000;
/// How many packets of a connection wait at most: more is no first message, and its guest may have
/// nothing to answer.
const MOST_BEHIND: usize = 16;
/// How many connections are known to be no new ones, and for how long after a packet of one, in
/// microseconds.
const MOST_KNOWN: usize = 64;
const KNOWN_FOR: u64 = 60_000_000;
/// How long a frame may be with the radio and have no outcome: the radio lost it.
const RADIO_LOST: u64 = ROUND;
/// How often the guest gets the clock when nothing about it changed, in microseconds.
const CLOCK_EVERY: u64 = 1_000_000;
/// The shortest time between two periodic frames, whatever the guest asks: a window.
const SHORTEST_PERIOD: u64 = 16 * TU;
/// The numbers of slots, after which they come round.
const SLOT_NUMBERS: u16 = 16384;

/// When a single action frame goes out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    /// As soon as the radio is on its channel.
    Now,
    /// This long after the start of the slot of this number, in microseconds.
    Slot(u16, u32),
    /// While the node it is for is on this radio's channel.
    WithPeer,
}

/// What became of a single action frame of the guest's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// It went out, and the node it was for acknowledged it, if it was for one.
    Heard,
    /// It went out, and no node acknowledged it.
    Unheard,
    /// It didn't go out in its time.
    Expired,
}

/// Something for the guest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// An action frame was heard.
    Action {
        /// When, on the caller's clock.
        at: u64,
        /// Whether that is the radio's own time.
        exact: bool,
        /// Its signal in dBm, where the radio says.
        signal: Option<i8>,
        /// Who sent it.
        from: Address,
        /// Whether its sender sent it before.
        again: bool,
        /// Its body, from its category on.
        body: Vec<u8>,
    },
    /// An IPv6 packet came.
    Packet {
        /// Whom it is for: the guest, or a group.
        to: Address,
        /// Who sent it.
        from: Address,
        /// The packet.
        packet: Vec<u8>,
    },
    /// The link's time, on a change and once a second.
    Clock(Time),
    /// A single action frame's outcome, by the number the guest gave it.
    Sent(u32, Outcome),
}

/// The link's time, as the guest is told it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Time {
    /// The caller's clock now.
    pub now: u64,
    /// When the slot of this number started, on that clock. It is before 0 for a slot that started
    /// before the clock did.
    pub start: i64,
    /// The slot's number. The low four bits are its place in the round.
    pub slot: u16,
    /// Whose time it is.
    pub master: Address,
    /// The channel the radio is on, and the slots it is there in.
    pub served: Served,
}

/// A frame for the radio.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Send {
    /// What [`End::sent`] names it by.
    pub number: u64,
    /// The node it is for, whose acknowledgement the radio waits for, or `None` for a group.
    pub one: Option<Address>,
    /// The frame, from its frame control field on, without its check sequence.
    pub bytes: Vec<u8>,
}

/// What was left out, by its cause. A count, once it is past its first, says how often.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Frames of the link's that were cut short, or whose elements don't add up.
    pub broken: u64,
    /// Data with a protocol other than IPv6, or the long header.
    pub protocol: u64,
    /// Action frames of new nodes past the most that are kept.
    pub crowded: u64,
    /// Data from nodes that sent no action frame.
    pub strangers: u64,
    /// Events the guest didn't take in time.
    pub events: u64,
    /// The guest's data whose node didn't come in its time.
    pub late: u64,
    /// The guest's frames too short for Ethernet's header.
    pub guest_short: u64,
    /// The guest's frames whose type isn't IPv6's: those of another protocol, and any whose header
    /// isn't Ethernet's own.
    pub guest_protocol: u64,
    /// The guest's frames from another address than its own.
    pub guest_source: u64,
    /// The guest's packets that are empty, or longer than the link carries.
    pub guest_length: u64,
    /// The guest's packets that no node acknowledged, however often they went out.
    pub unheard: u64,
    /// Frames the radio gave no outcome of.
    pub lost: u64,
    /// Times that the followed node's frames couldn't be right, or jumped.
    pub time: u64,
}

/// What became of the guest's data that the radio got in one of a round's slots, for one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tried {
    /// How many frames the radio said the outcome of.
    pub frames: u64,
    /// Those of them that no node acknowledged.
    pub unheard: u64,
    /// The sum of the times until the outcomes, in microseconds.
    pub took: u64,
}

impl Tried {
    /// Counts what `other` did too.
    pub fn add(&mut self, other: Tried) {
        self.frames = self.frames.saturating_add(other.frames);
        self.unheard = self.unheard.saturating_add(other.unheard);
        self.took = self.took.saturating_add(other.took);
    }
}

/// How the other nodes' data came.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Came {
    /// Frames that held several packets.
    pub joined: u64,
    /// Those packets, in all.
    pub parts: u64,
    /// Packets of a frame that was sent again although it had come.
    pub copies: u64,
}

impl Came {
    fn count(&mut self, part: Part) {
        let more = match part {
            Part::First => return,
            Part::Copy => (0, 0, 1),
            Part::Another(2) => (1, 2, 0),
            Part::Another(_) => (0, 1, 0),
        };
        let (joined, parts, copies) = more;
        self.add(Came {
            joined,
            parts,
            copies,
        });
    }

    /// Counts what `other` did too.
    pub fn add(&mut self, other: Came) {
        self.joined = self.joined.saturating_add(other.joined);
        self.parts = self.parts.saturating_add(other.parts);
        self.copies = self.copies.saturating_add(other.copies);
    }
}

/// The queue holds the most it can.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Full;

/// What a waiting frame is.
#[derive(Clone, Debug)]
enum What {
    /// An IPv6 packet.
    Data(Vec<u8>),
    /// An action frame, by the guest's number.
    Action(u32, Template),
}

/// When a waiting frame can go.
#[derive(Clone, Copy, Debug)]
enum Due {
    /// From this time on.
    From(u64),
    /// While its node is here.
    WithPeer,
}

/// A frame that waits for its time.
#[derive(Clone, Debug)]
struct Waiting {
    to: Address,
    what: What,
    due: Due,
    /// When it is worth nothing any more.
    until: u64,
    /// Its place among those that wait: one that comes back goes before those that came after it.
    order: u64,
    /// Where a packet for one node stands in its connection's turns. A frame without that goes once
    /// all that came before it went, and none that came after it goes before it.
    place: Option<Place>,
    /// How often the radio had it, and when last.
    tries: u8,
    tried: u64,
}

impl Waiting {
    /// How long it keeps the air, about and at most.
    fn lasts(&self) -> u64 {
        airtime(match &self.what {
            What::Data(packet) => packet.len(),
            What::Action(..) => frame::LONGEST_BODY,
        })
    }
}

/// A frame the radio has.
#[derive(Clone, Debug)]
struct WithRadio {
    number: u64,
    /// The guest's number for it, where it waits for the outcome.
    id: Option<u32>,
    /// A packet the radio can give back for another try, and the slot in which it got it.
    packet: Option<(Waiting, usize)>,
    /// How long it keeps the air, about.
    lasts: u64,
    since: u64,
}

/// A frame sent again and again.
#[derive(Clone, Debug)]
struct Periodic {
    template: Template,
    every: u64,
    next: u64,
}

/// A frame sent in some slots of every round.
#[derive(Clone, Debug)]
struct Repeated {
    template: Template,
    offset: u64,
    slots: crate::sequence::Slots,
    /// The slot it last went out in, by its number.
    last: Option<u16>,
}

/// A connection whose first packet the guest has not answered yet: until when the others wait for
/// that ([`ANSWERS`]), and they.
#[derive(Clone, Debug)]
struct New {
    connection: Connection,
    until: u64,
    behind: Vec<Event>,
}

/// The radio's end of the link for one guest.
#[derive(Clone, Debug)]
pub struct End {
    address: Address,
    served: Served,
    clock: Clock,
    /// How the guest stands in the election: whose time it follows, and what its frames say.
    standing: Standing,
    peers: Peers,
    periodic: Option<Periodic>,
    repeated: Option<Repeated>,
    waiting: VecDeque<Waiting>,
    turns: Turns,
    with_radio: Vec<WithRadio>,
    events: VecDeque<Event>,
    /// The connections of the packets that came or went of late, and when each one's last did.
    known: Vec<(Connection, u64)>,
    /// The connections whose first packet the guest has not answered yet.
    new: Vec<New>,
    /// The outcomes, apart from the other events so that none is lost: there are never more than
    /// single frames taken, which are bounded with these counted in.
    outcomes: VecDeque<(u32, Outcome)>,
    /// When the guest was last told the time.
    told: Option<u64>,
    next_number: u64,
    data_sent: u16,
    /// How many frames ever waited.
    waited: u64,
    counts: Counts,
    came: Came,
    tried: [Tried; SLOTS],
}

impl End {
    /// The link comes on for a guest at `address`, on a radio that serves `served`. The guest is
    /// its own master until it says otherwise.
    pub fn new(address: Address, served: Served, now: u64) -> End {
        End {
            address,
            served,
            clock: Clock::new(now),
            standing: Standing::alone(address),
            peers: Peers::new(served.channel),
            periodic: None,
            repeated: None,
            waiting: VecDeque::new(),
            turns: Turns::default(),
            with_radio: Vec::new(),
            events: VecDeque::new(),
            known: Vec::new(),
            new: Vec::new(),
            outcomes: VecDeque::new(),
            told: None,
            next_number: 0,
            data_sent: 0,
            waited: 0,
            tried: [Tried::default(); SLOTS],
            counts: Counts::default(),
            came: Came::default(),
        }
    }

    /// The radio serves `served` from now on. What waits for its node goes out as that is there on
    /// the new channel, and the guest is told.
    pub fn serve(&mut self, served: Served) {
        if self.served == served {
            return;
        }
        self.served = served;
        self.waits_no_more();
        self.peers.serve(served.channel);
        let mut all: Vec<&mut Template> = Vec::new();
        all.extend(self.periodic.iter_mut().map(|p| &mut p.template));
        all.extend(self.repeated.iter_mut().map(|r| &mut r.template));
        all.extend(self.waiting.iter_mut().filter_map(|w| match &mut w.what {
            What::Action(_, template) => Some(template),
            What::Data(_) => None,
        }));
        for template in all {
            // Each has its room, as it was written there before.
            template.serve(served);
        }
        self.told = None;
    }

    /// The guest's address on the link.
    pub fn address(&self) -> Address {
        self.address
    }

    /// What was left out so far.
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// How the other nodes' data came so far.
    pub fn came(&self) -> Came {
        self.came
    }

    /// What became of the guest's data so far, by the slot of the round in which the radio got it.
    pub fn tried(&self) -> [Tried; SLOTS] {
        self.tried
    }

    /// Follows its `standing`'s master's time from now on, and says the rest of it in its frames.
    /// The guest's own address as the master makes its time the group's, going on from what it is.
    pub fn follow(&mut self, standing: Standing) {
        if self.standing.master != standing.master {
            self.clock.follow_another();
            self.told = None;
        }
        self.standing = standing;
    }

    /// Sends an action frame of `kind` with `elements` every `period` TU, or ends that where there
    /// are none.
    pub fn periodic(
        &mut self,
        kind: u8,
        elements: &[u8],
        period: u32,
        now: u64,
    ) -> Result<(), Refused> {
        if elements.is_empty() {
            self.periodic = None;
            return Ok(());
        }
        let every = u64::from(period).saturating_mul(TU).max(SHORTEST_PERIOD);
        // A new one goes on in the old one's time: guests write it anew at each change.
        let next = self.periodic.as_ref().map_or(now, |p| p.next);
        self.periodic = Some(Periodic {
            template: Template::whole(kind, elements, self.served)?,
            every,
            next: next.min(now.saturating_add(every)),
        });
        Ok(())
    }

    /// Sends an action frame of `kind` with `elements` in each of `slots`, `offset` microseconds
    /// after its start, or ends that where there are no elements.
    pub fn repeated(
        &mut self,
        kind: u8,
        elements: &[u8],
        offset: u32,
        slots: crate::sequence::Slots,
    ) -> Result<(), Refused> {
        if elements.is_empty() {
            self.repeated = None;
            return Ok(());
        }
        self.repeated = Some(Repeated {
            template: Template::whole(kind, elements, self.served)?,
            offset: u64::from(offset),
            slots,
            last: self.repeated.as_ref().and_then(|r| r.last),
        });
        Ok(())
    }

    /// How many frames of the guest's wait, are with the radio, or have an outcome to be told.
    #[must_use]
    pub fn held(&self) -> usize {
        let held = self.waiting.len().saturating_add(self.outcomes.len());
        held.saturating_add(self.with_radio.len())
    }

    /// Sends one action frame of `kind` with `elements` to `to`, within `within` microseconds, or
    /// [`ACTION_WAITS`] where that is 0 or longer. Its outcome comes as [`Event::Sent`] with `id`.
    #[allow(
        clippy::too_many_arguments,
        reason = "each is a field of the guest's one order"
    )]
    pub fn action(
        &mut self,
        id: u32,
        to: Address,
        kind: u8,
        elements: &[u8],
        when: When,
        within: u32,
        now: u64,
    ) -> Result<Result<(), Full>, Refused> {
        let template = Template::new(kind, elements, self.served)?;
        if self.held() >= MOST_WAITING + FOR_ACTIONS {
            return Ok(Err(Full));
        }
        let within = match u64::from(within) {
            0 => ACTION_WAITS,
            w => w.min(ACTION_WAITS),
        };
        let mut until = now.saturating_add(within);
        let due = match when {
            When::Now => Due::From(now),
            When::WithPeer => Due::WithPeer,
            When::Slot(number, offset) => {
                let m = self.clock.at(now);
                let ahead = number.wrapping_sub(m.window / WINDOWS) % SLOT_NUMBERS;
                if ahead >= SLOT_NUMBERS / 2 {
                    until = now; // that slot is over
                }
                let start = now.saturating_sub(m.into_slot());
                let slots = u64::from(ahead).saturating_mul(SLOT);
                Due::From(
                    start
                        .saturating_add(slots)
                        .saturating_add(u64::from(offset)),
                )
            }
        };
        self.wait(to, What::Action(id, template), due, until);
        Ok(Ok(()))
    }

    /// Sends the packet of one of the guest's Ethernet frames, as [`Self::packet`] does. The link
    /// carries IPv6 from the guest's own address: any other frame is counted, by its cause, and gone.
    ///
    /// # Errors
    /// [`Self::packet`]'s.
    pub fn ethernet(&mut self, frame: &[u8], now: u64) -> Result<(), Full> {
        let Some((head, packet)) = frame.split_first_chunk::<14>() else {
            self.counts.guest_short = self.counts.guest_short.saturating_add(1);
            return Ok(());
        };
        let [t0, t1, t2, t3, t4, t5, f0, f1, f2, f3, f4, f5, p0, p1] = *head;
        if u16::from_be_bytes([p0, p1]) != frame::IPV6 {
            self.counts.guest_protocol = self.counts.guest_protocol.saturating_add(1);
        } else if Address([f0, f1, f2, f3, f4, f5]) != self.address {
            self.counts.guest_source = self.counts.guest_source.saturating_add(1);
        } else {
            return self.packet(Address([t0, t1, t2, t3, t4, t5]), packet, now);
        }
        Ok(())
    }

    /// Sends an IPv6 packet to `to`, once that node is here. One whose node doesn't come in
    /// [`DATA_WAITS`] is counted and gone, as on any network, so a node that left holds up the
    /// others for no longer than that.
    ///
    /// # Errors
    /// [`Full`] where [`MOST_WAITING`] frames are held: the packet is still the caller's, to be
    /// sent once fewer are. One let go of here would be a loss to the guest's TCP, which would slow
    /// down for it as it does for a crowded network.
    pub fn packet(&mut self, to: Address, packet: &[u8], now: u64) -> Result<(), Full> {
        if packet.len() > frame::LONGEST_PACKET || packet.is_empty() {
            self.counts.guest_length = self.counts.guest_length.saturating_add(1);
        } else if self.held() >= MOST_WAITING {
            return Err(Full);
        } else {
            let connection = Connection::back(packet);
            if connection.is_one() {
                self.is_new(connection, now);
                self.over(|n| n.connection == connection);
            }
            let until = now.saturating_add(DATA_WAITS);
            self.wait(to, What::Data(packet.to_vec()), Due::WithPeer, until);
        }
        Ok(())
    }

    /// Takes a frame the radio heard at `at`, on the caller's clock, which is the radio's own time
    /// where `exact`.
    pub fn heard(&mut self, bytes: &[u8], at: u64, exact: bool, signal: Option<i8>) {
        let frame = match frame::read(bytes) {
            Ok(frame) => frame,
            Err(Refused::NotTheLinks) => return,
            Err(Refused::Protocol) => {
                self.counts.protocol = self.counts.protocol.saturating_add(1);
                return;
            }
            Err(Refused::Short | Refused::Elements | Refused::Long) => {
                self.counts.broken = self.counts.broken.saturating_add(1);
                return;
            }
        };
        match frame.is {
            Is::Action(a) if a.from != self.address && self.is_ours(a.to) => {
                let waited = a.sent.wrapping_sub(a.written);
                if !self.peers.action(a.from, &a.elements, waited, at) {
                    self.counts.crowded = self.counts.crowded.saturating_add(1);
                    return;
                }
                if self.peers.twice(a.from, frame.number, frame.again, a.body) {
                    return;
                }
                if a.from == self.standing.master
                    && let Some(e) = element::first(&a.elements, element::TIMERS)
                    && let Some(timers) = Timers::read(e.value)
                {
                    match self.clock.follow(timers, waited, at) {
                        Followed::Close(_) => {}
                        Followed::Taken => self.told = None,
                        Followed::Far | Followed::Wrong => {
                            self.counts.time = self.counts.time.saturating_add(1);
                        }
                    }
                }
                self.event(Event::Action {
                    at,
                    exact,
                    signal,
                    from: a.from,
                    again: frame.again,
                    body: a.body.to_vec(),
                });
            }
            Is::Data(d) if d.from != self.address => {
                if d.packets.iter().all(|(to, _)| !self.is_ours(*to)) {
                    return;
                }
                if !self.peers.data(d.from, at) {
                    self.counts.strangers = self.counts.strangers.saturating_add(1);
                    return;
                }
                for (to, packet) in d.packets {
                    let from = d.from;
                    let part = self.peers.part(from, frame.number, frame.again, &packet);
                    self.came.count(part);
                    if self.is_ours(to) && part != Part::Copy {
                        self.gives(to, from, packet, at);
                    }
                }
            }
            Is::Action(_) | Is::Data(_) => {}
        }
    }

    /// Whether a frame for `to` is for the guest.
    fn is_ours(&self, to: Address) -> bool {
        to == self.address || to.is_group()
    }

    /// Gives the guest the packet that came at `at`, unless it waits for the guest's answer to the
    /// one before ([`ANSWERS`]).
    fn gives(&mut self, to: Address, from: Address, packet: Vec<u8>, at: u64) {
        let connection = Connection::of(&packet);
        let event = Event::Packet { to, from, packet };
        if to != self.address || !connection.is_one() {
            return self.event(event);
        }
        let first = self.is_new(connection, at);
        if let Some(new) = self.new.iter_mut().find(|n| n.connection == connection) {
            new.behind.push(event);
            if new.behind.len() >= MOST_BEHIND {
                self.over(|n| n.connection == connection);
            }
            return;
        }
        self.event(event);
        if first {
            if self.new.len() >= MOST_KNOWN {
                for event in self.new.remove(0).behind {
                    self.event(event);
                }
            }
            self.new.push(New {
                connection,
                until: at.saturating_add(ANSWERS),
                behind: Vec::new(),
            });
        }
    }

    /// Whether the packet of `connection` that came or went at `at` is its first here. It is known
    /// from then on.
    fn is_new(&mut self, connection: Connection, at: u64) -> bool {
        if let Some((_, last)) = self.known.iter_mut().find(|(c, _)| *c == connection) {
            return at.saturating_sub(std::mem::replace(last, at)) > KNOWN_FOR;
        }
        if self.known.len() >= MOST_KNOWN {
            let last = |(_, (_, last)): &(usize, &(Connection, u64))| *last;
            let quietest = self.known.iter().enumerate().min_by_key(last);
            if let Some((at, _)) = quietest {
                self.known.remove(at);
            }
        }
        self.known.push((connection, at));
        true
    }

    /// The guest gets the packets behind the first of each connection for which `over` says so.
    fn over(&mut self, over: impl Fn(&New) -> bool) {
        let over: Vec<New> = self.new.extract_if(.., |n| over(n)).collect();
        for event in over.into_iter().flat_map(|n| n.behind) {
            self.event(event);
        }
    }

    /// The guest gets at once what waits for its answer: the link is about to go, or its radio to
    /// move.
    pub fn waits_no_more(&mut self) {
        self.over(|_| true);
    }

    fn event(&mut self, event: Event) {
        if self.events.len() >= MOST_EVENTS {
            self.counts.events = self.counts.events.saturating_add(1);
        } else {
            self.events.push_back(event);
        }
    }

    /// Has a frame of the guest's wait for its time, behind the others.
    fn wait(&mut self, to: Address, what: What, due: Due, until: u64) {
        let place = match &what {
            What::Data(packet) if !to.is_group() => {
                let connection = Connection::of(packet);
                // One with the radio may come back, and goes before this one then.
                let given = self.with_radio.iter().filter_map(|w| w.packet.as_ref());
                let all = self.waiting.iter().chain(given.map(|(w, _)| w));
                let own = all.filter(|w| w.place.is_some_and(|p| p.connection() == connection));
                let last = own.max_by_key(|w| w.order).and_then(|w| w.place);
                let lasts = airtime(packet.len());
                Some(self.turns.place(connection, last, lasts))
            }
            _ => None,
        };
        let order = self.waited;
        self.waited = order.wrapping_add(1);
        self.waiting.push_back(Waiting {
            to,
            what,
            due,
            until,
            order,
            place,
            tries: 0,
            tried: 0,
        });
    }

    /// The radio's word at `now` on the frame [`Send::number`] names: whether the node it was for
    /// acknowledged it, or, for a group's, whether it went out. A packet that its node didn't
    /// acknowledge waits in its old place for one more try. So does a multicast packet kept
    /// for the first listener, but only if no copy went out.
    pub fn sent(&mut self, number: u64, heard: bool, now: u64) {
        let Some(at) = self.with_radio.iter().position(|w| w.number == number) else {
            return;
        };
        let w = self.with_radio.swap_remove(at);
        let outcome = if heard {
            Outcome::Heard
        } else {
            Outcome::Unheard
        };
        self.outcome(w.id, outcome);
        let Some((packet, slot)) = w.packet else {
            return;
        };
        if !packet.to.is_group()
            && let Some(tried) = self.tried.get_mut(slot)
        {
            tried.add(Tried {
                frames: 1,
                unheard: u64::from(!heard),
                took: now.saturating_sub(w.since),
            });
        }
        if heard {
            return;
        }
        if packet.tries >= TRIES {
            self.counts.unheard = self.counts.unheard.saturating_add(1);
            return;
        }
        let behind = self.waiting.iter().position(|w| w.order > packet.order);
        let behind = behind.unwrap_or(self.waiting.len());
        self.waiting.insert(behind, packet);
    }

    fn outcome(&mut self, id: Option<u32>, outcome: Outcome) {
        if let Some(id) = id {
            self.outcomes.push_back((id, outcome));
        }
    }

    /// Lets go of what is past its time, waiting or with the radio.
    fn expire(&mut self, now: u64) {
        let mut late = Vec::new();
        self.waiting.retain(|w| {
            let keep = w.until > now;
            if !keep {
                late.push(match &w.what {
                    What::Data(_) => None,
                    What::Action(id, _) => Some(*id),
                });
            }
            keep
        });
        for id in late {
            if id.is_none() {
                self.counts.late = self.counts.late.saturating_add(1);
            }
            self.outcome(id, Outcome::Expired);
        }
        let is_lost = |w: &WithRadio| now.saturating_sub(w.since) >= RADIO_LOST;
        while let Some(at) = self.with_radio.iter().position(is_lost) {
            let w = self.with_radio.swap_remove(at);
            self.counts.lost = self.counts.lost.saturating_add(1);
            self.outcome(w.id, Outcome::Unheard);
        }
    }

    /// Whether a frame that lasts `lasts` can go out within `stay`, clear of its two guards,
    /// behind those the radio has.
    fn fits(&self, stay: Stay, lasts: u64) -> bool {
        let before: u64 = self.with_radio.iter().map(|w| w.lasts).sum();
        stay.since >= GUARD && stay.left >= GUARD.saturating_add(before).saturating_add(lasts)
    }

    /// The next frame for the radio, where one's time is now.
    pub fn next_frame(&mut self, now: u64) -> Option<Send> {
        self.expire(now);
        if self.with_radio.len() >= MOST_WITH_RADIO {
            return None;
        }
        let m = self.clock.at(now);
        let own = m.stay(self.served.slots)?;
        if let Some(p) = &mut self.periodic
            && p.next <= now
        {
            p.next = now.saturating_add(p.every);
            let body = p.template.at(now, &self.clock, &self.standing);
            return Some(self.give(Address::ALL, None, now, |from| {
                frame::write_action(Address::ALL, from, &body)
            }));
        }
        if let Some(r) = &self.repeated {
            let number = m.window / WINDOWS;
            let due = r.last != Some(number) && m.into_slot() >= r.offset;
            if due && r.slots.has(m.slot()) && self.fits(own, 0) {
                let body = r.template.at(now, &self.clock, &self.standing);
                if let Some(r) = &mut self.repeated {
                    r.last = Some(number);
                }
                return Some(self.give(Address::ALL, None, now, |from| {
                    frame::write_action(Address::ALL, from, &body)
                }));
            }
        }
        let at = self.turn(now, m.into_slot(), own)?;
        let mut w = self.waiting.remove(at)?;
        Some(match &w.what {
            What::Data(packet) => {
                let count = self.data_sent;
                self.data_sent = count.wrapping_add(1);
                let bytes = frame::write_data(w.to, self.address, count, packet);
                let send = self.give(w.to, None, now, |_| bytes);
                // With no listener, a radio that sends multicast as individual copies can
                // report that nothing went out. Keep up to one batch for a first listener,
                // leaving room for the guest's other traffic.
                let keep = send.one.is_some()
                    || w.tries == 0
                        && self.held() <= MOST_WITH_RADIO
                        && self.peers.any_here(now).is_none();
                if keep
                    && let Some(given) = self.with_radio.last_mut()
                {
                    (w.tries, w.tried) = (w.tries.saturating_add(1), now);
                    given.packet = Some((w, m.slot()));
                }
                send
            }
            What::Action(id, template) => {
                let body = template.at(now, &self.clock, &self.standing);
                self.give(w.to, Some(*id), now, |from| {
                    frame::write_action(w.to, from, &body)
                })
            }
        })
    }

    /// Which of those that wait goes, of all that can now, `into_slot` microseconds into the slot
    /// and with the radio's `own` stay: the first of the connection whose turn it is.
    fn turn(&mut self, now: u64, into_slot: u64, own: Stay) -> Option<usize> {
        let slot_since = now.saturating_sub(into_slot);
        let mut next: Option<(usize, Place)> = None;
        for (at, w) in self.waiting.iter().enumerate() {
            let sooner = match (w.place, next) {
                (Some(place), Some((_, next))) => self.turns.when(place) < self.turns.when(next),
                _ => true,
            };
            if !sooner || !self.can_go(w, now, slot_since, own) {
                continue;
            }
            let waited = DATA_WAITS.saturating_sub(w.until.saturating_sub(now));
            match (w.place, next) {
                (Some(place), Some(_)) => next = Some((at, place)),
                (Some(place), None) if waited < LETS_BY => next = Some((at, place)),
                (_, None) => return Some(at),
                (None, Some(_)) => break,
            }
        }
        let (at, place) = next?;
        self.turns.goes(place);
        Some(at)
    }

    /// Whether `w` can go now, in the slot that started at `slot_since`.
    fn can_go(&self, w: &Waiting, now: u64, slot_since: u64, own: Stay) -> bool {
        if w.tries >= AT_ONCE && w.tried >= slot_since {
            return false;
        }
        match w.due {
            Due::From(time) => time <= now,
            Due::WithPeer => {
                let here = if w.to.is_group() {
                    let alone = (w.tries == 0).then_some(own);
                    self.peers.longest_stay(now, GUARD, alone)
                } else {
                    self.peers.here(w.to, now)
                };
                here.is_some_and(|here| self.fits(here.with(own), w.lasts()))
            }
        }
    }

    /// Hands a frame to the radio.
    fn give(
        &mut self,
        to: Address,
        id: Option<u32>,
        now: u64,
        write: impl FnOnce(Address) -> Vec<u8>,
    ) -> Send {
        let number = self.next_number;
        self.next_number = number.wrapping_add(1);
        let bytes = write(self.address);
        self.with_radio.push(WithRadio {
            number,
            id,
            packet: None,
            lasts: airtime(bytes.len()),
            since: now,
        });
        Send {
            number,
            one: (!to.is_group()).then_some(to),
            bytes,
        }
    }

    /// The next event for the guest.
    pub fn next_event(&mut self, now: u64) -> Option<Event> {
        if let Some((id, outcome)) = self.outcomes.pop_front() {
            return Some(Event::Sent(id, outcome));
        }
        if self
            .told
            .is_none_or(|told| now.saturating_sub(told) >= CLOCK_EVERY)
        {
            self.told = Some(now);
            return Some(Event::Clock(self.time(now)));
        }
        self.over(|n| n.until <= now);
        self.events.pop_front()
    }

    /// The link's time.
    pub fn time(&self, now: u64) -> Time {
        let m = self.clock.at(now);
        let signed = |t: u64| i64::try_from(t).unwrap_or(i64::MAX);
        Time {
            now,
            start: signed(now).saturating_sub(signed(m.into_slot())),
            slot: m.window / WINDOWS,
            master: self.standing.master,
            served: self.served,
        }
    }

    /// When to ask for a frame or an event again where nothing else happens first: by then, or
    /// soon after, there may be one. Asking earlier does no harm. It is after `now` for a caller
    /// that took each frame there is: what is due and still here waits for this radio's channel
    /// or for an outcome, or, if an event, for room at the caller's.
    pub fn wakes_at(&self, now: u64) -> u64 {
        let m = self.clock.at(now);
        let next_slot = now.saturating_add(m.to_next()).saturating_add(GUARD);
        let open = now.saturating_add(m.until(GUARD));
        let start = now.saturating_sub(m.into_slot());
        let or_next = |due: u64| if due > now { due } else { next_slot };
        let told = self.told.map_or(now, |t| t.saturating_add(CLOCK_EVERY));
        let mut at = or_next(told);
        for new in &self.new {
            at = at.min(or_next(new.until));
        }
        if let Some(p) = &self.periodic {
            at = at.min(or_next(p.next));
        }
        if let Some(r) = &self.repeated {
            let this = start.saturating_add(r.offset.max(GUARD));
            at = at.min(or_next(this));
        }
        for w in &self.waiting {
            let can_go = match w.due {
                Due::From(time) if time > now => time,
                Due::From(_) => open,
                // A node comes by its own time: what waits for it can go once both are past the
                // guard, and that is after a slot of the one's began or of the other's.
                Due::WithPeer => {
                    let its = self.peers.until(w.to, GUARD, now);
                    its.map_or(open, |its| open.min(now.saturating_add(its)))
                }
            };
            at = at.min(can_go).min(w.until);
        }
        at.max(now)
    }
}

/// About how long a frame of `len` bytes for one node keeps the air, in microseconds.
fn airtime(len: usize) -> u64 {
    airtime::once(len, airtime::UNKNOWN)
}

#[cfg(test)]
mod tests;
