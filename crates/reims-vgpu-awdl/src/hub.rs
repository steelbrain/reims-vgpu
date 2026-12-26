//! A service with a made-up air in place of a radio ([`crate::service`]): each stream that
//! connects is a radio on it, all on one channel in every slot. Two guests on one computer meet over
//! it with no radio of the host's touched. The proof boots' and the tests'.
//!
//! One of them may have a Mac's place ([`Hub::serve_mac`]): it is on several channels in turn, by
//! the plan of its guest's own macOS as a Mac is, and the others' radios may move to where it is
//! most, as the service of a host's own card does.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::Address;
use crate::air::{Air, is_from};
use crate::element;
use crate::end::Send;
use crate::follow::{Follow, MET};
use crate::frame::{self, ELEMENTS_AT, Is, copy_for};
use crate::peers::Peers;
use crate::sequence::{Sequence, Slots};
use crate::service::{Channels, Inbox, Order, Plan, Report};
use crate::template::Served;

/// The signal each frame is heard with, a node's in the same room.
const SIGNAL: i8 = -40;
/// How long a guest's process may leave its stream unread before it is let go of.
const UNREAD: Duration = Duration::from_millis(500);

/// The channels of the Mac's place until its guest says its plan, by the counts of a real one while a
/// file went (12-24): 6 in 5 slots, 149 in 7, its access point's 157 in 4. Which slots they were is not known; that 6 is on
/// in slot 8 is so of every sequence of Apple's that was seen.
const MAC: [u8; 16] = [
    149, 149, 149, 149, 149, 149, 149, 157, 6, 6, 6, 6, 6, 157, 157, 157,
];
const HOME: u8 = 157;
/// The channels where nodes meet.
const MEETING: [u8; 3] = [6, 44, 149];

/// The networks that the two computers are on, by their channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Networks {
    /// The radios' own, where they are on one.
    pub ours: Option<u8>,
    /// The Mac's.
    pub theirs: u8,
}

impl Networks {
    /// The Mac's channels where nothing goes, or a file on another channel than its own.
    fn away(self) -> [u8; 16] {
        MAC.map(|c| if c == HOME { self.theirs } else { c })
    }

    /// The same while a file goes on its access point's own channel, as a phone was seen to have
    /// it: there in every slot but the one on channel 6.
    fn at_home(self) -> [u8; 16] {
        std::array::from_fn(|slot| if slot == 8 { 6 } else { self.theirs })
    }
}
/// How long a move takes, in which the radio hears and sends nothing.
const MOVE: Duration = Duration::from_millis(100);

/// An action frame of the Mac's place with its whole sequence in it, over `channels`: its end writes
/// the part on the one channel that the others are on.
fn whole(bytes: Vec<u8>, channels: [u8; 16]) -> Vec<u8> {
    let mut places = Vec::new();
    if let Ok(frame) = frame::read(&bytes)
        && let Is::Action(a) = frame.is
    {
        let body = bytes.len().saturating_sub(a.body.len());
        for e in &a.elements {
            let skip = match e.kind {
                element::SEQUENCE => 0,
                element::TIMERS => crate::clock::TIMERS_SEQUENCE,
                _ => continue,
            };
            places.push(
                body.saturating_add(ELEMENTS_AT)
                    .saturating_add(e.at)
                    .saturating_add(skip),
            );
        }
    }
    let mut bytes = bytes;
    for at in places {
        crate::bytes::put(&mut bytes, at, &Sequence::over(channels).bytes());
    }
    bytes
}

/// What passed so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Passed {
    /// Frames sent.
    pub sent: u64,
    /// Those of them that no node heard, or that were lost.
    pub unheard: u64,
}

struct State {
    air: Air,
    /// The channel every radio is on.
    channel: u8,
    /// What a guest is told to plan for.
    plan: Plan,
    /// Whether data for a group goes to each node by its own address.
    copies: bool,
    /// How long the air is busy with each frame beside the time of its bytes at 54 Mbit/s.
    busy: Option<Duration>,
    /// Whether the radios move, and each one's choice.
    moves: bool,
    follows: BTreeMap<u32, Follow>,
    /// The radio in the Mac's place, and when that is on the others' channel by its own word: it
    /// hears nothing at any other time.
    mac: Option<u32>,
    /// Its channels now.
    mac_on: [u8; 16],
    /// The networks, where the radios' own connection is on one too.
    networks: Option<Networks>,
    /// What the guest in the Mac's place plans itself, once it said so: its channels then are those.
    planned: Option<[u8; 16]>,
    there: Peers,
    start: Instant,
    streams: BTreeMap<u32, UnixStream>,
    addresses: BTreeMap<u32, Address>,
    passed: Passed,
    /// When each radio came, and when a frame last went from one to the other of two of which one
    /// moves and one stays, but for the Mac's place.
    came: BTreeMap<u32, u64>,
    met: BTreeMap<(u32, u32), u64>,
}

/// The service.
#[derive(Clone)]
pub struct Hub(Arc<Mutex<State>>);

impl Hub {
    /// A service with each radio on `channel`, whose air loses one frame in `lose_one_in`, or none
    /// where that is 0.
    pub fn new(channel: u8, lose_one_in: u32) -> Hub {
        Hub(Arc::new(Mutex::new(State {
            air: Air::new(0, lose_one_in),
            channel,
            plan: Plan {
                channels: Channels::of(channel),
                ..Plan::default()
            },
            copies: false,
            busy: None,
            moves: false,
            follows: BTreeMap::new(),
            mac: None,
            mac_on: MAC,
            networks: None,
            planned: None,
            there: Peers::new(channel),
            start: now(),
            streams: BTreeMap::new(),
            addresses: BTreeMap::new(),
            passed: Passed::default(),
            came: BTreeMap::new(),
            met: BTreeMap::new(),
        })))
    }

    /// Has the guests that start from now on told that the radios hear 802.11n and, in the 5 GHz
    /// band, 802.11ac: each with two streams in 20 MHz, as many cards do.
    pub fn hears_more(&self) {
        let mut state = self.0.lock();
        // LDPC and the short guard interval, no saving of power, and the rates of two streams.
        state.plan.ht[..5].copy_from_slice(&[0x2d, 0, 0, 0xff, 0xff]);
        if state.channel != 6 {
            // LDPC, and for each way the rates 0 to 8 of two streams.
            state.plan.vht = [0x10, 0, 0, 0, 0xf5, 0xff, 0, 0, 0xf5, 0xff, 0, 0];
        }
    }

    /// Has data for a group go to each node as a copy for it alone, as the service of a host's own
    /// card sends it.
    pub fn copies(&self) {
        self.0.lock().copies = true;
    }

    /// Has the air take `busy` for each frame beside the time of its bytes at 54 Mbit/s, one frame
    /// after the other, whoever sends it.
    pub fn slows(&self, busy: Duration) {
        self.0.lock().busy = Some(busy);
    }

    /// Has each radio move to the channel where the node that its guest exchanges data with is
    /// most, where the guest's process takes that.
    pub fn moves(&self) {
        let mut state = self.0.lock();
        state.moves = true;
        // No radio here has anything else to do.
        state.plan.channels = Channels(Channels::ALL.0 | Channels::SOLO.0);
    }

    /// The same, where the radios' own connection and the Mac's are on one channel, as those of two
    /// computers at one access point.
    pub fn moves_home(&self) {
        self.moves();
        self.on(Networks {
            ours: Some(HOME),
            theirs: HOME,
        });
    }

    /// Tells the guests that start from now on of no session on one channel, which macOS wants for
    /// AirPlay, as the service of a host's own card does where the link can have none.
    pub fn no_sessions(&self) {
        let mut state = self.0.lock();
        state.plan.channels = Channels(state.plan.channels.0 & !Channels::SOLO.0);
    }

    /// The two computers are on these networks from now on. A guest that starts now is told of the
    /// channels that the service of a host there has the link on.
    pub fn on(&self, networks: Networks) {
        let mut state = self.0.lock();
        state.networks = Some(networks);
        let meets = match networks.ours {
            Some(channel) if MET.contains(&channel) => Channels::of(channel),
            _ => Channels::ALL,
        };
        let solo = state.plan.channels.0 & Channels::SOLO.0;
        state.plan.channels = Channels(meets.0 | solo);
        for follow in state.follows.values_mut() {
            follow.own(networks.ours);
        }
        let channel = state.there_on();
        state.places_the_mac(channel);
    }

    /// Serves one stream in the Mac's place until it ends.
    pub fn serve_mac(&self, number: u32, stream: UnixStream) {
        self.0.lock().mac = Some(number);
        self.serve(number, stream);
    }

    /// What passed so far.
    pub fn passed(&self) -> Passed {
        self.0.lock().passed
    }

    /// Serves each stream that connects, a thread each, until the listener fails.
    ///
    /// # Errors
    /// The listener's own, or the host's where it starts no thread.
    pub fn listen(&self, listener: &UnixListener) -> io::Result<()> {
        self.listen_for(listener, false)
    }

    /// The same, where `mac` for the one in the Mac's place.
    ///
    /// # Errors
    /// As [`Self::listen`].
    pub fn listen_for(&self, listener: &UnixListener, mac: bool) -> io::Result<()> {
        // Numbers of two listeners are never the same.
        for number in (u32::from(mac)..).step_by(2) {
            let (stream, _) = listener.accept()?;
            let hub = self.clone();
            #[allow(
                clippy::disallowed_types,
                reason = "a thread of the made-up air's, which calls no driver"
            )]
            std::thread::Builder::new()
                .name("reims-vgpu.awdl-air".into())
                .spawn(move || {
                    if mac {
                        hub.serve_mac(number, stream);
                    } else {
                        hub.serve(number, stream);
                    }
                })?;
        }
        Ok(())
    }

    /// Serves one stream until it ends. No other has its `number`, one that is still ending among
    /// them: whatever has that leaves the air with it.
    pub fn serve(&self, number: u32, mut stream: UnixStream) {
        // Its end, whatever the cause, takes the radio off the air.
        let _ = self.talk(number, &mut stream);
        let mut s = self.0.lock();
        s.air.leave(number);
        s.streams.remove(&number);
        s.addresses.remove(&number);
        s.follows.remove(&number);
        if s.mac == Some(number) {
            s.planned = None;
        }
        s.met.retain(|(a, b), _| *a != number && *b != number);
    }

    fn talk(&self, number: u32, stream: &mut UnixStream) -> io::Result<()> {
        stream.set_write_timeout(Some(UNREAD))?;
        self.0.lock().streams.insert(number, stream.try_clone()?);
        let mut inbox = Inbox::default();
        let mut buffer = [0; 4096];
        loop {
            let len = stream.read(&mut buffer)?;
            if len == 0 {
                return Ok(());
            }
            inbox.take(buffer.get(..len).unwrap_or_default());
            while let Some(message) = inbox.message().map_err(|_| io::ErrorKind::InvalidData)? {
                let order = Order::read(&message).ok_or(io::ErrorKind::InvalidData)?;
                self.0.lock().order(number, order);
            }
        }
    }
}

#[allow(clippy::disallowed_methods, reason = "the made-up air's own time")]
fn now() -> Instant {
    Instant::now()
}

impl State {
    fn time(&self) -> u64 {
        let since = now().saturating_duration_since(self.start);
        u64::try_from(since.as_micros()).unwrap_or(u64::MAX)
    }

    /// What the radio numbered `number` serves on `channel`.
    fn served(&self, number: u32, channel: u8) -> Served {
        let slots = if self.mac == Some(number) {
            Sequence::over(self.mac_on).on(channel)
        } else {
            Slots::ALL
        };
        Served { channel, slots }
    }

    /// Takes a frame that the radio numbered `number` sent or heard into its choice of a channel,
    /// and moves it where that says so. The Mac's place goes along: it is on both.
    fn follow(&mut self, number: u32, bytes: &[u8]) {
        let time = self.time();
        let Some(own) = self.addresses.get(&number).copied() else {
            return;
        };
        let Some(follow) = self.follows.get_mut(&number) else {
            return;
        };
        let address = |at: usize| Some(Address(*bytes.get(at..)?.first_chunk()?));
        if let (Some(to), Some(from)) = (address(4).filter(|a| !a.is_group()), address(10)) {
            follow.met(if from == own { to } else { from }, time);
        }
        match frame::read(bytes).map(|f| f.is) {
            Ok(Is::Action(a)) if a.from != own => {
                let said = element::first(&a.elements, element::SEQUENCE);
                if let Some(said) = said.and_then(|e| Sequence::read(e.value)) {
                    follow.heard(a.from, said, time);
                }
            }
            Ok(Is::Data(d)) => {
                let to = d.packets.first().map(|p| p.0);
                if let Some(with) = if d.from == own { to } else { Some(d.from) } {
                    follow.data(with, time);
                }
            }
            _ => {}
        }
        self.goes(number);
    }

    /// Moves the radio numbered `number` where its choice of a channel says so.
    fn goes(&mut self, number: u32) {
        let time = self.time();
        let Some(follow) = self.follows.get_mut(&number) else {
            return;
        };
        let own = self.networks.and_then(|n| n.ours);
        // As the service of a host's own card, which leaves a connection's channel for none there.
        if own.is_some_and(|own| MET.contains(&own) && own == follow.channel()) {
            return;
        }
        let planned = follow.session().into_iter().flatten().filter(|c| *c != 0);
        let may: Vec<u8> = (own.into_iter().chain(MEETING)).chain(planned).collect();
        let Some(channel) = follow.next(&may, time) else {
            return;
        };
        println!("reims-vgpu-awdl-air: a radio moves to channel {channel}");
        std::thread::sleep(MOVE);
        follow.moved(channel, time);
        if let Some(address) = self.addresses.get(&number).copied() {
            self.air.join(number, channel, address);
            let served = self.served(number, channel);
            self.tell(number, &Report::Moved(served));
        }
        self.takes_the_mac(channel);
    }

    /// Has the Mac's place on `channel`, where another's radio is from now on, and tells its
    /// guest's process.
    fn takes_the_mac(&mut self, channel: u8) {
        self.there.serve(channel);
        self.mac_on = self.plan_of_the_mac(channel);
        let mac = self.mac.and_then(|n| Some((n, *self.addresses.get(&n)?)));
        if let Some((mac, address)) = mac {
            self.air.join(mac, channel, address);
            let served = self.served(mac, channel);
            self.tell(mac, &Report::Moved(served));
        }
    }

    /// The channel the radios that move are on.
    fn there_on(&self) -> u8 {
        let mut all = self.follows.values();
        all.next().map_or(self.channel, Follow::channel)
    }

    /// The Mac's channels while the others' radios are on `channel`.
    fn plan_of_the_mac(&self, channel: u8) -> [u8; 16] {
        if let Some(planned) = self.planned {
            return planned;
        }
        match self.networks {
            None => MAC,
            Some(n) if n.ours == Some(n.theirs) && n.theirs == channel => n.at_home(),
            Some(n) => n.away(),
        }
    }

    /// Has the Mac's place on the channels it has now, and tells its guest's process of others.
    fn places_the_mac(&mut self, channel: u8) {
        let plan = self.plan_of_the_mac(channel);
        if plan == self.mac_on {
            return;
        }
        self.mac_on = plan;
        if let Some(mac) = self.mac.filter(|n| self.addresses.contains_key(n)) {
            let served = self.served(mac, channel);
            self.tell(mac, &Report::Moved(served));
        }
    }

    /// The guest of the radio numbered `number` plans to be on `channels`: the Mac's place is there, and
    /// another's radio may go there.
    fn plans(&mut self, number: u32, channels: [u8; 16]) {
        if self.mac == Some(number) {
            self.planned = Some(channels);
            let channel = self.there_on();
            self.places_the_mac(channel);
        } else if let Some(follow) = self.follows.get_mut(&number) {
            follow.plans(Sequence::over(channels));
            self.goes(number);
        }
    }

    /// The radio numbered `to` hears a frame of the one numbered `from`. Where one of them stays on
    /// its channel and the other moves, what to say of it, as the two meet for the first time or
    /// after a while: a device that is on channel 6 alone finds a radio only while that is there.
    fn meets(&mut self, from: u32, to: u32) -> Option<String> {
        const WHILE: u64 = 2_000_000;
        let moves = |n: u32| self.follows.contains_key(&n);
        if !self.moves || moves(from) == moves(to) || [from, to].map(Some).contains(&self.mac) {
            return None;
        }
        let (stays, what) = if moves(from) {
            (to, "hears one that moves")
        } else {
            (from, "is heard by one that moves")
        };
        let time = self.time();
        let last = self.met.insert((from, to), time);
        let since = |at: u64| time.saturating_sub(at);
        last.is_none_or(|at| since(at) >= WHILE).then(|| {
            let after = since(self.came.get(&stays).copied().unwrap_or(time)) / 100_000;
            let (s, tenths) = (after / 10, after % 10);
            format!("a radio that stays {what}, {s}.{tenths} s after it came")
        })
    }

    /// Tells one guest's process, and lets go of one that doesn't read: its stream's own thread
    /// then ends.
    fn tell(&mut self, number: u32, report: &Report) {
        if let Some(stream) = self.streams.get_mut(&number)
            && stream.write_all(&report.bytes()).is_err()
        {
            let _ = stream.shutdown(std::net::Shutdown::Both);
            self.streams.remove(&number);
        }
    }

    fn order(&mut self, number: u32, order: Order) {
        match order {
            Order::Can => {
                let says = "This is the made-up air, which every computer can have.";
                self.tell(number, &Report::Can(true, says.into()));
            }
            Order::Which => {
                let mut plan = self.plan;
                if self.mac == Some(number) {
                    // A Mac's own card does all that macOS plans.
                    plan.channels = Channels(Channels::ALL.0 | Channels::SOLO.0);
                }
                self.tell(number, &Report::May(plan));
            }
            // A guest that doesn't plan for the channel would meet no one there.
            Order::Join(_, channels) if !channels.has(self.channel) => {
                self.tell(number, &Report::Busy);
            }
            Order::Join(address, channels) => {
                let mac = self.mac == Some(number);
                // The Mac's place is where the others' radios are, whichever comes first.
                let channel = if mac { self.there_on() } else { self.channel };
                if address.is_one_node() && self.air.join(number, channel, address) {
                    self.addresses.insert(number, address);
                    self.came.insert(number, self.time());
                    if self.moves && channels.moves() && !mac {
                        let mut follow = Follow::new(self.channel);
                        follow.is(address);
                        follow.own(self.networks.and_then(|n| n.ours));
                        self.follows.insert(number, follow);
                    }
                    let served = self.served(number, channel);
                    self.tell(number, &Report::Joined(served));
                    // One that comes back begins where every radio does, wherever it was before.
                    let its = self.mac.and_then(|n| self.air.channel(n));
                    if !mac && its.is_some_and(|its| its != channel) {
                        self.takes_the_mac(channel);
                    }
                } else {
                    self.tell(number, &Report::Refused);
                }
            }
            Order::Plans(channels) => self.plans(number, channels),
            Order::Send {
                number: frame,
                one,
                bytes,
            } => {
                let own = self.addresses.get(&number);
                let ours = own.is_some_and(|a| is_from(&bytes, *a));
                let to = bytes
                    .get(4..10)
                    .and_then(|a| a.try_into().ok())
                    .map(Address);
                let bytes = if self.mac == Some(number) {
                    let bytes = whole(bytes, self.mac_on);
                    if let Ok(Is::Action(a)) = frame::read(&bytes).map(|f| f.is) {
                        let now = self.time();
                        self.there.action(a.from, &a.elements, 0, now);
                    }
                    bytes
                } else {
                    bytes
                };
                if let Some(busy) = self.busy {
                    let bits = u64::try_from(bytes.len()).unwrap_or(0).saturating_mul(8);
                    std::thread::sleep(busy.saturating_add(Duration::from_micros(bits / 54)));
                }
                let follows = self.follows.contains_key(&number).then(|| bytes.clone());
                let mut sends = vec![Send {
                    number: frame,
                    one: to.filter(|_| one),
                    bytes,
                }];
                if self.copies {
                    let others = self.addresses.iter().filter(|(n, _)| **n != number);
                    let copies = others.filter_map(|(_, a)| {
                        Some(Send {
                            number: frame,
                            one: Some(*a),
                            bytes: copy_for(&sends.first()?.bytes, *a)?,
                        })
                    });
                    let copies: Vec<_> = copies.collect();
                    if !copies.is_empty() {
                        sends = copies;
                    }
                }
                let its = self.mac.and_then(|n| self.addresses.get(&n).copied());
                let away = its.filter(|its| self.there.here(*its, self.time()).is_none());
                let mut heard = false;
                for send in &sends {
                    let went = ours && self.air.send(number, send, 0);
                    heard |= went && (send.one.is_none() || send.one != away);
                }
                self.passed.sent = self.passed.sent.saturating_add(1);
                if !heard {
                    self.passed.unheard = self.passed.unheard.saturating_add(1);
                }
                let others: Vec<u32> = self.addresses.keys().copied().collect();
                let mut came = Vec::new();
                for other in others {
                    while let Some((_, bytes)) = self.air.hear(other, 0) {
                        if away.is_some() && self.mac == Some(other) {
                            continue;
                        }
                        if let Some(says) = self.meets(number, other) {
                            println!("reims-vgpu-awdl-air: {says}");
                        }
                        if self.follows.contains_key(&other) {
                            came.push((other, bytes.clone()));
                        }
                        let heard = Report::Heard {
                            ago: 0,
                            exact: true,
                            signal: Some(SIGNAL),
                            bytes,
                        };
                        self.tell(other, &heard);
                    }
                }
                let sent = Report::Sent {
                    number: frame,
                    heard,
                };
                self.tell(number, &sent);
                came.extend(follows.map(|bytes| (number, bytes)));
                for (of, bytes) in came {
                    self.follow(of, &bytes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::write_data;

    const SERVED: Served = Served {
        channel: 44,
        slots: Slots::ALL,
    };

    /// A guest's process on the hub.
    struct Guest {
        stream: UnixStream,
        inbox: Inbox,
    }

    impl Guest {
        fn new(hub: &Hub, number: u32) -> Guest {
            Guest::served(hub, move |hub, stream| hub.serve(number, stream))
        }

        fn in_the_macs_place(hub: &Hub, number: u32) -> Guest {
            Guest::served(hub, move |hub, stream| hub.serve_mac(number, stream))
        }

        fn served(
            hub: &Hub,
            serve: impl FnOnce(&Hub, UnixStream) + std::marker::Send + 'static,
        ) -> Guest {
            let (ours, its) = UnixStream::pair().unwrap();
            ours.set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let hub = hub.clone();
            #[allow(
                clippy::disallowed_types,
                reason = "a test's thread, which calls no driver"
            )]
            std::thread::Builder::new()
                .spawn(move || serve(&hub, its))
                .unwrap();
            Guest {
                stream: ours,
                inbox: Inbox::default(),
            }
        }

        fn say(&mut self, order: &Order) {
            self.stream.write_all(&order.bytes()).unwrap();
        }

        fn hear(&mut self) -> Option<Report> {
            loop {
                if let Some(m) = self.inbox.message().unwrap() {
                    return Report::read(&m);
                }
                let mut b = [0; 512];
                match self.stream.read(&mut b).unwrap() {
                    0 => return None,
                    n => self.inbox.take(&b[..n]),
                }
            }
        }
    }

    fn node(n: u8) -> Address {
        Address([2, 0, 0, 0, 0, n])
    }

    #[test]
    fn a_frame_goes_from_one_process_to_the_other() {
        let hub = Hub::new(44, 0);
        let (mut a, mut b) = (Guest::new(&hub, 1), Guest::new(&hub, 2));
        a.say(&Order::Join(node(1), Channels::ALL));
        assert_eq!(a.hear(), Some(Report::Joined(SERVED)));
        b.say(&Order::Join(node(1), Channels::ALL));
        assert_eq!(b.hear(), Some(Report::Refused), "the address is taken");
        b.say(&Order::Join(node(2), Channels::ALL));
        assert_eq!(b.hear(), Some(Report::Joined(SERVED)));
        let bytes = write_data(node(2), node(1), 0, &[0x60; 40]);
        let send = |number, bytes: &[u8]| Order::Send {
            number,
            one: true,
            bytes: bytes.to_vec(),
        };
        a.say(&send(5, &bytes));
        let heard = Report::Heard {
            ago: 0,
            exact: true,
            signal: Some(SIGNAL),
            bytes: bytes.clone(),
        };
        assert_eq!(b.hear(), Some(heard));
        let sent = |number, heard| Some(Report::Sent { number, heard });
        assert_eq!(a.hear(), sent(5, true));
        // From an address that isn't its own.
        b.say(&send(6, &bytes));
        assert_eq!(b.hear(), sent(6, false));
        assert_eq!(
            hub.passed(),
            Passed {
                sent: 2,
                unheard: 1
            }
        );
    }

    #[test]
    fn a_radio_goes_where_the_mac_is_most_and_its_guest_is_told() {
        let hub = Hub::new(6, 0);
        hub.moves();
        assert!(hub.0.lock().plan.channels.solo());
        meets(&hub, 149, Sequence::over(MAC).on(149));
    }

    #[test]
    fn a_radio_goes_to_the_channel_of_the_access_point_both_use() {
        let hub = Hub::new(6, 0);
        hub.moves_home();
        assert!(hub.0.lock().plan.channels.solo());
        hub.no_sessions();
        assert_eq!(hub.0.lock().plan.channels, Channels::ALL);
        meets(&hub, HOME, Slots(!(1 << 8)));
    }

    #[test]
    fn a_radio_stays_on_a_meeting_channel_that_its_own_connection_is_on() {
        // A session, in which no frame comes on channel 6, moves a radio at once where it may go.
        let plan = std::array::from_fn(|slot| if slot % 4 == 0 { 149 } else { 157 });
        for (ours, goes) in [
            (Some(6), false),
            (Some(36), true),
            (Some(44), true),
            (None, true),
        ] {
            let hub = Hub::new(6, 0);
            hub.moves();
            hub.on(Networks { ours, theirs: 157 });
            let mut one = Guest::new(&hub, 2);
            one.say(&Order::Join(node(1), Channels::ALL.and_moves()));
            assert!(matches!(one.hear(), Some(Report::Joined(_))));
            one.say(&Order::Plans(plan));
            one.say(&Order::Which);
            let there = Served {
                channel: 157,
                slots: Slots::ALL,
            };
            match one.hear() {
                Some(Report::Moved(served)) if goes => assert_eq!(served, there),
                Some(Report::May(_)) if !goes => {}
                other => panic!("beside {ours:?}: {other:?}"),
            }
        }
    }

    #[test]
    fn a_session_is_where_both_guests_plan_it() {
        // On one network, and where the radio's computer is on none.
        for (ours, theirs) in [(Some(157), 157), (None, 36)] {
            let hub = Hub::new(6, 0);
            hub.moves_home();
            hub.on(Networks { ours, theirs });
            hub.no_sessions();
            let mut one = Guest::new(&hub, 2);
            let mut mac = Guest::in_the_macs_place(&hub, 1);
            for (n, guest) in [(1, &mut one), (2, &mut mac)] {
                guest.say(&Order::Which);
                // The other is a Mac, which has them whatever the radios here can do.
                let solo = |p: Plan| p.channels.solo() == (n == 2);
                assert!(matches!(guest.hear(), Some(Report::May(p)) if solo(p)));
                guest.say(&Order::Join(node(n), Channels::ALL.and_moves()));
                assert!(matches!(guest.hear(), Some(Report::Joined(_))));
            }
            let half = [theirs, theirs, 149, 149, theirs, theirs, theirs, theirs];
            let plan = std::array::from_fn(|slot| half[slot % 8]);
            // The Mac's place leaves channel 6 first: nothing it says is heard there.
            mac.say(&Order::Plans(plan));
            let served = |channel, slots| Some(Report::Moved(Served { channel, slots }));
            assert_eq!(mac.hear(), served(6, Slots::default()));
            one.say(&Order::Plans(plan));
            assert_eq!(one.hear(), served(theirs, Slots::ALL));
            assert_eq!(mac.hear(), served(theirs, Slots(0xf3f3)));
            // And as it ends both are back.
            let idle = std::array::from_fn(|slot| if slot % 8 == 0 { 6 } else { 0 });
            one.say(&Order::Plans(idle));
            assert_eq!(one.hear(), served(6, Slots::ALL));
            assert_eq!(mac.hear(), served(6, Slots::default()));
            mac.say(&Order::Plans(idle));
            assert_eq!(mac.hear(), served(6, Slots(0x0101)));
        }
    }

    #[test]
    fn a_host_that_goes_to_another_network_takes_the_choice_of_a_channel_along() {
        let hub = Hub::new(6, 0);
        hub.moves_home();
        let mut one = Guest::new(&hub, 2);
        one.say(&Order::Join(node(1), Channels::ALL.and_moves()));
        assert!(matches!(one.hear(), Some(Report::Joined(_))));
        let own = |hub: &Hub| {
            hub.0
                .lock()
                .follows
                .values()
                .map(Follow::is_own)
                .collect::<Vec<_>>()
        };
        assert_eq!(own(&hub), [Some(157)]);
        hub.on(Networks {
            ours: Some(36),
            theirs: 157,
        });
        assert_eq!(own(&hub), [Some(36)]);
    }

    /// Two guests of `hub`, one in the Mac's place, exchange data until the other's radio goes to
    /// `channel`, where the Mac is in `slots` then. Both, the one in the Mac's place second.
    fn meets(hub: &Hub, channel: u8, slots: Slots) -> (Guest, Guest) {
        let its_own = hub.0.lock().networks.map_or(HOME, |n| n.theirs);
        let mut one = Guest::new(hub, 2);
        let mut two = Guest::in_the_macs_place(hub, 1);
        let part = |channel| Served {
            channel,
            slots: Sequence::over(MAC).on(channel),
        };
        // Asked first, so that its stream has the Mac's place.
        two.say(&Order::Which);
        assert!(matches!(two.hear(), Some(Report::May(_))));
        two.say(&Order::Join(node(2), Channels::ALL.and_moves()));
        assert_eq!(two.hear(), Some(Report::Joined(part(6))));
        one.say(&Order::Join(node(1), Channels::ALL.and_moves()));
        let there = |channel| Served {
            channel,
            slots: Slots::ALL,
        };
        assert_eq!(one.hear(), Some(Report::Joined(there(6))));
        let served = part(6);
        let t = crate::template::Template::whole(frame::PERIODIC, &[], served).unwrap();
        let alone = crate::election::Standing::alone(node(2));
        let says = t.at(0, &crate::clock::Clock::new(0), &alone);
        let says = frame::write_action(Address::ALL, node(2), &says);
        let data = write_data(node(1), node(2), 0, &[0x60; 40]);
        let mut said = false;
        let moved = (0..200).find_map(|number| {
            let action = number % 10 == 0;
            two.say(&Order::Send {
                number,
                one: !action,
                bytes: if action { says.clone() } else { data.clone() },
            });
            std::thread::sleep(Duration::from_millis(10));
            match one.hear() {
                Some(Report::Moved(served)) => Some(served),
                Some(Report::Heard { bytes, .. }) => {
                    if let Ok(Is::Action(a)) = frame::read(&bytes).map(|f| f.is) {
                        let e = element::first(&a.elements, element::SEQUENCE).unwrap();
                        let s = Sequence::read(e.value).unwrap();
                        said |= [6, 149, its_own].map(|c| s.on(c).count()) == [5, 7, 4];
                    }
                    None
                }
                other => panic!("{other:?}"),
            }
        });
        assert_eq!((moved, said), (Some(there(channel)), true));
        let its = std::iter::from_fn(|| two.hear()).find_map(|r| match r {
            Report::Moved(served) if served.channel == channel => Some(served),
            _ => None,
        });
        assert_eq!(its, Some(Served { channel, slots }));
        (one, two)
    }

    #[test]
    fn a_guest_that_begins_anew_hears_the_mac_wherever_the_radios_were() {
        let hub = Hub::new(6, 0);
        hub.moves();
        let slots = |channel| Sequence::over(MAC).on(channel);
        let (one, mut two) = meets(&hub, 149, slots(149));
        drop(one);
        // On channel 6 again, by a stream of its own, while the Mac's place is on 149. Its address
        // goes last: a frame for the guest that went lets go of its stream before that.
        while hub.0.lock().addresses.len() > 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut again = Guest::new(&hub, 4);
        again.say(&Order::Join(node(1), Channels::ALL.and_moves()));
        let served = |channel, slots| Served { channel, slots };
        let joined = |s| Some(Report::Joined(s));
        assert_eq!(again.hear(), joined(served(6, Slots::ALL)));
        let hears = |two: &mut Guest, again: &mut Guest| {
            let bytes = write_data(node(1), node(2), 0, &[0x60; 40]);
            two.say(&Order::Send {
                number: 900,
                one: true,
                bytes: bytes.clone(),
            });
            let sent = std::iter::from_fn(|| two.hear()).find_map(|r| match r {
                Report::Sent { number: 900, heard } => Some(heard),
                _ => None,
            });
            assert_eq!(sent, Some(true));
            assert!(matches!(again.hear(), Some(Report::Heard { bytes: b, .. }) if b == bytes));
        };
        hears(&mut two, &mut again);
        // And a Mac that begins anew is where the other is by then.
        hub.0.lock().follows.get_mut(&4).unwrap().moved(149, 0);
        hub.0.lock().air.join(4, 149, node(1));
        drop(two);
        while hub.0.lock().addresses.len() > 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut two = Guest::in_the_macs_place(&hub, 3);
        two.say(&Order::Which);
        assert!(matches!(two.hear(), Some(Report::May(_))));
        two.say(&Order::Join(node(2), Channels::ALL.and_moves()));
        assert_eq!(two.hear(), joined(served(149, slots(149))));
        hears(&mut two, &mut again);
    }

    #[test]
    fn a_radio_that_stays_and_one_that_moves_are_seen_to_meet() {
        let hub = Hub::new(6, 0);
        hub.moves();
        let mut s = hub.0.lock();
        s.follows.insert(1, Follow::new(6));
        s.mac = Some(3);
        assert_eq!(
            (s.meets(1, 3), s.meets(3, 2), s.meets(2, 4)),
            (None, None, None)
        );
        let says = |what: &str| {
            Some(format!(
                "a radio that stays {what} one that moves, 0.0 s after it came"
            ))
        };
        assert_eq!(s.meets(1, 2), says("hears"));
        assert_eq!(s.meets(2, 1), says("is heard by"));
        assert_eq!((s.meets(1, 2), s.meets(2, 1)), (None, None));
        s.start = s.start.checked_sub(Duration::from_secs(3)).unwrap();
        assert!(s.meets(1, 2).is_some_and(|says| says.contains("hears")));
    }

    #[test]
    fn data_for_a_group_goes_to_each_guest_by_its_own_address() {
        let hub = Hub::new(44, 0);
        hub.copies();
        let mut all: Vec<_> = (1..=3).map(|n| Guest::new(&hub, n)).collect();
        for (guest, n) in all.iter_mut().zip(1..) {
            guest.say(&Order::Join(node(n), Channels::ALL));
            assert_eq!(guest.hear(), Some(Report::Joined(SERVED)));
        }
        let group = Address([0x33, 0x33, 0, 0, 0, 0xfb]);
        let to = |to| write_data(to, node(1), 0, &[0x60; 40]);
        all[0].say(&Order::Send {
            number: 7,
            one: false,
            bytes: to(group),
        });
        let sent = Report::Sent {
            number: 7,
            heard: true,
        };
        assert_eq!(all[0].hear(), Some(sent));
        for (guest, n) in all.iter_mut().zip(1..).skip(1) {
            // Each hears the others' too, as a radio would, and leaves them.
            let copy = to(node(n));
            let mut heard = (0..2).filter_map(|_| guest.hear());
            assert!(heard.any(|r| matches!(r, Report::Heard { bytes, .. } if bytes == copy)));
        }
    }

    #[test]
    fn a_guest_is_told_the_radio_s_channel_and_is_on_none_it_does_not_know() {
        for channel in [6, 44, 149] {
            let mut a = Guest::new(&Hub::new(channel, 0), 1);
            a.say(&Order::Which);
            let told = Plan {
                channels: Channels::of(channel),
                ..Plan::default()
            };
            assert_eq!(a.hear(), Some(Report::May(told)));
        }
        let hub = Hub::new(6, 0);
        hub.hears_more();
        let mut a = Guest::new(&hub, 1);
        a.say(&Order::Which);
        let Some(Report::May(Plan { ht, vht, .. })) = a.hear() else {
            panic!("no plan");
        };
        assert_eq!((ht[3], ht[4], vht), (0xff, 0xff, [0; 12]));
        let hub = Hub::new(44, 0);
        let mut a = Guest::new(&hub, 1);
        a.say(&Order::Join(node(1), Channels::C149));
        assert_eq!(a.hear(), Some(Report::Busy));
        a.say(&Order::Join(node(1), Channels::C44));
        assert_eq!(a.hear(), Some(Report::Joined(SERVED)));
    }

    #[test]
    fn a_process_that_ends_or_says_nonsense_leaves_the_air() {
        let hub = Hub::new(44, 0);
        let mut a = Guest::new(&hub, 1);
        a.say(&Order::Join(node(1), Channels::ALL));
        a.hear();
        a.stream.write_all(&[0; 4]).unwrap();
        assert_eq!(a.hear(), None);
        let mut b = Guest::new(&hub, 2);
        b.say(&Order::Join(node(1), Channels::ALL));
        assert_eq!(
            b.hear(),
            Some(Report::Joined(SERVED)),
            "its address is free"
        );
    }
}
