//! The host side of the reims-wlan device: the Wi-Fi station the guest's own kext gives macOS.
//!
//! Nothing of 802.11 runs in the guest or here. The host's radio scans, joins and holds the
//! connection ([`Radio`]); the guest sees it as its own Wi-Fi, and the guest's requests are
//! carried out on it. The frames go by another way, QEMU's network backend.
//!
//! - [`wire`]: the device's wire format, shared with the kext and QEMU;
//! - `records`: the requests read and the events written, on that format;
//! - `elements`: the 802.11 information elements of a network, which macOS reads a network's
//!   security and speed from, made from what a host's radio says of it;
//! - [`made_up`]: a radio with networks a harness names, for the tests and the proof boots;
//! - `network_manager`: the host's own, on a Linux host whose NetworkManager manages it;
//! - `native_wifi`: the host's own, on a Windows host.
//!
//! [`Station`] holds what the two sides agree on. The host's connection is the truth: the guest
//! is told of it as its Wi-Fi comes on, and of each change, whoever caused it. The guest turning
//! its Wi-Fi off leaves the host's connection alone. A join can replace a connection only if
//! the guest made it. macOS's automatic joins look just like a person's choice and can arrive
//! long after the host joined its network.
//!
//! **A leave.** macOS leaves a network as a person picks "Disconnect", and may as it sleeps, shuts
//! down or changes networks. So:
//! - one of a connection the host made only takes it out of the guest's sight, until the guest's
//!   Wi-Fi comes on, the guest joins that network or the host's connection changes;
//! - one of a network the guest joined ends the connection 2 s later (`HOLD`): Wi-Fi off, a join
//!   or the device's stop within that time says that the leave was not meant for the host. The
//!   hold ends as the host takes events, which it does only while the VM runs, and starts again
//!   where the VM was paused as it was due;
//! - one while a join runs gives up that join alone;
//! - one just after a join was refused (`CLEARS`) is macOS clearing up after that join: the guest
//!   is told of the host's network again, and nothing ends.
//!
//! **A move.** As the host goes from one access point of its network to another, the guest is told
//! of a link on the new one, with no end before it. A kext may end the link all the same, and as
//! any link of its ends, also where the host lost its network and is back on it, macOS at once
//! joins any network it knows. That would take the host along, so joins of other networks are
//! refused then for a short time (`MOVES`) even on a connection the guest made.
//!
//! **An answer for each.** A radio that hangs, in a call or in the host's service, tells nothing,
//! not even that its own time is up. So a scan (`SCAN_WITHIN`) and a join (`JOIN_WITHIN`) that it
//! leaves unanswered fail here, by a clock of the station's own, and the radio is told that they
//! are over.
//!
//! macOS waits for a join no longer than about 10 s, and a host may need more, by a slow radio.
//! The radio then says that it goes on ([`Report::JoinLate`]): the guest hears of a failure, and of
//! the connection once it is up. Whatever ends a join ends this one too: a leave, Wi-Fi off, the
//! device's stop, or a join of something else.
//!
//! A connection is the guest's where its network is the one the guest joined last: also where it
//! was made again after a join of another network failed.
//!
//! Names, addresses and keys never go to a log: none of these types can be printed.

mod elements;
#[cfg(any(target_os = "linux", windows, test))]
mod host;
pub mod made_up;
#[cfg(any(windows, test))]
pub mod native_wifi;
#[cfg(target_os = "linux")]
pub mod network_manager;
mod records;
#[cfg(test)]
mod tests;
pub mod wire;

use std::collections::VecDeque;
use std::io;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use records::Request;

/// A band of the radio spectrum.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Band {
    /// 2.4 GHz.
    Two,
    /// 5 GHz.
    Five,
    /// 6 GHz.
    Six,
}

/// How a network admits a station.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Security {
    /// Anyone.
    Open,
    /// WPA2 with a shared key.
    Wpa2,
    /// WPA3 with a password.
    Wpa3,
    /// Either of the two.
    Wpa2Wpa3,
}

/// The newest 802.11 generation a link or a network speaks.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Generation {
    /// a, b or g.
    Legacy,
    /// n (Wi-Fi 4).
    N,
    /// ac (Wi-Fi 5).
    Ac,
    /// ax (Wi-Fi 6).
    Ax,
    /// be (Wi-Fi 7).
    Be,
}

/// A network's name: at most 32 bytes of any value.
#[derive(Clone, PartialEq, Eq)]
pub struct Name(Vec<u8>);

impl Name {
    /// The name `bytes` are, where they are no more than a name holds.
    pub fn new(bytes: &[u8]) -> Option<Name> {
        (bytes.len() <= wire::RWL_SSID_MAX).then(|| Name(bytes.to_vec()))
    }

    /// Its bytes; none for a network that hides its name.
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// A network, as the host's radio hears it.
#[derive(Clone, PartialEq, Eq)]
pub struct Network {
    /// Its name.
    pub name: Name,
    /// The access point's address.
    pub bssid: [u8; 6],
    /// The band it is on.
    pub band: Band,
    /// Its primary channel.
    pub channel: u8,
    /// The channel number at the middle of its whole width.
    pub center: u8,
    /// Its width in MHz.
    pub width: u16,
    /// Its signal in dBm.
    pub signal: i16,
    /// The noise in dBm, 0 where the host does not say: the guest is then told a usual one.
    pub noise: i16,
    /// The time between its beacons, in units of 1024 µs.
    pub beacon_interval: u16,
    /// How it admits a station.
    pub security: Security,
    /// The newest generation it speaks.
    pub generation: Generation,
}

impl Network {
    /// Whether both are the same access point of the same network.
    fn is(&self, other: &Network) -> bool {
        self.bssid == other.bssid && self.name == other.name
    }
}

/// How a link does.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Quality {
    /// The rate of the last frames sent, in kbit/s.
    pub transmit_kbps: u32,
    /// The rate of the last frames received, in kbit/s.
    pub receive_kbps: u32,
    /// The signal in dBm.
    pub signal: i16,
    /// The noise in dBm, 0 where the host does not say: the guest is then told a usual one.
    pub noise: i16,
    /// The width in MHz.
    pub width: u16,
    /// The generation of its rate.
    pub generation: Generation,
    /// The modulation and coding index, of one stream.
    pub mcs: u8,
    /// The spatial streams.
    pub streams: u8,
    /// Whether the guard interval is the short one.
    pub short_guard: bool,
}

/// The host's connection.
#[derive(Clone, PartialEq, Eq)]
pub struct Connection {
    /// The network.
    pub network: Network,
    /// How the link does.
    pub quality: Quality,
}

/// A key's bytes, cleared as they are dropped.
pub struct Secret(Vec<u8>);

impl Secret {
    /// A copy of `bytes`.
    pub fn new(bytes: &[u8]) -> Secret {
        Secret(bytes.to_vec())
    }

    /// The bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        for byte in &mut self.0 {
            // SAFETY: `byte` is a live, exclusive reference; the write is volatile so that it is
            // made though nothing reads the memory again.
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
    }
}

/// What a join proves itself with.
pub enum Key {
    /// Nothing: an open network.
    None,
    /// WPA2's pairwise master key, 32 bytes, made of the password and the network's name.
    Pmk(Secret),
    /// The password itself.
    Password(Secret),
}

/// A network the guest asks to join.
pub struct Join {
    /// Its name.
    pub name: Name,
    /// The access point to join through, or None for any.
    pub bssid: Option<[u8; 6]>,
    /// The kind of security macOS saw it has.
    pub security: Security,
    /// The key.
    pub key: Key,
}

#[cfg(target_os = "linux")]
impl Join {
    /// Whether both ask for the same network with the same key.
    fn is(&self, other: &Join) -> bool {
        let key = match (&self.key, &other.key) {
            (Key::None, Key::None) => true,
            (Key::Pmk(key), Key::Pmk(other)) | (Key::Password(key), Key::Password(other)) => {
                key.bytes() == other.bytes()
            }
            _ => false,
        };
        key && self.name == other.name && self.security == other.security
    }
}

/// Why a join failed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum JoinFailure {
    /// No reason the others name.
    Other,
    /// The network refused the key.
    Key,
    /// No such network answers.
    NotFound,
    /// The network did not answer in time.
    Timeout,
    /// The host does not offer this kind of security.
    Security,
}

/// The host's Wi-Fi radio, or a stand-in for it.
///
/// Each call is made under the station's lock and returns at once; what comes of it is reported
/// ([`Reports`]) from another thread, never from inside the call. A radio reports a connection
/// whenever it changes, and at its own start where there is one.
pub trait Radio: Send {
    /// Looks for networks, of one name where it is given; answered by one [`Report::Networks`]
    /// or [`Report::ScanFailed`]. A scan that runs already is taken over.
    fn scan(&mut self, name: Option<&Name>);

    /// Ends the scan that runs; nothing is reported for it.
    fn stop_scan(&mut self);

    /// Joins a network in place of the connection there is; answered by [`Report::Connection`]
    /// or [`Report::JoinFailed`], after a [`Report::JoinLate`] too. A join that runs already is
    /// given up, but one that is late and the same as this one goes on as this one.
    fn join(&mut self, join: Join);

    /// Gives up the join that runs, where one does; nothing is reported for it. A connection from
    /// before it stays, or is made again where the join has ended it.
    fn give_up_join(&mut self);

    /// Ends the connection as the host's user does by hand, and any join that runs; answered by
    /// [`Report::Connection`] with None where there was a connection. The host stays off every
    /// network until somebody joins one.
    fn leave(&mut self);
}

/// What a radio says.
pub enum Report {
    /// The networks a scan found.
    Networks(Vec<Network>),
    /// A scan the host could not run.
    ScanFailed,
    /// The join failed.
    JoinFailed(JoinFailure),
    /// The join takes longer than macOS waits, and goes on.
    JoinLate,
    /// The host's connection from now on.
    Connection(Option<Connection>),
    /// The host's user has ended the connection, or put the host on another in its place. Told
    /// after the connection's own end, or after the other one where that came without an end; and
    /// not where the guest asked for the end or the network was lost.
    Left,
    /// How the connection's link does: at least every 5 s while there is one, since macOS gives
    /// up a link it hears nothing of for 60 s.
    Quality(Quality),
}

/// Where a radio's reports go, from any thread of its own.
pub type Reports = Arc<dyn Fn(Report) + Send + Sync>;

/// The most events kept for a guest that does not take them. Past it the ones that only repeat or
/// refine something are dropped, and the guest's requests, which cause the rest, are not taken.
const EVENTS_MAX: usize = 1024;

/// How long the end of a network the guest joined waits for what shows that it was not meant.
const HOLD: Duration = Duration::from_secs(2);
/// Where the host takes events this much later than it was woken, the VM was paused.
const LATE: Duration = Duration::from_millis(500);
/// macOS leaves a network by itself where it hears no [`Report::Quality`] for 60 s, as in a VM
/// that was paused. So a guest that has taken no event for this long is taken for paused.
const SILENT: Duration = Duration::from_secs(30);
/// Once the host is on a network its user chose, no join of another one is carried out for this
/// long, and for as long again after each that is refused ([`Choice::On`]). macOS asks in rounds
/// until it is on a network, up to 12 s from one to the next, and then no more.
const SETTLES: Duration = Duration::from_secs(30);
/// The same where the host only moved to another access point of its network, or is back on the
/// one it lost: the guest is told of the link at once, and macOS asks only until it has it. Its
/// first join came 0.4 s after the link's end (**measured**, macOS 26.7.2), and a person's choice
/// of another network is to wait no longer than that takes.
const MOVES: Duration = Duration::from_secs(5);
/// For this long after a join of the guest's is refused, its next leaves are macOS's own: it clears
/// up after the join, and leaves the host's network that it was just told of again. The leave came
/// 0.2 s after the join on macOS 26.7.2 and at most 1.05 s after it on 15.8.2 (**measured**). A
/// person who disconnects that soon after a refusal has to do it again.
const CLEARS: Duration = Duration::from_secs(5);
/// For this long after it takes events again, a leave of its ends no connection of the host's.
const AWAKE: Duration = Duration::from_secs(10);

/// A join the radio has not answered fails after this long, a second after the radio's own limit.
/// macOS gives a join up 10.2 s after it asked (**measured**, on 26.7.2 alone), and is to have the
/// answer before.
const JOIN_WITHIN: Duration = Duration::from_secs(9);
/// And a scan, which a radio ends within 20 s and the guest's kext waits 25 s for.
const SCAN_WITHIN: Duration = Duration::from_secs(22);

/// The guest's join the radio works on.
struct Joining {
    id: u32,
    name: Name,
    due: Instant,
}

/// The scan the radio works on.
struct Scanning {
    id: u32,
    name: Option<Name>,
    due: Instant,
}

/// Where the host's Wi-Fi was put by its user, or went by itself on the network it was on, which
/// no join of the guest is to undo.
///
/// macOS by itself joins any network it knows as its link ends, from 0.4 s after the end, and a
/// person's choice in the guest looks the same.
enum Choice {
    /// They took the host off its network, and it is on none: they have only disconnected, or
    /// their new network does not come up. macOS asks 8 times in the first 13 s and then goes on,
    /// so this lasts: until the host is on a network again, or the guest's Wi-Fi comes on, which a
    /// person can turn off and on.
    Off,
    /// The host is on a network, and until then macOS may still ask for another. A join that is
    /// refused makes that last as long as `lasts` again.
    On { until: Instant, lasts: Duration },
}

/// A place in a band.
#[derive(Clone, Copy)]
struct Place {
    channel: u8,
    center: u8,
    width: u16,
}

struct State {
    radio: Box<dyn Radio>,
    events: VecDeque<Vec<u8>>,
    /// The guest's Wi-Fi is on.
    powered: bool,
    /// The guest's kext tells macOS of 6 GHz networks.
    six: bool,
    /// The guest knows of the connection.
    told: bool,
    /// The guest left the connection, and is not told of it.
    hidden: bool,
    /// The guest has made a request, which the log has said.
    heard: bool,
    /// The log has said that a request was malformed.
    malformed: bool,
    scanning: Option<Scanning>,
    joining: Option<Joining>,
    /// The guest was told that its join of this network failed, and the radio goes on with it.
    late: Option<Name>,
    /// The host's connection. The guest is told of its network as [`State::shown`] has it.
    connection: Option<Connection>,
    /// Where on 5 GHz a guest without 6 GHz is told that connection is, where it is on 6 GHz.
    stands_in: Option<Place>,
    /// The 5 GHz networks of the last scan, on the channels the guest's kext offers macOS.
    fives: Vec<Network>,
    /// The network the guest joined last, until the host is on another by itself.
    guests: Option<Name>,
    choice: Option<Choice>,
    /// When a join of the guest was last refused for `choice`.
    refused: Option<Instant>,
    /// The network whose connection ended with no join of the guest's under way.
    lost: Option<Name>,
    /// When the connection the guest left ends.
    hold: Option<Instant>,
    /// The host has not been woken for `hold` yet.
    rings: bool,
    /// Tells the thread that waits ([`wait`]) that something it waits for is new.
    clock: Sender<()>,
    /// Since when events wait that the host has not taken.
    waiting: Option<Instant>,
    /// When the guest took events again after it had taken none for [`SILENT`].
    awake: Option<Instant>,
}

/// The host's own function that says events wait.
type Wake = Box<dyn Fn() + Send + Sync>;

struct Shared {
    state: Mutex<State>,
    /// Held while it is called, so that a station that is dropped waits for a call under way;
    /// None from then on.
    wake: Mutex<Option<Wake>>,
}

/// The station: the guest's requests come in ([`Station::request`]), and the events for it are
/// taken one by one ([`Station::next_event`]). Once it is dropped its `wake` is not called
/// again, and no call of it runs.
pub struct Station {
    shared: Arc<Shared>,
}

/// Stands in for the radio while it is made, as the radio needs the station to report to.
struct Unstarted;

impl Radio for Unstarted {
    fn scan(&mut self, _: Option<&Name>) {}
    fn stop_scan(&mut self) {}
    fn join(&mut self, _: Join) {}
    fn give_up_join(&mut self) {}
    fn leave(&mut self) {}
}

#[allow(
    clippy::disallowed_methods,
    reason = "how long the guest is silent, which no guest's clock knows of"
)]
fn now() -> Instant {
    Instant::now()
}

/// Wakes the host as a hold ends, and answers what the radio has not answered in time, until the
/// station is gone.
fn wait(told: &Receiver<()>, station: &Weak<Shared>) {
    let mut due: Option<Instant> = None;
    loop {
        let heard = match due {
            None => told.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(due) => told.recv_timeout(due.saturating_duration_since(now())),
        };
        if heard == Err(RecvTimeoutError::Disconnected) {
            return;
        }
        let Some(shared) = station.upgrade() else {
            return;
        };
        let mut rings = false;
        shared.with(|state| {
            rings = state.pass(now());
            due = state.next_due();
        });
        if rings {
            shared.wake();
        }
    }
}

impl Station {
    /// A station on the radio `make` gives, whose Wi-Fi the guest has not turned on yet. `wake`
    /// is called, on any thread and under no lock of the station's, as the first event comes
    /// that waits to be taken, and as a leave's hold ends: the host then takes events, where any
    /// wait, once the VM runs.
    ///
    /// # Errors
    /// `make`'s own, and the host's where it starts no thread.
    pub fn new(
        wake: impl Fn() + Send + Sync + 'static,
        make: impl FnOnce(Reports) -> io::Result<Box<dyn Radio>>,
    ) -> io::Result<Station> {
        let (clock, told) = mpsc::channel();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                radio: Box::new(Unstarted),
                events: VecDeque::new(),
                powered: false,
                six: false,
                told: false,
                hidden: false,
                heard: false,
                malformed: false,
                scanning: None,
                joining: None,
                late: None,
                connection: None,
                stands_in: None,
                fives: Vec::new(),
                guests: None,
                choice: None,
                refused: None,
                lost: None,
                hold: None,
                rings: false,
                clock,
                waiting: None,
                awake: None,
            }),
            wake: Mutex::new(Some(Box::new(wake))),
        });
        let to: Weak<Shared> = Arc::downgrade(&shared);
        let station = to.clone();
        #[allow(
            clippy::disallowed_types,
            reason = "the station's own thread, which calls no driver"
        )]
        std::thread::Builder::new()
            .name("reims-vgpu.station-clock".into())
            .spawn(move || wait(&told, &station))?;
        let radio = make(Arc::new(move |report| {
            if let Some(shared) = to.upgrade() {
                shared.with(|state| state.report(report));
            }
        }))?;
        shared.state.lock().radio = radio;
        Ok(Station { shared })
    }

    /// Takes one of the guest's requests, a record of the wire. A malformed one is dropped, and
    /// a kind the wire does not have too. The log says once that one came: without the line, no
    /// driver in the guest ever used the card.
    pub fn request(&self, record: &[u8]) {
        if !std::mem::replace(&mut self.shared.state.lock().heard, true) {
            log::info!(target: "reims_vgpu::station",
                "station: the guest's Wi-Fi driver made its first request");
        }
        match records::read(record) {
            Some(request) => self.shared.with(|state| state.request(request)),
            None => {
                if !std::mem::replace(&mut self.shared.state.lock().malformed, true) {
                    log::warn!(target: "reims_vgpu::station", "station: a malformed request");
                }
            }
        }
    }

    /// Takes the word of the guest's driver on how it stands with its macOS (`RWL_DRIVER_*`), for
    /// the log alone: a report has it from there. None of these lines says that the driver used the
    /// card. 0 takes the word back, as the machine is reset.
    pub fn driver(&self, word: u32) {
        let said = match word {
            0 => "nothing yet, as the VM starts again",
            wire::RWL_DRIVER_STARTS => "it knows this macOS, and has started",
            wire::RWL_DRIVER_SAME_TYPES => {
                "it does not know this macOS, whose Wi-Fi types it knows, and does not start"
            }
            wire::RWL_DRIVER_OTHER_TYPES => {
                "it does not know this macOS, which has other Wi-Fi types, and does not start"
            }
            wire::RWL_DRIVER_NO_TYPES => {
                "it does not know this macOS, could not compare its Wi-Fi types, and does not start"
            }
            _ => "a word this reims-vgpu does not know",
        };
        log::info!(target: "reims_vgpu::station", "station: the driver of the card says: {said}");
    }

    /// The next event for the guest, a record of the wire, where one waits that is no longer
    /// than `room`.
    pub fn next_event(&self, room: usize) -> Option<Vec<u8>> {
        let mut state = self.shared.state.lock();
        state.taken(now());
        if state.events.front()?.len() > room {
            return None;
        }
        state.events.pop_front()
    }

    /// Forgets the guest, as the device stops: its Wi-Fi is off until it turns it on again, and
    /// its join is given up. The host's connection stays.
    pub fn reset(&self) {
        self.shared.with(|state| {
            if state.scanning.take().is_some() {
                state.radio.stop_scan();
            }
            let late = state.late.take().is_some();
            if state.joining.take().is_some() || late {
                state.radio.give_up_join();
            }
            state.powered = false;
            state.six = false;
            state.told = false;
            state.hidden = false;
            state.hold = None;
            state.awake = None;
            state.events.clear();
        });
    }

    /// Has the guest's kext tell macOS that the adapter is there and its firmware up
    /// ([`wire::RWL_EVENT_READY`]). A harness's.
    pub fn announce_ready(&self) {
        self.shared.with(|state| state.push(records::ready()));
    }
}

impl Drop for Station {
    fn drop(&mut self) {
        *self.shared.wake.lock() = None;
    }
}

impl Shared {
    /// Runs `body` on the state, then wakes the host where it left the first event that waits.
    fn with(&self, body: impl FnOnce(&mut State)) {
        let wake = {
            let mut state = self.state.lock();
            let waited = !state.events.is_empty();
            body(&mut state);
            let waits = !state.events.is_empty();
            if waits != waited {
                state.waiting = waits.then(now);
            }
            waits && !waited
        };
        if wake {
            self.wake();
        }
    }

    fn wake(&self) {
        if let Some(wake) = &*self.wake.lock() {
            wake();
        }
    }
}

impl State {
    fn push(&mut self, event: Vec<u8>) {
        self.events.push_back(event);
    }

    /// An event the guest can do without, where it takes none for long.
    fn push_minor(&mut self, event: Vec<u8>) {
        if self.events.len() < EVENTS_MAX / 2 {
            self.events.push_back(event);
        }
    }

    fn request(&mut self, request: Request) {
        if self.events.len() >= EVENTS_MAX {
            log::warn!(target: "reims_vgpu::station",
                "station: the guest takes no events: its request is dropped");
            return;
        }
        match request {
            Request::Scan { id, name } if self.powered => {
                // One that runs for the same is the answer to this one too.
                let runs = self.scanning.take().filter(|scan| scan.name == name);
                if runs.is_none() {
                    self.radio.scan(name.as_ref());
                }
                // Asked again and again, it is over no later for that.
                let due = runs.map_or_else(|| now() + SCAN_WITHIN, |scan| scan.due);
                self.scanning = Some(Scanning { id, name, due });
                self.wind();
            }
            Request::Scan { id, .. } => self.push(records::scan_done(id, false, 0)),
            Request::StopScan => {
                if self.scanning.take().is_some() {
                    self.radio.stop_scan();
                }
            }
            Request::Join { id, join } => self.join(id, join),
            Request::Leave { join } => self.leave(join),
            Request::Power { on, six } => self.power(on, six),
            // The frames carry it; the host's radio has an address of its own.
            Request::Address => {}
        }
    }

    fn power(&mut self, on: bool, six: bool) {
        self.six = on && six;
        if on == self.powered {
            return;
        }
        self.powered = on;
        if on {
            self.choice = None;
            self.refused = None;
            self.hidden = false;
            self.tell(0);
            return;
        }
        self.hold = None;
        if let Some(scan) = self.scanning.take() {
            self.radio.stop_scan();
            self.push(records::scan_done(scan.id, false, 0));
        }
        self.give_up_join();
        self.untell(records::Down::Power);
    }

    /// The guest joins a network; None where its security and key do not go together.
    fn join(&mut self, id: u32, join: Option<Join>) {
        self.hold = None;
        let on = self.connection.as_ref().map(|on| &on.network.name);
        match join {
            // The host is there already, whoever joined it: its connection is left as it is.
            Some(join) if self.powered && on == Some(&join.name) => {
                self.give_up_join();
                self.hidden = false;
                self.untell(records::Down::Host);
                self.tell(id);
            }
            Some(_) if self.powered && self.chosen() => {
                self.give_up_join();
                self.join_failed(id, JoinFailure::Other.into());
                self.show_choice();
            }
            Some(join) if self.powered => {
                self.end_join(records::Failed::Replaced);
                self.joining = Some(Joining {
                    id,
                    name: join.name.clone(),
                    due: now() + JOIN_WITHIN,
                });
                self.wind();
                // It takes over from a join that runs, a late one too.
                self.late = None;
                self.radio.join(join);
            }
            Some(_) => self.join_failed(id, JoinFailure::Other.into()),
            None => {
                self.give_up_join();
                self.join_failed(id, JoinFailure::Security.into());
            }
        }
    }

    /// Whether the host is where a join is not to take it from.
    fn chosen(&self) -> bool {
        if self.connection.is_some() && self.guests.is_none() {
            return true;
        }
        match self.choice {
            Some(Choice::Off) => true,
            Some(Choice::On { until, .. }) => now() < until,
            None => false,
        }
    }

    /// From now on no join takes the host off its network for as long as `lasts`.
    fn choose(&mut self, lasts: Duration) {
        let until = now() + lasts;
        let longer = |choice: &Choice| matches!(choice, Choice::On { until: u, .. } if *u > until);
        if !self.choice.as_ref().is_some_and(longer) {
            self.choice = Some(Choice::On { until, lasts });
        }
    }

    /// After a join that is refused: the guest is to be on the network the host is on. As
    /// its link to the one before ends, macOS may leave by itself while it asks for another, which
    /// is no leave of this one: so it is told again, here and where it leaves next.
    fn show_choice(&mut self) {
        let now = now();
        if let Some(Choice::On { until, lasts }) = &mut self.choice {
            *until = now + *lasts;
        }
        if self.connection.is_some() {
            self.refused = Some(now);
            self.show_again();
        }
    }

    /// The guest left the host's network, which nobody asked for.
    fn show_again(&mut self) {
        if !self.told {
            self.hidden = false;
            self.tell(0);
        }
    }

    /// The guest leaves: the join `join` alone where that is not 0, or where any runs.
    fn leave(&mut self, join: u32) {
        if let Some(joining) = &self.joining {
            if join == 0 || join == joining.id {
                self.give_up_join();
            }
            return;
        }
        if join == 0 {
            self.give_up_join();
        }
        let Some(connection) = self.connection.as_ref().filter(|_| join == 0) else {
            return;
        };
        if !self.powered {
            return;
        }
        let guests = self.guests.as_ref() == Some(&connection.network.name);
        let now = now();
        self.heard(now);
        let awake = self.awake.is_some_and(|awake| now < awake + AWAKE);
        self.untell(records::Down::Left);
        // This does not put that time off, so a macOS that will not have the network is not told of
        // it for good.
        if self.refused.is_some_and(|refused| now < refused + CLEARS) {
            self.show_again();
            return;
        }
        self.hidden = true;
        if guests && !awake && self.hold.is_none() {
            self.hold_from(now);
        }
    }

    fn hold_from(&mut self, now: Instant) {
        let due = now + HOLD;
        self.hold = Some(due);
        self.rings = true;
        self.wind();
    }

    /// Has the clock look at what is due again.
    fn wind(&self) {
        // Its thread outlives the state.
        let _ = self.clock.send(());
    }

    /// When [`State::pass`] has something to do.
    fn next_due(&self) -> Option<Instant> {
        let hold = self.hold.filter(|_| self.rings);
        let scan = self.scanning.as_ref().map(|scan| scan.due);
        let join = self.joining.as_ref().map(|join| join.due);
        [hold, scan, join].into_iter().flatten().min()
    }

    /// Ends what the radio has not answered in time, and says whether the host is to be woken for
    /// a hold that is over.
    fn pass(&mut self, now: Instant) -> bool {
        if let Some(scan) = self.scanning.take_if(|scan| scan.due <= now) {
            log::warn!(target: "reims_vgpu::station",
                "station: the host's Wi-Fi left a scan unanswered");
            self.radio.stop_scan();
            self.push(records::scan_done(scan.id, false, 0));
        }
        if self.joining.as_ref().is_some_and(|join| join.due <= now) {
            log::warn!(target: "reims_vgpu::station",
                "station: the host's Wi-Fi left a join unanswered");
            self.lost = None;
            self.end_join(JoinFailure::Timeout.into());
            // One that comes about after all is ended with it.
            self.radio.give_up_join();
        }
        let over = self.rings && self.hold.is_some_and(|due| due <= now);
        self.rings &= !over;
        over
    }

    /// The guest is there: again, where it has taken no event for long.
    fn heard(&mut self, now: Instant) {
        if self.waiting.is_some_and(|since| now >= since + SILENT) {
            self.awake = Some(now);
        }
    }

    /// The host takes events, so the VM runs.
    fn taken(&mut self, now: Instant) {
        self.heard(now);
        // One is taken now; for those behind it, the time starts again.
        self.waiting = (self.events.len() > 1).then_some(now);
        let Some(due) = self.hold.filter(|due| *due <= now) else {
            return;
        };
        if now >= due + LATE {
            // What the guest was about to ask before the pause comes first.
            self.hold_from(now);
            return;
        }
        self.hold = None;
        self.hidden = false;
        // Whoever connects to it next is not this guest.
        self.guests = None;
        self.radio.leave();
    }

    /// The guest's join, where one runs, is over for the guest and for the radio.
    fn give_up_join(&mut self) {
        let late = self.late.take().is_some();
        if self.joining.is_some() || late {
            self.end_join(records::Failed::Replaced);
            self.radio.give_up_join();
        }
    }

    /// The guest's join, where one runs, ends without a link.
    fn end_join(&mut self, reason: records::Failed) {
        if let Some(join) = self.joining.take() {
            self.join_failed(join.id, reason);
        }
    }

    /// Tells the guest that its join `id` failed, and the log why, without the network's name.
    fn join_failed(&mut self, id: u32, reason: records::Failed) {
        log::info!(target: "reims_vgpu::station", "station: the guest's join failed: {reason}");
        self.push(records::join_failed(id, reason));
    }

    /// Tells the guest of the connection there is, as the answer to its join `id` or, with 0,
    /// as the host's own.
    fn tell(&mut self, id: u32) {
        if let (true, Some(connection)) = (self.powered, &self.connection) {
            let network = self.shown(&connection.network);
            let quality = within(connection.quality, &network);
            let event = records::link_up(id, &Connection { network, quality });
            self.told = true;
            self.push(event);
            if id != 0 {
                log::info!(target: "reims_vgpu::station", "station: the guest joined a network");
            }
        }
    }

    /// Tells the guest that the connection it knows of is gone.
    fn untell(&mut self, reason: records::Down) {
        if std::mem::take(&mut self.told) {
            log::info!(target: "reims_vgpu::station", "station: the guest's link ended: {reason}");
            self.push(records::link_down(reason));
        }
    }

    fn report(&mut self, report: Report) {
        match report {
            Report::Networks(networks) => {
                let offered = |heard: &&Network| heard.band == Band::Five && heard.channel <= 165;
                let fives = networks.iter().filter(offered);
                self.fives = fives.cloned().collect();
                let Some(scan) = self.scanning.take() else {
                    return;
                };
                let mut count = 0;
                let elsewhere = |six: &Network| {
                    networks
                        .iter()
                        .any(|n| n.band != Band::Six && n.name == six.name)
                };
                for network in &networks {
                    if scan.name.as_ref().is_none_or(|name| *name == network.name) {
                        let on = self.connection.as_ref();
                        let event =
                            if on.is_some_and(|on| on.network.is(network)) || !elsewhere(network) {
                                records::network(scan.id, &self.shown(network))
                            } else {
                                records::network(scan.id, network)
                            };
                        self.push_minor(event);
                        count += 1;
                    }
                }
                self.push(records::scan_done(scan.id, true, count));
            }
            Report::ScanFailed => {
                if let Some(scan) = self.scanning.take() {
                    self.push(records::scan_done(scan.id, false, 0));
                }
            }
            Report::JoinFailed(reason) => {
                // The host goes back to its network, and the person tries again.
                self.lost = None;
                self.late = None;
                self.end_join(reason.into());
            }
            Report::JoinLate => {
                if let Some(join) = &self.joining {
                    self.late = Some(join.name.clone());
                    self.end_join(JoinFailure::Timeout.into());
                }
            }
            Report::Connection(None) => {
                if let Some(old) = self.connection.take() {
                    self.lost = self.joining.is_none().then_some(old.network.name);
                }
                self.stands_in = None;
                // A network that is lost may be joined at once.
                self.choice
                    .take_if(|choice| matches!(choice, Choice::On { .. }));
                self.hidden = false;
                self.hold = None;
                self.untell(records::Down::Host);
            }
            Report::Connection(Some(connection)) => self.connected(connection),
            Report::Left => {
                // Even if the host joins the same network again, it is the host's now.
                self.guests = None;
                self.hold = None;
                if self.connection.is_none() {
                    self.choice = Some(Choice::Off);
                } else {
                    self.choose(SETTLES);
                }
            }
            Report::Quality(quality) => {
                let Some(connection) = &mut self.connection else {
                    return;
                };
                connection.quality = quality;
                let network = connection.network.clone();
                if self.told {
                    let quality = within(quality, &self.shown(&network));
                    self.push_minor(records::quality(&quality));
                }
            }
        }
    }

    /// An access point as the guest is told of it, where the host is on it or its network is heard
    /// on 6 GHz alone. A kext that does not say [`wire::RWL_POWER_SIX`] tells macOS of no 6 GHz
    /// channel, and leaves out what is on one: a host on 6 GHz would be on no network to macOS, a
    /// join that led there would fail, and a network that is there alone could not be chosen. So
    /// these are told on a 5 GHz channel, and macOS tunes no radio by it. The one the host is on
    /// keeps its channel as long as it is.
    fn shown(&self, network: &Network) -> Network {
        let mut network = network.clone();
        if network.band == Band::Six && !self.six {
            let on = self.connection.as_ref();
            let place = self
                .stands_in
                .filter(|_| on.is_some_and(|on| on.network.is(&network)))
                .unwrap_or_else(|| self.stand_in(&network));
            network.band = Band::Five;
            network.channel = place.channel;
            network.center = place.center;
            network.width = place.width;
        }
        network
    }

    /// The place on 5 GHz a 6 GHz access point is told at: one that its network was heard at, else
    /// channel 36, which no region forbids. 80 MHz is the widest, as no guest was seen on more.
    fn stand_in(&self, network: &Network) -> Place {
        let five = self.fives.iter().find(|five| five.name == network.name);
        let (channel, center, width) = match (five, network.width) {
            // The half of its 160 MHz that its channel is in.
            (Some(five), _) if five.width > 80 && five.channel < five.center => {
                (five.channel, five.center - 8, 80)
            }
            (Some(five), _) if five.width > 80 => (five.channel, five.center + 8, 80),
            (Some(five), _) => (five.channel, five.center, five.width),
            (None, ..40) => (36, 36, 20),
            (None, 40..80) => (36, 38, 40),
            (None, 80..) => (36, 42, 80),
        };
        Place {
            channel,
            center,
            width,
        }
    }

    fn connected(&mut self, connection: Connection) {
        let name = connection.network.name.clone();
        let old = self.connection.as_ref().map(|old| &old.network);
        let stays = old.is_some_and(|old| old.name == name);
        let same = old.is_some_and(|old| old.is(&connection.network));
        let place = self.stands_in.filter(|_| same);
        self.stands_in = (connection.network.band == Band::Six)
            .then(|| place.unwrap_or_else(|| self.stand_in(&connection.network)));
        // The guest's join, where this is the network it asked for; else the host went elsewhere
        // by itself, and the join is over. More of the connection there was says nothing of it.
        let id = match self.joining.take() {
            Some(join) if join.name == name => {
                if !stays {
                    self.guests = Some(name.clone());
                }
                join.id
            }
            Some(join) if stays => {
                self.joining = Some(join);
                0
            }
            Some(join) => {
                self.join_failed(join.id, records::Failed::Replaced);
                0
            }
            None => 0,
        };
        // The network it had before the late join may still move meanwhile.
        if let Some(late) = self.late.take_if(|late| !stays || *late == name)
            && late == name
        {
            self.guests = Some(late);
        }
        if self.guests.as_ref() != Some(&name) {
            self.guests = None;
        }
        let back = self.lost.take().is_some_and(|lost| lost == name);
        if matches!(self.choice, Some(Choice::Off)) {
            self.choice = None;
            self.choose(SETTLES);
        } else if id == 0 && self.joining.is_none() && (back || stays && !same && self.told) {
            self.choose(MOVES);
        }
        self.connection = Some(connection);
        if id == 0 && (stays && self.hidden || same && self.told) {
            return; // nothing the guest does not know, or is to be told
        }
        self.hidden = false;
        self.hold = None;
        // Of a move inside the network the guest hears as one: its link need not end.
        if id != 0 || !stays {
            self.untell(records::Down::Host);
        }
        self.tell(id);
    }
}

/// A link's quality on `network`, no wider than that is told.
fn within(quality: Quality, network: &Network) -> Quality {
    Quality {
        width: quality.width.min(network.width),
        ..quality
    }
}
