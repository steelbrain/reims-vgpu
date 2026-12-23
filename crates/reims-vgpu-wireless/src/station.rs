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
//! - `network_manager`: the host's own, on a Linux host whose NetworkManager manages it.
//!
//! [`Station`] holds what the two sides agree on. The host's connection is the truth: the guest
//! is told of it as its Wi-Fi comes on, and of each change, whoever caused it. The guest turning
//! its Wi-Fi off leaves the host's connection alone.
//!
//! Names, addresses and keys never go to a log: none of these types can be printed.

mod elements;
pub mod made_up;
#[cfg(target_os = "linux")]
pub mod network_manager;
mod records;
#[cfg(test)]
mod tests;
pub mod wire;

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Weak};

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
    /// The noise in dBm, 0 where the host does not say.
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
    /// The noise in dBm, 0 where the host does not say.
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
    /// or [`Report::JoinFailed`]. A join that runs already is given up.
    fn join(&mut self, join: Join);

    /// Ends the connection, and any join that runs; answered by [`Report::Connection`] with
    /// None where there was a connection.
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
    /// The host's connection from now on.
    Connection(Option<Connection>),
    /// How the connection's link does: at least every 5 s while there is one, since macOS gives
    /// up a link it hears nothing of for 60 s.
    Quality(Quality),
}

/// Where a radio's reports go, from any thread of its own.
pub type Reports = Arc<dyn Fn(Report) + Send + Sync>;

/// The most events kept for a guest that does not take them. Past it the ones that only repeat or
/// refine something are dropped, and the guest's requests, which cause the rest, are not taken.
const EVENTS_MAX: usize = 1024;

/// The guest's join the radio works on.
struct Joining {
    id: u32,
    name: Name,
}

/// The scan the radio works on.
struct Scanning {
    id: u32,
    name: Option<Name>,
}

struct State {
    radio: Box<dyn Radio>,
    events: VecDeque<Vec<u8>>,
    /// The guest's Wi-Fi is on.
    powered: bool,
    /// The guest knows of the connection.
    told: bool,
    /// The guest asked to leave, and the connection has not ended yet.
    leaving: bool,
    scanning: Option<Scanning>,
    joining: Option<Joining>,
    connection: Option<Connection>,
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
    fn leave(&mut self) {}
}

impl Station {
    /// A station on the radio `make` gives, whose Wi-Fi the guest has not turned on yet. `wake`
    /// is called, on any thread and under no lock of the station's, as the first event comes
    /// that waits to be taken.
    ///
    /// # Errors
    /// `make`'s own.
    pub fn new(
        wake: impl Fn() + Send + Sync + 'static,
        make: impl FnOnce(Reports) -> io::Result<Box<dyn Radio>>,
    ) -> io::Result<Station> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                radio: Box::new(Unstarted),
                events: VecDeque::new(),
                powered: false,
                told: false,
                leaving: false,
                scanning: None,
                joining: None,
                connection: None,
            }),
            wake: Mutex::new(Some(Box::new(wake))),
        });
        let to: Weak<Shared> = Arc::downgrade(&shared);
        let radio = make(Arc::new(move |report| {
            if let Some(shared) = to.upgrade() {
                shared.with(|state| state.report(report));
            }
        }))?;
        shared.state.lock().radio = radio;
        Ok(Station { shared })
    }

    /// Takes one of the guest's requests, a record of the wire. A malformed one is dropped, and
    /// a kind the wire does not have too.
    pub fn request(&self, record: &[u8]) {
        match records::read(record) {
            Some(request) => self.shared.with(|state| state.request(request)),
            None => log::warn!(target: "reims_vgpu::station", "station: a malformed request"),
        }
    }

    /// The next event for the guest, a record of the wire, where one waits that is no longer
    /// than `room`.
    pub fn next_event(&self, room: usize) -> Option<Vec<u8>> {
        let mut state = self.shared.state.lock();
        if state.events.front()?.len() > room {
            return None;
        }
        state.events.pop_front()
    }

    /// Forgets the guest, as the device stops: its Wi-Fi is off until it turns it on again. The
    /// host's connection stays.
    pub fn reset(&self) {
        self.shared.with(|state| {
            if state.scanning.take().is_some() {
                state.radio.stop_scan();
            }
            state.joining = None;
            state.leaving = false;
            state.powered = false;
            state.told = false;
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
            !waited && !state.events.is_empty()
        };
        if wake && let Some(wake) = &*self.wake.lock() {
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
                self.radio.scan(name.as_ref());
                self.scanning = Some(Scanning { id, name });
            }
            Request::Scan { id, .. } => self.push(records::scan_done(id, false, 0)),
            Request::StopScan => {
                if self.scanning.take().is_some() {
                    self.radio.stop_scan();
                }
            }
            Request::Join { id, join } => {
                self.end_join(records::Failed::Replaced);
                match join {
                    Some(join) if self.powered => {
                        self.joining = Some(Joining {
                            id,
                            name: join.name.clone(),
                        });
                        self.leaving = false;
                        self.radio.join(join);
                    }
                    Some(_) => self.push(records::join_failed(id, JoinFailure::Other.into())),
                    None => self.push(records::join_failed(id, JoinFailure::Security.into())),
                }
            }
            Request::Leave => {
                self.end_join(records::Failed::Replaced);
                self.leaving = self.connection.is_some();
                self.radio.leave();
            }
            Request::Power(on) => self.power(on),
            // The frames carry it; the host's radio has an address of its own.
            Request::Address => {}
        }
    }

    fn power(&mut self, on: bool) {
        if on == self.powered {
            return;
        }
        self.powered = on;
        if on {
            self.tell(0);
            return;
        }
        if let Some(scan) = self.scanning.take() {
            self.radio.stop_scan();
            self.push(records::scan_done(scan.id, false, 0));
        }
        if self.joining.is_some() {
            self.end_join(records::Failed::Replaced);
            self.radio.leave();
        }
        self.untell(records::Down::Power);
    }

    /// The guest's join, where one runs, ends without a link.
    fn end_join(&mut self, reason: records::Failed) {
        if let Some(join) = self.joining.take() {
            self.push(records::join_failed(join.id, reason));
        }
    }

    /// Tells the guest of the connection there is, as the answer to its join `id` or, with 0,
    /// as the host's own.
    fn tell(&mut self, id: u32) {
        if let (true, Some(connection)) = (self.powered, &self.connection) {
            let event = records::link_up(id, connection);
            self.told = true;
            self.push(event);
        }
    }

    /// Tells the guest that the connection it knows of is gone.
    fn untell(&mut self, reason: records::Down) {
        if std::mem::take(&mut self.told) {
            self.push(records::link_down(reason));
        }
    }

    fn report(&mut self, report: Report) {
        match report {
            Report::Networks(networks) => {
                let Some(scan) = self.scanning.take() else {
                    return;
                };
                let mut count = 0;
                for network in &networks {
                    if scan.name.as_ref().is_none_or(|name| *name == network.name) {
                        self.push_minor(records::network(scan.id, network));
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
            Report::JoinFailed(reason) => self.end_join(reason.into()),
            Report::Connection(None) => {
                self.connection = None;
                let left = std::mem::take(&mut self.leaving);
                self.untell(if left {
                    records::Down::Left
                } else {
                    records::Down::Host
                });
            }
            Report::Connection(Some(connection)) => self.connected(connection),
            Report::Quality(quality) => {
                let Some(connection) = &mut self.connection else {
                    return;
                };
                connection.quality = quality;
                if self.told {
                    self.push_minor(records::quality(&quality));
                }
            }
        }
    }

    fn connected(&mut self, connection: Connection) {
        self.leaving = false;
        // The guest's join, where this is the network it asked for; else the host went elsewhere
        // by itself, and the join is over.
        let id = match self.joining.take() {
            Some(join) if join.name == connection.network.name => join.id,
            Some(join) => {
                self.push(records::join_failed(join.id, records::Failed::Replaced));
                0
            }
            None => 0,
        };
        let same = self
            .connection
            .as_ref()
            .is_some_and(|old| old.network.is(&connection.network));
        self.connection = Some(connection);
        if self.told && same && id == 0 {
            return; // nothing the guest does not know
        }
        self.untell(records::Down::Host);
        self.tell(id);
    }
}
