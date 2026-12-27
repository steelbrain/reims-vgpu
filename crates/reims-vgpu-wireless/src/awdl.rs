//! The host side of the reims-wlan device's AWDL, Apple's direct Wi-Fi link, which AirDrop goes
//! over. The guest's macOS runs the link, as it does over a Mac's Wi-Fi card, and its kext passes
//! on what macOS asks of that card. Here that is carried out on a radio.
//!
//! Three things meet in an [`Awdl`]:
//! - the guest's requests and the events for it, records of the device's wire
//!   ([`crate::station::wire`], `RWL_AWDL_*`), and its Ethernet frames;
//! - the radio's end of the link ([`reims_vgpu_awdl::end::End`]), from when the guest turns AWDL
//!   on until it turns it off;
//! - the service that has the radio, over a stream ([`reims_vgpu_awdl::service`]). It is asked for
//!   the radio each time the guest turns AWDL on, and gives it up as the stream ends.
//!
//! One thread waits for the next frame's time, and one more makes the stream and reads it while
//! there is one: the guest's calls never wait for the service.

mod records;
#[cfg(unix)]
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::end::{Came, Counts, End, Event, MOST_WAITING, Tried};
use reims_vgpu_awdl::flow::Flow;
use reims_vgpu_awdl::frame::{IPV6, LONGEST_PACKET, Refused};
use reims_vgpu_awdl::sequence::SLOTS;
use reims_vgpu_awdl::service::{Channels, Inbox, Order, Plan, Report};

use records::{Asked, Request, State as Told};

/// The most requests that wait for the radio's answer: what a kext sends as macOS turns AWDL on,
/// many times over.
const MOST_ASKED: usize = 64;
/// The events and frames taken from the end ahead of the host: the end holds the rest, and counts
/// what it has no room for.
const MOST_READY: usize = 128;
/// The answers of the device's own that wait beside them: a guest that asks on and on and takes
/// none gets no more.
const MOST_ANSWERS: usize = 256;
/// The longest the thread waits with nothing due: it wakes for no reason that often.
const IDLE: Duration = Duration::from_secs(1);
/// An Ethernet frame's bytes before its packet.
const ETHERNET: usize = 14;
/// How many kinds of things [`State::left_out`] counts.
const LEFT_OUT: usize = 14;
/// The longest Ethernet frame [`Awdl::receive`] gives.
pub const FRAME_MAX: usize = ETHERNET + LONGEST_PACKET;

/// A stream to the service that has the radio.
pub struct Link {
    /// What the service says.
    pub read: Box<dyn Read + Send>,
    /// What it is told. A write that would wait for long fails.
    pub write: Box<dyn Write + Send>,
    /// Ends the stream, so that a read of it under way ends too.
    pub close: Box<dyn Fn() + Send>,
}

/// How long the service may take to answer a guest that turned AWDL on, from the start of its stream
/// on: it keeps one waiting while the host joins a network (`WAITS` in crates/reims-vgpu-awdl-radio/
/// src/serve.rs). The guest is told that there is no radio then, and asks again by itself. The tests
/// wait for a shorter while.
const JOINS: Duration = Duration::from_secs(if cfg!(test) { 2 } else { 15 });

/// The longest a write to the service waits: the service reads all the time, and the guest's
/// frames are worth nothing later.
#[cfg(unix)]
const UNREAD: Duration = Duration::from_millis(100);

/// A stream to the service at `path`, or its error, at once: where a service takes no one and its
/// queue is full, a plain connect(2) waits for as long as that goes on.
#[cfg(unix)]
fn connect(path: &str) -> io::Result<UnixStream> {
    // SAFETY: a sockaddr_un is numbers alone, for which zeros are values.
    let mut to: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    to.sun_family = libc::AF_UNIX as libc::sa_family_t;
    // A zero has to end it.
    if path.len() >= to.sun_path.len() || path.contains('\0') {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    for (to, byte) in to.sun_path.iter_mut().zip(path.bytes()) {
        *to = byte as libc::c_char;
    }
    // SAFETY: a call with no pointers.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the descriptor was just made, and nothing else has it.
    let stream = UnixStream::from(unsafe { OwnedFd::from_raw_fd(fd) });
    stream.set_nonblocking(true)?;
    // SAFETY: the descriptor is the live stream's, and the address is live and of its own size.
    let failed = unsafe {
        libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) < 0
            || libc::connect(
                fd,
                (&raw const to).cast(),
                size_of_val(&to) as libc::socklen_t,
            ) < 0
    };
    if failed {
        return Err(io::Error::last_os_error());
    }
    stream.set_nonblocking(false)?;
    Ok(stream)
}

/// Streams to the service that listens on the socket at `path`.
#[cfg(unix)]
pub fn service_at(path: &str) -> impl Fn() -> io::Result<Link> + Send + Sync + 'static {
    let path = path.to_owned();
    move || {
        let stream = connect(&path)?;
        stream.set_write_timeout(Some(UNREAD))?;
        let close = stream.try_clone()?;
        Ok(Link {
            read: Box::new(stream.try_clone()?),
            write: Box::new(stream),
            close: Box::new(move || drop(close.shutdown(std::net::Shutdown::Both))),
        })
    }
}

/// The longest the service is waited for as the VM starts, systemd starting it first.
#[cfg(unix)]
const ANSWERS: Duration = Duration::from_secs(2);

/// What a guest is to plan for on the radio of the service at `path`. It is asked for that alone,
/// and the radio stays as it is. The VM's start waits for this, 2 s at most: where no service is
/// there, or none answered by then, the guest is told of channel 6 alone and of no newer rates, and
/// that holds until the VM starts again. AWDL works then, but not on a card that the host's
/// connection keeps on channel 44 or 149.
#[cfg(unix)]
pub fn plan_at(path: &str) -> Plan {
    let ask = || -> io::Result<Option<Plan>> {
        let mut stream = connect(path)?;
        stream.set_write_timeout(Some(UNREAD))?;
        stream.write_all(&Order::Which.bytes())?;
        let end = now() + ANSWERS;
        let mut inbox = Inbox::default();
        let mut buffer = [0; 64];
        loop {
            let left = end.saturating_duration_since(now());
            if left.is_zero() {
                return Ok(None);
            }
            stream.set_read_timeout(Some(left))?;
            let len = stream.read(&mut buffer)?;
            if len == 0 {
                return Ok(None);
            }
            inbox.take(&buffer[..len]);
            if let Some(message) = inbox.message().map_err(|_| io::ErrorKind::InvalidData)? {
                return Ok(match Report::read(&message) {
                    Some(Report::May(plan)) => Some(plan),
                    _ => None,
                });
            }
        }
    };
    ask().ok().flatten().unwrap_or_default()
}

/// No service runs on this host.
#[cfg(not(unix))]
pub fn plan_at(_: &str) -> Plan {
    Plan::default()
}

/// No service runs on this host.
#[cfg(not(unix))]
pub fn service_at(_: &str) -> impl Fn() -> io::Result<Link> + Send + Sync + 'static {
    || Err(io::ErrorKind::Unsupported.into())
}

/// Makes a stream to the service, or says why there is none.
type Connect = Arc<dyn Fn() -> io::Result<Link> + Send + Sync>;
/// The host's own function that says events or frames wait.
type Wake = Box<dyn Fn() + Send + Sync>;

/// Where AWDL is, for the guest.
enum Power {
    /// The guest has it off, or the radio went away.
    Off,
    /// The guest turned it on, and the service has not answered yet.
    Asked {
        address: Address,
        /// When it has to have answered.
        until: Instant,
        /// What the guest asked for since, in order.
        since: Vec<Request>,
    },
    /// It is on.
    On {
        end: Box<End>,
        /// When the guest's clock of microseconds started.
        start: Instant,
        /// Whether a file goes.
        flow: Flow,
    },
}

/// A data frame for one node goes or comes at `now`, by the clock that began at `start`.
fn data(flow: &mut Flow, files: &Files, start: Instant, now: Instant) {
    let at = micros(start, now);
    flow.data(at);
    if flow.goes(at) {
        files.went(now);
    }
}

struct State {
    connect: Connect,
    /// What the guest was told to plan for.
    plan: Plan,
    files: Files,
    power: Power,
    /// The stream while there is one, and its number, so that a word of an older one is told
    /// apart.
    write: Option<Link>,
    stream: u64,
    /// Where the guest would be in each window, as the stream was told.
    planned: Option<[u8; SLOTS]>,
    events: VecDeque<Vec<u8>>,
    frames: VecDeque<Vec<u8>>,
    /// The end may hold more than found room in these two.
    held: bool,
    /// The host has a frame of the guest's that found no room.
    turned_back: bool,
    /// The guest's frames that came while AWDL was off.
    early: u64,
    /// What was left out since AWDL came on, as the log last looked, in [`State::left_out`]'s order.
    said: [u64; LEFT_OUT],
    /// The same of every time before, since the device's last reset.
    before: [u64; LEFT_OUT],
    /// How the other nodes' data came before AWDL was off last, since the device's last reset.
    came: Came,
    /// What became of the guest's data, by the slot it went out in, in the same time.
    tried: [Tried; SLOTS],
    /// What the log has said once each, as why the guest had no radio: it asks again and again.
    warned: Vec<&'static str>,
    /// The device is gone, and the thread is to end.
    over: bool,
}

struct Shared {
    state: Mutex<State>,
    /// Told as the next frame may be due earlier than the thread knows.
    sooner: Condvar,
    /// Held while it is called, so that an [`Awdl`] that is dropped waits for a call under way.
    wake: Mutex<Option<Wake>>,
}

/// The host side of one device's AWDL. Once it is dropped its `wake` is not called again, and no
/// call of it runs.
pub struct Awdl {
    shared: Arc<Shared>,
}

#[allow(
    clippy::disallowed_methods,
    reason = "the link's own time, which the air keeps while a guest is paused"
)]
fn now() -> Instant {
    Instant::now()
}

/// The files that go over a guest's direct link. The guest's [`Awdl`] notes them, and the host's
/// Wi-Fi, which has a clone of the same, asks, as its scans take the radio away from them.
#[derive(Clone, Default)]
pub struct Files(Arc<Mutex<Option<Instant>>>);

impl Files {
    /// One went at `at`.
    pub(crate) fn went(&self, at: Instant) {
        *self.0.lock() = Some(at);
    }

    /// Whether one goes at `now`.
    #[cfg(any(target_os = "linux", windows, test))]
    pub(crate) fn go(&self, now: Instant) -> bool {
        let went = *self.0.lock();
        // The station can take its time before the link notes a packet on another thread.
        // Such a packet is the freshest of all.
        went.is_some_and(|went| now.saturating_duration_since(went) < IDLE)
    }
}

/// The microseconds from `start` until `at`.
fn micros(start: Instant, at: Instant) -> u64 {
    u64::try_from(at.saturating_duration_since(start).as_micros()).unwrap_or(u64::MAX)
}

#[allow(
    clippy::disallowed_types,
    reason = "the device's own threads, which call no driver"
)]
fn thread(name: &str, body: impl FnOnce() + Send + 'static) -> io::Result<()> {
    let thread = std::thread::Builder::new().name(name.into());
    thread.spawn(body).map(drop)
}

impl Awdl {
    /// AWDL the guest has not turned on yet, which is told of `plan` for good, the one
    /// [`plan_at`] gives. `connect` makes a stream to the service with the
    /// radio each time the guest turns it on, on a thread of its own. `wake` is called, on any thread and under no lock of
    /// this device's, as an event comes where none waits to be taken, or a frame where none does,
    /// and as there is room again after [`Self::send`] had none. The files that go are noted in
    /// `files`.
    ///
    /// # Errors
    /// The host's, where it starts no thread.
    pub fn new(
        wake: impl Fn() + Send + Sync + 'static,
        connect: impl Fn() -> io::Result<Link> + Send + Sync + 'static,
        plan: Plan,
        files: Files,
    ) -> io::Result<Awdl> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                connect: Arc::new(connect),
                plan,
                files,
                power: Power::Off,
                write: None,
                stream: 0,
                planned: None,
                events: VecDeque::new(),
                frames: VecDeque::new(),
                held: false,
                turned_back: false,
                early: 0,
                said: [0; LEFT_OUT],
                before: [0; LEFT_OUT],
                came: Came::default(),
                tried: [Tried::default(); SLOTS],
                warned: Vec::new(),
                over: false,
            }),
            sooner: Condvar::new(),
            wake: Mutex::new(Some(Box::new(wake))),
        });
        let clock = Arc::clone(&shared);
        thread("reims-vgpu.awdl", move || clock.keep_time())?;
        Ok(Awdl { shared })
    }

    /// The channels beside 6 that the radio may be put on, the same as long as this is.
    pub fn channels(&self) -> Channels {
        self.plan().channels
    }

    /// What the guest is to plan for, the same as long as this is.
    pub fn plan(&self) -> Plan {
        self.shared.state.lock().plan
    }

    /// Takes one of the guest's requests, a record of the wire. A malformed one is dropped.
    pub fn request(&self, record: &[u8]) {
        let Some(request) = records::read(record) else {
            self.shared.state.lock().warn("a malformed request", None);
            return;
        };
        self.shared
            .with(|state, shared| state.request(request, shared));
    }

    /// Sends one of the guest's Ethernet frames. The link carries IPv6 from the guest's own
    /// address, and nothing else: any other frame is dropped and counted, by its cause. False where
    /// there is no room for this one, which stays the caller's: `wake` is called once there is, or
    /// once AWDL is off.
    #[must_use]
    pub fn send(&self, frame: &[u8]) -> bool {
        let mut taken = true;
        self.shared.with(|state, _| taken = state.send(frame));
        taken
    }

    /// The next event for the guest, a record of the wire, where one waits that is no longer than
    /// `room`.
    pub fn next_event(&self, room: usize) -> Option<Vec<u8>> {
        self.shared.take(room, |state| &mut state.events)
    }

    /// The next Ethernet frame for the guest, where one waits that is no longer than `room`.
    pub fn receive(&self, room: usize) -> Option<Vec<u8>> {
        self.shared.take(room, |state| &mut state.frames)
    }

    /// Forgets the guest, as the device stops: AWDL is off until it turns it on again.
    pub fn reset(&self) {
        self.shared.with(|state, _| {
            state.off();
            state.log_all();
            state.events.clear();
            state.frames.clear();
            state.turned_back = false; // the guest's rings are gone, and what waited there
        });
    }
}

impl Drop for Awdl {
    fn drop(&mut self) {
        *self.shared.wake.lock() = None;
        let mut state = self.shared.state.lock();
        state.off();
        state.log_all();
        state.over = true;
        drop(state);
        self.shared.sooner.notify_all();
    }
}

impl Shared {
    /// Runs `body` on the state, sends what is due, and wakes the host where that left the first
    /// event or the first frame that waits, or room for a frame that had none.
    fn with(self: &Arc<Self>, body: impl FnOnce(&mut State, &Arc<Shared>)) {
        let wake = {
            let mut state = self.state.lock();
            let none = state.none();
            body(&mut state, self);
            state.turn();
            state.came(none)
        };
        self.sooner.notify_one();
        if wake {
            self.wake();
        }
    }

    fn wake(&self) {
        if let Some(wake) = &*self.wake.lock() {
            wake();
        }
    }

    fn take(
        &self,
        room: usize,
        of: impl Fn(&mut State) -> &mut VecDeque<Vec<u8>>,
    ) -> Option<Vec<u8>> {
        let mut state = self.state.lock();
        let queue = of(&mut state);
        if queue.front()?.len() > room {
            return None;
        }
        let taken = queue.pop_front();
        // The thread takes the rest from the end: it can wake the host for it, and this can't.
        if queue.len() <= MOST_READY / 2 && std::mem::take(&mut state.held) {
            drop(state);
            self.sooner.notify_one();
        }
        taken
    }

    /// The thread's work: each frame at its time.
    fn keep_time(&self) {
        let mut state = self.state.lock();
        while !state.over {
            let none = state.none();
            let due = state.turn();
            if state.came(none) {
                drop(state);
                self.wake();
                state = self.state.lock();
                continue;
            }
            self.sooner.wait_until(&mut state, due);
        }
    }

    /// Gives the guest's stream numbered `stream` its `link`, whose service was asked for the radio,
    /// and reads that until it ends. One whose guest doesn't wait for it any more is closed.
    fn linked(self: &Arc<Self>, stream: u64, link: io::Result<Link>) {
        let mut read = None;
        self.with(|state, _| {
            if stream != state.stream || !matches!(state.power, Power::Asked { .. }) {
                return;
            }
            match link {
                Ok(mut link) => {
                    read = Some(std::mem::replace(&mut link.read, Box::new(io::empty())));
                    state.write = Some(link);
                }
                Err(error) => {
                    state.warn("no radio for the guest's direct link", Some(&error));
                    state.ended(stream);
                }
            }
        });
        if let Some(read) = read {
            self.read(stream, read);
        }
    }

    /// Reads the stream numbered `stream` until it ends.
    fn read(self: &Arc<Self>, stream: u64, mut read: Box<dyn Read + Send>) {
        let mut inbox = Inbox::default();
        let mut buffer = [0; 4096];
        loop {
            let len = match read.read(&mut buffer) {
                Ok(len) if len > 0 => len,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                _ => break,
            };
            let at = now();
            inbox.take(&buffer[..len]);
            loop {
                match inbox.message().map(|m| m.map(|m| Report::read(&m))) {
                    Ok(None) => break,
                    Ok(Some(Some(report))) => {
                        self.with(|state, _| state.report(stream, report, at));
                    }
                    Ok(Some(None)) | Err(_) => {
                        self.with(|state, _| {
                            state.warn("the radio's service sent what is no message", None);
                            state.ended(stream);
                        });
                        return;
                    }
                }
            }
        }
        self.with(|state, _| state.ended(stream));
    }
}

impl State {
    /// Whether no event waits, and whether no frame does.
    fn none(&self) -> [bool; 2] {
        [self.events.is_empty(), self.frames.is_empty()]
    }

    /// Whether the host is to be woken: events or frames wait of a kind that `none` did of, or
    /// there is room for the frame it has. The host takes one kind after the other, so each is told
    /// of by itself.
    fn came(&mut self, none: [bool; 2]) -> bool {
        let room = self.turned_back && self.has_room();
        self.turned_back &= !room;
        room || self.none().iter().zip(none).any(|(now, was)| was && !now)
    }

    /// Whether it is worth the host's while to go on with the guest's frames: half the queue is
    /// free, so that it isn't woken for each one, or AWDL is off and takes them all.
    fn has_room(&self) -> bool {
        match &self.power {
            Power::On { end, .. } => end.held() <= MOST_WAITING / 2,
            Power::Off | Power::Asked { .. } => true,
        }
    }

    /// One of the device's own answers.
    fn answer(&mut self, event: Vec<u8>) {
        if self.events.len() < MOST_ANSWERS {
            self.events.push_back(event);
        }
    }

    /// Logs `why`, the first time that is so.
    fn warn(&mut self, why: &'static str, error: Option<&io::Error>) {
        if self.warned.contains(&why) {
            return;
        }
        self.warned.push(why);
        let error = error.map_or_else(String::new, |e| format!(": {e}"));
        log::warn!(target: "reims_vgpu::awdl", kind:% = why; "awdl: {why}{error}");
    }

    /// Ends the link, and says nothing of it to the guest.
    fn off(&mut self) {
        if let Power::On { end, .. } = &mut self.power {
            end.waits_no_more();
        }
        self.ready();
        self.log_counts();
        for (all, n) in self.before.iter_mut().zip(self.said) {
            *all = all.saturating_add(n);
        }
        self.said = [0; LEFT_OUT];
        self.early = 0;
        if let Power::On { end, .. } = &self.power {
            self.came.add(end.came());
            for (all, tried) in self.tried.iter_mut().zip(end.tried()) {
                all.add(tried);
            }
        }
        self.power = Power::Off;
        self.planned = None;
        if let Some(link) = self.write.take() {
            (link.close)();
        }
    }

    fn state(&mut self, told: Told, address: Address) {
        self.answer(records::state(told, address));
    }

    fn request(&mut self, request: Request, shared: &Arc<Shared>) {
        match (request, &mut self.power) {
            (Request::Power(on), _) => self.turn_on(on, shared),
            (request, Power::Asked { since, .. }) => {
                if since.len() < MOST_ASKED {
                    since.push(request);
                } else if let Request::Asked { id, .. } = request {
                    self.answer(records::refused(id));
                }
            }
            (request, Power::On { .. }) => self.ask(request),
            (Request::Asked { id, .. }, Power::Off) => {
                self.answer(records::refused(id));
            }
            (_, Power::Off) => {}
        }
    }

    /// Turns AWDL on for a guest at the address given, or off.
    fn turn_on(&mut self, on: Option<Address>, shared: &Arc<Shared>) {
        let before = match &self.power {
            Power::Off => None,
            Power::Asked { address, .. } => Some(*address),
            Power::On { end, .. } => Some(end.address()),
        };
        // Whatever the guest wants now, what it had ends: a new address is a new node.
        self.off();
        let Some(address) = on else {
            if let Some(address) = before {
                self.state(Told::Off, address);
            }
            return;
        };
        self.power = Power::Asked {
            address,
            until: now() + JOINS,
            since: Vec::new(),
        };
        if let Err(error) = self.connect(address, shared) {
            self.warn("no thread for the guest's direct link", Some(&error));
            self.ended(self.stream);
        }
    }

    /// Starts the thread that makes a stream, asks for the radio over it, and reads it. The device's
    /// caller holds up the whole VM, and waits for none of that.
    fn connect(&mut self, address: Address, shared: &Arc<Shared>) -> io::Result<()> {
        self.stream += 1;
        let stream = self.stream;
        let connect = Arc::clone(&self.connect);
        let join = Order::Join(address, self.plan.channels.and_moves()).bytes();
        let shared: Weak<Shared> = Arc::downgrade(shared);
        thread("reims-vgpu.awdl-radio", move || {
            let link = connect().and_then(|mut link| {
                link.write.write_all(&join)?;
                Ok(link)
            });
            if let Some(shared) = shared.upgrade() {
                shared.linked(stream, link);
            }
        })
    }

    /// The stream numbered `stream` ended.
    fn ended(&mut self, stream: u64) {
        if stream != self.stream {
            return;
        }
        let address = match &self.power {
            Power::Off => None,
            Power::Asked { address, .. } => Some(*address),
            Power::On { end, .. } => Some(end.address()),
        };
        self.off();
        if let Some(address) = address {
            self.state(Told::Busy, address);
        }
    }

    /// The service's word, which came at `at`.
    fn report(&mut self, stream: u64, report: Report, at: Instant) {
        if stream != self.stream {
            return;
        }
        match (report, &mut self.power) {
            (Report::Joined(served), Power::Asked { address, since, .. }) => {
                let (address, since) = (*address, std::mem::take(since));
                self.power = Power::On {
                    end: Box::new(End::new(address, served, 0)),
                    start: at,
                    flow: Flow::default(),
                };
                self.state(Told::On, address);
                for request in since {
                    self.ask(request);
                }
            }
            (Report::Moved(served), Power::On { end, .. }) => end.serve(served),
            (Report::Refused, Power::Asked { address, .. }) => {
                let address = *address;
                self.off();
                self.state(Told::Refused, address);
            }
            (Report::Busy, Power::Asked { .. } | Power::On { .. }) => self.ended(stream),
            (
                Report::Heard {
                    ago,
                    exact,
                    signal,
                    bytes,
                },
                Power::On { end, start, flow },
            ) => {
                if matches!(bytes[..], [0x08 | 0x88, _, _, _, to, ..] if to & 1 == 0) {
                    data(flow, &self.files, *start, at);
                }
                let heard = micros(*start, at).saturating_sub(ago.into());
                end.heard(&bytes, heard, exact, signal);
            }
            (Report::Sent { number, heard }, Power::On { end, start, .. }) => {
                end.sent(number, heard, micros(*start, at));
            }
            // A word that fits no question.
            _ => {}
        }
    }

    /// One of the guest's requests to the end.
    fn ask(&mut self, request: Request) {
        let Power::On { end, start, .. } = &mut self.power else {
            return;
        };
        let at = micros(*start, now());
        match request {
            Request::Power(_) => {}
            Request::Wish(channels) => self.plans(channels),
            Request::Role(standing) => end.follow(standing),
            Request::Asked { id, asked } => {
                let taken = match asked {
                    Asked::Template { period, elements } => {
                        end.periodic(reims_vgpu_awdl::frame::PERIODIC, &elements, period, at)
                    }
                    Asked::Repeat {
                        offset,
                        slots,
                        elements,
                    } => end.repeated(reims_vgpu_awdl::frame::FULL, &elements, offset, slots),
                    Asked::Send {
                        to,
                        kind,
                        when,
                        within,
                        elements,
                    } => match end.action(id, to, kind, &elements, when, within, at) {
                        Ok(Ok(())) => Ok(()),
                        // No room is no fault of the frame's, but it won't go out.
                        Ok(Err(_)) => Err(Refused::Long),
                        Err(refused) => Err(refused),
                    },
                };
                if taken.is_err() {
                    self.answer(records::refused(id));
                }
            }
        }
    }

    /// Tells the service where the guest would be, as that changes, where the guest was told of
    /// sessions on one channel: macOS sets the same again every second.
    fn plans(&mut self, channels: [u8; SLOTS]) {
        if !self.plan.channels.solo() || self.planned.replace(channels) == Some(channels) {
            return;
        }
        let order = Order::Plans(channels).bytes();
        // A stream that takes no more fails at the next frame, which ends the link.
        if let Some(link) = &mut self.write {
            let _ = link.write.write_all(&order);
        }
    }

    /// Whether the frame was taken.
    fn send(&mut self, frame: &[u8]) -> bool {
        if let Power::On { end, start, flow } = &mut self.power {
            let now = now();
            if frame.first().is_some_and(|to| to & 1 == 0) {
                data(flow, &self.files, *start, now);
            }
            self.turned_back = end.ethernet(frame, micros(*start, now)).is_err();
            return !self.turned_back;
        }
        self.early = self.early.saturating_add(1);
        true
    }

    /// Sends what is due, takes what is ready for the guest, and says when to do so again.
    fn turn(&mut self) -> Instant {
        let idle = now() + IDLE;
        let mut failed = false;
        if let Power::On { end, start, .. } = &mut self.power {
            while let Some(send) = end.next_frame(micros(*start, now())) {
                let order = Order::Send {
                    number: send.number,
                    one: send.one.is_some(),
                    bytes: send.bytes,
                };
                let write = self
                    .write
                    .as_mut()
                    .map(|l| l.write.write_all(&order.bytes()));
                if !matches!(write, Some(Ok(()))) {
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            self.warn("the radio's service takes no frames", None);
            self.ended(self.stream);
        }
        if matches!(&self.power, Power::Asked { until, .. } if now() >= *until) {
            self.warn("the radio's service doesn't answer", None);
            self.ended(self.stream);
        }
        self.log_counts();
        self.ready();
        match &self.power {
            Power::On { end, start, .. } => {
                let at = micros(*start, now());
                let next = Duration::from_micros(end.wakes_at(at));
                start.checked_add(next).map_or(idle, |t| t.min(idle))
            }
            Power::Asked { until, .. } => idle.min(*until),
            Power::Off => idle,
        }
    }

    /// Takes what the end has for the guest, as far as there is room.
    fn ready(&mut self) {
        let Power::On { end, start, .. } = &mut self.power else {
            return;
        };
        let at = micros(*start, now());
        while self.events.len() < MOST_READY && self.frames.len() < MOST_READY {
            match end.next_event(at) {
                None => break,
                Some(Event::Packet { to, from, packet }) => {
                    let mut frame = Vec::with_capacity(ETHERNET + packet.len());
                    frame.extend(to.0);
                    frame.extend(from.0);
                    frame.extend(IPV6.to_be_bytes());
                    frame.extend(packet);
                    self.frames.push_back(frame);
                }
                Some(Event::Action {
                    at,
                    exact,
                    signal,
                    from,
                    again,
                    body,
                }) => {
                    let channel = end.time(at).served.channel;
                    let heard = records::Heard {
                        at,
                        exact,
                        signal,
                        channel,
                        from,
                        again,
                    };
                    self.events.push_back(records::frame(&heard, &body));
                }
                Some(Event::Clock(time)) => self.events.push_back(records::clock(&time)),
                Some(Event::Sent(id, outcome)) => {
                    self.events.push_back(records::sent(id, outcome));
                }
            }
        }
        self.held = self.events.len() >= MOST_READY || self.frames.len() >= MOST_READY;
    }

    /// What was left out since AWDL came on, each kind with how often.
    fn left_out(&self) -> [(&'static str, u64); LEFT_OUT] {
        let c = match &self.power {
            Power::On { end, .. } => end.counts(),
            Power::Off | Power::Asked { .. } => Counts::default(),
        };
        [
            ("frames that don't add up", c.broken),
            ("data that isn't IPv6", c.protocol),
            ("nodes past the most kept", c.crowded),
            ("data from unknown nodes", c.strangers),
            ("events the guest left", c.events),
            ("the guest's frames while AWDL was off", self.early),
            ("the guest's frames too short for a header", c.guest_short),
            (
                "the guest's frames that aren't plain IPv6",
                c.guest_protocol,
            ),
            ("the guest's frames from another address", c.guest_source),
            ("the guest's packets of a wrong length", c.guest_length),
            ("the guest's packets whose node didn't come", c.late),
            ("the guest's packets no node acknowledged", c.unheard),
            ("frames the radio lost", c.lost),
            ("times that jumped", c.time),
        ]
    }

    /// Logs the first of each kind of thing left out since AWDL came on.
    fn log_counts(&mut self) {
        let new = self.left_out();
        for ((what, n), said) in new.into_iter().zip(self.said) {
            if said == 0 && n > 0 {
                log::warn!(target: "reims_vgpu::awdl", kind:% = what; "awdl: left out: {what}");
            }
        }
        self.said = new.map(|(_, n)| n);
    }

    /// Logs how often each kind was left out since the last such line, once AWDL is off, and
    /// nothing where none was.
    fn log_all(&mut self) {
        let all: Vec<_> = self
            .left_out()
            .iter()
            .zip(std::mem::take(&mut self.before))
            .filter(|(_, n)| *n > 0)
            .map(|((what, _), n)| format!("{what} ({n})"))
            .collect();
        if !all.is_empty() {
            log::info!(target: "reims_vgpu::awdl", "awdl: left out in all: {}", all.join(", "));
        }
        let Came {
            joined,
            parts,
            copies,
        } = std::mem::take(&mut self.came);
        if joined > 0 || copies > 0 {
            log::info!(
                target: "reims_vgpu::awdl",
                "awdl: data heard: {joined} joined frames of {parts} packets, {copies} copies"
            );
        }
        let tried = std::mem::take(&mut self.tried);
        let slots: Vec<_> = (0_u32..)
            .zip(tried)
            .filter_map(|(slot, t)| {
                let each = t.took.checked_div(t.frames)?;
                Some(format!("{slot}: {}/{}/{each}", t.frames, t.unheard))
            })
            .collect();
        if !slots.is_empty() {
            log::info!(
                target: "reims_vgpu::awdl",
                "awdl: data sent by slot, frames/not acknowledged/us each: {}",
                slots.join(", ")
            );
        }
    }
}
