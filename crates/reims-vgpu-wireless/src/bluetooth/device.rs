//! The device: the H4 splitter, the controller and the bytes waiting for the guest, behind one
//! lock, with the counts the host has the device log; the thread that ends the guest's inquiries;
//! and, where it shares the host's adapter, its link to the arbiter ([`super::sharing`]).

use std::collections::{BTreeSet, VecDeque};
#[cfg(unix)]
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::net::Shutdown;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use super::commands::{self, Controller, Effect};
use super::h4::{self, Limits, Split, Splitter};
#[cfg(unix)]
use super::sharing;
use super::sharing::{Host, Sharing};
use crate::requests::Requests;

/// The most bytes the controller keeps waiting for the guest. Past it, a new answer is dropped
/// whole and counted, so a guest that stops reading cannot grow the device without bound.
pub const MAX_PENDING: usize = 0x1_0000;

/// What the device is made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The controller's address, until the guest has read the host adapter's
    /// ([`super::sharing`]).
    pub address: [u8; 6],
}

/// The most bytes a link's thread reads from the arbiter at once.
#[cfg(unix)]
const LINK_READ: usize = 4096;

/// The most times in [`FAILURES_WITHIN`] the guest is told that its controller failed: past it,
/// a service that dies again after each return is no longer followed, and the guest's Bluetooth
/// stays the model's until the guest resets it.
#[cfg(unix)]
pub(super) const FAILURES_MOST: usize = 3;
/// See [`FAILURES_MOST`].
#[cfg(unix)]
const FAILURES_WITHIN: Duration = Duration::from_secs(60);

/// The unit of an inquiry's length.
const INQUIRY_UNIT: Duration = Duration::from_millis(1280);

/// The device.
pub struct Device {
    inner: Arc<Mutex<Inner>>,
    /// Wakes the thread that ends inquiries ([`end_inquiries`]): one started, or the device goes.
    inquiry: Arc<Condvar>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").finish_non_exhaustive()
    }
}

/// The counts the device logs, each by name.
#[derive(Debug, Default)]
struct Counts {
    /// Every command, by opcode: `command 0x0c03`.
    commands: Requests,
    /// The controller's resets: the guest's HCI Reset, and the adapter's own.
    resets: Requests,
    /// Everything else the host sent that the model drops: data packets by kind, bytes that name
    /// no kind, answers dropped for want of room.
    other: Requests,
    /// The links to the arbiter, and what came of them ([`super::sharing`]).
    sharing: Requests,
}

/// The device's state.
struct Inner {
    config: Config,
    /// The guest's packets, each split whole, a data packet's payload with it.
    splitter: Splitter,
    controller: Controller,
    /// The controller's bytes the guest has not read yet.
    pending: VecDeque<u8>,
    counts: Counts,
    /// The commands the model does not know, asked so far, each logged at its first.
    asked: BTreeSet<u16>,
    /// The host, told of bytes that come on their own, where it can be.
    host: Option<Arc<dyn Host>>,
    /// When the controller's inquiry ends, while one runs ([`Controller::inquiring`]).
    inquiry_ends: Option<Instant>,
    /// The thread that ends inquiries, from the first on.
    inquiries: Option<JoinHandle<()>>,
    /// Whether the device is being released.
    released: bool,
    /// Where the device shares the host's adapter: its link to the arbiter.
    #[cfg(unix)]
    shared: Option<Shared>,
}

/// The device's side of its link to the arbiter ([`super::sharing`]).
#[cfg(unix)]
#[derive(Debug)]
struct Shared {
    sharing: Sharing,
    /// Whether the guest has sent nothing since power-on: its first packet links, as its HCI
    /// Reset does later where no link is up.
    due: bool,
    /// The link, while it is up.
    link: Option<Link>,
    /// The link that is up, by number: a link's thread hands on what it reads only while its
    /// link is the device's.
    generation: u64,
    /// The model's own answer to the guest's read of claims the arbiter answers next, to merge
    /// with the arbiter's ([`sharing::merge`]): one at a time, as the guest has one command
    /// credit.
    merging: Option<(u16, Vec<u8>)>,
    /// The guest's command the arbiter has not answered yet, its opcode and parameters: one at a
    /// time too. Where the link ends first, the model answers it.
    asked: Option<(u16, Vec<u8>)>,
    /// Whether the guest had anything from the arbiter on this link.
    served: bool,
    /// Whether an inquiry of the guest's runs on this link.
    inquiring: bool,
    /// When the guest was last told that its controller failed, the latest [`FAILURES_MOST`].
    failures: VecDeque<Instant>,
    /// When the device may link again.
    pace: sharing::Pace,
    /// Whose the link is, while one is up.
    standing: Standing,
    /// The guest's command that waits for the adapter's address, as an H4 packet: one at a time,
    /// as `asked`, which has it too.
    held: Option<Vec<u8>>,
    /// The address of the host's adapter that the guest has, once it has one.
    adapter: Option<[u8; 6]>,
    /// Whether the service had another adapter than that one at the last link.
    other: bool,
    /// Whether the log has said so.
    told_other: bool,
    /// Whether the guest uses its controller: it sent a command after its last HCI Reset.
    used: bool,
    /// The device's own looks for the arbiter.
    look: Look,
    /// The last link's thread: one at a time, as a new link waits for the last one's thread
    /// first, and so does the device's release.
    reader: Option<JoinHandle<()>>,
}

/// The device's end of a link.
#[cfg(unix)]
#[derive(Debug)]
struct Link {
    /// The arbiter's socket.
    socket: UnixStream,
    /// One end of a pair whose other the link's thread has: it closes as the link is let go, which
    /// ends the thread's wait ([`readable`]).
    #[expect(dead_code, reason = "held for what its closing does")]
    held: UnixStream,
}

/// Whose a link that is up is.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standing {
    /// The guest's: its commands and data go on it, and what comes on it goes to the guest.
    Guests,
    /// The guest's once the arbiter answered the device's own read of its adapter's address with
    /// the one the guest has: the guest's command waits for it.
    Checked,
    /// A look's, that read not answered.
    Looked,
    /// A look's, that read answered: the guest was told that its controller failed, and its HCI
    /// Reset takes the link over.
    Found,
}

/// The device's own looks for the arbiter ([`super::sharing`]).
#[cfg(unix)]
#[derive(Debug, Default)]
struct Look {
    /// When the next one is due: none while a link is up, and before the guest's first packet
    /// after a power-on, which links.
    at: Option<Instant>,
    /// Wakes the thread that looks: a look is due at another time, or the device goes.
    wake: Arc<Condvar>,
    /// That thread, from the first link tried on.
    thread: Option<JoinHandle<()>>,
}

/// The time.
#[expect(
    clippy::disallowed_methods,
    reason = "the crate has no Clock; the device only paces by it"
)]
fn now() -> Instant {
    Instant::now()
}

#[cfg(unix)]
impl Shared {
    /// Whether the guest may be told now that its controller failed, noted where it may.
    fn may_fail(&mut self) -> bool {
        let now = now();
        self.failures
            .retain(|at| now.saturating_duration_since(*at) < FAILURES_WITHIN);
        let may = self.failures.len() < FAILURES_MOST;
        if may {
            self.failures.push_back(now);
        }
        may
    }

    /// Whether the guest could be told now that its controller failed, and the device may link.
    fn may_look(&self) -> bool {
        let now = now();
        let since = |at: &&Instant| now.saturating_duration_since(**at) < FAILURES_WITHIN;
        self.pace.may_link(now) && self.failures.iter().filter(since).count() < FAILURES_MOST
    }

    /// The device looks for the arbiter once its wait has passed ([`sharing::Pace::look_wait`]).
    /// Where the service had another adapter than the guest's, that wait is
    /// [`sharing::OTHER_ADAPTER_WAIT`].
    fn look_later(&mut self) {
        let wait = if self.other {
            sharing::OTHER_ADAPTER_WAIT
        } else {
            self.pace.look_wait()
        };
        self.look.at = Some(now() + wait);
        self.look.wake.notify_one();
    }
}

impl Device {
    /// A device as the controller comes out of power-on.
    pub fn new(config: Config) -> Device {
        Device {
            inner: Arc::new(Mutex::new(Inner {
                config,
                splitter: Splitter::new(Limits::H4),
                controller: Controller::new(config.address),
                pending: VecDeque::new(),
                counts: Counts::default(),
                asked: BTreeSet::new(),
                host: None,
                inquiry_ends: None,
                inquiries: None,
                released: false,
                #[cfg(unix)]
                shared: None,
            })),
            inquiry: Arc::new(Condvar::new()),
        }
    }

    /// A device as the controller comes out of power-on that shares the host's adapter: it links
    /// to the arbiter, where it listens, at the guest's first packet after a power-on, and at its
    /// HCI Reset while not linked, and it looks for one that comes later ([`super::sharing`]). Off
    /// Unix, no arbiter runs, and the device answers alone.
    pub fn sharing(config: Config, sharing: Sharing) -> Device {
        let device = Device::new(config);
        device.inner.lock().host = Some(Arc::clone(&sharing.host));
        #[cfg(unix)]
        {
            device.inner.lock().shared = Some(Shared {
                sharing,
                due: true,
                link: None,
                generation: 0,
                merging: None,
                asked: None,
                served: false,
                inquiring: false,
                failures: VecDeque::new(),
                pace: sharing::Pace::default(),
                standing: Standing::Guests,
                held: None,
                adapter: sharing::an_adapters(config.address).then_some(config.address),
                other: false,
                told_other: false,
                used: false,
                look: Look::default(),
                reader: None,
            });
        }
        #[cfg(not(unix))]
        drop(sharing);
        device
    }

    /// The bytes of the packets the guest's stack sent, in order. The controller's answers to the
    /// packets they end wait for [`Device::read`].
    pub fn write(&self, bytes: &[u8]) {
        let mut inner = self.inner.lock();
        let splits = inner.splitter.feed(bytes);
        #[cfg(unix)]
        if !splits.is_empty()
            && let Some(shared) = inner.shared.as_mut()
        {
            let first = std::mem::take(&mut shared.due);
            if first || (shared.link.is_none() && splits.iter().any(is_reset)) {
                link(&self.inner, &mut inner, false);
            }
        }
        let running = inner.inquiry_ends;
        for split in splits {
            inner.split(split);
        }
        if inner.controller.inquiring && inner.inquiry_ends != running {
            self.time_inquiry(&mut inner);
        }
    }

    /// Has the inquiry that runs ended on time: the thread that ends inquiries is told of it,
    /// the first one starting that thread. Where no thread starts, the inquiry ends now.
    fn time_inquiry(&self, inner: &mut Inner) {
        if inner.inquiries.is_none() {
            let device = Arc::clone(&self.inner);
            let wake = Arc::clone(&self.inquiry);
            let host = inner.host.clone();
            #[expect(
                clippy::disallowed_types,
                reason = "no driver runs on it: it waits for an inquiry's end"
            )]
            let spawned = thread::Builder::new()
                .name("reims-vgpu.bluetooth-inquiry".into())
                .spawn(move || end_inquiries(&device, &wake, host.as_deref()));
            match spawned {
                Ok(thread) => inner.inquiries = Some(thread),
                Err(_) => return inner.end_inquiry(),
            }
        }
        self.inquiry.notify_one();
    }

    /// Takes up to `buf.len()` of the controller's bytes for the guest, oldest first; how many.
    pub fn read(&self, buf: &mut [u8]) -> usize {
        let mut inner = self.inner.lock();
        let n = buf.len().min(inner.pending.len());
        for (slot, b) in buf.iter_mut().zip(inner.pending.drain(..n)) {
            *slot = b;
        }
        n
    }

    /// How many of the controller's bytes wait for the guest.
    pub fn pending(&self) -> usize {
        self.inner.lock().pending.len()
    }

    /// The adapter's reset: the controller back to its state at power-on, its counts kept.
    pub fn reset(&self) {
        self.inner.lock().power_on();
    }

    /// Writes the counts to the log, those that changed since the last time.
    pub fn write_counts(&self) {
        let mut inner = self.inner.lock();
        let c = &mut inner.counts;
        for (requests, label) in [
            (&mut c.commands, "bluetooth commands"),
            (&mut c.resets, "bluetooth resets"),
            (&mut c.sharing, "bluetooth sharing"),
            (&mut c.other, "bluetooth dropped"),
        ] {
            if let Some(line) = requests.summary(label) {
                log::info!("{line}");
            }
        }
    }

    /// Every count so far by name, under its log's label, sorted by label and name.
    pub fn counts(&self) -> Vec<(&'static str, String, u64, u64)> {
        let inner = self.inner.lock();
        let c = &inner.counts;
        let mut out = Vec::new();
        for (requests, label) in [
            (&c.commands, "commands"),
            (&c.resets, "resets"),
            (&c.sharing, "sharing"),
            (&c.other, "other"),
        ] {
            for (name, count) in requests.all() {
                out.push((label, name.to_owned(), count.count, count.bytes));
            }
        }
        out
    }

    /// The address the controller answers now.
    pub fn address(&self) -> [u8; 6] {
        self.inner.lock().controller.address
    }

    /// Has the next look for the arbiter, which is awaited, made now.
    #[cfg(all(test, unix))]
    pub(super) fn look_now(&self) {
        let mut inner = self.inner.lock();
        let look = inner.shared.as_mut().map(|s| &mut s.look);
        let due = look.filter(|look| look.at.is_some());
        assert!(due.is_some(), "no look is due");
        if let Some(look) = due {
            look.at = Some(now());
            look.wake.notify_one();
        }
    }

    /// How long from now the next look for the arbiter is due, where one is.
    #[cfg(all(test, unix))]
    pub(super) fn next_look(&self) -> Option<Duration> {
        let inner = self.inner.lock();
        let at = inner.shared.as_ref().and_then(|s| s.look.at);
        at.map(|at| at.saturating_duration_since(now()))
    }
}

/// Links `device`, whose lock `inner` is, to the arbiter where it shares the host's adapter and
/// the arbiter listens: a new link, once the last one's thread ended, names the guest's identity
/// first, and its thread hands on what the arbiter sends. Where nothing listens, or the last links
/// ended too soon ([`sharing::Pace`]), the device answers alone, and looks for the arbiter later.
/// The link is the guest's, or a `look`'s. A look asks the arbiter whether it serves the guest by a
/// read of its adapter's address after the identity, and so does the guest's link where the guest
/// has an adapter's address, which must be that one ([`Inner::checked`]).
/// The last link was let go, which ends its thread's wait at once ([`Link`]): its
/// thread is waited for with the device's lock let go, as it takes the lock once more to find its
/// link gone.
#[cfg(unix)]
fn link(device: &Arc<Mutex<Inner>>, inner: &mut MutexGuard<'_, Inner>, look: bool) {
    loop {
        let released = inner.released;
        let Some(shared) = inner.shared.as_mut() else {
            return;
        };
        if shared.link.is_some() || released || (look && shared.due) {
            // Another call linked, or the guest's power-on or the release came, while the lock
            // was let go.
            return;
        }
        let Some(last) = shared.reader.take() else {
            break;
        };
        MutexGuard::unlocked(inner, || {
            let _ = last.join();
        });
    }
    let inner: &mut Inner = inner;
    let Some(shared) = inner.shared.as_mut() else {
        return;
    };
    if shared.look.thread.is_none() {
        let looked = Arc::clone(device);
        let wake = Arc::clone(&shared.look.wake);
        #[expect(
            clippy::disallowed_types,
            reason = "no driver runs on it: it waits for the arbiter's return"
        )]
        let spawned = thread::Builder::new()
            .name("reims-vgpu.bluetooth-look".into())
            .spawn(move || look_for_arbiter(&looked, &wake));
        // Without it the device links where the guest starts anew alone.
        shared.look.thread = spawned.ok();
    }
    if !shared.pace.may_link(now()) {
        shared.look_later();
        let name = "not linked: the last links ended too soon";
        return inner.counts.sharing.note(name, 0);
    }
    let wait = Duration::from_millis(sharing::WRITE_WAIT_MS);
    let made = UnixStream::connect(&shared.sharing.socket).and_then(|stream| {
        stream.set_write_timeout(Some(wait))?;
        let reading = stream.try_clone()?;
        let (held, gone) = UnixStream::pair()?;
        let socket = stream;
        Ok((Link { socket, held }, reading, gone))
    });
    let Ok((made, reading, gone)) = made else {
        shared.look_later();
        if !look {
            inner.counts.sharing.note("no arbiter listening", 0);
        }
        return;
    };
    shared.generation = shared.generation.wrapping_add(1);
    let generation = shared.generation;
    let host = Arc::clone(&shared.sharing.host);
    let read = Arc::clone(device);
    #[expect(
        clippy::disallowed_types,
        reason = "no driver runs on it: it reads the arbiter's socket"
    )]
    let spawned = thread::Builder::new()
        .name("reims-vgpu.bluetooth-arbiter".into())
        .spawn(move || read_link(&read, reading, &gone, generation, &*host));
    let Ok(reader) = spawned else {
        let _ = made.socket.shutdown(Shutdown::Both);
        shared.look_later();
        return inner.counts.sharing.note("no thread for the link", 0);
    };
    shared.reader = Some(reader);
    shared.link = Some(made);
    shared.merging = None;
    shared.asked = None;
    shared.served = false;
    shared.inquiring = false;
    shared.look.at = None;
    shared.pace.linked(now());
    let mut first = sharing::hello(shared.sharing.identity, shared.sharing.sets);
    let (standing, name) = match (look, shared.adapter) {
        (true, _) => (Standing::Looked, "linked by a look"),
        (false, Some(_)) => (Standing::Checked, "linked"),
        (false, None) => (Standing::Guests, "linked"),
    };
    shared.standing = standing;
    if standing != Standing::Guests {
        let [lo, hi] = commands::READ_BD_ADDR.to_le_bytes();
        first.extend([h4::COMMAND, lo, hi, 0]);
    }
    if inner.send_to_arbiter(&first) {
        inner.counts.sharing.note(name, 0);
    }
}

/// The thread that looks for the arbiter while the device answers alone and the guest uses its
/// controller ([`super::sharing`]). It waits, with the device's lock let go, for the next look's
/// time, or for one to be due.
#[cfg(unix)]
fn look_for_arbiter(device: &Arc<Mutex<Inner>>, wake: &Condvar) {
    let mut inner = device.lock();
    while !inner.released {
        let Some(shared) = inner.shared.as_mut() else {
            return;
        };
        match shared.look.at {
            None => wake.wait(&mut inner),
            Some(at) if now() < at => {
                let _ = wake.wait_until(&mut inner, at);
            }
            // A guest that turned its Bluetooth off links as it turns it on.
            Some(_) if !shared.used => shared.look.at = None,
            Some(_) if !shared.may_look() => shared.look_later(),
            Some(_) => {
                shared.look.at = None;
                link(device, &mut inner, true);
            }
        }
    }
}

/// Lets the arbiter's link go, and waits for its thread, the one that looks for the arbiter and
/// the one that ends inquiries: nothing
/// is handed on, and the host is not called, after the device is released.
impl Drop for Device {
    fn drop(&mut self) {
        let inquiries = {
            let mut inner = self.inner.lock();
            inner.released = true;
            inner.inquiries.take()
        };
        self.inquiry.notify_one();
        if let Some(inquiries) = inquiries {
            let _ = inquiries.join();
        }
        #[cfg(unix)]
        {
            let looks = {
                let mut inner = self.inner.lock();
                inner.shared.as_mut().and_then(|s| {
                    s.look.wake.notify_one();
                    s.look.thread.take()
                })
            };
            if let Some(looks) = looks {
                let _ = looks.join();
            }
            let reader = {
                let mut inner = self.inner.lock();
                inner.unlink(None);
                inner.shared.as_mut().and_then(|s| s.reader.take())
            };
            if let Some(reader) = reader {
                let _ = reader.join();
            }
        }
    }
}

/// The thread that ends the controller's inquiries, each once its length has passed, and tells the
/// host. It waits, with the device's lock let go, for the running inquiry's end, or for one to
/// run. One that was cancelled or reset is left to its time, which then finds nothing to end.
fn end_inquiries(device: &Mutex<Inner>, wake: &Condvar, host: Option<&dyn Host>) {
    let mut inner = device.lock();
    while !inner.released {
        let running = inner.controller.inquiring;
        match inner.inquiry_ends.filter(|_| running) {
            None => wake.wait(&mut inner),
            Some(at) if now() < at => {
                let _ = wake.wait_until(&mut inner, at);
            }
            Some(_) => {
                inner.end_inquiry();
                if let Some(host) = host {
                    MutexGuard::unlocked(&mut inner, || host.bytes_waiting());
                }
            }
        }
    }
}

/// Waits until `link` has something to read, its end or a failure among it: whether it has. It has
/// not once the other end of `gone` is closed, which ends the wait too: the device let the link
/// go.
#[cfg(unix)]
pub(super) fn readable(link: &UnixStream, gone: &UnixStream) -> bool {
    let mut fds = [link, gone].map(|socket| libc::pollfd {
        fd: socket.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    });
    loop {
        // SAFETY: the two pollfds are this function's own, their descriptors open as long as the
        // sockets it borrows.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
        if n > 0 {
            let [link, gone] = fds.map(|fd| fd.revents != 0);
            return link && !gone;
        }
        if n < 0 && std::io::Error::last_os_error().kind() != ErrorKind::Interrupted {
            return false;
        }
    }
}

/// A link's thread: it waits for the link's next bytes ([`readable`]), and takes the device's lock
/// only to hand on what it read, while the link (number `generation`) is the device's, the host
/// then told of each read that brought some; at the link's end, the device answers alone, the
/// command the arbiter left unanswered first. It ends as the device lets the link go, which closes
/// the other end of `gone`. That does not rest on the socket's shutdown waking a read that waits:
/// one was once seen to go on waiting on macOS, and the release with it.
#[cfg(unix)]
fn read_link(
    device: &Mutex<Inner>,
    mut stream: UnixStream,
    gone: &UnixStream,
    generation: u64,
    host: &dyn Host,
) {
    let mut splitter = Splitter::new(Limits::SPEC);
    let mut buf = vec![0u8; LINK_READ];
    while readable(&stream, gone) {
        let n = match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        let splits = splitter.feed(buf.get(..n).unwrap_or(&[]));
        let handed = device.lock().hand_on(generation, splits);
        match handed {
            Some(true) => host.bytes_waiting(),
            Some(false) => {}
            None => return,
        }
    }
    let answered = device.lock().link_ended(generation);
    if answered {
        host.bytes_waiting();
    }
}

impl Inner {
    /// One thing the guest's bytes gave. While linked, the commands
    /// [`super::sharing::forwards`] names and the ACL and SCO data go to the arbiter. The model
    /// answers any other command, and one that cannot go, the link failing or gone; anything
    /// else it drops, counted.
    fn split(&mut self, split: Split) {
        match split {
            Split::Packet {
                kind: h4::COMMAND,
                bytes,
            } => {
                let opcode = u16::from_le_bytes([byte(&bytes, 0), byte(&bytes, 1)]);
                let params = bytes.get(3..).unwrap_or(&[]);
                #[cfg(unix)]
                if let Some(shared) = self.shared.as_mut() {
                    shared.used = opcode != commands::RESET;
                }
                #[cfg(unix)]
                if sharing::forwards(opcode) && self.forward(opcode, params, &bytes) {
                    return;
                }
                self.command(opcode, params);
            }
            Split::Packet { kind, bytes } => {
                #[cfg(unix)]
                if self.forward_data(kind, &bytes) {
                    return;
                }
                self.drop_data(kind, h4::payload_len(kind, &bytes));
            }
            Split::Oversize { kind, .. } => {
                let name = format!("packet kind 0x{kind:02x} past its limit");
                self.counts.other.note(&name, 0);
            }
            Split::Unframed(b) => {
                self.counts
                    .other
                    .note(&format!("unframed byte 0x{b:02x}"), 1);
            }
        }
    }

    /// Counts a packet of `kind`, no command, that the model drops, as `len` bytes.
    fn drop_data(&mut self, kind: u8, len: usize) {
        let name = match kind {
            h4::ACL => "ACL data from the host",
            h4::SCO => "SCO data from the host",
            h4::ISO => "ISO data from the host",
            _ => "an event from the host",
        };
        self.counts.other.note(name, len);
    }

    /// Answers one command, counts it, and does what answering it did.
    fn command(&mut self, opcode: u16, params: &[u8]) {
        self.counts
            .commands
            .note(&format!("command 0x{opcode:04x}"), params.len());
        let (returns, effect) = self.controller.command(opcode, params);
        self.answer(&commands::answer(opcode, &returns));
        match effect {
            Effect::None => {}
            Effect::Inquiry(length) => {
                self.inquiry_ends = Some(now() + INQUIRY_UNIT * u32::from(length));
            }
            Effect::Unknown => {
                if self.asked.insert(opcode) {
                    log::info!("{}", unknown_line(opcode, params));
                }
            }
            Effect::Reset => self.counts.resets.note("HCI Reset", 0),
        }
    }

    /// Ends the controller's inquiry, which found nothing, and tells the guest so.
    fn end_inquiry(&mut self) {
        self.controller.inquiring = false;
        self.inquiry_ends = None;
        self.answer(&commands::inquiry_complete());
    }

    /// Queues `bytes` for the guest, or drops them whole where they do not fit: whether they
    /// were queued.
    fn answer(&mut self, bytes: &[u8]) -> bool {
        if self.pending.len().saturating_add(bytes.len()) > MAX_PENDING {
            self.counts
                .other
                .note("answer dropped: the guest did not read", bytes.len());
            return false;
        }
        self.pending.extend(bytes.iter().copied());
        true
    }

    /// The controller back to its state at power-on: no bytes waiting, none half-framed, its
    /// address, and no link to the arbiter until the guest's next packet. Counted.
    fn power_on(&mut self) {
        self.controller = Controller::new(self.config.address);
        self.splitter = Splitter::new(Limits::H4);
        self.pending.clear();
        self.counts.resets.note("power-on reset", 0);
        #[cfg(unix)]
        {
            self.unlink(None);
            if let Some(shared) = self.shared.as_mut() {
                shared.due = true;
            }
        }
    }
}

/// Whether `split` is the guest's HCI Reset.
#[cfg(unix)]
fn is_reset(split: &Split) -> bool {
    let [lo, hi] = commands::RESET.to_le_bytes();
    matches!(split, Split::Packet { kind: h4::COMMAND, bytes } if bytes.starts_with(&[lo, hi]))
}

/// The most parameter bytes a command's first-ask line shows.
const LOGGED_BYTES: usize = 32;

/// The line the device logs at the first ask of a command the model does not know, where a
/// guest's stack can part from the model: the parameter bytes sent, at most [`LOGGED_BYTES`], for
/// a vendor command, and only how many for a standard one (groups 1 to 8), which can carry another
/// device's address or a name.
pub(super) fn unknown_line(opcode: u16, params: &[u8]) -> String {
    if (1..=8).contains(&(opcode >> 10)) {
        return format!(
            "wireless: bluetooth command 0x{opcode:04x} is not known: sent {} bytes, not shown",
            params.len()
        );
    }
    let shown: Vec<String> = params
        .iter()
        .take(LOGGED_BYTES)
        .map(|b| format!("{b:02x}"))
        .collect();
    format!(
        "wireless: bluetooth command 0x{opcode:04x} is not known: sent {}",
        shown.join(" ")
    )
}

/// The device while it shares the host's adapter ([`super::sharing`]).
#[cfg(unix)]
impl Inner {
    /// The guest's ACL or SCO data to the arbiter, `bytes` its header and payload, counted; data
    /// the link fails on is dropped, and counted so. Whether it was the link's to take: false for
    /// another kind, and where no link of the guest's is up.
    fn forward_data(&mut self, kind: u8, bytes: &[u8]) -> bool {
        let sent = match kind {
            h4::ACL => "ACL data to the arbiter",
            h4::SCO => "SCO data to the arbiter",
            _ => return false,
        };
        let guests = |s: &Shared| s.link.is_some() && s.standing == Standing::Guests;
        if !self.shared.as_ref().is_some_and(guests) {
            return false;
        }
        if self.send_to_arbiter(&h4::packet(kind, bytes)) {
            self.counts.sharing.note(sent, bytes.len());
        } else {
            self.drop_data(kind, bytes.len());
        }
        true
    }

    /// The guest's command `opcode`, with `params` and its whole H4 bytes `raw`, to the
    /// arbiter, counted as the model's are: its HCI Reset resets the model's own state too, its
    /// writes of what the model's page 1 of the extended features is made from are kept by the
    /// model too ([`sharing::mirrored`]), and its read of claims keeps the model's own answer to
    /// merge with the arbiter's. A look's link takes the guest's HCI Reset alone, which makes it
    /// the guest's. While the adapter's address is not known, one command waits for it, as if it
    /// had gone, and any other is the model's. Whether it went.
    fn forward(&mut self, opcode: u16, params: &[u8], raw: &[u8]) -> bool {
        let Some(shared) = self.shared.as_mut().filter(|s| s.link.is_some()) else {
            return false;
        };
        shared.standing = match shared.standing {
            Standing::Guests => Standing::Guests,
            Standing::Checked if shared.held.is_none() => Standing::Checked,
            Standing::Looked if opcode == commands::RESET => Standing::Checked,
            Standing::Found if opcode == commands::RESET => Standing::Guests,
            Standing::Checked | Standing::Looked | Standing::Found => return false,
        };
        let mut packet = vec![h4::COMMAND];
        packet.extend_from_slice(raw);
        if shared.standing == Standing::Checked {
            shared.held = Some(packet);
        } else if !self.send_to_arbiter(&packet) {
            return false;
        }
        self.counts
            .commands
            .note(&format!("command 0x{opcode:04x}"), params.len());
        let merging = matches!(opcode, 0x1002..=0x1004);
        let mirrored = sharing::mirrored(opcode);
        if opcode == commands::RESET || merging || mirrored {
            let (returns, effect) = self.controller.command(opcode, params);
            if effect == Effect::Reset {
                self.counts.resets.note("HCI Reset", 0);
            }
            if let Some(shared) = self.shared.as_mut()
                && !mirrored
            {
                shared.merging = merging.then_some((opcode, returns));
            }
        }
        if let Some(shared) = self.shared.as_mut() {
            shared.asked = Some((opcode, params.to_vec()));
        }
        true
    }

    /// Sends `packet` to the arbiter: whether it went. A link that fails is let go, and the
    /// device answers alone from then on.
    fn send_to_arbiter(&mut self, packet: &[u8]) -> bool {
        let Some(link) = self.shared.as_mut().and_then(|s| s.link.as_mut()) else {
            return false;
        };
        if link.socket.write_all(packet).is_ok() {
            return true;
        }
        self.unlink(Some("link let go: the arbiter took no more"));
        false
    }

    /// The link to the arbiter goes, counted as `why` where one was up; the model answers alone
    /// until it links again, and where the link failed or ended (`why`), first the inquiry that ran
    /// on it ends, and the command the arbiter left unanswered is answered. Where the arbiter had
    /// served the guest on it, the guest's links went with it, and the guest is told that its
    /// controller failed, with Hardware Error, once for the link and at most [`FAILURES_MOST`]
    /// times in [`FAILURES_WITHIN`]. The device looks for the arbiter later where the link failed
    /// or ended, and no more where the guest's power-on or the release let it go.
    fn unlink(&mut self, why: Option<&str>) {
        let Some(shared) = self.shared.as_mut() else {
            return;
        };
        if why.is_none() {
            shared.look.at = None;
        }
        let Some(link) = shared.link.take() else {
            return;
        };
        let _ = link.socket.shutdown(Shutdown::Both);
        drop(link);
        shared.generation = shared.generation.wrapping_add(1);
        shared.merging = None;
        shared.held = None;
        let asked = shared.asked.take();
        let inquiring = std::mem::take(&mut shared.inquiring);
        if matches!(shared.standing, Standing::Guests | Standing::Checked) {
            shared.pace.ended(now(), why.is_some(), shared.served);
        } else {
            shared.pace.look_ended(now(), why.is_some());
        }
        if why.is_some() {
            shared.look_later();
        }
        let told = why.is_some() && shared.served && shared.may_fail();
        let Some(why) = why else {
            return;
        };
        self.counts.sharing.note(why, 0);
        if inquiring {
            self.end_inquiry();
        }
        if let Some((opcode, params)) = asked {
            // Counted as it went to the arbiter.
            let (returns, effect) = self.controller.command(opcode, &params);
            self.answer(&commands::answer(opcode, &returns));
            if matches!(effect, Effect::Inquiry(_)) {
                // One of a link that is gone is not timed.
                self.end_inquiry();
            }
        }
        if told {
            self.answer(&h4::event(commands::HARDWARE_ERROR, &[0]));
        }
    }

    /// Whether link `generation` is up and the device's.
    fn is_link(&self, generation: u64) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|s| s.link.is_some() && s.generation == generation)
    }

    /// What link `generation`'s thread read: handed on to the guest while that link is the
    /// device's and the guest's ([`Inner::checked`] for one that is not yet). Whether any came for
    /// the guest, or None where the link is not the device's.
    fn hand_on(&mut self, generation: u64, splits: Vec<Split>) -> Option<bool> {
        if !self.is_link(generation) {
            return None;
        }
        if self
            .shared
            .as_ref()
            .is_some_and(|s| s.standing != Standing::Guests)
        {
            return Some(self.checked(&splits));
        }
        let mut came = false;
        for split in splits {
            let packet = match split {
                Split::Packet {
                    kind: h4::EVENT,
                    bytes,
                } => self.merged(bytes),
                Split::Packet {
                    kind: kind @ (h4::ACL | h4::SCO | h4::ISO),
                    bytes,
                } => {
                    let mut packet = vec![kind];
                    packet.extend_from_slice(&bytes);
                    packet
                }
                _ => {
                    let name = "a packet from the arbiter the guest takes no kind of";
                    self.counts.sharing.note(name, 0);
                    continue;
                }
            };
            came |= self.answer(&packet);
        }
        if came && let Some(shared) = self.shared.as_mut() {
            shared.served = true;
        }
        Some(came)
    }

    /// What came on a link that is not the guest's yet, none of it for the guest: the arbiter's
    /// answer to the device's own read of its adapter's address. Where it is not the one the guest
    /// has, or the read failed, the link is let go, and the model answers the guest's command that
    /// waited. Where it is, or the guest has none, that command goes on; and at a look's link the
    /// guest is told that its controller failed. Whether bytes wait for the guest then.
    fn checked(&mut self, splits: &[Split]) -> bool {
        let [lo, hi] = commands::READ_BD_ADDR.to_le_bytes();
        let answer = splits.iter().find_map(|split| match split {
            Split::Packet {
                kind: h4::EVENT,
                bytes,
            } if byte(bytes, 0) == commands::COMMAND_COMPLETE
                && bytes.get(3..5) == Some(&[lo, hi]) =>
            {
                bytes.get(5..)
            }
            _ => None,
        });
        let (Some(answer), Some(shared)) = (answer, self.shared.as_mut()) else {
            return false;
        };
        let address = match answer {
            &[commands::SUCCESS, a, b, c, d, e, f] => Some([a, b, c, d, e, f]),
            _ => None,
        };
        if address.is_none() {
            self.unlink(Some("link let go: the arbiter gave no address"));
            return !self.pending.is_empty();
        }
        if shared.adapter.is_some_and(|had| Some(had) != address) {
            shared.other = true;
            if !std::mem::replace(&mut shared.told_other, true) {
                log::warn!(
                    target: "reims_vgpu_wireless",
                    "wireless: this computer's Bluetooth adapter is not the one this VM started \
                     with, so the VM's Bluetooth finds no devices, and keeps those paired: plug \
                     that adapter back in, or shut the VM down and start it again to use this one"
                );
            }
            self.unlink(Some("link let go: the host's adapter is another one"));
            return !self.pending.is_empty();
        }
        shared.other = false;
        match shared.standing {
            Standing::Checked => {
                shared.standing = Standing::Guests;
                if let Some(held) = shared.held.take() {
                    self.send_to_arbiter(&held);
                }
                !self.pending.is_empty()
            }
            Standing::Looked => {
                let told = shared.may_fail();
                if told {
                    shared.standing = Standing::Found;
                    self.counts.sharing.note("found again by a look", 0);
                    self.answer(&h4::event(commands::HARDWARE_ERROR, &[0]));
                }
                told
            }
            Standing::Guests | Standing::Found => false,
        }
    }

    /// The arbiter's event `bytes` (its code, length and parameters) as the guest gets it: its
    /// Command Complete for the read of claims the model kept its own answer to carries the two
    /// merged ([`sharing::merge`]); any other is the arbiter's.
    fn merged(&mut self, bytes: Vec<u8>) -> Vec<u8> {
        let code = byte(&bytes, 0);
        let complete = code == commands::COMMAND_COMPLETE;
        let status = code == commands::COMMAND_STATUS;
        // Command Status has its status before the count of commands and the opcode.
        let at = if status { 4 } else { 3 };
        let opcode = u16::from_le_bytes([byte(&bytes, at), byte(&bytes, at + 1)]);
        if let Some(shared) = self.shared.as_mut() {
            let ok = byte(&bytes, if status { 2 } else { 5 }) == commands::SUCCESS;
            match opcode {
                commands::INQUIRY if status && ok => shared.inquiring = true,
                commands::INQUIRY_CANCEL | commands::RESET if complete && ok => {
                    shared.inquiring = false;
                }
                _ if code == commands::INQUIRY_COMPLETE => shared.inquiring = false,
                _ => {}
            }
            let answered = |asked: &mut (u16, Vec<u8>)| (complete || status) && asked.0 == opcode;
            let _ = shared.asked.take_if(answered);
        }
        let mine = self.shared.as_mut().and_then(|s| {
            s.merging
                .take_if(|(o, _)| complete && *o == opcode)
                .map(|(_, returns)| returns)
        });
        if complete
            && opcode == commands::READ_BD_ADDR
            && let Some(&[commands::SUCCESS, a, b, c, d, e, f]) = bytes.get(5..)
        {
            // The guest's from here on, with the service or without.
            self.config.address = [a, b, c, d, e, f];
            self.controller.address = self.config.address;
            if let Some(shared) = self.shared.as_mut() {
                shared.adapter = Some(self.config.address);
            }
        }
        let Some(model) = mine else {
            let mut packet = vec![h4::EVENT];
            packet.extend_from_slice(&bytes);
            return packet;
        };
        let theirs = bytes.get(5..).unwrap_or(&[]);
        commands::complete(opcode, &sharing::merge(opcode, &model, theirs))
    }

    /// Link `generation` ended at the arbiter's side: where it was the device's, the device
    /// answers alone. Whether bytes wait for the guest then.
    fn link_ended(&mut self, generation: u64) -> bool {
        if !self.is_link(generation) {
            return false;
        }
        self.unlink(Some("link ended: the arbiter closed it"));
        !self.pending.is_empty()
    }
}

/// Byte `at` of `bytes`, 0 past them.
fn byte(bytes: &[u8], at: usize) -> u8 {
    bytes.get(at).copied().unwrap_or(0)
}
