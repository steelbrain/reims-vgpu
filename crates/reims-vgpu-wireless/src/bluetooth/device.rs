//! The device: the H4 framer, the controller and the bytes waiting for the guest, behind one
//! lock, with the counts the host has the device log; and, where it shares the host's adapter,
//! its link to the arbiter ([`super::sharing`]).

use std::collections::{BTreeSet, VecDeque};
#[cfg(unix)]
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::net::Shutdown;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::sync::Arc;
#[cfg(unix)]
use std::thread::{self, JoinHandle};
#[cfg(unix)]
use std::time::Duration;

use parking_lot::Mutex;
#[cfg(unix)]
use parking_lot::MutexGuard;

use super::commands::{self, Controller, Effect};
use super::h4::{self, Framer, Packet};
#[cfg(unix)]
use super::h4::{Limits, Split, Splitter};
use super::sharing::Sharing;
#[cfg(unix)]
use super::sharing::{self, Host};
use crate::requests::Requests;

/// The most bytes the controller keeps waiting for the guest. Past it, a new answer is dropped
/// whole and counted, so a guest that stops reading cannot grow the device without bound.
pub const MAX_PENDING: usize = 0x1_0000;

/// What the device is made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The controller's address.
    pub address: [u8; 6],
}

/// The most bytes a link's thread reads from the arbiter at once.
#[cfg(unix)]
const LINK_READ: usize = 4096;

/// The device.
pub struct Device {
    inner: Arc<Mutex<Inner>>,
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
#[derive(Debug)]
struct Inner {
    config: Config,
    framer: Framer,
    controller: Controller,
    /// The controller's bytes the guest has not read yet.
    pending: VecDeque<u8>,
    counts: Counts,
    /// The commands that write a setting the model has one value of, sent so far, each logged
    /// at its first with the value the host sent.
    settings: BTreeSet<u16>,
    /// The pages of Read Local Extended Features asked so far, each logged at its first with the
    /// bytes answered.
    features_pages: BTreeSet<u8>,
    /// The commands the model does not know, asked so far, each logged at its first.
    asked: BTreeSet<u16>,
    /// Where the device shares the host's adapter: its link to the arbiter.
    #[cfg(unix)]
    shared: Option<Shared>,
}

/// The device's side of its link to the arbiter ([`super::sharing`]).
#[cfg(unix)]
#[derive(Debug)]
struct Shared {
    sharing: Sharing,
    /// The link, while it is up.
    link: Option<UnixStream>,
    /// The link that is up, by number: a link's thread hands on what it reads only while its
    /// link is the device's.
    generation: u64,
    /// The guest's packets while linked, each split whole, an ACL packet's payload with it.
    splitter: Splitter,
    /// The model's own answer to the guest's read of claims the arbiter answers next, to merge
    /// with the arbiter's ([`sharing::merge`]): one at a time, as the guest has one command
    /// credit.
    merging: Option<(u16, Vec<u8>)>,
    /// The last link's thread: one at a time, as a new link waits for the last one's thread
    /// first, and so does the device's release.
    reader: Option<JoinHandle<()>>,
}

impl Device {
    /// A device as the controller comes out of power-on.
    pub fn new(config: Config) -> Device {
        Device {
            inner: Arc::new(Mutex::new(Inner {
                config,
                framer: Framer::default(),
                controller: Controller::new(config.address),
                pending: VecDeque::new(),
                counts: Counts::default(),
                settings: BTreeSet::new(),
                features_pages: BTreeSet::new(),
                asked: BTreeSet::new(),
                #[cfg(unix)]
                shared: None,
            })),
        }
    }

    /// A device as the controller comes out of power-on that shares the host's adapter: linked
    /// to the arbiter where it listens, as at each power-on ([`super::sharing`]). Off Unix, no
    /// arbiter runs, and the device answers alone.
    pub fn sharing(config: Config, sharing: Sharing) -> Device {
        let device = Device::new(config);
        #[cfg(unix)]
        {
            let mut inner = device.inner.lock();
            inner.shared = Some(Shared {
                sharing,
                link: None,
                generation: 0,
                splitter: Splitter::new(Limits::SPEC),
                merging: None,
                reader: None,
            });
            device.link(&mut inner);
        }
        #[cfg(not(unix))]
        drop(sharing);
        device
    }

    /// The bytes the guest's driver sent on the line, in order. The controller's answers to the
    /// packets they end wait for [`Device::read`].
    pub fn write(&self, bytes: &[u8]) {
        let mut inner = self.inner.lock();
        #[cfg(unix)]
        if inner.splitting() {
            return inner.write_linked(bytes);
        }
        let packets = inner.framer.feed(bytes);
        for packet in packets {
            inner.packet(packet);
        }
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
        let mut inner = self.inner.lock();
        inner.power_on();
        #[cfg(unix)]
        self.link(&mut inner);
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
                log::info!(target: "reims_vgpu_wireless", "{line}");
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

    /// Links to the arbiter where the device shares the host's adapter and the arbiter listens:
    /// a new link, once the last one's thread ended, names the guest's identity first, and its
    /// thread hands on what the arbiter sends. Where nothing listens, the device answers alone.
    /// The last link was let go (its socket shut down, which wakes its thread's read at once):
    /// its thread is waited for with the device's lock let go, as it takes the lock once more to
    /// find its link gone.
    #[cfg(unix)]
    fn link(&self, inner: &mut MutexGuard<'_, Inner>) {
        loop {
            let Some(shared) = inner.shared.as_mut() else {
                return;
            };
            if shared.link.is_some() {
                // Another call linked while the lock was let go.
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
        let wait = Duration::from_millis(sharing::WRITE_WAIT_MS);
        let made = UnixStream::connect(&shared.sharing.socket).and_then(|stream| {
            stream.set_write_timeout(Some(wait))?;
            let reading = stream.try_clone()?;
            Ok((stream, reading))
        });
        let Ok((stream, reading)) = made else {
            return inner.counts.sharing.note("no arbiter listening", 0);
        };
        shared.generation = shared.generation.wrapping_add(1);
        let generation = shared.generation;
        let host = Arc::clone(&shared.sharing.host);
        let device = Arc::clone(&self.inner);
        #[expect(
            clippy::disallowed_types,
            reason = "no driver runs on it: it reads the arbiter's socket"
        )]
        let spawned = thread::Builder::new()
            .name("reims-vgpu.bluetooth-arbiter".into())
            .spawn(move || read_link(&device, reading, generation, &*host));
        let Ok(reader) = spawned else {
            let _ = stream.shutdown(Shutdown::Both);
            return inner.counts.sharing.note("no thread for the link", 0);
        };
        shared.reader = Some(reader);
        shared.link = Some(stream);
        shared.splitter = Splitter::new(Limits::SPEC);
        shared.merging = None;
        let hello = sharing::hello(shared.sharing.identity);
        if inner.send_to_arbiter(&hello) {
            inner.counts.sharing.note("linked", 0);
        }
    }
}

/// Lets the arbiter's link go, and waits for its thread: nothing is handed on, and the host is
/// not called, after the device is released.
impl Drop for Device {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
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

/// A link's thread: it waits on the link's read alone, and takes the device's lock only to hand
/// on what it read, while the link (number `generation`) is the device's, the host then told of
/// each read that brought some; at the link's end, the device answers alone. Letting the link go
/// shuts its socket down, which ends a read at once, so the thread then ends.
#[cfg(unix)]
fn read_link(device: &Mutex<Inner>, mut stream: UnixStream, generation: u64, host: &dyn Host) {
    let mut splitter = Splitter::new(Limits::SPEC);
    let mut buf = vec![0u8; LINK_READ];
    loop {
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
    device.lock().link_ended(generation);
}

impl Inner {
    /// Answers one packet the host sent.
    fn packet(&mut self, packet: Packet) {
        match packet {
            Packet::Command { opcode, params } => self.command(opcode, &params),
            Packet::Skipped { kind, len } => {
                let name = match kind {
                    h4::ACL => "ACL data from the host".to_owned(),
                    h4::SCO => "SCO data from the host".to_owned(),
                    h4::ISO => "ISO data from the host".to_owned(),
                    h4::EVENT => "an event from the host".to_owned(),
                    k => format!("packet kind 0x{k:02x}"),
                };
                self.counts.other.note(&name, len);
            }
            Packet::Unframed(b) => {
                self.counts
                    .other
                    .note(&format!("unframed byte 0x{b:02x}"), 1);
            }
        }
    }

    /// Answers one command, counts it, and does what answering it did.
    fn command(&mut self, opcode: u16, params: &[u8]) {
        self.counts
            .commands
            .note(&format!("command 0x{opcode:04x}"), params.len());
        let (returns, effect) = self.controller.command(opcode, params);
        self.answer(&commands::complete(opcode, &returns));
        match effect {
            Effect::None => {}
            Effect::Unknown => {
                if self.asked.insert(opcode) {
                    log::info!(target: "reims_vgpu_wireless", "{}", unknown_line(opcode, params));
                }
            }
            Effect::Reset => self.counts.resets.note("HCI Reset", 0),
            Effect::Setting(value) => {
                if self.settings.insert(opcode) {
                    log::info!(
                        target: "reims_vgpu_wireless",
                        "wireless: bluetooth command 0x{opcode:04x} sent 0x{value:02x}; answered status 0x{:02x}",
                        returns.first().copied().unwrap_or(0)
                    );
                }
            }
            Effect::FeaturesPage(page) => {
                if self.features_pages.insert(page) {
                    log::info!(
                        target: "reims_vgpu_wireless",
                        "{}",
                        answer_line(opcode, params, &returns)
                    );
                }
            }
        }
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
    /// configured address, and no link to the arbiter (the device links again after). Counted.
    fn power_on(&mut self) {
        self.controller = Controller::new(self.config.address);
        self.framer = Framer::default();
        self.pending.clear();
        self.counts.resets.note("power-on reset", 0);
        #[cfg(unix)]
        {
            self.unlink(None);
            if let Some(shared) = self.shared.as_mut() {
                shared.splitter = Splitter::new(Limits::SPEC);
            }
        }
    }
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
    let shown = &params[..params.len().min(LOGGED_BYTES)];
    let shown: Vec<String> = shown.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "wireless: bluetooth command 0x{opcode:04x} is not known: sent {}",
        shown.join(" ")
    )
}

/// The device while it shares the host's adapter ([`super::sharing`]).
#[cfg(unix)]
impl Inner {
    /// Whether the guest's bytes go through the link's splitter: while a link is up, and after
    /// it goes until the packet the splitter is in ends, so that the model's framer starts at a
    /// packet's start.
    fn splitting(&self) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|s| s.link.is_some() || !s.splitter.idle())
    }

    /// The guest's bytes while linked: the commands [`sharing::forwards`] names and the ACL and
    /// SCO data go to the arbiter, and the model answers the rest as it does alone. A command
    /// that cannot go, the link failing or gone, is answered alone, and data dropped as without
    /// a link.
    fn write_linked(&mut self, bytes: &[u8]) {
        let Some(shared) = self.shared.as_mut() else {
            return;
        };
        let splits = shared.splitter.feed(bytes);
        for split in splits {
            match split {
                Split::Packet {
                    kind: h4::COMMAND,
                    bytes,
                } => {
                    let opcode = u16::from_le_bytes([byte(&bytes, 0), byte(&bytes, 1)]);
                    let params = bytes.get(3..).unwrap_or(&[]);
                    let sent = sharing::forwards(opcode) && self.forward(opcode, params, &bytes);
                    if !sent {
                        self.command(opcode, params);
                    }
                }
                Split::Packet {
                    kind: kind @ (h4::ACL | h4::SCO),
                    bytes,
                } => {
                    let mut packet = vec![kind];
                    packet.extend_from_slice(&bytes);
                    let (sent, dropped) = if kind == h4::ACL {
                        ("ACL data to the arbiter", "ACL data from the host")
                    } else {
                        ("SCO data to the arbiter", "SCO data from the host")
                    };
                    if self.send_to_arbiter(&packet) {
                        self.counts.sharing.note(sent, bytes.len());
                    } else {
                        self.counts.other.note(dropped, bytes.len());
                    }
                }
                Split::Packet { kind, bytes } => {
                    let len = bytes.len();
                    self.packet(Packet::Skipped { kind, len });
                }
                Split::Oversize { kind, .. } => {
                    let name = format!("packet kind 0x{kind:02x} past its limit");
                    self.counts.other.note(&name, 0);
                }
                Split::Unframed(b) => self.packet(Packet::Unframed(b)),
            }
        }
    }

    /// The guest's command `opcode`, with `params` and its whole H4 bytes `raw`, to the
    /// arbiter, counted as the model's are: its HCI Reset resets the model's own state too, its
    /// writes of what the model's page 1 of the extended features is made from are kept by the
    /// model too ([`sharing::mirrored`]), and its read of claims keeps the model's own answer to
    /// merge with the arbiter's. Whether it went.
    fn forward(&mut self, opcode: u16, params: &[u8], raw: &[u8]) -> bool {
        let mut packet = vec![h4::COMMAND];
        packet.extend_from_slice(raw);
        if !self.send_to_arbiter(&packet) {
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
        true
    }

    /// Sends `packet` to the arbiter: whether it went. A link that fails is let go, and the
    /// device answers alone from then on.
    fn send_to_arbiter(&mut self, packet: &[u8]) -> bool {
        let Some(link) = self.shared.as_mut().and_then(|s| s.link.as_mut()) else {
            return false;
        };
        if link.write_all(packet).is_ok() {
            return true;
        }
        self.unlink(Some("link let go: the arbiter took no more"));
        false
    }

    /// The link to the arbiter goes, counted as `why` where one was up; the model answers alone
    /// until it links again.
    fn unlink(&mut self, why: Option<&str>) {
        let Some(shared) = self.shared.as_mut() else {
            return;
        };
        let Some(link) = shared.link.take() else {
            return;
        };
        let _ = link.shutdown(Shutdown::Both);
        shared.generation = shared.generation.wrapping_add(1);
        shared.merging = None;
        if let Some(why) = why {
            self.counts.sharing.note(why, 0);
        }
    }

    /// Whether link `generation` is up and the device's.
    fn is_link(&self, generation: u64) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|s| s.link.is_some() && s.generation == generation)
    }

    /// What link `generation`'s thread read: handed on to the guest while that link is the
    /// device's. Whether any came for the guest, or None where the link is not the device's.
    fn hand_on(&mut self, generation: u64, splits: Vec<Split>) -> Option<bool> {
        if !self.is_link(generation) {
            return None;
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
        Some(came)
    }

    /// The arbiter's event `bytes` (its code, length and parameters) as the guest gets it: its
    /// Command Complete for the read of claims the model kept its own answer to carries the two
    /// merged ([`sharing::merge`]); any other is the arbiter's.
    fn merged(&mut self, bytes: Vec<u8>) -> Vec<u8> {
        let complete = byte(&bytes, 0) == commands::COMMAND_COMPLETE;
        let opcode = u16::from_le_bytes([byte(&bytes, 3), byte(&bytes, 4)]);
        let mine = self.shared.as_mut().and_then(|s| {
            s.merging
                .take_if(|(o, _)| complete && *o == opcode)
                .map(|(_, returns)| returns)
        });
        let Some(model) = mine else {
            let mut packet = vec![h4::EVENT];
            packet.extend_from_slice(&bytes);
            return packet;
        };
        let theirs = bytes.get(5..).unwrap_or(&[]);
        commands::complete(opcode, &sharing::merge(opcode, &model, theirs))
    }

    /// Link `generation` ended at the arbiter's side: where it was the device's, the device
    /// answers alone.
    fn link_ended(&mut self, generation: u64) {
        if self.is_link(generation) {
            self.unlink(Some("link ended: the arbiter closed it"));
        }
    }
}

/// Byte `at` of `bytes`, 0 past them.
#[cfg(unix)]
fn byte(bytes: &[u8], at: usize) -> u8 {
    bytes.get(at).copied().unwrap_or(0)
}

/// The line the device logs for a command whose answer it logs in full: the opcode, the
/// parameter bytes the host sent and the return parameters answered, status first, in hex.
pub(super) fn answer_line(opcode: u16, params: &[u8], returns: &[u8]) -> String {
    let hex = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!(
        "wireless: bluetooth command 0x{opcode:04x} sent {}; answered {}",
        hex(params),
        hex(returns)
    )
}
