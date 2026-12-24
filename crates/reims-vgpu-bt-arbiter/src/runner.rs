//! The arbiter over its ends as file descriptors, in one thread, until A dies (R8). The thread
//! waits in poll(2) on R's end, H's, G's, the guests' listening socket and a stop end, as long
//! as the arbiter's next deadline ([`Arbiter::deadline`]) lets it; it gives the arbiter each
//! end's bytes as they come and the time, and writes each end's packets as the end takes them.
//! At its start and after each turn it also gives the arbiter the random bytes it wants for the
//! key bridge's stand-ins ([`Arbiter::random_wanted`]), from the kernel's random source,
//! [`RANDOM_SOURCE`]. Where that source cannot be read, counted ([`RANDOM_UNREAD`]), the runner
//! reads it no more, and the arbiter makes no bridge, as its own count says.
//!
//! The arbiter's records of whose each peer's key is ([`crate::records`]) are kept in the file
//! [`Ends::records`] names, where one is given, so that a guest's pairings outlive A. At its
//! start the runner loads them from it. Where the file is absent, or could not be read as
//! records, counted ([`RECORDS_REPLACED`]), new records, hashing under a key of 16 random bytes,
//! take their place and are saved at once; where no random bytes came for them, counted
//! ([`RECORDS_UNKEPT`]), the records are kept for this run alone, in no file. After each turn
//! that changed them, and as A dies, the runner has them saved whole: to a new file beside the
//! old, which only the service's user may read or write, synced, renamed over the old, and its
//! directory synced, so that a crash or a power cut leaves the old records or the new. A save
//! that fails is counted ([`RECORDS_UNSAVED`]) and made again at their next change. The records
//! hold the guests' and the shared link keys whole: none of the file's bytes is ever logged.
//!
//! A thread of its own makes the saves (the module `saves`), so that no stack waits for the disk
//! but a guest that is given a stand-in key, for at most a second. The runner waits for every
//! save only once its ends closed, as A dies.
//!
//! Once the arbiter's init of R ended, that thread also writes how many advertising sets a guest
//! that uses them gets on R to the file [`Ends::guest_sets`] names, where one is given and it says
//! otherwise ([`chosen::guest_sets`]); where that fails, counted ([`SETS_UNSAVED`]), A runs on.
//!
//! G's end is one guest's stream at a time, each taken from the guests' listening UNIX socket
//! as the guest's controller model connects ([`Ends::guests`]), its model's first command
//! naming the guest's identity ([`Arbiter::attach_guest`]):
//! - a guest of a user other than the one whose guests are taken ([`Ends::guest_uid`]), as
//!   the kernel saw it at its connect, is taken and its stream closed at once, counted
//!   ([`GUEST_NOT_OWNER`]): the socket's own mode keeps such guests out, and this is the check
//!   behind it;
//! - a guest that connects while another is attached is taken and its stream closed at once,
//!   counted ([`GUEST_REFUSED`]);
//! - a guest's stream closing detaches it: its view of R resets as at its Reset, which no one
//!   hears ([`Arbiter::detach_guest`]), and the next guest is taken only once that Reset ended
//!   ([`Arbiter::guest_may_attach`]), so it finds a controller as at power-on and hears nothing
//!   of the last. It waits meanwhile in the socket's listen queue, which is the kernel's.
//!
//! Every end is non-blocking, so an end whose peer stops reading never holds the others: each
//! end has at most one packet partly written, and the next is taken from the arbiter's queue for
//! the end only once that one is written whole. The arbiter's queue for each end
//! ([`crate::arbiter::OUT_BYTES`]) is the one place packets wait; past it, a packet is dropped
//! whole and counted. One read takes at most [`READ_BYTES`].
//!
//! The runner ends, A dying, where:
//! - the stop end closes or is written to ([`Death::Stopped`]): A was told to stop, or whoever
//!   held the stop end died. A first ends every link R has and takes R off the air
//!   ([`Arbiter::end`]), for at most [`END_MS`], so that each peer hears its link end; past it,
//!   counted ([`LINKS_LEFT`]), the links left end with R's close, unannounced;
//! - no guest has been attached for [`Ends::idle_ms`], where one is given, and the host has no
//!   link on R ([`Death::Idle`]): the host's own stack can have R back without losing a device.
//!   A's end is then as where it is told to stop. A guest that connects meanwhile waits in the
//!   guests' socket, for the next A;
//! - the host switched its Bluetooth off ([`Death::SwitchedOff`], [`crate::switch`]): A's end is
//!   then as where it is told to stop, and the caller blocks R's own switch. Where H's switch can
//!   no longer be read, counted ([`SWITCH_UNREAD`]), A goes on without it;
//! - R's end closes or fails ([`Death::RealGone`]): R is gone;
//! - the arbiter's init finds R cannot be shared ([`Death::Refused`]).
//!
//! Its ends then close, as they do when A's process dies: H's and G's peers read their end's
//! close, as a stack whose controller went away, and the kernel releases R's user channel,
//! closing R and handing it back to its own stack, whose init resets R (its links end:
//! net/bluetooth/hci_sock.c:934-952, hci_sync.c:3873). H's end closing alone closes that end,
//! counted, and the arbiter goes on, the packets for it going nowhere.
//!
//! **H's end closes before R's**, whatever ends the runner ([`Ends`], `Ports`). H has R's address,
//! and the host's Bluetooth service, BlueZ, keeps one adapter of an address: where the kernel
//! hands R back while BlueZ still has H, it refuses R as a second one, H then goes, and the host
//! is left with no adapter until BlueZ starts again (read in BlueZ 5.87, src/adapter.c,
//! read_info_complete; seen once on a real adapter). The close of /dev/vhci removes H before it
//! returns (hci_vhci.c, vhci_release), so BlueZ is told of H's end before R's return, in that
//! order. Where the process is killed the kernel closes its files, the highest descriptor first
//! (fs/file.c, close_files; older kernels ran the puts it deferred in that order), so R's is
//! opened before H's.
//!
//! A write to H failing with ENXIO is H down, not gone: the kernel takes no packet into a
//! controller whose index is neither up nor initialising, as H's is while the host's stack has
//! it powered off, and vhci's write returns that error (read-from-code: hci_core.c:2884-2888 in
//! net/bluetooth, hci_vhci.c:518-530 and 555 in drivers/bluetooth). The packet is dropped,
//! counted ([`HOST_DOWN`]), the arbiter is told ([`Arbiter::host_down`]), and H's end stays
//! open, for the host's stack to power H on again.
//!
//! A write to an end whose peer closed fails with EPIPE where SIGPIPE is ignored, as the Rust
//! runtime ignores it in every Rust program.

use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::arbiter::{Arbiter, End};
use crate::chosen;
use crate::claims::Claims;
use crate::records::Records;
use crate::switch::Switch;

mod saves;

use saves::{HOLD_MS, Save, Saver, Writer};

/// The most bytes one read takes from an end: one of the longest H4 packets (an ACL packet's
/// kind byte, 4-byte header and 65535-byte payload: volume 4, part E, 5.4.2).
pub const READ_BYTES: usize = 1 + 4 + 0xffff;

/// The kind counted when H's end closes while A lives.
pub const HOST_CLOSED: &str = "H's end closed: the host's packets go nowhere";

/// The kind counted for each packet for H dropped because H is down: its write failed with
/// ENXIO.
pub const HOST_DOWN: &str = "a packet for H dropped: H is down";

/// The kind counted when G's end closes while A lives: its guest is detached.
pub const GUEST_CLOSED: &str = "G's end closed: its guest went, and its view resets for the next";

/// The kind counted for each guest of a user other than the one whose guests are taken, its
/// stream closed.
pub const GUEST_NOT_OWNER: &str = "a guest not of the socket's owner, refused: its stream closed";

/// The kind counted for each guest that connects while another is attached, its stream closed.
pub const GUEST_REFUSED: &str = "a guest past the one attached, refused: its stream closed";

/// The longest A's end waits for R to close its links, in milliseconds (INFERRED: a peer
/// answers a disconnect within its latency, some tenths of a second; one out of range never
/// does).
pub const END_MS: u64 = 2000;

/// The kind counted where A's end did not see every link of R's closed in time.
pub const LINKS_LEFT: &str = "R's links not all ended in time: left to R's close";

/// The kind counted where H's switch could not be read: the host's Bluetooth going off is no
/// longer seen.
pub const SWITCH_UNREAD: &str = "H's switch could not be read: not watched any more";

/// The kernel's random source, which the runner reads the arbiter's random bytes from.
pub const RANDOM_SOURCE: &str = "/dev/urandom";

/// The kind counted where the random source could not be opened or read: the runner reads it
/// no more.
pub const RANDOM_UNREAD: &str = "the random source could not be read: no random bytes after";

/// The kind counted where the records' file could not be read as records: new records replace
/// it.
pub const RECORDS_REPLACED: &str = "the records' file could not be read as records: replaced";

/// The kind counted where no random bytes came for new records: they are kept in no file.
pub const RECORDS_UNKEPT: &str = "no random bytes for new records: kept for this run alone";

/// The kind counted where the records could not be saved: they are saved again at their next
/// change.
pub const RECORDS_UNSAVED: &str = "the records could not be saved: tried again at the next change";

/// The kind counted where a guest's advertising sets could not be written down.
pub const SETS_UNSAVED: &str = "how many advertising sets a guest gets is not written down";

/// Why the runner ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Death {
    /// The stop end closed or was written to.
    Stopped,
    /// No guest was attached for as long as [`Ends::idle_ms`] says, and the host had no link.
    Idle,
    /// The host switched its Bluetooth off, H's switch among them: the caller, once R is back
    /// with the kernel, blocks R's.
    SwitchedOff,
    /// R's end closed or failed.
    RealGone,
    /// The arbiter's init found R could not be shared, for this reason ([`Arbiter::refused`]):
    /// the caller gives R back to the kernel.
    Refused(&'static str),
}

/// A's ends: R's user channel, H's controller, and the socket G's guests connect to. Dropped, H's
/// closes before R's, as the fields are in that order: see the module's documentation.
#[derive(Debug)]
pub struct Ends {
    /// H's.
    pub host: OwnedFd,
    /// R's.
    pub real: OwnedFd,
    /// The guests' listening socket: each guest's stream is G's end in turn.
    pub guests: UnixListener,
    /// The user whose guests alone are taken, the socket's owner ([`socket_owner`]), where one
    /// is given; else any user's are.
    pub guest_uid: Option<u32>,
    /// The file the arbiter's records are kept in from run to run, where one is given; else
    /// they are kept for this run alone.
    pub records: Option<PathBuf>,
    /// The file that says how many of R's advertising sets a guest gets, where one is given.
    pub guest_sets: Option<PathBuf>,
    /// How long A goes on with no guest attached before it ends, in milliseconds, where it is to;
    /// it goes on past that while the host has a link.
    pub idle_ms: Option<u64>,
    /// H's switch, where the host has one.
    pub switch: Option<Switch>,
}

/// One end: its file while it is open, and the packet being written to it, with how much of it
/// went.
struct Port {
    end: End,
    file: Option<File>,
    pending: Vec<u8>,
    sent: usize,
}

impl Port {
    /// `end`, open on `fd`, which is non-blocking, where one is given.
    fn new(end: End, fd: Option<OwnedFd>) -> Port {
        Port {
            end,
            file: fd.map(File::from),
            pending: Vec::new(),
            sent: 0,
        }
    }

    /// Whether a packet is partly written.
    fn writing(&self) -> bool {
        self.sent < self.pending.len()
    }

    /// Writes the end's packets until none waits or the end takes no more now ([`write_out`]):
    /// Err where the end failed.
    fn flush(&mut self, a: &mut Arbiter) -> io::Result<()> {
        let Some(file) = self.file.as_mut() else {
            while a.next_packet(self.end).is_some() {}
            return Ok(());
        };
        write_out(a, self.end, file, &mut self.pending, &mut self.sent)
    }

    /// One read into `buf`: the bytes read, None where none came now or the end is not open,
    /// Err where the end closed or failed.
    fn read<'b>(&mut self, buf: &'b mut [u8]) -> io::Result<Option<&'b [u8]>> {
        let Some(file) = self.file.as_mut() else {
            return Ok(None);
        };
        match file.read(buf) {
            Ok(0) => Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => Ok(buf.get(..n)),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// The end closed while A lives: its file closes, and what it had partly written goes.
    fn close(&mut self) {
        self.file = None;
        self.pending.clear();
        self.sent = 0;
    }
}

/// The runner's ends. Dropped, H's closes before R's, as the fields are in that order: see the
/// module's documentation.
struct Ports {
    host: Port,
    real: Port,
    guest: Port,
}

impl Ports {
    /// The ends in the order a turn serves them.
    fn each(&mut self) -> [&mut Port; 3] {
        [&mut self.real, &mut self.host, &mut self.guest]
    }
}

/// Runs `a` over `ends` until A dies: see the module's documentation. Err where poll itself
/// failed, or the guests' socket did, or the saves' thread could not be started.
pub fn run(a: &mut Arbiter, ends: Ends, stop: OwnedFd) -> io::Result<Death> {
    let writer = files(ends.records.clone(), ends.guest_sets.clone());
    run_saving(a, ends, stop, writer, HOLD_MS)
}

/// [`run`], `writer` making the saves, and a guest's packets held for one for at most `hold_ms`.
fn run_saving(
    a: &mut Arbiter,
    ends: Ends,
    stop: OwnedFd,
    writer: Writer,
    hold_ms: u64,
) -> io::Result<Death> {
    let mut random = File::open(RANDOM_SOURCE).ok();
    if random.is_none() {
        a.note(RANDOM_UNREAD);
    }
    let loaded = match ends.records.as_deref() {
        Some(path) => load_records(a, path, random.as_mut()),
        None => Loaded::Unkept,
    };
    let (keeps, new) = match loaded {
        Loaded::Unkept => (false, None),
        Loaded::Kept => (true, None),
        Loaded::New(bytes) => (true, Some(bytes)),
    };
    let sets = ends.guest_sets.is_some();
    let mut saver = if keeps || sets {
        Some(Saver::start(writer, keeps, new, sets, hold_ms)?)
    } else {
        None
    };
    let death = turns(a, ends, stop, &mut random, &mut saver);
    if let Some(saver) = saver {
        saver.finish(a);
    }
    death
}

/// The runner's turns over `ends` until A dies, `random` the random source while it can be
/// read, and `saver` what makes its saves, where it makes any: see [`run`].
fn turns(
    a: &mut Arbiter,
    ends: Ends,
    stop: OwnedFd,
    random: &mut Option<File>,
    saver: &mut Option<Saver>,
) -> io::Result<Death> {
    let start = origin();
    // Before any end is taken out of `ends`, which closes them in their order where this fails.
    ends.guests.set_nonblocking(true)?;
    nonblocking(&ends.host)?;
    nonblocking(&ends.real)?;
    let owner = ends.guest_uid;
    let idle = ends.idle_ms;
    let mut switch = ends.switch;
    // Since when no guest is attached, while none is.
    let mut alone: Option<u64> = None;
    let guests = ends.guests;
    let mut ports = Ports {
        host: Port::new(End::Host, Some(ends.host)),
        real: Port::new(End::Real, Some(ends.real)),
        guest: Port::new(End::Guest, None),
    };
    let mut buf = vec![0u8; READ_BYTES];
    // Why A ends and until when it waits for its links' ends, once it was told to stop.
    let mut ending: Option<(Death, u64)> = None;
    loop {
        if let Some(why) = a.refused() {
            return Ok(Death::Refused(why));
        }
        if let Some(source) = random.as_mut()
            && feed_random(a, source).is_err()
        {
            a.note(RANDOM_UNREAD);
            *random = None;
        }
        if let Some(saver) = saver.as_mut() {
            saver.turn(a, millis(start));
        }
        let held = saver.as_ref().and_then(Saver::held);
        for port in ports.each() {
            if port.end == End::Guest && port.file.is_some() && held.is_some() {
                continue;
            }
            if port.flush(a).is_err() {
                if port.end == End::Real {
                    return Ok(Death::RealGone);
                }
                closed(a, port);
            }
        }
        let now = millis(start);
        if let Some((death, by)) = ending {
            let all = a.ended();
            if !all && now >= by {
                a.note(LINKS_LEFT);
            }
            if all || now >= by {
                return Ok(death);
            }
        }
        let g = &ports.guest;
        alone = g.file.is_none().then(|| alone.unwrap_or(now));
        let leave = idle.zip(alone).map(|(ms, since)| since.saturating_add(ms));
        if ending.is_none() && leave.is_some_and(|at| now >= at) && a.host_links() == 0 {
            a.end();
            ending = Some((Death::Idle, now.saturating_add(END_MS)));
            continue;
        }
        // Past it, what R says next ends the host's last link: no time does.
        let leave = leave.filter(|at| *at > now);
        let times = [a.deadline(), ending.map(|(_, by)| by), leave, held];
        let timeout = times.into_iter().flatten().min().map_or(-1, |at| {
            let ms = at.saturating_sub(now);
            libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX)
        });
        // A guest is taken where it may attach, or to be refused while another is attached.
        let taking = ending.is_none() && (g.file.is_some() || a.guest_may_attach());
        let mut fds = [
            readable(stop.as_raw_fd(), ending.is_none()),
            poll_fd(&ports.real),
            poll_fd(&ports.host),
            if held.is_some() {
                listen_fd(g)
            } else {
                poll_fd(g)
            },
            saver
                .as_ref()
                .map_or(readable(-1, false), |s| readable(s.fd(), true)),
            switch
                .as_ref()
                .map_or(readable(-1, false), |s| readable(s.as_raw_fd(), true)),
            readable(guests.as_raw_fd(), taking),
        ];
        wait(&mut fds, timeout)?;
        let [stopped, ready @ .., saved, switched, arrived] = fds.map(|f| f.revents != 0);
        if stopped {
            a.end();
            ending = Some((Death::Stopped, millis(start).saturating_add(END_MS)));
        }
        if saved && let Some(saver) = saver.as_mut() {
            saver.ended(a);
        }
        if switched && let Some(s) = switch.as_mut() {
            match s.blocked() {
                Ok(true) => {
                    a.end();
                    let by = ending.map_or(millis(start).saturating_add(END_MS), |(_, by)| by);
                    ending = Some((Death::SwitchedOff, by));
                }
                Ok(false) => {}
                Err(_) => {
                    a.note(SWITCH_UNREAD);
                    switch = None;
                }
            }
        }
        for (port, ready) in ports.each().into_iter().zip(ready) {
            if !ready {
                continue;
            }
            match port.read(&mut buf) {
                Ok(Some(bytes)) => a.input(port.end, bytes),
                Ok(None) => {}
                Err(_) if port.end == End::Real => return Ok(Death::RealGone),
                Err(_) => closed(a, port),
            }
        }
        if arrived && ending.is_none() {
            take(a, &mut ports.guest, &guests, owner)?;
        }
        a.at(millis(start));
    }
}

/// Writes `end`'s packets to `out` until none waits or `out` takes no more now, `pending` the
/// packet being written and `sent` how much of it went: Err where `out` failed. Where `end` is
/// H and the write fails with ENXIO, H is down: the packet is dropped, counted, and the arbiter
/// told, and the writes go on.
fn write_out(
    a: &mut Arbiter,
    end: End,
    out: &mut impl Write,
    pending: &mut Vec<u8>,
    sent: &mut usize,
) -> io::Result<()> {
    loop {
        if *sent >= pending.len() {
            let Some(packet) = a.next_packet(end) else {
                return Ok(());
            };
            *pending = packet;
            *sent = 0;
        }
        let rest = pending.get(*sent..).unwrap_or(&[]);
        match out.write(rest) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => *sent = sent.saturating_add(n),
            Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if end == End::Host && e.raw_os_error() == Some(libc::ENXIO) => {
                *sent = pending.len();
                a.note(HOST_DOWN);
                a.host_down();
            }
            Err(e) => return Err(e),
        }
    }
}

/// Gives `a` the random bytes it wants ([`Arbiter::random_wanted`]) from `source`: Err where
/// the source could not give them all.
pub(crate) fn feed_random(a: &mut Arbiter, source: &mut impl Read) -> io::Result<()> {
    let wanted = a.random_wanted();
    if wanted == 0 {
        return Ok(());
    }
    let mut bytes = vec![0; wanted];
    source.read_exact(&mut bytes)?;
    a.give_random(&bytes);
    Ok(())
}

/// What [`load_records`] found.
#[derive(Debug, PartialEq, Eq)]
enum Loaded {
    /// The file's records.
    Kept,
    /// New records, whose bytes are to be saved at once.
    New(Vec<u8>),
    /// Records kept for this run alone.
    Unkept,
}

/// Loads `a`'s records from the file at `path`, at the runner's start. Where the file is absent,
/// or could not be read as records (counted), new records made from 16 of `random`'s bytes take
/// their place. Where no random bytes came for them, counted, the records are kept for this run
/// alone.
fn load_records(a: &mut Arbiter, path: &Path, random: Option<&mut impl Read>) -> Loaded {
    match fs::read(path) {
        Ok(bytes) => {
            if let Ok(records) = Records::from_bytes(&bytes) {
                a.load_records(records);
                return Loaded::Kept;
            }
            a.note(RECORDS_REPLACED);
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(_) => a.note(RECORDS_REPLACED),
    }
    let mut seed = [0u8; 16];
    if random.is_none_or(|source| source.read_exact(&mut seed).is_err()) {
        a.note(RECORDS_UNKEPT);
        return Loaded::Unkept;
    }
    a.load_records(Records::new(seed));
    Loaded::New(a.records().to_bytes())
}

/// What makes the saves: the records to the file at `records`, readable and writable by the
/// service's user alone, and how many sets a guest gets to the one at `sets`. Nothing is asked of
/// it where no file is named.
fn files(records: Option<PathBuf>, sets: Option<PathBuf>) -> Writer {
    Box::new(move |save| match (save, &records, &sets) {
        (Save::Records(bytes), Some(path), _) => write_whole(path, &bytes, 0o600),
        (Save::Sets(known), _, Some(path)) => save_guest_sets(&known, path),
        _ => Ok(()),
    })
}

/// Writes how many advertising sets a guest that uses them gets on R, `known`, to the file at
/// `path`, where it does not say so already; nothing where R gave no address. It is 0 wherever such
/// a guest is not told of LE Extended Advertising ([`Claims::guest_sets`]).
fn save_guest_sets(known: &Claims, path: &Path) -> io::Result<()> {
    let text = chosen::guest_sets(known.address, known.guest_sets());
    let says = fs::read(path).is_ok_and(|bytes| bytes == text.as_bytes());
    if says || !chosen::is_address(known.address) {
        return Ok(());
    }
    write_whole(path, text.as_bytes(), 0o644)
}

/// Writes `bytes` over the file at `path`, whole or not at all: to a new file beside it of the
/// permissions `mode`, synced, then renamed over it, and its directory synced.
pub fn write_whole(path: &Path, bytes: &[u8], mode: u32) -> io::Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(".new");
    let new = PathBuf::from(name);
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(mode)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&new)?;
    file.set_permissions(Permissions::from_mode(mode))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&new, path)?;
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
    File::open(dir.unwrap_or(Path::new(".")))?.sync_all()
}

/// A guest connected: its stream is G's end where no guest is attached and it is of `owner`'s
/// where one is given, else it closes, counted. Where the last guest went since the wait began
/// and its view still resets, the guest is left in the listen queue until it may attach. Err
/// where the guests' socket failed.
fn take(
    a: &mut Arbiter,
    g: &mut Port,
    guests: &UnixListener,
    owner: Option<u32>,
) -> io::Result<()> {
    if g.file.is_none() && !a.guest_may_attach() {
        return Ok(());
    }
    let stream = match guests.accept() {
        Ok((stream, _)) => stream,
        Err(e) if none_waits(e.kind()) => return Ok(()),
        Err(e) => return Err(e),
    };
    if owner.is_some_and(|uid| peer_uid(&stream).ok() != Some(uid)) {
        a.note(GUEST_NOT_OWNER);
    } else if g.file.is_some() || stream.set_nonblocking(true).is_err() {
        a.note(GUEST_REFUSED);
    } else {
        g.file = Some(File::from(OwnedFd::from(stream)));
        a.attach_guest();
    }
    Ok(())
}

/// The user that owns the file `listener` is bound at: under the service's socket unit,
/// SocketUser=, the user whose guests are taken ([`Ends::guest_uid`]). Err where it is bound at
/// no path, or the file cannot be read.
pub fn socket_owner(listener: &UnixListener) -> io::Result<u32> {
    let at = listener.local_addr()?;
    let path = at.as_pathname().ok_or(ErrorKind::InvalidInput)?;
    Ok(fs::metadata(path)?.uid())
}

/// The user of the process at `stream`'s other end, as the kernel saw it at its connect.
#[cfg(target_os = "linux")]
fn peer_uid(stream: &UnixStream) -> io::Result<u32> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let size = std::mem::size_of::<libc::ucred>();
    let mut len = libc::socklen_t::try_from(size).map_err(|_| ErrorKind::InvalidInput)?;
    let out = (&raw mut cred).cast::<libc::c_void>();
    // SAFETY: `out` points at `cred`, a live ucred of `len` bytes for the whole call, of which
    // getsockopt writes at most `len` bytes, and `len` is a live socklen_t it writes back;
    // `stream` keeps its descriptor open for the whole call.
    let r = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            out,
            &raw mut len,
        )
    };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(cred.uid)
}

/// The user of the process at `stream`'s other end, as the kernel saw it at its connect.
#[cfg(not(target_os = "linux"))]
fn peer_uid(stream: &UnixStream) -> io::Result<u32> {
    let (mut uid, mut gid) = (0, 0);
    // SAFETY: `uid` and `gid` are live for the whole call, which writes one uid_t to the first
    // and one gid_t to the second, and `stream` keeps its descriptor open for it.
    let r = unsafe { libc::getpeereid(stream.as_raw_fd(), &raw mut uid, &raw mut gid) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(uid)
}

/// Whether an accept that failed with `kind` found no guest waiting now: it went before it was
/// taken, or a signal came.
fn none_waits(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::WouldBlock | ErrorKind::ConnectionAborted | ErrorKind::Interrupted
    )
}

/// H's or G's end closed while A lives: counted. H's packets go nowhere after; G's guest is
/// detached, its view reset for the next ([`Arbiter::detach_guest`]).
fn closed(a: &mut Arbiter, port: &mut Port) {
    if port.file.is_some() {
        match port.end {
            End::Host => a.note(HOST_CLOSED),
            End::Real | End::Guest => {
                a.note(GUEST_CLOSED);
                a.detach_guest();
            }
        }
    }
    port.close();
}

/// The instant the runner's clock counts from: the arbiter's time ([`Arbiter::at`]) is the
/// milliseconds since it.
#[expect(
    clippy::disallowed_methods,
    reason = "the runner gives the arbiter its time: std's clock, read once, is its origin"
)]
fn origin() -> Instant {
    Instant::now()
}

/// The milliseconds since `start`.
fn millis(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// What poll waits for on `port`: its bytes, and room to write where a packet is partly
/// written; nothing while it is not open.
fn poll_fd(port: &Port) -> libc::pollfd {
    let Some(file) = port.file.as_ref() else {
        return readable(-1, false);
    };
    let mut events = libc::POLLIN;
    if port.writing() {
        events |= libc::POLLOUT;
    }
    libc::pollfd {
        fd: file.as_raw_fd(),
        events,
        revents: 0,
    }
}

/// What poll waits for on `port` while its packets are held: its bytes alone.
fn listen_fd(port: &Port) -> libc::pollfd {
    let fd = port.file.as_ref().map_or(-1, AsRawFd::as_raw_fd);
    readable(fd, true)
}

/// What poll waits for on `fd`: its bytes where `on`, else nothing.
fn readable(fd: RawFd, on: bool) -> libc::pollfd {
    libc::pollfd {
        fd: if on { fd } else { -1 },
        events: libc::POLLIN,
        revents: 0,
    }
}

/// Waits in poll(2) on `fds` for at most `timeout` milliseconds (-1: no limit). A signal ends
/// the wait as a timeout does.
fn wait(fds: &mut [libc::pollfd], timeout: libc::c_int) -> io::Result<()> {
    let n = libc::nfds_t::try_from(fds.len()).map_err(|_| ErrorKind::InvalidInput)?;
    // SAFETY: `fds` is an exclusively borrowed slice of `n` initialised pollfd structs, alive
    // for the whole call; poll reads their fd and events and writes their revents, and nothing
    // past them. A negative fd is one poll skips.
    let r = unsafe { libc::poll(fds.as_mut_ptr(), n, timeout) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.kind() != ErrorKind::Interrupted {
            return Err(e);
        }
    }
    Ok(())
}

/// Makes `fd` non-blocking: its other file status flags (append, async I/O, direct I/O) are
/// cleared, none of which A's ends use.
fn nonblocking(fd: &OwnedFd) -> io::Result<()> {
    // SAFETY: fcntl's F_SETFL takes an int and no pointer, and `fd` owns its descriptor and
    // keeps it open for the whole call.
    let r = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
