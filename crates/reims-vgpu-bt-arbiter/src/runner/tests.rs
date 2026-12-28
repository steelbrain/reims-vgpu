//! The runner over socketpairs and a listening socket: R's side runs the virtual controller in
//! a thread of its own, A runs in another, and the test plays H and each guest. Every wait has
//! a deadline, which real time bounds.
#![expect(
    clippy::disallowed_methods,
    reason = "a wait's deadline is real time, which is what it bounds"
)]

use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

use reims_vgpu_wireless::bluetooth::h4::{Limits, Split, Splitter};
use reims_vgpu_wireless::bluetooth::sharing;

use super::saves::{HELD_LONG, HOLD_MS, Save, Saver, Writer};
use super::{
    Death, Ends, GUEST_CLOSED, GUEST_NOT_OWNER, GUEST_REFUSED, HOST_DOWN, LINKS_LEFT, Loaded,
    RANDOM_UNREAD, RECORDS_REPLACED, RECORDS_UNSAVED, SETS_UNSAVED, SWITCH_UNREAD, files,
    load_records, run_saving, save_guest_sets, socket_owner, write_out,
};
use crate::arbiter::{Arbiter, Config, End, Stack};
use crate::chosen;
use crate::claims::Claims;
use crate::hci::{self, Command, Event};
use crate::records::{LinkKey, Records, Shared};
use crate::rig::{Rig, create_connection};
use crate::switch::{self, Switch};
use crate::virt::bredr::Classic;
use crate::virt::{Caps, Peer, Virt};

/// How long a test waits for what it waits on before it fails: no test waits it out, and a save
/// that goes before the awaited one syncs a real disk, which a busy machine's took 10 s over.
const PATIENCE: Duration = Duration::from_secs(120);

/// A peer on the air, over LE.
const KEYBOARD: [u8; 6] = [0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xc6];
/// The guest's identity: a static random address.
const GUEST: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
/// Peers over BR/EDR.
const HEADSET: [u8; 6] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16];
const SPEAKER: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26];

/// A stack's side of its end: the stream, the packets split from it, and the events among them
/// that no wait took yet.
struct Side {
    stream: UnixStream,
    split: Splitter,
    heard: VecDeque<Event>,
}

impl Side {
    /// `stream`, read in short waits.
    fn new(stream: UnixStream) -> Side {
        let set = stream.set_read_timeout(Some(Duration::from_millis(20)));
        // macOS refuses it, EINVAL, on a stream whose other end is closed: no read waits there.
        let closed =
            |e: &std::io::Error| cfg!(target_os = "macos") && e.kind() == ErrorKind::InvalidInput;
        assert!(set.as_ref().err().is_none_or(closed), "{set:?}");
        Side {
            stream,
            split: Splitter::new(Limits::SPEC),
            heard: VecDeque::new(),
        }
    }

    /// Sends the command `opcode` with `params`.
    fn send(&mut self, opcode: u16, params: &[u8]) {
        let command = Command {
            opcode,
            params: params.to_vec(),
        };
        self.stream.write_all(&command.h4()).unwrap();
    }

    /// Reads events until `want` takes one, failing with `what` where none comes in time or
    /// the end closes.
    fn until(&mut self, what: &str, mut want: impl FnMut(&Event) -> bool) {
        let deadline = Instant::now() + PATIENCE;
        loop {
            while let Some(e) = self.heard.pop_front() {
                if want(&e) {
                    return;
                }
            }
            assert!(
                Instant::now() < deadline,
                "{what}: none within {PATIENCE:?}"
            );
            self.hear(what);
        }
    }

    /// Reads the events that are there, or that one short wait brings: whether any bytes came.
    /// Fails with `what` where the end closed.
    fn hear(&mut self, what: &str) -> bool {
        let mut buf = [0u8; 4096];
        let n = match self.stream.read(&mut buf) {
            Ok(0) => panic!("{what}: the end closed"),
            Ok(n) => n,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return false;
            }
            Err(e) => panic!("{what}: {e}"),
        };
        for split in self.split.feed(&buf[..n]) {
            if let Split::Packet { kind, bytes } = split
                && kind == hci::EVENT
            {
                self.heard.push_back(Event::parse(&bytes));
            }
        }
        true
    }

    /// Waits for the answer to `opcode`.
    fn answer(&mut self, opcode: u16) {
        self.until(&format!("the answer to {opcode:#06x}"), |e| {
            let at = match e.code {
                hci::COMMAND_COMPLETE => 1,
                hci::COMMAND_STATUS => 2,
                _ => return false,
            };
            hci::u16_at(&e.params, at) == opcode
        });
    }

    /// The next event, failing with `what` where none comes in time.
    fn next(&mut self, what: &str) -> Event {
        let mut next = None;
        self.until(what, |e| {
            next = Some(e.clone());
            true
        });
        next.unwrap()
    }

    /// Reads until the end closes, failing with `what` where it does not in time.
    fn closes(&mut self, what: &str) {
        let deadline = Instant::now() + PATIENCE;
        let mut buf = [0u8; 4096];
        while Instant::now() < deadline {
            match self.stream.read(&mut buf) {
                Ok(0) => return,
                Ok(_) => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(_) => return,
            }
        }
        panic!("{what}: not closed within {PATIENCE:?}");
    }
}

/// How A ended, and A.
type Ran = (std::io::Result<Death>, Arbiter);

/// A running in a thread of its own over socketpairs, R's side the virtual controller in
/// another, and the test's sides of H's end, the guests' socket and the stop end.
struct Running {
    host: Side,
    guests: Socket,
    stop: UnixStream,
    /// R's side, to close it.
    r: UnixStream,
    runner: JoinHandle<Ran>,
    /// Told, once R's side read its end's close, how many links R had then and how many once
    /// released.
    r_ended: mpsc::Receiver<(usize, usize)>,
}

/// The guests' socket's path, removed with it.
struct Socket(PathBuf);

/// The sockets this process made.
static SOCKETS: AtomicUsize = AtomicUsize::new(0);

impl Socket {
    /// A new socket's path, the test's alone.
    fn new() -> Socket {
        let n = SOCKETS.fetch_add(1, Ordering::Relaxed);
        let name = format!("rvg-bt-guests-{}-{n}", std::process::id());
        let path = crate::test_socket::path(&name);
        let _ = std::fs::remove_file(&path);
        Socket(path)
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A directory of the test's own, removed with what it holds.
struct Dir(PathBuf);

/// The directories this process made.
static DIRS: AtomicUsize = AtomicUsize::new(0);

impl Dir {
    /// A new, empty directory.
    fn new() -> Dir {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let name = format!("rvg-bt-records-{}-{n}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Dir(path)
    }

    /// The records' file's path in it.
    fn records(&self) -> PathBuf {
        self.0.join("classic-keys")
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Running {
    /// A guest connects.
    fn guest(&self) -> Side {
        Side::new(UnixStream::connect(&self.guests.0).unwrap())
    }

    /// A guest connects and is attached: its command is answered.
    fn attached(&self) -> Side {
        let mut guest = self.guest();
        guest.send(0x1001, &[]);
        guest.answer(0x1001);
        guest
    }
}

/// R's side: `virt` over `stream`, its radio a round each read's wait, until R's end closes;
/// R is then released, as the kernel releases it. A command of the opcode `deaf` never reaches
/// it, where one is given.
fn r_side(
    mut stream: UnixStream,
    mut virt: Virt,
    ended: mpsc::Sender<(usize, usize)>,
    deaf: Option<u16>,
) {
    stream
        .set_read_timeout(Some(Duration::from_millis(5)))
        .unwrap();
    let mut buf = vec![0u8; 4096];
    'run: loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) if buf[0] == hci::COMMAND && deaf == Some(hci::u16_at(&buf[..n], 1)) => {}
            Ok(n) => virt.input(&buf[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(_) => break,
        }
        virt.tick();
        while let Some(p) = virt.next_packet() {
            if stream.write_all(&p).is_err() {
                break 'run;
            }
        }
    }
    let had = virt.links.len();
    virt.released();
    let _ = ended.send((had, virt.links.len()));
}

/// A over R, `virt`, running, its records kept for the run alone and any user's guests taken.
fn start(virt: Virt) -> Running {
    start_with(virt, None, None)
}

/// How a test's A runs, beside what [`start`] gives it.
#[derive(Default)]
struct How {
    /// The records' file.
    records: Option<PathBuf>,
    /// The file that says a guest's advertising sets.
    guest_sets: Option<PathBuf>,
    /// The user whose guests alone are taken.
    guest_uid: Option<u32>,
    /// The opcode of a command R never hears.
    deaf: Option<u16>,
    /// How long A goes on with no guest.
    idle_ms: Option<u64>,
    /// H's switch.
    switch: Option<Switch>,
    /// What makes the saves, where it is not what [`run`](super::run) has make them.
    writer: Option<Writer>,
    /// How long a guest's packets wait for a save at most, where it is not [`HOLD_MS`].
    hold_ms: Option<u64>,
}

/// A over R, `virt`, running, its records kept in the file at `records` where one is given, and
/// only the guests of the user `guest_uid` taken where one is given.
fn start_with(virt: Virt, records: Option<PathBuf>, guest_uid: Option<u32>) -> Running {
    let how = How {
        records,
        guest_uid,
        ..How::default()
    };
    start_how(virt, how)
}

/// A over R, `virt`, running as `how` says.
fn start_how(virt: Virt, how: How) -> Running {
    let (a_real, r_real) = UnixStream::pair().unwrap();
    let (a_host, host) = UnixStream::pair().unwrap();
    let guests = Socket::new();
    let listener = UnixListener::bind(&guests.0).unwrap();
    let (a_stop, stop) = UnixStream::pair().unwrap();
    let (ended, r_ended) = mpsc::channel();
    let r = r_real.try_clone().unwrap();
    Builder::new()
        .name("r".into())
        .spawn(move || r_side(r_real, virt, ended, how.deaf))
        .unwrap();
    let runner = Builder::new()
        .name("a".into())
        .spawn(move || {
            let config = Config {
                guest_address: Some(GUEST),
                ..Config::default()
            };
            let mut a = Arbiter::new(config);
            let ends = Ends {
                host: a_host.into(),
                real: a_real.into(),
                guests: listener,
                guest_uid: how.guest_uid,
                records: how.records,
                guest_sets: how.guest_sets,
                idle_ms: how.idle_ms,
                switch: how.switch,
            };
            let writer = how.writer;
            let writer =
                writer.unwrap_or_else(|| files(ends.records.clone(), ends.guest_sets.clone()));
            let hold_ms = how.hold_ms.unwrap_or(HOLD_MS);
            let death = run_saving(&mut a, ends, a_stop.into(), writer, hold_ms);
            (death, a)
        })
        .unwrap();
    Running {
        host: Side::new(host),
        guests,
        stop,
        r,
        runner,
        r_ended,
    }
}

/// The virtual controller with the default capabilities.
fn r() -> Virt {
    Virt::new(Caps::default())
}

/// LE Extended Create Connection's parameters toward `peer`: one PHY, the rest the
/// specification's typical.
fn ext_create(peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![0, 0, 0];
    p.extend_from_slice(&peer);
    p.push(0x01);
    p.extend_from_slice(&[
        0x60, 0, 0x60, 0, 0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0,
    ]);
    p
}

/// A told to stop while the host has a link: the link is disconnected before R's end closes, so
/// that its peer hears it end, and H's end and G's end close.
#[test]
fn a_told_to_stop_ends_its_links_first() {
    let mut virt = r();
    virt.air.peers.push(Peer::connectable(0, KEYBOARD));
    let mut t = start(virt);
    host_links(&mut t);
    let mut guest = t.attached();
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(LINKS_LEFT), 0);
    t.host.closes("H's end");
    guest.closes("G's end");
    let links = t.r_ended.recv_timeout(PATIENCE);
    assert_eq!(links, Ok((0, 0)), "the link ended before R's end closed");
}

/// The host links to the keyboard: the link.
fn host_links(t: &mut Running) -> u16 {
    t.host.send(0x2001, &[0xff; 8]);
    t.host.answer(0x2001);
    t.host.send(0x2043, &ext_create(KEYBOARD));
    let mut handle = 0;
    t.host.until("the host's link", |e| {
        let sub = hci::u8_at(&e.params, 0);
        handle = hci::handle_at(&e.params, 2);
        e.code == hci::LE_META && matches!(sub, 0x01 | 0x0a | 0x29) && e.params[1] == 0
    });
    handle
}

/// R8, tier 1: A dies while the host has a link that R does not end, its Disconnect unanswered.
/// A's end is bounded all the same: R's end closes, counted, the kernel then releasing R, whose
/// links end; and H's end and G's end close.
#[test]
fn r8_when_a_dies_its_ends_close_and_rs_links_end() {
    let mut virt = r();
    virt.air.peers.push(Peer::connectable(0, KEYBOARD));
    let how = How {
        deaf: Some(0x0406),
        ..How::default()
    };
    let mut t = start_how(virt, how);
    host_links(&mut t);
    let mut guest = t.attached();
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(LINKS_LEFT), 1);
    t.host.closes("H's end");
    guest.closes("G's end");
    let links = t.r_ended.recv_timeout(PATIENCE);
    assert_eq!(links, Ok((1, 0)), "R's end closed, its link ended");
}

/// How long the tests' A goes on with no guest, where it is to end.
const IDLE: Duration = Duration::from_millis(400);

/// [`r`] with the keyboard on its air, and an A that ends [`IDLE`] after the last guest left.
fn start_idle() -> Running {
    let mut virt = r();
    virt.air.peers.push(Peer::connectable(0, KEYBOARD));
    let how = How {
        idle_ms: Some(400),
        ..How::default()
    };
    start_how(virt, how)
}

/// A that is to end with no guest goes on while one is attached, and ends once it left and the
/// time passed.
#[test]
fn a_ends_once_its_last_guest_left_and_the_time_passed() {
    let t = start_idle();
    let mut guest = t.attached();
    std::thread::sleep(IDLE * 3);
    guest.send(0x1001, &[]);
    guest.answer(0x1001);
    let left = Instant::now();
    drop(guest);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Idle);
    assert!(left.elapsed() >= IDLE, "{:?}", left.elapsed());
    assert_eq!(a.count(LINKS_LEFT), 0);
}

/// A with no guest goes on past its time while the host has a link, whose device its end would
/// drop, and ends as that link does.
#[test]
fn a_with_no_guest_goes_on_while_the_host_has_a_link() {
    let mut t = start_idle();
    let handle = host_links(&mut t);
    std::thread::sleep(IDLE * 3);
    assert!(!t.runner.is_finished());
    let [lo, hi] = handle.to_le_bytes();
    t.host.send(0x0406, &[lo, hi, 0x13]);
    let (death, _) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Idle);
}

/// A over R with the keyboard on its air, H's switch of index 7, and the switches' end.
fn start_switched() -> (Running, UnixStream) {
    let (switches, events) = UnixStream::pair().unwrap();
    events.set_nonblocking(true).unwrap();
    let mut virt = r();
    virt.air.peers.push(Peer::connectable(0, KEYBOARD));
    let how = How {
        switch: Some(Switch::new(events.into(), 7)),
        ..How::default()
    };
    (start_how(virt, how), switches)
}

/// The host switching its Bluetooth off ends A as a stop does, every link of R's first, whether a
/// guest is attached or not; another controller's switch does not.
#[test]
fn a_ends_as_the_hosts_bluetooth_is_switched_off() {
    let (mut t, mut switches) = start_switched();
    host_links(&mut t);
    let mut guest = t.attached();
    switch::set(&mut switches, 6, true).unwrap();
    guest.send(0x1001, &[]);
    guest.answer(0x1001);
    assert!(!t.runner.is_finished());
    switch::set(&mut switches, 7, true).unwrap();
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::SwitchedOff);
    assert_eq!(a.count(LINKS_LEFT), 0);
    guest.closes("G's end");
    let links = t.r_ended.recv_timeout(PATIENCE);
    assert_eq!(links, Ok((0, 0)), "the link ended before R's end closed");
}

/// Where the switches can no longer be read, A goes on without them, counted once.
#[test]
fn a_goes_on_where_the_switch_cannot_be_read() {
    let (t, switches) = start_switched();
    drop(switches);
    let mut guest = t.attached();
    guest.send(0x1001, &[]);
    guest.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(SWITCH_UNREAD), 1);
}

/// R's end closing ends A, R being gone: H's and G's ends close.
#[test]
fn when_rs_end_closes_a_dies() {
    let mut t = start(r());
    let mut guest = t.attached();
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    t.r.shutdown(Shutdown::Both).unwrap();
    let (death, _) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::RealGone);
    t.host.closes("H's end");
    guest.closes("G's end");
}

/// Whether the end whose other `sides[0]` is closes before that of `sides[1]` as `ends` closes the
/// two, with what `ends` gives.
/// An epoll set gives the ends that hung up in the order they did (fs/eventpoll.c: each goes to
/// its ready list's end as it does).
#[cfg(target_os = "linux")]
fn first_closed<T>(sides: [&UnixStream; 2], ends: impl FnOnce() -> T) -> (T, bool) {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    // SAFETY: epoll_create1 takes flags alone, and gives a descriptor nothing else owns.
    let set = unsafe { OwnedFd::from_raw_fd(libc::epoll_create1(libc::EPOLL_CLOEXEC)) };
    for (n, side) in sides.iter().enumerate() {
        let mut hung_up = libc::epoll_event {
            events: u32::try_from(libc::EPOLLHUP).unwrap(),
            u64: u64::try_from(n).unwrap(),
        };
        let (set, side) = (set.as_raw_fd(), side.as_raw_fd());
        // SAFETY: both descriptors are open, and `hung_up` is live for the call, which reads it.
        let added = unsafe { libc::epoll_ctl(set, libc::EPOLL_CTL_ADD, side, &raw mut hung_up) };
        assert_eq!(added, 0);
    }
    let ended = ends();
    let mut first = libc::epoll_event { events: 0, u64: 9 };
    // SAFETY: `set` is open, and `first` has room for the one event asked for.
    let got = unsafe { libc::epoll_wait(set.as_raw_fd(), &raw mut first, 1, 0) };
    assert_eq!(got, 1);
    (ended, first.u64 == 0)
}

/// How A ends as `ends` has it end `t`, and whether it closes H's end before R's. The rest of `t`
/// stays as it is until then.
#[cfg(target_os = "linux")]
fn ended(mut t: Running, ends: impl FnOnce(&mut Running)) -> (Death, bool) {
    let sides = [t.host.stream.try_clone(), t.r.try_clone()].map(Result::unwrap);
    first_closed([&sides[0], &sides[1]], || {
        ends(&mut t);
        t.runner.join().unwrap().0.unwrap()
    })
}

/// Whatever ends A with R still there, H's end closes before R's: the host's Bluetooth service
/// never sees R come back beside H, whose address is R's, and refuse it. An R that is gone does
/// not come back.
#[cfg(target_os = "linux")]
#[test]
fn hs_end_closes_before_rs_whatever_ends_a() {
    let stop = |t: &mut Running| t.stop.shutdown(Shutdown::Both).unwrap();
    assert_eq!(ended(start(r()), stop), (Death::Stopped, true));
    let with_a_guest = |t: &mut Running| {
        let _guest = t.attached();
        stop(t);
    };
    let t = start(r());
    assert_eq!(ended(t, with_a_guest), (Death::Stopped, true));
    let by_itself = |_: &mut Running| {};
    assert_eq!(ended(start_idle(), by_itself), (Death::Idle, true));
    let (t, mut switches) = start_switched();
    let off = |_: &mut Running| switch::set(&mut switches, 7, true).unwrap();
    assert_eq!(ended(t, off), (Death::SwitchedOff, true));
    let mut features = Caps::default().features;
    features[4] &= !0x40;
    let without_le = Virt::new(Caps {
        features,
        ..Caps::default()
    });
    let (death, host_first) = ended(start(without_le), by_itself);
    assert_eq!(death, Death::Refused("R has no LE"));
    assert!(host_first);
}

/// So it is where A never began, as where an end can't be made non-blocking.
#[cfg(target_os = "linux")]
#[test]
fn hs_end_closes_before_rs_where_a_never_began() {
    let [(host, h), (real, r), (_, guests)] = [(); 3].map(|()| UnixStream::pair().unwrap());
    let ends = Ends {
        host: host.into(),
        real: real.into(),
        guests: std::os::fd::OwnedFd::from(guests).into(),
        guest_uid: None,
        records: None,
        guest_sets: None,
        idle_ms: None,
        switch: None,
    };
    assert!(first_closed([&h, &r], || drop(ends)).1);
}

/// A guest that stops reading never stalls the host: its end holds one packet partly
/// written, A's queue for it fills and drops whole, counted, and the host's commands are
/// answered all the while.
#[test]
fn a_guest_that_stops_reading_never_stalls_the_host() {
    let mut t = start(r());
    let guest = t.attached();
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    let version = Command {
        opcode: 0x1001,
        params: Vec::new(),
    }
    .h4();
    let mut writer = guest.stream.try_clone().unwrap();
    let (wrote, written) = mpsc::channel();
    Builder::new()
        .name("g".into())
        .spawn(move || {
            let burst = version.repeat(40_000);
            let _ = wrote.send(writer.write_all(&burst).is_ok());
        })
        .unwrap();
    let taken = written.recv_timeout(PATIENCE);
    assert_eq!(taken, Ok(true), "the guest's commands not taken in time");
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    let dropped = a.count("a packet for G dropped: its queue was full");
    assert!(dropped > 0, "{:?}", a.counts());
}

/// G's end closing leaves A running: counted once, and the host's commands are answered.
#[test]
fn when_gs_end_closes_the_host_goes_on() {
    let mut t = start(r());
    let guest = t.attached();
    guest.stream.shutdown(Shutdown::Both).unwrap();
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(GUEST_CLOSED), 1);
}

/// One guest at a time: a guest that connects while another is attached has its stream closed
/// at once, counted, and the attached guest's commands go on being answered.
#[test]
fn a_second_guest_is_refused_while_one_is_attached() {
    let t = start(r());
    let mut first = t.attached();
    let mut second = t.guest();
    second.closes("the second guest's stream");
    first.send(0x1001, &[]);
    first.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(GUEST_REFUSED), 1);
}

/// A guest that goes is detached and its link ends; the next guest attaches once its view
/// reset, and hears nothing of the last: its command's answer is the first it hears.
#[test]
fn the_next_guest_attaches_once_the_last_ones_view_reset() {
    let mut virt = r();
    virt.air.peers.push(Peer::connectable(0, KEYBOARD));
    let t = start(virt);
    let mut first = t.attached();
    first.send(0x2001, &[0xff; 8]);
    first.answer(0x2001);
    first.send(0x2043, &ext_create(KEYBOARD));
    first.until("the guest's link", |e| {
        let sub = hci::u8_at(&e.params, 0);
        e.code == hci::LE_META && matches!(sub, 0x01 | 0x0a | 0x29) && e.params[1] == 0
    });
    drop(first);
    let mut next = t.guest();
    next.send(0x1001, &[]);
    let heard = next.next("the next guest's first event");
    assert_eq!(heard.code, hci::COMMAND_COMPLETE, "{heard:02x?}");
    assert_eq!(hci::u16_at(&heard.params, 1), 0x1001, "{heard:02x?}");
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(GUEST_CLOSED), 1);
    let links = t.r_ended.recv_timeout(PATIENCE);
    assert_eq!(links, Ok((0, 0)), "the gone guest's link ended");
}

/// A guest's model names the guest's identity in its first packet, which A takes as the guest
/// attaches and never answers: the guest's first command after it is the first answered.
#[test]
fn a_guests_model_names_its_identity_first_unanswered() {
    let t = start(r());
    let mut guest = t.guest();
    guest
        .stream
        .write_all(&sharing::hello(GUEST, false))
        .unwrap();
    guest.send(0x1001, &[]);
    let heard = guest.next("the guest's first event");
    assert_eq!(heard.code, hci::COMMAND_COMPLETE, "{heard:02x?}");
    assert_eq!(hci::u16_at(&heard.params, 1), 0x1001, "{heard:02x?}");
    drop(t.stop);
    let (death, _a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
}

/// The runner gives the arbiter the random bytes it wants, from the kernel's random source, at
/// its start and after each turn: the key bridge's stand-ins are made of them.
#[test]
fn the_runner_feeds_the_arbiter_random_bytes() {
    let mut t = start(r());
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.random_wanted(), 0);
    assert_eq!(a.count(RANDOM_UNREAD), 0);
}

/// H's end while H is down: each write fails with ENXIO, as vhci's does.
struct Down;

impl Write for Down {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::from_raw_os_error(libc::ENXIO))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A write to H failing with ENXIO is H down, not H gone: the packet is dropped, counted, H's
/// end stays open and the writes go on, and the arbiter is told, so the probe the packet was
/// ends at once, and R's Connection Request it held goes to the guest that holds the peer's
/// key.
#[test]
fn a_packet_h_refuses_while_down_ends_its_probe_and_keeps_hs_end() {
    let config = Config {
        guest_address: Some(GUEST),
        ..Config::default()
    };
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    rig.send(Stack::Guest, 0x0c1a, &[0x02]);
    rig.host(hci::RESET, &[]);
    let negative = Command {
        opcode: 0x040c,
        params: vec![0; 6],
    };
    rig.put(Stack::Host, &negative.h4());
    rig.take_all(Stack::Host);
    let mut records = rig.a.records().clone();
    records.guest_paired(GUEST, HEADSET, None);
    rig.a.load_records(records);
    let mut params = HEADSET.to_vec();
    params.extend_from_slice(&[0x04, 0x04, 0x24, 0x01]);
    let request = Event {
        code: hci::CONNECTION_REQUEST,
        params,
    }
    .h4();
    rig.a.input(End::Real, &request);
    let (mut pending, mut sent) = (Vec::new(), 0);
    let wrote = write_out(&mut rig.a, End::Host, &mut Down, &mut pending, &mut sent);
    assert!(wrote.is_ok(), "{wrote:?}");
    let probe = Event {
        code: hci::LINK_KEY_REQUEST,
        params: HEADSET.to_vec(),
    };
    assert_eq!(pending, probe.h4(), "the packet dropped was the probe");
    assert_eq!(sent, pending.len());
    assert_eq!(rig.a.count(HOST_DOWN), 1);
    assert_eq!(rig.a.next_packet(End::Host), None);
    assert_eq!(rig.a.next_packet(End::Guest), Some(request));
}

/// The records' file is made at the runner's start where there is none, readable and writable
/// by the service's user alone and holding the arbiter's new records, and the next run loads
/// them from it.
#[test]
fn the_records_file_is_made_at_start_and_read_back_at_the_next() {
    let dir = Dir::new();
    let mut held = Vec::new();
    for _ in 0..2 {
        let t = start_with(r(), Some(dir.records()), None);
        drop(t.stop);
        let (death, a) = t.runner.join().unwrap();
        assert_eq!(death.unwrap(), Death::Stopped);
        assert_eq!(a.count(RECORDS_UNSAVED), 0);
        held.push(a.records().clone());
    }
    let meta = std::fs::metadata(dir.records()).unwrap();
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    let bytes = std::fs::read(dir.records()).unwrap();
    assert_eq!(Records::from_bytes(&bytes).as_ref(), Ok(&held[0]));
    assert_eq!(held[1], held[0], "the second run loaded them");
}

/// How many advertising sets a guest that uses them gets on R is in the file once the arbiter knows
/// R, readable by every user: all but the host's one, and 0 where R has no extended advertising.
/// The next run's R is told over the last one's.
#[test]
fn a_guests_advertising_sets_are_written_down() {
    let dir = Dir::new();
    let file = dir.0.join(chosen::GUEST_SETS);
    let without = Caps {
        extended: false,
        ..Caps::default()
    };
    for caps in [Caps::default(), without] {
        let want = match caps.extended {
            true => caps.sets - 1,
            false => 0,
        };
        let public = caps.public;
        let how = How {
            guest_sets: Some(file.clone()),
            ..How::default()
        };
        let t = start_how(Virt::new(caps), how);
        // A guest's command is answered once the arbiter's init ended.
        let guest = t.attached();
        drop(guest);
        drop(t.stop);
        let (death, a) = t.runner.join().unwrap();
        assert_eq!(death.unwrap(), Death::Stopped);
        assert_eq!(a.count(SETS_UNSAVED), 0);
        let says = std::fs::read_to_string(&file).unwrap();
        assert_eq!(says, chosen::guest_sets(public, want));
    }
    let meta = std::fs::metadata(&file).unwrap();
    assert_eq!(meta.permissions().mode() & 0o777, 0o644);
}

/// The file says 0 of an R that has sets and lacks LE Extended Create Connection: a guest that uses
/// sets is told of no extended advertising there, so its macOS is not to be given the boot argument
/// for it.
#[test]
fn an_adapter_without_all_of_extended_advertising_is_written_down_with_no_sets() {
    let dir = Dir::new();
    let file = dir.0.join(chosen::GUEST_SETS);
    let mut known = Claims {
        address: [0x0a, 0x1b, 0x2c, 0x3d, 0x4e, 0x5f],
        le_features: [0xff; 8],
        commands: [0xff; 64],
        sets: 12,
        ..Claims::default()
    };
    for sets in [11, 0] {
        save_guest_sets(&known, &file).unwrap();
        let says = std::fs::read_to_string(&file).unwrap();
        assert_eq!(says, chosen::guest_sets(known.address, sets));
        known.clear(0x2043);
    }
}

/// The guests' keys outlive A: a guest's claim with its key, and a key the guest and the host
/// share with its stand-in, saved after the turn that made them, are what the next run loads,
/// so that no one pairs again.
#[test]
fn the_guests_keys_survive_a_restart() {
    let dir = Dir::new();
    let mut a = Arbiter::new(Config::default());
    let mut random: &[u8] = &[0x5c; 16];
    let new = load_records(&mut a, &dir.records(), Some(&mut random));
    assert!(matches!(new, Loaded::New(_)), "{new:?}");
    let mut records = a.records().clone();
    records.guest_paired(GUEST, HEADSET, None);
    records.guest_key(GUEST, HEADSET, LinkKey([0x7c; 16]), Some(0x04));
    let shared = Shared {
        stand_in: Some(LinkKey([0x3e; 16])),
        key: LinkKey([0x5a; 16]),
        key_type: 0x04,
        host_key: records.hash(&[0x6b; 16]),
        last: Stack::Guest,
        order: 0,
    };
    records.share(GUEST, SPEAKER, shared);
    a.load_records(records);
    let changed = a.records_to_save().unwrap();
    files(Some(dir.records()), None)(Save::Records(changed)).unwrap();
    let mut b = Arbiter::new(Config::default());
    let mut none: &[u8] = &[];
    let kept = load_records(&mut b, &dir.records(), Some(&mut none));
    assert_eq!(kept, Loaded::Kept);
    let claim = b.records().claim(HEADSET).map(|(_, c)| c.key);
    assert_eq!(claim, Some(Some(LinkKey([0x7c; 16]))));
    let found = b.records().shared(GUEST, SPEAKER);
    let kept = found.map(|s| (s.stand_in, s.key));
    assert_eq!(kept, Some((Some(LinkKey([0x3e; 16])), LinkKey([0x5a; 16]))));
    assert_eq!(b.records(), a.records());
}

/// A records' file that holds no records is counted and replaced by new records, saved in the
/// run that made them.
#[test]
fn a_records_file_that_is_not_records_is_counted_and_replaced() {
    let dir = Dir::new();
    std::fs::write(dir.records(), b"not records").unwrap();
    let t = start_with(r(), Some(dir.records()), None);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(RECORDS_REPLACED), 1);
    assert_eq!(a.count(RECORDS_UNSAVED), 0);
    let bytes = std::fs::read(dir.records()).unwrap();
    assert_eq!(Records::from_bytes(&bytes).as_ref(), Ok(a.records()));
}

/// `files`' saves on a disk that answers no sync: each save `stuck` picks says that it began and
/// then waits until the sender given back is dropped.
fn on_a_stuck_disk(
    mut files: Writer,
    stuck: impl Fn(&Save) -> bool + Send + 'static,
) -> (Writer, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (begins, began) = mpsc::channel();
    let (answers, answered) = mpsc::channel::<()>();
    let writer = Box::new(move |save: Save| {
        if stuck(&save) {
            let _ = begins.send(());
            let _ = answered.recv();
        }
        files(save)
    });
    (writer, began, answers)
}

/// While the disk answers no sync, the host's commands and the guest's are answered; as A dies it
/// waits for the disk, and what was to be saved is in its files.
#[test]
fn a_disk_that_answers_no_sync_holds_up_neither_stack() {
    let dir = Dir::new();
    let sets = dir.0.join(chosen::GUEST_SETS);
    let to = files(Some(dir.records()), Some(sets.clone()));
    let (writer, began, disk) = on_a_stuck_disk(to, |_| true);
    let how = How {
        records: Some(dir.records()),
        guest_sets: Some(sets.clone()),
        writer: Some(writer),
        ..How::default()
    };
    let mut t = start_how(r(), how);
    began.recv_timeout(PATIENCE).unwrap();
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    let mut guest = t.attached();
    guest.send(0x1001, &[]);
    guest.answer(0x1001);
    assert!(!dir.records().exists() && !sets.exists(), "nothing saved");
    drop(t.stop);
    t.host.closes("H's end");
    assert!(!t.runner.is_finished(), "A waits for the disk");
    drop(disk);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(RECORDS_UNSAVED) + a.count(SETS_UNSAVED), 0);
    let bytes = std::fs::read(dir.records()).unwrap();
    assert_eq!(Records::from_bytes(&bytes).as_ref(), Ok(a.records()));
    assert!(sets.exists());
}

/// The records of one file are saved in the order they were made, one save at a time: those that
/// change while the disk is busy wait, the newest in place of the older, and as A ends the newest
/// are written last, so they are what the file holds.
#[test]
fn the_newest_records_are_saved_last_as_a_ends() {
    let dir = Dir::new();
    let mut a = Arbiter::new(Config::default());
    a.load_records(Records::new([0x5c; 16]));
    let (writes, written) = mpsc::channel();
    let mut to = files(Some(dir.records()), None);
    let log: Writer = Box::new(move |save| {
        if let Save::Records(bytes) = &save {
            writes.send(bytes.clone()).unwrap();
        }
        to(save)
    });
    let (writer, began, disk) = on_a_stuck_disk(log, |_| true);
    let mut saver = Saver::start(writer, true, None, false, HOLD_MS).unwrap();
    let mut made = Vec::new();
    for (now, peer) in (0..).zip([HEADSET, SPEAKER, KEYBOARD]) {
        let mut records = a.records().clone();
        records.guest_paired(GUEST, peer, None);
        made.push(records.to_bytes());
        a.load_records(records);
        saver.turn(&mut a, now);
        saver.ended(&mut a);
    }
    began.recv_timeout(PATIENCE).unwrap();
    assert!(!dir.records().exists(), "the first save has not ended");
    drop(disk);
    saver.finish(&mut a);
    let written: Vec<_> = written.iter().collect();
    assert_eq!(written, [made[0].clone(), made[2].clone()]);
    assert_eq!(std::fs::read(dir.records()).unwrap(), made[2]);
    assert_eq!(a.count(RECORDS_UNSAVED), 0);
}

/// A save that fails is counted, and what waits after it is saved.
#[test]
fn a_save_that_fails_is_counted_and_the_next_is_made() {
    let dir = Dir::new();
    let sets = dir.0.join(chosen::GUEST_SETS);
    let mut to = files(None, Some(sets.clone()));
    let how = How {
        records: Some(dir.records()),
        guest_sets: Some(sets.clone()),
        writer: Some(Box::new(move |save| match save {
            Save::Records(_) => Err(ErrorKind::StorageFull.into()),
            save => to(save),
        })),
        ..How::default()
    };
    let t = start_how(r(), how);
    drop(t.attached());
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(RECORDS_UNSAVED), 1);
    assert_eq!(a.count(SETS_UNSAVED), 0);
    assert!(sets.exists());
}

/// The host's key for the headset.
const HOST_KEY: [u8; 16] = [0x5a; 16];

/// An A whose guest was given a stand-in for the host's key for the headset, by the bridge, on a
/// disk that answers no sync of the records that keep it: A, the guest, and what has the disk
/// answer. The guest's packets are held for `hold_ms` at most.
fn stand_in_unsaved(dir: &Dir, hold_ms: u64) -> (Running, Side, mpsc::Sender<()>) {
    let mut virt = r();
    let mut headset = Classic::controller(HEADSET);
    headset.keys.insert(Caps::default().public, HOST_KEY);
    virt.air.classic.push(headset);
    let to = files(Some(dir.records()), None);
    let (writer, began, disk) = on_a_stuck_disk(to, |save| match save {
        Save::Records(bytes) => {
            let records = Records::from_bytes(bytes).unwrap();
            records.shared(GUEST, HEADSET).is_some()
        }
        Save::Sets(_) => false,
    });
    let how = How {
        records: Some(dir.records()),
        writer: Some(writer),
        hold_ms: Some(hold_ms),
        ..How::default()
    };
    let mut t = start_how(virt, how);
    // The host's stack resets its controller and answers the probe of the address nobody has.
    t.host.send(hci::RESET, &[]);
    t.host.answer(hci::RESET);
    let asked = |peer: [u8; 6]| {
        move |e: &Event| e.code == hci::LINK_KEY_REQUEST && hci::peer_at(&e.params, 0) == peer
    };
    t.host.until("the liveness probe", asked([0; 6]));
    t.host.send(0x040c, &[0; 6]);
    t.host.answer(0x040c);
    // The guest links to the headset, for which it holds no key and the host holds one.
    let mut guest = t.attached();
    guest.send(0x0405, &create_connection(HEADSET));
    let mut handle = 0;
    guest.until("the guest's link", |e| {
        handle = hci::handle_at(&e.params, 1);
        e.code == hci::CONNECTION_COMPLETE && e.params[0] == 0
    });
    guest.send(0x0411, &handle.to_le_bytes());
    t.host.until("the probe of the host's key", asked(HEADSET));
    let mut reply = HEADSET.to_vec();
    reply.extend_from_slice(&HOST_KEY);
    t.host.send(0x040b, &reply);
    guest.until("the request for the guest's key", asked(HEADSET));
    guest.send(0x040c, &HEADSET);
    began.recv_timeout(PATIENCE).unwrap();
    (t, guest, disk)
}

/// The key of a Link Key Notification for the headset.
fn notified(e: &Event) -> Option<LinkKey> {
    let named = e.code == hci::LINK_KEY_NOTIFICATION && hci::peer_at(&e.params, 0) == HEADSET;
    let key = e.params.get(6..)?.first_chunk::<16>()?;
    named.then_some(LinkKey(*key))
}

/// A guest hears the stand-in the bridge gives it only once the records that say what it stands
/// for are saved, and the host's commands are answered meanwhile.
#[test]
fn a_guest_hears_a_stand_in_once_it_is_saved() {
    let dir = Dir::new();
    let (mut t, mut guest, disk) = stand_in_unsaved(&dir, u64::MAX);
    // Two answers to the host: the turn that gave the save, and one after it, wrote every packet
    // they were to write.
    for _ in 0..2 {
        t.host.send(0x1001, &[]);
        t.host.answer(0x1001);
    }
    while guest.hear("the guest's packets") {}
    assert!(guest.heard.iter().all(|e| notified(e).is_none()));
    drop(disk);
    let mut key = None;
    guest.until("the stand-in", |e| {
        key = notified(e);
        key.is_some()
    });
    let saved = Records::from_bytes(&std::fs::read(dir.records()).unwrap()).unwrap();
    let shared = saved.shared(GUEST, HEADSET).unwrap();
    assert_eq!((shared.stand_in, shared.key), (key, LinkKey(HOST_KEY)));
    guest.send(0x1001, &[]);
    guest.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(HELD_LONG), 0);
}

/// Where the disk takes too long, the guest hears its stand-in all the same, counted.
#[test]
fn a_guest_hears_a_stand_in_in_time_where_the_disk_answers_no_sync() {
    let dir = Dir::new();
    let (t, mut guest, disk) = stand_in_unsaved(&dir, 50);
    guest.until("the stand-in", |e| notified(e).is_some());
    drop(disk);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(HELD_LONG), 1);
    assert_eq!(a.count(RECORDS_UNSAVED), 0);
}

/// The user this process runs as: the owner of a directory it made.
fn own_uid() -> u32 {
    let dir = Dir::new();
    std::fs::metadata(&dir.0).unwrap().uid()
}

/// A guest of a user other than the one whose guests are taken is refused, its stream closed
/// at once, counted, and the host's commands go on being answered.
#[test]
fn a_guest_of_another_user_is_refused() {
    let mut t = start_with(r(), None, Some(own_uid().wrapping_add(1)));
    let mut guest = t.guest();
    guest.closes("the other user's guest's stream");
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(GUEST_NOT_OWNER), 1);
}

/// A guest of the user whose guests are taken attaches, its commands answered.
#[test]
fn a_guest_of_the_sockets_owner_attaches() {
    let t = start_with(r(), None, Some(own_uid()));
    let mut guest = t.attached();
    guest.send(0x1001, &[]);
    guest.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(GUEST_NOT_OWNER), 0);
}

/// The guests' socket's owner is the user that bound it, as the service's socket unit makes
/// its SocketUser= the owner.
#[test]
fn the_guests_sockets_owner_is_the_user_that_bound_it() {
    let at = Socket::new();
    let listener = UnixListener::bind(&at.0).unwrap();
    assert_eq!(socket_owner(&listener).unwrap(), own_uid());
}
