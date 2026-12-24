//! The model's link to the arbiter, against a stand-in arbiter listening on a socket of the
//! test's own. Every wait has a deadline, which real time bounds.
#![cfg(unix)]
#![expect(
    clippy::disallowed_methods,
    reason = "a wait's deadline is real time, which is what it bounds"
)]

use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::{
    HELLO, Host, KEPT, LINKS_MOST, OTHER_ADAPTER_WAIT, Pace, Sharing, an_adapters, forwards, merge,
    named, named_with_sets, uses_sets, valid_identity,
};
use crate::bluetooth::commands::{self, KNOWN, supported_commands};
use crate::bluetooth::device::{FAILURES_MOST, readable};
use crate::bluetooth::h4::{self, Limits, Split, Splitter};
use crate::bluetooth::{Config, Device, MAX_PENDING, identity};

/// The controller's address: one a host made up for its machine, locally administered.
const ADDRESS: [u8; 6] = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06];
/// The address of an adapter of the host's.
const ADAPTER: [u8; 6] = [0x66, 0x55, 0x44, 0x33, 0x22, 0x10];
/// The address of another.
const OTHER: [u8; 6] = [0x67, 0x55, 0x44, 0x33, 0x22, 0x10];
/// The guest's identity: a static random address.
const IDENTITY: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
/// How long a test waits for what it waits on before it fails.
const PATIENCE: Duration = Duration::from_secs(10);

/// The host: how many times it was told bytes wait.
#[derive(Default)]
struct Told(AtomicUsize);

impl Host for Told {
    fn bytes_waiting(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// A socket's path, the test's alone, removed with it. A socket's path is at most 104 bytes on
/// macOS (108 on Linux), so a long temporary directory gives way to /tmp.
struct Socket(PathBuf);

/// The sockets this process made.
static SOCKETS: AtomicUsize = AtomicUsize::new(0);

impl Socket {
    fn new() -> Socket {
        let n = SOCKETS.fetch_add(1, Ordering::Relaxed);
        let name = format!("rvg-bt-model-{}-{n}", std::process::id());
        let dir = std::env::temp_dir();
        let dir = if dir.as_os_str().len() > 64 {
            PathBuf::from("/tmp")
        } else {
            dir
        };
        let path = dir.join(name);
        let _ = std::fs::remove_file(&path);
        Socket(path)
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The stand-in arbiter: listening, or not, at its socket.
struct Arbiter {
    socket: Socket,
    listener: Option<UnixListener>,
}

impl Arbiter {
    /// An arbiter listening.
    fn new() -> Arbiter {
        let socket = Socket::new();
        let listener = UnixListener::bind(&socket.0).unwrap();
        Arbiter {
            socket,
            listener: Some(listener),
        }
    }

    /// A socket nothing listens on.
    fn absent() -> Arbiter {
        Arbiter {
            socket: Socket::new(),
            listener: None,
        }
    }

    /// Whether no link waits to be taken.
    fn idle(&self) -> bool {
        let listener = self.listener.as_ref().unwrap();
        listener.set_nonblocking(true).unwrap();
        let none = matches!(listener.accept(), Err(e) if e.kind() == ErrorKind::WouldBlock);
        listener.set_nonblocking(false).unwrap();
        none
    }

    /// The model's next link.
    fn take(&self) -> Link {
        let (stream, _) = self.listener.as_ref().unwrap().accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(20)))
            .unwrap();
        Link {
            stream,
            split: Splitter::new(Limits::SPEC),
            got: Vec::new(),
        }
    }

    /// A device of the guest's sharing the host's adapter through this arbiter, telling `told`,
    /// whose guest has sent its first packet, which links: an event, which no host sends and the
    /// model drops, so every packet on the link after the hello is the test's own.
    fn device(&self, told: &Arc<Told>) -> Device {
        let d = self.silent_device(told);
        d.write(&h4::event(0, &[]));
        d
    }

    /// The device before its guest has sent anything.
    fn silent_device(&self, told: &Arc<Told>) -> Device {
        self.device_at(ADDRESS, told)
    }

    /// See [`Arbiter::silent_device`]: one made with `address`.
    fn device_at(&self, address: [u8; 6], told: &Arc<Told>) -> Device {
        self.device_with(address, told, false)
    }

    /// See [`Arbiter::device_at`]: one of a guest that uses advertising sets where `sets`.
    fn device_with(&self, address: [u8; 6], told: &Arc<Told>, sets: bool) -> Device {
        let host: Arc<dyn Host> = told.clone();
        let sharing = Sharing {
            identity: IDENTITY,
            sets,
            socket: self.socket.0.clone(),
            host,
        };
        Device::sharing(Config { address }, sharing)
    }
}

/// The arbiter's side of a link.
struct Link {
    stream: UnixStream,
    split: Splitter,
    /// Packets split and not yet taken.
    got: Vec<(u8, Vec<u8>)>,
}

impl Link {
    /// The next packet the model sent: its kind, and its header and payload.
    fn next(&mut self) -> (u8, Vec<u8>) {
        let deadline = Instant::now() + PATIENCE;
        let mut buf = [0u8; 4096];
        while self.got.is_empty() {
            assert!(Instant::now() < deadline, "no packet within {PATIENCE:?}");
            let n = match self.stream.read(&mut buf) {
                Ok(0) => panic!("the model's end closed"),
                Ok(n) => n,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue;
                }
                Err(e) => panic!("{e}"),
            };
            for split in self.split.feed(&buf[..n]) {
                if let Split::Packet { kind, bytes } = split {
                    self.got.push((kind, bytes));
                }
            }
        }
        self.got.remove(0)
    }

    /// The next packet, a command: its opcode and parameters.
    fn command(&mut self) -> (u16, Vec<u8>) {
        let (kind, bytes) = self.next();
        assert_eq!(kind, h4::COMMAND, "{bytes:02x?}");
        (
            u16::from_le_bytes([bytes[0], bytes[1]]),
            bytes[3..].to_vec(),
        )
    }

    /// Sends `bytes` to the model.
    fn send(&mut self, bytes: &[u8]) {
        self.stream.write_all(bytes).unwrap();
    }

    /// Takes the model's own read of the adapter's address, and answers it with `address`.
    fn tells(&mut self, address: [u8; 6]) {
        assert_eq!(self.command(), (0x1009, Vec::new()));
        self.send(&commands::complete(0x1009, &with(address)));
    }

    /// Reads until the model's end closes, keeping the packets that still came.
    fn closes(&mut self) {
        let deadline = Instant::now() + PATIENCE;
        let mut buf = [0u8; 4096];
        while Instant::now() < deadline {
            match self.stream.read(&mut buf) {
                Ok(0) => return,
                Ok(n) => {
                    for split in self.split.feed(&buf[..n]) {
                        if let Split::Packet { kind, bytes } = split {
                            self.got.push((kind, bytes));
                        }
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(_) => return,
            }
        }
        panic!("the model's end not closed within {PATIENCE:?}");
    }
}

/// The H4 bytes of a command.
fn command(opcode: u16, params: &[u8]) -> Vec<u8> {
    let mut out = vec![h4::COMMAND];
    out.extend_from_slice(&opcode.to_le_bytes());
    out.push(u8::try_from(params.len()).unwrap());
    out.extend_from_slice(params);
    out
}

/// The return parameters of a read of the address that gives `address`.
fn with(address: [u8; 6]) -> Vec<u8> {
    [&[0][..], &address].concat()
}

/// The address the guest reads, which the model answers.
fn read_address(d: &Device) -> Vec<u8> {
    d.write(&command(0x1009, &[]));
    returns(&take(d, 6 + 7), 0x1009)
}

/// Waits until the device holds `n` bytes for the guest, and takes them.
fn take(d: &Device, n: usize) -> Vec<u8> {
    let deadline = Instant::now() + PATIENCE;
    while d.pending() < n {
        assert!(Instant::now() < deadline, "{n} bytes not there in time");
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut buf = vec![0u8; n];
    assert_eq!(d.read(&mut buf), n);
    buf
}

/// The return parameters of the Command Complete for `opcode` in `bytes`.
fn returns(bytes: &[u8], opcode: u16) -> Vec<u8> {
    let complete = [h4::EVENT, commands::COMMAND_COMPLETE];
    assert_eq!(bytes[..2], complete, "{bytes:02x?}");
    assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), opcode);
    bytes[6..].to_vec()
}

/// A device's count of `name` under `label`.
fn count(d: &Device, label: &str, name: &str) -> u64 {
    d.counts()
        .into_iter()
        .find(|(l, n, _, _)| *l == label && n == name)
        .map_or(0, |(_, _, c, _)| c)
}

/// Waits until the device's count of `name` under `label` is at least `n`.
fn counted(d: &Device, label: &str, name: &str, n: u64) {
    let deadline = Instant::now() + PATIENCE;
    while count(d, label, name) < n {
        assert!(Instant::now() < deadline, "{label}: {name} not {n} in time");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A supported commands' map as an answer's return parameters: the status of success first.
fn with_status(map: [u8; 64]) -> Vec<u8> {
    let mut out = vec![0];
    out.extend_from_slice(&map);
    out
}

/// Whether bit `bit` of a supported commands' map (status first) is set.
fn has(returns: &[u8], bit: u16) -> bool {
    returns[1 + usize::from(bit / 8)] & (1 << (bit % 8)) != 0
}

/// The model names its guest's identity before anything else, sends the guest's LE commands
/// to the arbiter, and hands the arbiter's answer on to the guest, telling the host.
#[test]
fn the_model_names_its_guests_identity_and_sends_le_to_the_arbiter() {
    let a = Arbiter::new();
    let told = Arc::new(Told::default());
    let d = a.device(&told);
    let mut link = a.take();
    let (opcode, params) = link.command();
    assert_eq!(opcode, HELLO);
    assert_eq!(named(&params), Some(IDENTITY));
    d.write(&command(0x2001, &[0xff; 8]));
    assert_eq!(link.command(), (0x2001, vec![0xff; 8]));
    assert_eq!(d.pending(), 0, "the arbiter answers it");
    let answer = commands::complete(0x2001, &[0]);
    link.send(&answer);
    assert_eq!(take(&d, answer.len()), answer);
    assert!(told.0.load(Ordering::Relaxed) >= 1);
    assert_eq!(count(&d, "sharing", "linked"), 1);
}

/// While linked, the model answers its own commands at once and never sends them on: its
/// version's read, the stored keys' commands and the vendor commands, which it refuses.
#[test]
fn the_model_answers_its_own_commands_while_linked() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    d.write(&command(0x1001, &[]));
    let version = commands::complete(0x1001, &[0]).len() + 8;
    assert_eq!(returns(&take(&d, version), 0x1001)[0], 0);
    d.write(&command(0x0c0d, &[0; 7]));
    assert_eq!(
        returns(&take(&d, 6 + 5), 0x0c0d),
        vec![0; 5],
        "no stored key"
    );
    d.write(&command(0xfc79, &[]));
    let refused = returns(&take(&d, 6 + 1), 0xfc79);
    assert_eq!(refused, vec![commands::UNKNOWN_COMMAND]);
    d.write(&command(0x2002, &[]));
    assert_eq!(link.command().0, 0x2002, "the LE read alone went on");
}

/// The guest reads the host adapter's address while linked, under which its links go on the
/// air, and the VM's own while the model answers alone and has not been linked. A service that
/// comes later is linked to at the next power-on or the guest's next HCI Reset, after either of
/// which a guest's stack reads the address again, and not before. Once the guest has read the
/// adapter's address, it keeps it with the service gone, over its resets and power-ons: under
/// another, macOS would delete its pairings.
#[test]
fn the_guests_address_is_the_host_adapters_while_linked() {
    let adapter = with(ADAPTER);
    let own = [&[0][..], &ADDRESS].concat();
    let mut a = Arbiter::absent();
    let d = a.device(&Arc::new(Told::default()));
    d.write(&command(0x1009, &[]));
    assert_eq!(returns(&take(&d, 6 + 7), 0x1009), own);
    a.listener = Some(UnixListener::bind(&a.socket.0).unwrap());
    d.write(&command(0x1009, &[]));
    assert_eq!(returns(&take(&d, 6 + 7), 0x1009), own, "no start anew yet");
    for reset in [false, true] {
        if reset {
            d.reset();
        } else {
            d.write(&command(0x0c03, &[]));
        }
        d.write(&command(0x1009, &[]));
        let mut link = a.take();
        assert_eq!(link.command().0, HELLO);
        if !reset {
            assert_eq!(link.command().0, 0x0c03);
            link.send(&commands::complete(0x0c03, &[0]));
            assert_eq!(returns(&take(&d, 6 + 1), 0x0c03), [0]);
        } else {
            // The model's own read first, as the guest has an adapter's address by now.
            link.tells(ADAPTER);
        }
        assert_eq!(link.command().0, 0x1009);
        link.send(&commands::complete(0x1009, &adapter));
        assert_eq!(returns(&take(&d, 6 + 7), 0x1009), adapter);
    }
    a.listener = None;
    std::fs::remove_file(&a.socket.0).unwrap();
    for reset in [false, true] {
        if reset {
            d.reset();
        } else {
            // The link's end told the guest that its controller failed.
            let failed = h4::event(commands::HARDWARE_ERROR, &[0]);
            assert_eq!(take(&d, failed.len()), failed);
        }
        d.write(&command(0x0c03, &[]));
        assert_eq!(returns(&take(&d, 6 + 1), 0x0c03), [0]);
        d.write(&command(0x1009, &[]));
        assert_eq!(returns(&take(&d, 6 + 7), 0x1009), adapter, "kept");
    }
}

/// A device made with the host adapter's address answers its guest the same address where no
/// service runs at the guest's start and where one does, before its reset and after: a VM's
/// starts with and without the service are one adapter to its guest, whose pairings stay.
#[test]
fn a_device_made_with_the_adapters_address_has_one_address_with_a_service_or_none() {
    let adapter = [&[0][..], &ADDRESS].concat();
    let absent = Arbiter::absent();
    let d = absent.silent_device(&Arc::new(Told::default()));
    for _ in 0..2 {
        d.write(&command(0x1009, &[]));
        assert_eq!(returns(&take(&d, 6 + 7), 0x1009), adapter, "no service");
        d.write(&command(0x0c03, &[]));
        assert_eq!(returns(&take(&d, 6 + 1), 0x0c03), [0]);
    }
    let a = Arbiter::new();
    let d = a.silent_device(&Arc::new(Told::default()));
    d.write(&command(0x1009, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    assert_eq!(link.command().0, 0x1009, "the arbiter's to answer");
    link.send(&commands::complete(0x1009, &adapter));
    assert_eq!(returns(&take(&d, 6 + 7), 0x1009), adapter, "a service");
}

/// A guest that has an adapter's address is not linked to another of the host's adapters: its
/// first command waits for the model's own read of the service's, and the model answers it where
/// that is another one, the guest reading the address it had. A look that finds another tells the
/// guest nothing, and the next waits long enough for the service to end; one that finds the
/// guest's own again tells it that its controller failed, and its reset links.
#[test]
fn a_guest_is_not_linked_to_another_adapter_than_its_own() {
    let refused = "link let go: the host's adapter is another one";
    let a = Arbiter::new();
    let d = a.device_at(ADAPTER, &Arc::new(Told::default()));
    d.write(&command(commands::RESET, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    assert_eq!(d.pending(), 0, "the guest waits for the arbiter's answer");
    link.tells(OTHER);
    assert_eq!(take(&d, done().len()), done(), "the model's");
    link.closes();
    assert!(link.got.is_empty(), "nothing of the guest's went");
    assert_eq!(read_address(&d), with(ADAPTER));
    assert_eq!(count(&d, "sharing", refused), 1);

    let (a, d) = started_later_at(ADAPTER);
    for time in 1..=2 {
        let mut link = looked(&a, &d);
        link.tells(OTHER);
        link.closes();
        counted(&d, "sharing", refused, time);
        assert_eq!(d.pending(), 0, "the guest hears nothing");
        let next = d.next_look().unwrap();
        assert!(next > OTHER_ADAPTER_WAIT / 2, "{next:?}");
    }
    assert_eq!(read_address(&d), with(ADAPTER));
    let mut link = looked(&a, &d);
    link.tells(ADAPTER);
    assert_eq!(take(&d, failed().len()), failed());
    d.write(&command(commands::RESET, &[]));
    assert_eq!(link.command(), (commands::RESET, Vec::new()));
    link.send(&done());
    assert_eq!(take(&d, done().len()), done());
}

/// A device made with an address its host made up links to whichever adapter the service has, and
/// once its guest read that one's address, to no other: the guest keeps the address it read.
#[test]
fn a_guest_keeps_to_the_adapter_whose_address_it_read() {
    assert!(an_adapters(ADAPTER) && !an_adapters(ADDRESS));
    let a = Arbiter::new();
    let d = a.silent_device(&Arc::new(Told::default()));
    d.write(&command(0x1009, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    link.tells(ADAPTER);
    assert_eq!(returns(&take(&d, 6 + 7), 0x1009), with(ADAPTER));
    drop(link);
    assert_eq!(take(&d, failed().len()), failed());
    d.write(&command(commands::RESET, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    link.tells(OTHER);
    assert_eq!(take(&d, done().len()), done(), "the model's");
    assert_eq!(read_address(&d), with(ADAPTER));
}

/// A service that fails the model's read of its adapter's address, as one that can't share the
/// adapter does, is let go, and the model answers the guest; the next look waits no longer than
/// after any link that ended soon.
#[test]
fn a_service_that_gives_no_address_is_let_go() {
    let a = Arbiter::new();
    let d = a.device_at(ADAPTER, &Arc::new(Told::default()));
    d.write(&command(commands::RESET, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    assert_eq!(link.command().0, 0x1009);
    link.send(&commands::complete(0x1009, &[0x0c]));
    assert_eq!(take(&d, done().len()), done(), "the model's");
    link.closes();
    let name = "link let go: the arbiter gave no address";
    assert_eq!(count(&d, "sharing", name), 1);
    assert!(d.next_look().unwrap() < Duration::from_secs(60));
}

/// The arbiter takes one guest, and closes another's link at once. The command that guest sent
/// on it, unanswered, is the model's to answer, and the host is told: a guest's stack left
/// without an answer would reset its adapter and ask again for ever. The model then answers
/// alone, at the VM's own address. A command the arbiter answered is not answered twice; the guest
/// is told instead that its controller failed, as the links it had are gone, and resets it.
#[test]
fn a_command_a_closed_link_left_is_answered_by_the_model() {
    let a = Arbiter::new();
    let told = Arc::new(Told::default());
    let d = a.silent_device(&told);
    d.write(&command(0x0c03, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    assert_eq!(link.command().0, 0x0c03);
    assert_eq!(d.pending(), 0);
    drop(link);
    assert_eq!(returns(&take(&d, 6 + 1), 0x0c03), vec![0]);
    let deadline = Instant::now() + PATIENCE;
    while told.0.load(Ordering::Relaxed) == 0 {
        assert!(Instant::now() < deadline, "the host was not told");
        std::thread::sleep(Duration::from_millis(1));
    }
    d.write(&command(0x1009, &[]));
    let own = [&[0][..], &ADDRESS].concat();
    assert_eq!(returns(&take(&d, 6 + 7), 0x1009), own);
    let d = a.silent_device(&told);
    for (opcode, answer) in [
        (0x0c03, commands::complete(0x0c03, &[0])),
        (0x0419, h4::event(0x0f, &[0, 1, 0x19, 0x04])),
    ] {
        d.write(&command(opcode, &[]));
        let mut link = a.take();
        assert_eq!(link.command().0, HELLO);
        assert_eq!(link.command().0, opcode);
        link.send(&answer);
        assert_eq!(take(&d, answer.len()), answer);
        let ended = "link ended: the arbiter closed it";
        let before = count(&d, "sharing", ended);
        drop(link);
        counted(&d, "sharing", ended, before + 1);
        let failed = h4::event(commands::HARDWARE_ERROR, &[0]);
        assert_eq!(take(&d, failed.len()), failed);
        assert_eq!(d.pending(), 0, "{opcode:#06x} answered once");
        d.reset();
    }
}

/// A link that ends while the guest's inquiry runs on it, or before the arbiter answered one: the
/// guest is told that the inquiry ended, before anything else, as a stack that waits for its end
/// does nothing else meanwhile. An inquiry that ended before the link is not ended twice. With no
/// link the model runs the guest's inquiries itself, and tells the host at the end of each; the
/// release waits for none.
#[test]
fn an_inquiry_ends_with_its_link() {
    let a = Arbiter::new();
    let told = Arc::new(Told::default());
    let d = a.silent_device(&told);
    let accepted = h4::event(commands::COMMAND_STATUS, &[0, 1, 0x01, 0x04]);
    let over = commands::inquiry_complete();
    let failed = h4::event(commands::HARDWARE_ERROR, &[0]);
    let general = [0x33, 0x8b, 0x9e, 1, 0];
    let inquiry = command(commands::INQUIRY, &general);
    for (sent, then) in [
        (vec![&accepted], vec![&over, &failed]),
        (vec![&accepted, &over], vec![&failed]),
        (vec![], vec![&accepted, &over]),
    ] {
        d.write(&inquiry);
        let mut link = a.take();
        assert_eq!(link.command().0, HELLO);
        assert_eq!(link.command(), (commands::INQUIRY, general.to_vec()));
        for event in sent {
            link.send(event);
            assert_eq!(&take(&d, event.len()), event);
        }
        drop(link);
        for event in then {
            assert_eq!(&take(&d, event.len()), event);
        }
        assert_eq!(d.pending(), 0);
        d.reset();
    }
    let alone = Arbiter::absent();
    let told = Arc::new(Told::default());
    let d = alone.device(&told);
    d.write(&inquiry);
    assert_eq!(take(&d, accepted.len()), accepted);
    assert_eq!(told.0.load(Ordering::Relaxed), 0);
    assert_eq!(take(&d, over.len()), over);
    let deadline = Instant::now() + PATIENCE;
    while told.0.load(Ordering::Relaxed) == 0 {
        assert!(Instant::now() < deadline, "the host was not told");
        std::thread::sleep(Duration::from_millis(1));
    }
    d.write(&command(commands::INQUIRY, &[0x33, 0x8b, 0x9e, 0x30, 0]));
    assert_eq!(take(&d, accepted.len()), accepted);
    let releasing = Instant::now();
    drop(d);
    assert!(releasing.elapsed() < PATIENCE, "the release waited");
    assert_eq!(Arc::strong_count(&told), 1, "the release let the host go");
}

/// A service that dies again after each return: the guest is told that its controller failed a
/// few times, and then no more, and its own resets link only as often as leaves the service's
/// unit below its limit of starts.
#[test]
fn a_service_that_keeps_dying_does_not_keep_the_guest_resetting() {
    let a = Arbiter::new();
    let d = a.silent_device(&Arc::new(Told::default()));
    let done = commands::complete(0x0c03, &[0]);
    let failed = h4::event(commands::HARDWARE_ERROR, &[0]);
    for time in 0..LINKS_MOST {
        d.write(&command(0x0c03, &[]));
        let mut link = a.take();
        assert_eq!(link.command().0, HELLO);
        assert_eq!(link.command().0, 0x0c03);
        link.send(&done);
        assert_eq!(take(&d, done.len()), done);
        drop(link);
        let ended = u64::try_from(time).unwrap() + 1;
        counted(&d, "sharing", "link ended: the arbiter closed it", ended);
        if time < FAILURES_MOST {
            assert_eq!(take(&d, failed.len()), failed);
        }
        assert_eq!(d.pending(), 0, "time {time}");
    }
    d.write(&command(0x0c03, &[]));
    assert_eq!(take(&d, done.len()), done, "the model's");
    assert!(a.idle(), "no other link");
}

/// A service that can't share closes the link with nothing served: the guest's resets right after
/// make no other link, each answered by the model, so the service is not started again for each.
#[test]
fn a_service_that_cannot_share_is_not_started_at_every_reset() {
    let a = Arbiter::new();
    let d = a.silent_device(&Arc::new(Told::default()));
    let reset = command(0x0c03, &[]);
    let done = commands::complete(0x0c03, &[0]);
    d.write(&reset);
    drop(a.take());
    assert_eq!(take(&d, done.len()), done);
    for _ in 0..5 {
        d.write(&reset);
        assert_eq!(take(&d, done.len()), done);
    }
    d.reset();
    d.write(&reset);
    assert_eq!(take(&d, done.len()), done);
    assert!(a.idle(), "no other link");
    let name = "not linked: the last links ended too soon";
    assert_eq!(count(&d, "sharing", name), 6);
}

/// The waits between links: each link that ended with nothing served makes the next wait longer,
/// up to a bound, one that served the guest ends the wait, and however the links end, a guest that
/// links as often as it may makes fewer than 5 in any 60 s, the most starts the service's unit
/// takes. A link that served the guest until its own power-on costs nothing.
#[test]
fn the_links_stay_below_the_service_units_limit_of_starts() {
    let start = Instant::now();
    let at = |s: u64| start + Duration::from_secs(s);
    let mut pace = Pace::default();
    let mut waits = Vec::new();
    let mut now = 0;
    for _ in 0..6 {
        pace.ended(at(now), true, false);
        let next = (now..).find(|s| pace.may_link(at(*s))).unwrap();
        waits.push(next - now);
        now = next;
    }
    assert_eq!(waits, [5, 10, 20, 40, 40, 40]);
    pace.ended(at(now), true, true);
    assert!(pace.may_link(at(now)), "it served the guest");
    for (by_arbiter, served) in [(true, false), (true, true), (false, false)] {
        let mut pace = Pace::default();
        let links: Vec<u64> = (0..600)
            .filter(|s| {
                let may = pace.may_link(at(*s));
                if may {
                    pace.ended(at(*s), by_arbiter, served);
                }
                may
            })
            .collect();
        for few in links.windows(5) {
            assert!(few[4] - few[0] > 60, "{few:?}");
        }
        assert!(links.len() > 10, "it goes on linking");
    }
    let mut pace = Pace::default();
    for s in 0..100 {
        pace.ended(at(s), false, true);
        assert!(pace.may_link(at(s)));
    }
}

/// The waits between looks: each link in a row that ended before it had lasted doubles the next,
/// served or not, a look's or the guest's, up to a bound; one that lasted ends that.
#[test]
fn the_looks_for_a_service_get_rarer_while_its_links_end_soon() {
    let start = Instant::now();
    let at = |s: u64| start + Duration::from_secs(s);
    let mut pace = Pace::default();
    let mut waits = vec![pace.look_wait().as_secs()];
    for time in 0..8 {
        pace.linked(at(time));
        match time % 3 {
            0 => pace.look_ended(at(time), true),
            served => pace.ended(at(time + 1), true, served == 1),
        }
        waits.push(pace.look_wait().as_secs());
    }
    assert_eq!(waits, [5, 10, 20, 40, 80, 160, 300, 300, 300]);
    pace.linked(at(10));
    pace.ended(at(80), true, true);
    assert_eq!(pace.look_wait().as_secs(), 5, "it lasted");
    let mut pace = Pace::default();
    pace.look_ended(at(0), true);
    assert!(pace.may_link(at(0)), "the guest's own link waits for none");
}

/// The answer to HCI Reset, and the event of a controller that failed.
fn done() -> Vec<u8> {
    commands::complete(commands::RESET, &[0])
}

/// See [`done`].
fn failed() -> Vec<u8> {
    h4::event(commands::HARDWARE_ERROR, &[0])
}

/// A device no arbiter listens for, whose guest has reset its controller and uses it, and the
/// arbiter that then starts.
fn started_later() -> (Arbiter, Device) {
    started_later_at(ADDRESS)
}

/// See [`started_later`]: the device made with `address`.
fn started_later_at(address: [u8; 6]) -> (Arbiter, Device) {
    let mut a = Arbiter::absent();
    let d = a.device_at(address, &Arc::new(Told::default()));
    d.write(&command(commands::RESET, &[]));
    assert_eq!(take(&d, done().len()), done());
    used(&d);
    a.listener = Some(UnixListener::bind(&a.socket.0).unwrap());
    (a, d)
}

/// The guest reads LE's buffer size, and the model answers it.
fn used(d: &Device) {
    d.write(&command(0x2002, &[]));
    assert_eq!(returns(&take(d, 6 + 4), 0x2002)[0], 0);
}

/// The link of the device's next look, the guest's identity taken: the look's own read of the
/// adapter's address comes next.
fn looked(a: &Arbiter, d: &Device) -> Link {
    d.look_now();
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    link
}

/// A service that starts while the machine runs is found by a look: the guest is told that its
/// controller failed once the service answered, and not before, the model answering it until its
/// reset, which goes to the service, as all it sends after.
#[test]
fn a_service_that_starts_later_is_found() {
    let (a, d) = started_later();
    let mut link = looked(&a, &d);
    used(&d);
    assert_eq!(d.pending(), 0, "told nothing before the service answered");
    link.tells(ADAPTER);
    assert_eq!(take(&d, failed().len()), failed());
    used(&d);
    d.write(&command(commands::RESET, &[]));
    assert_eq!(link.command(), (commands::RESET, Vec::new()));
    link.send(&done());
    assert_eq!(take(&d, done().len()), done());
    d.write(&command(0x2002, &[]));
    assert_eq!(link.command().0, 0x2002);
    assert_eq!(d.next_look(), None, "linked");
    assert_eq!(count(&d, "sharing", "found again by a look"), 1);
}

/// A guest that resets its controller before the service answered the look takes the link over:
/// its reset goes on at that answer, and it is told of no failure.
#[test]
fn a_guests_reset_takes_a_looks_link_over() {
    let (a, d) = started_later();
    let mut link = looked(&a, &d);
    d.write(&command(commands::RESET, &[]));
    link.tells(ADAPTER);
    assert_eq!(link.command(), (commands::RESET, Vec::new()));
    link.send(&done());
    assert_eq!(take(&d, done().len()), done());
    d.write(&command(0x2002, &[]));
    assert_eq!(link.command().0, 0x2002, "one reset");
    assert_eq!(d.pending(), 0, "no failure told");
}

/// A service that died and stays away is found once it is back, with no reset of the guest's in
/// between: the guest's first reset, after it was told of the death, found none.
#[test]
fn a_service_that_was_away_is_found_when_it_is_back() {
    let (mut a, d) = started_later();
    d.write(&command(commands::RESET, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    assert_eq!(link.command().0, commands::RESET);
    link.send(&done());
    assert_eq!(take(&d, done().len()), done());
    a.listener = None;
    std::fs::remove_file(&a.socket.0).unwrap();
    drop(link);
    assert_eq!(take(&d, failed().len()), failed());
    d.write(&command(commands::RESET, &[]));
    assert_eq!(take(&d, done().len()), done(), "the model's");
    used(&d);
    a.listener = Some(UnixListener::bind(&a.socket.0).unwrap());
    let mut link = looked(&a, &d);
    link.tells(ADAPTER);
    assert_eq!(take(&d, failed().len()), failed());
}

/// A look at a service that can't share, or that has another guest, tells the guest nothing, and
/// the next look is due. A guest whose last command was HCI Reset, its user having turned
/// Bluetooth off, is not looked for: its next reset links.
#[test]
fn a_look_that_finds_no_service_and_a_guest_that_is_off_are_left_alone() {
    let (a, d) = started_later();
    drop(looked(&a, &d));
    counted(&d, "sharing", "link ended: the arbiter closed it", 1);
    assert_eq!(d.pending(), 0, "the guest hears nothing");
    assert!(d.next_look().is_some());
    drop(d);
    let (mut a, d) = started_later();
    a.listener = None;
    std::fs::remove_file(&a.socket.0).unwrap();
    d.write(&command(commands::RESET, &[]));
    assert_eq!(take(&d, done().len()), done());
    a.listener = Some(UnixListener::bind(&a.socket.0).unwrap());
    d.look_now();
    let deadline = Instant::now() + PATIENCE;
    while d.next_look().is_some() {
        assert!(Instant::now() < deadline, "the look not over in time");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(a.idle(), "no link while it is off");
    d.write(&command(commands::RESET, &[]));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
}

/// While linked, the guest's classic commands go to the arbiter, as its LE commands do: a
/// connection's creation and acceptance, the pairing's replies, inquiry and names, the
/// synchronous links and the writes of the adapter's single-valued state. The model keeps only
/// the commands of its own controller ([`KEPT`]) and the vendor commands.
#[test]
fn a_linked_model_forwards_the_guests_classic_commands() {
    for opcode in [
        0x0401, // Inquiry
        0x0405, // Create Connection
        0x0409, // Accept Connection Request
        0x040b, // Link Key Request Reply
        0x0419, // Remote Name Request
        0x0428, // Setup Synchronous Connection
        0x043d, // Enhanced Setup Synchronous Connection
        0x080b, // Switch Role
        0x080f, // Write Default Link Policy Settings
        0x0c01, // Set Event Mask
        0x0c13, // Write Local Name
        0x0c1a, // Write Scan Enable
        0x0c24, // Write Class of Device
        0x0c26, // Write Voice Setting
        0x0c56, // Write Simple Pairing Mode
        0x0c5b, // Write Default Erroneous Data Reporting
        0x100b, // Read Local Supported Codecs
    ] {
        assert!(forwards(opcode), "{opcode:#06x} goes to the arbiter");
        assert!(
            super::shared(opcode),
            "{opcode:#06x}: its bit is the arbiter's"
        );
    }
    let vendor = [0xfc01, 0xfc4c, 0xfc79, 0xfcfe, HELLO];
    for opcode in KEPT.into_iter().chain(vendor).chain([0x0000]) {
        assert!(!forwards(opcode), "{opcode:#06x} is the model's");
    }
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    let mut create = vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
    create.extend_from_slice(&[0x18, 0xcc, 0x01, 0x00, 0x00, 0x00, 0x01]);
    d.write(&command(0x0405, &create));
    assert_eq!(link.command(), (0x0405, create));
    d.write(&command(0x0c13, &[0x61; 248]));
    assert_eq!(link.command(), (0x0c13, vec![0x61; 248]));
    assert_eq!(d.pending(), 0, "the arbiter answers them");
    // The arbiter's Command Status for the create comes back to the guest as it is.
    let status = h4::event(0x0f, &[0x00, 0x01, 0x05, 0x04]);
    link.send(&status);
    assert_eq!(take(&d, status.len()), status);
    assert_eq!(count(&d, "commands", "command 0x0405"), 1);
}

/// The model's page 1 of the extended features answers the guest's own writes of secure simple
/// pairing and secure connections, which go to the arbiter: the model keeps them too.
#[test]
fn page_one_answers_the_guests_forwarded_writes() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    for opcode in [0x0c56, 0x0c7a] {
        d.write(&command(opcode, &[1]));
        assert_eq!(link.command(), (opcode, vec![1]));
        link.send(&commands::complete(opcode, &[0]));
        assert_eq!(returns(&take(&d, 6 + 1), opcode), vec![0]);
    }
    d.write(&command(0x1004, &[1]));
    assert_eq!(link.command(), (0x1004, vec![1]));
    // The arbiter's page 1 is the host's: none of it reaches the guest.
    let mut theirs = vec![0, 1, 2];
    theirs.extend_from_slice(&[0xff; 8]);
    link.send(&commands::complete(0x1004, &theirs));
    let page = returns(&take(&d, 6 + 11), 0x1004);
    let mut want = vec![0, 1, identity::MAX_FEATURE_PAGE, 0x01 | 0x08];
    want.resize(11, 0);
    assert_eq!(
        page, want,
        "secure simple pairing and secure connections, the guest's"
    );
}

/// The guest's reads of the model's claims go to the arbiter, and come back merged: the
/// model's commands with the shared ones the arbiter's, and the arbiter's page-0 features with
/// the model's highest page.
#[test]
fn the_guests_reads_of_claims_merge_the_models_and_the_arbiters() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    let le_mask = commands::lookup(0x2001).unwrap().bit.unwrap();
    let address = commands::lookup(0x1009).unwrap().bit.unwrap();
    let local_name = commands::lookup(0x0c14).unwrap().bit.unwrap();
    assert!(has(&with_status(supported_commands()), le_mask));
    assert!(has(&with_status(supported_commands()), local_name));
    d.write(&command(0x1002, &[]));
    assert_eq!(link.command().0, 0x1002);
    let mut theirs = vec![0u8; 65];
    // The arbiter's guest has an LE command the model's table lacks: LE Create Connection
    // (octet 26, bit 4).
    theirs[1 + 26] = 1 << 4;
    link.send(&commands::complete(0x1002, &theirs));
    let map = returns(&take(&d, 6 + 65), 0x1002);
    assert!(!has(&map, le_mask), "a shared command the arbiter lacks");
    assert!(
        !has(&map, local_name),
        "a classic command the arbiter lacks"
    );
    assert!(has(&map, address), "a command the model answers");
    assert!(has(&map, 26 * 8 + 4), "a shared command the arbiter has");
    d.write(&command(0x1003, &[]));
    assert_eq!(link.command().0, 0x1003);
    let mut features = vec![0u8; 9];
    features[1] = 0xff;
    // SCO links with HV2 and HV3 packets (octet 1, bits 3 to 5), which the model's own lack.
    features[2] = 0x38;
    assert_eq!(identity::FEATURES[1] & 0x38, 0);
    link.send(&commands::complete(0x1003, &features));
    let got = returns(&take(&d, 6 + 9), 0x1003);
    assert_eq!(got, features, "the arbiter's features");
    d.write(&command(0x1004, &[0]));
    assert_eq!(link.command(), (0x1004, vec![0]));
    let mut page = vec![0, 0, 2];
    page.extend_from_slice(&features[1..]);
    link.send(&commands::complete(0x1004, &page));
    let got = returns(&take(&d, 6 + 11), 0x1004);
    let mut want = vec![0, 0, identity::MAX_FEATURE_PAGE];
    want.extend_from_slice(&features[1..]);
    assert_eq!(
        got, want,
        "page 0 the arbiter's, the highest page the model's"
    );
}

/// The guest's SCO data goes to the arbiter, as its ACL data does, and the arbiter's comes back
/// to the guest: a call on a synchronous link of the guest's own carries both ways.
#[test]
fn the_guests_sco_data_goes_to_the_arbiter_and_its_comes_back() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    let sco = [h4::SCO, 0x06, 0x00, 0x03, 0xaa, 0xbb, 0xcc];
    d.write(&sco);
    assert_eq!(link.next(), (h4::SCO, sco[1..].to_vec()));
    assert_eq!(count(&d, "sharing", "SCO data to the arbiter"), 1);
    assert_eq!(count(&d, "other", "SCO data from the host"), 0);
    let back = [h4::SCO, 0x06, 0x00, 0x02, 0x11, 0x22];
    link.send(&back);
    assert_eq!(take(&d, back.len()), back);
}

/// The guest's ACL data goes to the arbiter, and the arbiter's comes back to the guest.
#[test]
fn the_guests_acl_data_goes_to_the_arbiter_and_its_comes_back() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    let acl = [h4::ACL, 0x40, 0x20, 0x03, 0x00, 7, 8, 9];
    d.write(&acl);
    assert_eq!(link.next(), (h4::ACL, acl[1..].to_vec()));
    let back = [h4::ACL, 0x40, 0x20, 0x02, 0x00, 5, 6];
    link.send(&back);
    assert_eq!(take(&d, back.len()), back);
}

/// Where the arbiter closes the link (it took another guest, or it ended), the model answers
/// alone, counted; and where nothing listens, it answers alone from the start.
#[test]
fn without_the_arbiter_the_model_answers_alone() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    drop(link);
    counted(&d, "sharing", "link ended: the arbiter closed it", 1);
    d.write(&command(0x2002, &[]));
    assert_eq!(returns(&take(&d, 6 + 4), 0x2002)[0], 0);
    let absent = Arbiter::absent();
    let d = absent.device(&Arc::new(Told::default()));
    assert_eq!(count(&d, "sharing", "no arbiter listening"), 1);
    d.write(&command(0x2002, &[]));
    assert_eq!(returns(&take(&d, 6 + 4), 0x2002)[0], 0);
}

/// The arbiter's bytes the guest does not read are bounded as the model's own answers are:
/// past MAX_PENDING, an event is dropped whole and counted.
#[test]
fn the_arbiters_bytes_past_the_pending_bound_are_dropped_and_counted() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let mut link = a.take();
    assert_eq!(link.command().0, HELLO);
    let event = h4::event(0x3e, &[0x02; 255]);
    let n = MAX_PENDING / event.len() + 2;
    for _ in 0..n {
        link.send(&event);
    }
    counted(&d, "other", "answer dropped: the guest did not read", 1);
    assert!(d.pending() <= MAX_PENDING);
    assert_eq!(d.pending() % event.len(), 0, "dropped whole");
}

/// A link the arbiter takes no more on, past the model's wait, is let go, and the model
/// answers alone.
#[test]
fn a_link_the_arbiter_takes_nothing_on_is_let_go() {
    let a = Arbiter::new();
    let d = a.device(&Arc::new(Told::default()));
    let _link = a.take();
    let mut acl = vec![h4::ACL, 0x40, 0x20, 0xff, 0xff];
    acl.resize(5 + 0xffff, 0);
    let deadline = Instant::now() + PATIENCE;
    while count(&d, "sharing", "link let go: the arbiter took no more") == 0 {
        assert!(Instant::now() < deadline, "the link not let go in time");
        d.write(&acl);
    }
    d.write(&command(0x2002, &[]));
    assert_eq!(returns(&take(&d, 6 + 4), 0x2002)[0], 0);
}

/// The guest's first packet after a power-on (the device's creation, or the adapter's reset)
/// links, and goes to the arbiter after the hello; the power-ons themselves, hundreds in a row
/// as macOS's boot makes them, link nothing, and half a packet does not either. A power-on lets
/// the link go, and the next first packet names the identity again; the device's release waits
/// for its links' threads, which let the host go with them.
#[test]
fn the_first_packet_after_a_power_on_links_and_the_release_ends_the_links() {
    let a = Arbiter::new();
    let told = Arc::new(Told::default());
    let d = a.silent_device(&told);
    for _ in 0..600 {
        d.reset();
    }
    let reset = command(0x0c03, &[]);
    d.write(&reset[..2]);
    assert!(a.idle(), "no link before the guest's first packet");
    d.write(&reset[2..]);
    let mut first = a.take();
    assert_eq!(first.command().0, HELLO);
    assert_eq!(first.command().0, 0x0c03);
    d.write(&reset);
    assert_eq!(first.command().0, 0x0c03);
    assert!(a.idle(), "one link for one power-on");
    d.reset();
    first.closes();
    assert!(a.idle(), "no link at the power-on");
    d.write(&reset);
    let mut second = a.take();
    let (opcode, params) = second.command();
    assert_eq!((opcode, named(&params)), (HELLO, Some(IDENTITY)));
    assert_eq!(count(&d, "sharing", "linked"), 2);
    drop(d);
    second.closes();
    assert_eq!(Arc::strong_count(&told), 1, "the release let the host go");
}

/// A link's thread waits for the link's bytes or its end, and stops as the device lets the link go,
/// without the link's socket having to wake it: here it is neither shut down nor closed. Bytes that
/// wait on a link let go are not read.
#[test]
fn a_links_thread_ends_as_the_link_is_let_go() {
    let (mut arbiter, link) = UnixStream::pair().unwrap();
    let (held, gone) = UnixStream::pair().unwrap();
    arbiter.write_all(&[1]).unwrap();
    assert!(readable(&link, &gone), "bytes wait");
    let mut byte = [0];
    (&link).read_exact(&mut byte).unwrap();
    let (ended, end) = std::sync::mpsc::channel();
    let waiting = (link.try_clone().unwrap(), gone.try_clone().unwrap());
    let thread = std::thread::spawn(move || {
        let _ = ended.send(readable(&waiting.0, &waiting.1));
    });
    let waits = end.recv_timeout(Duration::from_millis(50));
    assert!(
        waits.is_err(),
        "nothing to read, and the link is the device's"
    );
    drop(held);
    assert_eq!(end.recv_timeout(PATIENCE), Ok(false), "the link was let go");
    thread.join().unwrap();
    arbiter.write_all(&[2]).unwrap();
    assert!(!readable(&link, &gone), "bytes on a link let go");

    let (_held, gone) = UnixStream::pair().unwrap();
    (&link).read_exact(&mut byte).unwrap();
    drop(arbiter);
    assert!(readable(&link, &gone), "the link's end is to be read");
    assert_eq!((&link).read(&mut byte).unwrap(), 0);
}

/// An identity is a static random address, or none: its two top bits set and its other 46
/// neither all zeros nor all ones.
#[test]
fn an_identity_is_a_static_random_address_or_none() {
    assert!(valid_identity([0; 6]));
    assert!(valid_identity(IDENTITY));
    assert!(!valid_identity([1, 2, 3, 4, 5, 0x06]), "a public address");
    assert!(!valid_identity([0, 0, 0, 0, 0, 0xc0]));
    assert!(!valid_identity([0xff; 6]));
    assert_eq!(named(&[1, 0, 0, 0, 0, 0, 0]), None, "none named");
    let other_form = [3, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
    assert_eq!(named(&other_form), None, "another form");
    assert!(!named_with_sets(&other_form));
}

/// The hello of a guest that uses advertising sets says so, and every other guest's is what it was
/// before there were any. Only the variable's `1` makes a guest one.
#[test]
fn a_guest_that_uses_advertising_sets_is_named_so() {
    let a = Arbiter::new();
    let told = Arc::new(Told::default());
    for sets in [false, true] {
        let d = a.device_with(ADDRESS, &told, sets);
        d.write(&h4::event(0, &[]));
        let (opcode, params) = a.take().command();
        assert_eq!(opcode, HELLO);
        assert_eq!(params[0], if sets { 2 } else { 1 });
        assert_eq!(named(&params), Some(IDENTITY));
        assert_eq!(named_with_sets(&params), sets);
    }
    assert!(uses_sets(Some("1".as_ref())));
    for other in ["0", "", "2", "yes", "1 "] {
        assert!(!uses_sets(Some(other.as_ref())), "{other:?}");
    }
    assert!(!uses_sets(None));
}

/// The merge keeps the model's answer where the arbiter failed the read, and the arbiter's
/// for any read it does not merge.
#[test]
fn a_failed_read_keeps_the_models_answer() {
    let model = with_status(supported_commands());
    assert_eq!(merge(0x1002, &model, &[0x01]), model);
    assert_eq!(merge(0x1005, &[0, 1], &[0, 2]), vec![0, 2]);
    let shared = KNOWN.iter().filter(|k| super::shared(k.opcode)).count();
    assert!(shared > 0, "the model's table has shared commands");
}
