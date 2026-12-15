//! The runner over socketpairs: R's side runs the virtual controller in a thread of its own, A
//! runs in another, and the test plays H and G. Every wait has a deadline, which real time
//! bounds.
#![expect(
    clippy::disallowed_methods,
    reason = "a wait's deadline is real time, which is what it bounds"
)]

use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::sync::mpsc;
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

use reims_vgpu_wireless::bluetooth::h4::{Limits, Split, Splitter};

use super::{Death, Ends, GUEST_CLOSED, run};
use crate::arbiter::{Arbiter, Config};
use crate::hci::{self, Command, Event};
use crate::virt::{Caps, Peer, Virt};

/// How long a test waits for what it waits on before it fails.
const PATIENCE: Duration = Duration::from_secs(10);

/// A peer on the air, over LE.
const KEYBOARD: [u8; 6] = [0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xc6];

/// A stack's side of its end: the stream, and the packets split from it.
struct Side {
    stream: UnixStream,
    split: Splitter,
}

impl Side {
    /// `stream`, read in short waits.
    fn new(stream: UnixStream) -> Side {
        stream
            .set_read_timeout(Some(Duration::from_millis(20)))
            .unwrap();
        Side {
            stream,
            split: Splitter::new(Limits::SPEC),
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
        let mut buf = [0u8; 4096];
        while Instant::now() < deadline {
            let n = match self.stream.read(&mut buf) {
                Ok(0) => panic!("{what}: the end closed"),
                Ok(n) => n,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue;
                }
                Err(e) => panic!("{what}: {e}"),
            };
            for split in self.split.feed(&buf[..n]) {
                if let Split::Packet { kind, bytes } = split
                    && kind == hci::EVENT
                    && want(&Event::parse(&bytes))
                {
                    return;
                }
            }
        }
        panic!("{what}: none within {PATIENCE:?}");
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

/// A running in a thread of its own over socketpairs, R's side the virtual controller in
/// another, and the test's sides of H's, G's and the stop end.
struct Running {
    host: Side,
    guest: Side,
    stop: UnixStream,
    /// R's side, to close it.
    r: UnixStream,
    runner: JoinHandle<(std::io::Result<Death>, Arbiter)>,
    /// Told, once R's side read its end's close, how many links R had then and how many once
    /// released.
    r_ended: mpsc::Receiver<(usize, usize)>,
}

/// R's side: `virt` over `stream`, its radio a round each read's wait, until R's end closes;
/// R is then released, as the kernel releases it.
fn r_side(mut stream: UnixStream, mut virt: Virt, ended: mpsc::Sender<(usize, usize)>) {
    stream
        .set_read_timeout(Some(Duration::from_millis(5)))
        .unwrap();
    let mut buf = vec![0u8; 4096];
    'run: loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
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

/// A over R, `virt`, running.
fn start(virt: Virt) -> Running {
    let (a_real, r_real) = UnixStream::pair().unwrap();
    let (a_host, host) = UnixStream::pair().unwrap();
    let (a_guest, guest) = UnixStream::pair().unwrap();
    let (a_stop, stop) = UnixStream::pair().unwrap();
    let (ended, r_ended) = mpsc::channel();
    let r = r_real.try_clone().unwrap();
    Builder::new()
        .name("r".into())
        .spawn(move || r_side(r_real, virt, ended))
        .unwrap();
    let runner = Builder::new()
        .name("a".into())
        .spawn(move || {
            let mut a = Arbiter::new(Config::default());
            let ends = Ends {
                real: a_real.into(),
                host: a_host.into(),
                guest: a_guest.into(),
            };
            let death = run(&mut a, ends, a_stop.into());
            (death, a)
        })
        .unwrap();
    Running {
        host: Side::new(host),
        guest: Side::new(guest),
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

/// R8, tier 1: A dies while the host has a link. H's end and G's end close, and R's end
/// closes within a bounded wait, the kernel then releasing R, whose links end.
#[test]
fn r8_when_a_dies_its_ends_close_and_rs_links_end() {
    let mut virt = r();
    virt.air.peers.push(Peer::connectable(0, KEYBOARD));
    let mut t = start(virt);
    t.host.send(0x2001, &[0xff; 8]);
    t.host.answer(0x2001);
    t.host.send(0x2043, &ext_create(KEYBOARD));
    t.host.until("the host's link", |e| {
        let sub = hci::u8_at(&e.params, 0);
        e.code == hci::LE_META && matches!(sub, 0x01 | 0x0a | 0x29) && e.params[1] == 0
    });
    drop(t.stop);
    let (death, _) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    t.host.closes("H's end");
    t.guest.closes("G's end");
    let links = t.r_ended.recv_timeout(PATIENCE);
    assert_eq!(links, Ok((1, 0)), "R's end closed, its link ended");
}

/// R's end closing ends A, R being gone: H's and G's ends close.
#[test]
fn when_rs_end_closes_a_dies() {
    let mut t = start(r());
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    t.r.shutdown(Shutdown::Both).unwrap();
    let (death, _) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::RealGone);
    t.host.closes("H's end");
    t.guest.closes("G's end");
}

/// A guest that stops reading never stalls the host: its end holds one packet partly
/// written, A's queue for it fills and drops whole, counted, and the host's commands are
/// answered all the while.
#[test]
fn a_guest_that_stops_reading_never_stalls_the_host() {
    let mut t = start(r());
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    let version = Command {
        opcode: 0x1001,
        params: Vec::new(),
    }
    .h4();
    let mut writer = t.guest.stream.try_clone().unwrap();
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
    t.guest.stream.shutdown(Shutdown::Both).unwrap();
    t.host.send(0x1001, &[]);
    t.host.answer(0x1001);
    drop(t.stop);
    let (death, a) = t.runner.join().unwrap();
    assert_eq!(death.unwrap(), Death::Stopped);
    assert_eq!(a.count(GUEST_CLOSED), 1);
}
