//! The monitor channel, read on a thread of its own: every packet of every controller of the
//! guest kernel's, with the kernel's stamp of it, kept in order for the items to look back on.
//! An ACL packet keeps only its first bytes, which hold its handle and the number its ATT PDU
//! carries.

use std::io::ErrorKind;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use super::sys;
use crate::tier2::monitor::{self, Kind, Packet};

/// The bytes of an ACL packet's payload kept: its header, the L2CAP header, the ATT opcode and
/// handle, and the number.
const ACL_KEPT: usize = 32;

/// One packet the monitor saw.
#[derive(Clone, Debug)]
pub struct Seen {
    /// The kernel's stamp of it, on the wall clock, in nanoseconds.
    pub stamp: u64,
    /// The packet.
    pub packet: Packet,
}

/// What the monitor saw so far.
#[derive(Debug)]
pub struct Watch {
    rx: Receiver<Seen>,
    seen: Vec<Seen>,
}

impl Watch {
    /// Opens the monitor channel and starts its thread.
    pub fn start() -> std::io::Result<Watch> {
        let fd = sys::hci_socket(sys::MONITOR)?;
        let (tx, rx) = mpsc::channel();
        #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
        std::thread::Builder::new()
            .name("t2-monitor".into())
            .spawn(move || run(&fd, &tx))?;
        Ok(Watch {
            rx,
            seen: Vec::new(),
        })
    }

    /// Takes in what the thread read so far.
    fn drain(&mut self) {
        while let Ok(s) = self.rx.try_recv() {
            self.seen.push(s);
        }
    }

    /// Where the packets from now on begin.
    pub fn mark(&mut self) -> usize {
        self.drain();
        self.seen.len()
    }

    /// The packets from `from` on.
    pub fn since(&mut self, from: usize) -> &[Seen] {
        self.drain();
        self.seen.get(from..).unwrap_or(&[])
    }

    /// The first packet from `from` on for which `pred` holds, waiting at most `ms`
    /// milliseconds for it: its place.
    pub fn wait(&mut self, from: usize, ms: u64, pred: impl Fn(&Seen) -> bool) -> Option<usize> {
        let end = sys::now().saturating_add(ms.saturating_mul(1_000_000));
        let mut at = from;
        loop {
            self.drain();
            while let Some(s) = self.seen.get(at) {
                if pred(s) {
                    return Some(at);
                }
                at = at.saturating_add(1);
            }
            let now = sys::now();
            if now >= end {
                return None;
            }
            match self
                .rx
                .recv_timeout(Duration::from_nanos(end.saturating_sub(now)))
            {
                Ok(s) => self.seen.push(s),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return None,
            }
        }
    }

    /// The packet at `at`.
    pub fn at(&self, at: usize) -> Option<&Seen> {
        self.seen.get(at)
    }
}

/// The monitor's thread: each packet read, parsed and sent on, until the channel fails.
fn run(fd: &OwnedFd, tx: &Sender<Seen>) {
    let mut buf = vec![0u8; 6usize.saturating_add(crate::runner::READ_BYTES)];
    loop {
        match sys::read_stamped(fd.as_raw_fd(), &mut buf) {
            Ok((n, stamp)) => {
                let Some(mut packet) = monitor::parse(buf.get(..n).unwrap_or(&[])) else {
                    continue;
                };
                match packet.kind {
                    Kind::Other(_) => continue,
                    Kind::AclTx | Kind::AclRx => packet.payload.truncate(ACL_KEPT),
                    _ => {}
                }
                if tx.send(Seen { stamp, packet }).is_err() {
                    return;
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => {
                println!("T2-LOG the monitor channel failed: {e}");
                return;
            }
        }
    }
}
