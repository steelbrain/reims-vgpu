//! An HCI stream as tier 3 speaks it from either side: an adapter's user channel, or the
//! arbiter's guests' socket. What comes is kept in order with the time it was read.

use std::fs::File;
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::OwnedFd;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use reims_vgpu_wireless::bluetooth::h4::{Limits, Split, Splitter};

use super::sys;
use crate::hci::{self, Command, Event};
use crate::tier2::air::{self, Key};
use crate::tier2::guest::{self, Heard};

/// How long a command's answer is waited for, in milliseconds.
const ANSWER_MS: u64 = 5000;

/// One packet.
#[derive(Clone, Debug)]
pub struct Packet {
    /// When it was read, on the wall clock, in nanoseconds.
    pub at: u64,
    /// Its kind.
    pub kind: u8,
    /// Its header and payload.
    pub bytes: Vec<u8>,
}

impl Packet {
    /// The event it is, where it is one.
    pub fn event(&self) -> Option<Event> {
        (self.kind == hci::EVENT).then(|| Event::parse(&self.bytes))
    }

    /// The link and the frame of the ACL data it is, where it is that.
    pub fn data(&self) -> Option<(u16, &[u8])> {
        (self.kind == hci::ACL).then(|| {
            (
                hci::handle_at(&self.bytes, 0),
                self.bytes.get(4..).unwrap_or(&[]),
            )
        })
    }
}

/// The stream, and what came on it.
#[derive(Debug)]
pub struct Stream {
    file: File,
    rx: Receiver<Packet>,
    log: Vec<Packet>,
    /// Where the next packet to be handled is.
    next: usize,
    closed: bool,
}

impl Stream {
    /// The stream on `end`, read by a thread of its own.
    pub fn new(end: OwnedFd) -> io::Result<Stream> {
        let file = File::from(end);
        let reading = file.try_clone()?;
        let (tx, rx) = mpsc::channel();
        #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
        std::thread::Builder::new()
            .name("t3-stream".into())
            .spawn(move || read(reading, &tx))?;
        Ok(Stream {
            file,
            rx,
            log: Vec::new(),
            next: 0,
            closed: false,
        })
    }

    /// Writes `packet`, one H4 packet.
    pub fn send(&mut self, packet: &[u8]) -> Result<(), String> {
        self.file
            .write_all(packet)
            .map_err(|e| format!("a packet not sent: {e}"))
    }

    /// Takes in one more packet, waiting at most `ms` milliseconds for it: whether one came.
    fn more(&mut self, ms: u64) -> bool {
        match self.rx.recv_timeout(Duration::from_millis(ms)) {
            Ok(p) => {
                self.log.push(p);
                true
            }
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => {
                self.closed = true;
                false
            }
        }
    }

    /// The next packet not handled yet, waiting at most `ms` milliseconds for it: an error once
    /// the stream has ended.
    pub fn next(&mut self, ms: u64) -> Result<Option<Packet>, String> {
        if self.log.get(self.next).is_none() && !self.more(ms) {
            return if self.closed {
                Err("the stream ended".into())
            } else {
                Ok(None)
            };
        }
        let packet = self.log.get(self.next).cloned();
        self.next = self.next.saturating_add(1);
        Ok(packet)
    }

    /// Whether the stream ends within `ms` milliseconds.
    pub fn ends_within(&mut self, ms: u64) -> bool {
        let end = sys::now().saturating_add(ms.saturating_mul(1_000_000));
        while !self.closed && sys::now() < end {
            self.more(50);
        }
        self.closed
    }

    /// Sends command `opcode` with `params` and waits for its answer, everything else that comes
    /// meanwhile left to be handled: its return parameters after the status where it succeeded.
    pub fn command(&mut self, opcode: u16, params: &[u8]) -> Result<Vec<u8>, String> {
        while self.more(0) {}
        let mut at = self.log.len();
        let command = Command {
            opcode,
            params: params.to_vec(),
        };
        self.send(&command.h4())?;
        let end = sys::now().saturating_add(ANSWER_MS.saturating_mul(1_000_000));
        loop {
            while let Some(p) = self.log.get(at) {
                at = at.saturating_add(1);
                match guest::heard(p.kind, &p.bytes) {
                    Heard::Answer {
                        opcode: o,
                        status: 0,
                        returns,
                    } if o == opcode => return Ok(returns),
                    Heard::Answer {
                        opcode: o, status, ..
                    } if o == opcode => return Err(format!("{opcode:#06x}: status {status:#04x}")),
                    _ => {}
                }
            }
            if self.closed || sys::now() >= end {
                return Err(format!("{opcode:#06x}: no answer"));
            }
            self.more(100);
        }
    }

    /// Answers `event` where pairing or linking asks for an answer ([`air::reply`]), `key` the
    /// link key both sides hold, which a new pairing makes.
    pub fn pair(
        &mut self,
        event: &Event,
        key: &mut Option<Key>,
        takes: bool,
    ) -> Result<(), String> {
        if let Some(new) = air::new_key(event) {
            *key = Some(new);
        }
        if let Some((opcode, params)) = air::reply(event, key.as_ref(), takes) {
            self.command(opcode, &params)?;
        }
        Ok(())
    }
}

/// The reader's thread: each packet, until the stream ends or no one listens.
fn read(mut file: File, tx: &Sender<Packet>) {
    let mut split = Splitter::new(Limits::SPEC);
    let mut buf = vec![0u8; crate::runner::READ_BYTES];
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        let at = sys::now();
        for s in split.feed(buf.get(..n).unwrap_or(&[])) {
            if let Split::Packet { kind, bytes } = s
                && tx.send(Packet { at, kind, bytes }).is_err()
            {
                return;
            }
        }
    }
}
