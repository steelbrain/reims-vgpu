//! The scripted guest's end: its stream on the arbiter's guests' socket, what it heard kept in
//! order with the time it was read, and its flood of ACL data, sent as fast as the arbiter's
//! completions give its buffers back.

use std::io::{self, ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::thread::JoinHandle;
use std::time::Duration;

use super::sys;
use crate::tier2::guest::{self, Heard, Reader};
use crate::tier2::peers;

/// How long a command's answer is waited for, in milliseconds.
const ANSWER_MS: u64 = 5000;

/// The guest's end.
#[derive(Debug)]
pub struct Guest {
    stream: UnixStream,
    rx: Receiver<(u64, Heard)>,
    heard: Vec<(u64, Heard)>,
    completed: Arc<AtomicU32>,
    closed: bool,
}

impl Guest {
    /// Connects to the guests' socket at `path`, trying for at most 3 s, and says its hello
    /// naming [`peers::IDENTITY`].
    pub fn attach(path: &Path) -> io::Result<Guest> {
        let end = sys::now().saturating_add(3_000_000_000);
        let stream = loop {
            match UnixStream::connect(path) {
                Ok(s) => break s,
                Err(e) if sys::now() >= end => return Err(e),
                Err(_) => std::thread::sleep(Duration::from_millis(50)),
            }
        };
        let mut reading = stream.try_clone()?;
        let (tx, rx) = mpsc::channel();
        let completed = Arc::new(AtomicU32::new(0));
        let counted = Arc::clone(&completed);
        #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
        std::thread::Builder::new()
            .name("t2-guest".into())
            .spawn(move || read(&mut reading, &tx, &counted))?;
        let mut g = Guest {
            stream,
            rx,
            heard: Vec::new(),
            completed,
            closed: false,
        };
        g.send(&guest::hello(peers::IDENTITY))?;
        Ok(g)
    }

    /// Writes `bytes`, H4 packets, on the stream.
    pub fn send(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.stream.write_all(bytes)
    }

    /// Takes in what the reader heard so far.
    fn drain(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(h) => self.heard.push(h),
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.closed = true;
                    return;
                }
            }
        }
    }

    /// Where what it hears from now on begins.
    pub fn mark(&mut self) -> usize {
        self.drain();
        self.heard.len()
    }

    /// What it heard from `from` on.
    pub fn since(&mut self, from: usize) -> &[(u64, Heard)] {
        self.drain();
        self.heard.get(from..).unwrap_or(&[])
    }

    /// The first thing heard from `from` on for which `pred` holds, waiting at most `ms`
    /// milliseconds for it: its place.
    pub fn wait(&mut self, from: usize, ms: u64, pred: impl Fn(&Heard) -> bool) -> Option<usize> {
        let end = sys::now().saturating_add(ms.saturating_mul(1_000_000));
        let mut at = from;
        loop {
            self.drain();
            while let Some((_, h)) = self.heard.get(at) {
                if pred(h) {
                    return Some(at);
                }
                at = at.saturating_add(1);
            }
            let now = sys::now();
            if now >= end || self.closed {
                return None;
            }
            match self
                .rx
                .recv_timeout(Duration::from_nanos(end.saturating_sub(now)))
            {
                Ok(h) => self.heard.push(h),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => self.closed = true,
            }
        }
    }

    /// Sends command `opcode` with `params` and waits for its answer: its return parameters
    /// after the status where it succeeded, else what went wrong.
    pub fn command(&mut self, opcode: u16, params: &[u8]) -> Result<Vec<u8>, String> {
        let from = self.mark();
        self.send(&guest::command(opcode, params))
            .map_err(|e| format!("G's {opcode:#06x}: not sent: {e}"))?;
        let at = self
            .wait(
                from,
                ANSWER_MS,
                |h| matches!(h, Heard::Answer { opcode: o, .. } if *o == opcode),
            )
            .ok_or_else(|| format!("G's {opcode:#06x}: no answer within {ANSWER_MS} ms"))?;
        match self.heard.get(at).map(|(_, h)| h) {
            Some(Heard::Answer {
                status: 0, returns, ..
            }) => Ok(returns.clone()),
            Some(Heard::Answer { status, .. }) => {
                Err(format!("G's {opcode:#06x}: status {status:#04x}"))
            }
            _ => Err(format!("G's {opcode:#06x}: no answer")),
        }
    }

    /// Whether its stream ends within `ms` milliseconds.
    pub fn ends_within(&mut self, ms: u64) -> bool {
        let from = self.mark();
        let _ = self.wait(from, ms, |_| false);
        self.closed
    }

    /// Starts its flood: ACL data on link `handle`, numbered writes of [`peers::AUDIO_PDU`]
    /// bytes to the guest peer's attribute, at most `credits` on R at once.
    pub fn flood(&self, handle: u16, credits: u32) -> io::Result<Flood> {
        let stream = self.stream.try_clone()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let completed = Arc::clone(&self.completed);
        #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
        let thread = std::thread::Builder::new()
            .name("t2-flood".into())
            .spawn(move || flood(stream, handle, credits, &completed, &stopped))?;
        Ok(Flood { stop, thread })
    }
}

/// A running flood.
#[derive(Debug)]
pub struct Flood {
    stop: Arc<AtomicBool>,
    thread: JoinHandle<u32>,
}

impl Flood {
    /// Stops it: the packets it sent.
    pub fn stop(self) -> u32 {
        self.stop.store(true, Ordering::Release);
        self.thread.join().unwrap_or(0)
    }
}

/// The reader's thread: what the stream says, heard packet by packet, until it ends; each
/// Number Of Completed Packets also counted into `completed`.
fn read(stream: &mut UnixStream, tx: &Sender<(u64, Heard)>, completed: &AtomicU32) {
    let mut reader = Reader::default();
    let mut buf = vec![0u8; 8192];
    loop {
        let n = match stream.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        let now = sys::now();
        for h in reader.feed(buf.get(..n).unwrap_or(&[])) {
            if let Heard::Completed(each) = &h {
                let n: u32 = each
                    .iter()
                    .map(|(_, c)| u32::from(*c))
                    .fold(0, u32::saturating_add);
                completed.fetch_add(n, Ordering::AcqRel);
            }
            if tx.send((now, h)).is_err() {
                return;
            }
        }
    }
}

/// The flood's thread: until stopped or the stream fails, the packets it sent.
fn flood(
    mut stream: UnixStream,
    handle: u16,
    credits: u32,
    completed: &AtomicU32,
    stop: &AtomicBool,
) -> u32 {
    let base = completed.load(Ordering::Acquire);
    let mut sent: u32 = 0;
    while !stop.load(Ordering::Acquire) {
        let done = completed.load(Ordering::Acquire).wrapping_sub(base);
        if sent.wrapping_sub(done) < credits {
            let pdu = peers::pdu(peers::WRITE, peers::FLOOD_HANDLE, sent, peers::AUDIO_PDU);
            if stream
                .write_all(&guest::acl(handle, &peers::frame(&pdu)))
                .is_err()
            {
                break;
            }
            sent = sent.wrapping_add(1);
        } else {
            std::thread::sleep(Duration::from_micros(500));
        }
    }
    sent
}
