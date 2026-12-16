//! mgmt, as tier 2 stands in for BlueZ: commands sent on the kernel's control channel, and every
//! event it gives kept in order with the time it was read, so an item looks back on what came
//! while it waited for something else.

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;

use super::sys;
use crate::tier2::mgmt::{self, Event, Op};

/// How long a command's answer is waited for by default, in milliseconds.
pub const ANSWER_MS: u64 = 10_000;

/// One event mgmt gave.
#[derive(Clone, Debug)]
pub struct Logged {
    /// When it was read, on the wall clock, in nanoseconds.
    pub stamp: u64,
    /// The controller it is about.
    pub index: u16,
    /// What it told.
    pub event: Event,
}

/// The control channel, and what it gave so far.
#[derive(Debug)]
pub struct Control {
    file: File,
    log: Vec<Logged>,
}

impl Control {
    /// Opens the control channel and reads the index list, which also asks the kernel for the
    /// controllers' comings and goings: the indexes there now.
    pub fn open() -> io::Result<(Control, Vec<u16>)> {
        let fd = sys::hci_socket(sys::CONTROL)?;
        let mut c = Control {
            file: File::from(fd),
            log: Vec::new(),
        };
        let returns = c
            .call(Op::ReadIndexList, mgmt::NO_INDEX, &[], ANSWER_MS)
            .map_err(io::Error::other)?;
        Ok((c, mgmt::indexes(&returns)))
    }

    /// Where the events from now on begin.
    pub fn mark(&mut self) -> usize {
        while self.read_one(0).unwrap_or(false) {}
        self.log.len()
    }

    /// The events from `from` on.
    pub fn since(&mut self, from: usize) -> &[Logged] {
        while self.read_one(0).unwrap_or(false) {}
        self.log.get(from..).unwrap_or(&[])
    }

    /// The event at `at`.
    pub fn at(&self, at: usize) -> Option<&Logged> {
        self.log.get(at)
    }

    /// Reads one event if one comes within `ms` milliseconds: whether one came.
    fn read_one(&mut self, ms: u64) -> io::Result<bool> {
        if !sys::readable(self.file.as_raw_fd(), ms)? {
            return Ok(false);
        }
        let mut buf = [0u8; 4096];
        let n = self.file.read(&mut buf)?;
        if let Some((index, event)) = mgmt::parse(buf.get(..n).unwrap_or(&[])) {
            self.log.push(Logged {
                stamp: sys::now(),
                index,
                event,
            });
        }
        Ok(true)
    }

    /// The first event from `from` on for which `pred` holds, waiting at most `ms`
    /// milliseconds for it: its place.
    pub fn wait(
        &mut self,
        from: usize,
        ms: u64,
        pred: impl Fn(u16, &Event) -> bool,
    ) -> Option<usize> {
        let end = sys::now().saturating_add(ms.saturating_mul(1_000_000));
        let mut at = from;
        loop {
            while let Some(l) = self.log.get(at) {
                if pred(l.index, &l.event) {
                    return Some(at);
                }
                at = at.saturating_add(1);
            }
            let now = sys::now();
            if now >= end {
                return None;
            }
            let left = end.saturating_sub(now).checked_div(1_000_000).unwrap_or(0);
            if self.read_one(left.max(1)).is_err() {
                return None;
            }
        }
    }

    /// Sends `op` for controller `index` with `params` and waits at most `ms` milliseconds for
    /// its answer: its return parameters where it succeeded, else what went wrong.
    pub fn call(&mut self, op: Op, index: u16, params: &[u8], ms: u64) -> Result<Vec<u8>, String> {
        let from = self.mark();
        self.file
            .write_all(&mgmt::command(op, index, params))
            .map_err(|e| format!("{op:?} on hci{index}: not sent: {e}"))?;
        let code = op.code();
        let at = self
            .wait(from, ms, |i, e| {
                i == index
                    && matches!(e, Event::Complete { opcode, .. } | Event::Status { opcode, .. }
                        if *opcode == code)
            })
            .ok_or_else(|| format!("{op:?} on hci{index}: no answer within {ms} ms"))?;
        match self.log.get(at).map(|l| &l.event) {
            Some(Event::Complete {
                status: 0, returns, ..
            }) => Ok(returns.clone()),
            Some(Event::Complete { status, .. } | Event::Status { status, .. }) => {
                Err(format!("{op:?} on hci{index}: status {status:#04x}"))
            }
            _ => Err(format!("{op:?} on hci{index}: no answer")),
        }
    }
}
