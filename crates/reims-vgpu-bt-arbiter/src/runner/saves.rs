//! The runner's saves, made on a thread of their own. A save ends in a sync, which waits for the
//! disk, and a disk with much to write can take seconds to answer one: on the runner's thread that
//! would leave the host's commands and the guest's unanswered as long, and Linux gives a
//! controller 2 s (HCI_CMD_TIMEOUT, include/net/bluetooth/hci.h).
//!
//! The thread is given one save at a time. While it makes one, what the arbiter wants saved next
//! waits here, the newest records in place of any older, so at most one save of each kind waits.
//! It says each save's end over a socket pair, whose end the runner's poll waits on too.
//!
//! **What waits for its save.** A stand-in key the bridge hands a guest ([`crate::arbiter`]'s
//! module `bridge`) means something only through the records: a guest that kept one of which a
//! crash or a power cut lost the record would have to pair the device again. So the guest's
//! packets, the stand-in's Link Key Notification among them, wait until the records with it are
//! saved, for at most [`HOLD_MS`]. No other packet waits for a save: every other key the records
//! hold is one that a stack or the peer holds itself, and the host's packets never wait.

use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::mpsc::{self, SyncSender};
use std::thread::JoinHandle;

use super::{RECORDS_UNSAVED, SETS_UNSAVED};
use crate::arbiter::Arbiter;
use crate::claims::Claims;

/// The longest a guest's packets wait for the save of a stand-in key, in milliseconds (INFERRED:
/// half of what Linux gives a controller to answer a command; a disk that is not busy syncs in
/// some milliseconds).
pub(super) const HOLD_MS: u64 = 1000;

/// The kind counted where a guest heard a stand-in key before the records with it were saved.
pub(super) const HELD_LONG: &str =
    "a guest heard a stand-in key before it was saved: the save took too long";

/// One thing to save.
pub(super) enum Save {
    /// The records' bytes ([`Arbiter::records_to_save`]).
    Records(Vec<u8>),
    /// How many advertising sets a guest gets on R, as what the arbiter knows of R says.
    Sets(Box<Claims>),
}

/// What makes the saves, on their thread: Err where one failed.
pub(super) type Writer = Box<dyn FnMut(Save) -> io::Result<()> + Send>;

/// The saves' thread, what it makes, and what waits for it.
pub(super) struct Saver {
    /// Where the thread takes its next save from: None once it is gone.
    saves: Option<SyncSender<Save>>,
    /// Where it says each save's end: a byte, 1 where it succeeded.
    ends: UnixStream,
    thread: JoinHandle<()>,
    /// The kind counted where the save the thread makes fails, while it makes one.
    making: Option<&'static str>,
    /// Whether the records are saved.
    keeps_records: bool,
    /// Whether how many sets a guest gets is still to be saved.
    sets_due: bool,
    /// The records waiting to be saved.
    records: Option<Vec<u8>>,
    /// The sets waiting to be saved.
    sets: Option<Box<Claims>>,
    /// Until when the guest's packets wait, while they do.
    held: Option<u64>,
    /// How long they wait at most, in milliseconds.
    hold_ms: u64,
}

impl Saver {
    /// A thread that saves with `writer`: the records where `keeps_records`, `records` first where
    /// they are given, and how many sets a guest gets where `sets_due`. Err where no thread or no
    /// socket pair could be made.
    pub(super) fn start(
        mut writer: Writer,
        keeps_records: bool,
        records: Option<Vec<u8>>,
        sets_due: bool,
        hold_ms: u64,
    ) -> io::Result<Saver> {
        let (ends, mut told) = UnixStream::pair()?;
        ends.set_nonblocking(true)?;
        let (saves, taken) = mpsc::sync_channel(1);
        #[cfg_attr(
            not(test),
            expect(
                clippy::disallowed_types,
                reason = "it writes files, and calls no driver of a graphics card's"
            )
        )]
        let thread = std::thread::Builder::new()
            .name("rvg-bt-saves".into())
            .spawn(move || {
                for save in taken {
                    let saved = writer(save).is_ok();
                    if told.write_all(&[u8::from(saved)]).is_err() {
                        return;
                    }
                }
            })?;
        Ok(Saver {
            saves: Some(saves),
            ends,
            thread,
            making: None,
            keeps_records,
            sets_due,
            records,
            sets: None,
            held: None,
            hold_ms,
        })
    }

    /// Takes what `a`'s last turn made to be saved, at `now`, and has the thread make what it can.
    pub(super) fn turn(&mut self, a: &mut Arbiter, now: u64) {
        self.take_records(a, now);
        if self.sets_due
            && let Some(known) = a.claims()
        {
            self.sets = Some(Box::new(known.clone()));
            self.sets_due = false;
        }
        self.give(a);
        if self.held.is_some_and(|until| now >= until) {
            self.held = None;
            a.note(HELD_LONG);
        }
    }

    /// Until when the guest's packets wait for a save, while they do.
    pub(super) fn held(&self) -> Option<u64> {
        self.held
    }

    /// The descriptor that is readable once a save ended ([`Saver::ended`]): -1, which poll
    /// skips, once the thread is gone.
    pub(super) fn fd(&self) -> RawFd {
        self.saves.as_ref().map_or(-1, |_| self.ends.as_raw_fd())
    }

    /// Takes the end of the save the thread made, where it ended, counting one that failed, and
    /// has it make the next.
    pub(super) fn ended(&mut self, a: &mut Arbiter) {
        let mut saved = [0u8; 1];
        match self.ends.read(&mut saved) {
            Ok(1) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => return,
            // The thread is gone: every save after this fails too.
            _ => self.saves = None,
        }
        if let Some(unsaved) = self.making.take()
            && saved != [1]
        {
            a.note(unsaved);
        }
        self.give(a);
    }

    /// As A dies: saves what `a` still has to save, and waits for every save's end, however long
    /// the disk takes.
    pub(super) fn finish(mut self, a: &mut Arbiter) {
        self.take_records(a, 0);
        self.give(a);
        if self.ends.set_nonblocking(false).is_err() {
            // Its ends can't be waited for, and the thread's own is: it makes no save after this.
            self.saves = None;
        }
        while self.saves.is_some() && self.making.is_some() {
            self.ended(a);
        }
        drop(self.saves);
        let _ = self.thread.join();
    }

    /// Takes `a`'s records where they changed, at `now`, and holds the guest's packets where a
    /// stand-in key is among what changed.
    fn take_records(&mut self, a: &mut Arbiter, now: u64) {
        if !self.keeps_records {
            return;
        }
        if let Some(bytes) = a.records_to_save() {
            self.records = Some(bytes);
        }
        if a.take_stand_in_given() {
            self.held = Some(now.saturating_add(self.hold_ms));
        }
    }

    /// Gives the thread what waits, the records first, where it makes nothing. The guest's packets
    /// wait no longer once no records wait and none are being saved.
    fn give(&mut self, a: &mut Arbiter) {
        while self.making.is_none() {
            let (save, unsaved) = if let Some(bytes) = self.records.take() {
                (Save::Records(bytes), RECORDS_UNSAVED)
            } else if let Some(known) = self.sets.take() {
                (Save::Sets(known), SETS_UNSAVED)
            } else {
                break;
            };
            let given = self
                .saves
                .as_ref()
                .is_some_and(|s| s.try_send(save).is_ok());
            if given {
                self.making = Some(unsaved);
            } else {
                a.note(unsaved);
            }
        }
        if self.making != Some(RECORDS_UNSAVED) && self.records.is_none() {
            self.held = None;
        }
    }
}
