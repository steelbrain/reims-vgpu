//! What the decoder and encoder sessions share: a session's handle, which the host keeps by its
//! UUID and hands each of the session's messages to, the session's thread's queue, the link the
//! host's messages go on, and the host's requests, which wait for the guest's reply.
//!
//! The guest's VideoToolbox sends a session's messages to the host, which answers each on the
//! session's thread, in order. The host's own requests (flag `HOST_EXPECTS_REPLY`) wait for the
//! guest's reply (flag `REPLY_TO_HOST`), which goes straight to the request that waits for it
//! ([`Session::deliver`]), not through the session's queue.
//!
//! What a reply lent goes back once whenever it comes: to the request that waits for it, which
//! lets go of what it keeps none of; past its request's wait, at once; and as its wait ends, the
//! reply that was handed over then is taken back from the ended wait and let go of
//! ([`Shared::request`]), so the guest's kext gets its `rels`, and its lends, of which it holds a
//! bounded number, are not held for good. A request may leave what a reply past its wait gets
//! besides ([`Shared::request_then`]: a decoder's `Dbuf` frees the buffer such a reply names), for
//! the last [`LATE_KEPT`] requests that stopped waiting.
//!
//! The guest gives up waiting for a reply in its turn, and one that comes past that can end all
//! that the process hears of the host: no reply is sent past the guest's wait, and those that need
//! nothing of the session's thread are given without it ([`asks`]).
//!
//! A session the guest closes ([`Session::close`]) sends the guest nothing more but the `rels` of
//! what it was lent: its requests end at once unanswered, and its thread carries out no message
//! past the one in hand, letting go of what each lent. The guest's kext holds a lend until its
//! `rels` whatever became of the client, so a lend kept back would stay wired, one of the bounded
//! number it holds, until the guest's reboot.
//!
//! The device's reset ends a session ([`Session::end`]) as a close does, and its `rels` stay
//! unsent too: the guest's kext let go of every lend at its stop, and numbers its lends from the
//! start again, so a late `rels` could name one of the rebooted guest's. The pages a lent surface
//! named may be the rebooted guest's: [`Ended`] waits for the thread's end, past which nothing of
//! the session writes the guest's memory.
//!
//! **A save of the VM** has the guest stand still, and a session with it ([`Session::stand`]): its
//! thread ends the message in hand, waiting for no answer of the guest's, which none gives then
//! ([`Shared::request_then`]), and carries out none after it until the session goes on
//! ([`Session::go_on`]), keeping those that come in their order. A message the guest's answer was
//! needed for is put back as the first of them ([`Shared::carry_out_again`]). What a session that
//! stands is in another process is its kind's to write ([`Session::saved`]), with what they share
//! ([`Shared::write_requests`]); one whose kind writes nothing, or nothing whole, is not savable
//! ([`Session::is_savable`]), and the save is refused.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Weak};
use std::time::Duration;

use crate::core::fourcc::FourCc;
use crate::core::runtime::{self, Answer, Answerer, MonoTime, Runtime, Unanswered};
use crate::core::sync::Mutex;
use crate::paravirt::message::{GuestUuid, Message, MessageFlags, MessageHeader, MessageWriter};
use crate::paravirt::plist::Value;
use crate::paravirt::saved::{Bytes, Reader};
use crate::paravirt::status::{self, OsStatus};
use crate::paravirt::{MESSAGE_UNREAD, WireError, names};
use crate::video_delay::{self, Point};

pub(crate) mod asks;

use asks::{Arrivals, Asks, Patience, REPLY_WITHIN, Replied};

/// A guest surface a message lent the host, as the device resolved it: held by the host until it
/// lets go of it with a `rels` of [`LentSurface::id`].
pub trait LentSurface: Send + Sync + std::fmt::Debug {
    /// The name the guest's kext gives the surface, which a `rels` names it by.
    fn id(&self) -> u64;
    /// The device's own type, for its backend to read.
    fn as_any(&self) -> &dyn std::any::Any;
    /// The surface as bytes, which the device makes it of again in another process
    /// ([`crate::paravirt::Host::restore`]), for a save of a session that holds it.
    fn saved(&self) -> Vec<u8>;
    /// Called as the host lets go of the surface, before the `rels` that names it goes to the
    /// link, sent or not: the device's own type may note that the host gave it up, so a surface
    /// dropped before this is one the host lost hold of with no `rels`. Nothing by default.
    fn letting_go(&self) {}
}

/// The way the host's messages reach the guest's VideoToolbox, from any thread.
pub trait Link: Send + Sync {
    /// Sends `message`, a `vtpv` message or a `rels` box; false where it was not sent.
    #[must_use]
    fn send(&self, message: &[u8]) -> bool;

    /// Counts one more of the degradation of code `code` a session met (`super::MESSAGE_UNREAD`,
    /// `super::ENCODER_PROPERTY_REFUSED`), in the device's degradation counts
    /// (docs/conventions.md, "Each degradation is logged once per boot, then counted"). Nothing
    /// by default.
    fn count_degradation(&self, _code: &'static str) {}

    /// Writes one event of the host's profiling trace, `kind` and its `values`, timed as it is
    /// called: a diagnostic, which changes nothing the session does. The sessions' events: a
    /// decoder's `vtdfrm frame value timescale`, a `dfrm` taken, its first sample's presentation
    /// time; `vtdemt frame outcome`, its `Demt` about to be sent, 1 landed, 2 dropped, 3 failed;
    /// an encoder's `vtefrm frame value timescale`, an `efrm` taken, its presentation time.
    /// Nothing by default.
    fn trace(&self, _kind: &'static str, _values: &[u64]) {}
}

/// The `rels` box that tells the guest the host holds these surfaces no longer: a big-endian size
/// of 8 plus 8 an ID, the type, then each ID big-endian. It travels alone, not inside a `vtpv`
/// message.
pub fn surface_release(ids: &[u64]) -> Vec<u8> {
    let size = u32::try_from(8 + 8 * ids.len()).unwrap_or(u32::MAX);
    let mut bytes = Vec::with_capacity(8 + 8 * ids.len());
    bytes.extend_from_slice(&size.to_be_bytes());
    bytes.extend_from_slice(b"rels");
    for id in ids {
        bytes.extend_from_slice(&id.to_be_bytes());
    }
    bytes
}

/// The requests that stopped waiting whose late reply a [`Late`] is kept for, the latest: past
/// them, the oldest's goes, and its reply, should it come, only gives back what it lent.
pub const LATE_KEPT: usize = 64;

/// What a reply past its request's wait gets besides giving back what it lent
/// ([`Shared::request_then`]).
pub(crate) type Late = Box<dyn FnOnce(&Shared, &GuestReply) + Send>;

/// Why a host request has no reply ([`Shared::request_then`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoReply {
    /// It was not sent, its wait passed, or the session closed.
    InTime,
    /// The session stands still, and waited for none ([`Session::stand`]): the guest gives its
    /// reply once it goes on.
    Standing,
}

/// The guest's reply to a host request, with the surfaces it lent.
pub(crate) struct GuestReply {
    pub(crate) bytes: Vec<u8>,
    pub(crate) surfaces: Vec<Arc<dyn LentSurface>>,
}

/// How a session's thread carried a message out: an error where it could not read it, and then
/// sends the guest no reply.
pub(crate) type Handled = Result<(), WireError>;

/// What a session's worker does with a message: its bytes, and the surfaces it lent, of which the
/// worker takes those it keeps.
pub(crate) type Handle<W> = fn(&mut W, &[u8], &mut Vec<Arc<dyn LentSurface>>) -> Handled;

/// The host's requests of a session saved ([`Shared::write_requests`]).
#[derive(Debug)]
pub(crate) struct SavedRequests {
    /// The next one's reply identifier.
    next: u64,
    /// Those whose late reply gets something, the oldest first.
    late: Vec<u64>,
}

impl SavedRequests {
    pub(crate) fn read(bytes: &mut Reader<'_>) -> Option<Self> {
        Some(Self {
            next: bytes.u64()?,
            late: bytes.list(Reader::u64)?,
        })
    }
}

/// How a session begins ([`Session::start`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Begin {
    /// A save can write it from the start ([`Session::is_savable`]).
    pub(crate) savable: bool,
    /// It stands still ([`Session::stand`]) until it is told to go on, as one a load makes again.
    pub(crate) standing: bool,
}

/// What a session's worker does, which its thread calls ([`Shared::serve`]).
pub(crate) struct Work<W> {
    /// Carries a message out.
    pub(crate) handle: Handle<W>,
    /// Takes what its backend has ready ([`Ready`]).
    pub(crate) ready: fn(&mut W),
    /// Writes what makes the session go on in another process, with the messages it is still to
    /// carry out; `None` where it can't be ([`Session::saved`]).
    pub(crate) save: fn(&W, &VecDeque<Job>) -> Option<Vec<u8>>,
}

/// A reply to a message of the guest's, its parameters appended as a [`MessageWriter`]'s are. It
/// is sent by [`Shared::reply`] alone, which knows whether the guest still waits for it.
pub(crate) struct Reply {
    to: MessageHeader,
    message: MessageWriter,
}

impl Reply {
    /// Its bytes, for the clerk to send ([`asks::Waits::soon`]).
    pub(crate) fn finish(self) -> Vec<u8> {
        self.message.finish()
    }
}

impl std::ops::Deref for Reply {
    type Target = MessageWriter;

    fn deref(&self) -> &MessageWriter {
        &self.message
    }
}

impl std::ops::DerefMut for Reply {
    fn deref_mut(&mut self) -> &mut MessageWriter {
        &mut self.message
    }
}

/// A reply to the guest's message of `header`.
pub(crate) fn reply_to(header: &MessageHeader) -> Reply {
    Reply {
        to: *header,
        message: MessageWriter::reply_to(header, MessageFlags::REPLY_TO_GUEST),
    }
}

/// What a session's handle and its thread share.
pub(crate) struct Shared {
    pub(crate) uuid: GuestUuid,
    /// The last link a message came with.
    link: Mutex<Option<Arc<dyn Link>>>,
    /// The host's requests waiting for the guest's reply, by reply identifier.
    waiting: Mutex<HashMap<u64, Waiting>>,
    /// What the late reply of each request that stopped waiting gets ([`Late`]), by reply
    /// identifier, the oldest first, the last [`LATE_KEPT`]. Taken under `waiting`'s lock, so a
    /// reply finds its request waiting or this.
    late: Mutex<VecDeque<(u64, Late)>>,
    /// The next host request's reply identifier.
    next_request: AtomicU64,
    /// The guest closed the session or the device's reset ended it ([`Self::close`]).
    closed: AtomicBool,
    /// The device's reset ended the session ([`Self::end`]).
    ended: AtomicBool,
    /// The session is to stand still for a save of the VM, or does ([`Session::stand`]).
    standing: AtomicBool,
    /// The message in hand is to be carried out again ([`Self::carry_out_again`]).
    again: AtomicBool,
    /// A save can write the session, as its worker last said ([`Self::set_savable`]): not one
    /// whose worker says nothing.
    savable: AtomicBool,
    /// The session's queue, which its handle keeps: none before its start.
    queue: Weak<Sender<Job>>,
    /// The guest's messages that wait for a reply.
    asks: Asks,
    /// What runs as a request's wait ends with no answer, before the request stops waiting: the
    /// tests' way into the instant a reply may come in.
    #[cfg(test)]
    at_timeout: Mutex<Option<AtTimeout>>,
    /// The line its thread logged as it ended, where it logged one: the tests' view of its
    /// counts.
    #[cfg(test)]
    end_line: Mutex<Option<String>>,
}

/// A host request waiting for the guest's reply.
struct Waiting {
    /// Takes the reply, with `then`, for the wait that ended as it came.
    answerer: Answerer<(GuestReply, Option<Late>)>,
    /// What a reply past the wait gets.
    then: Option<Late>,
}

/// What a test runs as a request's wait ends with no answer ([`Shared`]'s `at_timeout`).
#[cfg(test)]
type AtTimeout = Box<dyn FnOnce(&Shared) + Send>;

impl Shared {
    /// What a session of `uuid` shares, its messages going on `link`.
    pub(crate) fn new(uuid: GuestUuid, link: Option<Arc<dyn Link>>) -> Self {
        Self {
            uuid,
            link: Mutex::new(link),
            waiting: Mutex::new(HashMap::new()),
            late: Mutex::new(VecDeque::new()),
            next_request: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            ended: AtomicBool::new(false),
            standing: AtomicBool::new(false),
            again: AtomicBool::new(false),
            savable: AtomicBool::new(false),
            queue: Weak::new(),
            asks: Asks::default(),
            #[cfg(test)]
            at_timeout: Mutex::new(None),
            #[cfg(test)]
            end_line: Mutex::new(None),
        }
    }

    /// Keeps `line`, the one the session's thread logged as it ended, for the tests.
    #[cfg(test)]
    pub(crate) fn said_at_end(&self, line: String) {
        *self.end_line.lock() = Some(line);
    }

    /// The line the session's thread logged as it ended, where it has ended and logged one.
    #[cfg(test)]
    pub(crate) fn end_line(&self) -> Option<String> {
        self.end_line.lock().clone()
    }

    /// Sends `message`, one of the host's own and no reply, on the last link; false where there is
    /// none, the session is closed, the guest may know it no longer ([`Asks::guest_left`]), or it
    /// was not sent.
    pub(crate) fn send(&self, message: &[u8]) -> bool {
        !self.closed() && !self.asks.guest_left() && self.send_on_link(message)
    }

    /// Sends `message` on the last link, the session closed or not; false where there is none or
    /// it was not sent.
    fn send_on_link(&self, message: &[u8]) -> bool {
        let link = self.link.lock().clone();
        link.is_some_and(|link| link.send(message))
    }

    /// [`Self::send`], logged where the message was not sent.
    pub(crate) fn post(&self, message: &[u8]) {
        Self::log_unsent(self.send(message), message);
    }

    /// Sends `reply`, one the guest still waits for and so can place, as [`Self::post`].
    pub(crate) fn post_reply(&self, reply: &[u8]) {
        Self::log_unsent(!self.closed() && self.send_on_link(reply), reply);
    }

    fn log_unsent(sent: bool, message: &[u8]) {
        if !sent {
            log::warn!(
                "hardware video: a {}-byte VideoToolbox message was not sent",
                message.len()
            );
        }
    }

    /// Sends `reply` where the guest waits for it ([`asks`]): what became of it.
    pub(crate) fn reply(&self, reply: Reply) -> Replied {
        let (replied, waited) = self.asks.take(&reply.to);
        match replied {
            Replied::Now => self.post_reply(&reply.message.finish()),
            Replied::Before => {}
            Replied::TooLate => log::warn!(
                "hardware video: no reply to {} was sent, as it came {} ms after it, past the \
                 guest's wait",
                reply.to.message_type,
                waited.as_millis()
            ),
        }
        replied
    }

    /// Whether the guest has the reply of its message of `header`, which the session's thread has
    /// in hand ([`Replied::Before`]).
    pub(crate) fn is_answered(&self, header: &MessageHeader) -> bool {
        self.asks.is_answered(header)
    }

    /// Notes the messages `held` that a session made again has still to carry out. How long the
    /// guest waited for each is not written: each counts as half way through its wait, and one
    /// that ends the session as past it, as nothing sent is lost on a guest that ends it.
    pub(crate) fn asked_before(self: &Arc<Self>, held: &VecDeque<Job>, arrivals: &dyn Arrivals) {
        for job in held {
            if let Job::Message { bytes, .. } = job
                && let Ok(message) = Message::parse(bytes)
            {
                let waits = arrivals.waits(&message);
                let waited = if asks::ends(message.header().message_type) {
                    waits.within * 2
                } else {
                    REPLY_WITHIN / 2
                };
                if (self.asks).note(&message.header(), waits, waited) {
                    self.start_clerk();
                }
            }
        }
    }

    /// Starts the thread that answers the messages whose replies the session's own thread would
    /// give too late ([`Asks::clerk`]).
    fn start_clerk(self: &Arc<Self>) {
        let shared = Arc::clone(self);
        let clerk = Box::new(move || shared.asks.clerk(&shared));
        if let Err(error) = self.asks.start(clerk) {
            log::warn!("hardware video: a session's clerk did not start: {error}");
        }
    }

    /// Replies to `message` with its `,err` alone.
    pub(crate) fn reply_status(&self, message: &Message<'_>, status: OsStatus) -> Handled {
        let mut reply = reply_to(&message.header());
        reply.s32(names::ERROR, status);
        self.reply(reply);
        Ok(())
    }

    /// Replies to a frame's or a tile's message, of `header`: `status` and no info flags.
    pub(crate) fn reply_frame(&self, header: MessageHeader, status: OsStatus) {
        let mut reply = reply_to(&header);
        reply.s32(names::ERROR, status);
        reply.u32(names::INFO_FLAGS, 0);
        self.reply(reply);
    }

    /// Replies to a copy of a property: `status`, and the property's value where it has one.
    pub(crate) fn reply_property(
        &self,
        message: &Message<'_>,
        status: OsStatus,
        value: Option<&Value>,
    ) -> Handled {
        let mut reply = reply_to(&message.header());
        reply.s32(names::ERROR, status);
        if let Some(value) = value {
            reply.property_list(names::PROPERTY_VALUE, Some(value));
        }
        self.reply(reply);
        Ok(())
    }

    /// Replies with the `supported` properties.
    pub(crate) fn reply_supported(&self, message: &Message<'_>, supported: &Value) -> Handled {
        let mut reply = reply_to(&message.header());
        reply.s32(names::ERROR, status::NO_ERROR);
        reply.property_list(names::SUPPORTED_PROPERTIES, Some(supported));
        self.reply(reply);
        Ok(())
    }

    /// The session's thread's work: hands `worker` each message of `jobs`, after those `held` that
    /// a save wrote, and each ring of its backend's ([`Ready`]), as `work` says, until the
    /// handle's end of the queue goes, and lets go of what a message lent and the worker did not
    /// take. A session that stands still ([`Session::stand`]) keeps its messages until it goes
    /// on. How many messages it could not read ([`MESSAGE_UNREAD`]).
    pub(crate) fn serve<W>(
        &self,
        worker: &mut W,
        jobs: &Receiver<Job>,
        mut held: VecDeque<Job>,
        work: &Work<W>,
    ) -> u64 {
        let mut unread = 0;
        loop {
            let first = (!self.standing()).then(|| held.pop_front()).flatten();
            let job = match first {
                Some(job) => job,
                None => match jobs.recv() {
                    // Behind those held, which go first once the session goes on.
                    Ok(job @ (Job::Message { .. } | Job::Ready))
                        if self.standing() || !held.is_empty() =>
                    {
                        held.push_back(job);
                        continue;
                    }
                    Ok(job) => job,
                    // The queue has ended, and what is held lets go of what it lent.
                    Err(_) => match held.pop_front() {
                        Some(job) => job,
                        None => break,
                    },
                },
            };
            let (bytes, mut surfaces) = match job {
                Job::Message { bytes, surfaces } => (bytes, surfaces),
                Job::Ready => {
                    (work.ready)(worker);
                    continue;
                }
                Job::Stand(stands) => {
                    stands.give(());
                    continue;
                }
                Job::Save(saved) => {
                    self.asks.clear_answered(&mut held);
                    saved.give((work.save)(worker, &held));
                    continue;
                }
                Job::GoOn => continue,
            };
            // Past the session's close, the guest's or the device's reset's, no message is
            // carried out: none writes the guest's memory.
            let handled = if self.closed() {
                Ok(())
            } else {
                (work.handle)(worker, &bytes, &mut surfaces)
            };
            if self.again.swap(false, Ordering::SeqCst) {
                held.push_front(Job::Message { bytes, surfaces });
                continue;
            }
            self.asks.done(&bytes);
            if let Err(error) = handled {
                unread += 1;
                self.count_on_link(MESSAGE_UNREAD);
                log::warn!(
                    kind:% = error;
                    "hardware video: a VideoToolbox message the host cannot read: {error} \
                     ({MESSAGE_UNREAD}; the rest are counted)"
                );
            }
            self.let_go(&surfaces);
        }
        unread
    }

    /// Whether the session is to stand still ([`Session::stand`]), which one that is closed is
    /// not.
    pub(crate) fn standing(&self) -> bool {
        self.standing.load(Ordering::SeqCst) && !self.closed()
    }

    /// The message the session's thread has in hand is put back, to be carried out from its start
    /// once the session goes on: one the session stands still in the middle of.
    pub(crate) fn carry_out_again(&self) {
        self.again.store(true, Ordering::SeqCst);
    }

    /// Whether a save can write the session from now on ([`Session::is_savable`]).
    pub(crate) fn set_savable(&self, savable: bool) {
        self.savable.store(savable, Ordering::SeqCst);
    }

    /// Writes what the session's handle and its thread share that another process goes on with:
    /// the next request's identifier, and those of the requests whose late reply gets something
    /// ([`Late`]), which its kind gives them again ([`Self::take_requests`]).
    pub(crate) fn write_requests(&self, bytes: &mut Bytes) {
        bytes.u64(self.next_request.load(Ordering::Relaxed));
        let late = self.late.lock();
        bytes.list(late.iter(), |bytes, (id, _)| bytes.u64(*id));
    }

    /// Goes on from the requests `saved`, each late reply getting what `late` makes.
    pub(crate) fn take_requests(&self, saved: SavedRequests, late: fn() -> Late) {
        self.next_request.store(saved.next, Ordering::Relaxed);
        for id in saved.late {
            self.keep_late(id, Some(late()));
        }
    }

    /// Counts one more of `code` on the last link, where there is one
    /// ([`Link::count_degradation`]).
    pub(crate) fn count_on_link(&self, code: &'static str) {
        let link = self.link.lock().clone();
        if let Some(link) = link {
            link.count_degradation(code);
        }
    }

    /// Writes one event of the host's trace on the last link, where there is one
    /// ([`Link::trace`]).
    pub(crate) fn trace(&self, kind: &'static str, values: &[u64]) {
        let link = self.link.lock().clone();
        if let Some(link) = link {
            link.trace(kind, values);
        }
    }

    /// What tells the session's thread that its backend has something ready ([`Ready`]).
    pub(crate) fn ready(&self) -> Ready {
        Ready(Weak::clone(&self.queue))
    }

    /// Closes the session, as the guest does: nothing more is sent but the `rels` of what the
    /// guest lent it ([`Self::let_go`]), and the host's requests waiting for a reply end at once
    /// unanswered, as one that begins after this does. Its thread then carries out no further
    /// message ([`Self::closed`]).
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let waiting = std::mem::take(&mut *self.waiting.lock());
        drop(waiting);
    }

    /// Ends the wait of each of the host's requests at once, unanswered, for a session that is to
    /// stand still, keeping what its late reply gets.
    fn end_waits(&self) {
        let mut waiting = self.waiting.lock();
        let ended: Vec<Answerer<_>> = (waiting.drain())
            .map(|(id, request)| {
                self.keep_late(id, request.then);
                request.answerer
            })
            .collect();
        drop(waiting);
        // Each wait ends as its answerer goes.
        drop(ended);
    }

    /// Closes the session as the device's reset does: no `rels` is sent either (the module doc).
    pub(crate) fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
        self.close();
    }

    /// Whether the guest closed the session or the device's reset ended it ([`Self::close`]).
    pub(crate) fn closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// Lets go of `surfaces`, where there are any: a `rels` of their IDs, which a session the
    /// guest closed sends still, and one the device's reset ended does not (the module doc).
    pub(crate) fn let_go(&self, surfaces: &[Arc<dyn LentSurface>]) {
        if surfaces.is_empty() {
            return;
        }
        video_delay::at(Point::Rels).wait();
        for surface in surfaces {
            surface.letting_go();
        }
        let ids: Vec<u64> = surfaces.iter().map(|surface| surface.id()).collect();
        let ended = self.ended.load(Ordering::SeqCst);
        if ended || !self.send_on_link(&surface_release(&ids)) {
            log::warn!(
                "hardware video: a release of {} lent surfaces was not sent",
                ids.len()
            );
        }
    }

    /// A host request of type `kind`, flagged `HOST_EXPECTS_REPLY` and filled by `fill`, and the
    /// reply identifier of its own it carries.
    pub(crate) fn request_message(
        &self,
        kind: FourCc,
        fill: impl FnOnce(&mut MessageWriter),
    ) -> (u64, MessageWriter) {
        // Past 2^64 requests the count goes round, past 0.
        let id = self.next_request.fetch_add(1, Ordering::Relaxed).max(1);
        let mut message =
            MessageWriter::new(kind, MessageFlags::HOST_EXPECTS_REPLY, Some(self.uuid), id);
        fill(&mut message);
        (id, message)
    }

    /// Sends `before` as they are, then `last`, the request of reply identifier `id`, and waits
    /// `wait` on `runtime` for the guest's reply to it; `kVTParameterErr` where a message was not
    /// sent or the reply did not come in time. A reply handed over as the wait ended, which
    /// nothing then takes, is taken from the ended wait and what it lent let go of.
    pub(crate) fn request(
        &self,
        runtime: &dyn Runtime,
        id: u64,
        before: &[Vec<u8>],
        last: &[u8],
        wait: Duration,
    ) -> Result<GuestReply, OsStatus> {
        self.request_then(runtime, id, before, last, wait, None)
            .map_err(|_| status::PARAMETER)
    }

    /// [`Self::request`], and `then` for its reply where it comes past the wait, the one handed
    /// over as the wait ended among them, before what it lent goes back. A session that stands
    /// still waits for none, as the guest stands still too: a reply it gives once it goes on is
    /// past the wait.
    pub(crate) fn request_then(
        &self,
        runtime: &dyn Runtime,
        id: u64,
        before: &[Vec<u8>],
        last: &[u8],
        wait: Duration,
        then: Option<Late>,
    ) -> Result<GuestReply, NoReply> {
        let kind = crate::paravirt::message::read_header(last, 0)
            .map(|header| header.message_type)
            .unwrap_or(FourCc(0));
        let (answerer, answer) = runtime::answer();
        // Looked at with the request among the waiting, whose waits the stand then ends.
        let stands = {
            let mut waiting = self.waiting.lock();
            waiting.insert(id, Waiting { answerer, then });
            self.standing()
        };
        let sent = before.iter().all(|message| self.send(message)) && self.send(last);
        if !sent {
            self.waiting.lock().remove(&id);
            return Err(NoReply::InTime);
        }
        let deadline = if stands {
            runtime.now()
        } else {
            runtime.deadline_in(wait)
        };
        let answered = answer.wait_until(runtime, deadline);
        answered.map(|(reply, _)| reply).map_err(|unanswered| {
            #[cfg(test)]
            {
                let at_timeout = self.at_timeout.lock().take();
                if let Some(at_timeout) = at_timeout {
                    at_timeout(self);
                }
            }
            let mut waiting = self.waiting.lock();
            if let Some(request) = waiting.remove(&id) {
                self.keep_late(id, request.then);
                drop(waiting);
            } else {
                drop(waiting);
                // The reply came as the wait ended: its deliver took the answerer, and gives the
                // reply to the ended wait at once. It is a late reply, as a later one is.
                if let Ok((late, then)) = answer.wait_until(runtime, MonoTime::END) {
                    self.late_reply(then, &late);
                }
            }
            // Only a stand and a close end a wait before its time.
            if stands || (unanswered == Unanswered::Gone && !self.closed()) {
                return NoReply::Standing;
            }
            log::warn!("hardware video: no answer to {kind} in {wait:?}: {unanswered:?}");
            NoReply::InTime
        })
    }

    /// Hands the guest's reply `bytes` to the request of reply identifier `reply_id`, with the
    /// surfaces it lent: to the request that waits for it, else, past its wait, to what its
    /// request left for it, and what it lent goes back.
    pub(crate) fn deliver_reply(
        &self,
        reply_id: u64,
        bytes: &[u8],
        surfaces: Vec<Arc<dyn LentSurface>>,
    ) {
        let reply = GuestReply {
            bytes: bytes.to_vec(),
            surfaces,
        };
        let mut waiting = self.waiting.lock();
        if let Some(request) = waiting.remove(&reply_id) {
            drop(waiting);
            request.answerer.give((reply, request.then));
            return;
        }
        let then = self.take_late(reply_id);
        drop(waiting);
        self.late_reply(then, &reply);
    }

    /// A reply past its request's wait: `then`, where its request left it, then what it lent
    /// goes back.
    fn late_reply(&self, then: Option<Late>, reply: &GuestReply) {
        if let Some(then) = then {
            then(self, reply);
        }
        self.let_go(&reply.surfaces);
    }

    /// Keeps `then`, where there is any, for the late reply of request `id`, the oldest kept going
    /// past [`LATE_KEPT`].
    fn keep_late(&self, id: u64, then: Option<Late>) {
        let Some(then) = then else {
            return;
        };
        let mut late = self.late.lock();
        if late.len() == LATE_KEPT {
            late.pop_front();
        }
        late.push_back((id, then));
    }

    /// What request `id` left for its late reply, where it is kept.
    fn take_late(&self, id: u64) -> Option<Late> {
        let mut late = self.late.lock();
        let at = late.iter().position(|(kept, _)| *kept == id)?;
        late.remove(at).map(|(_, then)| then)
    }
}

/// What a session's thread is given to do.
pub(crate) enum Job {
    /// A message of the guest's, with the surfaces it lent.
    Message {
        bytes: Vec<u8>,
        surfaces: Vec<Arc<dyn LentSurface>>,
    },
    /// What the session's backend has ready, to be taken from it ([`Ready`]).
    Ready,
    /// The session stands still, which its thread says once it is past what it had in hand
    /// ([`Session::stand`]).
    Stand(Answerer<()>),
    /// What a save writes of the session, which stands still ([`Session::saved`]).
    Save(Answerer<Option<Vec<u8>>>),
    /// The session goes on ([`Session::go_on`]).
    GoOn,
}

impl Job {
    /// Writes `held`, the messages a session that stands is still to carry out, each with the
    /// surfaces it lent. What a backend had ready is not among them: no session of a kind that is
    /// saved has any.
    pub(crate) fn write_held(held: &VecDeque<Job>, bytes: &mut Bytes) {
        let messages = held.iter().filter_map(|job| match job {
            Job::Message { bytes, surfaces } => Some((bytes, surfaces)),
            Job::Ready | Job::Stand(_) | Job::Save(_) | Job::GoOn => None,
        });
        bytes.list(messages, |bytes, (message, surfaces)| {
            bytes.bytes(message);
            write_surfaces(surfaces, bytes);
        });
    }

    /// The messages [`Self::write_held`] wrote, each surface made again by `lend`.
    pub(crate) fn read_held(bytes: &mut Reader<'_>, lend: Lend<'_>) -> Option<VecDeque<Job>> {
        let held = bytes.list(|bytes| {
            Some(Job::Message {
                bytes: bytes.bytes()?.to_vec(),
                surfaces: read_surfaces(bytes, lend)?,
            })
        })?;
        Some(held.into())
    }
}

/// Makes a lent surface again of the bytes it was saved as ([`LentSurface::saved`]).
pub type Lend<'a> = &'a dyn Fn(&[u8]) -> Option<Arc<dyn LentSurface>>;

/// Writes `surfaces`, which a session holds, for a save.
pub(crate) fn write_surfaces(surfaces: &[Arc<dyn LentSurface>], bytes: &mut Bytes) {
    bytes.list(surfaces.iter(), |bytes, surface| {
        bytes.bytes(&surface.saved())
    });
}

/// The surfaces [`write_surfaces`] wrote, each made again by `lend`.
pub(crate) fn read_surfaces(
    bytes: &mut Reader<'_>,
    lend: Lend<'_>,
) -> Option<Vec<Arc<dyn LentSurface>>> {
    bytes.list(|bytes| lend(bytes.bytes()?))
}

/// Tells a session's thread, from any thread, that its backend has something ready, which the
/// thread then takes from it in the order of its messages. It does not keep the session: once
/// that has gone, a ring does nothing.
#[derive(Clone, Debug)]
pub struct Ready(Weak<Sender<Job>>);

impl Ready {
    /// Has the session's thread take what is ready.
    pub fn ring(&self) {
        if let Some(queue) = self.0.upgrade() {
            // A thread that has ended has nothing to take it.
            let _ = queue.send(Job::Ready);
        }
    }
}

/// What a session does, which its start says ([`Session::start`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionKind {
    /// It decodes the guest's video.
    Decoder,
    /// It encodes a video for the guest.
    Encoder,
}

impl SessionKind {
    /// Its name, as the lines about it say it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Decoder => "VideoToolbox decoder",
            Self::Encoder => "VideoToolbox encoder",
        }
    }

    /// The name of the thread its messages run on.
    const fn thread(self) -> &'static str {
        match self {
            Self::Decoder => "reims-vgpu-video.vt-decoder",
            Self::Encoder => "reims-vgpu-video.vt-encoder",
        }
    }
}

/// A session's handle, which the host keeps by its UUID. Dropping it ends the session's thread
/// once its current message is done.
pub(crate) struct Session {
    /// The one lasting hold of the queue, whose end ends the thread: a [`Ready`] holds it only as
    /// it rings.
    queue: Arc<Sender<Job>>,
    kind: SessionKind,
    shared: Arc<Shared>,
    /// What its kind says of the guest's messages as they come.
    arrivals: Arc<dyn Arrivals>,
    /// Ends, unanswered, as the session's thread ends ([`Ended`]).
    ended: Answer<()>,
    /// Comes once the session stands still, where it was told to and has not been seen to
    /// ([`Self::stand`]).
    stands: Option<Answer<()>>,
}

/// The end of a closed session's thread ([`Session::close`]): once it has ended, nothing of the
/// session writes the guest's memory.
pub(crate) struct Ended {
    shared: Arc<Shared>,
    ended: Answer<()>,
}

impl Ended {
    /// Waits on `runtime` until `deadline` for the thread's end: whether it has ended.
    pub(crate) fn wait_until(&self, runtime: &dyn Runtime, deadline: MonoTime) -> bool {
        self.ended.wait_until(runtime, deadline) != Err(Unanswered::TimedOut)
    }

    /// The device's reset of a session the guest closed before it: what its thread has in hand
    /// gives back nothing ([`Shared::end`]).
    pub(crate) fn end(&self) {
        self.shared.end();
    }
}

impl Session {
    /// A session of `kind` for `uuid`, which begins as `begin` says, whose thread runs `worker` on
    /// `runtime` with what the handle shares and its queue, and whose messages wait for their
    /// replies as `arrivals` says.
    pub(crate) fn start(
        uuid: GuestUuid,
        kind: SessionKind,
        begin: Begin,
        runtime: &Arc<dyn Runtime>,
        arrivals: Arc<dyn Arrivals>,
        link: Option<Arc<dyn Link>>,
        worker: impl FnOnce(Arc<Shared>, Receiver<Job>) + Send + 'static,
    ) -> std::io::Result<Self> {
        let (queue, jobs) = channel();
        let queue = Arc::new(queue);
        let mut shared = Shared::new(uuid, link);
        shared.queue = Arc::downgrade(&queue);
        shared.asks = Asks::new(Arc::clone(runtime), begin.standing);
        shared.savable = AtomicBool::new(begin.savable);
        shared.standing = AtomicBool::new(begin.standing);
        let shared = Arc::new(shared);
        let theirs = Arc::clone(&shared);
        let (done, ended) = runtime::answer();
        let run = move || {
            worker(Arc::clone(&theirs), jobs);
            theirs.asks.over();
            // The thread's end, which `ended` hears as `done` goes unanswered.
            drop(done);
        };
        runtime.spawn(kind.thread(), Box::new(run))?;
        Ok(Self {
            queue,
            kind,
            shared,
            arrivals,
            ended,
            stands: None,
        })
    }

    /// Has the session stand still for a save of the VM, whose guest stands still, until
    /// [`Self::go_on`]: its requests waiting for the guest end at once, and its thread carries out
    /// no message past the one in hand (the module doc).
    pub(crate) fn stand(&mut self) {
        if self.shared.standing.swap(true, Ordering::SeqCst) {
            return;
        }
        self.shared.asks.stand();
        self.shared.end_waits();
        let (says, stands) = runtime::answer();
        // A thread that has ended carries out nothing more: the answer is never to come.
        let _ = self.queue.send(Job::Stand(says));
        self.stands = Some(stands);
    }

    /// Whether the session was told to stand still ([`Self::stand`]) and its thread still has a
    /// message in hand. Waits for nothing.
    pub(crate) fn is_at_work(&mut self, runtime: &dyn Runtime) -> bool {
        let Some(stands) = &self.stands else {
            return false;
        };
        if stands.wait_until(runtime, runtime.now()) == Err(Unanswered::TimedOut) {
            return true;
        }
        self.stands = None;
        false
    }

    /// The session goes on from where it stands ([`Self::stand`]), as one a load made again does
    /// for the first time.
    pub(crate) fn go_on(&mut self) {
        self.stands = None;
        if self.shared.standing.swap(false, Ordering::SeqCst) {
            self.shared.asks.go_on();
            let _ = self.queue.send(Job::GoOn);
        }
    }

    /// Whether a save can write the session, as it was after the last message it carried out.
    pub(crate) fn is_savable(&self) -> bool {
        self.shared.savable.load(Ordering::SeqCst)
    }

    /// What makes the session go on in another process, of one that stands still
    /// ([`Self::stand`]); `None` where a save can't write it ([`Self::is_savable`]), or its thread
    /// has ended.
    pub(crate) fn saved(&self, runtime: &dyn Runtime) -> Option<Vec<u8>> {
        let (answerer, saved) = runtime::answer();
        self.queue.send(Job::Save(answerer)).ok()?;
        saved.wait_until(runtime, MonoTime::END).ok()?
    }

    /// How long the session's guest waits for a coded picture, which a save writes.
    pub(crate) fn patience(&self) -> Patience {
        self.arrivals.patience()
    }

    /// What it does.
    pub(crate) fn kind(&self) -> SessionKind {
        self.kind
    }

    /// What the session's handle and its thread share: the tests' view of it.
    #[cfg(test)]
    pub(crate) fn shared(&self) -> Arc<Shared> {
        Arc::clone(&self.shared)
    }

    /// Closes the session as the guest does ([`Shared::close`]): its thread carries out no
    /// message past the one in hand, and ends once that one is done and its queue let go of,
    /// which the [`Ended`] answered waits for.
    pub(crate) fn close(self) -> Ended {
        self.shared.close();
        let Self {
            queue,
            shared,
            ended,
            kind: _,
            arrivals: _,
            stands: _,
        } = self;
        drop(queue);
        Ended { shared, ended }
    }

    /// Ends the session as the device's reset does ([`Shared::end`]), its thread as
    /// [`Self::close`] says.
    pub(crate) fn end(self) -> Ended {
        self.shared.end();
        self.close()
    }

    /// Takes the guest's message `bytes` for the session, with the surfaces it lent and the link
    /// it came on: a reply to a host request goes to the request, any other message to the
    /// session's queue, where its kind does not answer it at once ([`Arrivals`]). noErr, or
    /// [`status::SESSION_NOT_FOUND`] where the session's thread has ended.
    pub(crate) fn deliver(
        &self,
        header: &MessageHeader,
        bytes: &[u8],
        surfaces: Vec<Arc<dyn LentSurface>>,
        link: Option<Arc<dyn Link>>,
    ) -> OsStatus {
        if let Some(link) = link {
            *self.shared.link.lock() = Some(link);
        }
        if header.flags.contains(MessageFlags::REPLY_TO_HOST) {
            self.shared.deliver_reply(header.reply_id, bytes, surfaces);
            return status::NO_ERROR;
        }
        if let Ok(message) = Message::parse(bytes) {
            if !self.shared.standing() && self.arrivals.answer(&self.shared, &message) {
                self.shared.let_go(&surfaces);
                return status::NO_ERROR;
            }
            let waits = self.arrivals.waits(&message);
            if self.shared.asks.note(header, waits, Duration::ZERO) {
                self.shared.start_clerk();
            }
        }
        let job = Job::Message {
            bytes: bytes.to_vec(),
            surfaces,
        };
        match self.queue.send(job) {
            Ok(()) => status::NO_ERROR,
            Err(std::sync::mpsc::SendError(job)) => {
                if let Job::Message { surfaces, .. } = job {
                    self.shared.let_go(&surfaces);
                }
                status::SESSION_NOT_FOUND
            }
        }
    }
}

#[cfg(test)]
mod tests;
