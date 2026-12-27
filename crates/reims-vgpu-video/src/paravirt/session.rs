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
use crate::paravirt::status::{self, OsStatus};
use crate::paravirt::{MESSAGE_UNREAD, WireError, names};
use crate::video_delay::{self, Point};

/// A guest surface a message lent the host, as the device resolved it: held by the host until it
/// lets go of it with a `rels` of [`LentSurface::id`].
pub trait LentSurface: Send + Sync + std::fmt::Debug {
    /// The name the guest's kext gives the surface, which a `rels` names it by.
    fn id(&self) -> u64;
    /// The device's own type, for its backend to read.
    fn as_any(&self) -> &dyn std::any::Any;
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

/// A reply to the guest's message of `header`.
pub(crate) fn reply_to(header: &MessageHeader) -> MessageWriter {
    MessageWriter::reply_to(header, MessageFlags::REPLY_TO_GUEST)
}

/// What a session's handle and its thread share.
pub(crate) struct Shared {
    pub(crate) uuid: GuestUuid,
    /// The last link a message came with.
    link: Mutex<Option<Arc<dyn Link>>>,
    /// The host's requests waiting for the guest's reply, by reply identifier.
    waiting: Mutex<HashMap<u64, Answerer<GuestReply>>>,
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
    /// The session's queue, which its handle keeps: none before its start.
    queue: Weak<Sender<Job>>,
    /// What runs as a request's wait ends with no answer, before the request stops waiting: the
    /// tests' way into the instant a reply may come in.
    #[cfg(test)]
    at_timeout: Mutex<Option<AtTimeout>>,
    /// The line its thread logged as it ended, where it logged one: the tests' view of its
    /// counts.
    #[cfg(test)]
    end_line: Mutex<Option<String>>,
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
            queue: Weak::new(),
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

    /// Sends `message` on the last link; false where there is none, the session is closed, or it
    /// was not sent.
    pub(crate) fn send(&self, message: &[u8]) -> bool {
        !self.closed() && self.send_on_link(message)
    }

    /// Sends `message` on the last link, the session closed or not; false where there is none or
    /// it was not sent.
    fn send_on_link(&self, message: &[u8]) -> bool {
        let link = self.link.lock().clone();
        link.is_some_and(|link| link.send(message))
    }

    /// [`Self::send`], logged where the message was not sent.
    pub(crate) fn post(&self, message: &[u8]) {
        if !self.send(message) {
            log::warn!(
                "hardware video: a {}-byte VideoToolbox message was not sent",
                message.len()
            );
        }
    }

    /// Replies to `message` with its `,err` alone.
    pub(crate) fn reply_status(&self, message: &Message<'_>, status: OsStatus) -> Handled {
        let mut reply = reply_to(&message.header());
        reply.s32(names::ERROR, status);
        self.post(&reply.finish());
        Ok(())
    }

    /// Replies to a frame's or a tile's message, of `header`: `status` and no info flags.
    pub(crate) fn reply_frame(&self, header: MessageHeader, status: OsStatus) {
        let mut reply = reply_to(&header);
        reply.s32(names::ERROR, status);
        reply.u32(names::INFO_FLAGS, 0);
        self.post(&reply.finish());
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
        self.post(&reply.finish());
        Ok(())
    }

    /// Replies with the `supported` properties.
    pub(crate) fn reply_supported(&self, message: &Message<'_>, supported: &Value) -> Handled {
        let mut reply = reply_to(&message.header());
        reply.s32(names::ERROR, status::NO_ERROR);
        reply.property_list(names::SUPPORTED_PROPERTIES, Some(supported));
        self.post(&reply.finish());
        Ok(())
    }

    /// The session's thread's work: hands `worker` each message of `jobs` (`handle`), and each
    /// ring of its backend's (`ready`, [`Ready`]), until the handle's end of the queue goes, and
    /// lets go of what a message lent and `handle` did not take. How many messages it could not
    /// read ([`MESSAGE_UNREAD`]).
    pub(crate) fn serve<W>(
        &self,
        worker: &mut W,
        jobs: &Receiver<Job>,
        handle: Handle<W>,
        ready: fn(&mut W),
    ) -> u64 {
        let mut unread = 0;
        while let Ok(job) = jobs.recv() {
            let Job::Message {
                bytes,
                mut surfaces,
            } = job
            else {
                ready(worker);
                continue;
            };
            // Past the session's close, the guest's or the device's reset's, no message is
            // carried out: none writes the guest's memory.
            let handled = if self.closed() {
                Ok(())
            } else {
                handle(worker, &bytes, &mut surfaces)
            };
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
    }

    /// [`Self::request`], and `then` for its reply where it comes past the wait, the one handed
    /// over as the wait ended among them, before what it lent goes back.
    pub(crate) fn request_then(
        &self,
        runtime: &dyn Runtime,
        id: u64,
        before: &[Vec<u8>],
        last: &[u8],
        wait: Duration,
        then: Option<Late>,
    ) -> Result<GuestReply, OsStatus> {
        let kind = crate::paravirt::message::read_header(last, 0)
            .map(|header| header.message_type)
            .unwrap_or(FourCc(0));
        let (answerer, answer) = runtime::answer();
        self.waiting.lock().insert(id, answerer);
        let sent = before.iter().all(|message| self.send(message)) && self.send(last);
        if !sent {
            self.waiting.lock().remove(&id);
            return Err(status::PARAMETER);
        }
        let deadline = runtime.deadline_in(wait);
        answer.wait_until(runtime, deadline).map_err(|unanswered| {
            #[cfg(test)]
            {
                let at_timeout = self.at_timeout.lock().take();
                if let Some(at_timeout) = at_timeout {
                    at_timeout(self);
                }
            }
            let mut waiting = self.waiting.lock();
            if waiting.remove(&id).is_some() {
                if let Some(then) = then {
                    self.keep_late(id, then);
                }
                drop(waiting);
            } else {
                drop(waiting);
                // The reply came as the wait ended: its deliver took the answerer, and gives the
                // reply to the ended wait at once. It is a late reply, as a later one is.
                if let Ok(late) = answer.wait_until(runtime, MonoTime::END) {
                    self.late_reply(then, &late);
                }
            }
            log::warn!("hardware video: no answer to {kind} in {wait:?}: {unanswered:?}");
            status::PARAMETER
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
        if let Some(answerer) = waiting.remove(&reply_id) {
            drop(waiting);
            answerer.give(reply);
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

    /// Keeps `then` for the late reply of request `id`, the oldest kept going past
    /// [`LATE_KEPT`].
    fn keep_late(&self, id: u64, then: Late) {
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
    /// Ends, unanswered, as the session's thread ends ([`Ended`]).
    ended: Answer<()>,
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
    /// A session of `kind` for `uuid`, whose thread runs `worker` on `runtime` with what the
    /// handle shares and its queue.
    pub(crate) fn start(
        uuid: GuestUuid,
        kind: SessionKind,
        runtime: &dyn Runtime,
        link: Option<Arc<dyn Link>>,
        worker: impl FnOnce(Arc<Shared>, Receiver<Job>) + Send + 'static,
    ) -> std::io::Result<Self> {
        let (queue, jobs) = channel();
        let queue = Arc::new(queue);
        let mut shared = Shared::new(uuid, link);
        shared.queue = Arc::downgrade(&queue);
        let shared = Arc::new(shared);
        let theirs = Arc::clone(&shared);
        let (done, ended) = runtime::answer();
        let run = move || {
            worker(theirs, jobs);
            // The thread's end, which `ended` hears as `done` goes unanswered.
            drop(done);
        };
        runtime.spawn(kind.thread(), Box::new(run))?;
        Ok(Self {
            queue,
            kind,
            shared,
            ended,
        })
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
    /// session's queue. noErr, or [`status::SESSION_NOT_FOUND`] where the session's thread has
    /// ended.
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
