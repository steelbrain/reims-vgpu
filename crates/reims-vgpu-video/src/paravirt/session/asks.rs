//! The guest's messages that wait for a reply, and how long each still waits.
//!
//! The guest's VideoToolbox gives a reply up after a time of its own ([`Patience`]). A reply past
//! that is worse than none. The guest's reader takes each host message from its process's queue,
//! and on one it can't place, such as the reply to a message it gave up, it stops with the rest of
//! the queue unread. It is woken again only as a message comes to an empty queue, so with one left
//! in it, no message of the host's reaches that process any more, whatever its session: each
//! `Dbuf` and each `Demt` goes unanswered, and the video stands still for good (**read** in macOS
//! 14.8.10's, 15.8.5's, 26.7.2's and 27.0's; **measured** in a macOS 26.6.2 guest, 2026-12-27,
//! whose session was behind by 3.3 s after a load). So:
//! - no reply is sent that the guest may no longer wait for ([`Asks::take`]);
//! - a message whose reply needs nothing of the session's thread does not wait for it: it is
//!   answered as it comes ([`Arrivals::answer`]), and an asynchronous frame's or an encoder's
//!   start's by a clerk, a thread of the session's own, once it has waited [`ANSWERED_SOON`]
//!   ([`Asks::clerk`]).
//! - nothing more is sent to a session whose end the guest may no longer wait for
//!   ([`Asks::guest_left`]): it forgets the session then, and its reader stops at a message for a
//!   session it doesn't know as at such a reply (**read** in macOS 14.8.10's and 26.7.2's).
//!
//! A session that stands still for a save ([`super::Session::stand`]) has its guest stand still
//! too, and no wait grows meanwhile. A message the clerk answered before the save has its header's
//! flag cleared as it is written ([`Asks::clear_answered`]), so that the session made of it does
//! not answer it again.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use super::{Job, Shared};
use crate::core::fourcc::FourCc;
use crate::core::runtime::{Bell, MonoTime, Runtime};
use crate::core::sync::Mutex;
use crate::paravirt::message::{Message, MessageFlags, MessageHeader, read_header};

/// The longest a reply comes after its message, where the guest waits 1 s or 1.1 s for it
/// ([`Patience`]): what is left is for the messages' ways between the two, and for a guest whose
/// threads wait for a processor.
pub(crate) const REPLY_WITHIN: Duration = Duration::from_millis(700);
/// [`REPLY_WITHIN`], where the guest waits 10 s.
pub(crate) const CODED_REPLY_WITHIN: Duration = Duration::from_secs(9);
/// How long an asynchronous frame, and an encoder's start, waits for the session's thread to answer
/// it, before the clerk does. Not at once, as the guest sends its next frame on the reply, and so
/// stays a frame or two ahead of a session that keeps up, and a start learns of an encoder that is
/// refused meanwhile.
pub(crate) const ANSWERED_SOON: Duration = Duration::from_millis(350);

/// Whether a message of `kind` ends a decoder's or an encoder's session (invalidate). The guest
/// forgets the session on its reply, or once it gave that up.
pub(crate) fn ends(kind: FourCc) -> bool {
    matches!(&kind.to_be_bytes(), b"dinv" | b"einv")
}

/// How a message waits for its reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Waits {
    /// How long after it a reply may still be sent.
    pub(crate) within: Duration,
    /// The reply the clerk gives it past [`ANSWERED_SOON`], where the session's thread need not
    /// have carried it out for one.
    pub(crate) soon: Option<Vec<u8>>,
}

impl Waits {
    /// A message that is answered once it is carried out, for whose reply the guest waits as for
    /// most.
    pub(crate) const MOST: Waits = Waits {
        within: REPLY_WITHIN,
        soon: None,
    };
}

/// How long a guest waits for the reply to a message that is answered once a picture is coded: a
/// synchronous frame, a tile, and an encoder's frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Patience {
    /// 1 s, as for every other message: macOS 14's, whose creates say protocol 3 (**read** in
    /// 14.8.10's).
    Short,
    /// 10 s, and 1.1 s for the others: macOS 15's, whose creates say protocol 4, and later ones',
    /// 26's 6 (**read** in 15.8.5's, 26.7.2's and 27.0's).
    Coded,
}

impl Patience {
    /// That of the guest whose create of a session says `protocol`, its `,ver`.
    pub(crate) fn of(protocol: Option<u32>) -> Self {
        match protocol {
            Some(4..) => Self::Coded,
            _ => Self::Short,
        }
    }

    /// How a message waits that is answered once a picture is coded.
    pub(crate) fn coded(self) -> Waits {
        match self {
            Self::Short => Waits::MOST,
            Self::Coded => Waits {
                within: CODED_REPLY_WITHIN,
                soon: None,
            },
        }
    }
}

/// What a session's kind says of the guest's messages as they come, on the thread that delivers
/// them.
pub(crate) trait Arrivals: Send + Sync {
    /// Answers `message` at once, where its reply needs nothing the session's thread has: whether
    /// it was.
    fn answer(&self, _shared: &Shared, _message: &Message<'_>) -> bool {
        false
    }

    /// How `message`, which [`Self::answer`] left for the session's thread, waits for its reply.
    fn waits(&self, message: &Message<'_>) -> Waits;

    /// The patience of the session's guest.
    fn patience(&self) -> Patience;
}

/// What became of a reply ([`Shared::reply`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Replied {
    /// It was sent.
    Now,
    /// The guest had its reply, or asked for none.
    Before,
    /// The guest waits for it no longer, and it was not sent.
    TooLate,
}

/// A message the guest waits for the reply of.
struct Asked {
    id: u64,
    kind: FourCc,
    /// How long it had waited at `since`.
    waited: Duration,
    /// When it last began to wait; [`MonoTime::END`] while the session stands still.
    since: MonoTime,
    waits: Waits,
    /// The clerk answered it.
    answered: bool,
}

impl Asked {
    fn waited(&self, now: MonoTime) -> Duration {
        self.waited + now.saturating_duration_since(self.since)
    }
}

#[derive(Default)]
struct State {
    /// The messages waiting, the oldest first.
    asked: VecDeque<Asked>,
    /// The clerk's thread was started.
    clerk: bool,
    /// The clerk waits for a message to answer, with no time of its own.
    idle: bool,
    standing: bool,
    /// The session's thread has ended.
    over: bool,
}

/// The messages of a session's the guest waits for replies of.
#[derive(Default)]
pub(crate) struct Asks {
    /// The clock the waits are timed on: none for what the tests share with no session.
    runtime: Option<Arc<dyn Runtime>>,
    state: Mutex<State>,
    /// Rung as the clerk has something new to do.
    bell: Bell,
}

impl Asks {
    pub(crate) fn new(runtime: Arc<dyn Runtime>, standing: bool) -> Self {
        Self {
            runtime: Some(runtime),
            state: Mutex::new(State {
                standing,
                ..State::default()
            }),
            bell: Bell::new(),
        }
    }

    /// Starts `clerk`, the session's ([`Self::clerk`]), on a thread of its own.
    pub(crate) fn start(&self, clerk: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        match &self.runtime {
            Some(runtime) => runtime.spawn("reims-vgpu-video.vt-clerk", clerk),
            None => Ok(()),
        }
    }

    /// Notes that the guest waits for the reply of the message of `header`, as `waits` says,
    /// having waited `waited` already: whether the session is to have a clerk now, and has none.
    pub(crate) fn note(&self, header: &MessageHeader, waits: Waits, waited: Duration) -> bool {
        let Some(runtime) = &self.runtime else {
            return false;
        };
        let asks = (header.flags).contains(MessageFlags::GUEST_EXPECTS_REPLY)
            && !header.flags.contains(MessageFlags::MORE_FRAGMENTS);
        if !asks {
            return false;
        }
        let soon = waits.soon.is_some();
        let mut state = self.state.lock();
        let since = match state.standing {
            true => MonoTime::END,
            false => runtime.now(),
        };
        state.asked.push_back(Asked {
            id: header.reply_id,
            kind: header.message_type,
            waited,
            since,
            waits,
            answered: false,
        });
        if !soon {
            return false;
        }
        let wakes = std::mem::take(&mut state.idle);
        let starts = !std::mem::replace(&mut state.clerk, true);
        drop(state);
        if wakes {
            self.bell.ring();
        }
        starts
    }

    /// Takes the message of `header` from those that wait, as its reply is about to be sent:
    /// whether it is to be ([`Replied::Now`]), and how long the message has waited.
    pub(crate) fn take(&self, header: &MessageHeader) -> (Replied, Duration) {
        if !header.flags.contains(MessageFlags::GUEST_EXPECTS_REPLY) {
            return (Replied::Before, Duration::ZERO);
        }
        let Some(runtime) = &self.runtime else {
            return (Replied::Now, Duration::ZERO);
        };
        let mut state = self.state.lock();
        let Some(asked) = position(&state, header).and_then(|at| state.asked.remove(at)) else {
            return (Replied::Now, Duration::ZERO);
        };
        let waited = asked.waited(runtime.now());
        let replied = match (asked.answered, waited > asked.waits.within) {
            (true, _) => Replied::Before,
            (false, true) => Replied::TooLate,
            (false, false) => Replied::Now,
        };
        (replied, waited)
    }

    /// Whether the clerk answered the message of `header`, which waits for the session's thread
    /// still, or that before it a session it was saved of did.
    pub(crate) fn is_answered(&self, header: &MessageHeader) -> bool {
        let state = self.state.lock();
        !header.flags.contains(MessageFlags::GUEST_EXPECTS_REPLY)
            || position(&state, header)
                .and_then(|at| state.asked.get(at))
                .is_some_and(|asked| asked.answered)
    }

    /// Whether the guest may have given up waiting for the end of the session it asked for
    /// ([`ends`]), and so know the session no longer.
    pub(crate) fn guest_left(&self) -> bool {
        let Some(runtime) = &self.runtime else {
            return false;
        };
        let now = runtime.now();
        (self.state.lock().asked.iter())
            .any(|asked| ends(asked.kind) && asked.waited(now) > asked.waits.within)
    }

    /// The message `bytes` was carried out: one that got no reply gets none.
    pub(crate) fn done(&self, bytes: &[u8]) {
        if let Ok(header) = read_header(bytes, 0) {
            let mut state = self.state.lock();
            if let Some(at) = position(&state, &header) {
                state.asked.remove(at);
            }
        }
    }

    /// The session stands still, and no wait grows until [`Self::go_on`]. The clerk has sent
    /// nothing after this.
    pub(crate) fn stand(&self) {
        let Some(runtime) = &self.runtime else {
            return;
        };
        let now = runtime.now();
        let mut state = self.state.lock();
        state.standing = true;
        for asked in &mut state.asked {
            asked.waited = asked.waited(now);
            asked.since = MonoTime::END;
        }
    }

    pub(crate) fn go_on(&self) {
        let Some(runtime) = &self.runtime else {
            return;
        };
        let now = runtime.now();
        {
            let mut state = self.state.lock();
            state.standing = false;
            state.idle = false;
            for asked in &mut state.asked {
                asked.since = now;
            }
        }
        self.bell.ring();
    }

    /// Clears the flag that asks for a reply in each of the messages `held` that the clerk
    /// answered, before a save writes them.
    pub(crate) fn clear_answered(&self, held: &mut VecDeque<Job>) {
        for job in held {
            if let Job::Message { bytes, .. } = job
                && read_header(bytes, 0).is_ok_and(|header| self.is_answered(&header))
            {
                MessageFlags::clear_in(bytes, MessageFlags::GUEST_EXPECTS_REPLY);
            }
        }
    }

    /// The session's thread has ended, and the clerk ends.
    pub(crate) fn over(&self) {
        self.state.lock().over = true;
        self.bell.ring();
    }

    /// The clerk's thread: sends on `shared` the reply of each message that has waited
    /// [`ANSWERED_SOON`] and need wait no longer ([`Waits::soon`]), until the session's thread
    /// ends.
    pub(crate) fn clerk(&self, shared: &Shared) {
        let Some(runtime) = &self.runtime else {
            return;
        };
        loop {
            let next = {
                let mut state = self.state.lock();
                if state.over {
                    return;
                }
                let next = match state.standing {
                    true => None,
                    false => self.answer_due(&mut state, runtime.now(), shared),
                };
                state.idle = next.is_none();
                next
            };
            let deadline = next.unwrap_or(MonoTime::END);
            self.bell.wait_until(&**runtime, deadline, || {
                let state = self.state.lock();
                (state.over || (next.is_none() && !state.idle)).then_some(())
            });
        }
    }

    /// Answers those due at `now`, under the state's lock, so that none is sent once the session
    /// stands still: when the next is.
    fn answer_due(&self, state: &mut State, now: MonoTime, shared: &Shared) -> Option<MonoTime> {
        let mut next: Option<MonoTime> = None;
        for asked in state.asked.iter_mut().filter(|asked| !asked.answered) {
            let Some(reply) = &asked.waits.soon else {
                continue;
            };
            let waited = asked.waited(now);
            if waited < ANSWERED_SOON {
                let due = now.saturating_add(ANSWERED_SOON - waited);
                next = Some(next.map_or(due, |next| next.min(due)));
            } else if waited <= asked.waits.within {
                asked.answered = true;
                shared.post_reply(reply);
            }
        }
        next
    }
}

/// Where the message of `header` is among those `state` has.
fn position(state: &State, header: &MessageHeader) -> Option<usize> {
    (state.asked.iter())
        .position(|asked| asked.id == header.reply_id && asked.kind == header.message_type)
}
