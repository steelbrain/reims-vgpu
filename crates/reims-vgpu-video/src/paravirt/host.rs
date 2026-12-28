//! The host's side of the guest's messages: what each is answered with, and what the host sends
//! the guest for it.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::core::fourcc::FourCc;
use crate::core::runtime::Runtime;
use crate::core::sync::Mutex;
use crate::paravirt::decoder::{self, Backend};
use crate::paravirt::encoder::{self, Encoder, EncoderBackend};
use crate::paravirt::lists::{self, MotionEstimationAnswer};
use crate::paravirt::message::{GuestUuid, Message, read_header};
use crate::paravirt::names::{self, HostMessage};
use crate::paravirt::plist::{self, Value};
use crate::paravirt::saved::Reader;
use crate::paravirt::session::asks::Patience;
use crate::paravirt::session::{
    Ended, Lend, LentSurface, Link, Session, SessionKind, surface_release,
};
use crate::paravirt::status::{self, OsStatus};
use crate::video_delay::{self, Point};

/// A codec the host's decoders decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    /// H.264, `avc1`.
    H264,
    /// HEVC, `hvc1`.
    Hevc,
    /// AV1, `av01`.
    Av1,
    /// VP9, `vp09`: decoded alone, as the host has no VP9 encoder.
    Vp9,
}

impl Codec {
    /// The CoreMedia codec type the guest names it by.
    pub const fn fourcc(self) -> FourCc {
        FourCc::new(match self {
            Self::H264 => *b"avc1",
            Self::Hevc => *b"hvc1",
            Self::Av1 => *b"av01",
            Self::Vp9 => *b"vp09",
        })
    }

    /// Its name, as the log lines say it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
            Self::Vp9 => "VP9",
        }
    }

    /// The codec the CoreMedia codec type `fourcc` names, where the host decodes it.
    pub fn from_fourcc(fourcc: FourCc) -> Option<Self> {
        [Self::H264, Self::Hevc, Self::Av1, Self::Vp9]
            .into_iter()
            .find(|codec| codec.fourcc() == fourcc)
    }
}

/// A decoder the host's video arm runs, as the decoder list names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoder {
    /// Its codec.
    pub codec: Codec,
    /// The profiles it decodes, as VideoToolbox numbers them (H.264's `profile_idc`, HEVC's
    /// `general_profile_idc`, AV1's `seq_profile`), in ascending order.
    pub profiles: Vec<u32>,
    /// The highest level it decodes, as the codec numbers it (H.264's `level_idc`, HEVC's
    /// `general_level_idc`, AV1's `seq_level_idx`).
    pub max_level: u32,
}

/// What a guest message is answered with: the status the guest's send returns, and the messages
/// the host sends the guest for it, in order, each at most the guest's 16 KiB dequeue buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    /// The status.
    pub status: OsStatus,
    /// The messages to the guest.
    pub replies: Vec<Vec<u8>>,
}

impl Answer {
    fn status(status: OsStatus) -> Self {
        Self {
            status,
            replies: Vec::new(),
        }
    }

    fn reply(reply: Vec<u8>) -> Self {
        Self {
            status: status::NO_ERROR,
            replies: vec![reply],
        }
    }
}

/// The host's side: the decoders and encoders the host's video arm runs, the answers the module
/// doc of [`crate::paravirt`] lists, and the sessions, by UUID, where it has a backend
/// ([`Host::with_backend`], [`Host::with_encoders`]).
pub struct Host {
    decoders: Vec<Decoder>,
    /// The backend the decoder sessions decode on, and the runtime their threads run on; none
    /// refuses every decoder create.
    backend: Option<(Arc<dyn Backend>, Arc<dyn Runtime>)>,
    encoders: Vec<Encoder>,
    /// The backend the encoder sessions encode on, and the runtime their threads run on; none
    /// lists no encoder and refuses every encoder create.
    encoder_backend: Option<(Arc<dyn EncoderBackend>, Arc<dyn Runtime>)>,
    sessions: Mutex<HashMap<GuestUuid, Session>>,
    /// The sessions the guest closed and those the device's reset ended whose threads have not
    /// been seen to end ([`Host::close_sessions`], [`Host::end_sessions`],
    /// [`Host::sessions_left`]).
    ending: Mutex<Vec<Ended>>,
    /// Whether the sessions keep what a save writes of them ([`Host::keep_for_save`]).
    keeps: AtomicBool,
}

/// A session as a save writes it ([`Host::saved`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedSession {
    /// The UUID the guest names it by.
    pub uuid: GuestUuid,
    /// What makes it go on ([`Host::restore`]).
    pub bytes: Vec<u8>,
}

/// The first byte of [`SavedSession::bytes`], a session's kind: a decoder of a guest with
/// [`Patience::Short`], or of one whose patience was not written.
const SAVED_DECODER: u8 = 0;
/// A decoder of a guest with [`Patience::Coded`].
const SAVED_PATIENT_DECODER: u8 = 1;

impl Default for Host {
    /// A host with no decoder or encoder, which opens no session.
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl std::fmt::Debug for Host {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Host")
            .field("decoders", &self.decoders)
            .field("backend", &self.backend.is_some())
            .field("encoders", &self.encoders)
            .finish_non_exhaustive()
    }
}

impl Host {
    /// A host whose decoder list holds `decoders`, and which opens no session.
    pub fn new(decoders: Vec<Decoder>) -> Self {
        Self {
            decoders,
            backend: None,
            encoders: Vec::new(),
            encoder_backend: None,
            sessions: Mutex::default(),
            ending: Mutex::default(),
            keeps: AtomicBool::new(false),
        }
    }

    /// A host whose decoder list holds `decoders`, each of whose sessions decodes on `backend`,
    /// on a thread of `runtime`'s.
    pub fn with_backend(
        decoders: Vec<Decoder>,
        backend: Arc<dyn Backend>,
        runtime: Arc<dyn Runtime>,
    ) -> Self {
        let mut host = Self::new(decoders);
        host.backend = Some((backend, runtime));
        host
    }

    /// This host, its encoder list holding `encoders`, each of whose sessions encodes on
    /// `backend`, on a thread of `runtime`'s.
    pub fn with_encoders(
        mut self,
        encoders: Vec<Encoder>,
        backend: Arc<dyn EncoderBackend>,
        runtime: Arc<dyn Runtime>,
    ) -> Self {
        self.encoders = encoders;
        self.encoder_backend = Some((backend, runtime));
        self
    }

    /// The decoders the list holds.
    pub fn decoders(&self) -> &[Decoder] {
        &self.decoders
    }

    /// The encoders the list holds: none without an encoder backend.
    pub fn encoders(&self) -> &[Encoder] {
        if self.encoder_backend.is_some() {
            &self.encoders
        } else {
            &[]
        }
    }

    /// Ends every session for the device's reset: the guest's kext let go of every lend at its
    /// stop, and the rebooted guest may use the pages a lent surface named. Each session sends
    /// nothing more, no `rels` either ([`Session::end`]), its requests waiting for the guest end
    /// at once, and its thread carries out no message past the one in hand; its UUID is answered
    /// as one with no session. One the guest closed before sends nothing more either.
    /// [`Self::sessions_left`] waits for the threads.
    pub fn end_sessions(&self) {
        // Under `ending`'s lock, so a wait that finds none ending finds none taken but not yet
        // ending, whichever of the reset's two ends them.
        let mut ending = self.ending.lock();
        for closed in &*ending {
            closed.end();
        }
        let ended: Vec<Session> = std::mem::take(&mut *self.sessions.lock())
            .into_values()
            .collect();
        ending.extend(ended.into_iter().map(Session::end));
    }

    /// Closes each session `take` takes out of the table, as the guest does ([`Session::close`]).
    /// Its message in hand may still write a surface the guest lent, so a reset that comes before
    /// that is done waits for it as for one it ended itself ([`Self::sessions_left`]).
    fn close_sessions(&self, take: impl FnOnce(&mut HashMap<GuestUuid, Session>) -> Vec<Session>) {
        // Under `ending`'s lock, as [`Self::end_sessions`] says.
        let mut ending = self.ending.lock();
        let closed = take(&mut self.sessions.lock());
        if let Some(runtime) = self.runtime() {
            ending.retain(|closed| !closed.wait_until(runtime, runtime.now()));
        }
        ending.extend(closed.into_iter().map(Session::close));
    }

    /// Has each session opened from now on keep what a save writes of it, for a VM that can be
    /// suspended: a decoder's samples since its stream's last key picture.
    pub fn keep_for_save(&self) {
        self.keeps.store(true, Ordering::SeqCst);
    }

    /// The sessions the guest has open that a save can't write, each of which the guest would find
    /// gone in the VM the save makes: an encoder, and a decoder that does not keep its stream
    /// ([`Self::keep_for_save`]) or whose stream went past what is kept of one.
    pub fn unsavable_sessions(&self) -> Vec<(GuestUuid, SessionKind)> {
        let sessions = self.sessions.lock();
        let unsavable = (sessions.iter()).filter(|(_, session)| !session.is_savable());
        unsavable
            .map(|(uuid, session)| (*uuid, session.kind()))
            .collect()
    }

    /// Has each session a save can write stand still until [`Self::go_on`], as the guest does: it
    /// ends the message it has in hand, waiting for no answer of the guest's, and keeps those after
    /// it. [`Self::sessions_at_work`] answers when each does. The device hands the host no message
    /// of the guest's meanwhile.
    pub fn stand(&self) {
        let mut sessions = self.sessions.lock();
        for session in sessions.values_mut().filter(|session| session.is_savable()) {
            session.stand();
        }
    }

    /// How many of the sessions told to stand still ([`Self::stand`]) have a message in hand, which
    /// may still write a surface the guest lent. Waits for none of them.
    pub fn sessions_at_work(&self) -> usize {
        let Some(runtime) = self.runtime() else {
            return 0;
        };
        let mut sessions = self.sessions.lock();
        let at_work = sessions.values_mut().filter_map(|session| {
            // Every one is asked, and not only the first at work.
            session.is_at_work(runtime).then_some(())
        });
        at_work.count()
    }

    /// The sessions told to stand still ([`Self::stand`]) go on.
    pub fn go_on(&self) {
        self.sessions.lock().values_mut().for_each(Session::go_on);
    }

    /// The sessions the guest has open, each of which stands still ([`Self::stand`]), as a save
    /// writes them; `None` where one can't be ([`Self::unsavable_sessions`]).
    pub fn saved(&self) -> Option<Vec<SavedSession>> {
        let sessions = self.sessions.lock();
        let Some(runtime) = self.runtime() else {
            return Some(Vec::new());
        };
        let saved = sessions.iter().map(|(&uuid, session)| {
            let mut bytes = match session.kind() {
                SessionKind::Decoder => match session.patience() {
                    Patience::Short => vec![SAVED_DECODER],
                    Patience::Coded => vec![SAVED_PATIENT_DECODER],
                },
                SessionKind::Encoder => return None,
            };
            bytes.extend(session.saved(runtime)?);
            Some(SavedSession { uuid, bytes })
        });
        saved.collect()
    }

    /// Makes the sessions `saved` ([`Self::saved`]) again, each under its UUID, for the guest of a
    /// VM's save that a load goes on with: each stands still until [`Self::go_on`], and its
    /// messages go on `link` until one of the guest's comes with another. `lend` makes a surface
    /// the guest lent again of the bytes [`LentSurface::saved`] gave. False, with none made, where
    /// one does not read or is of a codec the host does not decode.
    #[must_use]
    pub fn restore(&self, saved: &[SavedSession], link: &Arc<dyn Link>, lend: Lend<'_>) -> bool {
        let read = |session: &SavedSession| {
            let mut bytes = Reader::new(&session.bytes);
            let patience = match bytes.u8()? {
                SAVED_DECODER => Patience::Short,
                SAVED_PATIENT_DECODER => Patience::Coded,
                _ => return None,
            };
            let decoder = decoder::Saved::read(&mut bytes, lend)?;
            let decodes = self.decoders.iter().any(|d| d.codec == decoder.codec());
            (bytes.is_at_end() && decodes).then_some((session.uuid, patience, decoder))
        };
        let Some(read) = saved.iter().map(read).collect::<Option<Vec<_>>>() else {
            return false;
        };
        let Some((backend, runtime)) = &self.backend else {
            return read.is_empty();
        };
        let mut made = HashMap::new();
        for (uuid, patience, saved) in read {
            let (backend, runtime) = (Arc::clone(backend), Arc::clone(runtime));
            let link = Some(Arc::clone(link));
            match decoder::restore(uuid, saved, patience, backend, runtime, link) {
                Ok(session) => made.insert(uuid, session),
                Err(error) => {
                    log::warn!("hardware video: a decoder session's thread did not start: {error}");
                    made.into_values()
                        .for_each(|session: Session| drop(session.end()));
                    return false;
                }
            };
        }
        self.sessions.lock().extend(made);
        true
    }

    /// How many sessions the guest closed whose threads have not ended: each may still write a
    /// surface the guest lent, and owes the `rels` of what it was lent, which the guest's kext
    /// holds the lend for. Waits for none of them.
    pub fn sessions_closing(&self) -> usize {
        let mut ending = self.ending.lock();
        if let Some(runtime) = self.runtime() {
            ending.retain(|closed| !closed.wait_until(runtime, runtime.now()));
        }
        ending.len()
    }

    /// The runtime the sessions' threads run on: none for a host with no backend, which opens no
    /// session.
    fn runtime(&self) -> Option<&dyn Runtime> {
        let decodes = self.backend.as_ref().map(|(_, runtime)| runtime);
        let encodes = self.encoder_backend.as_ref().map(|(_, runtime)| runtime);
        decodes.or(encodes).map(|runtime| &**runtime)
    }

    /// What the session of `uuid` and its thread share, where it has one: the tests' view of it.
    #[cfg(test)]
    pub(crate) fn session_shared(
        &self,
        uuid: GuestUuid,
    ) -> Option<Arc<crate::paravirt::session::Shared>> {
        self.sessions.lock().get(&uuid).map(Session::shared)
    }

    /// Whether each session [`Self::sessions_left`] waits for ends within `real` time, for the
    /// tests, whose sessions' own clock stands still.
    #[cfg(test)]
    pub(crate) fn sessions_end_within(&self, real: Duration) -> bool {
        crate::core::runtime::within_real(real, || self.sessions_left(Duration::ZERO) == 0)
    }

    /// Waits up to `within` for the threads of the sessions [`Self::end_sessions`] ended, and of
    /// those the guest closed before it, and answers how many have not ended: none once nothing
    /// of any of them can write the guest's memory, their messages in hand done and their
    /// decoders and encoders dropped.
    pub fn sessions_left(&self, within: Duration) -> usize {
        let ending = std::mem::take(&mut *self.ending.lock());
        let Some(runtime) = self.runtime() else {
            return 0;
        };
        let deadline = runtime.deadline_in(within);
        let left: Vec<Ended> = (ending.into_iter())
            .filter(|ended| !ended.wait_until(runtime, deadline))
            .collect();
        // With any the other of the reset's two ended meanwhile.
        let mut ending = self.ending.lock();
        ending.extend(left);
        ending.len()
    }

    /// [`Self::deliver_lending`] of a message that lends nothing, with no link for sessions.
    pub fn deliver(&self, bytes: &[u8]) -> Answer {
        self.deliver_lending(bytes, Vec::new(), None)
    }

    /// Answers the guest's message `bytes`, as the kext took it from its client, with the
    /// surfaces it lent and the link the host's later messages go on: a message that does not
    /// read is malformed, one for a session goes to it (noErr, its replies sent on the link
    /// later), and one for a UUID with none is answered so. A surface lent with a message that
    /// keeps none is let go of at once.
    pub fn deliver_lending(
        &self,
        bytes: &[u8],
        surfaces: Vec<Arc<dyn LentSurface>>,
        link: Option<Arc<dyn Link>>,
    ) -> Answer {
        let header = match read_header(bytes, 0).and_then(|_| Message::parse(bytes)) {
            Ok(message) => message.header(),
            Err(error) => {
                let_go(link.as_deref(), &surfaces);
                return Answer::status(error.status());
            }
        };
        if HostMessage::from_fourcc(header.message_type).is_none() {
            // Under the sessions' lock: a session's deliver queues the message or hands the reply
            // over, and waits for nothing.
            let sessions = self.sessions.lock();
            if let Some(session) = sessions.get(&header.guest_uuid) {
                return Answer::status(session.deliver(&header, bytes, surfaces, link));
            }
            drop(sessions);
            let_go(link.as_deref(), &surfaces);
            return Answer::status(status::SESSION_NOT_FOUND);
        }
        let_go(link.as_deref(), &surfaces);
        self.answer(bytes, link)
    }

    /// Answers a message the host answers itself.
    fn answer(&self, bytes: &[u8], link: Option<Arc<dyn Link>>) -> Answer {
        let message = match Message::parse(bytes) {
            Ok(message) => message,
            Err(error) => return Answer::status(error.status()),
        };
        let header = message.header();
        let Some(kind) = HostMessage::from_fourcc(header.message_type) else {
            return Answer::status(status::SESSION_NOT_FOUND);
        };
        let replied = |reply: Result<Vec<u8>, crate::paravirt::WireError>| match reply {
            Ok(reply) => Answer::reply(reply),
            Err(error) => Answer::status(error.status()),
        };
        // A guest that asks for the lists, or opens a session, is about to decode or encode.
        if let Some((_, runtime)) = &self.backend {
            crate::library_pages::read_ahead(runtime);
        }
        match kind {
            HostMessage::DecoderList => replied(lists::decoder_list(&message, &self.decoders)),
            HostMessage::DecoderCapabilities => {
                replied(lists::decoder_capabilities(&message, &self.decoders))
            }
            HostMessage::EncoderList => replied(lists::encoder_list(&message, self.encoders())),
            HostMessage::MotionEstimationList => match lists::motion_estimation_list(&message) {
                Ok(MotionEstimationAnswer::Reply(reply)) => Answer::reply(reply),
                Ok(MotionEstimationAnswer::Refused(status)) => Answer::status(status),
                Err(error) => Answer::status(error.status()),
            },
            HostMessage::CreateDecoder => {
                // A decoder create needs a nonzero `,cod` and reads `,ver`, as Apple's create
                // reads them.
                match (message.s32(names::CODEC), message.u32(names::VERSION)) {
                    (Ok(Some(codec)), Ok(version)) if codec != 0 => {
                        let status = self.create_decoder(
                            header.guest_uuid,
                            codec,
                            Patience::of(version),
                            link,
                        );
                        Answer::reply(lists::create_reply(&message, status))
                    }
                    (Err(error), _) | (_, Err(error)) => Answer::status(error.status()),
                    _ => Answer::status(status::MALFORMED_MESSAGE),
                }
            }
            HostMessage::CreateEncoder => {
                // An encoder create needs a nonzero `,cod` and reads `,ver`, `,cid` and `,gin`.
                let read = || -> Result<_, crate::paravirt::WireError> {
                    let codec = message.s32(names::CODEC)?;
                    let version = message.u32(names::VERSION)?;
                    let asked = match message.property_list_bytes(names::CODEC_ID)? {
                        Some(bytes) if !bytes.is_empty() => Some(plist::decode(bytes)?),
                        _ => None,
                    };
                    message.property_list_bytes(names::GUEST_INFO)?;
                    Ok((codec, version, asked))
                };
                match read() {
                    Ok((Some(codec), version, asked)) if codec != 0 => {
                        let status = self.create_encoder(
                            header.guest_uuid,
                            codec,
                            version.unwrap_or(0),
                            asked.as_ref(),
                            link,
                        );
                        Answer::reply(lists::create_reply(&message, status))
                    }
                    Err(error) => Answer::status(error.status()),
                    _ => Answer::status(status::MALFORMED_MESSAGE),
                }
            }
            HostMessage::CreateMotionEstimation => match message.u32(names::VERSION) {
                Ok(_) => Answer::reply(lists::create_reply(
                    &message,
                    status::MOTION_ESTIMATION_PROCESSOR_NOT_FOUND,
                )),
                Err(error) => Answer::status(error.status()),
            },
            // `-all` ends every session, any other close the one of its UUID, where there is
            // one ([`Session::close`]): the guest has let go of it, so its requests waiting for
            // the guest end at once, it sends nothing more but the `rels` of what it was lent, and
            // its thread carries out no message past the one in hand.
            HostMessage::Destroy => {
                let all = header.message_type == FourCc::new(*b"-all");
                self.close_sessions(|sessions| {
                    if all {
                        std::mem::take(sessions).into_values().collect()
                    } else {
                        sessions.remove(&header.guest_uuid).into_iter().collect()
                    }
                });
                Answer::status(status::NO_ERROR)
            }
            HostMessage::Jpeg => {
                Answer::reply(lists::jpeg_reply(&message, status::NO_JPEG_HARDWARE))
            }
        }
    }

    /// Opens a decoder session of the codec type `codec` for `uuid`, replacing one it had: noErr,
    /// or kVTCouldNotFindVideoDecoderErr where the host has no backend or no decoder of it.
    fn create_decoder(
        &self,
        uuid: GuestUuid,
        codec: i32,
        patience: Patience,
        link: Option<Arc<dyn Link>>,
    ) -> OsStatus {
        let codec = Codec::from_fourcc(FourCc(u32::from_be_bytes(codec.to_be_bytes())))
            .filter(|codec| self.decoders.iter().any(|d| d.codec == *codec));
        let backend = (self.backend.as_ref()).filter(|(backend, _)| !backend.is_gone());
        let (Some(codec), Some((backend, runtime))) = (codec, backend) else {
            return status::COULD_NOT_FIND_VIDEO_DECODER;
        };
        let keeps = self.keeps.load(Ordering::SeqCst);
        let (backend, runtime) = (Arc::clone(backend), Arc::clone(runtime));
        match decoder::start(uuid, codec, patience, backend, runtime, link, keeps) {
            Ok(session) => {
                // The one it replaces is closed, as a close of its UUID closes it.
                self.close_sessions(|sessions| {
                    sessions.insert(uuid, session).into_iter().collect()
                });
                status::NO_ERROR
            }
            Err(error) => {
                log::warn!("hardware video: a decoder session's thread did not start: {error}");
                status::COULD_NOT_FIND_VIDEO_DECODER
            }
        }
    }
}

/// The host's teardown, the device's release, closes each session as the reset does
/// ([`Host::end_sessions`]): its requests waiting for the guest end at once and it sends nothing
/// more; nothing waits for its thread.
impl Drop for Host {
    fn drop(&mut self) {
        self.end_sessions();
    }
}

impl Host {
    /// Opens an encoder session of the codec type `codec` for `uuid`, replacing one it had:
    /// noErr, or kVTCouldNotFindVideoEncoderErr where the host has no encoder of it, or `asked`
    /// names another than the ID its encoder of it is listed by, Apple's hardware encoder's
    /// ([`lists::apple_encoder_id`]).
    fn create_encoder(
        &self,
        uuid: GuestUuid,
        codec: i32,
        version: u32,
        asked: Option<&Value>,
        link: Option<Arc<dyn Link>>,
    ) -> OsStatus {
        let codec = Codec::from_fourcc(FourCc(u32::from_be_bytes(codec.to_be_bytes())));
        let encoder = codec.and_then(|codec| self.encoders().iter().find(|e| e.codec == codec));
        let named = |encoder: &Encoder| {
            asked.is_none_or(|asked| asked.as_str() == Some(lists::apple_encoder_id(encoder.codec)))
        };
        let backend = (self.encoder_backend.as_ref()).filter(|(backend, _)| !backend.is_gone());
        let (Some(encoder), Some((backend, runtime))) = (encoder.filter(|e| named(e)), backend)
        else {
            return status::COULD_NOT_FIND_VIDEO_ENCODER;
        };
        let started = encoder::start(
            uuid,
            encoder.clone(),
            version,
            Arc::clone(backend),
            Arc::clone(runtime),
            link,
        );
        match started {
            Ok(session) => {
                // The one it replaces is closed, as a close of its UUID closes it.
                self.close_sessions(|sessions| {
                    sessions.insert(uuid, session).into_iter().collect()
                });
                status::NO_ERROR
            }
            Err(error) => {
                log::warn!("hardware video: an encoder session's thread did not start: {error}");
                status::COULD_NOT_FIND_VIDEO_ENCODER
            }
        }
    }
}

/// Lets go of `surfaces` on `link`: a `rels` of their IDs, where there are any.
fn let_go(link: Option<&dyn Link>, surfaces: &[Arc<dyn LentSurface>]) {
    if surfaces.is_empty() {
        return;
    }
    video_delay::at(Point::Rels).wait();
    for surface in surfaces {
        surface.letting_go();
    }
    let ids: Vec<u64> = surfaces.iter().map(|surface| surface.id()).collect();
    if !link.is_some_and(|link| link.send(&surface_release(&ids))) {
        log::warn!(
            "hardware video: a release of {} lent surfaces was not sent",
            ids.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paravirt::message::{GuestUuid, MessageFlags, MessageWriter};
    use crate::paravirt::plist::{Value, encode};

    fn decoders() -> Vec<Decoder> {
        vec![
            Decoder {
                codec: Codec::H264,
                profiles: vec![66, 77, 100],
                max_level: 52,
            },
            Decoder {
                codec: Codec::Hevc,
                profiles: vec![1, 2, 3],
                max_level: 153,
            },
        ]
    }

    fn request(kind: &[u8; 4]) -> MessageWriter {
        MessageWriter::new(
            FourCc::new(*kind),
            MessageFlags::GUEST_EXPECTS_REPLY,
            Some(GuestUuid([0x5a; 16])),
            9,
        )
    }

    /// The one reply `answer` holds, checked as the reply to a request of `kind`, and its status.
    fn one_reply(answer: &Answer, kind: &[u8; 4]) -> Vec<u8> {
        assert_eq!(answer.status, 0);
        let [reply] = answer.replies.as_slice() else {
            panic!("one reply, not {}", answer.replies.len())
        };
        let header = Message::parse(reply).unwrap().header();
        assert_eq!(header.message_type, FourCc::new(*kind));
        assert_eq!(header.flags, MessageFlags::REPLY_TO_GUEST);
        assert_eq!(header.guest_uuid, GuestUuid([0x5a; 16]));
        assert_eq!(header.reply_id, 9);
        reply.clone()
    }

    fn levels(level: i64, keys: &[&str]) -> Value {
        Value::Dictionary(
            keys.iter()
                .map(|k| ((*k).to_owned(), Value::Integer(level)))
                .collect(),
        )
    }

    fn integers(values: &[i64]) -> Value {
        Value::Array(values.iter().map(|&v| Value::Integer(v)).collect())
    }

    /// The driver's libraries are read in as the guest asks what the host decodes, so that a
    /// first decode finds their code in memory.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_decoder_list_reads_the_driver_s_libraries_ahead() {
        use crate::core::runtime::StdRuntime;
        use crate::library_pages::testkit::DriverLibrary;

        /// A backend that makes no decoder.
        struct NoDecoder;
        impl Backend for NoDecoder {
            fn open(
                &self,
                _config: &crate::paravirt::DecoderConfig,
            ) -> Result<Box<dyn crate::paravirt::BackendDecoder>, OsStatus> {
                Err(status::COULD_NOT_FIND_VIDEO_DECODER)
            }
        }
        assert!(DriverLibrary::is_read_in(|library| {
            crate::library_pages::remember_used();
            library.take_back();
            let host = Host::with_backend(decoders(), Arc::new(NoDecoder), StdRuntime::shared());
            let mut decs = request(b"decs");
            decs.u32(names::VERSION, 6);
            one_reply(&host.deliver(&decs.finish()), b"decs");
        }));
    }

    /// `decs` lists each decoder, its profiles and its level, as the module doc of `lists` says.
    #[test]
    fn the_decoder_list_names_each_decoder_with_its_profiles_and_level() {
        let mut decs = request(b"decs");
        decs.u32(names::VERSION, 6);
        let reply = one_reply(&Host::new(decoders()).deliver(&decs.finish()), b"decs");
        let message = Message::parse(&reply).unwrap();
        assert_eq!(message.u32(names::VERSION).unwrap(), Some(6));
        let entry = |id: &str, name: &str, codec: &str, profiles: &[i64], level: i64| {
            let details = profiles
                .iter()
                .map(|p| (p.to_string(), levels(level, &["VTMaxDecodeLevel"])))
                .collect();
            Value::dictionary([
                ("CMClassImplementationID", Value::string(id)),
                ("CMClassImplementationName", Value::string(name)),
                ("IsPreferredInternalPlugin", Value::Boolean(false)),
                ("VTCodecType", Value::Array(vec![Value::string(codec)])),
                ("VTRating", Value::Integer(400)),
                (
                    "VTDecoderCapabilities",
                    Value::dictionary([
                        ("VTPerProfileDetails", Value::Dictionary(details)),
                        ("VTSupportedProfileArray", integers(profiles)),
                    ]),
                ),
            ])
        };
        let expected = Value::Array(vec![
            entry(
                "reims-vgpu-video.videodecoder.avc",
                "reims-vgpu-video Decoder - AVC",
                "avc1",
                &[66, 77, 100],
                52,
            ),
            entry(
                "reims-vgpu-video.videodecoder.hevc",
                "reims-vgpu-video Decoder - HEVC",
                "hvc1",
                &[1, 2, 3],
                153,
            ),
        ]);
        assert_eq!(
            message.property_list_bytes(names::DECODERS).unwrap(),
            Some(encode(&expected).as_slice())
        );
    }

    /// A host with no decoder lists none.
    #[test]
    fn a_host_with_no_decoder_lists_none() {
        let mut decs = request(b"decs");
        decs.u32(names::VERSION, 6);
        let reply = one_reply(&Host::default().deliver(&decs.finish()), b"decs");
        let message = Message::parse(&reply).unwrap();
        assert_eq!(
            message.property_list_bytes(names::DECODERS).unwrap(),
            Some(encode(&Value::Array(Vec::new())).as_slice())
        );
    }

    /// `dcap` answers the capabilities of a codec the host decodes, and NULL for any other.
    #[test]
    fn a_decoders_capabilities_are_its_profiles_and_level() {
        let host = Host::new(decoders());
        let mut dcap = request(b"dcap");
        dcap.s32(names::CODEC, FourCc::new(*b"hvc1").0.cast_signed());
        let reply = one_reply(&host.deliver(&dcap.finish()), b"dcap");
        let message = Message::parse(&reply).unwrap();
        let support = |p: &str| {
            (
                p.to_owned(),
                Value::dictionary([
                    ("VTIsHardwareAccelerated", Value::Boolean(true)),
                    ("VTMaxDecodeLevel", Value::Integer(153)),
                    ("VTMaxPlaybackLevel", Value::Integer(153)),
                ]),
            )
        };
        let expected = Value::dictionary([
            ("VTIsHDRAllowedOnDevice", Value::Boolean(true)),
            (
                "VTPerProfileSupport",
                Value::Dictionary(vec![support("1"), support("2"), support("3")]),
            ),
            ("VTSupportedProfiles", integers(&[1, 2, 3])),
        ]);
        assert_eq!(
            message
                .property_list_bytes(names::DECODER_CAPABILITIES)
                .unwrap(),
            Some(encode(&expected).as_slice())
        );
        assert_eq!(message.u32(names::VERSION).unwrap(), Some(6));
        let mut vp9 = request(b"dcap");
        vp9.s32(names::CODEC, FourCc::new(*b"vp09").0.cast_signed());
        let reply = one_reply(&host.deliver(&vp9.finish()), b"dcap");
        let message = Message::parse(&reply).unwrap();
        assert_eq!(
            message
                .property_list_bytes(names::DECODER_CAPABILITIES)
                .unwrap(),
            Some(&[][..])
        );
    }

    /// A host that decodes VP9 lists `vp09` beside the others, its profiles and level as `vpcC`
    /// numbers them, and answers its capabilities; a create of it opens a session.
    #[test]
    fn a_vp9_decoder_is_listed_and_answers_its_capabilities() {
        let mut list = decoders();
        list.push(Decoder {
            codec: Codec::Vp9,
            profiles: vec![0, 2],
            max_level: 62,
        });
        let host = Host::new(list);
        let mut decs = request(b"decs");
        decs.u32(names::VERSION, 6);
        let reply = one_reply(&host.deliver(&decs.finish()), b"decs");
        let message = Message::parse(&reply).unwrap();
        let listed = plist::decode(
            message
                .property_list_bytes(names::DECODERS)
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        let Value::Array(entries) = listed else {
            panic!("a list")
        };
        assert_eq!(entries.len(), 3, "H.264, HEVC and VP9");
        let details = ["0", "2"]
            .map(|p| (p.to_owned(), levels(62, &["VTMaxDecodeLevel"])))
            .to_vec();
        let expected = Value::dictionary([
            (
                "CMClassImplementationID",
                Value::string("reims-vgpu-video.videodecoder.vp9"),
            ),
            (
                "CMClassImplementationName",
                Value::string("reims-vgpu-video Decoder - VP9"),
            ),
            ("IsPreferredInternalPlugin", Value::Boolean(false)),
            ("VTCodecType", Value::Array(vec![Value::string("vp09")])),
            ("VTRating", Value::Integer(400)),
            (
                "VTDecoderCapabilities",
                Value::dictionary([
                    ("VTPerProfileDetails", Value::Dictionary(details)),
                    ("VTSupportedProfileArray", integers(&[0, 2])),
                ]),
            ),
        ]);
        assert_eq!(entries[2], expected);
        let mut dcap = request(b"dcap");
        dcap.s32(names::CODEC, FourCc::new(*b"vp09").0.cast_signed());
        let reply = one_reply(&host.deliver(&dcap.finish()), b"dcap");
        let message = Message::parse(&reply).unwrap();
        let capabilities = plist::decode(
            message
                .property_list_bytes(names::DECODER_CAPABILITIES)
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            capabilities.get("VTSupportedProfiles"),
            Some(&integers(&[0, 2]))
        );
    }

    /// `encs` and `meps` list nothing; `meps` from a guest older than protocol 6 is refused with
    /// no reply.
    #[test]
    fn no_encoder_and_no_motion_estimation_are_listed() {
        let host = Host::new(decoders());
        let mut encs = request(b"encs");
        encs.u32(names::VERSION, 6);
        let reply = one_reply(&host.deliver(&encs.finish()), b"encs");
        let message = Message::parse(&reply).unwrap();
        let empty = encode(&Value::Array(Vec::new()));
        assert_eq!(
            message.property_list_bytes(names::ENCODERS).unwrap(),
            Some(empty.as_slice())
        );
        let mut meps = request(b"meps");
        meps.u32(names::VERSION, 6);
        let reply = one_reply(&host.deliver(&meps.finish()), b"meps");
        let message = Message::parse(&reply).unwrap();
        assert_eq!(
            message
                .property_list_bytes(names::MOTION_ESTIMATORS)
                .unwrap(),
            Some(empty.as_slice())
        );
        let mut old = request(b"meps");
        old.u32(names::VERSION, 5);
        assert_eq!(
            host.deliver(&old.finish()),
            Answer::status(status::UNSUPPORTED_GUEST)
        );
    }

    /// A create is refused in its reply's `,err`, as for a codec the host lacks, and its close
    /// taken; a create with no codec type is malformed, with no reply.
    #[test]
    fn a_create_is_refused_in_its_reply_and_its_close_taken() {
        let host = Host::new(decoders());
        for (kind, refused) in [
            (b"+dec", status::COULD_NOT_FIND_VIDEO_DECODER),
            (b"+enc", status::COULD_NOT_FIND_VIDEO_ENCODER),
        ] {
            let mut create = request(kind);
            create.s32(names::CODEC, FourCc::new(*b"avc1").0.cast_signed());
            create.u32(names::VERSION, 6);
            let reply = one_reply(&host.deliver(&create.finish()), kind);
            let message = Message::parse(&reply).unwrap();
            assert_eq!(message.s32(names::ERROR).unwrap(), Some(refused));
            assert_eq!(message.u32(names::VERSION).unwrap(), Some(6));
            assert!(
                message
                    .property_list_bytes(names::HOST_INFO)
                    .unwrap()
                    .is_some()
            );
            let mut bare = request(kind);
            bare.u32(names::VERSION, 6);
            assert_eq!(
                host.deliver(&bare.finish()),
                Answer::status(status::MALFORMED_MESSAGE)
            );
        }
        let mut mep = request(b"+mep");
        mep.u32(names::VERSION, 6);
        let reply = one_reply(&host.deliver(&mep.finish()), b"+mep");
        let message = Message::parse(&reply).unwrap();
        assert_eq!(
            message.s32(names::ERROR).unwrap(),
            Some(status::MOTION_ESTIMATION_PROCESSOR_NOT_FOUND)
        );
        for kind in [b"-dec", b"-enc", b"-mep", b"-uui", b"-all"] {
            assert_eq!(
                host.deliver(&request(kind).finish()),
                Answer::status(status::NO_ERROR)
            );
        }
    }

    /// A host whose video ended in the run lists its codecs still, as the guest read them, and
    /// refuses each new session as a host without the codec does; before, it opens them.
    #[test]
    fn a_create_is_refused_once_the_arm_is_gone() {
        use crate::core::runtime::StdRuntime;

        struct Arm(Arc<AtomicBool>);
        impl Backend for Arm {
            fn open(
                &self,
                _config: &crate::paravirt::DecoderConfig,
            ) -> Result<Box<dyn crate::paravirt::BackendDecoder>, OsStatus> {
                Err(status::COULD_NOT_FIND_VIDEO_DECODER)
            }
            fn is_gone(&self) -> bool {
                self.0.load(Ordering::SeqCst)
            }
        }
        impl EncoderBackend for Arm {
            fn open(
                &self,
                _config: &crate::paravirt::EncoderConfig,
            ) -> Result<Box<dyn crate::paravirt::BackendEncoder>, OsStatus> {
                Err(status::COULD_NOT_FIND_VIDEO_ENCODER)
            }
            fn is_gone(&self) -> bool {
                self.0.load(Ordering::SeqCst)
            }
        }
        let gone = Arc::new(AtomicBool::new(false));
        let arm = || Arc::new(Arm(Arc::clone(&gone)));
        let encoder = Encoder {
            codec: Codec::H264,
            profiles: vec![crate::codec::encode::Profile::H264High],
            max_width: 1920,
            max_height: 1080,
            takes_plans: false,
        };
        let host = Host::with_backend(decoders(), arm(), StdRuntime::shared()).with_encoders(
            vec![encoder],
            arm(),
            StdRuntime::shared(),
        );
        let create = |kind: &[u8; 4]| {
            let mut create = request(kind);
            create.s32(names::CODEC, FourCc::new(*b"avc1").0.cast_signed());
            create.u32(names::VERSION, 6);
            let reply = one_reply(&host.deliver(&create.finish()), kind);
            Message::parse(&reply).unwrap().s32(names::ERROR).unwrap()
        };
        let open = Some(status::NO_ERROR);
        assert_eq!([create(b"+dec"), create(b"+enc")], [open, open]);
        gone.store(true, Ordering::SeqCst);
        assert_eq!(create(b"+dec"), Some(status::COULD_NOT_FIND_VIDEO_DECODER));
        assert_eq!(create(b"+enc"), Some(status::COULD_NOT_FIND_VIDEO_ENCODER));
    }

    /// A JPEG request is answered with no JPEG hardware; a session's message, as for a UUID with
    /// none; bytes with no message header, as malformed.
    #[test]
    fn jpeg_session_and_unreadable_messages() {
        let host = Host::new(decoders());
        let reply = one_reply(&host.deliver(&request(b"jcap").finish()), b"jcap");
        let message = Message::parse(&reply).unwrap();
        assert_eq!(
            message.s32(names::ERROR).unwrap(),
            Some(status::NO_JPEG_HARDWARE)
        );
        assert_eq!(
            host.deliver(&request(b"dfrm").finish()),
            Answer::status(status::SESSION_NOT_FOUND)
        );
        assert_eq!(
            host.deliver(&[0; 48]),
            Answer::status(status::MALFORMED_MESSAGE)
        );
    }
}
