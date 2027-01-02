//! An encoder session (`+enc`): the messages of one guest encoder, on a thread of the session's
//! own ([`crate::paravirt::session`]), over the host's video arm ([`EncoderBackend`]).
//!
//! Each message is answered on the session's thread, in order: a reply (flag `REPLY_TO_GUEST`),
//! or for a message whose parameters do not read, nothing, and the guest's wait times out. A reply
//! that would come past that wait is not sent ([`crate::paravirt::session::asks`]).
//!
//! - **The properties** (`esup`, `ecop`, `eset`, `emul`) are [`properties`]'. A set the running
//!   encoder cannot take ([`BackendEncoder::reconfigure`]) is refused with the backend's status,
//!   and the properties stay as they were. Past the first frame, the host's arms take a set that
//!   would make a new sequence (a profile, an entropy coder, frame reordering) and leave it out,
//!   the stream going on as it was while the property reads as set, as an M3's encoder does
//!   (macOS 27.0.1, measured). Before its first frame, a set the open encoder takes that changes
//!   the format it takes its frames in (a profile of another depth or chroma) asks for the
//!   guest's source buffers in that format (`Epba`, as `esta` asks, below), and the set's reply
//!   is that request's status. An M3 Max's session gives `x422` buffers from its pool once
//!   `HEVC_Main42210_AutoLevel` is set (macOS 27.0.1, measured); asked at `esta` alone, an arm64
//!   guest's gave `420v` ones after that set (boot 79012). `eset` of `Paravirtualized`, a
//!   `,key` that is no string and an `emul` with nothing but `Paravirtualized` get no reply;
//!   `emul` sets each in turn and answers the first refusal.
//! - **`esta`** opens the backend's encoder at the source frames' size, `,vdi`. A side under 1
//!   is `kVTPVMalformedMessageErr`, a size past the encoder's
//!   [`status::ENCODER_SIZE_UNSUPPORTED`],
//!   each with no `Epba`. An odd side is taken: the stream is the frames' top left, each side
//!   rounded down to even ([`encoded_size`]), and a side of 1 is `kVTParameterErr`. The guest is
//!   asked for its source buffers before the encoder opens (`Epba`, which a guest of protocol 3
//!   or later answers within [`ATTRIBUTES_REPLY_WAIT`]): the format of the profile it writes
//!   ([`source_format`]), the frames' size, IOSurface backing, and rows and planes aligned to 64
//!   bytes. An encoder that takes long to open, as on a busy GPU, would keep the reply past the
//!   guest's wait, and the app's session would fail: the start is then answered `noErr` before it
//!   is open ([`asks::ANSWERED_SOON`]), and where it does not open, each frame is answered as
//!   with no encoder. A second `esta` first completes the frames the encoder before it holds.
//! - **`efrm`** encodes one frame: its one lent surface (with any other number there is no
//!   reply), its times and its frame properties (`EncoderForceKeyframe`). The frame waits until
//!   it is both encoded and emitted, then its surface goes (`rels`); a frame that does not
//!   encode goes at once, and so does a waiting frame's surface where a frame of its number
//!   comes. The reply carries the encode's status and info flags 0. With no encoder it answers
//!   `kVTInvalidSessionErr`.
//! - **A stream the guest plans itself**, as the sender of High Performance Screen Sharing does,
//!   is coded as each frame's properties say, on an encoder for each of its strips ([`strips`]),
//!   from its first frame on. The properties it needs for that are listed where the arm's
//!   encoder codes such a stream alone ([`Encoder::takes_plans`]). Its `efrm` is answered before
//!   the frame is coded, and one that then fails is emitted so: the guest readies its next frame
//!   meanwhile, and sends 45 a second for 26 where it waits (**measured**, a 3840x2160 display
//!   coded whole on a CIX P1).
//! - **An encoder may give a frame back after its `efrm` was answered**: from a later message's
//!   call, or by itself, where it rings the session ([`Ready`]), whose thread then takes what came
//!   out ([`BackendEncoder::come_out`]) between two messages. So the guest has each frame as it
//!   comes, whether or not it sends another.
//! - **Emission**: each sample the encoder gives goes to the guest in `Eemt` (waited for
//!   [`EMIT_REPLY_WAIT`]) with the frame's UUID, as a sample buffer of one sample: its data, the
//!   frame's own times and the decode time, its attachments, and the stream's format
//!   description on the first sample after it changes. A new configuration record first asks
//!   the guest to make the description (`Efds`, waited for [`FORMAT_REPLY_WAIT`]), which the
//!   samples carry as the guest made it. A sample buffer past the guest's
//!   [`HOST_MESSAGE_MAX`]-byte buffer goes in fragments: each but the last flagged
//!   `MORE_FRAGMENTS` with reply identifier 0, the last waited for. A sample buffer past
//!   [`ENCODED_FRAME_MAX`], more than the guest's kext keeps of one frame, is not sent: its
//!   frame goes with `kVTVideoEncoderMalfunctionErr` and no sample. A frame the encoder dropped
//!   goes with `kVTEncodeInfo_FrameDropped` and no sample, one that failed with its status and
//!   no sample.
//! - **`ecfr`** emits every frame the encoder holds, then each frame it took and gave nothing
//!   back for with `kVTVideoEncoderMalfunctionErr`, then answers. **`einv`** drops the encoder
//!   and lets go of every frame's surface. `esav`, `emif`, the multi-pass and the tile messages
//!   answer `kVTUnimplementedErr`.
//!
//! The backend's clock runs at [`TICKS_PER_SECOND`]: each frame's times are converted onto it,
//! and each sample's are the guest's own again, as the frame came or, for a decode time, as the
//! frame whose presentation time it is came.
//!
//! **Its counts.** A session counts what each of its frames came to ([`Counts`]), from its own
//! state and the backend's answers, and logs them in one line at `info` as it ends, where it
//! was sent a frame: totals, statuses and causes alone. Of the frames it took (`efrm`s carried
//! out): emitted with a sample, dropped by the encoder (`kVTEncodeInfo_FrameDropped`), failed by
//! the encoder, failed at the stream's format description (an `Efds` refused or unanswered),
//! too long for the guest ([`ENCODED_FRAME_MAX`]),
//! refused at their take (the `efrm` answered the backend's status), answered with no encoder,
//! lost in the encoder at an `ecfr`, replaced while waiting by a frame of their number, and held
//! by the encoder at the session's end; each failure with its statuses. It also counts its
//! emits the guest did not answer within [`EMIT_REPLY_WAIT`], an `esta` it refused, the
//! property sets its running encoder refused, its messages it could not read, and the time each
//! of the backend's encode calls took, which is a frame's whole encode only where the encoder
//! gives the frame back in it.

mod properties;
mod strips;
#[cfg(target_os = "macos")]
pub(crate) use properties::{auto_level_profile, colour_names, entropy_name, profile_level_name};

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use crate::codec::encode::{
    Coded, EncodedSample, EncoderSettings, FailedSample, InputFormat, Profile,
};
use crate::core::fourcc::FourCc;
use crate::core::runtime::Runtime;
use crate::paravirt::counts::{Statuses, Timing};
use crate::paravirt::host::Codec;
use crate::paravirt::message::{
    GuestUuid, MediaTime, Message, MessageFlags, MessageWriter, ValueType,
};
use crate::paravirt::plist::Value;
use crate::paravirt::sample_buffer::{
    MEDIA_TYPE_VIDEO, SampleBuffer, SampleTiming, SerializedFormatDescription, SerializedValue,
};
use crate::paravirt::session::asks::{self, Arrivals, Patience, Waits};
use crate::paravirt::session::{
    Begin, Handled, Job, LentSurface, Link, Ready, Session, SessionKind, Shared, Work, reply_to,
};
use crate::paravirt::status::{self, OsStatus};
use crate::paravirt::{ENCODER_PROPERTY_REFUSED, WireError, names};

use self::properties::{
    ASPECT_EXTENSION, HORIZONTAL_SPACING, PARAVIRTUALIZED, Properties, VERTICAL_SPACING,
};
use self::strips::{Planned, Strips};

/// How long an `Epba` waits for the guest's answer.
pub const ATTRIBUTES_REPLY_WAIT: Duration = Duration::from_millis(1100);
/// How long an `Efds` waits for the guest's format description.
pub const FORMAT_REPLY_WAIT: Duration = Duration::from_millis(1100);
/// How long an `Eemt` waits for the guest's answer.
pub const EMIT_REPLY_WAIT: Duration = Duration::from_secs(10);

/// The longest message the guest's VideoToolbox takes from its host: the 16 KiB it reads each
/// one into.
pub const HOST_MESSAGE_MAX: usize = 16 << 10;

/// The longest serialized sample buffer sent to a guest, in fragments: what its kext keeps for a
/// client that has read none of them yet (`kRgfxVtPendingMax`, guest/kext/src/RgfxVtRoutes.hpp),
/// past which it drops them. 64 MiB is more than a 7680x4320 4:2:0 picture's samples at 10 bits,
/// uncompressed: 62.2 MB.
pub const ENCODED_FRAME_MAX: usize = 64 << 20;

/// Ticks a second of the times a backend is given: ours, the 90 kHz clock of MPEG streams.
pub const TICKS_PER_SECOND: u32 = 90_000;

/// The first guest protocol that answers `Epba`.
const EPBA_REPLY_PROTOCOL: u32 = 3;

/// The alignment of the rows and planes of the source buffers `Epba` asks for.
const SOURCE_ALIGNMENT: i64 = 64;

/// `kVTEncodeFrameOptionKey_ForceKeyFrame`'s value.
const FORCE_KEY_FRAME: &str = "EncoderForceKeyframe";

/// `kVTEncodeInfo_FrameDropped`.
const INFO_FRAME_DROPPED: u32 = 1 << 1;

/// The presentation times the session remembers, to give a sample's decode time back as the
/// guest's own: ours, past the frames any encoder holds back.
const TIMES_KEPT: usize = 64;

/// An encoder the host's video arm runs, as the encoder list names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoder {
    /// Its codec.
    pub codec: Codec,
    /// The profiles it writes, of that codec.
    pub profiles: Vec<Profile>,
    /// The widest source frame it takes.
    pub max_width: u32,
    /// The tallest source frame it takes.
    pub max_height: u32,
    /// Whether it codes an HEVC stream the guest plans itself ([`strips`]): at a constant QP,
    /// which may change at each picture, and with each predicted from the last alone.
    pub takes_plans: bool,
}

/// What an encoder is opened and reconfigured with.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderConfig {
    /// The settings the session's properties make, at the stream's size, on a clock of
    /// [`TICKS_PER_SECOND`].
    pub settings: EncoderSettings,
    /// `Quality`, 0 to 1, where the guest set it, for the backend to map onto its driver's
    /// quality levels.
    pub quality: Option<f32>,
}

/// One source frame, in display order, as a backend takes it with its surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceFrame {
    /// The frame's tag, which its sample gives back.
    pub id: u64,
    /// Its presentation time, in ticks of [`TICKS_PER_SECOND`], later than the last frame's.
    pub pts: i64,
    /// Its duration in ticks, 0 where unknown.
    pub duration: i64,
    /// Whether the frame must be a key frame.
    pub force_key_frame: bool,
}

/// The host's video arm, as the encoder sessions take it.
pub trait EncoderBackend: Send + Sync {
    /// An encoder of `config`, on the session's thread at its `esta`, or the status the guest
    /// sees.
    fn open(&self, config: &EncoderConfig) -> Result<Box<dyn BackendEncoder>, OsStatus>;

    /// Whether the arm encodes nothing any more, for the rest of the run: a session is then
    /// refused at its `+enc`, as on a host with no encoder.
    fn is_gone(&self) -> bool {
        false
    }
}

/// One open encoder, called on its session's thread, one call at a time.
pub trait BackendEncoder: Send {
    /// Encodes `frame` from `source`, a surface of the stream's size or larger, whose top left
    /// is the picture, and returns the samples that came out, in decode order, or the status the
    /// guest sees for a frame that does not encode.
    fn encode(
        &mut self,
        source: &dyn LentSurface,
        frame: &SourceFrame,
    ) -> Result<Vec<Coded<OsStatus>>, OsStatus>;
    /// What to ring where frames come out after the call that took them returned, for the session
    /// to take them ([`Self::come_out`]): told once, before the first frame. An encoder that gives
    /// frames back in its calls alone rings nothing.
    fn rings(&mut self, _ready: Ready) {}
    /// What came out since the last call, in decode order, waiting for nothing.
    fn come_out(&mut self) -> Vec<Coded<OsStatus>> {
        Vec::new()
    }
    /// Encodes every frame it holds and returns their samples.
    fn flush(&mut self) -> Result<Vec<Coded<OsStatus>>, OsStatus>;
    /// Codes the frames from the next one on at `qp`: asked of an encoder that takes the guest's
    /// plans alone ([`Encoder::takes_plans`]).
    fn set_qp(&mut self, qp: u8) -> Result<(), OsStatus>;
    /// Takes `config` from the next frame on, or the status a property set that asked for it is
    /// refused with.
    fn reconfigure(&mut self, config: &EncoderConfig) -> Result<(), OsStatus>;
}

/// The size a stream of `width` by `height` source frames is encoded at: each side rounded down
/// to even, the frames' last column or row left out, as Apple's hardware encoder does (measured
/// on macOS 27, 2026-10-24: 641x361 frames made a 640x360 stream of their top left). A 4:2:0
/// stream crops in pairs of luma samples.
pub fn encoded_size(width: u32, height: u32) -> (u32, u32) {
    (width & !1, height & !1)
}

/// The CoreVideo format that an encoder taking `format` asks its source frames in, to which the
/// guest's session converts any other: video range, as an M3 Max's encoder asks (macOS 27.0.1,
/// measured), but for 4:4:4. High Performance Screen Sharing's frames are 4:4:4 in full range,
/// which an M2 Max's encoder codes as they are, though it asks for `444v` and `x444` (macOS 27.4,
/// measured): asked for in video range here, each would be converted on the guest's GPU first.
/// The stream's VUI says the range asked for.
pub(crate) fn source_format(format: InputFormat) -> FourCc {
    FourCc(u32::from_be_bytes(match format {
        InputFormat::Nv12 => *b"420v",
        InputFormat::P010 => *b"x420",
        InputFormat::P210 => *b"x422",
        InputFormat::Nv24 => *b"444f",
        InputFormat::P410 => *b"xf44",
    }))
}

/// How long an encoder session's messages wait for their replies.
struct EncoderArrivals(Patience);

impl Arrivals for EncoderArrivals {
    fn waits(&self, message: &Message<'_>) -> Waits {
        match &message.header().message_type.to_be_bytes() {
            // A frame's, a tile's, and the ends of either's.
            b"efrm" | b"emif" | b"ecfr" | b"etil" | b"ecti" => self.0.coded(),
            // A start that only waits for the encoder to open: one it refuses for what it asks is
            // answered at once.
            b"esta" => {
                let mut reply = reply_to(&message.header());
                reply.s32(names::ERROR, status::NO_ERROR);
                Waits {
                    within: asks::REPLY_WITHIN,
                    soon: Some(reply.finish()),
                }
            }
            _ => Waits::MOST,
        }
    }

    fn patience(&self) -> Patience {
        self.0
    }
}

/// Starts an encoder session for `uuid` on `encoder`, its thread on `runtime`, encoding on
/// `backend`; `guest_version` is the guest's protocol, from its `+enc`.
pub(crate) fn start(
    uuid: GuestUuid,
    encoder: Encoder,
    guest_version: u32,
    backend: Arc<dyn EncoderBackend>,
    runtime: Arc<dyn Runtime>,
    link: Option<Arc<dyn Link>>,
) -> std::io::Result<Session> {
    let thread_runtime = Arc::clone(&runtime);
    let kind = SessionKind::Encoder;
    Session::start(
        uuid,
        kind,
        Begin::default(),
        &runtime,
        Arc::new(EncoderArrivals(Patience::of(Some(guest_version)))),
        link,
        move |shared, jobs| {
            Worker {
                shared,
                runtime: thread_runtime,
                backend,
                properties: Properties::new(
                    encoder.codec,
                    encoder.profiles.clone(),
                    encoder.takes_plans,
                ),
                encoder,
                guest_version,
                running: None,
                dimensions: None,
                asked: None,
                pending: BTreeMap::new(),
                times: VecDeque::new(),
                last_pts: None,
                format: None,
                counts: Counts::default(),
            }
            .run(&jobs);
        },
    )
}

/// A frame the guest handed the host, until it has been both encoded and emitted.
struct Pending {
    uuid: Option<GuestUuid>,
    surface: Arc<dyn LentSurface>,
    pts: MediaTime,
    duration: MediaTime,
    submitted: bool,
    emitted: bool,
}

/// What encodes a session's frames.
enum Running {
    /// The encoder that `esta` opened.
    Encoder(Box<dyn BackendEncoder>),
    /// The encoders of a stream the guest plans, in that one's place from the first frame on.
    Strips(Box<Strips>),
}

impl Running {
    /// The encoder that `esta` opened. A stream the guest plans has no use for a change of the
    /// settings, and gives its frames otherwise ([`Worker::emit_strips`]).
    fn encoder(&mut self) -> Option<&mut Box<dyn BackendEncoder>> {
        match self {
            Self::Encoder(encoder) => Some(encoder),
            Self::Strips(_) => None,
        }
    }
}

/// The format description the samples carry, and the configuration record it was made of.
struct StreamFormat {
    record: Arc<[u8]>,
    description: SerializedFormatDescription,
    /// Whether a sample carried it yet.
    written: bool,
}

/// The session's thread and what only it touches.
struct Worker {
    shared: Arc<Shared>,
    runtime: Arc<dyn Runtime>,
    backend: Arc<dyn EncoderBackend>,
    encoder: Encoder,
    guest_version: u32,
    properties: Properties,
    running: Option<Running>,
    /// `esta`'s size: the source frames'.
    dimensions: Option<(u32, u32)>,
    /// The format the guest's source buffers were last asked in (`Epba`), while the open encoder
    /// has taken no frame; `None` from its first frame on (the module doc).
    asked: Option<InputFormat>,
    /// The frames waiting to be both encoded and emitted, by the guest's frame number, each
    /// holding the surface it lent.
    pending: BTreeMap<i64, Pending>,
    /// The last [`TIMES_KEPT`] frames' presentation times, in ticks and as the guest gave them.
    times: VecDeque<(i64, MediaTime)>,
    /// The last frame's presentation time in ticks.
    last_pts: Option<i64>,
    format: Option<StreamFormat>,
    /// What its frames came to, logged at its end.
    counts: Counts,
}

/// What a session's frames came to (the module doc, "Its counts").
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Counts {
    /// `efrm`s carried out.
    frames: u64,
    /// Frames emitted with a sample.
    sampled: u64,
    /// Frames emitted dropped by the encoder, with no sample.
    dropped: u64,
    /// Frames emitted with the encoder's failure, by status.
    failed: Statuses,
    /// Frames emitted with the status of the stream's format description, by status.
    format_failed: Statuses,
    /// Frames emitted with an error, their sample past [`ENCODED_FRAME_MAX`].
    too_long: u64,
    /// Frames whose `efrm` was answered the backend's status, not taken, by status.
    refused: Statuses,
    /// Frames answered `kVTInvalidSessionErr`, with no encoder.
    no_encoder: u64,
    /// Frames the encoder took and gave nothing back for at an `ecfr`.
    lost: u64,
    /// Frames waiting that a frame of their number replaced.
    replaced: u64,
    /// Frames the encoder took and still held as the session ended, never emitted.
    held_at_end: u64,
    /// `Eemt`s the guest did not answer within [`EMIT_REPLY_WAIT`].
    unanswered: u64,
    /// The status its `esta` was refused with, where it was.
    start_refused: Option<OsStatus>,
    /// Property sets the running encoder refused, by status.
    properties_refused: Statuses,
    /// Messages it could not read ([`crate::paravirt::MESSAGE_UNREAD`]).
    unread: u64,
    /// The backend's encodes.
    encodes: Timing,
}

impl Counts {
    /// The session's end line, of a session of `codec`, where it was sent a frame.
    fn line(&self, codec: Codec) -> Option<String> {
        if self.frames == 0 {
            return None;
        }
        let start = match self.start_refused {
            Some(status) => format!("; its start refused ({status})"),
            None => String::new(),
        };
        let properties = match self.properties_refused.total() {
            0 => String::new(),
            _ => format!(
                "; {}",
                self.properties_refused.clause("property sets refused")
            ),
        };
        let unread = match self.unread {
            0 => String::new(),
            n => format!("; {n} messages it could not read"),
        };
        let too_long = match self.too_long {
            0 => String::new(),
            n => format!("; {n} too long for the guest"),
        };
        Some(format!(
            "hardware video: a VideoToolbox encoder session of {} ended after {} frames: {} \
             emitted with a sample; {} dropped by the encoder; {}; {}; {}; {} answered with no \
             encoder; {} lost in the encoder; {} replaced while waiting; {} held by the encoder \
             at the end; {} emits the guest did not answer{too_long}{start}{properties}{unread}{}",
            codec.name(),
            self.frames,
            self.sampled,
            self.dropped,
            self.failed.clause("failed by the encoder"),
            self.format_failed
                .clause("failed at the stream's format description"),
            self.refused.clause("refused at their take"),
            self.no_encoder,
            self.lost,
            self.replaced,
            self.held_at_end,
            self.unanswered,
            self.encodes.says("encoder"),
        ))
    }
}

impl Worker {
    fn run(mut self, jobs: &Receiver<Job>) {
        let shared = Arc::clone(&self.shared);
        let work = Work {
            handle: Self::handle,
            ready: Self::emit_what_came_out,
            // The encoder's state is the hardware's, and no save writes it.
            save: |_, _| None,
        };
        self.counts.unread = shared.serve(&mut self, jobs, VecDeque::new(), &work);
        let held = (self.pending.values())
            .filter(|pending| pending.submitted && !pending.emitted)
            .count();
        self.counts.held_at_end = u64::try_from(held).unwrap_or(u64::MAX);
        // The encoder goes first, as at `einv`: it may read a frame it holds until then.
        self.running = None;
        self.let_go_of_pending();
        if let Some(line) = self.counts.line(self.encoder.codec) {
            log::info!("{line}");
            #[cfg(test)]
            self.shared.said_at_end(line);
        }
    }

    /// Emits what the encoder rang for; past the session's close, nothing.
    fn emit_what_came_out(&mut self) {
        if self.shared.closed() {
            return;
        }
        let came = (self.running.as_mut().and_then(Running::encoder))
            .map_or_else(Vec::new, |encoder| encoder.come_out());
        for coded in came {
            self.emit(coded);
        }
        self.emit_strips(Strips::came_out);
    }

    /// Emits the strips' frames under way in turn, while `now` says so of them, waiting for each.
    fn emit_strips(&mut self, now: impl Fn(&Strips) -> bool) {
        while let Some(Running::Strips(strips)) = &mut self.running
            && now(strips)
            && let Some((coded, took)) = strips.next_out()
        {
            self.counts.encodes.note(took);
            self.emit(coded);
        }
    }

    fn handle(&mut self, bytes: &[u8], surfaces: &mut Vec<Arc<dyn LentSurface>>) -> Handled {
        let message = Message::parse(bytes)?;
        let kind = message.header().message_type;
        match &kind.to_be_bytes() {
            b"esup" => (self.shared).reply_supported(&message, &self.properties.supported()),
            b"ecop" => self.copy_property(&message),
            b"eset" => self.set_property(&message),
            b"emul" => self.set_properties(&message),
            b"esta" => self.start_session(&message),
            b"epfr" => self.shared.reply_status(&message, status::NO_ERROR),
            b"efrm" => self.encode_frame(&message, surfaces),
            b"ecfr" => {
                message.time(names::PRESENTATION_TIME)?;
                let status = self.complete_held_frames();
                self.shared.reply_status(&message, status)
            }
            b"einv" => {
                self.running = None;
                self.let_go_of_pending();
                self.shared.reply_status(&message, status::NO_ERROR)
            }
            b"emif" => {
                self.shared
                    .reply_frame(message.header(), status::UNIMPLEMENTED);
                Ok(())
            }
            b"eeps" => {
                let mut reply = reply_to(&message.header());
                reply.s32(names::FRAME_PROPERTIES, 0);
                reply.s32(names::ERROR, status::UNIMPLEMENTED);
                self.shared.reply(reply);
                Ok(())
            }
            b"esav" | b"ebps" | b"ests" | b"epti" | b"etil" | b"ecti" => {
                self.shared.reply_status(&message, status::UNIMPLEMENTED)
            }
            _ => {
                log::warn!("hardware video: an unknown encoder message {kind}");
                self.shared.reply_status(&message, status::UNIMPLEMENTED)
            }
        }
    }

    /// `ecop`: a property's value.
    fn copy_property(&self, message: &Message<'_>) -> Handled {
        let key = message.property_key()?;
        let (status, value) = self.properties.copy(&key);
        self.shared.reply_property(message, status, value.as_ref())
    }

    /// `eset`: sets a property.
    fn set_property(&mut self, message: &Message<'_>) -> Handled {
        let key = message.property_key()?;
        if key == PARAVIRTUALIZED {
            return Err(WireError::Malformed("a property the guest keeps"));
        }
        let value = message.property_list(names::PROPERTY_VALUE)?;
        let status = self.set(&key, value);
        self.shared.reply_status(message, status)
    }

    /// `emul`: sets each property in turn.
    fn set_properties(&mut self, message: &Message<'_>) -> Handled {
        let properties = match message.property_list(names::PROPERTIES)? {
            Some(Value::Dictionary(entries)) => entries,
            Some(_) => return Err(WireError::Malformed("properties that are no dictionary")),
            None => Vec::new(),
        };
        let properties: Vec<(String, Value)> = (properties.into_iter())
            .filter(|(key, _)| key != PARAVIRTUALIZED)
            .collect();
        if properties.is_empty() {
            return Err(WireError::Malformed("no properties for the encoder"));
        }
        let mut status = status::NO_ERROR;
        for (key, value) in properties {
            let set = self.set(&key, Some(value));
            if status == status::NO_ERROR {
                status = set;
            }
        }
        self.shared.reply_status(message, status)
    }

    /// Sets one property, and hands a running encoder the configuration it makes.
    fn set(&mut self, key: &str, value: Option<Value>) -> OsStatus {
        let earlier = self.properties.snapshot();
        let status = self.properties.set(key, value);
        if status != status::NO_ERROR {
            return status;
        }
        let running = self.running.as_mut().and_then(Running::encoder);
        let (Some(encoder), Some((width, height))) = (running, self.dimensions) else {
            return status::NO_ERROR;
        };
        let (source_width, source_height) = (width, height);
        let (width, height) = encoded_size(width, height);
        let config = self.properties.config(width, height);
        let refused = match &config {
            Some(config) => encoder.reconfigure(config).err(),
            None => Some(status::PROPERTY_NOT_SUPPORTED),
        };
        if let Some(status) = refused {
            self.counts.properties_refused.note(status);
            self.shared.count_on_link(ENCODER_PROPERTY_REFUSED);
            log::warn!(
                kind:% = key;
                "hardware video: the encoder cannot take {key} now ({status}) \
                 ({ENCODER_PROPERTY_REFUSED}; the rest are counted)"
            );
            self.properties.restore(earlier);
            return status;
        }
        // Before the encoder's first frame, a set that changes the format it takes its frames in
        // asks for the guest's source buffers in that one (the module doc).
        let format = config.map(|config| config.settings.input_format());
        match (self.asked, format) {
            (Some(asked), Some(format)) if asked != format => {
                self.asked = Some(format);
                self.send_source_attributes(format, source_width, source_height)
            }
            _ => status::NO_ERROR,
        }
    }

    /// `esta`: opens the encoder (the module doc).
    fn start_session(&mut self, message: &Message<'_>) -> Handled {
        let (width, height) =
            (message.i32_pair(names::DIMENSIONS, ValueType::Dimensions)?).unwrap_or((0, 0));
        let (Ok(width @ 1..), Ok(height @ 1..)) = (u32::try_from(width), u32::try_from(height))
        else {
            return self.shared.reply_status(message, status::MALFORMED_MESSAGE);
        };
        let status = if width > self.encoder.max_width || height > self.encoder.max_height {
            status::ENCODER_SIZE_UNSUPPORTED
        } else {
            match encoded_size(width, height) {
                (0, _) | (_, 0) => status::PARAMETER,
                (w, h) => match self.properties.config(w, h) {
                    Some(config) => self.open(&config, width, height),
                    None => status::PARAMETER,
                },
            }
        };
        if status != status::NO_ERROR {
            self.counts.start_refused = Some(status);
        }
        self.shared.reply_status(message, status)
    }

    /// Opens an encoder of `config` for `width` by `height` frames, completing the frames the
    /// one before it holds. It asks for the source buffers first, so that the guest knows of them
    /// where its start is answered before the encoder is open.
    fn open(&mut self, config: &EncoderConfig, width: u32, height: u32) -> OsStatus {
        if self.running.is_some() {
            let completed = self.complete_held_frames();
            if completed != status::NO_ERROR {
                log::warn!(
                    "hardware video: the encoder before this start completed with {completed}"
                );
            }
        }
        self.running = None;
        let format = config.settings.input_format();
        let taken = self.send_source_attributes(format, width, height);
        if taken != status::NO_ERROR {
            return taken;
        }
        match self.backend.open(config) {
            Ok(mut encoder) => {
                encoder.rings(self.shared.ready());
                self.running = Some(Running::Encoder(encoder));
                self.dimensions = Some((width, height));
                self.format = None;
                self.asked = Some(format);
                status::NO_ERROR
            }
            Err(status) => status,
        }
    }

    /// `Epba`: the attributes the guest's source buffers are to have.
    fn send_source_attributes(&self, format: InputFormat, width: u32, height: u32) -> OsStatus {
        let formats = vec![Value::Integer(source_format(format).0.into())];
        let attributes = Value::dictionary([
            ("PixelFormatType", Value::Array(formats)),
            ("Width", Value::Integer(i64::from(width))),
            ("Height", Value::Integer(i64::from(height))),
            ("IOSurfaceProperties", Value::Dictionary(Vec::new())),
            ("BytesPerRowAlignment", Value::Integer(SOURCE_ALIGNMENT)),
            ("PlaneAlignment", Value::Integer(SOURCE_ALIGNMENT)),
        ]);
        let fill = |message: &mut MessageWriter| {
            message.property_list(names::PIXEL_BUFFER_ATTRIBUTES, Some(&attributes));
        };
        if self.guest_version < EPBA_REPLY_PROTOCOL {
            let mut message = MessageWriter::new(
                names::SET_SOURCE_PIXEL_BUFFER_ATTRIBUTES,
                MessageFlags::NONE,
                Some(self.shared.uuid),
                0,
            );
            fill(&mut message);
            self.shared.post(&message.finish());
            return status::NO_ERROR;
        }
        let (id, message) = self
            .shared
            .request_message(names::SET_SOURCE_PIXEL_BUFFER_ATTRIBUTES, fill);
        let reply = (self.shared).request(
            &*self.runtime,
            id,
            &[],
            &message.finish(),
            ATTRIBUTES_REPLY_WAIT,
        );
        match reply {
            Ok(reply) => {
                self.shared.let_go(&reply.surfaces);
                reply_error(&reply.bytes)
            }
            Err(status) => status,
        }
    }

    /// `efrm`: one source frame (the module doc).
    fn encode_frame(
        &mut self,
        message: &Message<'_>,
        surfaces: &mut Vec<Arc<dyn LentSurface>>,
    ) -> Handled {
        let frame = message.s64(names::FRAME)?.unwrap_or(0);
        let pts = message
            .time(names::PRESENTATION_TIME)?
            .unwrap_or(MediaTime::INVALID);
        let duration = message.time(names::DURATION)?.unwrap_or(MediaTime::INVALID);
        (self.shared).trace(
            "vtefrm",
            &[
                frame.cast_unsigned(),
                pts.value.cast_unsigned(),
                u64::from(pts.timescale.cast_unsigned()),
            ],
        );
        let frame_properties = message.property_list(names::FRAME_PROPERTIES)?;
        let uuid = message.uuid(names::PIXEL_BUFFER_UUID)?;
        message.property_list_bytes(names::PIXEL_BUFFER_ATTACHMENTS)?;
        let [_] = surfaces.as_slice() else {
            return Err(WireError::Malformed("a frame without its one surface"));
        };
        let Some(surface) = surfaces.pop() else {
            return Err(WireError::Malformed("a frame without its one surface"));
        };
        let force_key_frame = (frame_properties.as_ref())
            .and_then(|properties| properties.get(FORCE_KEY_FRAME))
            .and_then(Value::as_boolean)
            .unwrap_or(false);
        self.counts.frames += 1;
        if self.running.is_none() {
            self.counts.no_encoder += 1;
            self.shared.let_go(&[surface]);
            self.shared
                .reply_frame(message.header(), status::INVALID_SESSION);
            return Ok(());
        }
        // Each frame later than the last on the backend's clock, as its encoder takes them.
        let ticks = to_ticks(pts).unwrap_or(0);
        let ticks = match self.last_pts {
            Some(last) if ticks <= last => last.saturating_add(1),
            _ => ticks,
        };
        self.last_pts = Some(ticks);
        if self.times.len() == TIMES_KEPT {
            self.times.pop_front();
        }
        self.times.push_back((ticks, pts));
        let source = SourceFrame {
            id: frame.cast_unsigned(),
            pts: ticks,
            duration: to_ticks(duration).unwrap_or(0).max(0),
            force_key_frame,
        };
        // From its first frame on, the stream keeps its format (the module doc).
        self.asked = None;
        let planned = self.plan(frame_properties.as_ref());
        // Answered before it is coded, a frame the guest plans has it ready the next one meanwhile.
        let answered = planned.is_some();
        if answered {
            self.shared.reply_frame(message.header(), status::NO_ERROR);
        }
        if let Some(planned) = &planned {
            self.emit_strips(|strips| strips.waits(planned));
        }
        let encoded = match (self.running.as_mut(), planned) {
            (Some(Running::Encoder(encoder)), _) => {
                let began = self.runtime.now();
                let encoded = encoder.encode(&*surface, &source);
                self.counts.encodes.note(self.runtime.elapsed_since(began));
                encoded
            }
            (Some(Running::Strips(strips)), Some(planned)) => {
                let taken = strips.encode(Arc::clone(&surface), &source, pts, planned);
                let refused = taken.err().map(|error| {
                    Err(FailedSample {
                        id: source.id,
                        error: Some(error),
                    })
                });
                Ok(refused.into_iter().collect())
            }
            (Some(Running::Strips(_)), None) => Err(status::PARAMETER),
            (None, _) => Err(status::INVALID_SESSION),
        };
        let replaced = self.pending.insert(
            frame,
            Pending {
                uuid,
                surface,
                pts,
                duration,
                submitted: false,
                emitted: false,
            },
        );
        // A frame of a waiting frame's number takes its place: the one waiting gives back its
        // surface, which nothing else would.
        if let Some(replaced) = replaced {
            self.counts.replaced += 1;
            self.shared.let_go(&[replaced.surface]);
        }
        let status = match encoded {
            Ok(coded) => {
                for coded in coded {
                    self.emit(coded);
                }
                status::NO_ERROR
            }
            Err(status) => {
                self.counts.refused.note(status);
                status
            }
        };
        if !answered {
            self.shared.reply_frame(message.header(), status);
        }
        self.frame_submitted(frame, status != status::NO_ERROR);
        Ok(())
    }

    /// The plan `frame`, a frame's properties, gives it, where the guest plans the stream: the
    /// encoders of its strips then take the place of the one that `esta` opened.
    fn plan(&mut self, frame: Option<&Value>) -> Option<Planned> {
        let planned = self.properties.planned(frame?)?;
        if let Some(Running::Encoder(_)) = &self.running {
            let (width, height) = self.dimensions?;
            let (width, height) = encoded_size(width, height);
            let config = self.properties.config(width, height)?;
            let strips = Strips::new(
                Arc::clone(&self.backend),
                config,
                Arc::clone(&self.runtime),
                self.shared.ready(),
            );
            self.running = Some(Running::Strips(Box::new(strips)));
        }
        Some(planned)
    }

    /// The encode of `frame` returned: the frame goes where it was emitted too, or at once
    /// where the encode `failed`.
    fn frame_submitted(&mut self, frame: i64, failed: bool) {
        if let Some(pending) = self.pending.get_mut(&frame) {
            pending.submitted = true;
            if (pending.emitted || failed)
                && let Some(done) = self.pending.remove(&frame)
            {
                self.shared.let_go(&[done.surface]);
            }
        }
    }

    /// `frame` is being emitted: its pending entry, marked, and taken where its encode
    /// returned, for the caller to let go of once the emission is answered.
    fn frame_emitted(&mut self, frame: i64) -> (Option<GuestUuid>, Option<Pending>) {
        let Some(pending) = self.pending.get_mut(&frame) else {
            return (None, None);
        };
        pending.emitted = true;
        let uuid = pending.uuid;
        let taken = if pending.submitted {
            self.pending.remove(&frame)
        } else {
            None
        };
        (uuid, taken)
    }

    /// Lets go of every pending frame's surface, in one `rels`.
    fn let_go_of_pending(&mut self) {
        let surfaces: Vec<_> = (std::mem::take(&mut self.pending).into_values())
            .map(|pending| pending.surface)
            .collect();
        self.shared.let_go(&surfaces);
    }

    /// Emits every frame the encoder holds, then each one it took and gave nothing back for
    /// (the module doc); the flush's status.
    fn complete_held_frames(&mut self) -> OsStatus {
        self.emit_strips(|_| true);
        let running = self.running.as_mut().and_then(Running::encoder);
        let flushed = running.map(|encoder| encoder.flush());
        let status = match flushed {
            None => status::NO_ERROR,
            Some(Ok(coded)) => {
                for coded in coded {
                    self.emit(coded);
                }
                status::NO_ERROR
            }
            Some(Err(status)) => status,
        };
        let lost: Vec<i64> = (self.pending.iter())
            .filter(|(_, pending)| pending.submitted && !pending.emitted)
            .map(|(&frame, _)| frame)
            .collect();
        let mut surfaces = Vec::with_capacity(lost.len());
        for frame in lost {
            self.counts.lost += 1;
            log::warn!("hardware video: frame {frame} was lost in the encoder");
            let (uuid, taken) = self.frame_emitted(frame);
            self.emit_encoded_frame(frame, status::VIDEO_ENCODER_MALFUNCTION, 0, uuid, None);
            surfaces.extend(taken.map(|pending| pending.surface));
        }
        self.shared.let_go(&surfaces);
        status
    }

    /// Emits one of the encoder's results (the module doc).
    fn emit(&mut self, coded: Coded<OsStatus>) {
        let sample = match coded {
            Ok(sample) if !sample.data.is_empty() => sample,
            Ok(sample) => {
                self.counts.dropped += 1;
                return self.emit_unsampled(sample.id, status::NO_ERROR, INFO_FRAME_DROPPED);
            }
            Err(FailedSample { id, error }) => {
                let status = error.unwrap_or(status::VIDEO_ENCODER_MALFUNCTION);
                self.counts.failed.note(status);
                return self.emit_unsampled(id, status, 0);
            }
        };
        let frame = sample.id.cast_signed();
        let serialization = self.sample_buffer(&sample).map(|buffer| buffer.serialize());
        let (uuid, taken) = self.frame_emitted(frame);
        match serialization {
            Ok(bytes) if bytes.len() > ENCODED_FRAME_MAX => {
                self.counts.too_long += 1;
                log::warn!(
                    "hardware video: frame {frame}'s sample, {} bytes, is past the \
                     {ENCODED_FRAME_MAX} the guest keeps: emitted with an error",
                    bytes.len()
                );
                // The stream's description goes with the next sample, where this one had it.
                if let Some(format) = &mut self.format {
                    format.written = false;
                }
                let status = status::VIDEO_ENCODER_MALFUNCTION;
                self.emit_encoded_frame(frame, status, 0, uuid, None);
            }
            Ok(bytes) => {
                self.counts.sampled += 1;
                self.emit_encoded_frame(frame, status::NO_ERROR, 0, uuid, Some(&bytes));
            }
            Err(status) => {
                self.counts.format_failed.note(status);
                self.emit_encoded_frame(frame, status, 0, uuid, None);
            }
        }
        self.shared.let_go(
            &taken
                .map(|pending| pending.surface)
                .into_iter()
                .collect::<Vec<_>>(),
        );
    }

    /// Emits frame `id` with `status`, `info` and no sample.
    fn emit_unsampled(&mut self, id: u64, status: OsStatus, info: u32) {
        let frame = id.cast_signed();
        let (uuid, taken) = self.frame_emitted(frame);
        self.emit_encoded_frame(frame, status, info, uuid, None);
        self.shared.let_go(
            &taken
                .map(|pending| pending.surface)
                .into_iter()
                .collect::<Vec<_>>(),
        );
    }

    /// `sample` as a sample buffer of one sample, in the guest's times, with the stream's format
    /// description where it is new; the status where the stream has none. Its attachments are
    /// those a Mac's hardware encoder writes, for H.264 and HEVC, reordering frames or not:
    /// `NotSync` where it is, `DependsOnOthers` always, `IsDependedOnByOthers` only as false, and
    /// no `EarlierDisplayTimesAllowed` (**measured**, an M3 Max, 2026-12-23, job 112839).
    fn sample_buffer(&mut self, sample: &EncodedSample) -> Result<SampleBuffer, OsStatus> {
        if let Some(record) = &sample.configuration
            && self
                .format
                .as_ref()
                .is_none_or(|format| format.record != *record)
        {
            let description = self.create_video_format_description(record)?;
            self.format = Some(StreamFormat {
                record: Arc::clone(record),
                description,
                written: false,
            });
        }
        let format = self
            .format
            .as_mut()
            .ok_or(status::VIDEO_ENCODER_MALFUNCTION)?;
        let description = (!format.written).then(|| format.description.clone());
        format.written = true;
        let (pts, duration) = match self.pending.get(&sample.id.cast_signed()) {
            Some(pending) => (pending.pts, pending.duration),
            None => (MediaTime::INVALID, MediaTime::INVALID),
        };
        let decode = (self.times.iter())
            .find(|(ticks, _)| *ticks == sample.dts)
            .map_or_else(|| from_ticks(sample.dts, pts.timescale), |(_, time)| *time);
        let flag = |value| SerializedValue::PropertyList(Value::Boolean(value));
        let mut attachments = Vec::with_capacity(4);
        if !sample.is_sync {
            attachments.push(("NotSync".to_owned(), flag(true)));
        }
        attachments.push(("DependsOnOthers".to_owned(), flag(sample.depends_on_others)));
        if !sample.is_depended_on {
            attachments.push(("IsDependedOnByOthers".to_owned(), flag(false)));
        }
        if let Some(Running::Strips(strips)) = &self.running {
            attachments.extend([strips.dpb(), strips.satd()]);
        }
        let data = [&sample.data, self.properties.trailing_bytes()].concat();
        Ok(SampleBuffer {
            sample_count: 1,
            timings: vec![SampleTiming {
                duration,
                presentation: pts,
                decode,
            }],
            sizes: vec![u32::try_from(data.len()).unwrap_or(u32::MAX)],
            data: Some(data),
            output_presentation_time: Some(pts),
            format_description: description,
            propagated_attachments: None,
            other_attachments: None,
            sample_attachments: Some(vec![SerializedValue::Dictionary(attachments)]),
        })
    }

    /// `Efds`: asks the guest to make the stream's format description of configuration record
    /// `record`, and reads it into the description the samples carry.
    fn create_video_format_description(
        &self,
        record: &[u8],
    ) -> Result<SerializedFormatDescription, OsStatus> {
        let (width, height) = (self.dimensions)
            .map(|(w, h)| encoded_size(w, h))
            .ok_or(status::INVALID_SESSION)?;
        let codec = self.encoder.codec;
        let atom = configuration_atom(codec);
        let mut extensions = vec![
            ("FormatName".to_owned(), Value::string(codec_name(codec))),
            (
                "SampleDescriptionExtensionAtoms".to_owned(),
                Value::dictionary([(atom, Value::Data(record.to_vec()))]),
            ),
        ];
        for (key, value) in self.properties.description_extensions() {
            extensions.push((key.to_owned(), value));
        }
        let extensions = Value::Dictionary(extensions);
        let (id, message) =
            self.shared
                .request_message(names::CREATE_VIDEO_FORMAT_DESCRIPTION, |m| {
                    m.s32(names::CODEC, codec.fourcc().0.cast_signed());
                    m.s32(names::WIDTH, i32::try_from(width).unwrap_or(i32::MAX));
                    m.s32(names::HEIGHT, i32::try_from(height).unwrap_or(i32::MAX));
                    m.property_list(names::EXTENSIONS, Some(&extensions));
                });
        let reply = (self.shared).request(
            &*self.runtime,
            id,
            &[],
            &message.finish(),
            FORMAT_REPLY_WAIT,
        )?;
        self.shared.let_go(&reply.surfaces);
        let read = |error: WireError| error.status();
        let message = Message::parse(&reply.bytes).map_err(read)?;
        let status = message.s32(names::ERROR).map_err(read)?.unwrap_or(0);
        if status != status::NO_ERROR {
            return Err(status);
        }
        let image = (message.image_description(names::CREATED_FORMAT_DESCRIPTION))
            .map_err(read)?
            .ok_or(status::VIDEO_ENCODER_MALFUNCTION)?;
        Ok(serialized_description(
            codec,
            width,
            height,
            record,
            image,
            &extensions,
        ))
    }

    /// `Eemt`: frame `frame`'s status, info flags, UUID and sample buffer, in fragments where
    /// it is long (the module doc); the guest's answer is waited for and not read, and counted
    /// where it does not come.
    fn emit_encoded_frame(
        &mut self,
        frame: i64,
        status: OsStatus,
        info: u32,
        uuid: Option<GuestUuid>,
        serialization: Option<&[u8]>,
    ) {
        let (id, mut message) = self.shared.request_message(names::EMIT_ENCODED_FRAME, |m| {
            m.s64(names::FRAME, frame);
            m.s32(names::ERROR, status);
            m.u32(names::ENCODE_INFO_FLAGS, info);
            if let Some(uuid) = uuid {
                m.uuid(names::PIXEL_BUFFER_UUID, uuid);
            }
        });
        let mut before = Vec::new();
        if let Some(mut rest) = serialization {
            rest = message.sample_buffer_with_limit(names::SAMPLE_BUFFER, HOST_MESSAGE_MAX, rest);
            while !rest.is_empty() {
                let more = MessageFlags::MORE_FRAGMENTS;
                let mask = MessageFlags(more.0 | MessageFlags::HOST_EXPECTS_REPLY.0);
                message.change_flags(more, mask).set_reply_id(0);
                before.push(message.finish());
                message = MessageWriter::new(
                    names::EMIT_ENCODED_FRAME,
                    MessageFlags::HOST_EXPECTS_REPLY,
                    Some(self.shared.uuid),
                    id,
                );
                let left = rest.len();
                rest =
                    message.sample_buffer_with_limit(names::SAMPLE_BUFFER, HOST_MESSAGE_MAX, rest);
                if rest.len() == left {
                    log::warn!("hardware video: frame {frame}'s sample does not fit a message");
                    break;
                }
            }
        }
        let sent = (self.shared).request(
            &*self.runtime,
            id,
            &before,
            &message.finish(),
            EMIT_REPLY_WAIT,
        );
        match sent {
            Ok(reply) => self.shared.let_go(&reply.surfaces),
            Err(_) => self.counts.unanswered += 1,
        }
    }
}

/// A reply's `,err`: what a reply without one, or one that does not read, answers too.
fn reply_error(bytes: &[u8]) -> OsStatus {
    match Message::parse(bytes).and_then(|message| message.s32(names::ERROR)) {
        Ok(status) => status.unwrap_or(status::NO_ERROR),
        Err(error) => error.status(),
    }
}

/// `time` in ticks of [`TICKS_PER_SECOND`], to the nearest; `None` for an invalid time.
fn to_ticks(time: MediaTime) -> Option<i64> {
    if !time.is_valid() || time.timescale <= 0 {
        return None;
    }
    let scaled = i128::from(time.value) * i128::from(TICKS_PER_SECOND);
    let timescale = i128::from(time.timescale);
    let rounded = (scaled + scaled.signum() * timescale / 2) / timescale;
    i64::try_from(rounded).ok()
}

/// `ticks` of [`TICKS_PER_SECOND`] as a time of `timescale`, where it is positive; else on the
/// ticks' own clock.
fn from_ticks(ticks: i64, timescale: i32) -> MediaTime {
    let (value, timescale) = if timescale > 0 {
        let scaled = i128::from(ticks) * i128::from(timescale) / i128::from(TICKS_PER_SECOND);
        (i64::try_from(scaled).unwrap_or(ticks), timescale)
    } else {
        (ticks, i32::try_from(TICKS_PER_SECOND).unwrap_or(i32::MAX))
    };
    MediaTime {
        value,
        timescale,
        flags: MediaTime::FLAG_VALID,
        epoch: 0,
    }
}

/// The extension atom a codec's configuration record goes in.
fn configuration_atom(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "avcC",
        Codec::Hevc => "hvcC",
        // No arm encodes AV1: its encoder is never listed, nor its session started.
        Codec::Av1 => "av1C",
        Codec::Vp9 => "vpcC",
    }
}

/// The codec's `FormatName`.
fn codec_name(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "H.264",
        Codec::Hevc => "HEVC",
        Codec::Av1 => "AV1",
        Codec::Vp9 => "VP9",
    }
}

/// The format description the samples carry: what CoreMedia makes of the guest's
/// ImageDescription `image`, the extensions sent in `Efds` and what the description's header
/// says (`Version`, `RevisionLevel`, the qualities, `Depth`, `VerbatimSampleDescription`), a
/// progressive frame, of square pixels where the guest set no pixel aspect ratio.
fn serialized_description(
    codec: Codec,
    width: u32,
    height: u32,
    record: &[u8],
    image: &[u8],
    sent: &Value,
) -> SerializedFormatDescription {
    let leaf = SerializedValue::PropertyList;
    let field16 = |offset: usize| {
        (image.get(offset..))
            .and_then(<[u8]>::first_chunk)
            .map_or(0, |bytes| i64::from(u16::from_be_bytes(*bytes)))
    };
    let field32 = |offset: usize| {
        (image.get(offset..))
            .and_then(<[u8]>::first_chunk)
            .map_or(0, |bytes| i64::from(u32::from_be_bytes(*bytes)))
    };
    let spacing = |key: &str| {
        let set = sent.get(ASPECT_EXTENSION).and_then(|ratio| ratio.get(key));
        (
            key.to_owned(),
            leaf(set.cloned().unwrap_or(Value::Integer(1))),
        )
    };
    let mut extensions = vec![
        (
            "FormatName".to_owned(),
            leaf(Value::string(codec_name(codec))),
        ),
        ("Version".to_owned(), leaf(Value::Integer(field16(16)))),
        (
            "RevisionLevel".to_owned(),
            leaf(Value::Integer(field16(18))),
        ),
        (
            "TemporalQuality".to_owned(),
            leaf(Value::Integer(field32(24))),
        ),
        (
            "SpatialQuality".to_owned(),
            leaf(Value::Integer(field32(28))),
        ),
        ("Depth".to_owned(), leaf(Value::Integer(field16(82)))),
        (
            "VerbatimSampleDescription".to_owned(),
            leaf(Value::Data(image.to_vec())),
        ),
        (
            ASPECT_EXTENSION.to_owned(),
            SerializedValue::Dictionary(vec![
                spacing(HORIZONTAL_SPACING),
                spacing(VERTICAL_SPACING),
            ]),
        ),
        ("CVFieldCount".to_owned(), leaf(Value::Integer(1))),
        (
            "SampleDescriptionExtensionAtoms".to_owned(),
            SerializedValue::Dictionary(vec![(
                configuration_atom(codec).to_owned(),
                leaf(Value::Data(record.to_vec())),
            )]),
        ),
    ];
    if let Value::Dictionary(sent) = sent {
        for (key, value) in sent {
            if key.starts_with("CVImageBuffer") {
                extensions.push((key.clone(), leaf(value.clone())));
            }
        }
    }
    SerializedFormatDescription {
        media_type: MEDIA_TYPE_VIDEO,
        codec: codec.fourcc(),
        width: i32::try_from(width).unwrap_or(i32::MAX),
        height: i32::try_from(height).unwrap_or(i32::MAX),
        extensions: Some(extensions),
    }
}

#[cfg(test)]
mod tests;
