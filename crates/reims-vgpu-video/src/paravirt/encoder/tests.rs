//! An encoder session driven as the guest's VideoToolbox drives it, on a backend that records
//! what it is given and gives back samples of its own. Every byte here is written by hand: the
//! samples are a few bytes of an IDR slice, the configuration record an `avcC` header with no
//! parameter sets, and the guest's format description the QuickTime layout written field by
//! field ([`hand_written`]).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use super::*;
use crate::codec::encode::FrameType;
use crate::codec::encode::nal::{length_prefixed_units, push_length_prefixed};
use crate::codec::hevc::place::tests as hevc;
use crate::core::fourcc::FourCc;
use crate::core::runtime::virtual_time::VirtualRuntime;
use crate::core::sync::Mutex;
use crate::paravirt::image_description::tests::hand_written;
use crate::paravirt::message::{MessageHeader, read_header};
use crate::paravirt::sample_buffer::entry;
use crate::paravirt::{Answer, Host, MESSAGE_UNREAD, plist};

/// How long a test waits for what the host is to do: a guard against a hang alone, which a machine
/// busy with a whole check does not reach.
const NO_HANG: Duration = Duration::from_secs(60);

/// An `avcC` header of High profile, level 1.1, 4-byte lengths, and no parameter sets.
const RECORD: [u8; 7] = [1, 0x64, 0, 0x0b, 0xff, 0xe0, 0];
/// An IDR slice's first bytes, behind its 4-byte length.
const SLICE: [u8; 6] = [0, 0, 0, 2, 0x65, 0x88];

/// The ID this host's AVC encoder is listed by: Apple's hardware encoder's.
const LISTED: &str = "com.apple.videotoolbox.videoencoder.ave.avc";

/// A link that sends to the test, and keeps the codes the session counted on it.
struct FakeLink(Mutex<mpsc::Sender<Vec<u8>>>, Counted);

/// The codes a session counted on its link, in order.
type Counted = Arc<Mutex<Vec<&'static str>>>;

impl Link for FakeLink {
    fn send(&self, message: &[u8]) -> bool {
        self.0.lock().send(message.to_vec()).is_ok()
    }

    fn count_degradation(&self, code: &'static str) {
        self.1.lock().push(code);
    }
}

#[derive(Debug)]
struct Surface(u64);

impl LentSurface for Surface {
    fn id(&self) -> u64 {
        self.0
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn saved(&self) -> Vec<u8> {
        self.0.to_le_bytes().to_vec()
    }
}

/// A lent surface that notes, as the host lets go of it, how many encoders were dropped by then.
#[derive(Debug)]
struct Watching {
    id: u64,
    dropped: Arc<AtomicUsize>,
    seen: Arc<Mutex<Vec<usize>>>,
}

impl LentSurface for Watching {
    fn id(&self) -> u64 {
        self.id
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn saved(&self) -> Vec<u8> {
        self.id.to_le_bytes().to_vec()
    }

    fn letting_go(&self) {
        self.seen.lock().push(self.dropped.load(Ordering::SeqCst));
    }
}

/// How the fake encoder answers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// A sample of `n` bytes for each frame, at once.
    AtOnce(usize),
    /// An HEVC picture for each frame, at once, predicted from the last, whose slice data ends in
    /// the encoder's number.
    Hevc,
    /// Nothing until a flush, which gives a sample for every frame but the last.
    Hold,
}

/// What the fake encoder answers an encode, in place of its mode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    /// A sample of the frame.
    Sample,
    /// A sample of the frame that no other predicts from.
    Disposable,
    /// The frame dropped: a sample of no bytes.
    Dropped,
    /// The frame failed with the status.
    Failed(OsStatus),
    /// The frame not taken: the encode answers the status.
    Refused(OsStatus),
    /// The frame held, nothing given back.
    Hold,
}

/// What the fake backend's encoders answer their next encodes, in order, before their mode.
type Script = Arc<Mutex<std::collections::VecDeque<Step>>>;

/// What the fake encoder holds comes out as, in order, once it is asked what came out, and what
/// it rings then.
#[derive(Clone, Default)]
struct Coming {
    steps: Script,
    ready: Arc<Mutex<Option<Ready>>>,
}

impl Coming {
    /// The oldest frames held come out as `steps`, one each, by themselves.
    fn come(&self, steps: impl IntoIterator<Item = Step>) {
        self.steps.lock().extend(steps);
        let ready = self.ready.lock().clone();
        ready.expect("the encoder was told what to ring").ring();
    }
}

/// What the fake backend was given.
#[derive(Default)]
struct Calls {
    opened: Vec<EncoderConfig>,
    /// The QPs its encoders were given, one a frame of a planned stream.
    qps: Vec<u8>,
    frames: Vec<(SourceFrame, u64)>,
    reconfigured: Vec<EncoderConfig>,
}

type Recorded = Arc<Mutex<Calls>>;

struct FakeBackend {
    calls: Recorded,
    mode: Mode,
    /// What a reconfigure answers.
    reconfigure: Result<(), OsStatus>,
    /// Where its encoders hold each encode before it reads its source.
    gate: Option<Gate>,
    /// How many of its encoders were dropped.
    dropped: Arc<AtomicUsize>,
    /// What its encoders answer their next encodes.
    script: Script,
    coming: Coming,
    late: Late,
}

/// What the backend's next open waits for, where there is any: it tells the test that it is at the
/// open, and then answers the status the test sends.
type Late = Arc<Mutex<Option<(mpsc::Sender<()>, mpsc::Receiver<OsStatus>)>>>;

/// Where a fake encoder holds each encode before it reads its source ([`FakeEncoder::hold`]): it
/// gives the test what holds it, until that is dropped.
type Gate = Arc<Mutex<mpsc::Sender<Held>>>;

/// The test's hold of an encode.
type Held = mpsc::Sender<()>;

struct FakeEncoder {
    /// Which of the backend's encoders it is, from 1.
    number: u8,
    /// The pictures since its last key frame.
    chain: u32,
    calls: Recorded,
    mode: Mode,
    reconfigure: Result<(), OsStatus>,
    held: Vec<SourceFrame>,
    /// Whether a sample carried the record yet.
    configured: bool,
    gate: Option<Gate>,
    dropped: Arc<AtomicUsize>,
    script: Script,
    coming: Coming,
}

impl Drop for FakeEncoder {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

impl EncoderBackend for FakeBackend {
    fn open(&self, config: &EncoderConfig) -> Result<Box<dyn BackendEncoder>, OsStatus> {
        self.calls.lock().opened.push(config.clone());
        let late = self.late.lock().take();
        if let Some((reached, opened)) = late {
            let _ = reached.send(());
            match opened.recv() {
                Ok(status::NO_ERROR) => {}
                refused => return Err(refused.unwrap_or(status::PARAMETER)),
            }
        }
        Ok(Box::new(FakeEncoder {
            number: self.calls.lock().opened.len() as u8,
            chain: 0,
            calls: Arc::clone(&self.calls),
            mode: self.mode,
            reconfigure: self.reconfigure,
            held: Vec::new(),
            configured: false,
            gate: self.gate.clone(),
            dropped: Arc::clone(&self.dropped),
            script: Arc::clone(&self.script),
            coming: self.coming.clone(),
        }))
    }
}

impl FakeEncoder {
    /// Holds an encode at the gate, where there is one, before it reads its source.
    fn hold(&self) {
        if let Some(gate) = &self.gate {
            let (held, released) = mpsc::channel();
            let _ = gate.lock().send(held);
            let _ = released.recv();
        }
    }

    fn sample(&mut self, frame: &SourceFrame, bytes: usize) -> Coded<OsStatus> {
        let mut data = SLICE.to_vec();
        data.resize(bytes.max(SLICE.len()), 0x5a);
        let mut record = RECORD.to_vec();
        if self.mode == Mode::Hevc {
            self.chain = if frame.force_key_frame {
                0
            } else {
                self.chain + 1
            };
            data.clear();
            push_length_prefixed(&mut data, &hevc::slice(self.chain, &[0x80, self.number]));
            record = hevc::record();
        }
        let configuration = (!self.configured).then(|| record.into());
        self.configured = true;
        Ok(EncodedSample {
            id: frame.id,
            data,
            pts: frame.pts,
            dts: frame.pts,
            duration: frame.duration,
            frame_type: FrameType::Idr,
            is_sync: frame.id == 0,
            depends_on_others: frame.id != 0,
            is_depended_on: true,
            configuration,
        })
    }
}

impl BackendEncoder for FakeEncoder {
    fn encode(
        &mut self,
        source: &dyn LentSurface,
        frame: &SourceFrame,
    ) -> Result<Vec<Coded<OsStatus>>, OsStatus> {
        self.hold();
        self.calls.lock().frames.push((*frame, source.id()));
        let step = self.script.lock().pop_front();
        match step {
            Some(Step::Sample) => return Ok(vec![self.sample(frame, 0)]),
            Some(Step::Disposable) => {
                let mut disposable = self.sample(frame, 0);
                if let Ok(sample) = &mut disposable {
                    sample.is_depended_on = false;
                }
                return Ok(vec![disposable]);
            }
            Some(Step::Dropped) => {
                let mut dropped = self.sample(frame, 0);
                if let Ok(sample) = &mut dropped {
                    sample.data.clear();
                }
                return Ok(vec![dropped]);
            }
            Some(Step::Failed(status)) => {
                return Ok(vec![Err(FailedSample {
                    id: frame.id,
                    error: Some(status),
                })]);
            }
            Some(Step::Refused(status)) => return Err(status),
            Some(Step::Hold) => {
                self.held.push(*frame);
                return Ok(Vec::new());
            }
            None => {}
        }
        match self.mode {
            Mode::AtOnce(bytes) => Ok(vec![self.sample(frame, bytes)]),
            Mode::Hevc => Ok(vec![self.sample(frame, 0)]),
            Mode::Hold => {
                self.held.push(*frame);
                Ok(Vec::new())
            }
        }
    }

    fn rings(&mut self, ready: Ready) {
        *self.coming.ready.lock() = Some(ready);
    }

    fn come_out(&mut self) -> Vec<Coded<OsStatus>> {
        let steps: Vec<Step> = self.coming.steps.lock().drain(..).collect();
        (steps.into_iter())
            .map(|step| {
                let frame = self.held.remove(0);
                match step {
                    Step::Failed(status) => Err(FailedSample {
                        id: frame.id,
                        error: Some(status),
                    }),
                    _ => self.sample(&frame, 0),
                }
            })
            .collect()
    }

    fn set_qp(&mut self, qp: u8) -> Result<(), OsStatus> {
        self.calls.lock().qps.push(qp);
        Ok(())
    }

    fn flush(&mut self) -> Result<Vec<Coded<OsStatus>>, OsStatus> {
        let mut held = std::mem::take(&mut self.held);
        held.pop();
        Ok(held.iter().map(|frame| self.sample(frame, 0)).collect())
    }

    fn reconfigure(&mut self, config: &EncoderConfig) -> Result<(), OsStatus> {
        self.calls.lock().reconfigured.push(config.clone());
        self.reconfigure
    }
}

fn encoders() -> Vec<Encoder> {
    vec![Encoder {
        codec: Codec::H264,
        profiles: vec![Profile::H264Main, Profile::H264High],
        max_width: 4096,
        max_height: 2304,
        takes_plans: false,
    }]
}

fn time(value: i64, timescale: i32) -> MediaTime {
    MediaTime {
        value,
        timescale,
        flags: MediaTime::FLAG_VALID,
        epoch: 0,
    }
}

/// The guest's side of one session.
struct Guest {
    host: Host,
    link: Arc<dyn Link>,
    sent: mpsc::Receiver<Vec<u8>>,
    uuid: GuestUuid,
    calls: Recorded,
    /// How many of the backend's encoders were dropped.
    dropped: Arc<AtomicUsize>,
    /// The codec its `+enc` names.
    codec: [u8; 4],
    /// The codes the session counted on its link.
    counted: Counted,
    /// What the backend's encoders answer their next encodes.
    script: Script,
    /// What the frames the backend's encoder holds come out as by themselves.
    coming: Coming,
    /// What the backend's next open waits for.
    late: Late,
    /// The session's clock.
    time: Arc<VirtualRuntime>,
}

impl Guest {
    /// A session of the H.264 encoder [`encoders`] lists.
    fn new(mode: Mode, reconfigure: Result<(), OsStatus>) -> Self {
        Self::of(mode, reconfigure, encoders(), *b"avc1", LISTED)
    }

    /// A session of the H.264 encoder [`encoders`] lists, whose encoders answer `mode` and hold
    /// each encode at a gate before it reads its source: the test's side of the gate with it.
    fn gated(mode: Mode) -> (Self, mpsc::Receiver<Held>) {
        let (gate, held) = mpsc::channel();
        let gate = Some(Arc::new(Mutex::new(gate)));
        let guest = Self::built(mode, Ok(()), encoders(), *b"avc1", LISTED, gate);
        (guest, held)
    }

    /// A session of `codec`'s encoder among `encoders`, created naming `listed`.
    fn of(
        mode: Mode,
        reconfigure: Result<(), OsStatus>,
        encoders: Vec<Encoder>,
        codec: [u8; 4],
        listed: &str,
    ) -> Self {
        Self::built(mode, reconfigure, encoders, codec, listed, None)
    }

    /// [`Guest::of`], its encoders holding each encode at `gate`, where given.
    fn built(
        mode: Mode,
        reconfigure: Result<(), OsStatus>,
        encoders: Vec<Encoder>,
        codec: [u8; 4],
        listed: &str,
        gate: Option<Gate>,
    ) -> Self {
        let calls = Recorded::default();
        let dropped = Arc::<AtomicUsize>::default();
        let script = Script::default();
        let coming = Coming::default();
        let late = Late::default();
        let backend = Arc::new(FakeBackend {
            calls: Arc::clone(&calls),
            mode,
            reconfigure,
            gate,
            dropped: Arc::clone(&dropped),
            script: Arc::clone(&script),
            coming: coming.clone(),
            late: Arc::clone(&late),
        });
        let (sender, sent) = mpsc::channel();
        let counted = Counted::default();
        // The session's clock is virtual, and stands still: on the real one a machine too busy to
        // run the session's thread within 700 ms of a message leaves a test waiting for a reply
        // the host no longer sends.
        let time = Arc::<VirtualRuntime>::default();
        let guest = Self {
            host: Host::default().with_encoders(
                encoders,
                backend,
                Arc::clone(&time) as Arc<dyn Runtime>,
            ),
            link: Arc::new(FakeLink(Mutex::new(sender), Arc::clone(&counted))),
            sent,
            uuid: GuestUuid([0x5e; 16]),
            calls,
            dropped,
            codec,
            counted,
            script,
            coming,
            late,
            time,
        };
        assert_eq!(guest.create(Some(listed)), 0, "the create is taken");
        guest
    }

    /// Sends `+enc` of its codec naming `encoder`, and the reply's `,err`.
    fn create(&self, encoder: Option<&str>) -> OsStatus {
        let answer = self.request(b"+enc", 1, Vec::new(), |m| {
            m.s32(names::CODEC, i32::from_be_bytes(self.codec));
            m.u32(names::VERSION, 6);
            if let Some(id) = encoder {
                m.property_list(names::CODEC_ID, Some(&Value::string(id)));
            }
        });
        status_of(&answer.replies[0]).unwrap()
    }

    fn send(
        &self,
        kind: &[u8; 4],
        flags: MessageFlags,
        reply_id: u64,
        surfaces: Vec<Arc<dyn LentSurface>>,
        fill: impl FnOnce(&mut MessageWriter),
    ) -> Answer {
        let mut message = MessageWriter::new(FourCc::new(*kind), flags, Some(self.uuid), reply_id);
        fill(&mut message);
        self.host
            .deliver_lending(&message.finish(), surfaces, Some(Arc::clone(&self.link)))
    }

    /// Sends a message of `kind` that expects a reply.
    fn request(
        &self,
        kind: &[u8; 4],
        reply_id: u64,
        surfaces: Vec<Arc<dyn LentSurface>>,
        fill: impl FnOnce(&mut MessageWriter),
    ) -> Answer {
        self.send(
            kind,
            MessageFlags::GUEST_EXPECTS_REPLY,
            reply_id,
            surfaces,
            fill,
        )
    }

    fn next(&self) -> Vec<u8> {
        self.sent
            .recv_timeout(NO_HANG)
            .expect("a message from the host")
    }

    /// The next message, which must be a `vtpv` message of `kind`.
    fn next_of(&self, kind: &[u8; 4]) -> (MessageHeader, Vec<u8>) {
        let bytes = self.next();
        let header = read_header(&bytes, 0).expect("a vtpv message");
        assert_eq!(header.message_type, FourCc::new(*kind), "{bytes:02x?}");
        (header, bytes)
    }

    /// The next message, which must be a `rels`, and the surfaces it names.
    fn next_release(&self) -> Vec<u64> {
        let bytes = self.next();
        assert_eq!(bytes.get(4..8), Some(&b"rels"[..]), "{bytes:02x?}");
        let (ids, _) = bytes[8..].as_chunks::<8>();
        ids.iter().map(|id| u64::from_be_bytes(*id)).collect()
    }

    fn quiet(&self) -> bool {
        self.sent.recv_timeout(Duration::from_millis(200)).is_err()
    }

    /// The surfaces the backend's encodes read their frames from, in order.
    fn read(&self) -> Vec<u64> {
        self.calls.lock().frames.iter().map(|f| f.1).collect()
    }

    /// Answers the host's request `request` with `,err` `status`, filled by `fill`.
    fn answer(
        &self,
        request: &MessageHeader,
        status: OsStatus,
        fill: impl FnOnce(&mut MessageWriter),
    ) {
        let kind = request.message_type.to_be_bytes();
        let answer = self.send(
            &kind,
            MessageFlags::REPLY_TO_HOST,
            request.reply_id,
            Vec::new(),
            |m| {
                m.s32(names::ERROR, status);
                fill(m);
            },
        );
        assert_eq!(answer.status, 0);
    }

    /// Sends `esta` at `width` by `height`.
    fn start(&self, width: i32, height: i32) {
        self.request(b"esta", 2, Vec::new(), |m| {
            m.i32_pair(names::DIMENSIONS, ValueType::Dimensions, (width, height));
        });
    }

    /// Starts the session at `width` by `height`, answering its `Epba`: the attributes it asked
    /// for.
    fn started(&self, width: i32, height: i32) -> Value {
        self.start(width, height);
        let (epba, request) = self.next_of(b"Epba");
        assert!(epba.flags.contains(MessageFlags::HOST_EXPECTS_REPLY));
        self.answer(&epba, 0, |_| {});
        let (_, reply) = self.next_of(b"esta");
        assert_eq!(status_of(&reply), Some(0));
        plist_of(&request, names::PIXEL_BUFFER_ATTRIBUTES)
    }

    /// Sends frame `frame` at `pts` thirtieths of a second, on surface `surface`.
    fn frame(&self, frame: i64, surface: u64, properties: Option<&Value>) {
        self.request(
            b"efrm",
            100 + frame as u64,
            vec![Arc::new(Surface(surface))],
            |m| {
                m.s64(names::FRAME, frame);
                m.time(names::PRESENTATION_TIME, time(frame, 30));
                m.time(names::DURATION, time(1, 30));
                m.property_list(names::FRAME_PROPERTIES, properties);
                m.uuid(names::PIXEL_BUFFER_UUID, GuestUuid([frame as u8; 16]));
            },
        );
    }

    /// Answers the `Efds` that comes next with a description the guest made of its extensions.
    fn describe(&self) -> Value {
        let (efds, request) = self.next_of(b"Efds");
        let message = Message::parse(&request).unwrap();
        assert_eq!(
            message.s32(names::CODEC).unwrap(),
            Some(i32::from_be_bytes(self.codec))
        );
        let size = (
            message.s32(names::WIDTH).unwrap(),
            message.s32(names::HEIGHT).unwrap(),
        );
        let (Some(width), Some(height)) = size else {
            panic!("an Efds with a size");
        };
        let description = hand_written(&self.codec, width as u16, height as u16, &RECORD);
        self.answer(&efds, 0, |m| {
            m.image_description(names::CREATED_FORMAT_DESCRIPTION, &description);
        });
        plist_of(&request, names::EXTENSIONS)
    }

    /// The `Eemt` that comes next, gathered from its fragments as the guest gathers them, one
    /// after another, and answered: the last fragment's message, and the sample buffer, where it
    /// has one.
    fn emitted(&self) -> (Vec<u8>, Option<SampleBuffer>) {
        let mut whole = Vec::new();
        loop {
            let (header, bytes) = self.next_of(b"Eemt");
            assert!(bytes.len() <= HOST_MESSAGE_MAX);
            whole.extend_from_slice(&bytes);
            if header.flags.contains(MessageFlags::MORE_FRAGMENTS) {
                assert_eq!(header.reply_id, 0);
                assert!(!header.flags.contains(MessageFlags::HOST_EXPECTS_REPLY));
                continue;
            }
            assert!(header.flags.contains(MessageFlags::HOST_EXPECTS_REPLY));
            self.answer(&header, 0, |_| {});
            let serialization = (Message::parse(&whole).unwrap())
                .sample_buffer(names::SAMPLE_BUFFER)
                .unwrap();
            let sample = serialization.map(|bytes| SampleBuffer::parse(&bytes).unwrap());
            return (bytes, sample);
        }
    }
}

fn status_of(bytes: &[u8]) -> Option<i32> {
    Message::parse(bytes).unwrap().s32(names::ERROR).unwrap()
}

fn plist_of(bytes: &[u8], key: FourCc) -> Value {
    let message = Message::parse(bytes).unwrap();
    plist::decode(message.property_list_bytes(key).unwrap().unwrap()).unwrap()
}

fn yes_no(value: bool) -> SerializedValue {
    SerializedValue::PropertyList(Value::Boolean(value))
}

/// A session counts each frame by what it came to, which its end line says, each failure with
/// its statuses; a session sent no frame says nothing.
#[test]
fn a_sessions_frames_are_counted_by_what_they_came_to() {
    let mut counts = Counts::default();
    assert_eq!(counts.line(Codec::H264), None);
    counts.frames = 12;
    counts.sampled = 3;
    counts.dropped = 1;
    counts.failed.note(status::VIDEO_ENCODER_MALFUNCTION);
    counts.format_failed.note(status::PARAMETER);
    counts.refused.note(status::PARAMETER);
    counts.refused.note(status::PARAMETER);
    counts.no_encoder = 1;
    counts.lost = 1;
    counts.replaced = 1;
    counts.held_at_end = 1;
    counts.unanswered = 1;
    assert_eq!(
        counts.line(Codec::Hevc).expect("its end line"),
        "hardware video: a VideoToolbox encoder session of HEVC ended after 12 frames: 3 emitted \
         with a sample; 1 dropped by the encoder; 1 failed by the encoder (-12912); 1 failed at \
         the stream's format description (-12902); 2 refused at their take (-12902 x2); 1 \
         answered with no encoder; 1 lost in the encoder; 1 replaced while waiting; 1 held by \
         the encoder at the end; 1 emits the guest did not answer"
    );
    counts.start_refused = Some(status::ENCODER_SIZE_UNSUPPORTED);
    counts
        .properties_refused
        .note(status::PROPERTY_NOT_SUPPORTED);
    counts.unread = 2;
    counts.too_long = 1;
    counts.encodes.note(Duration::from_millis(4));
    let line = counts.line(Codec::Hevc).expect("its end line");
    assert!(
        line.ends_with(
            "1 emits the guest did not answer; 1 too long for the guest; its start refused \
             (-19354); 1 property sets refused (-12900); 2 messages it could not read; 4.000 ms \
             each in the encoder, 4.000 ms at most"
        ),
        "{line}"
    );
}

/// A session's end line counts what each of its frames came to as the guest was told it, in a
/// session that meets each class its encoder answers: a frame emitted with a sample, one
/// dropped, one failed, one refused at its take, one held that a frame of its number replaced,
/// and that one held by the encoder at the end.
#[test]
fn a_session_s_end_line_counts_each_frame_as_the_guest_was_told() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    guest.started(64, 48);
    let shared = guest.host.session_shared(guest.uuid).expect("the session");
    guest.script.lock().extend([
        Step::Sample,
        Step::Dropped,
        Step::Failed(status::VIDEO_ENCODER_MALFUNCTION),
        Step::Refused(status::PARAMETER),
        Step::Hold,
        Step::Hold,
    ]);
    let mut told = Vec::new();
    for (n, frame) in [0, 1, 2, 3, 4, 4].into_iter().enumerate() {
        guest.frame(frame, 10 + n as u64, None);
        loop {
            let bytes = guest.next();
            let Ok(header) = read_header(&bytes, 0) else {
                continue;
            };
            match &header.message_type.to_be_bytes() {
                b"Efds" => {
                    let description = hand_written(b"avc1", 64, 48, &RECORD);
                    guest.answer(&header, 0, |m| {
                        m.image_description(names::CREATED_FORMAT_DESCRIPTION, &description);
                    });
                }
                b"Eemt" => {
                    let message = Message::parse(&bytes).unwrap();
                    let sampled = (message.sample_buffer(names::SAMPLE_BUFFER).unwrap()).is_some();
                    let info = message.u32(names::ENCODE_INFO_FLAGS).unwrap();
                    told.push(("Eemt", status_of(&bytes), info, sampled));
                    guest.answer(&header, 0, |_| {});
                }
                b"efrm" => {
                    told.push(("efrm", status_of(&bytes), None, false));
                    break;
                }
                _ => {}
            }
        }
    }
    let dropped = Some(INFO_FRAME_DROPPED);
    assert_eq!(
        told,
        [
            ("Eemt", Some(0), Some(0), true),
            ("efrm", Some(0), None, false),
            ("Eemt", Some(0), dropped, false),
            ("efrm", Some(0), None, false),
            (
                "Eemt",
                Some(status::VIDEO_ENCODER_MALFUNCTION),
                Some(0),
                false
            ),
            ("efrm", Some(0), None, false),
            ("efrm", Some(status::PARAMETER), None, false),
            ("efrm", Some(0), None, false),
            ("efrm", Some(0), None, false),
        ],
        "what the guest was told"
    );

    guest.host.end_sessions();
    assert!(guest.host.sessions_end_within(NO_HANG));
    let line = shared.end_line().expect("its end line");
    let says = "hardware video: a VideoToolbox encoder session of H.264 ended after 6 frames: 1 \
                emitted with a sample; 1 dropped by the encoder; 1 failed by the encoder \
                (-12912); 0 failed at the stream's format description; 1 refused at their take \
                (-12902); 0 answered with no encoder; 0 lost in the encoder; 1 replaced while \
                waiting; 1 held by the encoder at the end; 0 emits the guest did not answer; ";
    assert!(line.starts_with(says), "{line}");
    assert!(line.contains(" ms each in the encoder, "), "{line}");
}

#[test]
fn a_start_asks_for_source_buffers_of_the_profiles_format_at_the_frames_size() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    let attributes = guest.started(641, 361);
    assert_eq!(
        attributes,
        Value::dictionary([
            (
                "PixelFormatType",
                Value::Array(vec![Value::Integer(i64::from(u32::from_be_bytes(
                    *b"420v"
                )))]),
            ),
            ("Width", Value::Integer(641)),
            ("Height", Value::Integer(361)),
            ("IOSurfaceProperties", Value::Dictionary(Vec::new())),
            ("BytesPerRowAlignment", Value::Integer(64)),
            ("PlaneAlignment", Value::Integer(64)),
        ])
    );
    let opened = &guest.calls.lock().opened;
    let [config] = opened.as_slice() else {
        panic!("one encoder opened");
    };
    assert_eq!((config.settings.width, config.settings.height), (640, 360));
    assert_eq!(config.settings.profile, Profile::H264High);
}

/// Before the encoder's first frame, a profile set that changes the format it takes its frames
/// in asks for the guest's source buffers in that format, and the set's reply follows the
/// guest's answer: HEVC Main's `420v`, then Main 10's `x420`. A set of a profile of the same
/// format asks for none, nor does one past the first frame, which the stream leaves out.
#[test]
fn a_profile_set_of_another_format_before_the_first_frame_asks_for_source_buffers_again() {
    let hevc = vec![Encoder {
        codec: Codec::Hevc,
        profiles: vec![Profile::HevcMain, Profile::HevcMain10],
        max_width: 4096,
        max_height: 2304,
        takes_plans: false,
    }];
    let guest = Guest::of(
        Mode::Hold,
        Ok(()),
        hevc,
        *b"hvc1",
        "com.apple.videotoolbox.videoencoder.ave.hevc",
    );
    let format = |attributes: &Value| {
        let Some(Value::Array(formats)) = attributes.get("PixelFormatType") else {
            panic!("no PixelFormatType in {attributes:?}");
        };
        formats.clone()
    };
    let fourcc = |code: &[u8; 4]| vec![Value::Integer(i64::from(u32::from_be_bytes(*code)))];
    assert_eq!(format(&guest.started(64, 48)), fourcc(b"420v"));
    let set = |profile: &str| {
        guest.request(b"eset", 3, Vec::new(), |m| {
            m.property_list(names::PROPERTY_KEY, Some(&Value::string("ProfileLevel")));
            m.property_list(names::PROPERTY_VALUE, Some(&Value::string(profile)));
        });
    };
    set("HEVC_Main10_AutoLevel");
    let (epba, request) = guest.next_of(b"Epba");
    let attributes = plist_of(&request, names::PIXEL_BUFFER_ATTRIBUTES);
    assert_eq!(format(&attributes), fourcc(b"x420"));
    assert_eq!(attributes.get("Width"), Some(&Value::Integer(64)));
    guest.answer(&epba, status::PARAMETER, |_| {});
    assert_eq!(
        status_of(&guest.next_of(b"eset").1),
        Some(status::PARAMETER),
        "the set answers the guest's answer"
    );
    set("HEVC_Main10_AutoLevel");
    assert_eq!(status_of(&guest.next_of(b"eset").1), Some(0), "no Epba");
    guest.frame(0, 20, None);
    guest.next_of(b"efrm");
    set("HEVC_Main_AutoLevel");
    assert_eq!(
        status_of(&guest.next_of(b"eset").1),
        Some(0),
        "no Epba past the first frame"
    );
    assert!(guest.quiet());
}

#[test]
fn a_size_the_encoder_does_not_take_is_refused_without_a_request() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    for ((width, height), refused) in [
        ((4097, 64), status::ENCODER_SIZE_UNSUPPORTED),
        ((1, 64), status::PARAMETER),
        ((0, 64), status::MALFORMED_MESSAGE),
    ] {
        guest.start(width, height);
        let (_, reply) = guest.next_of(b"esta");
        assert_eq!(status_of(&reply), Some(refused), "{width}x{height}");
    }
    assert!(guest.calls.lock().opened.is_empty());
}

#[test]
fn a_frame_is_encoded_from_its_surface_and_emitted_with_the_streams_description() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    guest.started(64, 48);
    let key = Value::dictionary([(FORCE_KEY_FRAME, Value::Boolean(true))]);
    guest.frame(0, 7, Some(&key));
    let extensions = guest.describe();
    assert_eq!(extensions.get("FormatName"), Some(&Value::string("H.264")));
    assert_eq!(
        extensions.get("SampleDescriptionExtensionAtoms"),
        Some(&Value::dictionary([("avcC", Value::Data(RECORD.to_vec()))]))
    );
    let (emitted, sample) = guest.emitted();
    let message = Message::parse(&emitted).unwrap();
    assert_eq!(message.s64(names::FRAME).unwrap(), Some(0));
    assert_eq!(status_of(&emitted), Some(0));
    assert_eq!(message.u32(names::ENCODE_INFO_FLAGS).unwrap(), Some(0));
    assert_eq!(
        message.uuid(names::PIXEL_BUFFER_UUID).unwrap(),
        Some(GuestUuid([0; 16]))
    );
    let sample = sample.expect("a sample");
    assert_eq!(sample.data.as_deref(), Some(&SLICE[..]));
    assert_eq!(sample.sizes, vec![6]);
    assert_eq!(
        sample.timings,
        vec![SampleTiming {
            duration: time(1, 30),
            presentation: time(0, 30),
            decode: time(0, 30),
        }]
    );
    assert_eq!(sample.output_presentation_time, Some(time(0, 30)));
    let description = sample
        .format_description
        .expect("the first sample's description");
    assert_eq!(
        (description.codec, description.width, description.height),
        (FourCc::new(*b"avc1"), 64, 48)
    );
    assert_eq!(
        description.sample_description_atom("avcC"),
        Some(&RECORD[..])
    );
    assert_eq!(
        sample.sample_attachments,
        Some(vec![SerializedValue::Dictionary(vec![(
            "DependsOnOthers".to_owned(),
            yes_no(false)
        ),])])
    );
    let (_, reply) = guest.next_of(b"efrm");
    assert_eq!(status_of(&reply), Some(0));
    assert_eq!(
        guest.next_release(),
        vec![7],
        "the frame's surface, once emitted"
    );
    let frames = &guest.calls.lock().frames;
    assert_eq!(
        frames.as_slice(),
        [(
            SourceFrame {
                id: 0,
                pts: 0,
                duration: 3000,
                force_key_frame: true,
            },
            7
        )]
    );
}

/// What came out of a frame the guest planned: which of the backend's encoders coded it; its
/// reference picture set, each picture's distance with whether it predicts from it; and the
/// numbers of the pictures the DPB holds after it.
type Placed = (u8, Vec<(i32, bool)>, Vec<i64>);

/// What ends each sample of a [`Sender`]'s: a unit of filler data.
const TRAILING: [u8; 7] = [0, 0, 0, 3, 0x4c, 1, 0x80];

/// A guest that plans its stream, as High Performance Screen Sharing's sender does.
struct Sender {
    guest: Guest,
    /// The stream's `hvcC` record, once a sample had it.
    record: Vec<u8>,
}

impl Sender {
    /// A sender whose stream has the reference picture sets `sets`.
    fn new(sets: Vec<Value>) -> Self {
        Self::built(sets, None)
    }

    /// [`Sender::new`], its encoders holding each encode at `gate`, where given.
    fn built(sets: Vec<Value>, gate: Option<Gate>) -> Self {
        let hevc = vec![Encoder {
            codec: Codec::Hevc,
            profiles: vec![Profile::HevcMain10],
            max_width: 4096,
            max_height: 2304,
            takes_plans: true,
        }];
        let listed = "com.apple.videotoolbox.videoencoder.ave.hevc";
        let guest = Guest::built(Mode::Hevc, Ok(()), hevc, *b"hvc1", listed, gate);
        for (key, value) in [
            ("EnableUserRefForFacetime", Value::Boolean(true)),
            ("UserRPSForFaceTime", Value::Array(sets)),
            ("InsertTrailingBytes", Value::Data(TRAILING.to_vec())),
        ] {
            guest.request(b"eset", 3, Vec::new(), |m| {
                m.property_list(names::PROPERTY_KEY, Some(&Value::string(key)));
                m.property_list(names::PROPERTY_VALUE, Some(&value));
            });
            assert_eq!(status_of(&guest.next_of(b"eset").1), Some(0), "{key}");
        }
        guest.started(3840, 540);
        Self {
            guest,
            record: Vec::new(),
        }
    }

    /// Sends the frame of order count `order`, whose number is 10 more, with the reference
    /// picture set `set` and a QP 30 more, to be predicted from one of the numbers `references`.
    fn send(&self, order: i64, set: Value, references: &[i64]) {
        let reference = |&number: &i64| {
            Value::dictionary([("ReferenceFrameNumDriver", Value::Integer(number))])
        };
        let plan = Value::dictionary([
            ("POCLsb", Value::Integer(order)),
            ("SliceQP", Value::Integer(order + 30)),
            ("RPSInfo", set),
            (
                "ReferenceL0",
                Value::Array(references.iter().map(reference).collect()),
            ),
        ]);
        self.guest.frame(order + 10, 7, Some(&plan));
    }

    /// [`Self::send`], and what came out of the frame after its answer ([`Self::out`]).
    fn coded(&mut self, order: i64, set: Value, references: &[i64]) -> Result<Placed, OsStatus> {
        self.send(order, set, references);
        assert_eq!(status_of(&self.guest.next_of(b"efrm").1), Some(0));
        self.out(order)
    }

    /// What comes out next, of the frame of order count `order`, or the status it failed with.
    fn out(&mut self, order: i64) -> Result<Placed, OsStatus> {
        if self.record.is_empty() {
            let extensions = self.guest.describe();
            let atoms = extensions.get("SampleDescriptionExtensionAtoms");
            let Some(Value::Data(record)) = atoms.and_then(|atoms| atoms.get("hvcC")) else {
                panic!("no hvcC in {extensions:?}");
            };
            self.record.clone_from(record);
        }
        let (emitted, sample) = self.guest.emitted();
        assert_eq!(self.guest.next_release(), [7]);
        let Some(sample) = sample else {
            return Err(status_of(&emitted).expect("why it failed"));
        };
        let data = sample.data.expect("its data");
        let units = length_prefixed_units(&data).expect("NAL units");
        assert_eq!(units[1], &TRAILING[4..]);
        let header = hevc::read(&self.record, units[0]);
        assert_eq!(i64::from(header.slice_pic_order_cnt_lsb), order);
        let within = |of: &SerializedValue, key: &str| match of {
            SerializedValue::Dictionary(entries) => entry(entries, key).cloned(),
            _ => None,
        };
        let attachments = sample.sample_attachments.expect("attachments");
        let dpb = within(&attachments[0], "DecodedPictureBuffer").expect("the DPB");
        let Some(SerializedValue::Array(pictures)) = within(&dpb, "DPBReferenceFrames") else {
            panic!("no pictures in {dpb:?}");
        };
        // Of a strip of 480 by 68 blocks
        let satd = within(&attachments[0], "FrameInterSumSATD");
        let said = SerializedValue::PropertyList(Value::Integer(400 * 480 * 68));
        assert_eq!(satd, Some(said));
        let number = |picture| match within(picture, "FrameNumber") {
            Some(SerializedValue::PropertyList(Value::Integer(number))) => number,
            number => panic!("a picture of number {number:?}"),
        };
        Ok((
            *units[0].last().expect("slice data"),
            header.short_term_rps.negative().to_vec(),
            pictures.iter().map(number).collect(),
        ))
    }
}

/// A reference picture set as macOS writes it: each picture's distance from the one before it,
/// less one, and that it has `after` pictures after the frame.
fn reference_set(minus1: &[i64], after: i64) -> Value {
    let distances = minus1.iter().copied().map(Value::Integer);
    Value::dictionary([
        ("NumNegativePics", Value::Integer(minus1.len() as i64)),
        ("NumPositivePics", Value::Integer(after)),
        ("DeltaPOCS0Minus1", Value::Array(distances.collect())),
    ])
}

/// A frame's `RPSInfo` of a set of its own.
fn own_set(minus1: &[i64], after: i64) -> Value {
    Value::dictionary([("RPSData", reference_set(minus1, after))])
}

/// Each of a display's two strips is coded by an encoder of its own from its own last picture,
/// however far back that is, also where the guest lets it predict from the other strip's too, as
/// it does of a strip's second picture. The pictures kept are the ones the guest says, in a set
/// of the frame's own or one of the stream's by its place there.
#[test]
fn a_stream_the_guest_plans_is_coded_by_an_encoder_for_each_strip() {
    let mut sender = Sender::new(vec![reference_set(&[0], 0)]);
    let named = Value::dictionary([
        ("ShortTermRefPicSetSPSFlag", Value::Boolean(true)),
        ("ShortTermRefPicSetIdx", Value::Integer(0)),
    ]);
    let own = |minus1: &[i64]| own_set(minus1, 0);
    // The strips are coded by the encoders 2 and 3, after `esta`'s.
    for (order, (set, references, encoder, kept, dpb)) in (0..).zip([
        (own(&[]), &[][..], 2, &[][..], &[10][..]),
        (named, &[], 3, &[(-1, false)], &[10, 11]),
        (
            own(&[0, 0]),
            &[11, 10],
            2,
            &[(-1, false), (-2, true)],
            &[10, 11, 12],
        ),
        (
            own(&[0, 0, 0]),
            &[12, 11],
            3,
            &[(-1, false), (-2, true), (-3, false)],
            &[10, 11, 12, 13],
        ),
        // The second strip changes alone, twice, and then the first.
        (
            own(&[0, 0, 0]),
            &[13, 11],
            3,
            &[(-1, true), (-2, false), (-3, false)],
            &[11, 12, 13, 14],
        ),
        (
            own(&[0, 1]),
            &[14],
            3,
            &[(-1, true), (-3, false)],
            &[12, 14, 15],
        ),
        (
            own(&[0, 0, 1]),
            &[12],
            2,
            &[(-1, false), (-2, false), (-4, true)],
            &[12, 14, 15, 16],
        ),
    ]) {
        let placed = (encoder, kept.to_vec(), dpb.to_vec());
        assert_eq!(sender.coded(order, set, references), Ok(placed), "{order}");
    }
    let calls = sender.guest.calls.lock();
    assert_eq!(calls.opened.len(), 3);
    assert_eq!(calls.qps, [30, 31, 32, 33, 34, 35, 36]);
}

/// A strip that fails comes out so and is in no DPB. The other goes on from its own last picture,
/// and the failed one's encoder starts it again, as does that of a strip whose last picture the
/// stream keeps no longer, whatever the frame names. A frame whose set has pictures after it, which
/// the host's encoders cannot keep, or more than a DPB holds, is refused.
#[test]
fn a_strip_that_fails_starts_again_and_the_other_goes_on() {
    let mut sender = Sender::new(Vec::new());
    let failure = status::VIDEO_ENCODER_MALFUNCTION;
    (sender.guest.script.lock()).extend([Step::Sample, Step::Sample, Step::Failed(failure)]);
    for (order, (references, placed)) in (0..).zip([
        (&[][..], Ok((2, vec![], vec![10]))),
        (&[], Ok((3, vec![(-1, false)], vec![10, 11]))),
        (&[11, 10], Err(failure)),
        (
            &[11],
            Ok((
                3,
                vec![(-1, false), (-2, true), (-3, false)],
                vec![10, 11, 13],
            )),
        ),
        (
            &[10],
            Ok((
                2,
                vec![(-1, false), (-2, false), (-3, false), (-4, false)],
                vec![10, 11, 13, 14],
            )),
        ),
    ]) {
        let set = own_set(&vec![0; order as usize], 0);
        assert_eq!(sender.coded(order, set, references), placed, "{order}");
    }
    let placed = (3, vec![(-1, false)], vec![14, 15]);
    assert_eq!(sender.coded(5, own_set(&[0], 0), &[13]), Ok(placed));
    for set in [own_set(&[0], 1), own_set(&[0; 16], 0)] {
        sender.send(6, set, &[15]);
        let refused = status_of(&sender.guest.next_of(b"efrm").1);
        assert_eq!(refused, Some(status::PARAMETER));
        assert_eq!(sender.guest.next_release(), [7]);
    }
}

/// Two strips are coded at once and come out in the order they came, whichever is done first. A
/// frame waits where each encoder has one, and for one that it may be predicted from. An invalidate
/// waits for the frame that is coded before its surface goes.
#[test]
fn strips_are_coded_at_once_and_come_out_in_turn() {
    let (gate, held) = mpsc::channel();
    let mut sender = Sender::built(Vec::new(), Some(Arc::new(Mutex::new(gate))));
    let at_its_encoder = || held.recv_timeout(NO_HANG).expect("a frame at its encoder");
    let send = |sender: &Sender, order: i64, references: &[i64]| {
        sender.send(order, own_set(&vec![0; order as usize], 0), references);
        assert_eq!(status_of(&sender.guest.next_of(b"efrm").1), Some(0));
    };
    send(&sender, 0, &[]);
    let first = at_its_encoder();
    send(&sender, 1, &[]);
    let second = at_its_encoder();
    drop(second);
    assert!(sender.guest.quiet(), "the second before the first");
    // Of a picture that is gone, as after a loss.
    send(&sender, 2, &[9]);
    drop(first);
    assert_eq!(sender.out(0), Ok((2, vec![], vec![10])));
    let third = at_its_encoder();
    assert_eq!(sender.out(1), Ok((3, vec![(-1, false)], vec![10, 11])));

    send(&sender, 3, &[12]);
    assert!(sender.guest.quiet());
    assert!(held.try_recv().is_err(), "the fourth beside the third");
    drop(third);
    let kept = vec![(-1, false), (-2, false)];
    assert_eq!(sender.out(2), Ok((2, kept, vec![10, 11, 12])));
    let fourth = at_its_encoder();

    sender.guest.request(b"einv", 9, Vec::new(), |_| {});
    assert!(
        sender.guest.quiet(),
        "the fourth's surface before its encoder"
    );
    drop(fourth);
    assert_eq!(sender.guest.next_release(), [7]);
    assert_eq!(status_of(&sender.guest.next_of(b"einv").1), Some(0));
}

/// The pixel aspect ratio the guest set is the encoder's and the samples' description's; the
/// description says square pixels where it set none.
#[test]
fn a_pixel_aspect_ratio_set_reaches_the_encoder_and_the_description() {
    let spacings = |horizontal, vertical| {
        [
            ("HorizontalSpacing", Value::Integer(horizontal)),
            ("VerticalSpacing", Value::Integer(vertical)),
        ]
    };
    for (set, encoded, described) in [
        (Some(spacings(8, 6)), Some((4, 3)), spacings(4, 3)),
        (None, None, spacings(1, 1)),
    ] {
        let guest = Guest::new(Mode::AtOnce(0), Ok(()));
        let sent = encoded.map(|_| Value::dictionary(described.clone()));
        if let Some(set) = set {
            let (key, value) = (Value::string("PixelAspectRatio"), Value::dictionary(set));
            guest.request(b"eset", 3, Vec::new(), |m| {
                m.property_list(names::PROPERTY_KEY, Some(&key));
                m.property_list(names::PROPERTY_VALUE, Some(&value));
            });
            assert_eq!(status_of(&guest.next_of(b"eset").1), Some(0));
        }
        guest.started(64, 48);
        guest.frame(0, 7, None);
        assert_eq!(guest.describe().get("CVPixelAspectRatio"), sent.as_ref());
        let opened = guest.calls.lock().opened[0].settings.sample_aspect_ratio;
        assert_eq!(opened, encoded);
        let description = (guest.emitted().1)
            .and_then(|sample| sample.format_description)
            .and_then(|description| description.extensions)
            .expect("the first sample's description");
        let ratio = (description.into_iter())
            .find(|(key, _)| key == "CVPixelAspectRatio")
            .map(|(_, value)| value);
        let described = described
            .map(|(key, value)| (key.to_owned(), SerializedValue::PropertyList(value)))
            .to_vec();
        assert_eq!(ratio, Some(SerializedValue::Dictionary(described)));
    }
}

#[test]
fn later_samples_carry_no_description_and_are_marked_not_sync() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    guest.started(64, 48);
    guest.frame(0, 7, None);
    guest.describe();
    guest.emitted();
    guest.next_of(b"efrm");
    guest.next_release();
    guest.frame(1, 8, None);
    let (_, sample) = guest.emitted();
    let sample = sample.unwrap();
    assert_eq!(sample.format_description, None);
    assert_eq!(
        sample.sample_attachments,
        Some(vec![SerializedValue::Dictionary(vec![
            ("NotSync".to_owned(), yes_no(true)),
            ("DependsOnOthers".to_owned(), yes_no(true)),
        ])])
    );
    guest.next_of(b"efrm");
    assert_eq!(guest.next_release(), vec![8]);
}

/// A picture no other predicts from is said so, as a Mac's encoder says it, so that a player or
/// an editor may drop it; one that others may predict from says nothing.
#[test]
fn a_sample_no_other_depends_on_is_marked_so() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    guest.started(64, 48);
    guest.frame(0, 7, None);
    guest.describe();
    guest.emitted();
    guest.next_of(b"efrm");
    assert_eq!(guest.next_release(), [7]);
    guest.script.lock().extend([Step::Disposable]);
    guest.frame(1, 8, None);
    let (_, sample) = guest.emitted();
    assert_eq!(
        sample.unwrap().sample_attachments,
        Some(vec![SerializedValue::Dictionary(vec![
            ("NotSync".to_owned(), yes_no(true)),
            ("DependsOnOthers".to_owned(), yes_no(true)),
            ("IsDependedOnByOthers".to_owned(), yes_no(false)),
        ])])
    );
}

#[test]
fn a_long_sample_goes_in_fragments_that_read_back_whole() {
    let guest = Guest::new(Mode::AtOnce(40_000), Ok(()));
    guest.started(64, 48);
    guest.frame(0, 7, None);
    guest.describe();
    let (_, sample) = guest.emitted();
    let data = sample.unwrap().data.unwrap();
    assert_eq!(data.len(), 40_000);
    assert_eq!(&data[..6], &SLICE);
    guest.next_of(b"efrm");
    assert_eq!(guest.next_release(), vec![7]);
}

/// The guest's kext keeps every fragment of the longest sample sent, and 200 messages beside it,
/// where the app has read none: past what it keeps it drops them, and the sample would reach the
/// app with a hole.
#[test]
fn the_guests_kext_keeps_every_fragment_of_the_longest_sample() {
    let routes = include_str!("../../../../../guest/kext/src/RgfxVtRoutes.hpp");
    let kept: usize = (routes.split_once("constexpr uint32_t kRgfxVtPendingMax = "))
        .and_then(|(_, rest)| rest.split_once(';'))
        .and_then(|(number, _)| number.parse().ok())
        .expect("the kext's constant");
    let mut writer = MessageWriter::new(
        names::EMIT_ENCODED_FRAME,
        MessageFlags::HOST_EXPECTS_REPLY,
        Some(GuestUuid([0; 16])),
        1,
    );
    let sample = [0; HOST_MESSAGE_MAX];
    let rest = writer.sample_buffer_with_limit(names::SAMPLE_BUFFER, HOST_MESSAGE_MAX, &sample);
    let fragments = ENCODED_FRAME_MAX.div_ceil(sample.len() - rest.len());
    // The first carries the frame's number and status too, so one more.
    assert!(
        fragments + 1 + 200 <= kept,
        "{fragments} fragments, {kept} kept"
    );
}

/// A sample past what the guest's kext keeps is not sent: its frame is emitted with
/// `kVTVideoEncoderMalfunctionErr`, which the app is told, and no sample. The next frame's goes,
/// with the stream's format description, which the first did not deliver.
#[test]
fn a_sample_too_long_for_the_guest_is_emitted_as_an_error() {
    let guest = Guest::new(Mode::AtOnce(ENCODED_FRAME_MAX), Ok(()));
    guest.started(64, 48);
    guest.frame(0, 7, None);
    guest.describe();
    let (emitted, sample) = guest.emitted();
    assert_eq!(status_of(&emitted), Some(status::VIDEO_ENCODER_MALFUNCTION));
    assert_eq!(sample, None);
    guest.next_of(b"efrm");
    assert_eq!(guest.next_release(), [7]);
    guest.script.lock().extend([Step::Sample]);
    guest.frame(1, 8, None);
    let (emitted, sample) = guest.emitted();
    assert_eq!(status_of(&emitted), Some(0));
    let sample = sample.expect("a sample");
    assert_eq!(sample.data.as_deref(), Some(&SLICE[..]));
    assert!(sample.format_description.is_some());
}

#[test]
fn frames_the_encoder_holds_are_emitted_at_complete_and_a_lost_one_with_an_error() {
    let guest = Guest::new(Mode::Hold, Ok(()));
    guest.started(64, 48);
    for frame in 0..3 {
        guest.frame(frame, 10 + frame as u64, None);
        let (_, reply) = guest.next_of(b"efrm");
        assert_eq!(status_of(&reply), Some(0));
    }
    guest.request(b"ecfr", 9, Vec::new(), |m| {
        m.time(names::PRESENTATION_TIME, MediaTime::INVALID);
    });
    guest.describe();
    for frame in 0..2 {
        let (emitted, sample) = guest.emitted();
        assert_eq!(
            Message::parse(&emitted).unwrap().s64(names::FRAME).unwrap(),
            Some(frame)
        );
        assert!(sample.is_some());
        assert_eq!(guest.next_release(), vec![10 + frame as u64]);
    }
    let (lost, sample) = guest.emitted();
    assert_eq!(
        Message::parse(&lost).unwrap().s64(names::FRAME).unwrap(),
        Some(2)
    );
    assert_eq!(status_of(&lost), Some(status::VIDEO_ENCODER_MALFUNCTION));
    assert!(sample.is_none());
    assert_eq!(guest.next_release(), vec![12]);
    let (_, reply) = guest.next_of(b"ecfr");
    assert_eq!(status_of(&reply), Some(0));
}

/// Frames an encoder has under way as their `efrm`s are answered come out by themselves, with no
/// further message of the guest's: each emitted in the encoder's order with its own result, an
/// error on the second its status and no sample while the frames beside it have theirs, and each
/// frame's surface goes back as it is emitted, not before.
#[test]
fn three_frames_under_way_come_out_in_order_each_with_its_own_result() {
    let guest = Guest::new(Mode::Hold, Ok(()));
    guest.started(64, 48);
    for frame in 0..3 {
        guest.frame(frame, 10 + frame as u64, None);
        let (_, reply) = guest.next_of(b"efrm");
        assert_eq!(status_of(&reply), Some(0));
    }
    assert!(guest.quiet(), "nothing out, so nothing goes back");

    let failed = status::VIDEO_ENCODER_MALFUNCTION;
    guest
        .coming
        .come([Step::Sample, Step::Failed(failed), Step::Sample]);
    guest.describe();
    for (frame, status) in [(0, 0), (1, failed), (2, 0)] {
        let (emitted, sample) = guest.emitted();
        let message = Message::parse(&emitted).unwrap();
        assert_eq!(message.s64(names::FRAME).unwrap(), Some(frame));
        assert_eq!(status_of(&emitted), Some(status), "frame {frame}'s own");
        assert_eq!(sample.is_some(), status == 0, "frame {frame}'s sample");
        assert_eq!(guest.next_release(), vec![10 + frame as u64]);
    }

    guest.request(b"ecfr", 9, Vec::new(), |m| {
        m.time(names::PRESENTATION_TIME, MediaTime::INVALID);
    });
    let (_, reply) = guest.next_of(b"ecfr");
    assert_eq!(status_of(&reply), Some(0), "none was left to complete");
    assert!(guest.quiet());
}

/// A session invalidated with frames under way drops its encoder, then gives their surfaces back
/// in one `rels`, then answers; and what still rings for the encoder gone, the session's own
/// thread or another's, reaches nobody, the session closed or not.
#[test]
fn an_invalidate_with_frames_under_way_ends_the_encoder_before_their_surfaces_go() {
    let guest = Guest::new(Mode::Hold, Ok(()));
    guest.started(64, 48);
    let seen = Arc::<Mutex<Vec<usize>>>::default();
    for frame in 0..3 {
        let surface = Watching {
            id: 20 + frame as u64,
            dropped: Arc::clone(&guest.dropped),
            seen: Arc::clone(&seen),
        };
        guest.request(b"efrm", 100, vec![Arc::new(surface)], |m| {
            m.s64(names::FRAME, frame);
            m.time(names::PRESENTATION_TIME, time(frame, 30));
        });
        guest.next_of(b"efrm");
    }
    guest.request(b"einv", 9, Vec::new(), |_| {});
    assert_eq!(guest.next_release(), vec![20, 21, 22]);
    assert_eq!(*seen.lock(), [1, 1, 1], "each let go of past the encoder");
    let (_, reply) = guest.next_of(b"einv");
    assert_eq!(status_of(&reply), Some(0));

    guest.coming.come([Step::Sample]);
    assert!(guest.quiet(), "a ring for no encoder");
    guest.request(b"-uui", 10, Vec::new(), |_| {});
    guest.coming.come([Step::Sample]);
    assert!(guest.quiet(), "a ring for no session");
}

/// A start whose encoder takes long to open is answered before the guest gives it up, once the
/// guest has its source buffers' attributes, and answered once: the frames then wait for the
/// encoder, and where it is refused they are answered as with none.
#[test]
fn a_start_is_answered_before_an_encoder_that_opens_late() {
    for opens in [status::NO_ERROR, status::PARAMETER] {
        let guest = Guest::new(Mode::AtOnce(0), Ok(()));
        let (reached, at_open) = mpsc::channel();
        let (open, opened) = mpsc::channel();
        *guest.late.lock() = Some((reached, opened));
        guest.start(64, 48);
        let (epba, _) = guest.next_of(b"Epba");
        guest.answer(&epba, 0, |_| {});
        at_open.recv_timeout(NO_HANG).expect("the encoder's open");
        assert!(guest.quiet(), "answered while the encoder may open in time");
        guest.time.advance(asks::ANSWERED_SOON);
        let (_, reply) = guest.next_of(b"esta");
        assert_eq!(status_of(&reply), Some(0));
        guest.time.advance(asks::REPLY_WITHIN);
        guest.frame(0, 7, None);
        open.send(opens).unwrap();
        if opens == status::NO_ERROR {
            guest.describe();
            assert_eq!(status_of(&guest.emitted().0), Some(0));
            assert_eq!(guest.read(), vec![7]);
        } else {
            assert_eq!(guest.next_release(), vec![7]);
            let (_, reply) = guest.next_of(b"efrm");
            assert_eq!(status_of(&reply), Some(status::INVALID_SESSION));
            assert!(guest.quiet());
        }
    }
}

#[test]
fn a_frame_before_the_start_is_an_invalid_session_and_its_surface_goes() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    guest.frame(0, 7, None);
    assert_eq!(guest.next_release(), vec![7]);
    let (_, reply) = guest.next_of(b"efrm");
    assert_eq!(status_of(&reply), Some(status::INVALID_SESSION));
    assert!(guest.quiet());
}

#[test]
fn an_invalidate_lets_go_of_the_frames_the_encoder_holds() {
    let guest = Guest::new(Mode::Hold, Ok(()));
    guest.started(64, 48);
    for frame in 0..2 {
        guest.frame(frame, 20 + frame as u64, None);
        guest.next_of(b"efrm");
    }
    guest.request(b"einv", 9, Vec::new(), |_| {});
    assert_eq!(guest.next_release(), vec![20, 21]);
    let (_, reply) = guest.next_of(b"einv");
    assert_eq!(status_of(&reply), Some(0));
}

/// The surfaces of the frames an encoder holds go back though the guest closes the session
/// (`-uui`, which the kext sends for a client that died), in one `rels`, and nothing else of the
/// session reaches the guest: the kext holds a lend until its `rels`, whatever became of the
/// client.
#[test]
fn a_session_the_guest_closes_gives_back_the_frames_the_encoder_holds() {
    let guest = Guest::new(Mode::Hold, Ok(()));
    guest.started(64, 48);
    for frame in 0..2 {
        guest.frame(frame, 20 + frame as u64, None);
        guest.next_of(b"efrm");
    }
    let answer = guest.request(b"-uui", 9, Vec::new(), |_| {});
    assert_eq!(answer.status, 0, "the close is taken");
    assert_eq!(guest.next_release(), [20, 21]);
    assert!(guest.quiet(), "nothing else of the closed session");
}

/// The device's reset ends a session whose frame is encoding ([`Host::end_sessions`]): the
/// reset's wait ([`Host::sessions_left`]) does not end while that encode may still read the
/// guest's surface, and ends once it has. Past the wait nothing of the session reads the guest's
/// memory or reaches the guest: the frame the guest sent behind it is never encoded, however
/// long after, its encoder is dropped, and the session's UUID is answered as one with none.
#[test]
fn a_reset_waits_for_the_read_in_hand_and_no_session_reads_past_it() {
    let (guest, held) = Guest::gated(Mode::AtOnce(0));
    guest.started(64, 48);
    guest.frame(0, 30, None);
    let first = (held.recv_timeout(NO_HANG)).expect("the first frame's encode holds");
    guest.frame(1, 31, None);

    guest.host.end_sessions();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        guest.host.sessions_left(Duration::ZERO),
        1,
        "an encode in hand may still read"
    );
    assert!(guest.read().is_empty());
    // The gate goes too: a second encode, were it to come, would not hold the session's thread.
    drop((held, first));
    assert!(guest.host.sessions_end_within(NO_HANG));
    assert_eq!(
        guest.read(),
        [30],
        "the encode in hand, before the wait ended"
    );
    assert_eq!(guest.dropped.load(Ordering::SeqCst), 1, "its encoder");
    assert!(
        guest.quiet(),
        "nothing reaches the guest from the ended session"
    );
    assert_eq!(guest.read(), [30], "the frame behind it, never");

    let answer = guest.request(b"efrm", 202, vec![Arc::new(Surface(32))], |_| {});
    assert_eq!(answer.status, status::SESSION_NOT_FOUND);
    assert_eq!(guest.next_release(), vec![32]);
}

/// A frame of the number of one the encoder holds takes its place: the one held gives back its
/// surface at once, and the new one's goes with the rest at the invalidate.
#[test]
fn a_frame_of_a_held_frames_number_gives_back_the_held_ones_surface() {
    let guest = Guest::new(Mode::Hold, Ok(()));
    guest.started(64, 48);
    guest.frame(0, 30, None);
    guest.next_of(b"efrm");
    guest.frame(0, 31, None);
    assert_eq!(
        guest.next_release(),
        vec![30],
        "the held frame's surface goes back"
    );
    let (_, reply) = guest.next_of(b"efrm");
    assert_eq!(status_of(&reply), Some(0));
    guest.request(b"einv", 9, Vec::new(), |_| {});
    assert_eq!(guest.next_release(), vec![31]);
    guest.next_of(b"einv");
    assert!(guest.quiet());
}

#[test]
fn a_set_reaches_the_running_encoder_and_a_refused_one_is_undone() {
    let guest = Guest::new(Mode::AtOnce(0), Err(status::PARAMETER));
    let set = |key: &str, value: Value| {
        guest.request(b"eset", 3, Vec::new(), |m| {
            m.property_list(names::PROPERTY_KEY, Some(&Value::string(key)));
            m.property_list(names::PROPERTY_VALUE, Some(&value));
        });
        status_of(&guest.next_of(b"eset").1)
    };
    let copy = |key: &str| {
        guest.request(b"ecop", 4, Vec::new(), |m| {
            m.property_list(names::PROPERTY_KEY, Some(&Value::string(key)));
        });
        plist_of(&guest.next_of(b"ecop").1, names::PROPERTY_VALUE)
    };
    assert_eq!(
        set("AverageBitRate", Value::Integer(1_000_000)),
        Some(0),
        "before the start"
    );
    guest.started(64, 48);
    assert_eq!(
        guest.calls.lock().opened[0].settings.rate_control,
        crate::codec::encode::RateControl::VariableBitRate {
            average_bits_per_second: 1_000_000,
            peak_bits_per_second: 1_500_000,
        }
    );
    assert_eq!(
        set("AverageBitRate", Value::Integer(2_000_000)),
        Some(status::PARAMETER)
    );
    assert_eq!(guest.calls.lock().reconfigured.len(), 1);
    assert_eq!(
        copy("AverageBitRate"),
        Value::Integer(1_000_000),
        "the set was undone"
    );
    assert_eq!(
        copy("UsingHardwareAcceleratedVideoEncoder"),
        Value::Boolean(true)
    );
    guest.request(b"eset", 5, Vec::new(), |m| {
        m.property_list(names::PROPERTY_KEY, Some(&Value::string(PARAVIRTUALIZED)));
        m.property_list(names::PROPERTY_VALUE, Some(&Value::Boolean(false)));
    });
    assert!(guest.quiet(), "the guest's own property gets no reply");
}

/// Each message the session cannot read is counted on its link ([`MESSAGE_UNREAD`]): two sets
/// with no key and one whose key is no string. So is each set the running encoder cannot take
/// ([`ENCODER_PROPERTY_REFUSED`]).
#[test]
fn unread_messages_and_refused_sets_are_counted_on_the_link() {
    let guest = Guest::new(Mode::AtOnce(0), Err(status::PARAMETER));
    for key in [None, None, Some(Value::Integer(5))] {
        guest.request(b"eset", 3, Vec::new(), |m| {
            if let Some(key) = &key {
                m.property_list(names::PROPERTY_KEY, Some(key));
            }
        });
    }
    guest.started(64, 48);
    assert_eq!(*guest.counted.lock(), [MESSAGE_UNREAD; 3]);
    guest.request(b"eset", 4, Vec::new(), |m| {
        m.property_list(names::PROPERTY_KEY, Some(&Value::string("AverageBitRate")));
        m.property_list(names::PROPERTY_VALUE, Some(&Value::Integer(2_000_000)));
    });
    let (_, refused) = guest.next_of(b"eset");
    assert_eq!(status_of(&refused), Some(status::PARAMETER));
    let want = [
        MESSAGE_UNREAD,
        MESSAGE_UNREAD,
        MESSAGE_UNREAD,
        ENCODER_PROPERTY_REFUSED,
    ];
    assert_eq!(*guest.counted.lock(), want);
}

#[test]
fn a_create_takes_the_listed_id_or_none_and_refuses_another() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    assert_eq!(guest.create(Some(LISTED)), 0);
    assert_eq!(guest.create(None), 0);
    for other in [
        "com.apple.videotoolbox.videoencoder.ave.hevc",
        "reims-vgpu-video.videoencoder.avc",
        "another.encoder",
    ] {
        assert_eq!(
            guest.create(Some(other)),
            status::COULD_NOT_FIND_VIDEO_ENCODER,
            "{other}"
        );
    }
}

#[test]
fn the_encoder_list_names_each_encoder_and_none_without_a_backend() {
    let guest = Guest::new(Mode::AtOnce(0), Ok(()));
    let answer = guest.request(b"encs", 1, Vec::new(), |m| {
        m.u32(names::VERSION, 6);
    });
    assert_eq!(
        plist_of(&answer.replies[0], names::ENCODERS),
        Value::Array(vec![Value::dictionary([
            (
                "VTCodecType",
                Value::Integer(i64::from(u32::from_be_bytes(*b"avc1")))
            ),
            ("VTRating", Value::Integer(400)),
            ("VTCodecName", Value::string("H.264")),
            (
                "CMClassImplementationName",
                Value::string("reims-vgpu-video Encoder - AVC")
            ),
            ("CMClassImplementationID", Value::string(LISTED)),
        ])])
    );
    assert!(Host::new(Vec::new()).encoders().is_empty());
}

#[test]
fn times_go_onto_the_backends_clock_and_back() {
    assert_eq!(to_ticks(time(1, 30)), Some(3000));
    assert_eq!(to_ticks(time(1001, 30_000)), Some(3003));
    assert_eq!(to_ticks(time(1, 1_000_000_000)), Some(0));
    assert_eq!(to_ticks(MediaTime::INVALID), None);
    assert_eq!(from_ticks(3003, 30_000), time(1001, 30_000));
    assert_eq!(from_ticks(3000, 0), time(3000, 90_000));
}
