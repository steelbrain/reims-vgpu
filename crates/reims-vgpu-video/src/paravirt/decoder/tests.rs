//! A decoder session driven as the guest's VideoToolbox drives it, on a backend that records what
//! it is given. Every stream here is written by hand: an H.264 SPS and PPS of a 64x48 baseline
//! stream, their `avcC`, and slices of a few bytes, which the fake backend never decodes.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use super::*;
use crate::codec::hevc::tests::BitWriter;
use crate::core::runtime::StdRuntime;
use crate::core::runtime::virtual_time::VirtualRuntime;
use crate::core::sync::Mutex;
use crate::paravirt::host::Decoder;
use crate::paravirt::image_description::tests::hand_written;
use crate::paravirt::message::read_header;
use crate::paravirt::sample_buffer::tests::one_sample;
use crate::paravirt::session::surface_release;
use crate::paravirt::{Answer, Host, MESSAGE_UNREAD, plist};

/// A save of a VM whose guest has a session open, and its load.
mod saves;

/// How long a test waits for what the host is to do: a guard against a hang alone, which a machine
/// busy with a whole check does not reach.
const NO_HANG: Duration = Duration::from_secs(60);

/// A 64x48 baseline SPS (`profile_idc` 66, level 3.0): `frame_mbs_only_flag` 1, no VUI.
const SPS: [u8; 7] = [0x67, 66, 0, 30, 0xf4, 0x23, 0xc8];
/// The same with `frame_mbs_only_flag` 0 and `mb_adaptive_frame_field_flag` 0.
const INTERLACED_SPS: [u8; 7] = [0x67, 66, 0, 30, 0xf4, 0x23, 0x24];
const PPS: [u8; 4] = [0x68, 0xce, 0x38, 0x80];
/// An IDR slice's first bytes, after its 4-byte length.
const SAMPLE: [u8; 6] = [0, 0, 0, 2, 0x65, 0x88];

/// An `avcC` of `sps` and [`PPS`] with NAL unit lengths of `length_size` bytes.
fn avcc(sps: &[u8], length_size: u8) -> Vec<u8> {
    let mut record = vec![1, 66, 0, 30, 0xfc | (length_size - 1), 0xe1];
    record.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    record.extend_from_slice(sps);
    record.push(1);
    record.extend_from_slice(&(PPS.len() as u16).to_be_bytes());
    record.extend_from_slice(&PPS);
    record
}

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

/// What the fake backend's decoders were given: the parameter sets, the access unit and the
/// output's ID, a decode each.
type Calls = Arc<Mutex<Vec<(Vec<u8>, Vec<u8>, u64)>>>;

/// The regions the fake backend's decoders landed tiles in, a tile each.
type Regions = Arc<Mutex<Vec<TileRegion>>>;

/// What the fake backend's decoders answer their next decodes, in order, before their `result`.
type Script = Arc<Mutex<std::collections::VecDeque<Result<Decoded, OsStatus>>>>;

struct FakeBackend {
    calls: Calls,
    regions: Regions,
    result: Result<Decoded, OsStatus>,
    tiles: Option<TileLimits>,
    /// The status its decoders' first decode fails with, where it fails; `result` after it.
    first_fails: Option<OsStatus>,
    /// The opens it refuses next, each with [`REFUSED_OPEN`].
    fail_opens: Arc<Mutex<usize>>,
    /// Where its decoders hold each decode before it writes anything.
    gate: Option<Gate>,
    /// How many of its decoders were dropped.
    dropped: Arc<AtomicUsize>,
    /// What its decoders answer their next decodes.
    script: Script,
}

/// Where a fake decoder holds each decode before it writes its output ([`FakeDecoder::hold`]): it
/// says on `entered` that it holds one, then waits for a release on `release`.
#[derive(Clone)]
struct Gate {
    entered: Arc<Mutex<mpsc::Sender<()>>>,
    release: Arc<Mutex<mpsc::Receiver<()>>>,
}

/// The test's side of a [`Gate`]: a decode's hold heard, and its release.
struct Held {
    entered: mpsc::Receiver<()>,
    release: mpsc::Sender<()>,
}

/// A gate, and the test's side of it.
fn gate() -> (Gate, Held) {
    let (entered, heard) = mpsc::channel();
    let (released, release) = mpsc::channel();
    let gate = Gate {
        entered: Arc::new(Mutex::new(entered)),
        release: Arc::new(Mutex::new(release)),
    };
    let held = Held {
        entered: heard,
        release: released,
    };
    (gate, held)
}

/// What the fake backend refuses an open with (`FakeBackend::fail_opens`): not the status a
/// decode with no decoder fails with.
const REFUSED_OPEN: OsStatus = status::COULD_NOT_FIND_VIDEO_DECODER;

struct FakeDecoder {
    calls: Calls,
    regions: Regions,
    result: Result<Decoded, OsStatus>,
    tiles: Option<TileLimits>,
    first_fails: Option<OsStatus>,
    gate: Option<Gate>,
    dropped: Arc<AtomicUsize>,
    script: Script,
}

impl FakeDecoder {
    /// Holds a decode at the gate, where there is one, before it writes anything.
    fn hold(&self) {
        if let Some(gate) = &self.gate {
            let _ = gate.entered.lock().send(());
            let _ = gate.release.lock().recv();
        }
    }
}

impl Drop for FakeDecoder {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

impl FakeBackend {
    /// One whose decoders land every picture, and no tiles, recording what no test reads.
    fn landing() -> Self {
        Self {
            calls: Calls::default(),
            regions: Regions::default(),
            result: Ok(Decoded::Landed(LandedBy::Hardware)),
            tiles: None,
            first_fails: None,
            fail_opens: Arc::default(),
            gate: None,
            dropped: Arc::default(),
            script: Script::default(),
        }
    }
}

impl Backend for FakeBackend {
    fn open(&self, _config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        let mut fail_opens = self.fail_opens.lock();
        if *fail_opens > 0 {
            *fail_opens -= 1;
            return Err(REFUSED_OPEN);
        }
        Ok(Box::new(FakeDecoder {
            calls: Arc::clone(&self.calls),
            regions: Arc::clone(&self.regions),
            result: self.result,
            tiles: self.tiles,
            first_fails: self.first_fails,
            gate: self.gate.clone(),
            dropped: Arc::clone(&self.dropped),
            script: Arc::clone(&self.script),
        }))
    }
}

/// A fake backend whose arm decodes the range extensions' streams (4:2:0, 4:2:2 and 4:4:4 at 8,
/// 10 and 12 bits) as well as Main's and Main 10's.
struct RangeExtensions(FakeBackend);

impl Backend for RangeExtensions {
    fn open(&self, config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        self.0.open(config)
    }

    fn declines(&self, stream: &Stream) -> Option<String> {
        (!matches!(stream.chroma_format_idc, 1..=3))
            .then(|| "the arm decodes 4:2:0, 4:2:2 and 4:4:4 pictures alone".to_owned())
    }
}

/// A fake backend that asks its output buffers in the pictures' own alignments
/// ([`OutputAlignment::PICTURES_OWN`]), as VideoToolbox's arm on a Mac host does.
struct PicturesOwn(FakeBackend);

impl Backend for PicturesOwn {
    fn open(&self, config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        self.0.open(config)
    }

    fn output_alignment(&self, _: u32, _: u32, _: u32) -> OutputAlignment {
        OutputAlignment::PICTURES_OWN
    }

    fn tile_alignment(&self) -> OutputAlignment {
        OutputAlignment::PICTURES_OWN
    }
}

impl BackendDecoder for FakeDecoder {
    fn decode(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
    ) -> Result<Decoded, DecodeError> {
        self.hold();
        self.calls
            .lock()
            .push((parameter_sets.to_vec(), access_unit.to_vec(), output.id()));
        if let Some(scripted) = self.script.lock().pop_front() {
            return scripted.map_err(DecodeError::Taken);
        }
        match self.first_fails.take() {
            Some(status) => Err(DecodeError::Taken(status)),
            None => self.result.map_err(DecodeError::Taken),
        }
    }

    fn forget_pictures(&mut self) {}

    fn tile_limits(&self) -> Option<TileLimits> {
        self.tiles
    }

    fn decode_tile(
        &mut self,
        parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
        region: TileRegion,
    ) -> Result<Decoded, DecodeError> {
        if self.tiles.is_none() {
            return Err(DecodeError::Untaken(status::UNIMPLEMENTED));
        }
        self.regions.lock().push(region);
        self.decode(parameter_sets, access_unit, output)
    }
}

/// The guest's side of one session: the host, the messages it sent, and the session's UUID.
struct Guest {
    host: Host,
    link: Arc<dyn Link>,
    sent: mpsc::Receiver<Vec<u8>>,
    uuid: GuestUuid,
    calls: Calls,
    regions: Regions,
    /// The opens the backend refuses next ([`FakeBackend::fail_opens`]).
    fail_opens: Arc<Mutex<usize>>,
    /// How many of the backend's decoders were dropped.
    dropped: Arc<AtomicUsize>,
    /// The session's codec, as its descriptions name it.
    codec: [u8; 4],
    /// The codes the session counted on its link.
    counted: Counted,
    /// What the backend's decoders answer their next decodes.
    script: Script,
}

impl Guest {
    fn new(result: Result<Decoded, OsStatus>) -> Self {
        Self::with_tiles(result, None)
    }

    /// A session on a backend whose decoders decode `tiles`.
    fn with_tiles(result: Result<Decoded, OsStatus>, tiles: Option<TileLimits>) -> Self {
        Self::of(Codec::H264, result, tiles)
    }

    /// A session of `codec` on a backend whose decoders decode `tiles`.
    fn of(codec: Codec, result: Result<Decoded, OsStatus>, tiles: Option<TileLimits>) -> Self {
        Self::on(codec, result, tiles, false)
    }

    /// [`Guest::of`], on an arm that decodes the range extensions' streams too where
    /// `range_extensions`.
    fn on(
        codec: Codec,
        result: Result<Decoded, OsStatus>,
        tiles: Option<TileLimits>,
        range_extensions: bool,
    ) -> Self {
        Self::failing_first(codec, result, tiles, range_extensions, None)
    }

    /// [`Guest::on`], on an arm whose decoders' first decode fails with `first_fails`, where
    /// given.
    fn failing_first(
        codec: Codec,
        result: Result<Decoded, OsStatus>,
        tiles: Option<TileLimits>,
        range_extensions: bool,
        first_fails: Option<OsStatus>,
    ) -> Self {
        let arm: fn(FakeBackend) -> Arc<dyn Backend> = if range_extensions {
            |fake| Arc::new(RangeExtensions(fake))
        } else {
            |fake| Arc::new(fake)
        };
        Self::built(codec, result, tiles, arm, first_fails, None)
    }

    /// An H.264 session whose decoders land every picture and decode `tiles`, on an arm that
    /// asks its output buffers in the pictures' own alignments ([`PicturesOwn`]).
    fn in_pictures_own_alignment(tiles: Option<TileLimits>) -> Self {
        let arm: fn(FakeBackend) -> Arc<dyn Backend> = |fake| Arc::new(PicturesOwn(fake));
        Self::built(
            Codec::H264,
            Ok(Decoded::Landed(LandedBy::Hardware)),
            tiles,
            arm,
            None,
            None,
        )
    }

    /// An H.264 session whose decoders land every picture and decode `tiles`, each decode held
    /// at a gate before it writes: the test's side of the gate with it.
    fn gated(tiles: Option<TileLimits>) -> (Self, Held) {
        let (gate, held) = gate();
        let guest = Self::built(
            Codec::H264,
            Ok(Decoded::Landed(LandedBy::Hardware)),
            tiles,
            |fake| Arc::new(fake),
            None,
            Some(gate),
        );
        (guest, held)
    }

    /// [`Guest::failing_first`], on the arm `arm` makes of the fake backend, its decoders
    /// holding each decode at `gate`, where given.
    fn built(
        codec: Codec,
        result: Result<Decoded, OsStatus>,
        tiles: Option<TileLimits>,
        arm: impl FnOnce(FakeBackend) -> Arc<dyn Backend>,
        first_fails: Option<OsStatus>,
        gate: Option<Gate>,
    ) -> Self {
        let runtime = StdRuntime::shared();
        Self::built_on(codec, result, tiles, arm, first_fails, gate, runtime)
    }

    /// An H.264 session whose decoders land every picture, on virtual time.
    fn on_virtual_time() -> (Self, Arc<VirtualRuntime>) {
        let runtime = Arc::<VirtualRuntime>::default();
        let landed = Ok(Decoded::Landed(LandedBy::Hardware));
        let shared: Arc<dyn Runtime> = Arc::<VirtualRuntime>::clone(&runtime);
        let guest = Self::built_on(
            Codec::H264,
            landed,
            None,
            |fake| Arc::new(fake),
            None,
            None,
            shared,
        );
        (guest, runtime)
    }

    /// [`Guest::built`], its session's thread and waits on `runtime`.
    fn built_on(
        codec: Codec,
        result: Result<Decoded, OsStatus>,
        tiles: Option<TileLimits>,
        arm: impl FnOnce(FakeBackend) -> Arc<dyn Backend>,
        first_fails: Option<OsStatus>,
        gate: Option<Gate>,
        runtime: Arc<dyn Runtime>,
    ) -> Self {
        let guest = Self::unopened(codec, result, tiles, arm, first_fails, gate, runtime);
        guest.open();
        guest
    }

    /// Creates the session, as macOS 26's VideoToolbox does.
    fn open(&self) {
        self.open_as(6);
    }

    /// Creates the session, on the guest's protocol `version`.
    fn open_as(&self, version: u32) {
        let answer = self.send(
            b"+dec",
            MessageFlags::GUEST_EXPECTS_REPLY,
            1,
            Vec::new(),
            |m| {
                m.s32(names::CODEC, i32::from_be_bytes(self.codec));
                m.u32(names::VERSION, version);
            },
        );
        let reply = Message::parse(&answer.replies[0])
            .unwrap()
            .s32(names::ERROR)
            .unwrap();
        assert_eq!(reply, Some(0), "the create is taken");
    }

    /// [`Guest::built_on`], its session not created yet.
    fn unopened(
        codec: Codec,
        result: Result<Decoded, OsStatus>,
        tiles: Option<TileLimits>,
        arm: impl FnOnce(FakeBackend) -> Arc<dyn Backend>,
        first_fails: Option<OsStatus>,
        gate: Option<Gate>,
        runtime: Arc<dyn Runtime>,
    ) -> Self {
        let calls = Calls::default();
        let regions = Regions::default();
        let fail_opens = Arc::<Mutex<usize>>::default();
        let dropped = Arc::<AtomicUsize>::default();
        let script = Script::default();
        let fake = FakeBackend {
            calls: Arc::clone(&calls),
            regions: Arc::clone(&regions),
            result,
            tiles,
            first_fails,
            fail_opens: Arc::clone(&fail_opens),
            gate,
            dropped: Arc::clone(&dropped),
            script: Arc::clone(&script),
        };
        let backend = arm(fake);
        let (fourcc, profiles, max_level) = match codec {
            Codec::H264 => (*b"avc1", vec![66, 77, 100], 52),
            Codec::Hevc => (*b"hvc1", vec![1, 2, 3], 156),
            Codec::Av1 => (*b"av01", vec![0], 19),
            Codec::Vp9 => (*b"vp09", vec![0, 2], 62),
        };
        let decoders = vec![Decoder {
            codec,
            profiles,
            max_level,
        }];
        let (sender, sent) = mpsc::channel();
        let counted = Counted::default();
        Self {
            host: Host::with_backend(decoders, backend, runtime),
            link: Arc::new(FakeLink(Mutex::new(sender), Arc::clone(&counted))),
            sent,
            uuid: GuestUuid([0x5a; 16]),
            calls,
            regions,
            fail_opens,
            dropped,
            codec: fourcc,
            counted,
            script,
        }
    }

    /// Sends the session a message of `kind`.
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

    /// The next message the host sent.
    fn next(&self) -> Vec<u8> {
        self.sent
            .recv_timeout(NO_HANG)
            .expect("a message from the host")
    }

    /// The next message, which must be a `vtpv` message of `kind`, and its header.
    fn next_of(&self, kind: &[u8; 4]) -> (MessageHeader, Vec<u8>) {
        let bytes = self.next();
        let header = read_header(&bytes, 0).expect("a vtpv message");
        assert_eq!(header.message_type, FourCc::new(*kind), "{bytes:02x?}");
        (header, bytes)
    }

    /// Whether the host sent nothing more within a short wait.
    fn quiet(&self) -> bool {
        self.sent.recv_timeout(Duration::from_millis(200)).is_err()
    }

    /// Answers a host request with `,err` `status` and, for a `Dbuf`, a buffer of `uuid` on
    /// `surface`.
    fn answer(&self, request: &MessageHeader, status: OsStatus, buffer: Option<(GuestUuid, u64)>) {
        let surfaces: Vec<Arc<dyn LentSurface>> = buffer
            .map(|(_, id)| Arc::new(Surface(id)) as Arc<dyn LentSurface>)
            .into_iter()
            .collect();
        let kind = request.message_type.to_be_bytes();
        let answer = self.send(
            &kind,
            MessageFlags::REPLY_TO_HOST,
            request.reply_id,
            surfaces,
            |m| {
                m.s32(names::ERROR, status);
                if let Some((uuid, _)) = buffer {
                    m.uuid(names::PIXEL_BUFFER_UUID, uuid);
                }
            },
        );
        assert_eq!(answer.status, 0);
    }

    /// Starts the session on a 64x48 description of `record`.
    fn start(&self, record: &[u8]) {
        let description = hand_written(&self.codec, 64, 48, record);
        self.send(
            b"dsta",
            MessageFlags::GUEST_EXPECTS_REPLY,
            2,
            Vec::new(),
            |m| {
                m.image_description(names::FORMAT_DESCRIPTION, &description);
                m.s32(names::GUEST_POOL, 0);
            },
        );
    }

    /// Starts a tile session on a 64x48 description of `record`.
    fn start_tiles(&self, record: &[u8]) {
        let description = hand_written(&self.codec, 64, 48, record);
        self.send(
            b"dsts",
            MessageFlags::GUEST_EXPECTS_REPLY,
            3,
            Vec::new(),
            |m| {
                m.image_description(names::FORMAT_DESCRIPTION, &description);
            },
        );
    }

    /// Sends tile `tile`, its sample `sample`, landing the `size` columns and rows from `origin`
    /// at `at` of the surface `surface` it lends, the buffer `buffer`.
    fn tile(
        &self,
        tile: i64,
        (origin, size, at): ((i32, i32), (i32, i32), (i32, i32)),
        buffer: GuestUuid,
        surface: u64,
        sample: &[u8],
    ) {
        self.send(
            b"dtil",
            MessageFlags::GUEST_EXPECTS_REPLY,
            200 + tile as u64,
            vec![Arc::new(Surface(surface))],
            |m| {
                m.s64(names::TILE, tile);
                m.i32_pair(names::TILE_SOURCE_ORIGIN, ValueType::Point, origin);
                m.i32_pair(names::TILE_SOURCE_SIZE, ValueType::Size, size);
                m.uuid(names::PIXEL_BUFFER_UUID, buffer);
                m.i32_pair(names::TILE_OUTPUT_POINT, ValueType::Point, at);
                m.u32(names::DECODE_FLAGS, 1);
                m.sample_buffer_with_limit(names::SAMPLE_BUFFER, usize::MAX, sample);
            },
        );
    }

    /// Checks the host's `TDem` of tile `tile` with `status` and `buffer`, answers it, and checks
    /// that `surface` goes back and the `dtil` is answered noErr.
    fn tile_emitted(&self, tile: i64, status: OsStatus, buffer: GuestUuid, surface: u64) {
        let (tdem, emitted) = self.next_of(b"TDem");
        assert!(tdem.flags.contains(MessageFlags::HOST_EXPECTS_REPLY));
        let message = Message::parse(&emitted).unwrap();
        assert_eq!(message.s64(FourCc::new(*b",til")).unwrap(), Some(tile));
        assert_eq!(status_of(&emitted), Some(status));
        assert_eq!(info_of(&emitted), Some(0));
        assert_eq!(message.uuid(FourCc::new(*b",uui")).unwrap(), Some(buffer));
        self.answer(&tdem, 0, None);
        let (header, reply) = self.next_of(b"dtil");
        assert_eq!(header.reply_id, 200 + tile as u64);
        assert_eq!((status_of(&reply), info_of(&reply)), (Some(0), Some(0)));
        assert_eq!(
            self.next(),
            surface_release(&[surface]),
            "the surface goes back"
        );
    }

    /// Sends frame `frame` with `flags`, its sample `sample`.
    fn frame(&self, frame: i64, flags: u32, sample: &[u8]) {
        self.send(
            b"dfrm",
            MessageFlags::GUEST_EXPECTS_REPLY,
            100 + frame as u64,
            Vec::new(),
            |m| {
                m.s64(names::FRAME, frame);
                m.sample_buffer_with_limit(names::SAMPLE_BUFFER, usize::MAX, sample);
                m.u32(names::DECODE_FLAGS, flags);
            },
        );
    }
}

fn status_of(bytes: &[u8]) -> Option<i32> {
    Message::parse(bytes).unwrap().s32(names::ERROR).unwrap()
}

fn info_of(bytes: &[u8]) -> Option<u32> {
    Message::parse(bytes)
        .unwrap()
        .u32(names::INFO_FLAGS)
        .unwrap()
}

fn plist_of(bytes: &[u8], key: FourCc) -> Value {
    let message = Message::parse(bytes).unwrap();
    plist::decode(message.property_list_bytes(key).unwrap().unwrap()).unwrap()
}

fn annex_b_sets() -> Vec<u8> {
    let mut sets = START_CODE.to_vec();
    sets.extend_from_slice(&SPS);
    sets.extend_from_slice(&START_CODE);
    sets.extend_from_slice(&PPS);
    sets
}

#[test]
fn the_hand_written_spss_read_as_they_say() {
    assert!(H264Sps::parse(&SPS).unwrap().frame_mbs_only_flag);
    assert!(!H264Sps::parse(&INTERLACED_SPS).unwrap().frame_mbs_only_flag);
}

/// The row alignment `Dpba` asks, over a table of sizes and depths: the six the guest probe
/// measured, a 766-row stream, an odd height, and the least and largest the decoders offer. Each
/// is the least of 512 to 4096 at which the luma plane's rows are whole pages, so that the chroma
/// plane, on the page after them, lies whole rows after the luma, as iHD writes it, in rows of a
/// multiple of 256, as radeonsi imports them; and the memory it costs over the 64-byte rows
/// asked before is as the doc of [`output_row_alignment`] says.
#[test]
fn output_rows_are_the_least_alignment_that_makes_the_luma_whole_pages() {
    // (width, height, sample bytes, alignment, rows over the 64-byte rows' at most)
    let table: [(u32, u32, u32, u32, f64); 11] = [
        (1920, 1080, 1, 512, 1.07),
        (3840, 2160, 1, 512, 1.07),
        (1280, 720, 1, 512, 1.2),
        (1920, 1080, 2, 512, 1.07),
        (3840, 2160, 2, 512, 1.0),
        (1280, 720, 2, 512, 1.0),
        (1366, 766, 1, 1024, 1.46),
        (1366, 766, 2, 2048, 1.49),
        (1921, 1081, 1, 4096, 2.11),
        (64, 64, 1, 512, 8.0),
        (8192, 4352, 2, 512, 1.0),
    ];
    for (width, height, sample, alignment, most) in table {
        let what = format!("{width}x{height} at {sample} bytes a sample");
        let picked = output_row_alignment(width, height, sample);
        assert_eq!(picked, alignment, "{what}");
        let rows = u64::from(width * sample).next_multiple_of(u64::from(picked));
        assert!(rows.is_multiple_of(256), "{what}: rows of {rows}");
        assert!(
            (rows * u64::from(height)).is_multiple_of(4096),
            "{what}: the luma's rows are whole pages"
        );
        for less in OUTPUT_ROW_ALIGNMENTS.into_iter().filter(|&a| a < picked) {
            let rows = u64::from(width * sample).next_multiple_of(u64::from(less));
            assert!(
                !(rows * u64::from(height)).is_multiple_of(4096),
                "{what}: {less} would do"
            );
        }
        let before = u64::from(width * sample).next_multiple_of(64);
        let over = rows as f64 / before as f64;
        assert!(
            over <= most,
            "{what}: rows {over:.2} times the 64-byte rows'"
        );
    }
}

#[test]
fn a_start_sends_the_buffer_attributes_then_its_reply() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    let (_, dpba) = guest.next_of(b"Dpba");
    let attributes = plist_of(&dpba, names::PIXEL_BUFFER_ATTRIBUTES);
    assert_eq!(
        attributes.get("PixelFormatType"),
        Some(&Value::Array(vec![Value::Integer(0x3432_3076)])),
        "420v"
    );
    assert_eq!(attributes.get("Width"), Some(&Value::Integer(64)));
    assert_eq!(attributes.get("Height"), Some(&Value::Integer(48)));
    assert_eq!(
        attributes.get("IOSurfaceProperties"),
        Some(&Value::Dictionary(Vec::new()))
    );
    // Rows of 512 bytes and planes on a page: a layout the host's drivers write in place.
    assert_eq!(
        attributes.get("BytesPerRowAlignment"),
        Some(&Value::Integer(512))
    );
    assert_eq!(
        attributes.get("PlaneAlignment"),
        Some(&Value::Integer(4096))
    );
    let (header, reply) = guest.next_of(b"dsta");
    assert!(header.flags.contains(MessageFlags::REPLY_TO_GUEST));
    assert_eq!(status_of(&reply), Some(0));

    guest.start(&avcc(&SPS, 4));
    let (_, again) = guest.next_of(b"dsta");
    assert_eq!(
        status_of(&again),
        Some(status::VIDEO_DECODER_BAD_DATA),
        "a second start"
    );
}

/// Each message the session cannot read is counted on its link ([`MESSAGE_UNREAD`]), and carried
/// out no further: two starts with no format description, before one with it, which starts.
#[test]
fn each_message_the_session_cannot_read_is_counted_on_its_link() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    for _ in 0..2 {
        let flags = MessageFlags::GUEST_EXPECTS_REPLY;
        guest.send(b"dsta", flags, 2, Vec::new(), |_| {});
    }
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    let (_, reply) = guest.next_of(b"dsta");
    assert_eq!(status_of(&reply), Some(0), "the start with its description");
    assert_eq!(*guest.counted.lock(), [MESSAGE_UNREAD; 2]);
}

#[test]
fn a_start_on_a_record_no_decoder_here_takes_is_refused_without_attributes() {
    for (record, refused) in [
        (avcc(&SPS, 3), status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT),
        (avcc(&INTERLACED_SPS, 4), status::VIDEO_DECODER_MALFUNCTION),
        (vec![1, 2], status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT),
    ] {
        let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
        guest.start(&record);
        let (_, reply) = guest.next_of(b"dsta");
        assert_eq!(status_of(&reply), Some(refused));
        guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
        let (_, frame) = guest.next_of(b"dfrm");
        assert_eq!(
            status_of(&frame),
            Some(NO_DECODER),
            "no decoder after a refusal"
        );
        assert!(guest.quiet());
    }
}

#[test]
fn a_frame_lands_in_the_buffer_the_guest_lends_then_is_emitted_and_let_go() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let buffer = GuestUuid([0xb0; 16]);
    for frame in 0..2 {
        guest.frame(frame, 0, &one_sample(&SAMPLE, None, false));
        let (dbuf, request) = guest.next_of(b"Dbuf");
        assert!(dbuf.flags.contains(MessageFlags::HOST_EXPECTS_REPLY));
        assert_eq!(
            Message::parse(&request).unwrap().s64(names::FRAME).unwrap(),
            Some(frame)
        );
        guest.answer(&dbuf, 0, Some((buffer, 7)));
        let (demt, emitted) = guest.next_of(b"Demt");
        assert_eq!(status_of(&emitted), Some(0));
        assert_eq!(info_of(&emitted), Some(0));
        let message = Message::parse(&emitted).unwrap();
        assert_eq!(
            message.uuid(names::PIXEL_BUFFER_UUID).unwrap(),
            Some(buffer)
        );
        guest.answer(&demt, 0, None);
        assert_eq!(guest.next(), surface_release(&[7]), "the surface goes back");
        let (header, reply) = guest.next_of(b"dfrm");
        assert_eq!(header.reply_id, 100 + frame as u64);
        assert_eq!((status_of(&reply), info_of(&reply)), (Some(0), Some(0)));
    }
    let calls = guest.calls.lock();
    let mut au = START_CODE.to_vec();
    au.extend_from_slice(&[0x65, 0x88]);
    assert_eq!(
        calls[0],
        (annex_b_sets(), au.clone(), 7),
        "the record's sets go first"
    );
    assert_eq!(calls[1], (Vec::new(), au, 7), "once");
}

/// A frame whose decode fails gives the configuration's parameter sets back, as a tile's does:
/// the next frame's decode gets them again, so that an arm that makes its decoder from them at
/// its first decode (the Mac host's VideoToolbox arm) makes it at the next, and once a frame
/// lands they go no more.
#[test]
fn a_frame_that_does_not_decode_gives_its_parameter_sets_to_the_next() {
    let failed = status::VIDEO_DECODER_MALFUNCTION;
    let guest = Guest::failing_first(
        Codec::H264,
        Ok(Decoded::Landed(LandedBy::Hardware)),
        None,
        false,
        Some(failed),
    );
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let buffer = GuestUuid([3; 16]);
    for frame in 0..3 {
        guest.frame(frame, 0, &one_sample(&SAMPLE, None, false));
        let (dbuf, _) = guest.next_of(b"Dbuf");
        guest.answer(&dbuf, 0, Some((buffer, 7)));
        let (demt, emitted) = guest.next_of(b"Demt");
        let fails = frame == 0;
        let status = if fails { failed } else { 0 };
        assert_eq!(status_of(&emitted), Some(status), "frame {frame}");
        guest.answer(&demt, 0, None);
        if fails {
            guest.next_of(b"Dfub");
        }
        assert_eq!(guest.next(), surface_release(&[7]), "frame {frame}");
        guest.next_of(b"dfrm");
    }
    let calls = guest.calls.lock();
    let sets: Vec<&[u8]> = calls.iter().map(|(sets, _, _)| sets.as_slice()).collect();
    let all = annex_b_sets();
    assert_eq!(
        sets,
        [&all[..], &all[..], &[][..]],
        "the sets again after the failed decode, and once landed no more"
    );
}

#[test]
fn an_asynchronous_frame_is_answered_once_its_buffer_is_in_hand() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.frame(0, DECODE_ASYNCHRONOUSLY, &one_sample(&SAMPLE, None, false));
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, 0, Some((GuestUuid([1; 16]), 9)));
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(
        (status_of(&reply), info_of(&reply)),
        (Some(0), Some(INFO_ASYNCHRONOUS))
    );
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(info_of(&emitted), Some(INFO_ASYNCHRONOUS));
    guest.answer(&demt, 0, None);
    assert_eq!(guest.next(), surface_release(&[9]));
    assert!(guest.quiet());
}

#[test]
fn a_frame_that_does_not_decode_is_emitted_without_its_buffer() {
    let guest = Guest::new(Err(status::VIDEO_DECODER_BAD_DATA));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let buffer = GuestUuid([2; 16]);
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, 0, Some((buffer, 11)));
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(status_of(&emitted), Some(status::VIDEO_DECODER_BAD_DATA));
    assert_eq!(
        Message::parse(&emitted)
            .unwrap()
            .uuid(names::PIXEL_BUFFER_UUID)
            .unwrap(),
        None
    );
    guest.answer(&demt, 0, None);
    let (_, unused) = guest.next_of(b"Dfub");
    assert_eq!(
        Message::parse(&unused)
            .unwrap()
            .uuid_array(names::PIXEL_BUFFER_UUIDS)
            .unwrap(),
        Some(vec![buffer])
    );
    assert_eq!(guest.next(), surface_release(&[11]));
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(
        status_of(&reply),
        Some(0),
        "the dfrm itself is answered noErr"
    );
}

/// Sends the session of `guest`, on `time`, a frame, and moves the clock `later` on once its
/// thread waits for the frame's buffer: the frame's `Dbuf`, with the thread past its next look at
/// the clock, or the session's next message on its way.
fn a_buffer_asked(guest: &Guest, time: &VirtualRuntime, later: Duration) -> MessageHeader {
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let before = time.looks();
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    let (dbuf, _) = guest.next_of(b"Dbuf");
    assert!(
        time.wait_for_looks(before + 1, NO_HANG, || false),
        "the session waits for its buffer"
    );
    time.advance(later);
    let moved = time.looks();
    time.wait_for_looks(moved + 2, Duration::from_millis(200), || false);
    dbuf
}

/// A guest slow to lend a frame's buffer has the frame all the same: one lent 2 s after its
/// `Dbuf`, as an arm64 guest under TCG lends a 3840x2160 10-bit frame's, takes the picture.
/// Under a wait of 1.1 s the guest was sent that frame's failure instead.
#[test]
fn a_frame_whose_buffer_the_guest_lends_after_2_s_lands_in_it() {
    let (guest, time) = Guest::on_virtual_time();
    let dbuf = a_buffer_asked(&guest, &time, Duration::from_secs(2));
    let buffer = GuestUuid([9; 16]);
    guest.answer(&dbuf, 0, Some((buffer, 40)));
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(status_of(&emitted), Some(status::NO_ERROR));
    let landed_in = Message::parse(&emitted)
        .unwrap()
        .uuid(names::PIXEL_BUFFER_UUID);
    assert_eq!(landed_in.unwrap(), Some(buffer));
    guest.answer(&demt, 0, None);
}

/// A `Dbuf` the guest answers past its wait fails its frame with no buffer; the buffer its late
/// reply lends is then named unused (`Dfub`), so the guest has it back, and its surface goes
/// back.
#[test]
fn a_buffer_lent_past_its_wait_is_named_unused_and_its_surface_goes_back() {
    let (guest, time) = Guest::on_virtual_time();
    let dbuf = a_buffer_asked(&guest, &time, BUFFER_REPLY_WAIT);
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(
        status_of(&emitted),
        Some(status::PARAMETER),
        "the frame whose buffer did not come in time"
    );
    // The guest gave the frame's own reply up as the wait ended, and gets none.
    guest.answer(&demt, 0, None);
    let late = GuestUuid([9; 16]);
    guest.answer(&dbuf, 0, Some((late, 40)));
    let (_, unused) = guest.next_of(b"Dfub");
    assert_eq!(
        Message::parse(&unused)
            .unwrap()
            .uuid_array(names::PIXEL_BUFFER_UUIDS)
            .unwrap(),
        Some(vec![late])
    );
    assert_eq!(guest.next(), surface_release(&[40]));
    assert!(guest.quiet());
}

#[test]
fn a_skipped_picture_is_emitted_dropped_and_its_buffer_unused() {
    let guest = Guest::new(Ok(Decoded::Skipped));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, 0, Some((GuestUuid([3; 16]), 12)));
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(
        (status_of(&emitted), info_of(&emitted)),
        (Some(0), Some(INFO_FRAME_DROPPED))
    );
    guest.answer(&demt, 0, None);
    guest.next_of(b"Dfub");
    assert_eq!(guest.next(), surface_release(&[12]));
    guest.next_of(b"dfrm");
}

/// A frame whose picture predicts from a reference the decoder does not hold, as the first
/// pictures of a guest's second session of a stream do where it starts at a picture that is no
/// random access point, is emitted with `kVTVideoDecoderReferenceMissingErr`, flagged dropped,
/// with no buffer, and its buffer named unused; its `dfrm` is answered noErr. It is no failure of
/// the session's: the next frame gets the parameter sets again, the frames after it land, and the
/// end line counts it dropped with its status, not failed.
#[test]
fn a_frame_whose_reference_is_missing_is_emitted_dropped_with_that_status() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let shared = guest.host.session_shared(guest.uuid).expect("the session");
    guest
        .script
        .lock()
        .extend([Ok(Decoded::ReferenceMissing), Ok(Decoded::ReferenceMissing)]);
    let buffer = GuestUuid([3; 16]);
    let mut told = Vec::new();
    for frame in 0..4 {
        guest.frame(frame, 0, &one_sample(&SAMPLE, None, false));
        let (dbuf, _) = guest.next_of(b"Dbuf");
        guest.answer(&dbuf, 0, Some((buffer, 7)));
        let (demt, emitted) = guest.next_of(b"Demt");
        let lent = Message::parse(&emitted).unwrap();
        let lent = lent.uuid(names::PIXEL_BUFFER_UUID).unwrap();
        told.push((status_of(&emitted), info_of(&emitted), lent));
        guest.answer(&demt, 0, None);
        if frame < 2 {
            let (_, unused) = guest.next_of(b"Dfub");
            assert_eq!(
                Message::parse(&unused)
                    .unwrap()
                    .uuid_array(names::PIXEL_BUFFER_UUIDS)
                    .unwrap(),
                Some(vec![buffer]),
                "frame {frame}: its buffer named unused"
            );
        }
        assert_eq!(guest.next(), surface_release(&[7]), "frame {frame}");
        let (_, reply) = guest.next_of(b"dfrm");
        assert_eq!(status_of(&reply), Some(0), "frame {frame}: the dfrm");
    }
    let missing = (
        Some(status::VIDEO_DECODER_REFERENCE_MISSING),
        Some(INFO_FRAME_DROPPED),
        None,
    );
    let landed = (Some(0), Some(0), Some(buffer));
    assert_eq!(
        told,
        [missing, missing, landed, landed],
        "what the guest was told"
    );
    let calls = guest.calls.lock();
    let sets: Vec<&[u8]> = calls.iter().map(|(sets, _, _)| sets.as_slice()).collect();
    let all = annex_b_sets();
    assert_eq!(
        sets,
        [&all[..], &all[..], &all[..], &[][..]],
        "the sets again after each frame that did not land, and once one landed no more"
    );
    drop(calls);
    guest.host.end_sessions();
    assert_eq!(guest.host.sessions_left(NO_HANG), 0);
    let line = shared.end_line().expect("its end line");
    let says = "ended after 4 frames: landed 2 (2 by the hardware); 2 dropped with no picture \
                decoded (2 with a status: -17694 x2); 0 failed; ";
    assert!(line.contains(says), "{line}");
}

/// A session counts each frame by what it came to, which its end line says: landed by what wrote
/// it, dropped, failed by cause with its statuses, answered with no decoder; and its emits the
/// guest did not answer, its start refused, its tiles, and its messages unread. A session sent
/// no frame and no tile says nothing.
#[test]
fn a_sessions_frames_are_counted_by_what_they_came_to() {
    let mut counts = Counts::default();
    assert_eq!(counts.line(Codec::Hevc), None);
    let buffer = GuestUuid([1; 16]);
    counts.frames = 9;
    counts.note(Outcome::Landed(LandedBy::Hardware, buffer));
    counts.note(Outcome::Landed(LandedBy::Hardware, buffer));
    counts.note(Outcome::Landed(LandedBy::Cpu, buffer));
    counts.note(Outcome::Dropped(status::NO_ERROR));
    counts.note(Outcome::Failed(
        Failure::BufferUnanswered,
        status::PARAMETER,
    ));
    counts.note(Outcome::Failed(
        Failure::Decoder,
        status::VIDEO_DECODER_MALFUNCTION,
    ));
    counts.note(Outcome::Failed(
        Failure::Decoder,
        status::VIDEO_DECODER_MALFUNCTION,
    ));
    counts.note(Outcome::Failed(
        Failure::Decoder,
        status::VIDEO_DECODER_BAD_DATA,
    ));
    counts.no_decoder = 1;
    counts.unanswered = 2;
    let line = counts.line(Codec::Hevc).expect("its end line");
    assert_eq!(
        line,
        "hardware video: a VideoToolbox decoder session of HEVC ended after 9 frames: landed 3 \
         (2 by the hardware, 1 copied by the CPU); 1 dropped with no picture decoded; 4 failed \
         (1 with no buffer lent in time (-12902), 3 failed by the decoder (-12911 x2, -12909)); \
         1 answered with no decoder; 2 emits the guest did not answer; no buffer without its \
         picture handed the guest"
    );
    // A frame dropped for a reference the decoder lacks is counted dropped, with its status.
    counts.note(Outcome::Dropped(status::VIDEO_DECODER_REFERENCE_MISSING));
    let line = counts.line(Codec::Hevc).expect("its end line");
    let says = "; 2 dropped with no picture decoded (1 with a status: -17694); 4 failed (";
    assert!(line.contains(says), "{line}");

    counts.start_refused = Some(status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT);
    counts.note_tile(Ok(LandedBy::Gpu));
    counts.note_tile(Err(status::PARAMETER));
    counts.unread = 1;
    counts.decodes.note(Duration::from_millis(2));
    let line = counts.line(Codec::Hevc).expect("its end line");
    let says = "2 emits the guest did not answer; its start refused (-12910); tiles: landed 1 (1 \
                by the device's GPU), 1 failed (-12902); 1 messages it could not read; \
                2.000 ms each in the decoder, 2.000 ms at most; no buffer";
    assert!(line.contains(says), "{line}");
}

/// A session's end line counts what each of its frames came to as the guest was told it, in a
/// session that meets each class: a picture landed by each way, one dropped, one the decoder
/// failed, one whose buffer the guest refused, one whose buffer did not come in time, one whose
/// sample does not read, and one answered with no decoder.
#[test]
fn a_session_s_end_line_counts_each_frame_as_the_guest_was_told() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let shared = guest.host.session_shared(guest.uuid).expect("the session");
    guest.script.lock().extend([
        Ok(Decoded::Landed(LandedBy::Hardware)),
        Ok(Decoded::Landed(LandedBy::Gpu)),
        Ok(Decoded::Landed(LandedBy::Cpu)),
        Ok(Decoded::Skipped),
        Err(status::VIDEO_DECODER_BAD_DATA),
    ]);
    // How the guest answers each frame's `Dbuf`: with a buffer, a status, or not at all.
    enum Lend {
        Buffer,
        Refused,
        Not,
    }
    let unreadable = [0, 0, 0, 9, 0x65];
    let frames: [(&[u8], Lend); 8] = [
        (&SAMPLE, Lend::Buffer),
        (&SAMPLE, Lend::Buffer),
        (&SAMPLE, Lend::Buffer),
        (&SAMPLE, Lend::Buffer),
        (&SAMPLE, Lend::Buffer),
        (&SAMPLE, Lend::Refused),
        (&SAMPLE, Lend::Not),
        (&unreadable, Lend::Buffer),
    ];
    let mut told = Vec::new();
    for (frame, (sample, lend)) in frames.iter().enumerate() {
        guest.frame(frame as i64, 0, &one_sample(sample, None, false));
        loop {
            let bytes = guest.next();
            let Ok(header) = read_header(&bytes, 0) else {
                continue;
            };
            match &header.message_type.to_be_bytes() {
                b"Dbuf" => match lend {
                    Lend::Buffer => guest.answer(&header, 0, Some((GuestUuid([0xb1; 16]), 7))),
                    Lend::Refused => guest.answer(&header, -6662, None),
                    Lend::Not => {}
                },
                b"Demt" => {
                    let message = Message::parse(&bytes).unwrap();
                    let buffer = message.uuid(names::PIXEL_BUFFER_UUID).unwrap();
                    told.push((status_of(&bytes), info_of(&bytes), buffer.is_some()));
                    guest.answer(&header, 0, None);
                    // The guest gave up the reply of a frame that took this long, and gets none.
                    if matches!(lend, Lend::Not) {
                        break;
                    }
                }
                b"dfrm" => break,
                _ => {}
            }
        }
    }
    let dropped = Some(INFO_FRAME_DROPPED);
    assert_eq!(
        told,
        [
            (Some(0), Some(0), true),
            (Some(0), Some(0), true),
            (Some(0), Some(0), true),
            (Some(0), dropped, false),
            (Some(status::VIDEO_DECODER_BAD_DATA), Some(0), false),
            (Some(-6662), Some(0), false),
            (Some(status::PARAMETER), Some(0), false),
            (Some(status::VIDEO_DECODER_BAD_DATA), Some(0), false),
        ],
        "what the guest was told"
    );
    guest.send(
        b"dinv",
        MessageFlags::GUEST_EXPECTS_REPLY,
        9,
        Vec::new(),
        |_| {},
    );
    guest.next_of(b"dinv");
    guest.frame(8, 0, &one_sample(&SAMPLE, None, false));
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(status_of(&reply), Some(NO_DECODER));

    guest.host.end_sessions();
    assert_eq!(guest.host.sessions_left(NO_HANG), 0);
    let line = shared.end_line().expect("its end line");
    let says = "hardware video: a VideoToolbox decoder session of H.264 ended after 9 frames: \
                landed 3 (1 by the hardware, 1 by the device's GPU, 1 copied by the CPU); \
                1 dropped with no picture decoded; 4 failed (1 with no buffer lent in time \
                (-12902), 1 with the guest's buffer refused (-6662), 1 whose sample did not read \
                (-12909), 1 failed by the decoder (-12909)); 1 answered with no decoder; 0 emits \
                the guest did not answer; ";
    assert!(line.starts_with(says), "{line}");
    assert!(line.contains(" ms each in the decoder, "), "{line}");
    assert!(
        line.ends_with("; no buffer without its picture handed the guest"),
        "{line}"
    );
}

#[test]
fn a_buffer_the_guest_refuses_emits_the_frame_with_its_status() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, -6662, None);
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(status_of(&emitted), Some(-6662));
    guest.answer(&demt, 0, None);
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(status_of(&reply), Some(0));
    assert!(guest.calls.lock().is_empty(), "nothing is decoded");
}

#[test]
fn a_sample_of_another_record_reopens_the_decoder_with_its_sets() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let record = avcc(&SPS, 2);
    guest.frame(0, 0, &one_sample(&[0, 2, 0x65, 0x88], Some(&record), false));
    guest.next_of(b"Dpba");
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, 0, Some((GuestUuid([4; 16]), 13)));
    let (demt, _) = guest.next_of(b"Demt");
    guest.answer(&demt, 0, None);
    let mut au = START_CODE.to_vec();
    au.extend_from_slice(&[0x65, 0x88]);
    assert_eq!(
        guest.calls.lock()[0],
        (annex_b_sets(), au, 13),
        "2-byte lengths read"
    );
}

/// A reopen the backend refuses fails its frame with the refusal; a sample with no description is
/// then answered with no decoder, and the next sample that carries a description, here the
/// session's first one, opens the decoder again and lands.
#[test]
fn a_reopen_the_backend_refuses_is_tried_again_at_the_next_described_sample() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    *guest.fail_opens.lock() = 1;
    let record = avcc(&SPS, 2);
    guest.frame(0, 0, &one_sample(&[0, 2, 0x65, 0x88], Some(&record), false));
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, 0, Some((GuestUuid([5; 16]), 21)));
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(
        status_of(&emitted),
        Some(REFUSED_OPEN),
        "the refused reopen"
    );
    guest.answer(&demt, 0, None);
    guest.next_of(b"Dfub");
    assert_eq!(guest.next(), surface_release(&[21]));
    guest.next_of(b"dfrm");

    guest.frame(1, 0, &one_sample(&SAMPLE, None, false));
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(
        status_of(&reply),
        Some(NO_DECODER),
        "a sample with no description"
    );

    let first = avcc(&SPS, 4);
    guest.frame(2, 0, &one_sample(&SAMPLE, Some(&first), false));
    guest.next_of(b"Dpba");
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.answer(&dbuf, 0, Some((GuestUuid([6; 16]), 22)));
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(
        status_of(&emitted),
        Some(0),
        "the next described sample lands"
    );
    guest.answer(&demt, 0, None);
    assert_eq!(guest.next(), surface_release(&[22]));
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(status_of(&reply), Some(0));
    let mut au = START_CODE.to_vec();
    au.extend_from_slice(&[0x65, 0x88]);
    assert_eq!(
        guest.calls.lock()[..],
        [(annex_b_sets(), au, 22)],
        "the reopened decoder's one decode, with its sets"
    );
    assert!(guest.quiet());
}

#[test]
fn the_properties_are_listed_read_and_set() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    let key = |m: &mut MessageWriter, key: &str| {
        m.property_list(names::PROPERTY_KEY, Some(&Value::string(key)));
    };
    guest.send(
        b"dsup",
        MessageFlags::GUEST_EXPECTS_REPLY,
        3,
        Vec::new(),
        |_| {},
    );
    let (_, supported) = guest.next_of(b"dsup");
    let Value::Dictionary(entries) = plist_of(&supported, names::SUPPORTED_PROPERTIES) else {
        panic!("a dictionary");
    };
    let keys: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, [USING_HARDWARE, REAL_TIME, MAXIMIZE_POWER_EFFICIENCY]);

    guest.send(
        b"dcop",
        MessageFlags::GUEST_EXPECTS_REPLY,
        4,
        Vec::new(),
        |m| key(m, USING_HARDWARE),
    );
    let (_, copied) = guest.next_of(b"dcop");
    assert_eq!(
        plist_of(&copied, names::PROPERTY_VALUE),
        Value::Boolean(true)
    );

    guest.send(
        b"dset",
        MessageFlags::GUEST_EXPECTS_REPLY,
        5,
        Vec::new(),
        |m| {
            key(m, REAL_TIME);
            m.property_list(names::PROPERTY_VALUE, Some(&Value::Boolean(true)));
        },
    );
    let (_, set) = guest.next_of(b"dset");
    assert_eq!(status_of(&set), Some(0));
    guest.send(
        b"dcop",
        MessageFlags::GUEST_EXPECTS_REPLY,
        6,
        Vec::new(),
        |m| key(m, REAL_TIME),
    );
    let (_, copied) = guest.next_of(b"dcop");
    assert_eq!(
        plist_of(&copied, names::PROPERTY_VALUE),
        Value::Boolean(true)
    );

    guest.send(
        b"dset",
        MessageFlags::GUEST_EXPECTS_REPLY,
        7,
        Vec::new(),
        |m| key(m, USING_HARDWARE),
    );
    let (_, read_only) = guest.next_of(b"dset");
    assert_eq!(status_of(&read_only), Some(status::PROPERTY_READ_ONLY));
    guest.send(
        b"dcop",
        MessageFlags::GUEST_EXPECTS_REPLY,
        8,
        Vec::new(),
        |m| key(m, "Nope"),
    );
    let (_, unknown) = guest.next_of(b"dcop");
    assert_eq!(status_of(&unknown), Some(status::PROPERTY_NOT_SUPPORTED));

    // Paravirtualized is the guest's: no reply.
    guest.send(
        b"dset",
        MessageFlags::GUEST_EXPECTS_REPLY,
        9,
        Vec::new(),
        |m| key(m, PARAVIRTUALIZED),
    );
    assert!(guest.quiet());
}

#[test]
fn can_accept_answers_whether_the_decoder_goes_on() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    let can = |record: &[u8], width: u16| {
        let description = hand_written(b"avc1", width, 48, record);
        guest.send(
            b"dcan",
            MessageFlags::GUEST_EXPECTS_REPLY,
            10,
            Vec::new(),
            |m| {
                m.image_description(names::FORMAT_DESCRIPTION, &description);
            },
        );
        let (_, reply) = guest.next_of(b"dcan");
        Message::parse(&reply)
            .unwrap()
            .s32(names::CAN_ACCEPT)
            .unwrap()
    };
    assert_eq!(can(&avcc(&SPS, 4), 64), Some(0), "no decoder yet");
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    assert_eq!(can(&avcc(&SPS, 4), 64), Some(1));
    assert_eq!(can(&avcc(&SPS, 2), 64), Some(0), "another length size");
    assert_eq!(can(&avcc(&SPS, 4), 80), Some(0), "another size");
    assert_eq!(
        can(&avcc(&INTERLACED_SPS, 4), 64),
        Some(0),
        "a record it would refuse"
    );
    assert_eq!(
        can(&avcc(&high_sps(244, 3, 2), 4), 64),
        Some(0),
        "a stream the host decodes none of, which a reopen would refuse"
    );
}

#[test]
fn an_invalidated_decoder_answers_frames_with_no_decoder() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.send(
        b"dinv",
        MessageFlags::GUEST_EXPECTS_REPLY,
        11,
        Vec::new(),
        |_| {},
    );
    let (_, invalidated) = guest.next_of(b"dinv");
    assert_eq!(status_of(&invalidated), Some(0));
    guest.frame(0, DECODE_ASYNCHRONOUSLY, &one_sample(&SAMPLE, None, false));
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(
        (status_of(&reply), info_of(&reply)),
        (Some(NO_DECODER), Some(0))
    );
    guest.send(
        b"dfin",
        MessageFlags::GUEST_EXPECTS_REPLY,
        12,
        Vec::new(),
        |_| {},
    );
    let (_, finished) = guest.next_of(b"dfin");
    assert_eq!(status_of(&finished), Some(0), "no frame is left to finish");
}

/// `dfin`, FinishDelayedFrames, sent while a frame decodes, is answered noErr once that frame
/// is out: its `Demt`, the surface's release and its `dfrm` reply come first.
#[test]
fn a_finish_is_answered_once_every_frame_before_it_is_out() {
    // The ordering of the replies matters here. Time spent off CPU during
    // the quiet check must not cost the guest its deadline for dfin.
    let (guest, _time) = Guest::on_virtual_time();
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    let (dbuf, _) = guest.next_of(b"Dbuf");
    guest.send(
        b"dfin",
        MessageFlags::GUEST_EXPECTS_REPLY,
        12,
        Vec::new(),
        |_| {},
    );
    assert!(
        guest.quiet(),
        "nothing answers the finish while the frame waits for its buffer"
    );
    guest.answer(&dbuf, 0, Some((GuestUuid([3; 16]), 5)));
    let (demt, emitted) = guest.next_of(b"Demt");
    assert_eq!(status_of(&emitted), Some(0));
    guest.answer(&demt, 0, None);
    assert_eq!(guest.next(), surface_release(&[5]));
    let (_, reply) = guest.next_of(b"dfrm");
    assert_eq!(status_of(&reply), Some(0));
    let (header, finished) = guest.next_of(b"dfin");
    assert_eq!(header.reply_id, 12);
    assert_eq!(status_of(&finished), Some(0));
    assert!(guest.quiet());
}

#[test]
fn a_late_reply_gives_back_what_it_lent_and_a_close_ends_the_session() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    let late = MessageHeader {
        message_type: FourCc::new(*b"Dbuf"),
        flags: MessageFlags::NONE,
        guest_uuid: guest.uuid,
        reply_id: 999,
    };
    guest.answer(&late, 0, Some((GuestUuid([5; 16]), 21)));
    assert_eq!(guest.next(), surface_release(&[21]));

    let answer = guest.send(b"-dec", MessageFlags::NONE, 0, Vec::new(), |_| {});
    assert_eq!(answer.status, 0);
    let answer = guest.send(
        b"dsup",
        MessageFlags::GUEST_EXPECTS_REPLY,
        13,
        Vec::new(),
        |_| {},
    );
    assert_eq!(answer.status, status::SESSION_NOT_FOUND);
    assert!(
        guest.quiet(),
        "a message that lends nothing is let go of with nothing"
    );

    let answer = guest.send(
        b"Dbuf",
        MessageFlags::REPLY_TO_HOST,
        14,
        vec![Arc::new(Surface(22))],
        |_| {},
    );
    assert_eq!(answer.status, status::SESSION_NOT_FOUND);
    assert_eq!(
        guest.next(),
        surface_release(&[22]),
        "a surface lent to no session goes back"
    );
}

#[test]
fn a_create_of_a_codec_the_list_lacks_is_refused() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    let mut message = MessageWriter::new(
        FourCc::new(*b"+dec"),
        MessageFlags::GUEST_EXPECTS_REPLY,
        Some(GuestUuid([6; 16])),
        1,
    );
    message.s32(names::CODEC, i32::from_be_bytes(*b"hvc1"));
    message.u32(names::VERSION, 6);
    let answer = guest
        .host
        .deliver_lending(&message.finish(), Vec::new(), None);
    assert_eq!(
        status_of(&answer.replies[0]),
        Some(status::COULD_NOT_FIND_VIDEO_DECODER)
    );
}

/// The tiles the fake backend's decoders decode, where a test lets them.
const TILES: TileLimits = TileLimits {
    max_width: 8192,
    max_height: 4352,
    min_width: 64,
    min_height: 64,
};

#[test]
fn a_tile_session_sends_its_requirements_then_its_reply() {
    let guest = Guest::with_tiles(Ok(Decoded::Landed(LandedBy::Hardware)), Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    let (tdrs, requirements) = guest.next_of(b"TDsr");
    assert!(!tdrs.flags.contains(MessageFlags::HOST_EXPECTS_REPLY));
    let attributes = plist_of(&requirements, names::TILE_BUFFER_ATTRIBUTES);
    assert_eq!(
        attributes.get("PixelFormatType"),
        Some(&Value::Array(vec![Value::Integer(0x3432_3076)])),
        "420v"
    );
    assert_eq!(attributes.get("Width"), None, "the guest sizes its buffers");
    // Rows of 512 bytes and planes on a page, as `Dpba` asks.
    assert_eq!(
        attributes.get("BytesPerRowAlignment"),
        Some(&Value::Integer(512))
    );
    assert_eq!(
        attributes.get("PlaneAlignment"),
        Some(&Value::Integer(4096))
    );
    let tiles = plist_of(&requirements, names::TILE_REQUIREMENTS);
    for (key, value) in [
        ("MaximumTileWidth", 8192),
        ("MaximumTileHeight", 4352),
        ("MinimumTileWidth", 64),
        ("MinimumTileHeight", 64),
        ("MinimumDecodableWidth", 64),
        ("MinimumDecodableHeight", 64),
        ("TileWidthPixelAlignment", 8),
        ("TileHeightPixelAlignment", 8),
        ("TileByteAlignment", 64),
        ("MaximumCanvasRowBytes", 16384),
    ] {
        assert_eq!(tiles.get(key), Some(&Value::Integer(value)), "{key}");
    }
    let (header, reply) = guest.next_of(b"dsts");
    assert!(header.flags.contains(MessageFlags::REPLY_TO_GUEST));
    assert_eq!(status_of(&reply), Some(0));
}

/// An arm answers the alignments its output buffers are asked in ([`Backend::output_alignment`],
/// [`Backend::tile_alignment`]): one that asks the pictures' own, as VideoToolbox's arm on a Mac
/// host does, gets `Dpba` and `TDsr` with rows of 64 bytes and planes of 256, where the default's
/// are 512 and 4096 (the two tests above), and a canvas whose rows reach the widest tile's.
#[test]
fn an_arm_asks_the_output_buffers_in_its_own_alignments() {
    let guest = Guest::in_pictures_own_alignment(None);
    guest.start(&avcc(&SPS, 4));
    let (_, dpba) = guest.next_of(b"Dpba");
    let attributes = plist_of(&dpba, names::PIXEL_BUFFER_ATTRIBUTES);
    assert_eq!(
        attributes.get("BytesPerRowAlignment"),
        Some(&Value::Integer(64))
    );
    assert_eq!(attributes.get("PlaneAlignment"), Some(&Value::Integer(256)));
    let (_, reply) = guest.next_of(b"dsta");
    assert_eq!(status_of(&reply), Some(0));

    let guest = Guest::in_pictures_own_alignment(Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    let (_, requirements) = guest.next_of(b"TDsr");
    let attributes = plist_of(&requirements, names::TILE_BUFFER_ATTRIBUTES);
    assert_eq!(
        attributes.get("BytesPerRowAlignment"),
        Some(&Value::Integer(64))
    );
    assert_eq!(attributes.get("PlaneAlignment"), Some(&Value::Integer(256)));
    let tiles = plist_of(&requirements, names::TILE_REQUIREMENTS);
    assert_eq!(
        tiles.get("MaximumCanvasRowBytes"),
        Some(&Value::Integer(16384))
    );
    let (_, reply) = guest.next_of(b"dsts");
    assert_eq!(status_of(&reply), Some(0));
}

#[test]
fn a_tile_session_on_a_backend_that_decodes_no_tiles_is_refused_unimplemented() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start_tiles(&avcc(&SPS, 4));
    let (_, reply) = guest.next_of(b"dsts");
    assert_eq!(
        status_of(&reply),
        Some(status::UNIMPLEMENTED),
        "no TDsr first"
    );
    let buffer = GuestUuid([0xc0; 16]);
    guest.tile(
        0,
        ((0, 0), (64, 48), (0, 0)),
        buffer,
        30,
        &one_sample(&SAMPLE, None, false),
    );
    guest.tile_emitted(0, NO_DECODER, buffer, 30);
    assert!(guest.calls.lock().is_empty());
    assert!(guest.quiet());
}

/// The names of a tile session's messages and parameters, spelled out as the guest's VideoToolbox
/// spells them (read in macOS 27.0.1's, and measured of the `dtil` on 26.6.2):
/// the host names its requirements so, lands a tile at the place the guest gave it, and names the
/// buffer back. With other names a HEIC's tiles all landed in their buffer's first corner.
#[test]
fn a_tile_lands_where_a_guest_s_own_message_says() {
    let key = |name: &[u8; 4]| FourCc::new(*name);
    let guest = Guest::with_tiles(Ok(Decoded::Landed(LandedBy::Hardware)), Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    let (_, requirements) = guest.next_of(b"TDsr");
    assert_ne!(
        plist_of(&requirements, key(b",cba")).get("PixelFormatType"),
        None
    );
    assert_ne!(
        plist_of(&requirements, key(b",tdr")).get("MaximumTileWidth"),
        None
    );
    guest.next_of(b"dsts");

    let buffer = GuestUuid([0xd4; 16]);
    let dtil = |tile: i64, surface: u64, place: Option<(i32, i32)>| {
        guest.send(
            b"dtil",
            MessageFlags::GUEST_EXPECTS_REPLY,
            200 + tile as u64,
            vec![Arc::new(Surface(surface))],
            |m| {
                m.s64(key(b",til"), tile);
                m.i32_pair(key(b",tco"), ValueType::Point, (0, 0));
                m.i32_pair(key(b",tcd"), ValueType::Size, (48, 40));
                m.uuid(key(b",uui"), buffer);
                if let Some(place) = place {
                    m.i32_pair(key(b",opb"), ValueType::Point, place);
                }
                m.u32(key(b",dfl"), 1);
                let sample = one_sample(&SAMPLE, None, false);
                m.sample_buffer_with_limit(key(b",sbf"), usize::MAX, &sample);
            },
        );
    };
    dtil(7, 50, Some((1536, 1024)));
    guest.tile_emitted(7, 0, buffer, 50);
    let places: Vec<_> = (guest.regions.lock().iter())
        .map(|r| (r.x, r.y, r.width, r.height))
        .collect();
    assert_eq!(places, [(1536, 1024, 48, 40)]);

    // A tile given no place lands nowhere, and the guest is told.
    dtil(8, 51, None);
    guest.tile_emitted(8, status::PARAMETER, buffer, 51);
    assert_eq!(guest.regions.lock().len(), 1);
}

/// A 64x48 SPS of the High profile `profile_idc`, of `chroma_format_idc` and `bit_depth_minus8`
/// (luma's and chroma's), progressive, with no VUI.
fn high_sps(profile_idc: u8, chroma_format_idc: u32, bit_depth_minus8: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(8, u32::from(profile_idc)).u(8, 0).u(8, 30).ue(0);
    w.ue(chroma_format_idc);
    if chroma_format_idc == 3 {
        w.bit(false); // separate_colour_plane_flag
    }
    // The depths, then no transform bypass and no scaling matrix.
    w.ue(bit_depth_minus8)
        .ue(bit_depth_minus8)
        .bit(false)
        .bit(false);
    // log2_max_frame_num_minus4, pic_order_cnt_type 0 and its lsb's size; one reference, no gaps.
    w.ue(0).ue(0).ue(0).ue(1).bit(false);
    // Four by three macroblocks, frames alone, direct 8x8 inference, no cropping, no VUI.
    w.ue(3).ue(2).bit(true).bit(true).bit(false).bit(false);
    let mut unit = vec![0x67];
    unit.extend(w.finish());
    unit
}

/// An `hvcC` of `sps`, with a VPS and a PPS the host passes on unread.
fn hvcc_of(sps: &[u8]) -> Vec<u8> {
    let vps = [0x40, 0x01, 0x0c];
    let pps = [0x44, 0x01, 0xc0];
    crate::codec::encode::hevc::hvcc(&vps, sps, &pps).expect("an hvcC")
}

/// Starts a decoder session and a tile session of `codec` on `record`, and checks that each
/// names `format` for its buffers, or, where it is `None`, that each is refused at its start:
/// the decoder session `kVTVideoDecoderUnsupportedDataFormatErr` without `Dpba`, the tile
/// session `kVTUnimplementedErr` without `TDsr`, and neither decodes after. The two sessions'
/// guests, live, for [`all_quiet`].
fn starts_in(
    codec: Codec,
    record: &[u8],
    range_extensions: bool,
    format: Option<&[u8; 4]>,
    what: &str,
) -> [Guest; 2] {
    let named =
        format.map(|f| Value::Array(vec![Value::Integer(i64::from(u32::from_be_bytes(*f)))]));
    let guest = Guest::on(
        codec,
        Ok(Decoded::Landed(LandedBy::Hardware)),
        Some(TILES),
        range_extensions,
    );
    guest.start(record);
    if let Some(named) = &named {
        let (_, dpba) = guest.next_of(b"Dpba");
        let attributes = plist_of(&dpba, names::PIXEL_BUFFER_ATTRIBUTES);
        assert_eq!(attributes.get("PixelFormatType"), Some(named), "{what}");
    }
    let (_, reply) = guest.next_of(b"dsta");
    let refused = status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT;
    assert_eq!(
        status_of(&reply),
        Some(if named.is_some() { 0 } else { refused }),
        "{what}"
    );
    if named.is_none() {
        guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
        let (_, frame) = guest.next_of(b"dfrm");
        assert_eq!(status_of(&frame), Some(NO_DECODER), "{what}");
    }

    let tiles = Guest::on(
        codec,
        Ok(Decoded::Landed(LandedBy::Hardware)),
        Some(TILES),
        range_extensions,
    );
    tiles.start_tiles(record);
    if let Some(named) = &named {
        let (_, tdrs) = tiles.next_of(b"TDsr");
        let attributes = plist_of(&tdrs, names::TILE_BUFFER_ATTRIBUTES);
        assert_eq!(attributes.get("PixelFormatType"), Some(named), "{what}");
    }
    let (_, reply) = tiles.next_of(b"dsts");
    let refused = status::UNIMPLEMENTED;
    assert_eq!(
        status_of(&reply),
        Some(if named.is_some() { 0 } else { refused }),
        "{what}"
    );
    if named.is_none() {
        let buffer = GuestUuid([0xc1; 16]);
        tiles.tile(
            0,
            ((0, 0), (64, 48), (0, 0)),
            buffer,
            31,
            &one_sample(&SAMPLE, None, false),
        );
        tiles.tile_emitted(0, NO_DECODER, buffer, 31);
        assert!(tiles.calls.lock().is_empty(), "{what}");
    }
    [guest, tiles]
}

/// Checks that the host sent none of `started`, each stream's guests of [`starts_in`], anything
/// more: one short wait for them all, their sessions live through it, so each has as long as
/// [`Guest::quiet`] gives one.
fn all_quiet(started: &[(String, [Guest; 2])]) {
    std::thread::sleep(Duration::from_millis(200));
    for (what, guests) in started {
        for guest in guests {
            assert!(guest.sent.try_recv().is_err(), "{what}");
        }
    }
}

#[test]
fn each_hevc_stream_lands_in_its_format_or_is_refused_at_its_start() {
    let mut started = Vec::new();
    // general_profile_idc, chroma_format_idc, the depths past 8, the range extensions, the
    // VUI's range, and the format the pictures land in, on an arm of Main and Main 10 alone and
    // on one of the range extensions too: the format the guest's own software decoder lands each
    // in (`PixelFormat::of`). Apple's HEIC images hold 4:2:0 items of Main Still Picture and
    // Main, and 4:4:4 thumbnails and monochrome alpha items of the range extensions' profile
    // (read with ffprobe on an M3 Max's own, macOS 27.0.1): the thumbnails land where the arm
    // decodes 4:4:4, and the alpha items nowhere, each refused at its start, not at each tile.
    for (profile, chroma, deeper, range_extension, full_range, format, with_rext) in [
        (1, 1, 0, false, None, Some(b"420v"), Some(b"420v")),
        (1, 1, 0, false, Some(true), Some(b"420f"), Some(b"420f")),
        (3, 1, 0, false, Some(true), Some(b"420f"), Some(b"420f")),
        (2, 1, 2, false, Some(false), Some(b"x420"), Some(b"x420")),
        (2, 1, 2, false, Some(true), Some(b"xf20"), Some(b"xf20")),
        (4, 3, 0, true, Some(true), None, Some(b"444f")),
        (4, 3, 0, true, None, None, Some(b"444v")),
        (4, 3, 2, true, None, None, Some(b"x444")),
        (4, 3, 2, true, Some(true), None, Some(b"xf44")),
        (4, 3, 4, true, None, None, Some(b"tv44")),
        (4, 3, 4, true, Some(true), None, Some(b"tf44")),
        (4, 2, 0, true, Some(true), None, Some(b"422f")),
        (4, 2, 0, true, None, None, Some(b"422v")),
        (4, 2, 2, true, None, None, Some(b"x422")),
        (4, 2, 2, true, Some(true), None, Some(b"xf22")),
        (4, 2, 4, true, None, None, Some(b"tv22")),
        (4, 2, 4, true, Some(true), None, Some(b"tf22")),
        (4, 1, 4, true, None, None, Some(b"tv20")),
        (4, 1, 4, true, Some(true), None, Some(b"tf20")),
        (4, 1, 2, true, None, None, Some(b"x420")),
        (4, 1, 0, true, None, None, Some(b"420v")),
        (4, 3, 6, true, None, None, None),
        (4, 0, 0, true, Some(true), None, None),
        (1, 3, 0, false, Some(true), None, None),
        (2, 2, 2, false, None, None, None),
        (1, 0, 0, false, None, None, None),
        (2, 1, 4, false, None, None, None),
    ] {
        let sps =
            crate::codec::hevc::tests::sps_of(profile, chroma, deeper, range_extension, full_range);
        let what = format!("profile {profile}, chroma {chroma}, 8+{deeper} bits, {full_range:?}");
        let guests = starts_in(Codec::Hevc, &hvcc_of(&sps), false, format, &what);
        let with = format!("{what}, on an arm of the range extensions");
        started.push((what, guests));
        let guests = starts_in(Codec::Hevc, &hvcc_of(&sps), true, with_rext, &with);
        started.push((with, guests));
    }
    all_quiet(&started);
}

/// What a session on `backend` refuses of a record's stream, the codec's refusal or the arm's:
/// `None` where both take it.
fn undecoded_on(backend: &dyn Backend, codec: Codec, record: Vec<u8>) -> Option<Undecoded> {
    let config = DecoderConfig {
        codec,
        width: 64,
        height: 48,
        record,
    };
    read_record(&config)
        .ok()
        .and_then(|record| undecoded(backend, &record))
}

#[test]
fn a_refused_stream_is_named_by_its_profile_chroma_format_depths_and_size() {
    // Apple's HEIC images' 4:4:4 thumbnails and monochrome alpha items are of the range
    // extensions' profile, as the HEVC test of the formats above notes: the codec takes the
    // thumbnails, and an arm of 4:2:0 alone declines them.
    let arm = FakeBackend::landing();
    let thumbnail = crate::codec::hevc::tests::sps_of(4, 3, 0, true, Some(true));
    let refused = undecoded_on(&arm, Codec::Hevc, hvcc_of(&thumbnail)).expect("refused");
    assert_eq!(
        refused.to_string(),
        "the arm decodes 4:2:0 pictures alone (HEVC general_profile_idc 4, chroma_format_idc 3, \
         luma 8 bits, chroma 8 bits, 64x48)"
    );
    assert_eq!(
        refused.kind(),
        "HEVC profile four chroma format three, luma eight bits, chroma eight bits"
    );
    let range_extensions = RangeExtensions(FakeBackend::landing());
    assert_eq!(
        undecoded_on(&range_extensions, Codec::Hevc, hvcc_of(&thumbnail)),
        None
    );
    let alpha = crate::codec::hevc::tests::sps_of(4, 0, 2, true, None);
    let refused = undecoded_on(&range_extensions, Codec::Hevc, hvcc_of(&alpha)).expect("refused");
    assert_eq!(
        refused.to_string(),
        "unsupported: monochrome (HEVC general_profile_idc 4, chroma_format_idc 0, luma 10 \
         bits, chroma 10 bits, 64x48)"
    );
    // A 4:2:0 stream of the range extensions' tools, on an arm of Main and Main 10 alone.
    let twelve = crate::codec::hevc::tests::sps_of(4, 1, 4, true, None);
    let refused = undecoded_on(&arm, Codec::Hevc, hvcc_of(&twelve)).expect("refused");
    assert_eq!(
        refused.to_string(),
        "the arm decodes no range extensions pictures (HEVC general_profile_idc 4, \
         chroma_format_idc 1, luma 12 bits, chroma 12 bits, 64x48)"
    );
    let high = undecoded_on(
        &range_extensions,
        Codec::H264,
        avcc(&high_sps(244, 3, 2), 4),
    )
    .expect("refused");
    assert!(
        high.to_string().ends_with(
            "(H.264 profile_idc 244, chroma_format_idc 3, luma 10 bits, chroma 10 bits, 64x48)"
        ),
        "{high}"
    );
    assert_eq!(
        high.kind(),
        "AVC profile two-four-four chroma format three, luma one-zero bits, chroma one-zero bits"
    );
    // A stream the host decodes names nothing.
    let main = crate::codec::hevc::tests::sps_of(1, 1, 0, false, None);
    assert_eq!(undecoded_on(&arm, Codec::Hevc, hvcc_of(&main)), None);
}

#[test]
fn each_kind_of_refused_stream_has_a_kind_of_its_own_whatever_its_size() {
    // The logger reads a kind up to its first digit, quote, backquote or `;`
    // (`reims_vgpu_vulkan::core::logging::class`): none is in a kind, so the whole of it tells
    // the streams apart.
    let arm = FakeBackend::landing();
    let kind_of = |profile, chroma, deeper| {
        let sps = crate::codec::hevc::tests::sps_of(profile, chroma, deeper, true, None);
        let kind = undecoded_on(&arm, Codec::Hevc, hvcc_of(&sps))
            .expect("refused")
            .kind();
        assert!(
            !kind.contains(|c: char| c.is_ascii_digit() || "\"`;".contains(c)),
            "{kind}"
        );
        kind
    };
    let kinds = [
        kind_of(4, 3, 0),
        kind_of(4, 0, 0),
        kind_of(4, 2, 2),
        kind_of(4, 3, 4),
        kind_of(4, 1, 4),
    ];
    for (i, kind) in kinds.iter().enumerate() {
        assert!(!kinds[..i].contains(kind), "{kind}");
    }
    let sps = crate::codec::hevc::tests::sps_of(4, 3, 0, true, None);
    let small = undecoded_on(&arm, Codec::Hevc, hvcc_of(&sps)).expect("refused");
    let large = Undecoded {
        stream: Stream {
            width: 4032,
            height: 3024,
            ..small.stream
        },
        ..small.clone()
    };
    assert_eq!(small.kind(), large.kind());
    assert_ne!(small.to_string(), large.to_string());
}

#[test]
fn each_h264_stream_lands_in_its_4_2_0_format_or_is_refused_at_its_start() {
    let mut started = Vec::new();
    // profile_idc, chroma_format_idc, the depths past 8, and the format the pictures land in:
    // 8-bit 4:2:0 alone decodes here.
    for (profile, chroma, deeper, format) in [
        (100, 1, 0, Some(b"420v")),
        (100, 0, 0, None),
        (110, 1, 2, None),
        (122, 2, 0, None),
        (122, 2, 2, None),
        (244, 3, 0, None),
        (244, 3, 2, None),
    ] {
        let what = format!("profile {profile}, chroma {chroma}, 8+{deeper} bits");
        // On an arm of the range extensions too: the codec refuses H.264's.
        let record = avcc(&high_sps(profile, chroma, deeper), 4);
        let guests = starts_in(Codec::H264, &record, true, format, &what);
        started.push((what, guests));
    }
    all_quiet(&started);
}

#[test]
fn a_tile_lands_its_region_in_the_surface_it_lends_then_is_emitted_and_let_go() {
    let guest = Guest::with_tiles(Ok(Decoded::Landed(LandedBy::Hardware)), Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let buffer = GuestUuid([0xc1; 16]);
    guest.tile(
        0,
        ((0, 0), (64, 48), (0, 0)),
        buffer,
        31,
        &one_sample(&SAMPLE, None, false),
    );
    guest.tile_emitted(0, 0, buffer, 31);
    guest.tile(
        1,
        ((16, 8), (47, 39), (64, 48)),
        buffer,
        32,
        &one_sample(&SAMPLE, None, false),
    );
    guest.tile_emitted(1, 0, buffer, 32);
    let mut au = START_CODE.to_vec();
    au.extend_from_slice(&[0x65, 0x88]);
    assert_eq!(
        *guest.calls.lock(),
        vec![(annex_b_sets(), au.clone(), 31), (Vec::new(), au, 32)],
        "the record's sets go first, once"
    );
    assert_eq!(
        *guest.regions.lock(),
        vec![
            TileRegion {
                source_x: 0,
                source_y: 0,
                width: 64,
                height: 48,
                x: 0,
                y: 0,
            },
            TileRegion {
                source_x: 16,
                source_y: 8,
                width: 47,
                height: 39,
                x: 64,
                y: 48,
            },
        ],
        "an odd width and height at the image's edge"
    );
    guest.send(
        b"dtfi",
        MessageFlags::GUEST_EXPECTS_REPLY,
        4,
        Vec::new(),
        |_| {},
    );
    let (_, finished) = guest.next_of(b"dtfi");
    assert_eq!(status_of(&finished), Some(0), "no tile left to finish");
    assert!(guest.quiet());
}

/// The guest's close of a session (`-dec`; its kext sends `-uui` for each session of a client
/// that died) whose thread waits for the guest's buffer (`Dbuf`) ends that wait at once, as the
/// device's reset does ([`Host::end_sessions`]). The session's decoder is dropped well inside the
/// buffer's wait, nothing more of the session reaches the guest, and the frame the guest sent
/// behind it is never decoded. A closed session's thread left waiting sent the guest the frame's
/// failure past the buffer's wait, waited out its emit's 10 s for a guest that had closed it,
/// then asked a buffer for the frame behind it: an arm64 guest's HEVC player that quit with a
/// frame in flight saw a frame of 11.1 s and two buffer requests time out, the buffer's wait then
/// 1.1 s.
#[test]
fn a_guests_close_ends_the_sessions_wait_for_its_buffer_at_once() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    guest.frame(1, 0, &one_sample(&SAMPLE, None, false));
    guest.next_of(b"Dbuf");
    let closed = StdRuntime.now();
    let answer = guest.send(
        b"-dec",
        MessageFlags::GUEST_EXPECTS_REPLY,
        3,
        Vec::new(),
        |_| {},
    );
    assert_eq!(answer.status, 0, "the close is taken");
    while guest.dropped.load(Ordering::SeqCst) == 0
        && StdRuntime.elapsed_since(closed) < 4 * BUFFER_REPLY_WAIT
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    let ended = StdRuntime.elapsed_since(closed);
    assert!(
        ended < BUFFER_REPLY_WAIT / 2,
        "the session's decoder dropped {ended:?} after the close"
    );
    // The decoder goes with the session's thread, which sends nothing past it.
    let after = guest.sent.recv_timeout(Duration::from_millis(200));
    assert!(
        after.is_err(),
        "nothing of the closed session reaches the guest: {after:02x?}"
    );
    assert!(
        guest.calls.lock().is_empty(),
        "no frame decoded past the close"
    );
}

/// A create of a session's UUID (`+dec`) while the session waits for the guest's buffer closes
/// the session it replaces as a close of the UUID does: its wait ends at once, its decoder is
/// dropped, and nothing of it reaches the guest, where it would reach the new session's.
#[test]
fn a_session_a_create_replaces_is_closed_at_once() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    guest.next_of(b"Dbuf");
    let replaced = StdRuntime.now();
    let answer = guest.send(
        b"+dec",
        MessageFlags::GUEST_EXPECTS_REPLY,
        3,
        Vec::new(),
        |m| {
            m.s32(names::CODEC, i32::from_be_bytes(guest.codec));
            m.u32(names::VERSION, 6);
        },
    );
    let created = Message::parse(&answer.replies[0])
        .unwrap()
        .s32(names::ERROR);
    assert_eq!(created.unwrap(), Some(0), "the create is taken");
    while guest.dropped.load(Ordering::SeqCst) == 0
        && StdRuntime.elapsed_since(replaced) < 4 * BUFFER_REPLY_WAIT
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    let ended = StdRuntime.elapsed_since(replaced);
    assert!(
        ended < BUFFER_REPLY_WAIT / 2,
        "the replaced session's decoder dropped {ended:?} after the create"
    );
    // The decoder goes with the session's thread, which sends nothing past it.
    let after = guest.sent.recv_timeout(Duration::from_millis(200));
    assert!(
        after.is_err(),
        "nothing of the replaced session reaches the guest: {after:02x?}"
    );
}

/// The host's teardown (the device's release) closes each session as the reset does: a session
/// waiting for the guest's buffer ends that wait at once, its decoder is dropped, and nothing of
/// it reaches the guest.
#[test]
fn a_hosts_teardown_closes_each_session() {
    let guest = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest.frame(0, 0, &one_sample(&SAMPLE, None, false));
    guest.next_of(b"Dbuf");
    let Guest {
        host,
        sent,
        dropped,
        ..
    } = guest;
    let torn = StdRuntime.now();
    drop(host);
    while dropped.load(Ordering::SeqCst) == 0
        && StdRuntime.elapsed_since(torn) < 4 * BUFFER_REPLY_WAIT
    {
        std::thread::sleep(Duration::from_millis(5));
    }
    let ended = StdRuntime.elapsed_since(torn);
    assert!(
        ended < BUFFER_REPLY_WAIT / 2,
        "the session's decoder dropped {ended:?} after the teardown"
    );
    let after = sent.recv_timeout(Duration::from_millis(200));
    assert!(
        after.is_err(),
        "nothing of the session reaches the guest: {after:02x?}"
    );
}

/// A reset waits for the message in hand of a session the guest closed just before it, as an app
/// killed at the guest's shutdown leaves one: the decode in hand may still write the surface the
/// session was lent, whose pages the rebooted guest may use. The surface's `rels`, once the write
/// is done, is not sent, as the rebooted guest's kext may have given its number to another lend.
#[test]
fn a_reset_waits_for_a_session_the_guest_closed_before_it() {
    let (guest, held) = Guest::gated(Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let sample = one_sample(&SAMPLE, None, false);
    let whole = ((0, 0), (64, 48), (0, 0));
    guest.tile(0, whole, GuestUuid([0xc1; 16]), 40, &sample);
    held.entered
        .recv_timeout(NO_HANG)
        .expect("the tile's decode holds");
    let answer = guest.send(b"-uui", MessageFlags::NONE, 0, Vec::new(), |_| {});
    assert_eq!(answer.status, 0, "the close is taken");

    guest.host.end_sessions();
    assert_eq!(
        guest.host.sessions_left(Duration::from_millis(200)),
        1,
        "the closed session's decode in hand may still write"
    );
    held.release.send(()).unwrap();
    assert_eq!(guest.host.sessions_left(NO_HANG), 0);
    assert!(guest.quiet(), "nothing of the session past the reset");
}

/// The surfaces a session was lent go back though the guest closes it (`-uui`, which the kext
/// sends for a client that died): the one a tile decodes into, once that decode is done, and that
/// of the tile behind it, which is never decoded. Nothing else of the session reaches the guest.
/// The kext holds a lend until its `rels`, 64 at most: lends kept back at each close left later
/// sessions none, and the guest's hardware video failed until its reboot.
#[test]
fn a_session_the_guest_closes_gives_back_the_surfaces_it_was_lent() {
    let (guest, held) = Guest::gated(Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let sample = one_sample(&SAMPLE, None, false);
    let whole = ((0, 0), (64, 48), (0, 0));
    guest.tile(0, whole, GuestUuid([0xc1; 16]), 40, &sample);
    held.entered
        .recv_timeout(NO_HANG)
        .expect("the first tile's decode holds");
    guest.tile(1, whole, GuestUuid([0xc2; 16]), 41, &sample);

    let answer = guest.send(b"-uui", MessageFlags::NONE, 0, Vec::new(), |_| {});
    assert_eq!(answer.status, 0, "the close is taken");
    assert!(guest.quiet(), "a decode in hand may still write");
    // Two releases: a second decode, were it to come, would not hold the session's thread.
    for _ in 0..2 {
        held.release.send(()).unwrap();
    }
    assert_eq!(guest.next(), surface_release(&[40]), "the tile in hand's");
    assert_eq!(guest.next(), surface_release(&[41]), "the one behind it");
    assert!(guest.quiet(), "nothing else of the closed session");
    let written: Vec<u64> = guest.calls.lock().iter().map(|c| c.2).collect();
    assert_eq!(written, [40], "no tile decoded past the close");
}

/// The device's reset ends a session whose tile is decoding ([`Host::end_sessions`]): the
/// reset's wait ([`Host::sessions_left`]) does not end while that decode may still write the
/// guest's surface, and ends once it has. Past the wait nothing of the session writes the guest's
/// memory or reaches the guest: the tile the guest sent behind it is never decoded, however long
/// after, its decoder is dropped, and the session's UUID is answered as one with none.
#[test]
fn a_reset_waits_for_the_write_in_hand_and_no_session_writes_past_it() {
    let (guest, held) = Guest::gated(Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let sample = one_sample(&SAMPLE, None, false);
    let whole = ((0, 0), (64, 48), (0, 0));
    guest.tile(0, whole, GuestUuid([0xc1; 16]), 40, &sample);
    held.entered
        .recv_timeout(NO_HANG)
        .expect("the first tile's decode holds");
    guest.tile(1, whole, GuestUuid([0xc2; 16]), 41, &sample);

    guest.host.end_sessions();
    assert_eq!(
        guest.host.sessions_left(Duration::from_millis(200)),
        1,
        "a decode in hand may still write"
    );
    assert!(guest.calls.lock().is_empty());
    // Two releases: a second decode, were it to come, would not hold the session's thread.
    for _ in 0..2 {
        held.release.send(()).unwrap();
    }
    assert_eq!(guest.host.sessions_left(NO_HANG), 0);
    let written = |guest: &Guest| -> Vec<u64> { guest.calls.lock().iter().map(|c| c.2).collect() };
    assert_eq!(
        written(&guest),
        [40],
        "the decode in hand, before the wait ended"
    );
    assert_eq!(guest.dropped.load(Ordering::SeqCst), 1, "its decoder");
    assert!(
        guest.quiet(),
        "nothing reaches the guest from the ended session"
    );
    assert_eq!(written(&guest), [40], "the tile behind it, never");

    let answer = guest.send(
        b"dtil",
        MessageFlags::GUEST_EXPECTS_REPLY,
        202,
        vec![Arc::new(Surface(42))],
        |_| {},
    );
    assert_eq!(answer.status, status::SESSION_NOT_FOUND);
    assert_eq!(guest.next(), surface_release(&[42]));
}

/// A `dtil` in fragments that lends its surface with its first fragment lands in that surface:
/// the surface is held, with nothing sent, until the tile's last fragment, and goes back after
/// the tile's reply.
#[test]
fn a_tile_in_fragments_lands_in_the_surface_its_first_fragment_lends() {
    let guest = Guest::with_tiles(Ok(Decoded::Landed(LandedBy::Hardware)), Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let buffer = GuestUuid([0xc5; 16]);
    let sample = one_sample(&SAMPLE, None, false);
    let whole: &[u8] = &sample;
    let mut rest: &[u8] = &[];
    let first = guest.send(
        b"dtil",
        MessageFlags::MORE_FRAGMENTS,
        0,
        vec![Arc::new(Surface(36))],
        |m| {
            m.s64(names::TILE, 0);
            m.i32_pair(names::TILE_SOURCE_ORIGIN, ValueType::Point, (0, 0));
            m.i32_pair(names::TILE_SOURCE_SIZE, ValueType::Size, (64, 48));
            m.uuid(names::PIXEL_BUFFER_UUID, buffer);
            m.i32_pair(names::TILE_OUTPUT_POINT, ValueType::Point, (0, 0));
            m.u32(names::DECODE_FLAGS, 1);
            let limit = m.len() + crate::paravirt::message::PARAMETER_HEADER_SIZE + 8;
            rest = m.sample_buffer_with_limit(names::SAMPLE_BUFFER, limit, whole);
        },
    );
    assert_eq!(first.status, 0);
    assert!(!rest.is_empty(), "the sample goes in two fragments");
    assert!(
        guest.quiet(),
        "nothing for the first fragment: its surface is held"
    );
    guest.send(
        b"dtil",
        MessageFlags::GUEST_EXPECTS_REPLY,
        200,
        Vec::new(),
        |m| {
            m.sample_buffer_with_limit(names::SAMPLE_BUFFER, usize::MAX, rest);
        },
    );
    guest.tile_emitted(0, 0, buffer, 36);
    assert_eq!(guest.calls.lock().len(), 1, "the tile decoded once");
    assert!(guest.quiet());
}

#[test]
fn a_tile_the_host_cannot_place_is_emitted_with_a_parameter_error_undecoded() {
    let guest = Guest::with_tiles(Ok(Decoded::Landed(LandedBy::Hardware)), Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let buffer = GuestUuid([0xc2; 16]);
    for (tile, region) in [
        (0, ((0, 0), (64, 48), (4, 0))),
        (1, ((1, 0), (62, 48), (0, 0))),
        (2, ((0, 0), (0, 48), (0, 0))),
        (3, ((0, -2), (64, 48), (0, 0))),
    ] {
        guest.tile(tile, region, buffer, 33, &one_sample(&SAMPLE, None, false));
        guest.tile_emitted(tile, status::PARAMETER, buffer, 33);
    }
    assert!(guest.calls.lock().is_empty());
}

/// A tile whose picture predicts from a reference the decoder does not hold lands nothing, and is
/// emitted with `kVTVideoDecoderReferenceMissingErr`, as a frame is, the next getting the sets.
#[test]
fn a_tile_whose_reference_is_missing_is_emitted_with_that_status_and_the_next_gets_the_sets() {
    let guest = Guest::with_tiles(Ok(Decoded::ReferenceMissing), Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let buffer = GuestUuid([0xc4; 16]);
    for tile in 0..2 {
        guest.tile(
            tile,
            ((0, 0), (64, 48), (0, 0)),
            buffer,
            35,
            &one_sample(&SAMPLE, None, false),
        );
        let missing = status::VIDEO_DECODER_REFERENCE_MISSING;
        guest.tile_emitted(tile, missing, buffer, 35);
    }
    let calls = guest.calls.lock();
    assert_eq!(calls.len(), 2);
    assert!(calls.iter().all(|(sets, _, _)| *sets == annex_b_sets()));
}

#[test]
fn a_tile_that_does_not_decode_is_emitted_with_its_status_and_the_next_gets_the_sets() {
    let guest = Guest::with_tiles(Err(status::VIDEO_DECODER_BAD_DATA), Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let buffer = GuestUuid([0xc3; 16]);
    for tile in 0..2 {
        guest.tile(
            tile,
            ((0, 0), (64, 48), (0, 0)),
            buffer,
            34,
            &one_sample(&SAMPLE, None, false),
        );
        guest.tile_emitted(tile, status::VIDEO_DECODER_BAD_DATA, buffer, 34);
    }
    let calls = guest.calls.lock();
    assert_eq!(calls.len(), 2);
    assert!(calls.iter().all(|(sets, _, _)| *sets == annex_b_sets()));
}

/// A `vpcC` record's payload, version 1: `profile`, level 3.1, `bit_depth`, `chroma`
/// subsampling, `full_range`, BT.709.
fn vpcc(profile: u8, bit_depth: u8, chroma: u8, full_range: bool) -> Vec<u8> {
    let packed = (bit_depth << 4) | (chroma << 1) | u8::from(full_range);
    vec![1, 0, 0, 0, profile, 31, packed, 1, 1, 1, 0, 0]
}

#[test]
fn each_vp9_stream_lands_in_its_format_or_is_refused_at_its_start() {
    let mut started = Vec::new();
    // profile, bit depth, chroma subsampling, range, and the format its frames land in, on an arm
    // that lands 4:2:2 and 4:4:4 pictures too.
    for (profile, depth, chroma, full_range, format) in [
        (0, 8, 1, false, Some(b"420v")),
        (0, 8, 0, true, Some(b"420f")),
        (2, 10, 1, false, Some(b"x420")),
        (2, 10, 1, true, Some(b"xf20")),
        (2, 12, 1, false, Some(b"tv20")),
        (1, 8, 2, false, Some(b"422v")),
        (1, 8, 3, true, Some(b"444f")),
        (3, 10, 2, false, Some(b"x422")),
        (3, 10, 3, false, Some(b"x444")),
        (3, 12, 2, true, Some(b"tf22")),
        (3, 12, 3, false, Some(b"tv44")),
        // A profile of another chroma format or depth than it codes.
        (1, 8, 1, false, None),
        (3, 8, 3, false, None),
        (2, 10, 3, false, None),
    ] {
        let what = format!("profile {profile}, {depth} bits, chroma {chroma}, {full_range}");
        let record = vpcc(profile, depth, chroma, full_range);
        let guests = starts_in(Codec::Vp9, &record, true, format, &what);
        started.push((what, guests));
    }
    // An arm that lands 4:2:0 pictures alone refuses the rest at their start.
    let p1 = vpcc(1, 8, 3, false);
    let what = "profile 1 on a 4:2:0 arm".to_owned();
    let guests = starts_in(Codec::Vp9, &p1, false, None, &what);
    started.push((what, guests));
    all_quiet(&started);
    // A record that does not read, or is not there, or is of version 0, refuses the session.
    let mut version_0 = vpcc(0, 8, 1, false);
    version_0[0] = 0;
    for record in [Vec::new(), vec![1; 11], version_0] {
        let config = DecoderConfig {
            codec: Codec::Vp9,
            width: 64,
            height: 48,
            record,
        };
        assert_eq!(
            read_record(&config).err(),
            Some(status::VIDEO_DECODER_UNSUPPORTED_DATA_FORMAT)
        );
    }
}

#[test]
fn a_vp9_sample_goes_to_the_backend_whole_with_no_parameter_sets() {
    let guest = Guest::of(Codec::Vp9, Ok(Decoded::Landed(LandedBy::Hardware)), None);
    guest.start(&vpcc(0, 8, 1, false));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    let buffer = GuestUuid([0xb0; 16]);
    // A frame's first bytes in a superframe of one, its index's sizes two bytes each, as a
    // container holds it: the host neither splits nor converts it.
    let superframe = [0x82, 0x49, 0x83, 0x86, 0x40, 0xc8, 0x05, 0x00, 0xc8];
    for frame in 0..2 {
        guest.frame(frame, 0, &one_sample(&superframe, None, false));
        let (dbuf, _) = guest.next_of(b"Dbuf");
        guest.answer(&dbuf, 0, Some((buffer, 7)));
        let (demt, emitted) = guest.next_of(b"Demt");
        assert_eq!(status_of(&emitted), Some(0));
        guest.answer(&demt, 0, None);
        assert_eq!(guest.next(), surface_release(&[7]), "the surface goes back");
        guest.next_of(b"dfrm");
    }
    let calls = guest.calls.lock();
    assert_eq!(calls.len(), 2);
    for call in calls.iter() {
        assert_eq!(*call, (Vec::new(), superframe.to_vec(), 7));
    }
}

#[test]
fn a_refused_vp9_stream_is_named_by_its_profile_chroma_depths_and_size() {
    let arm = FakeBackend::landing();
    let refused = undecoded_on(&arm, Codec::Vp9, vpcc(1, 8, 1, false)).expect("refused");
    assert_eq!(
        refused.to_string(),
        "unsupported: VP9 of a chroma format its profile does not code (VP9 profile 1, \
         chroma_format_idc 1, luma 8 bits, chroma 8 bits, 64x48)"
    );
    assert_eq!(
        refused.kind(),
        "VP9 profile one chroma format one, luma eight bits, chroma eight bits"
    );
    // RGB, which a record names with matrixCoefficients 0.
    let mut rgb = vpcc(1, 8, 3, true);
    rgb[9] = 0;
    let rgb = undecoded_on(&arm, Codec::Vp9, rgb).expect("refused");
    assert_eq!(rgb.why, "unsupported: VP9 in the RGB colour space");
    // Decoded on an arm that lands 4:2:2 and 4:4:4 pictures too.
    let range_extensions = RangeExtensions(FakeBackend::landing());
    for decoded in [
        vpcc(2, 10, 0, false),
        vpcc(2, 12, 1, false),
        vpcc(1, 8, 3, false),
    ] {
        assert_eq!(undecoded_on(&range_extensions, Codec::Vp9, decoded), None);
    }
}

mod av1;
mod late;
mod left_out;
mod missing;
