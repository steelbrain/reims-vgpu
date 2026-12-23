use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::wire::RGFX_VIDEO_CODEC_H264;
#[cfg(target_os = "linux")]
use reims_vgpu_video::core::backend::DeviceWrite;
#[cfg(target_os = "linux")]
use reims_vgpu_video::core::device_memory::GuestTarget;
use reims_vgpu_video::core::device_memory::MemoryLife;
use reims_vgpu_video::core::device_wait::Unfinished;
use reims_vgpu_video::core::runtime::{Counted, StdRuntime};
use reims_vgpu_vulkan::core::platform::resource::SurfaceHandle;
use reims_vgpu_vulkan::core::testkit::FakePlatform;
use reims_vgpu_vulkan::core::testkit::calllog::Arg;
use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;

#[cfg(target_os = "linux")]
use super::super::vaapi::{ScratchCopier, ScratchSource, stand_in_fills};
use super::*;

type P = FakePlatform;
type FakeBuffer = <P as Platform>::Buffer;

/// `MTLResourceStorageModePrivate`: a device cache's storage, with no host bytes.
const PRIVATE: u64 = 2 << 4;
/// What the output's bytes hold before a picture lands.
const UNTOUCHED: u8 = 0xee;
const COPY: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";
const FILL: &str = "fillBuffer:range:value:";
const RENDER: &str = "renderCommandEncoderWithDescriptor:";
/// What a short picture of the tests' covers of the planes of [`planes`]: its luma's 64 bytes of
/// its first 40 rows, and its chroma's of its first 20.
const SHORT: [Extent; 2] = [
    Extent {
        row_bytes: 64,
        rows: 40,
    },
    Extent {
        row_bytes: 64,
        rows: 20,
    },
];

fn buffer(p: &FakePlatform, len: u64, options: u64) -> FakeBuffer {
    let b = (p
        .device()
        .new_buffer_of_length(OnFault::Return, len, options))
    .unwrap()
    .unwrap();
    if options == STORAGE_SHARED {
        // SAFETY: the fake's Shared buffer holds `len` host bytes.
        unsafe { std::ptr::write_bytes(b.contents().as_ptr::<u8>(), UNTOUCHED, len as usize) };
    }
    b
}

/// The bytes of `b`, a Shared buffer of the fake's.
fn bytes(b: &FakeBuffer) -> Vec<u8> {
    // SAFETY: the fake's Shared buffer holds `length` host bytes.
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr::<u8>(), b.length() as usize) }.to_vec()
}

/// The argument of a render encoder's make for a plane's clear to zeros: a pass whose one colour
/// attachment is `image`, loaded by a clear and stored.
fn clears(image: &<P as Platform>::Texture) -> Arg {
    use reims_vgpu_vulkan::core::platform::types::ClearColor;
    use reims_vgpu_vulkan::core::platform::values::{AttachmentDesc, RenderPassDesc};
    let pass: RenderPassDesc<'_, P> = RenderPassDesc::of_color(AttachmentDesc {
        load_action: 2,
        store_action: 1,
        clear: ClearColor::default(),
        ..AttachmentDesc::color(image)
    });
    Arg::val(&pass)
}

/// What the decoder and its pictures saw, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Seen {
    Sets(Vec<u8>),
    /// An access unit: its host address and length.
    Unit(usize, usize),
    /// An access unit whose picture lands nowhere.
    Passed(Vec<u8>),
    /// The wait for the last picture passed, so many of them waited for by then.
    Waited(usize),
    /// A picture's landing: whether each plane's host bytes were staged.
    Landed {
        luma: bool,
        chroma: bool,
    },
}

type Log = Arc<Mutex<Vec<Seen>>>;

/// How a picture of the test's lands.
enum Picture {
    /// Each plane's crop rows of `fill`, written through `Landing::host`.
    Fill(u8, Log),
    /// The same by `Landing::copy_rows`.
    Cpu(u8, Log),
    /// As `Fill`, once its gate opens, said as it reaches the gate.
    Gated(u8, Log, Gate),
    /// A failure to land.
    Fail,
    /// A failure to land once `go` is sent, after its decode was said done.
    FailDone(mpsc::Receiver<()>),
    /// As `Fill`, once `go` is sent, after its decode was said done and `told` sent: the rest of
    /// a landing behind its decode, as the VA-API arm's video processing and its draw on Windows.
    DoneGated(u8, Log, mpsc::Sender<()>, mpsc::Receiver<()>),
    /// As `Fill`, of a decode the hardware answered failed.
    FailedFill(u8, Log),
    /// `fill` by `Landing::copy_rows` from sources of what `only` covers of each plane.
    CpuOnly(u8, [Extent; 2]),
    /// `fill` in what `only` covers of each plane's host bytes, said once they are asked
    /// (`Landing::writes_only`), as the VA-API arm's CPU copy says it.
    HostOnly(u8, [Extent; 2]),
    /// As `CpuOnly`, said first, before the planes' host bytes are asked, as the NVDEC arm says
    /// it.
    SaidCpuOnly(u8, [Extent; 2]),
    /// What the hardware writes into the planes where they lie, saying first that it covers
    /// `only` of them; the planes' bytes here are left alone.
    InPlaceOnly([Extent; 2]),
    /// Landed by the GPU's copy into the output's device caches from a scratch the hardware
    /// wrote, as the VA-API arm's GPU copier lands it.
    GpuCopied,
    /// A failure to land in the output's device caches, which the hardware wrote, its work
    /// stopped ([`Landing::failed_in_caches`]).
    FailInCaches,
    /// A failure to land in the output's device caches whose work ran past its deadline: the
    /// work it keeps on the landing's thread, where it keeps one, which its device is done with
    /// once the flag is set ([`Stuck`]).
    StallInCaches(Option<Arc<AtomicBool>>),
    /// A failure to land in the output's pages, where they lie, whose work ran past its
    /// deadline, as NVDEC's copies into the pages or VA-API's video processing into their import
    /// fail: the work it keeps on the landing's thread, which its device is done with once the
    /// flag is set ([`Stuck`]).
    StallInPages(Arc<AtomicBool>),
    /// A failure to land whose work ran past its deadline and writes nothing the landing lent
    /// ([`Unlent`]), as NVDEC's decode past its deadline before its copies were made: in the
    /// output's device caches ([`Landing::failed_in_caches`]) where the flag says so, else in its
    /// pages. The work is kept on the landing's thread until the given flag is set.
    StallUnlent(Arc<AtomicBool>, bool),
    /// Copied into the output's device caches by the VA-API arm's GPU copier, as it lands a
    /// picture the driver declined to write there (`super::vaapi`'s `gpu_copy`), from a scratch
    /// the picture leaves as the copier made it ([`Blank`]).
    #[cfg(target_os = "linux")]
    CopiedByGpu(Arc<Mutex<ScratchCopier<P>>>),
}

/// Where a picture of the test's waits before it lands ([`Picture::Gated`]): it says on `at` that
/// it reached the gate, then waits for `go`.
struct Gate {
    at: mpsc::Sender<()>,
    go: mpsc::Receiver<()>,
}

/// The test's side of a [`Gate`]: whether the landing thread reached it, and its opening.
struct GateKey {
    at: mpsc::Receiver<()>,
    go: mpsc::Sender<()>,
}

/// A closed gate, and its key.
fn gate() -> (GateKey, Gate) {
    let (at, reached) = mpsc::channel();
    let (go, gated) = mpsc::channel();
    (GateKey { at: reached, go }, Gate { at, go: gated })
}

impl GateKey {
    /// Whether the landing thread reached the gate within 10 s, where it holds its picture, its
    /// landing not begun: a test knows it is there, where a real sleep only hopes it is.
    fn reached(&self) -> bool {
        self.at.recv_timeout(Duration::from_secs(10)).is_ok()
    }

    /// Opens the gate.
    fn open(&self) {
        self.go.send(()).unwrap();
    }
}

/// A 96x64 picture of 8 bits, the size of [`planes`]' luma plane, whose source leaves the
/// copier's scratch as it was made.
#[cfg(target_os = "linux")]
struct Blank;

#[cfg(target_os = "linux")]
impl ScratchSource for Blank {
    fn bit_depth(&self) -> u32 {
        8
    }

    fn crop_origin(&self) -> (u32, u32) {
        (0, 0)
    }

    fn coded_size(&self) -> (u32, u32) {
        (96, 64)
    }

    fn width(&self) -> u32 {
        96
    }

    fn height(&self) -> u32 {
        64
    }

    fn write_into(&self, _: &GuestTarget<'_>) -> Result<DeviceWrite, BackendError> {
        Ok(DeviceWrite::Written)
    }
}

/// A stalled picture's work, kept on the process's list until its device is done with it, once
/// the flag is set.
struct Stuck(Arc<AtomicBool>);

impl Unfinished for Stuck {
    fn finished(&mut self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// A stalled picture's work that writes nothing the landing lent ([`Unfinished::writes_lent`]),
/// as NVDEC's decode past its deadline before its copies were made: kept until the flag is set.
struct Unlent(Arc<AtomicBool>);

impl Unfinished for Unlent {
    fn finished(&mut self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    fn writes_lent(&self) -> bool {
        false
    }
}

impl HostPicture<P> for Picture {
    fn land(self: Box<Self>, to: &mut Landing<'_, P>) -> Result<(), BackendError> {
        let fill = |to: &mut Landing<'_, P>, fill: u8, log: &Log| {
            let planes = to.host()?;
            for plane in [&planes.luma, &planes.chroma] {
                for row in 0..plane.rows {
                    let at = plane.at.wrapping_add(row * plane.bytes_per_row);
                    // SAFETY: the plane's rows lie in its host bytes (`Landing::host`'s word).
                    unsafe {
                        std::ptr::write_bytes(at.as_ptr::<u8>(), fill, plane.row_bytes as usize);
                    }
                }
            }
            let landed = Seen::Landed {
                luma: planes.luma.staged,
                chroma: planes.chroma.staged,
            };
            log.lock().push(landed);
            Ok::<(), BackendError>(())
        };
        match *self {
            Picture::Fill(n, log) => fill(to, n, &log),
            Picture::Gated(n, log, gate) => {
                let _ = gate.at.send(());
                gate.go.recv().unwrap();
                fill(to, n, &log)
            }
            Picture::Cpu(n, log) => {
                let rows = vec![n; 4096 * 128];
                let source = |p: &OutputPlane<P>| SourcePlane {
                    at: rows.as_ptr(),
                    bytes_per_row: 4096,
                    row_bytes: p.row_bytes as usize,
                    rows: p.height as usize,
                };
                let (luma, chroma) = (source(to.luma), source(to.chroma));
                // SAFETY: `rows` holds 128 rows of 4096 bytes, apart from the output.
                unsafe { to.copy_rows(luma, chroma) }?;
                log.lock().push(Seen::Landed {
                    luma: to.luma.cached,
                    chroma: to.chroma.cached,
                });
                Ok(())
            }
            Picture::Fail => Err("the hardware failed".into()),
            Picture::FailDone(go) => {
                go.recv().unwrap();
                to.decode_done();
                Err("the GPU failed the copy".into())
            }
            Picture::DoneGated(n, log, told, go) => {
                to.decode_done();
                told.send(()).unwrap();
                go.recv().unwrap();
                fill(to, n, &log)
            }
            Picture::FailedFill(n, log) => {
                to.hardware_failed("status 8".to_owned());
                fill(to, n, &log)
            }
            Picture::CpuOnly(n, only) => {
                let rows = vec![n; 4096 * 128];
                let source = |extent: Extent| SourcePlane {
                    at: rows.as_ptr(),
                    bytes_per_row: 4096,
                    row_bytes: extent.row_bytes as usize,
                    rows: extent.rows as usize,
                };
                // SAFETY: `rows` holds 128 rows of 4096 bytes, apart from the output.
                unsafe { to.copy_rows(source(only[0]), source(only[1])) }
            }
            Picture::HostOnly(n, only) => {
                let planes = to.host()?;
                to.writes_only(only)?;
                for (plane, extent) in [(&planes.luma, only[0]), (&planes.chroma, only[1])] {
                    for row in 0..extent.rows {
                        let at = plane.at.wrapping_add(row * plane.bytes_per_row);
                        // SAFETY: the extent lies in the plane's rows, in its host bytes
                        // (`Landing::host`'s word).
                        unsafe {
                            let len = extent.row_bytes as usize;
                            std::ptr::write_bytes(at.as_ptr::<u8>(), n, len);
                        }
                    }
                }
                Ok(())
            }
            Picture::SaidCpuOnly(n, only) => {
                to.writes_only(only)?;
                Box::new(Picture::CpuOnly(n, only)).land(to)
            }
            Picture::InPlaceOnly(only) => to.writes_only(only),
            Picture::GpuCopied => {
                to.copied_by_gpu();
                Ok(())
            }
            Picture::FailInCaches => {
                let failed = "the hardware failed the decode".into();
                Err(to.failed_in_caches(&[to.luma], Failed::Stopped, failed))
            }
            Picture::StallInCaches(kept) => {
                let since = KeptMark::here();
                if let Some(done) = kept {
                    let runtime = StdRuntime::shared();
                    Lingering::process(&runtime)
                        .keep("a test's stalled write", Box::new(Stuck(done)));
                }
                let failed = "the hardware's write ran past its deadline".into();
                Err(to.failed_in_caches(&[to.luma], Failed::Stalled(since), failed))
            }
            Picture::StallInPages(done) => {
                let runtime = StdRuntime::shared();
                Lingering::process(&runtime).keep("a test's stalled write", Box::new(Stuck(done)));
                Err("the hardware's write ran past its deadline".into())
            }
            Picture::StallUnlent(done, in_caches) => {
                let since = KeptMark::here();
                let runtime = StdRuntime::shared();
                Lingering::process(&runtime)
                    .keep("a test's stalled decode", Box::new(Unlent(done)));
                let failed = "the hardware's decode ran past its deadline".into();
                if in_caches {
                    Err(to.failed_in_caches(&[to.luma], Failed::Stalled(since), failed))
                } else {
                    Err(failed)
                }
            }
            #[cfg(target_os = "linux")]
            Picture::CopiedByGpu(copier) => {
                match (copier.lock()).copy_picture(&Blank, to.luma, to.chroma)? {
                    DeviceWrite::Written => {
                        to.copied_by_gpu();
                        Ok(())
                    }
                    DeviceWrite::Declined(why) => Err(why.into()),
                }
            }
        }
    }
}

/// A decoder that logs what it is handed and answers `answers` in turn (an error as it is, a
/// picture of the stream that does not decode's [`picture_error`] among them): a picture of
/// `Fill(n)` for decode `n` once they run out.
struct Decoder {
    log: Log,
    answers: VecDeque<Result<Option<Picture>, BackendError>>,
    decoded: u8,
    most_unlanded: usize,
}

/// A picture that lands nowhere, which logs its wait.
struct Passed(Log);

impl PassedPicture for Passed {
    fn wait(self: Box<Self>) -> Result<(), BackendError> {
        let mut log = self.0.lock();
        let waited = log.iter().filter(|s| matches!(s, Seen::Waited(_))).count();
        log.push(Seen::Waited(waited + 1));
        Ok(())
    }
}

impl HostDecoder<P> for Decoder {
    fn passes(&self) -> bool {
        true
    }

    fn pass(&mut self, au: &[u8]) -> Result<Option<Box<dyn PassedPicture>>, BackendError> {
        self.log.lock().push(Seen::Passed(au.to_vec()));
        Ok(Some(Box::new(Passed(Arc::clone(&self.log)))))
    }

    fn parameter_sets(&mut self, sets: &[u8]) -> Result<(), BackendError> {
        self.log.lock().push(Seen::Sets(sets.to_vec()));
        Ok(())
    }

    fn decode(
        &mut self,
        au: &[u8],
        _output: &DecodeOutput<P>,
    ) -> Result<Option<Box<dyn HostPicture<P>>>, BackendError> {
        (self.log.lock()).push(Seen::Unit(au.as_ptr().addr(), au.len()));
        self.decoded += 1;
        let answer = (self.answers.pop_front())
            .unwrap_or_else(|| Ok(Some(Picture::Fill(self.decoded, Arc::clone(&self.log)))));
        let picture = answer?;
        Ok(picture.map(|p| Box::new(p) as Box<dyn HostPicture<P>>))
    }

    fn most_unlanded(&self) -> usize {
        self.most_unlanded
    }
}

/// A session over a decoder answering `answers`, and the log it keeps, that spares 8 pictures.
fn session(
    p: &FakePlatform,
    answers: Vec<Result<Option<Picture>, BackendError>>,
    log: &Log,
) -> HostVideoSession<P> {
    session_sparing(p, answers, log, 8)
}

/// [`session`]'s, its decoder sparing `most_unlanded` pictures.
fn session_sparing(
    p: &FakePlatform,
    answers: Vec<Result<Option<Picture>, BackendError>>,
    log: &Log,
    most_unlanded: usize,
) -> HostVideoSession<P> {
    let decoder = Decoder {
        log: Arc::clone(log),
        answers: answers.into(),
        decoded: 0,
        most_unlanded,
    };
    HostVideoSession::new(
        &p.device(),
        StdRuntime::shared(),
        RGFX_VIDEO_CODEC_H264,
        "test",
        Box::new(decoder),
    )
    .unwrap()
}

/// The planes of an output in `luma` and `chroma`: a 96x64 luma plane of 96-byte rows, 128
/// apart, at 0, and its 48x32 chroma plane at 8192 (each at 4096 rows' pitch where `pitch`
/// says so).
fn planes<'a>(
    luma: &'a FakeBuffer,
    chroma: &'a FakeBuffer,
    row_bytes: u64,
) -> (VideoPlane<'a, P>, VideoPlane<'a, P>) {
    let plane = |buffer: &'a FakeBuffer, offset, width, height| VideoPlane {
        buffer,
        offset,
        bytes_per_row: 128,
        row_bytes,
        width,
        height,
        cached: buffer.contents().is_null(),
        pages: None,
        cache: None,
        rows_room: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    (plane(luma, 0, 96, 64), plane(chroma, 8192, 48, 32))
}

fn decode<'a>(
    bitstream: &'a FakeBuffer,
    (luma, chroma): (VideoPlane<'a, P>, VideoPlane<'a, P>),
) -> VideoDecode<'a, P> {
    VideoDecode {
        bitstream,
        offset: 256,
        size: 100,
        luma,
        chroma,
        output_rows: 0,
    }
}

fn event_of(s: &HostVideoSession<P>) -> &<P as Platform>::SharedEvent {
    match s.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    }
}

/// Whether `b`'s rows of a plane at `offset`, `rows` of them 128 apart, hold `fill` in their
/// first `row_bytes` and nothing else.
fn holds(b: &[u8], offset: usize, rows: usize, row_bytes: usize, fill: u8) -> bool {
    (0..rows).all(|row| {
        let at = offset + row * 128;
        b[at..at + row_bytes].iter().all(|&x| x == fill)
            && b[at + row_bytes..at + 128].iter().all(|&x| x == UNTOUCHED)
    })
}

/// Whether `b`'s rows of a plane at `offset`, `rows` of them 128 apart, each of `row_bytes`, hold
/// `fill` in what `kept` covers of them, zeros in the rest of their `row_bytes`, and nothing past
/// those in each row.
fn holds_over_zeros(
    b: &[u8],
    offset: usize,
    (rows, row_bytes): (usize, usize),
    fill: u8,
    kept: Extent,
) -> bool {
    let (kept_rows, kept_bytes) = (kept.rows as usize, kept.row_bytes as usize);
    (0..rows).all(|row| {
        let at = offset + row * 128;
        let filled = if row < kept_rows { kept_bytes } else { 0 };
        b[at..at + filled].iter().all(|&x| x == fill)
            && b[at + filled..at + row_bytes].iter().all(|&x| x == 0)
            && b[at + row_bytes..at + 128].iter().all(|&x| x == UNTOUCHED)
    })
}

/// Lands `picture` in `output` on `stage` as the landing thread does, its command buffers
/// completed by their waits.
fn land_in(
    picture: Picture,
    output: &DecodeOutput<P>,
    stage: &mut Stage<P>,
) -> Result<Way, BackendError> {
    let clock = StdRuntime::shared();
    let landed = Arc::new(Landed::default());
    let (way, _, _) = land(Box::new(picture), output, stage, &*clock, &landed)?;
    Ok(way)
}

/// A decode hands the decoder its parameter sets, then its access unit in place in the
/// bitstream's buffer; one with no parameter sets hands the access unit alone. Each answers the
/// next value, signalled once its picture landed.
/// A decode session's event is a shared event, which a failure's post can wait on for the work a
/// walk handed the session (`decode::video`'s `wait_for_hand_offs`): VA-API's and NVDEC's
/// sessions, Windows' among them, are this type.
#[test]
fn a_decode_session_s_event_is_shared() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    assert!(matches!(s.event(), EventRef::Shared(_)));
}

#[test]
fn a_decode_hands_its_parameter_sets_then_its_access_unit_in_place() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let sets = [0, 0, 0, 1, 0x67, 0x42];
    let at = bitstream.contents().addr() + 256;
    s.parameter_sets(&sets).unwrap();
    assert_eq!(
        s.decode(&decode(&bitstream, planes(&pages, &pages, 96)))
            .unwrap()
            .value,
        1
    );
    assert_eq!(
        s.decode(&decode(&bitstream, planes(&pages, &pages, 96)))
            .unwrap()
            .value,
        2
    );
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    // The landings run on the landing thread, beside the decodes: the decoder's calls are in
    // order among themselves.
    let (landed, handed): (Vec<Seen>, Vec<Seen>) =
        (log.lock().iter().cloned()).partition(|seen| matches!(seen, Seen::Landed { .. }));
    assert_eq!(
        handed,
        [
            Seen::Sets(sets.to_vec()),
            Seen::Unit(at, 100),
            Seen::Unit(at, 100)
        ]
    );
    let in_pages = Seen::Landed {
        luma: false,
        chroma: false,
    };
    assert_eq!(landed, [in_pages.clone(), in_pages]);
}

/// A session made again from what another saved hands its decoder the pictures that one kept,
/// landing nowhere, at its next decode and before it, holding no more of them than the decoder
/// spares; at a picture that starts afresh it hands it none. Each saves again as the first would.
#[test]
fn a_session_goes_on_from_what_another_saved() {
    let p = FakePlatform::new();
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    // An access unit of one slice, of 100 bytes with its start code: an IDR picture's, or a P's.
    let unit = |kind: u8, n: u8| {
        let bitstream = buffer(&p, 4096, STORAGE_SHARED);
        let mut au = vec![n | 0x80; 100];
        au[..5].copy_from_slice(&[0, 0, 0, 1, kind]);
        // SAFETY: the fake's Shared buffer holds 4096 host bytes.
        let to = unsafe { bitstream.contents().as_ptr::<u8>().add(256) };
        // SAFETY: as above, and nothing else uses them yet.
        unsafe { std::ptr::copy_nonoverlapping(au.as_ptr(), to, au.len()) };
        (bitstream, au)
    };
    let (idr, idr_bytes) = unit(0x65, 1);
    let (second, second_bytes) = unit(0x41, 2);
    let (third, _) = unit(0x41, 3);
    let hand = |s: &HostVideoSession<P>, unit: &FakeBuffer| {
        let decode = decode(unit, planes(&pages, &pages, 96));
        s.decode(&decode).unwrap().value
    };
    let first = session(&p, vec![], &Log::default());
    hand(&first, &idr);
    assert_eq!((first.is_savable(), first.saved()), (false, None));
    let first = session(&p, vec![], &Log::default());
    first.keep_for_save();
    hand(&first, &idr);
    hand(&first, &second);
    assert!(first.is_savable());
    let saved = first.saved().unwrap();

    let again = |unit: &FakeBuffer| {
        let log = Log::default();
        let s = session_sparing(&p, vec![], &log, 1);
        assert!(!s.restore(&saved[1..]), "bytes no session saved");
        assert!(s.restore(&saved));
        assert_eq!(s.saved().as_ref(), Some(&saved), "before its next decode");
        assert_eq!(hand(&s, unit), 1);
        let handed: Vec<_> = (log.lock().iter())
            .filter(|seen| !matches!(seen, Seen::Landed { .. }))
            .cloned()
            .collect();
        (handed, s.saved())
    };
    let at = |unit: &FakeBuffer| Seen::Unit(unit.contents().addr() + 256, 100);
    let (handed, after) = again(&third);
    assert_eq!(
        handed,
        [
            Seen::Passed(idr_bytes),
            Seen::Waited(1),
            Seen::Passed(second_bytes),
            Seen::Waited(2),
            at(&third)
        ]
    );
    hand(&first, &third);
    assert_eq!(after, first.saved());
    let (handed, after) = again(&idr);
    assert_eq!(handed, [at(&idr)]);
    hand(&first, &idr);
    assert_eq!(after, first.saved());

    // Parameter sets that come before the first decode go after what was kept, in their place.
    let (sets, log) = ([0, 0, 0, 1, 0x67, 0x42], Log::default());
    let s = session_sparing(&p, vec![], &log, 1);
    assert!(s.restore(&saved));
    s.parameter_sets(&sets).unwrap();
    assert!(log.lock().is_empty(), "the decoder is handed what was kept first");
    hand(&s, &third);
    let handed: Vec<_> = (log.lock().iter())
        .filter(|seen| !matches!(seen, Seen::Landed { .. } | Seen::Waited(_)))
        .cloned()
        .collect();
    let [Seen::Passed(_), Seen::Passed(_), after @ ..] = &handed[..] else {
        panic!("the units kept, then the rest: {handed:?}");
    };
    assert_eq!(after, [Seen::Sets(sets.to_vec()), at(&third)]);
}

/// Parameter sets reach the decoder whatever becomes of the picture they came with: a decode the
/// session refuses at its take (an output plane past its buffer) leaves them in force for the
/// next one, which comes without.
#[test]
fn a_refused_decodes_parameter_sets_stay_with_the_decoder() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let (pages, short) = (
        buffer(&p, 16384, STORAGE_SHARED),
        buffer(&p, 4096, STORAGE_SHARED),
    );
    let sets = [0, 0, 0, 1, 0x67, 0x42];
    s.parameter_sets(&sets).unwrap();
    let refused = s.decode(&decode(&bitstream, planes(&pages, &short, 96)));
    assert!(refused.is_err(), "a chroma plane past its buffer");
    let next = s.decode(&decode(&bitstream, planes(&pages, &pages, 96)));
    assert_eq!(next.unwrap().value, 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    let at = bitstream.contents().addr() + 256;
    let handed: Vec<Seen> = (log.lock().iter())
        .filter(|seen| !matches!(seen, Seen::Landed { .. }))
        .cloned()
        .collect();
    assert_eq!(handed, [Seen::Sets(sets.to_vec()), Seen::Unit(at, 100)]);
}

/// A picture lands in the surface's pages, its crop's rows alone, the bytes past each row and
/// past its rows as they were: by the hardware through the host bytes, and by a CPU copy.
#[test]
fn a_picture_lands_in_the_pages_its_rows_alone() {
    let p = FakePlatform::new();
    let log = Log::default();
    let answers = vec![Ok(Some(Picture::Cpu(9, Arc::clone(&log))))];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let (first, second) = (
        buffer(&p, 16384, STORAGE_SHARED),
        buffer(&p, 16384, STORAGE_SHARED),
    );
    assert_eq!(
        s.decode(&decode(&bitstream, planes(&first, &first, 96)))
            .unwrap()
            .value,
        1
    );
    assert_eq!(
        s.decode(&decode(&bitstream, planes(&second, &second, 96)))
            .unwrap()
            .value,
        2
    );
    drop(s);
    for (b, fill) in [(bytes(&first), 9), (bytes(&second), 2)] {
        assert!(holds(&b, 0, 64, 96, fill));
        assert!(holds(&b, 8192, 32, 96, fill));
        assert!(b[64 * 128..8192].iter().all(|&x| x == UNTOUCHED));
        assert!(b[8192 + 32 * 128..].iter().all(|&x| x == UNTOUCHED));
    }
}

/// A plane in a device cache lands through the staging buffer and a copy into the cache on the
/// session's queue, before the decode's signal: one copy of its rows where they fill their
/// pitch, else one a row, leaving another texture's bytes between them; a plane in pages beside
/// it lands in place.
#[test]
fn a_plane_in_a_device_cache_lands_staged_then_copied() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    assert_eq!(
        s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))
            .unwrap()
            .value,
        1
    );
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    let copies = p.call_log().calls_to(COPY);
    assert_eq!(copies.len(), 2);
    let staging = copies[0].args[0].clone();
    let at = |args: &[Arg]| {
        (
            args[1].clone(),
            args[2].clone(),
            args[3].clone(),
            args[4].clone(),
        )
    };
    let to = Arg::obj(&cache);
    assert_eq!(
        at(&copies[0].args),
        (Arg::U64(0), to.clone(), Arg::U64(0), Arg::U64(8192))
    );
    assert_eq!(
        at(&copies[1].args),
        (Arg::U64(8192), to.clone(), Arg::U64(8192), Arg::U64(4096))
    );
    assert_eq!(copies[1].args[0], staging);

    // Rows narrower than their pitch: one copy a row. The luma plane in pages lands in place.
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    assert_eq!(
        s.decode(&decode(&bitstream, planes(&pages, &cache, 96)))
            .unwrap()
            .value,
        2
    );
    drop(s);
    let copies = &p.call_log().calls_to(COPY)[2..];
    assert_eq!(copies.len(), 32);
    assert_eq!(
        at(&copies[0].args),
        (Arg::U64(0), to.clone(), Arg::U64(8192), Arg::U64(96))
    );
    let last = (
        Arg::U64(31 * 128),
        to,
        Arg::U64(8192 + 31 * 128),
        Arg::U64(96),
    );
    assert_eq!(at(&copies[31].args), last);
    let b = bytes(&pages);
    assert!(holds(&b, 0, 64, 96, 2));
    assert!(b[64 * 128..].iter().all(|&x| x == UNTOUCHED));
    let landed = (log.lock().iter())
        .filter(|s| matches!(s, Seen::Landed { .. }))
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(
        landed,
        [
            Seen::Landed {
                luma: true,
                chroma: true
            },
            Seen::Landed {
                luma: false,
                chroma: true
            }
        ]
    );
}

/// A picture the GPU copied into its output's device caches from a scratch the hardware wrote
/// is counted as landed staged by the hardware and copied, not as written there by the hardware,
/// and the session copies nothing of it.
#[test]
fn a_picture_the_gpu_copied_from_a_scratch_counts_as_staged_by_the_hardware() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![Ok(Some(Picture::GpuCopied))], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let decoded = s
        .decode(&decode(&bitstream, planes(&cache, &cache, 128)))
        .unwrap();
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(decoded.landed.as_deref().is_some_and(|l| !l.failed()));
    assert!(
        p.call_log().calls_to(COPY).is_empty(),
        "no copy of the session's"
    );
    let at = |way: Way| Way::ALL.iter().position(|w| *w == way).unwrap();
    let counts = s.counts.lock();
    assert_eq!(
        (
            counts.landed[at(Way::Staged)],
            counts.landed[at(Way::Cache)]
        ),
        (1, 0)
    );
}

/// A cache's surface memory that keeps the session's signalled value at each acquire said of it.
struct Acquires {
    event: <P as Platform>::SharedEvent,
    seen: Mutex<Vec<u64>>,
}

impl reims_vgpu_vulkan::core::platform::resource::SurfaceMemory for Acquires {
    fn export(&self) -> Result<ExportedMemory, String> {
        Err("the test's memory exports nothing".to_owned())
    }

    fn external_writes_done(&self) -> Result<(), String> {
        self.seen.lock().push(self.event.signaled_value());
        Ok(())
    }

    fn handle(&self) -> SurfaceHandle {
        SurfaceHandle::DmaBuf
    }

    fn in_place(&self) -> bool {
        false
    }

    fn layout(&self) -> &[reims_vgpu_vulkan::core::platform::resource::SurfacePlaneLayout] {
        &[]
    }
}

/// A session whose decodes land in one output whose luma plane lies in a device cache over
/// [`Acquires`], which keeps the session's signalled value at each acquire: the session, the
/// memory, and a decode into the output.
struct InCache {
    s: HostVideoSession<P>,
    memory: Arc<Acquires>,
    bitstream: FakeBuffer,
    cache: FakeBuffer,
    life: MemoryLife,
    texture: <P as Platform>::Texture,
}

impl InCache {
    fn new(p: &FakePlatform, answers: Vec<Result<Option<Picture>, BackendError>>) -> Self {
        use reims_vgpu_vulkan::core::platform::values::TextureDesc;
        let s = session(p, answers, &Log::default());
        let memory = Arc::new(Acquires {
            event: event_of(&s).clone_ref(),
            seen: Mutex::new(Vec::new()),
        });
        let desc = p.texture_descriptor(&TextureDesc {
            pixel_format: 10, // MTLPixelFormatR8Unorm
            width: 96,
            height: 64,
            ..TextureDesc::default()
        });
        let texture = (p.device().new_texture(OnFault::Return, &desc))
            .unwrap()
            .unwrap();
        InCache {
            s,
            memory,
            bitstream: buffer(p, 4096, STORAGE_SHARED),
            cache: buffer(p, 16384, PRIVATE),
            life: MemoryLife::new(),
            texture,
        }
    }

    fn decode(&self) -> Decoded {
        let (mut luma, chroma) = planes(&self.cache, &self.cache, 96);
        let memory: Arc<dyn reims_vgpu_vulkan::core::platform::resource::SurfaceMemory> =
            Arc::clone(&self.memory) as _;
        luma.surface = Some(SurfaceTarget {
            memory,
            identity: self.life.identity(),
            texture: self.texture.clone_ref(),
            offset: 0,
            bytes_per_row: 128,
            rows: 64,
            zeros: false,
        });
        (self.s)
            .decode(&decode(&self.bitstream, (luma, chroma)))
            .unwrap()
    }
}

/// A picture that fails to land in its output's device cache, which the hardware wrote, has the
/// cache said written before the session signals its value, as the VA-API and NVDEC arms' failed
/// decodes and writes into caches do ([`Landing::failed_in_caches`]): the device's reads see
/// what the hardware left there. It is counted failed and its command buffer completes failed,
/// as any failure to land. One whose work ran past its deadline (a stall) and kept nothing is
/// said written at once too.
#[test]
fn a_failed_landing_in_a_cache_says_it_written_before_its_signal() {
    let p = FakePlatform::new();
    let answers = vec![
        Ok(Some(Picture::FailInCaches)),
        Ok(Some(Picture::StallInCaches(None))),
    ];
    let c = InCache::new(&p, answers);

    let stopped = c.decode();
    assert_eq!(stopped.value, 1);
    assert!(event_of(&c.s).wait_until_signaled_value(1, 10_000));
    assert_eq!(
        *c.memory.seen.lock(),
        [0],
        "said written once, before the signal"
    );
    assert!(stopped.landed.as_deref().is_some_and(Landed::failed));

    let stalled = c.decode();
    assert_eq!(stalled.value, 2);
    assert!(event_of(&c.s).wait_until_signaled_value(2, 10_000));
    assert_eq!(
        *c.memory.seen.lock(),
        [0, 1],
        "a stall that kept nothing, said written before its signal"
    );
    assert!(stalled.landed.as_deref().is_some_and(Landed::failed));
    assert_eq!(c.s.counts.lock().failed, 2);
}

/// Whether `s`'s event reaches `value` within `within` of real time, the landing's clock (the
/// fake event's own waits are on the fake world's virtual clock), asked every 10 ms.
fn signalled_within(s: &HostVideoSession<P>, value: u64, within: Duration) -> bool {
    let pause = Duration::from_millis(10);
    for _ in 0..=within.as_millis() / pause.as_millis() {
        if event_of(s).signaled_value() >= value {
            return true;
        }
        std::thread::sleep(pause);
    }
    event_of(s).signaled_value() >= value
}

/// A picture whose landing in its output's device cache ran past the hardware's deadline (a
/// stall), with work kept that may still write the cache, has the cache said written only once
/// that work is let go, its device done with it, and then before the session signals its value
/// ([`Landing::failed_in_caches`]): no read of the cache comes before its acquire. Until then the
/// session signals nothing, the later pictures' landings behind it; the next picture lands after
/// it as any.
#[test]
fn a_stalled_landing_in_a_cache_says_it_written_once_its_kept_work_is_let_go() {
    let p = FakePlatform::new();
    let done = Arc::new(AtomicBool::new(false));
    let answers = vec![
        Ok(Some(Picture::StallInCaches(Some(Arc::clone(&done))))),
        Ok(Some(Picture::FailInCaches)),
    ];
    let c = InCache::new(&p, answers);
    let stalled = c.decode();
    let next = c.decode();
    assert_eq!((stalled.value, next.value), (1, 2));
    assert!(
        !signalled_within(&c.s, 1, Duration::from_millis(500)),
        "no signal while the work is kept"
    );
    assert!(c.memory.seen.lock().is_empty(), "nothing said while kept");
    done.store(true, Ordering::SeqCst);
    assert!(signalled_within(&c.s, 2, Duration::from_secs(10)));
    assert_eq!(
        *c.memory.seen.lock(),
        [0, 1],
        "said written once let go, before its signal, then the next picture's"
    );
    assert!(stalled.landed.as_deref().is_some_and(Landed::failed));
    assert_eq!(c.s.counts.lock().failed, 2);
}

/// A stalled landing whose kept work is not let go within its bound ends the process, at a
/// fault of the decode ([`hold_while_kept`]): the cache is never read unacquired, and nothing
/// waits for it unbounded. Work kept before the mark, or on another thread, holds nothing.
#[cfg(unix)]
#[test]
fn a_stalled_landing_whose_kept_work_is_not_let_go_ends_the_process() {
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;
    let runtime = StdRuntime::shared();
    let lingering = Lingering::process(&runtime);
    let error: BackendError = "the hardware's write ran past its deadline".into();
    let before = Arc::new(AtomicBool::new(false));
    lingering.keep(
        "a test's work kept before",
        Box::new(Stuck(Arc::clone(&before))),
    );
    let since = KeptMark::here();
    let elsewhere = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        let kept = Box::new(Stuck(Arc::clone(&elsewhere)));
        scope.spawn(|| lingering.keep("a test's work kept elsewhere", kept));
    });
    let within = Duration::from_millis(300);
    let hold = || hold_while_kept(&*runtime, since, within, IN_CACHES, &error);
    assert_eq!(
        catch_death(hold),
        Ok(()),
        "nothing this thread kept since the mark"
    );
    let stuck = Arc::new(AtomicBool::new(false));
    lingering.keep(
        "a test's stalled write",
        Box::new(Stuck(Arc::clone(&stuck))),
    );
    let started = runtime.now();
    assert_eq!(catch_death(hold), Err(decode_fault("").site()));
    assert!(
        runtime.elapsed_since(started) >= within,
        "held to its bound"
    );
    for done in [&before, &elsewhere, &stuck] {
        done.store(true, Ordering::SeqCst);
    }
}

/// Named mistake (a boot's NVDEC decode on an RTX 2080, 12-05): a picture's decode ran past its
/// deadline before its copies into the output's caches were made, so the work it kept could
/// write the decoder's own surface alone, and the landing held for it as for a write into the
/// caches until the process died, 10 s on. A stalled landing whose kept work writes nothing the
/// landing lent (`Unfinished::writes_lent`) fails at once, in its caches as in its pages: its
/// value signalled while the work is still kept, the caches said written before it, no held
/// stall counted; the next picture lands as any, and the process lives.
#[test]
fn a_stalled_landing_whose_kept_work_writes_nothing_lent_fails_at_once() {
    use crate::platform::counted;
    let held = counted(STALL_HELD_CODE);
    let p = FakePlatform::new();
    let in_caches = Arc::new(AtomicBool::new(false));
    let answers = vec![
        Ok(Some(Picture::StallUnlent(Arc::clone(&in_caches), true))),
        Ok(Some(Picture::FailInCaches)),
    ];
    let c = InCache::new(&p, answers);
    let stalled = c.decode();
    let next = c.decode();
    assert!(
        signalled_within(&c.s, 2, Duration::from_secs(2)),
        "signalled with the work still kept"
    );
    assert_eq!(
        *c.memory.seen.lock(),
        [0, 1],
        "said written before each signal"
    );
    assert!(stalled.landed.as_deref().is_some_and(Landed::failed));
    assert!(next.landed.is_some());
    let log = Log::default();
    let in_pages = Arc::new(AtomicBool::new(false));
    let answers = vec![
        Ok(Some(Picture::StallUnlent(Arc::clone(&in_pages), false))),
        Ok(Some(Picture::CpuOnly(7, SHORT))),
    ];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let d = || decode(&bitstream, planes(&pages, &pages, 96));
    let stalled = s.decode(&d()).unwrap();
    let next = s.decode(&d()).unwrap();
    assert!(
        signalled_within(&s, 2, Duration::from_secs(2)),
        "signalled with the work still kept"
    );
    assert!(stalled.landed.as_deref().is_some_and(Landed::failed));
    assert!(next.landed.as_deref().is_some_and(|l| !l.failed()));
    assert_eq!(counted(STALL_HELD_CODE), held, "no held stall");
    in_caches.store(true, Ordering::SeqCst);
    in_pages.store(true, Ordering::SeqCst);
}

/// Past `UNHELD_MOST` kept at once, kept work that writes nothing lent is held as any other
/// (`reims_vgpu_video::core::device_wait`), so that a stalled landing's hold, and the death past
/// its bound, apply to it as before ([`hold_while_kept`]); within the cap the hold returns at
/// once.
#[cfg(unix)]
#[test]
fn past_the_unheld_cap_a_stalled_landing_holds_and_ends_the_process() {
    use reims_vgpu_video::core::device_wait::UNHELD_MOST;
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;
    let runtime = StdRuntime::shared();
    let lingering = Lingering::process(&runtime);
    let error: BackendError = "the hardware's decode ran past its deadline".into();
    let within = Duration::from_millis(300);
    let mut flags = Vec::new();
    for n in 0..=UNHELD_MOST {
        let since = KeptMark::here();
        let done = Arc::new(AtomicBool::new(false));
        lingering.keep(
            "a test's stalled decode",
            Box::new(Unlent(Arc::clone(&done))),
        );
        flags.push(done);
        let hold = || hold_while_kept(&*runtime, since, within, IN_CACHES, &error);
        if n < UNHELD_MOST {
            assert_eq!(catch_death(hold), Ok(()), "within the cap: nothing held");
        } else {
            assert_eq!(catch_death(hold), Err(decode_fault("").site()), "past it");
        }
    }
    for done in &flags {
        done.store(true, Ordering::SeqCst);
    }
}

/// A picture whose landing in its output's pages ran past the hardware's deadline (a stall),
/// with work kept that may still write them, fails, and the session signals its value only once
/// that work is let go, its device done with it ([`hold_stalled_landing`]): the command buffer
/// that waits for the value completes, failed, only then, and the held stall is counted. The
/// later pictures land behind it as any, and the process lives. A death past the hold is
/// [`hold_while_kept`]'s (`a_stalled_landing_whose_kept_work_is_not_let_go_ends_the_process`).
#[test]
fn a_stalled_landing_in_its_pages_is_signalled_once_its_kept_work_is_let_go() {
    use crate::platform::counted;
    let p = FakePlatform::new();
    let log = Log::default();
    let done = Arc::new(AtomicBool::new(false));
    let answers = vec![Ok(Some(Picture::StallInPages(Arc::clone(&done))))];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let d = || decode(&bitstream, planes(&pages, &pages, 96));
    let held = counted(STALL_HELD_CODE);
    let stalled = s.decode(&d()).unwrap();
    let next = s.decode(&d()).unwrap();
    assert_eq!((stalled.value, next.value), (1, 2));
    assert!(
        !signalled_within(&s, 1, Duration::from_millis(500)),
        "no signal while the work is kept"
    );
    assert_eq!(counted(STALL_HELD_CODE), held + 1, "the held stall");
    done.store(true, Ordering::SeqCst);
    assert!(signalled_within(&s, 2, Duration::from_secs(10)));
    assert!(stalled.landed.as_deref().is_some_and(Landed::failed));
    assert!(next.landed.as_deref().is_some_and(|l| !l.failed()));
    assert_eq!(s.counts.lock().failed, 1);
    assert_eq!(counted(STALL_HELD_CODE), held + 1);
}

/// A picture the VA-API arm's GPU copy lands in its output's device caches, whose copy's wait
/// failed (on the stand-in device, as a lost device's does) while the copy still runs, writing
/// the caches, fails; the copier keeps the copy on `Lingering` from the landing's thread
/// (`super::vaapi`'s `gpu_copy`), so the session signals its value only once the copy's command
/// buffer ends ([`hold_stalled_landing`]), the held stall counted.
#[cfg(target_os = "linux")]
#[test]
fn a_landing_whose_gpu_copy_lost_its_wait_is_signalled_once_the_copy_ends() {
    use crate::platform::counted;
    let p = FakePlatform::new();
    let world = p.world();
    stand_in_fills(world);
    world.give_dma_buf_memory(true);
    let copier = ScratchCopier::on(&p.device(), StdRuntime::shared());
    let copier = Arc::new(Mutex::new(copier));
    let log = Log::default();
    let answers = vec![Ok(Some(Picture::CopiedByGpu(Arc::clone(&copier))))];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    // A device cache with memory, which the copy's stand-in writes: a dma-buf buffer's.
    let cache = (p.device().new_exportable_buffer_of_length(
        OnFault::Return,
        16384,
        PRIVATE,
        Some(0),
        SurfaceHandle::DmaBuf,
        false,
    ))
    .expect("no raise")
    .expect("a cache");
    // The scratch's zero fill is waited for as any, and the copy's wait is lost.
    p.script().after("waitUntilCompleted", 1, lost_wait());
    let (copy_ends, stop) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|scope| {
        // The device's GPU: each command buffer done at once, but the copy's, until it may end.
        let gpu = scope.spawn(|| {
            let clock = StdRuntime;
            poll_until(&clock, clock.deadline_in(Duration::from_secs(20)), || {
                for id in world.committed() {
                    if !world.runs_stand_in(id) || copy_ends.load(Ordering::SeqCst) {
                        let done = CommandBufferStatus::COMPLETED;
                        world.complete(id, done, None, CompleteOn::Caller);
                    }
                }
                stop.load(Ordering::SeqCst).then_some(())
            })
        });
        let held = counted(STALL_HELD_CODE);
        let stalled = s
            .decode(&decode(&bitstream, planes(&cache, &cache, 96)))
            .unwrap();
        assert_eq!(stalled.value, 1);
        assert!(
            !signalled_within(&s, 1, Duration::from_millis(500)),
            "no signal while the copy runs"
        );
        assert_eq!(counted(STALL_HELD_CODE), held + 1, "the held stall");
        copy_ends.store(true, Ordering::SeqCst);
        assert!(
            signalled_within(&s, 1, Duration::from_secs(10)),
            "signalled once the copy ended"
        );
        assert!(stalled.landed.as_deref().is_some_and(Landed::failed));
        assert_eq!(s.counts.lock().failed, 1);
        stop.store(true, Ordering::SeqCst);
        assert!(gpu.join().expect("the GPU's thread").is_some());
    });
}

/// A copy into the output's caches that the platform makes no blit encoder for fails the
/// picture's landing: the caches never held the picture, so its value is signalled with its
/// command buffer failing, counted as a failure to land, and no reader is handed the caches'
/// earlier bytes as the picture; the next picture's copy runs as any.
#[test]
fn a_copy_into_caches_the_platform_makes_no_blit_encoder_for_fails_the_landing() {
    use reims_vgpu_vulkan::core::testkit::Step;
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    p.script().push("blitCommandEncoder", Step::Nil);
    let unmade = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
    assert_eq!(unmade.value, 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(
        p.call_log().calls_to(COPY).is_empty(),
        "no copy into the caches"
    );
    assert!(
        unmade.landed.as_deref().is_some_and(Landed::failed),
        "its command buffer completes as a picture's that did not land"
    );
    assert_eq!(s.counts.lock().failed, 1);
    assert_eq!(s.counts.lock().unmade, 1, "counted in its class");

    let next = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
    assert_eq!(next.value, 2);
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    assert_eq!(
        p.call_log().calls_to(COPY).len(),
        2,
        "the next picture's copy"
    );
    assert!(next.landed.as_deref().is_some_and(|l| !l.failed()));
    assert_eq!(s.counts.lock().failed, 1, "the first picture's alone");
    drop(s);
}

/// A staging copy into the output's caches that the platform refuses, recording nothing (on the
/// rt platform, metal2vulkan-runtime's refusal of the copy, counted under its kind), fails the
/// picture's landing as a copy with no blit encoder does: its command buffer is not committed,
/// the picture's value is signalled with its command buffer failing, counted as a failure to
/// land; the next picture's copy runs as any.
#[test]
fn a_staging_copy_into_caches_the_platform_refuses_fails_the_landing() {
    use reims_vgpu_vulkan::core::testkit::Step;
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    p.script().push(COPY, Step::Nil);
    let refused = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
    assert_eq!(refused.value, 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert_eq!(
        p.call_log().calls_to(COPY).len(),
        1,
        "the refused copy alone"
    );
    assert!(
        refused.landed.as_deref().is_some_and(Landed::failed),
        "its command buffer completes as a picture's that did not land"
    );
    assert_eq!(s.counts.lock().failed, 1);
    assert_eq!(s.counts.lock().unmade, 1, "counted in its class");

    let next = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
    assert_eq!(next.value, 2);
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    assert!(next.landed.as_deref().is_some_and(|l| !l.failed()));
    assert_eq!(s.counts.lock().failed, 1, "the first picture's alone");
    drop(s);
}

/// A copy into the output's caches whose wait fails once it was committed (on the rt platform,
/// a lost device), which the GPU may run still, reading the staging buffer, fails the picture's
/// landing, its command buffer failing, and the staging buffer is kept out of use: the next
/// picture stages in a new one, and lands as any.
#[test]
fn a_copy_into_caches_whose_wait_fails_keeps_its_staging_buffer_out_of_use() {
    use reims_vgpu_vulkan::core::testkit::Step;
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    p.script().push(
        "waitUntilCompleted",
        Step::Raise {
            name: "NSInternalInconsistencyException".to_owned(),
            reason: "the device is lost".to_owned(),
        },
    );
    let failed = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
    assert_eq!(failed.value, 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(
        failed.landed.as_deref().is_some_and(Landed::failed),
        "its command buffer completes as a picture's that did not land"
    );
    assert_eq!(s.counts.lock().failed, 1);
    let first = p.call_log().calls_to(COPY);
    assert_eq!(first.len(), 2, "the picture's copies, committed");

    let next = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
    assert_eq!(next.value, 2);
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    assert!(next.landed.as_deref().is_some_and(|l| !l.failed()));
    assert_eq!(s.counts.lock().failed, 1, "the first picture's alone");
    let copies = p.call_log().calls_to(COPY);
    assert_eq!(copies.len(), 4, "the next picture's copies");
    assert_ne!(
        copies[2].args[0], first[0].args[0],
        "the next picture staged in a new buffer"
    );
    assert_eq!(copies[3].args[0], copies[2].args[0]);
    drop(s);
}

/// What a route keeps out of use ([`OutOfUse`]) is one buffer at most: the first parked is kept,
/// taken from its slot; at a second the route ends, for that one's reason, the buffer left in
/// its slot; later parks end nothing more and keep nothing more, the first reason staying, and
/// an end of another kind keeps the first reason too.
#[test]
fn a_route_keeps_one_buffer_out_of_use_and_ends_at_a_second() {
    let mut out = OutOfUse::new();
    assert_eq!((out.keeps(), out.ended()), (false, None));
    let mut slot = Some(1);
    assert_eq!(out.park(&mut slot, "its wait: lost"), Ok(()));
    assert_eq!(slot, None, "taken out of use");
    assert_eq!((out.keeps(), out.ended()), (true, None));

    let mut slot = Some(2);
    assert_eq!(
        out.park(&mut slot, "its wait: lost again"),
        Err("its wait: lost again".to_owned())
    );
    assert_eq!(slot, Some(2), "left where the route holds it");
    assert_eq!(out.ended(), Some("its wait: lost again"));
    for n in 3..8 {
        let mut slot = Some(n);
        assert_eq!(
            out.park(&mut slot, "its wait: lost later"),
            Err("its wait: lost again".to_owned())
        );
        assert_eq!(slot, Some(n));
    }
    assert_eq!(out.end("refused".to_owned()), "its wait: lost again");
    assert_eq!(out.kept, Some(1), "the first alone kept");

    let mut refused = OutOfUse::<u32>::new();
    assert_eq!(refused.end("no scratch".to_owned()), "no scratch");
    let mut slot = Some(1);
    assert_eq!(
        refused.park(&mut slot, "its wait: lost"),
        Err("no scratch".to_owned())
    );
    assert_eq!(
        (slot, refused.keeps()),
        (Some(1), false),
        "an ended route keeps none"
    );
}

/// A stage on the stand-in device, its auto-completion `auto`, and an output of two planes in a
/// device cache, which a picture lands in staged.
fn staging_rig(auto: Option<CompleteOn>) -> (FakePlatform, Stage<P>, DecodeOutput<P>, Log) {
    let p = FakePlatform::new();
    p.world().set_auto_complete(auto);
    let stage = Stage {
        device: p.device(),
        queue: None,
        buffer: None,
        out_of_use: OutOfUse::new(),
        unmade: false,
    };
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let output = DecodeOutput::of(&decode(&bitstream, planes(&cache, &cache, 128))).unwrap();
    (p, stage, output, Log::default())
}

/// The stand-in device's answer to a wait on a lost device.
fn lost_wait() -> reims_vgpu_vulkan::core::testkit::Step {
    reims_vgpu_vulkan::core::testkit::Step::Raise {
        name: "NSInternalInconsistencyException".to_owned(),
        reason: "the device is lost".to_owned(),
    }
}

const NEW_BUFFER: &str = "newBufferWithLength:options:";

/// A second copy into the caches whose wait fails ends the session's staging
/// (`Stage::copy_with_caches`): the first's staging buffer is kept out of use, the second's
/// stays where it lies, the ending is counted (`video-staging-ended`), and each later picture
/// that stages a plane fails at once, with no staging buffer made and no copy: copies whose
/// waits keep failing hold two staging buffers, however many pictures come.
#[test]
fn a_second_copy_into_caches_whose_wait_fails_ends_the_staging() {
    let (p, mut stage, output, log) = staging_rig(Some(CompleteOn::Caller));
    let counted = || {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(code, _)| code == STAGING_ENDED_CODE)
            .map_or(0, |(_, n)| n)
    };
    let (made, ended) = (p.call_log().count(NEW_BUFFER), counted());
    p.script().push("waitUntilCompleted", lost_wait());
    p.script().push("waitUntilCompleted", lost_wait());
    let first = land_in(Picture::Fill(1, Arc::clone(&log)), &output, &mut stage);
    assert!(
        first
            .as_ref()
            .is_err_and(|e| e.to_string().contains("its wait")),
        "{first:?}"
    );
    assert!(stage.buffer.is_none(), "its staging buffer out of use");
    assert!(stage.out_of_use.keeps());
    assert_eq!(stage.out_of_use.ended(), None);
    assert_eq!(counted(), ended);

    let second = land_in(Picture::Fill(2, Arc::clone(&log)), &output, &mut stage);
    assert!(
        second
            .as_ref()
            .is_err_and(|e| e.to_string().contains("its wait")),
        "{second:?}"
    );
    assert!(stage.buffer.is_some(), "the second's where it lies");
    assert!(stage.out_of_use.keeps(), "one kept");
    let why = stage
        .out_of_use
        .ended()
        .expect("the staging ended")
        .to_owned();
    assert!(why.contains("its wait"), "{why}");
    assert_eq!(counted(), ended + 1, "the ending counted");
    let copies = p.call_log().calls_to(COPY).len();
    assert_eq!(copies, 4, "two pictures' copies, committed");

    for n in 3..6 {
        let later = land_in(Picture::Fill(n, Arc::clone(&log)), &output, &mut stage);
        let said = format!("no staging buffer: the session's staging ended: {why}");
        assert!(
            later.as_ref().is_err_and(|e| e.to_string() == said),
            "picture {n}: {later:?}"
        );
    }
    assert_eq!(p.call_log().calls_to(COPY).len(), copies, "no copy");
    assert_eq!(p.call_log().count("commit"), 2, "nothing committed");
    assert_eq!(
        p.call_log().count(NEW_BUFFER) - made,
        2,
        "two staging buffers in all"
    );
    assert_eq!(counted(), ended + 1, "counted once");
}

/// A copy into the caches whose wait returns and which ended in an error (the GPU failed it and
/// is done with it) fails its picture's landing and keeps nothing out of use: the next picture
/// stages in the same buffer. Copies that fail so in a row keep nothing and end nothing, and the
/// next copy that completes lands its picture.
#[test]
fn a_copy_into_caches_that_ends_in_an_error_stages_in_its_buffer_again() {
    use crate::graphics::tests::completing;
    let (p, mut stage, output, log) = staging_rig(None);
    let made = p.call_log().count(NEW_BUFFER);
    completing(
        &p,
        |_| true,
        || {
            for n in 1..4 {
                let failed = land_in(Picture::Fill(n, Arc::clone(&log)), &output, &mut stage);
                assert!(
                    failed
                        .as_ref()
                        .is_err_and(|e| e.to_string().contains("failed")),
                    "picture {n}: {failed:?}"
                );
                assert!(
                    stage.buffer.is_some(),
                    "picture {n}: its staging buffer kept"
                );
                assert!(!stage.out_of_use.keeps(), "picture {n}: nothing out of use");
                assert_eq!(stage.out_of_use.ended(), None, "picture {n}");
            }
        },
    );
    let landed = completing(
        &p,
        |_| false,
        || land_in(Picture::Fill(4, Arc::clone(&log)), &output, &mut stage),
    );
    assert_eq!(landed.unwrap(), Way::Staged);
    let copies = p.call_log().calls_to(COPY);
    assert_eq!(copies.len(), 8, "four pictures' copies");
    assert!(
        copies.iter().all(|c| c.args[0] == copies[0].args[0]),
        "each staged in one buffer"
    );
    assert_eq!(
        p.call_log().count(NEW_BUFFER) - made,
        1,
        "one staging buffer"
    );
}

/// What the guest sees of a session whose staging ended: each later picture that stages a plane
/// fails to land, its value signalled with its command buffer failing, as a picture whose copy
/// failed does, counted as a failure to land and handed failed; the session goes on.
#[test]
fn a_session_whose_staging_ended_fails_each_later_staged_picture() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    p.script().push("waitUntilCompleted", lost_wait());
    p.script().push("waitUntilCompleted", lost_wait());
    for value in 1..=4 {
        let failed = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
        assert_eq!(failed.value, value);
        assert!(event_of(&s).wait_until_signaled_value(value, 10_000));
        assert!(
            failed.landed.as_deref().is_some_and(Landed::failed),
            "picture {value}: its command buffer completes as a picture's that did not land"
        );
    }
    assert_eq!(s.counts.lock().failed, 4);
    assert_eq!(s.counts.lock().unmade, 0, "none counted as unmade");
    assert_eq!(
        p.call_log().calls_to(COPY).len(),
        4,
        "the first two pictures' copies"
    );
    drop(s);
}

/// A copy into the caches whose wait returned before it finished, as the rt platform's wait
/// returns, counted, where rt refuses it (on rt's completion thread, or in a scheduled handler:
/// here the stand-in device's, scripted), may run on the GPU still: it is taken as one whose wait
/// failed, never as one that ended in an error and is done. Its staging buffer is kept out of use,
/// and a second such copy ends the session's staging, its buffer kept where it lies.
#[test]
fn a_copy_into_caches_whose_wait_returns_unfinished_is_kept_out_of_use_and_a_second_ends() {
    use reims_vgpu_vulkan::core::testkit::Step;
    let (p, mut stage, output, log) = staging_rig(None);
    for _ in 0..2 {
        p.script().push("waitUntilCompleted", Step::value(false));
    }
    let first = land_in(Picture::Fill(1, Arc::clone(&log)), &output, &mut stage);
    assert!(
        first
            .as_ref()
            .is_err_and(|e| e.to_string().contains("unfinished")),
        "{first:?}"
    );
    assert!(stage.buffer.is_none(), "its staging buffer out of use");
    assert!(stage.out_of_use.keeps());
    assert_eq!(stage.out_of_use.ended(), None);
    let second = land_in(Picture::Fill(2, Arc::clone(&log)), &output, &mut stage);
    assert!(
        second
            .as_ref()
            .is_err_and(|e| e.to_string().contains("unfinished")),
        "{second:?}"
    );
    assert!(stage.buffer.is_some(), "the second's where it lies");
    assert!(
        (stage.out_of_use.ended()).is_some_and(|why| why.contains("unfinished")),
        "the staging ended"
    );
}

/// What a lost device leaves of a session's staged pictures on the rt platform, where it ends the
/// copies into the caches in an error, which the device, never recovered, does at each later one
/// (`OutOfUse`): each picture fails to land, counted ([`HANDED_FAILED_CODE`]), its failure logged
/// once a kind (the library's logger, which counts the rest), and nothing is kept out of use or
/// made a picture, one staging buffer for them all: the error path, never the park path. A GPU
/// copy's from a scratch (`vaapi`'s `gpu_copy`) that ends in an error fails its picture's landing
/// the same way.
#[test]
fn a_session_whose_copies_end_in_errors_logs_once_counts_each_and_keeps_nothing() {
    use crate::graphics::tests::completing;
    use reims_vgpu_vulkan::core::logging;
    let counted = |code: &str| {
        (reims_vgpu_vulkan::answer::counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    };
    let lines = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(
        Vec::<String>::new(),
    ));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let (failed, made) = (counted(HANDED_FAILED_CODE), p.call_log().count(NEW_BUFFER));
    completing(
        &p,
        |_| true,
        || {
            for value in 1..=4 {
                let decoded =
                    (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
                assert_eq!(decoded.value, value);
                assert!(event_of(&s).wait_until_signaled_value(value, 10_000));
                assert!(
                    decoded.landed.as_deref().is_some_and(Landed::failed),
                    "picture {value} did not land"
                );
            }
        },
    );
    logging::clear_hook();
    assert_eq!(
        counted(HANDED_FAILED_CODE) - failed,
        4,
        "each picture counted"
    );
    assert_eq!(s.counts.lock().failed, 4);
    assert_eq!(
        p.call_log().count(NEW_BUFFER) - made,
        1,
        "one staging buffer for every picture"
    );
    let logged: Vec<String> = (lines.lock().iter())
        .filter(|line| line.contains("a picture did not land: "))
        .cloned()
        .collect();
    assert_eq!(logged.len(), 1, "its first logged: {logged:?}");
    drop(s);
}

/// Values are signalled in decode order, each once its picture landed: a decode that answers no
/// picture is signalled in its turn, behind a picture still landing.
#[test]
fn values_are_signalled_in_decode_order_once_landed() {
    let p = FakePlatform::new();
    let log = Log::default();
    let (key, gate) = gate();
    let answers = vec![
        Ok(Some(Picture::Gated(1, Arc::clone(&log), gate))),
        Ok(None),
    ];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    for value in 1..=3 {
        let d = decode(&bitstream, planes(&pages, &pages, 96));
        assert_eq!(s.decode(&d).unwrap().value, value);
    }
    assert!(key.reached(), "the first picture never reached its gate");
    assert_eq!(event_of(&s).signaled_value(), 0);
    key.open();
    assert!(event_of(&s).wait_until_signaled_value(3, 10_000));
    assert_eq!(s.counts.lock().skipped, 1);
    assert_eq!(s.counts.lock().landed, [2, 0, 0, 0, 0, 0]);
}

/// A picture of the stream that does not decode ([`picture_error`]) lands nothing: its value is
/// signalled in its turn, its command buffer completes as any, and its output keeps its bytes.
/// The session counts it among the decodes that answered no picture and apart, for its end's
/// line, and says only its first ([`HostVideoSession::not_decoded`]).
#[test]
fn a_picture_of_the_stream_that_does_not_decode_lands_nothing_and_completes() {
    assert!(picture_error("a reference frame is missing").is::<NotDecoded>());
    let p = FakePlatform::new();
    let log = Log::default();
    let answers = vec![
        Err(picture_error("a reference frame is missing")),
        Ok(None),
        Err(picture_error("a picture after one that did not decode")),
    ];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs: Vec<_> = (0..4).map(|_| buffer(&p, 16384, STORAGE_SHARED)).collect();
    let decoded: Vec<_> = (outputs.iter())
        .map(|out| (s.decode(&decode(&bitstream, planes(out, out, 96)))).unwrap())
        .collect();
    assert_eq!(
        decoded.iter().map(|d| d.value).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        decoded.iter().map(|d| d.skipped).collect::<Vec<_>>(),
        [true, true, true, false]
    );
    assert!(event_of(&s).wait_until_signaled_value(4, 10_000));
    assert!(
        !decoded
            .iter()
            .any(|d| d.landed.as_deref().is_some_and(Landed::failed))
    );
    for out in &outputs[..3] {
        assert!(bytes(out).iter().all(|&x| x == UNTOUCHED));
    }
    assert!(holds(&bytes(&outputs[3]), 0, 64, 96, 4));
    let counts = s.counts.lock();
    assert_eq!((counts.skipped, counts.not_decoded), (3, 2));
}

/// Of a session's pictures of the stream that do not decode, only its first is said, at `warn`
/// ([`HostVideoSession::not_decoded`] answers whether it said it), each session's own.
#[test]
fn a_session_says_its_first_picture_that_does_not_decode_alone() {
    let p = FakePlatform::new();
    let not = NotDecoded("a reference frame is missing".to_owned());
    let (one, two) = (
        session(&p, Vec::new(), &Log::default()),
        session(&p, Vec::new(), &Log::default()),
    );
    let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
    assert_eq!(
        [one.not_decoded(&not), one.not_decoded(&not)],
        [true, false]
    );
    assert!(two.not_decoded(&not));
    // Each session's first is said at warn, the level a report carries by default.
    let said: Vec<_> = logs
        .take()
        .into_iter()
        .filter(|(_, _, line)| line.contains("does not decode"))
        .map(|(level, ..)| level)
        .collect();
    assert_eq!(said, [log::Level::Warn; 2]);
    assert_eq!(one.counts.lock().not_decoded, 2);
    assert_eq!(two.counts.lock().not_decoded, 1);
}

/// A decode that would have the session hold more pictures unlanded than its decoder spares
/// waits, once decoded, for the oldest to land.
#[test]
fn a_decode_past_the_decoder_s_spare_pictures_waits_for_the_oldest_to_land() {
    let p = FakePlatform::new();
    let log = Log::default();
    let (key, gate) = gate();
    let answers = vec![Ok(Some(Picture::Gated(1, Arc::clone(&log), gate)))];
    let s = session_sparing(&p, answers, &log, 2);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let d = || decode(&bitstream, planes(&pages, &pages, 96));
    // The first lands behind its gate, and the second waits for the landing thread.
    assert_eq!(s.decode(&d()).unwrap().value, 1);
    assert_eq!(s.decode(&d()).unwrap().value, 2);
    let (done, decoded) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| done.send(s.decode(&d()).unwrap().value).unwrap());
        assert!(decoded.recv_timeout(Duration::from_millis(100)).is_err());
        key.open();
        assert_eq!(decoded.recv_timeout(Duration::from_secs(10)).unwrap(), 3);
    });
    assert!(event_of(&s).wait_until_signaled_value(3, 10_000));
}

/// A picture that fails to land is counted, its output left as it was, and its value signalled
/// all the same, its decode answering that it did not land, which fails the command buffer that
/// waits for it; a refused access unit faults its command buffer and spends no value.
#[test]
fn a_failed_landing_is_signalled_and_a_refusal_spends_no_value() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(
        &p,
        vec![Ok(Some(Picture::Fail)), Err("a bad slice".into())],
        &log,
    );
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let d = || decode(&bitstream, planes(&pages, &pages, 96));
    let failed = s.decode(&d()).unwrap();
    assert_eq!(failed.value, 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(bytes(&pages).iter().all(|&x| x == UNTOUCHED));
    assert_eq!(s.counts.lock().failed, 1);
    assert!(
        failed.landed.as_deref().is_some_and(Landed::failed),
        "its command buffer completes failed"
    );
    assert!(s.decode(&d()).is_err());
    let next = s.decode(&d()).unwrap();
    assert_eq!(next.value, 2);
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    assert!(next.landed.as_deref().is_some_and(|l| !l.failed()));
}

/// Each picture a decode hands the guest is counted in its class (the module docs, "What each
/// decode hands the guest"), per process and per session: one that landed; one that failed to
/// land, and one whose decode was refused at its take; and one that no decode ran for, of a
/// decode that answered no picture and of a picture of the stream that does not decode.
#[test]
fn each_picture_handed_the_guest_is_counted_in_its_class() {
    let p = FakePlatform::new();
    let log = Log::default();
    let answers = vec![
        Ok(Some(Picture::Fill(1, Arc::clone(&log)))),
        Ok(Some(Picture::Fail)),
        Err("a bad slice".into()),
        Ok(None),
        Err(picture_error("a reference frame is missing")),
    ];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let d = || decode(&bitstream, planes(&pages, &pages, 96));
    for refused in [false, false, true, false, false] {
        assert_eq!(s.decode(&d()).is_err(), refused);
    }
    assert!(event_of(&s).wait_until_signaled_value(4, 10_000));
    let counted = |code: &str| {
        (reims_vgpu_vulkan::answer::counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    };
    let codes = [
        HANDED_LANDED_CODE,
        HANDED_FAILED_CODE,
        HANDED_UNDECODED_CODE,
    ];
    assert_eq!(codes.map(counted), [1, 2, 2]);
    let counts = s.counts.lock();
    assert_eq!(
        (counts.failed, counts.refused, counts.skipped),
        (1, 1, 2),
        "the failed landing, the refusal, the decodes of no picture"
    );
}

/// A picture that does not land after its command buffer completed at its decode, its copy
/// into the output's caches failed, fails the session's next decode in its stead, counted
/// ([`CARRIED_CODE`]); the decode after that one lands as any.
#[test]
fn a_failure_after_a_completion_at_the_decode_fails_the_next_decode_alone() {
    let counted = || {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(code, _)| code == CARRIED_CODE)
            .map_or(0, |(_, n)| n)
    };
    let before = counted();
    let p = FakePlatform::new();
    let log = Log::default();
    let (go, gate) = mpsc::channel();
    let s = session(&p, vec![Ok(Some(Picture::FailDone(gate)))], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let first = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128))))
        .unwrap()
        .landed
        .unwrap();
    // Its command buffer's commit arms its completion's post at the decode.
    first.arm_answering();
    let d = || decode(&bitstream, planes(&pages, &pages, 96));
    let (next, after) = (s.decode(&d()).unwrap(), s.decode(&d()).unwrap());
    go.send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(3, 10_000));
    assert!(first.failed());
    assert_eq!(
        counted(),
        before + 1,
        "its completion was posted at its decode"
    );
    assert!(
        next.landed.as_deref().is_some_and(Landed::failed),
        "the next decode's command buffer completes failed"
    );
    assert!(
        after.landed.as_deref().is_some_and(|l| !l.failed()),
        "the decode after it is not affected"
    );
    assert!(holds(&bytes(&pages), 0, 64, 96, 3));
    assert_eq!(s.counts.lock().failed, 1);
}

/// A picture that does not land after its command buffer completed at its decode, of the
/// session's last decode, leaves no decode to fail in its stead: the session's end counts it as
/// a failure the guest was never told of ([`UNTOLD_CODE`]), and nothing as carried
/// ([`CARRIED_CODE`]).
#[test]
fn a_failure_after_a_completion_at_the_last_decode_is_counted_untold() {
    let counted = |kind: &str| {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .find(|&(code, _)| code == kind)
            .map_or(0, |(_, n)| n)
    };
    let (carried, untold) = (counted(CARRIED_CODE), counted(UNTOLD_CODE));
    let p = FakePlatform::new();
    let log = Log::default();
    let (go, gate) = mpsc::channel();
    let s = session(&p, vec![Ok(Some(Picture::FailDone(gate)))], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let last = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128))))
        .unwrap()
        .landed
        .unwrap();
    // Its command buffer's commit arms its completion's post at the decode.
    last.arm_answering();
    go.send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(
        last.failed() && last.posted(),
        "posted at its decode, then failed"
    );
    drop(s);
    assert_eq!(counted(UNTOLD_CODE), untold + 1, "the guest was never told");
    assert_eq!(counted(CARRIED_CODE), carried, "no decode took it");
}

/// A picture whose landing tells of its decode done before the rest of it (the VA-API arm's video
/// processing, and on Windows its draw into a cache's surface) has its command buffer's
/// completion posted then, while the session's event, which the buffer's end and so every reader
/// of the output waits for, reaches the decode's value only once the rest has landed: its planes
/// written and copied into their caches (`super::super::decode`'s video module docs, "Completed
/// at the decode").
#[test]
fn a_picture_landed_behind_its_decode_done_is_posted_then_and_signalled_once_landed() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (told, heard) = mpsc::channel();
    let (go, gate) = mpsc::channel();
    let picture = Picture::DoneGated(5, Arc::clone(&log), told, gate);
    let s = session(&p, vec![Ok(Some(picture))], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let landed = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128))))
        .unwrap()
        .landed
        .unwrap();
    // Its command buffer's commit arms its completion's post at the decode.
    landed.arm_answering();
    heard.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(landed.posted(), "its completion goes at its decode");
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        event_of(&s).signaled_value(),
        0,
        "signalled before it landed"
    );
    assert!(p.call_log().calls_to(COPY).is_empty());
    assert!(!log.lock().iter().any(|s| matches!(s, Seen::Landed { .. })));

    go.send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(log.lock().iter().any(|s| matches!(s, Seen::Landed { .. })));
    assert_eq!(
        p.call_log().calls_to(COPY).len(),
        2,
        "its planes copied into their caches before the signal"
    );
    assert!(!landed.failed());
    assert_eq!(s.counts.lock().failed, 0);
}

/// A picture the hardware answered failed that its backend lands all the same lands as any, its
/// value signalled and its command buffer completing as any landed picture's, and is counted
/// apart from the pictures that failed to land.
#[test]
fn a_picture_the_hardware_failed_lands_as_any_and_is_counted() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(
        &p,
        vec![Ok(Some(Picture::FailedFill(7, Arc::clone(&log))))],
        &log,
    );
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let decoded = s
        .decode(&decode(&bitstream, planes(&pages, &pages, 96)))
        .unwrap();
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    let b = bytes(&pages);
    assert!(holds(&b, 0, 64, 96, 7) && holds(&b, 8192, 32, 96, 7));
    assert!(decoded.landed.as_deref().is_some_and(|l| !l.failed()));
    let counts = s.counts.lock();
    assert_eq!((counts.failed, counts.landed_failed), (0, 1));
}

/// A session counts the outputs its decodes landed in by their memory's identity, once each,
/// and the most whose memory lived at once at a decode: an output whose memory went is no longer
/// live. A decode into memory of no identity is counted apart.
#[test]
fn a_session_counts_its_outputs_by_their_memory_and_the_most_live_at_once() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, Vec::new(), &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let (a, b, c) = (MemoryLife::new(), MemoryLife::new(), MemoryLife::new());
    let into = |life: Option<&MemoryLife>| {
        let (mut luma, chroma) = planes(&pages, &pages, 96);
        luma.cache = life.map(MemoryLife::identity);
        s.decode(&decode(&bitstream, (luma, chroma))).unwrap();
    };
    into(Some(&a));
    into(Some(&b));
    into(Some(&a));
    drop(a);
    into(Some(&c));
    into(Some(&b));
    into(None);
    let state = s.state.lock();
    let outputs = &state.outputs;
    assert_eq!(
        (outputs.distinct, outputs.most_live, outputs.live.len()),
        (3, 2, 2)
    );
    assert_eq!(outputs.unknown, 1);
}

/// A picture the CPU copied is counted with its copy's time; one the hardware wrote is not.
#[test]
fn a_session_times_the_cpu_s_copies() {
    let p = FakePlatform::new();
    let log = Log::default();
    let answers = vec![
        Ok(Some(Picture::Cpu(9, Arc::clone(&log)))),
        Ok(Some(Picture::Fill(4, Arc::clone(&log)))),
    ];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    for _ in 0..2 {
        s.decode(&decode(&bitstream, planes(&pages, &pages, 96)))
            .unwrap();
    }
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    let counts = s.counts.lock();
    assert_eq!(counts.cpu_copies, 1);
    assert!(counts.cpu_most <= counts.cpu_total);
}

/// A session's end waits for its last picture to land.
#[test]
fn an_end_waits_for_the_last_picture() {
    let p = FakePlatform::new();
    let log = Log::default();
    let (key, gate) = gate();
    let s = session(
        &p,
        vec![Ok(Some(Picture::Gated(5, Arc::clone(&log), gate)))],
        &log,
    );
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    assert_eq!(
        s.decode(&decode(&bitstream, planes(&pages, &pages, 96)))
            .unwrap()
            .value,
        1
    );
    // The gate opens once the end waits for the last picture's signal: this thread parks on the
    // world's clock in that wait, which its device's other waits share.
    let clock = p.clock();
    let ender = std::thread::current().id();
    let parked = clock.parked(ender);
    let ended = &AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let real = Duration::from_secs(10);
            clock.wait_for_parked(ender, parked + 1, real, || ended.load(Ordering::SeqCst));
            key.open();
        });
        drop(s);
        ended.store(true, Ordering::SeqCst);
    });
    assert!(
        clock.parked(ender) > parked,
        "the end never waited for the last picture"
    );
    assert!(holds(&bytes(&pages), 0, 64, 96, 5));
}

/// An output plane past its buffer, or in pages with no host bytes, faults the decode before
/// the decoder sees it.
#[test]
fn an_output_past_its_buffer_faults_before_the_decoder() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let short = buffer(&p, 8192, STORAGE_SHARED);
    assert!(
        s.decode(&decode(&bitstream, planes(&short, &short, 96)))
            .is_err()
    );
    let cache = buffer(&p, 16384, PRIVATE);
    let (luma, chroma) = planes(&cache, &cache, 96);
    let uncached = VideoPlane {
        cached: false,
        ..luma
    };
    assert!(
        s.decode(&decode(&bitstream, (uncached, chroma)))
            .is_err()
    );
    assert!(log.lock().is_empty());
}

/// A plane holds the op's `output_rows` where they lie in its buffer, half as many chroma rows,
/// and its crop's rows where they do not; and no more than the rows the host's layout of the
/// plane holds where it laid the plane out, so that a picture's rows past the plane's never run
/// into the next plane's (a 1080p luma plane's 1088 coded rows, where chroma lies right past its
/// 1080 in a cache laid out at the GPU's pitch).
#[test]
fn a_plane_holds_the_output_rows_that_lie_in_its_buffer() {
    let p = FakePlatform::new();
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let (luma, chroma) = planes(&pages, &pages, 96);
    assert_eq!(output_plane(&luma, 68).unwrap().rows_held, 68);
    assert_eq!(output_plane(&chroma, 34).unwrap().rows_held, 34);
    assert_eq!(output_plane(&luma, 0).unwrap().rows_held, 64);
    // 66 chroma rows from 8192 end past the buffer's 16384 bytes.
    assert_eq!(output_plane(&chroma, 66).unwrap().rows_held, 32);
    // Where the host laid the plane out, the rows it holds there bound it: no more than 66 rows
    // of luma, whatever the buffer's bytes past them.
    let laid = VideoPlane {
        rows_room: Some(66),
        ..planes(&pages, &pages, 96).0
    };
    assert_eq!(output_plane(&laid, 68).unwrap().rows_held, 66);
    let laid = VideoPlane {
        rows_room: Some(64),
        ..planes(&pages, &pages, 96).0
    };
    assert_eq!(output_plane(&laid, 68).unwrap().rows_held, 64);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let mut d = decode(&bitstream, planes(&pages, &pages, 96));
    d.output_rows = 68;
    let output = DecodeOutput::of(&d).unwrap();
    assert_eq!((output.luma.rows_held, output.chroma.rows_held), (68, 34));
}

/// A staged plane is copied at once where its rows fill their pitch, else a row at a time, as
/// many rows as asked; a plane of no rows copies nothing.
#[test]
fn a_staged_plane_copies_whole_or_by_rows() {
    let p = FakePlatform::new();
    let cache = buffer(&p, 16384, PRIVATE);
    let plane = |row_bytes, height| OutputPlane::<P> {
        buffer: cache.clone_ref(),
        offset: 4096,
        bytes_per_row: 128,
        row_bytes,
        width: 0,
        height,
        rows_held: height,
        cached: true,
        host: None,
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    assert_eq!(plane_copies(256, &plane(128, 4), 4), [(256, 4096, 512)]);
    assert_eq!(plane_copies(256, &plane(128, 4), 6), [(256, 4096, 768)]);
    assert_eq!(
        plane_copies(256, &plane(100, 2), 2),
        [(256, 4096, 100), (384, 4224, 100)]
    );
    assert!(plane_copies(256, &plane(128, 0), 0).is_empty());
}

/// The CPU's copy of a picture whose rows run past its crop, the coded rows below it (NVDEC's
/// read back of a 1080-row crop of a 1088-row coded picture, `super::nvidia`), lands those rows
/// too in the rows each plane holds past its crop for the op's `output_rows`, in the surface's
/// pages, as a Mac's decoder writes its coded picture into its surface; the rows past those the
/// plane holds stay as they were
#[test]
fn a_pictures_coded_rows_below_its_crop_land_in_the_rows_its_planes_hold() {
    let p = FakePlatform::new();
    let log = Log::default();
    let coded = [
        Extent {
            row_bytes: 96,
            rows: 70,
        },
        Extent {
            row_bytes: 96,
            rows: 35,
        },
    ];
    let s = session(&p, vec![Ok(Some(Picture::CpuOnly(9, coded)))], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let (luma, chroma) = (
        buffer(&p, 16384, STORAGE_SHARED),
        buffer(&p, 16384, STORAGE_SHARED),
    );
    let mut d = decode(&bitstream, planes(&luma, &chroma, 96));
    d.output_rows = 68;
    s.decode(&d).unwrap();
    drop(s);
    let (luma, chroma) = (bytes(&luma), bytes(&chroma));
    assert!(holds(&luma, 0, 68, 96, 9), "the crop's 64 rows and 4 below");
    assert!(luma[68 * 128..].iter().all(|&x| x == UNTOUCHED));
    assert!(
        holds(&chroma, 8192, 34, 96, 9),
        "the crop's 32 rows and 2 below"
    );
    assert!(chroma[8192 + 34 * 128..].iter().all(|&x| x == UNTOUCHED));
}

/// The CPU's copy of a picture whose rows run past its crop, the coded rows below it, into planes
/// in device caches is staged with those rows too, as many as each plane holds for the op's
/// `output_rows`, and the copy into each cache takes them; a picture of its crop's rows alone
/// has the crop's rows copied, and the rows below it keep what the cache held.
#[test]
fn a_pictures_coded_rows_below_its_crop_are_staged_for_its_caches() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let mut stage = Stage {
        device: p.device(),
        queue: None,
        buffer: None,
        out_of_use: OutOfUse::new(),
        unmade: false,
    };
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let (luma, chroma) = (buffer(&p, 16384, PRIVATE), buffer(&p, 16384, PRIVATE));
    let mut d = decode(&bitstream, planes(&luma, &chroma, 128));
    d.output_rows = 68;
    let output = DecodeOutput::of(&d).unwrap();
    assert_eq!((output.luma.rows_held, output.chroma.rows_held), (68, 34));
    let extents = |rows: u64| {
        [
            Extent {
                row_bytes: 128,
                rows,
            },
            Extent {
                row_bytes: 128,
                rows: rows / 2,
            },
        ]
    };
    let at = |args: &[Arg]| {
        (
            args[1].clone(),
            args[2].clone(),
            args[3].clone(),
            args[4].clone(),
        )
    };
    // The staged chroma plane starts past the luma's 68 rows, on 256 bytes.
    let chroma_at = (68 * 128u64).next_multiple_of(256);
    for (rows, copied) in [(70, 68), (64, 64)] {
        let before = p.call_log().calls_to(COPY).len();
        let way = land_in(Picture::CpuOnly(9, extents(rows)), &output, &mut stage).unwrap();
        assert_eq!(way, Way::StagedByCpu);
        let copies = &p.call_log().calls_to(COPY)[before..];
        assert_eq!(copies.len(), 2, "{rows} rows");
        assert_eq!(
            at(&copies[0].args),
            (
                Arg::U64(0),
                Arg::obj(&luma),
                Arg::U64(0),
                Arg::U64(copied * 128)
            ),
            "{rows} rows"
        );
        assert_eq!(
            at(&copies[1].args),
            (
                Arg::U64(chroma_at),
                Arg::obj(&chroma),
                Arg::U64(8192),
                Arg::U64(copied / 2 * 128)
            ),
            "{rows} rows"
        );
    }
    let staged = bytes(stage.buffer.as_ref().unwrap());
    assert!(staged[..68 * 128].iter().all(|&x| x == 9));
    let chroma_at = usize::try_from(chroma_at).unwrap();
    assert!(
        staged[chroma_at..chroma_at + 34 * 128]
            .iter()
            .all(|&x| x == 9)
    );
}

/// A picture short of its planes lands with zeros in the rest of each plane's crop, in the
/// surface's pages, by the CPU's copy and by the hardware's write, which says first what it
/// covers: no texel past it keeps the plane's earlier bytes. The bytes past each row's crop, and
/// past the plane's rows, stay as they were.
#[test]
fn a_short_picture_lands_over_zeros_in_the_pages() {
    let p = FakePlatform::new();
    let log = Log::default();
    let answers = vec![
        Ok(Some(Picture::CpuOnly(9, SHORT))),
        Ok(Some(Picture::HostOnly(7, SHORT))),
        Ok(Some(Picture::InPlaceOnly(SHORT))),
    ];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs = [
        buffer(&p, 16384, STORAGE_SHARED),
        buffer(&p, 16384, STORAGE_SHARED),
        buffer(&p, 16384, STORAGE_SHARED),
    ];
    for output in &outputs {
        s.decode(&decode(&bitstream, planes(output, output, 96)))
            .unwrap();
    }
    drop(s);
    // The hardware's own write leaves its extent as it was, here the untouched bytes.
    for (output, fill) in outputs.iter().zip([9, 7, UNTOUCHED]) {
        let b = bytes(output);
        assert!(holds_over_zeros(&b, 0, (64, 96), fill, SHORT[0]));
        assert!(holds_over_zeros(&b, 8192, (32, 96), fill, SHORT[1]));
        assert!(b[64 * 128..8192].iter().all(|&x| x == UNTOUCHED));
        assert!(b[8192 + 32 * 128..].iter().all(|&x| x == UNTOUCHED));
    }
    assert_eq!(
        p.call_log().calls_to(FILL).len(),
        0,
        "no GPU clear of pages"
    );
}

/// A picture short of its planes in a device cache, staged in the session's staging buffer, is
/// staged with zeros in the rest of each plane's crop, by the CPU's copy and by the hardware's
/// write that says what it covers, after a whole picture left the buffer full of its bytes: the
/// copy into the cache then writes the zeros. A picture said to cover its planes is staged as it
/// writes them.
#[test]
fn a_short_picture_staged_for_a_cache_lands_over_zeros() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let mut stage = Stage {
        device: p.device(),
        queue: None,
        buffer: None,
        out_of_use: OutOfUse::new(),
        unmade: false,
    };
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let output = DecodeOutput::of(&decode(&bitstream, planes(&cache, &cache, 128))).unwrap();
    let log = Log::default();
    let cases = [
        (9, SHORT, Picture::CpuOnly as fn(u8, [Extent; 2]) -> Picture),
        (7, SHORT, Picture::HostOnly),
        (5, [Extent::NONE, SHORT[1]], Picture::HostOnly),
    ];
    for (fill, only, picture) in cases {
        assert_eq!(
            land_in(Picture::Fill(1, Arc::clone(&log)), &output, &mut stage).unwrap(),
            Way::Staged
        );
        land_in(picture(fill, only), &output, &mut stage).unwrap();
        let staged = bytes(stage.buffer.as_ref().unwrap());
        // The staged planes' rows fill their pitch: nothing lies past their row bytes.
        let whole = |b: &[u8], at: usize, rows: usize, extent: Extent| {
            (0..rows).all(|row| {
                let at = at + row * 128;
                let filled = if row < extent.rows as usize {
                    extent.row_bytes as usize
                } else {
                    0
                };
                b[at..at + filled].iter().all(|&x| x == fill)
                    && b[at + filled..at + 128].iter().all(|&x| x == 0)
            })
        };
        assert!(whole(&staged, 0, 64, only[0]), "the luma plane, {fill}");
        assert!(
            whole(&staged, 8192, 32, only[1]),
            "the chroma plane, {fill}"
        );
    }
    // Covering its planes, a picture's said extent zeros nothing.
    let covers = [
        Extent {
            row_bytes: 128,
            rows: 64,
        },
        Extent {
            row_bytes: 128,
            rows: 32,
        },
    ];
    land_in(Picture::HostOnly(3, covers), &output, &mut stage).unwrap();
    let staged = bytes(stage.buffer.as_ref().unwrap());
    assert!(staged[..8192 + 4096].iter().all(|&x| x == 3));
    assert_eq!(
        p.call_log().calls_to(FILL).len(),
        0,
        "no GPU clear of staged planes"
    );

    // Said before the planes are staged, the short picture has the cache's planes cleared, and
    // then staged with zeros past it, which the copy writes over the clear.
    land_in(Picture::SaidCpuOnly(4, SHORT), &output, &mut stage).unwrap();
    assert_eq!(p.call_log().calls_to(FILL).len(), 2);
    let staged = bytes(stage.buffer.as_ref().unwrap());
    let at = |row: usize| row * 128;
    assert!(staged[at(0)..at(0) + 64].iter().all(|&x| x == 4));
    assert!(staged[at(0) + 64..at(1)].iter().all(|&x| x == 0));
    assert!(staged[at(40)..8192].iter().all(|&x| x == 0));
    assert!(staged[8192 + at(20)..8192 + 4096].iter().all(|&x| x == 0));
}

/// A picture short of its planes in a device cache that the hardware writes where they lie has
/// the session clear each plane whole first, on its queue, waited for: a fill of the plane's
/// bytes in the cache's buffer, from its first row's first byte to its last row's last, before
/// the hardware's write. A picture that covers its planes, or a plane it covers, takes none.
#[test]
fn a_short_picture_the_hardware_writes_in_a_cache_has_the_plane_cleared_first() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let mut stage = Stage {
        device: p.device(),
        queue: None,
        buffer: None,
        out_of_use: OutOfUse::new(),
        unmade: false,
    };
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let output = DecodeOutput::of(&decode(&bitstream, planes(&cache, &cache, 96))).unwrap();
    assert_eq!(
        land_in(Picture::InPlaceOnly(SHORT), &output, &mut stage).unwrap(),
        Way::Cache
    );
    let fills = p.call_log().calls_to(FILL);
    let fill = |at, len| {
        vec![
            Arg::obj(&cache),
            Arg::val(&NsRange::new(at, len)),
            Arg::U8(0),
        ]
    };
    assert_eq!(fills.len(), 2);
    assert_eq!(fills[0].args, fill(0, 63 * 128 + 96));
    assert_eq!(fills[1].args, fill(8192, 31 * 128 + 96));
    assert!(stage.buffer.is_none(), "nothing staged");

    // The luma covered, the chroma short: the chroma's plane alone.
    let luma = Extent {
        row_bytes: 96,
        rows: 64,
    };
    land_in(Picture::InPlaceOnly([luma, SHORT[1]]), &output, &mut stage).unwrap();
    let fills = &p.call_log().calls_to(FILL)[2..];
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].args, fill(8192, 31 * 128 + 96));

    // Both covered: no clear.
    let chroma = Extent {
        row_bytes: 96,
        rows: 32,
    };
    land_in(Picture::InPlaceOnly([luma, chroma]), &output, &mut stage).unwrap();
    assert_eq!(p.call_log().calls_to(FILL).len(), 3);
}

/// A picture short of its planes in their cache's surface that the hardware writes there has
/// each plane's image cleared first by its clear pass, a render pass of the image alone, on the
/// session's queue, waited for; the cache's buffer takes no fill.
#[test]
fn a_short_picture_in_a_cache_s_surface_has_its_images_cleared_first() {
    use reims_vgpu_vulkan::core::platform::resource::{
        SurfaceDesc, SurfaceHandle, SurfacePlaneDesc,
    };
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    p.world().give_exported_surfaces(true);
    let plane = |pixel_format, width, height| SurfacePlaneDesc {
        pixel_format,
        width,
        height,
        usage: 0x15,
        rows_below: 0,
    };
    let descs = [plane(10, 96, 64), plane(30, 48, 32)];
    let desc = SurfaceDesc {
        handle: SurfaceHandle::DmaBuf,
        pitch_multiple: 128,
        start_multiple: 256,
        planes: &descs,
    };
    let made = (p.device().new_exported_surface(OnFault::Return, &desc))
        .unwrap()
        .unwrap();
    let laid = made.memory.layout().to_vec();
    let life = MemoryLife::new();
    let target = |n: usize| SurfaceTarget {
        memory: Arc::clone(&made.memory),
        identity: life.identity(),
        texture: made.planes[n].clone_ref(),
        offset: laid[n].offset,
        bytes_per_row: laid[n].row_pitch,
        rows: descs[n].height,
        zeros: false,
    };
    let mut stage = Stage {
        device: p.device(),
        queue: None,
        buffer: None,
        out_of_use: OutOfUse::new(),
        unmade: false,
    };
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let (luma, chroma) = planes(&cache, &cache, 96);
    let (luma, chroma) = (
        VideoPlane {
            surface: Some(target(0)),
            ..luma
        },
        VideoPlane {
            surface: Some(target(1)),
            ..chroma
        },
    );
    let output = DecodeOutput::of(&decode(&bitstream, (luma, chroma))).unwrap();
    land_in(Picture::InPlaceOnly(SHORT), &output, &mut stage).unwrap();
    let passes = p.call_log().calls_to(RENDER);
    assert_eq!(passes.len(), 2);
    assert_eq!(passes[0].args, [clears(&made.planes[0])]);
    assert_eq!(passes[1].args, [clears(&made.planes[1])]);
    assert!(p.call_log().calls_to(FILL).is_empty());
}

/// A picture that fails to land in its planes in their cache's surface, where its decode took
/// their fills as met (`SurfaceTarget::zeros`), has each plane's image cleared by its clear pass
/// on the session's queue before its value is signalled, as the fill would have left them; where
/// the decode took none, its planes are left as they were.
#[test]
fn a_picture_that_fails_to_land_in_planes_owed_zeros_has_them_cleared() {
    use reims_vgpu_vulkan::core::platform::resource::{
        SurfaceDesc, SurfaceHandle, SurfacePlaneDesc,
    };
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    p.world().give_exported_surfaces(true);
    let plane = |pixel_format, width, height| SurfacePlaneDesc {
        pixel_format,
        width,
        height,
        usage: 0x15,
        rows_below: 0,
    };
    let descs = [plane(10, 96, 64), plane(30, 48, 32)];
    let desc = SurfaceDesc {
        handle: SurfaceHandle::DmaBuf,
        pitch_multiple: 128,
        start_multiple: 256,
        planes: &descs,
    };
    let made = (p.device().new_exported_surface(OnFault::Return, &desc))
        .unwrap()
        .unwrap();
    let laid = made.memory.layout().to_vec();
    let life = MemoryLife::new();
    let target = |n: usize, zeros: bool| SurfaceTarget {
        memory: Arc::clone(&made.memory),
        identity: life.identity(),
        texture: made.planes[n].clone_ref(),
        offset: laid[n].offset,
        bytes_per_row: laid[n].row_pitch,
        rows: descs[n].height,
        zeros,
    };
    let log = Log::default();
    let answers = vec![Ok(Some(Picture::Fail)), Ok(Some(Picture::Fail))];
    let s = session(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    for (value, zeros) in [(1, true), (2, false)] {
        let (luma, chroma) = planes(&cache, &cache, 96);
        let (luma, chroma) = (
            VideoPlane {
                surface: Some(target(0, zeros)),
                ..luma
            },
            VideoPlane {
                surface: Some(target(1, zeros)),
                ..chroma
            },
        );
        let mark = p.call_log().mark();
        let failed = s.decode(&decode(&bitstream, (luma, chroma))).unwrap();
        assert!(event_of(&s).wait_until_signaled_value(value, 10_000));
        assert!(failed.landed.as_deref().is_some_and(Landed::failed));
        let calls = p.call_log().since(mark);
        let passes: Vec<_> = (calls.iter())
            .filter(|c| c.sel == RENDER)
            .map(|c| c.args.clone())
            .collect();
        let want = match zeros {
            true => vec![vec![clears(&made.planes[0])], vec![clears(&made.planes[1])]],
            false => Vec::new(),
        };
        assert_eq!(passes, want, "zeros {zeros}");
        assert!(
            !calls.iter().any(|c| c.sel == FILL),
            "the cache's buffer takes no fill"
        );
    }
    assert_eq!(s.counts.lock().failed, 2);
}

/// A 4:2:0 picture's extent: the luma's samples and rows, the chroma's pairs and rows, each half
/// as many rounded up.
#[test]
fn a_4_2_0_picture_covers_half_its_rows_and_columns_of_chroma_rounded_up() {
    assert_eq!(
        Extent::of_420(1279, 719, 2),
        [
            Extent {
                row_bytes: 2558,
                rows: 719
            },
            Extent {
                row_bytes: 2560,
                rows: 360
            },
        ]
    );
    assert!(Extent::of_420(96, 64, 1)[1].covers(96, 32));
    assert!(!Extent::NONE.covers(1, 1));
}

/// Each plane of a picture that failed to land whose cache's acquire the platform refused is
/// counted ([`CACHE_ACQUIRE_REFUSED`]), and logged at WARN once a boot for each kind of reason:
/// two of one and one of another make two lines.
#[cfg(unix)]
#[test]
fn each_refused_cache_acquire_is_counted_and_logged_once_a_kind() {
    use reims_vgpu_vulkan::core::logging;

    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    let before = crate::platform::counted(CACHE_ACQUIRE_REFUSED);
    let error: BackendError = "a decode that failed".into();
    for why in [
        "the device was lost at its 1st wait",
        "the device was lost at its 2nd wait",
        "no memory for the acquire",
    ] {
        cache_acquire_refused(&error, why);
    }
    logging::clear_hook();
    let refused = crate::platform::counted(CACHE_ACQUIRE_REFUSED) - before;
    assert_eq!(refused, 3);
    let lines = lines.lock().clone();
    let said = (lines.iter())
        .filter(|line| line.contains("the cache's acquire was refused"))
        .count();
    assert_eq!(said, 2, "{lines:?}");
}

/// Each session whose staging ends is counted ([`STAGING_ENDED_CODE`]), and each held stall
/// ([`STALL_HELD_CODE`]), and the first of each kind of why, or of the picture's error, is logged
/// at WARN, the rest at debug (docs/conventions.md): two of two kinds twice each make two lines
/// of each.
#[test]
fn each_staging_end_and_held_stall_is_counted_and_logged_once_a_kind() {
    use reims_vgpu_vulkan::core::logging;
    use reims_vgpu_vulkan::core::sync::Mutex;

    use crate::platform::counted;
    let runtime = StdRuntime::shared();
    // The hold's clock, its waits counted.
    let hold = Counted::new(StdRuntime);
    let holder = std::thread::current().id();
    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Warn,
        Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
    ));
    let before = [STAGING_ENDED_CODE, STALL_HELD_CODE].map(counted);
    let errors: [BackendError; 2] = [
        "the hardware's write ran past its deadline".into(),
        "the copies into the pages ran past their deadline".into(),
    ];
    for _ in 0..2 {
        staging_ended("into", "its wait: the device is lost");
        staging_ended("out of", "its wait returned unfinished");
    }
    for error in errors.iter().chain(&errors) {
        // A stalled write, kept until the device is done with it once the hold waits for it.
        let since = KeptMark::here();
        let done = Arc::new(AtomicBool::new(false));
        let kept = Box::new(Stuck(Arc::clone(&done)));
        Lingering::process(&runtime).keep("a test's stalled write", kept);
        let (looks, returned) = (hold.looks(holder), AtomicBool::new(false));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let real = Duration::from_secs(10);
                hold.wait_for_looks(holder, looks + 1, real, || returned.load(Ordering::SeqCst));
                done.store(true, Ordering::SeqCst);
            });
            hold_stalled_landing(&hold, since, error, "a test's session");
            returned.store(true, Ordering::SeqCst);
        });
        assert!(
            hold.looks(holder) > looks,
            "the hold never waited for the device"
        );
    }
    logging::clear_hook();
    let after = [STAGING_ENDED_CODE, STALL_HELD_CODE].map(counted);
    assert_eq!([after[0] - before[0], after[1] - before[1]], [4, 4]);
    let lines = lines.lock().clone();
    let said = |what: &str| (lines.iter()).filter(|line| line.contains(what)).count();
    let ended = said("whose wait failed: the session stages no more");
    let held = said("ran past its deadline: its failure");
    assert_eq!((ended, held), (2, 2), "{lines:?}");
}
