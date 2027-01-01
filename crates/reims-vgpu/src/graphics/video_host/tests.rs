use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::wire::RGFX_VIDEO_CODEC_H264;
use reims_vgpu_video::core::device_memory::{DeviceMemory as _, MemoryLife};
use reims_vgpu_video::core::device_wait::Unfinished;
use reims_vgpu_video::core::runtime::{Counted, StdRuntime};
use reims_vgpu_vulkan::core::platform::resource::SurfaceHandle;
use reims_vgpu_vulkan::core::testkit::FakePlatform;
use reims_vgpu_vulkan::core::testkit::calllog::{Arg, Call};
use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;

use super::*;
use crate::platform::counted;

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
    let b = p.device().new_buffer_of_length(len, options).unwrap();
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
    /// `fill` in `rows` rows of the luma and half as many of the chroma, written into the staging
    /// buffer's pages by the hardware (`Landing::staged_for_hardware`), which covers `only`.
    Dma(u8, u64, [Extent; 2]),
    /// As `Dma`, its write past its deadline, which keeps the pages.
    StallDma,
    /// A failure to land.
    Fail,
    /// A failure to land once `go` is sent, after its decode was said done.
    FailDone(mpsc::Receiver<()>),
    /// A failure to land once `go` is sent, after its decode was said done and `told` sent: a copy
    /// the GPU failed after the pictures behind it were decoded.
    DoneFail(mpsc::Sender<()>, mpsc::Receiver<()>),
    /// As `Fill`, once `go` is sent, after its decode was said done and `told` sent: the rest of
    /// a landing behind its decode, as the VA-API arm's video processing and its draw on Windows.
    DoneGated(u8, Log, mpsc::Sender<()>, mpsc::Receiver<()>),
    /// As `DoneGated`, `told` sent as its copy is issued, its decode told done before.
    ToldGated(u8, Log, mpsc::Sender<()>, mpsc::Receiver<()>),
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
    /// As `StallInPages`, once the work is sent, which is kept in its place.
    StallKeeping(mpsc::Receiver<NotesTold>),
    /// A failure to land whose work ran past its deadline and writes nothing the landing lent
    /// ([`Unlent`]), as NVDEC's decode past its deadline before its copies were made: in the
    /// output's device caches ([`Landing::failed_in_caches`]) where the flag says so, else in its
    /// pages. The work is kept on the landing's thread until the given flag is set.
    StallUnlent(Arc<AtomicBool>, bool),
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

/// A stalled picture's work, kept on the process's list until its device is done with it, once
/// the flag is set.
struct Stuck(Arc<AtomicBool>);

impl Unfinished for Stuck {
    fn finished(&mut self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// As [`Stuck`], which notes at its drop how far the session's event was signalled, what the
/// guest was told by then.
struct NotesTold {
    done: Arc<AtomicBool>,
    session: std::sync::Weak<HostVideoSession<P>>,
    told: mpsc::Sender<u64>,
}

impl Unfinished for NotesTold {
    fn finished(&mut self) -> bool {
        self.done.load(Ordering::SeqCst)
    }
}

impl Drop for NotesTold {
    fn drop(&mut self) {
        let told = (self.session.upgrade()).map_or(0, |s| event_of(&s).signaled_value());
        let _ = self.told.send(told);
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
    fn is_decoded(&mut self) -> bool {
        !matches!(self, Picture::Fail)
    }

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
            Picture::Dma(n, rows, only) => {
                to.writes_only(only)?;
                let staged = to.staged_for_hardware()?.ok_or("no staging pages")?;
                let view = staged.memory.host_view()?;
                let planes = [(to.luma, rows), (to.chroma, rows.div_ceil(2))];
                for ((plane, rows), (at, only)) in
                    planes.into_iter().zip(staged.at.iter().zip(only))
                {
                    for row in 0..rows {
                        let at = view.offset + (at + row * plane.bytes_per_row) as usize;
                        assert!(at + (only.row_bytes as usize) <= staged.memory.length());
                        // SAFETY: the row lies in the view's pages, which it holds mapped.
                        unsafe {
                            let at = view.first.as_ptr().add(at);
                            std::ptr::write_bytes(at, n, only.row_bytes as usize);
                        }
                    }
                }
                to.wrote_rows([rows, rows.div_ceil(2)]);
                Ok(())
            }
            Picture::StallDma => {
                to.staged_for_hardware()?.ok_or("no staging pages")?;
                to.let_go_of_staging();
                Err("the hardware's write ran past its deadline".into())
            }
            Picture::Fail => Err("the hardware failed".into()),
            Picture::FailDone(go) => {
                go.recv().unwrap();
                to.decode_done();
                Err("the GPU failed the copy".into())
            }
            Picture::DoneFail(told, go) => {
                to.decode_done();
                let _ = told.send(());
                // Let go of too, where its test failed.
                let _ = go.recv();
                Err("the GPU failed the copy".into())
            }
            Picture::DoneGated(n, log, told, go) => {
                to.decode_done();
                let _ = told.send(());
                // Let go of too, where its test failed.
                let _ = go.recv();
                fill(to, n, &log)
            }
            Picture::ToldGated(n, log, issued, go) => {
                to.told_decoded();
                let _ = issued.send(());
                // Let go of too, where its test failed.
                let _ = go.recv();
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
            Picture::StallKeeping(work) => {
                let work = Box::new(work.recv().unwrap());
                Lingering::process(&StdRuntime::shared()).keep("a test's stalled write", work);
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
        }
    }
}

/// A decoder that logs what it is handed and answers `answers` in turn (an error as it is, a
/// picture of the stream that does not decode's [`picture_error`] among them): a picture of
/// `Fill(n)` for decode `n` once they run out.
struct Decoder {
    log: Log,
    answers: VecDeque<Result<Option<Picture>, BackendError>>,
    /// What it answers the access units whose pictures land nowhere, in turn: why it fails one,
    /// and each after them passes.
    passes: VecDeque<Option<BackendError>>,
    decoded: u8,
    most_unlanded: usize,
    into_outputs: bool,
    /// Its hardware, where it opens after the session's start.
    hardware: Option<Arc<Hardware>>,
}

/// A decoder's hardware that opens as the test says.
#[derive(Default)]
struct Hardware {
    open: Mutex<bool>,
    opened: Condvar,
}

impl Hardware {
    fn open(&self) {
        *self.open.lock() = true;
        self.opened.notify_all();
    }

    fn wait(&self) {
        let mut open = self.open.lock();
        while !*open {
            self.opened.wait(&mut open);
        }
    }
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
        if let Some(Some(error)) = self.passes.pop_front() {
            return Err(error);
        }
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
        assert!(self.opening().is_none(), "handed over with no hardware");
        (self.log.lock()).push(Seen::Unit(au.as_ptr().addr(), au.len()));
        self.decoded += 1;
        let answer = (self.answers.pop_front())
            .unwrap_or_else(|| Ok(Some(Picture::Fill(self.decoded, Arc::clone(&self.log)))));
        let picture = answer?;
        Ok(picture.map(|p| Box::new(p) as Box<dyn HostPicture<P>>))
    }

    fn decodes_into_outputs(&self) -> bool {
        self.into_outputs
    }

    fn most_unlanded(&self) -> usize {
        self.most_unlanded
    }

    fn opening(&self) -> Option<Box<dyn FnOnce() + Send>> {
        let hardware = self.hardware.as_ref().filter(|h| !*h.open.lock())?;
        let hardware = Arc::clone(hardware);
        Some(Box::new(move || hardware.wait()))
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
    session_on(
        p,
        Decoder {
            log: Arc::clone(log),
            answers: answers.into(),
            passes: VecDeque::new(),
            decoded: 0,
            most_unlanded,
            into_outputs: false,
            hardware: None,
        },
    )
}

/// [`session`]'s, its decoder's hardware opening as the test says, sparing one picture.
fn session_opening(
    p: &FakePlatform,
    answers: Vec<Result<Option<Picture>, BackendError>>,
    log: &Log,
) -> (HostVideoSession<P>, Arc<Hardware>) {
    let hardware = Arc::new(Hardware::default());
    let decoder = Decoder {
        log: Arc::clone(log),
        answers: answers.into(),
        passes: VecDeque::new(),
        decoded: 0,
        most_unlanded: 1,
        into_outputs: false,
        hardware: Some(Arc::clone(&hardware)),
    };
    (session_on(p, decoder), hardware)
}

/// A session over `decoder`.
fn session_on(p: &FakePlatform, decoder: Decoder) -> HostVideoSession<P> {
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
        uses: None,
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
    let (way, _, _) = land(
        Box::new(picture),
        output,
        OutputWaits {
            earlier: None,
            uses: None,
        },
        stage,
        &*clock,
        (&landed, &|| {}, &|| {}),
    )?;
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

/// A session that landed a picture keeps what of the driver's code it had in use as it ends, for
/// the next one's to be read ahead; one that landed none leaves what was kept.
#[cfg(target_os = "linux")]
#[test]
fn a_session_that_landed_a_picture_keeps_the_driver_s_code_it_used() {
    use reims_vgpu_video::library_pages::testkit::DriverLibrary;

    let p = FakePlatform::new();
    let library = DriverLibrary::loaded();
    let s = session(&p, vec![], &Log::default());
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    s.decode(&decode(&bitstream, planes(&pages, &pages, 96)))
        .unwrap();
    assert!(!library.is_kept());
    drop(s);
    assert!(library.is_kept());
    // The process has few of its pages in use now.
    library.take_back();
    drop(session(&p, vec![], &Log::default()));
    assert!(library.is_kept());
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

/// Decodes that come while the hardware opens are taken at once, more of them than the decoder
/// spares pictures, none handed over with no hardware: each spends its value, and once the hardware
/// is open they and their parameter sets are handed over in order and their pictures land in it.
/// A decode after them is handed over on the thread that takes it.
#[test]
fn decodes_that_come_while_the_hardware_opens_are_taken_at_once_and_handed_on_in_order() {
    let p = FakePlatform::new();
    let log = Log::default();
    let (s, hardware) = session_opening(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs: Vec<_> = (0..4).map(|_| buffer(&p, 16384, STORAGE_SHARED)).collect();
    let at = bitstream.contents().addr() + 256;
    let take = |n: usize| {
        let done = s.decode(&decode(&bitstream, planes(&outputs[n], &outputs[n], 96)));
        let done = done.unwrap();
        assert_eq!((done.value, done.skipped), (n as u64 + 1, false));
        done.landed.unwrap()
    };
    s.parameter_sets(&[1]).unwrap();
    let mut landed = vec![take(0), take(1)];
    s.parameter_sets(&[2]).unwrap();
    landed.push(take(2));
    assert!(log.lock().is_empty(), "nothing is handed over yet");
    assert_eq!(event_of(&s).signaled_value(), 0);
    hardware.open();
    assert!(event_of(&s).wait_until_signaled_value(3, 10_000));
    // The thread that handed them on is done once it finds nothing more waits.
    let handed_on = || s.taking.state.lock().waiting.is_none();
    while !handed_on() {
        std::thread::yield_now();
    }
    landed.push(take(3));
    let (_, handed): (Vec<Seen>, Vec<Seen>) =
        (log.lock().iter().cloned()).partition(|seen| matches!(seen, Seen::Landed { .. }));
    let unit = Seen::Unit(at, 100);
    let sets = |n| Seen::Sets(vec![n]);
    let want = [
        sets(1),
        unit.clone(),
        unit.clone(),
        sets(2),
        unit.clone(),
        unit,
    ];
    assert_eq!(handed, want);
    assert!(event_of(&s).wait_until_signaled_value(4, 10_000));
    for (n, (output, landed)) in outputs.iter().zip(&landed).enumerate() {
        assert!(!landed.failed());
        assert!(holds(&bytes(output), 0, 64, 96, n as u8 + 1), "picture {n}");
    }
}

/// A decode the decoder refuses once its hardware is open, its command buffer committed by then,
/// fails its landing, which its command buffer's completion tells, and spends its value; one that
/// answers no picture completes as any, a picture of the stream that does not decode counted. The
/// decodes after them land.
#[test]
fn a_decode_refused_once_the_hardware_is_open_fails_its_landing() {
    let p = FakePlatform::new();
    let log = Log::default();
    let answers = vec![
        Err("no decoder".into()),
        Ok(None),
        Err(picture_error("a reference frame is missing")),
        Ok(Some(Picture::Fill(4, Arc::clone(&log)))),
    ];
    let (s, hardware) = session_opening(&p, answers, &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let landed: Vec<_> = (0..4)
        .map(|_| {
            let done = s.decode(&decode(&bitstream, planes(&pages, &pages, 96)));
            done.unwrap().landed.unwrap()
        })
        .collect();
    hardware.open();
    assert!(event_of(&s).wait_until_signaled_value(4, 10_000));
    let failed: Vec<_> = landed.iter().map(|landed| landed.failed()).collect();
    assert_eq!(failed, [true, false, false, false]);
    assert!(holds(&bytes(&pages), 0, 64, 96, 4));
    let counts = s.counts.lock();
    let of = (counts.failed, counts.skipped, counts.not_decoded);
    assert_eq!(of, (1, 2, 1));
}

/// A session that ends while its hardware opens waits for it, and for the decodes it took: each
/// lands, as the command buffers that wait for them are to complete.
#[test]
fn an_end_while_the_hardware_opens_lands_the_decodes_taken() {
    let p = FakePlatform::new();
    let log = Log::default();
    let (s, hardware) = session_opening(&p, vec![], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs = [0, 1].map(|_| buffer(&p, 16384, STORAGE_SHARED));
    for output in &outputs {
        s.decode(&decode(&bitstream, planes(output, output, 96)))
            .unwrap();
    }
    // The hardware opens once the end waits for the last picture's signal, as in
    // `an_end_waits_for_the_last_picture`.
    let clock = p.clock();
    let ender = std::thread::current().id();
    let parked = clock.parked(ender);
    let ended = &AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let real = Duration::from_secs(10);
            clock.wait_for_parked(ender, parked + 1, real, || ended.load(Ordering::SeqCst));
            hardware.open();
        });
        drop(s);
        ended.store(true, Ordering::SeqCst);
    });
    for (output, n) in outputs.iter().zip([1, 2]) {
        assert!(holds(&bytes(output), 0, 64, 96, n));
    }
}

/// A session is not savable while parameter sets wait to be handed on, though no decode of its waits
/// and every value it spent is signalled: what a save would write lacks them. It is again once its
/// decoder has them, and what it saves then holds them.
#[test]
fn a_session_whose_parameter_sets_still_wait_is_not_savable() {
    let p = FakePlatform::new();
    let log = Log::default();
    let (s, hardware) = session_opening(&p, vec![], &log);
    s.keep_for_save();
    let handed_on = || s.taking.state.lock().waiting.is_none();
    let savable = || (s.is_savable(), s.saved().is_some());
    assert_eq!(savable(), (true, true), "nothing handed over yet");
    let sets = [0, 0, 0, 1, 0x67, 0x42];
    s.parameter_sets(&sets).unwrap();
    assert_eq!(event_of(&s).signaled_value(), 0, "no decode waits");
    assert_eq!(savable(), (false, false));
    hardware.open();
    while !handed_on() {
        std::thread::yield_now();
    }
    assert_eq!(log.lock().as_slice(), [Seen::Sets(sets.to_vec())]);
    assert_eq!(savable(), (true, true));
    let saved = s.saved().unwrap();
    assert!(saved.windows(sets.len()).any(|at| at == sets));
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
    assert!(
        log.lock().is_empty(),
        "the decoder is handed what was kept first"
    );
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

/// After a picture of an H.264 stream that the host failed, here the IDR picture, the decoder is
/// handed the stream from that picture on again before the next one, the pictures landing nowhere,
/// so the next one predicts from what it needs: the guest's H.264 decoder is told of no failure,
/// and would show a new output's zeros, green, until the next IDR picture. Where the host still
/// fails it, each try ends at the unit failed, and the next come at the second, fourth and eighth
/// decode after the failure. A picture that starts afresh has nothing decoded again.
#[test]
fn a_stream_is_decoded_again_after_a_picture_the_host_failed() {
    let p = FakePlatform::new();
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let unit = |kind: u8, n: u8| {
        let bitstream = buffer(&p, 4096, STORAGE_SHARED);
        let mut au = vec![n | 0x80; 100];
        au[..5].copy_from_slice(&[0, 0, 0, 1, kind]);
        // SAFETY: the fake's Shared buffer holds 4096 host bytes.
        let to = unsafe { bitstream.contents().as_ptr::<u8>().add(256) };
        // SAFETY: as above, and nothing else uses them yet.
        unsafe { std::ptr::copy_nonoverlapping(au.as_ptr(), to, au.len()) };
        bitstream
    };
    let units: Vec<_> = (std::iter::once(unit(0x65, 0)))
        .chain((1..9).map(|n| unit(0x41, n)))
        .chain([unit(0x65, 9), unit(0x41, 10)])
        .collect();
    let full = || BackendError::from("no memory for a decoder");
    let missing = || Err(picture_error("a reference frame is missing"));
    // Which unit each call of the decoder's was for: `+` one whose picture lands, `-` one decoded
    // again. Each decode of `answers` is as the decoder answers it.
    let run = |answers: Vec<Result<Option<Picture>, BackendError>>,
               passes: Vec<Option<BackendError>>,
               count: usize| {
        let log = Log::default();
        let decoder = Decoder {
            log: Arc::clone(&log),
            answers: answers.into(),
            passes: passes.into(),
            decoded: 0,
            most_unlanded: 2,
            into_outputs: false,
            hardware: None,
        };
        let s = session_on(&p, decoder);
        for unit in &units[..count] {
            let _ = s.decode(&decode(unit, planes(&pages, &pages, 96)));
        }
        let at = |n: usize| units[n].contents().addr() + 256;
        let handed: Vec<String> = (log.lock().iter())
            .filter_map(|seen| match seen {
                Seen::Passed(au) => {
                    Some(format!("-{}", if au[4] == 0x65 { 0 } else { au[5] & 0x7f }))
                }
                Seen::Unit(from, _) => {
                    Some(format!("+{}", (0..units.len()).find(|n| at(*n) == *from)?))
                }
                _ => None,
            })
            .collect();
        (handed.join(" "), s.is_savable())
    };
    // The IDR picture fails once: the next picture has it decoded first.
    let (handed, savable) = run(vec![Err(full())], vec![], 4);
    assert_eq!(handed, "+0 -0 +1 +2 +3");
    assert!(!savable, "kept for no save");
    // A picture further on fails: the whole stream from the IDR picture on, the failed one too.
    let ok = || Ok(Some(Picture::Fill(1, Log::default())));
    let (handed, _) = run(vec![ok(), ok(), Err(full())], vec![], 5);
    assert_eq!(handed, "+0 +1 +2 -0 -1 -2 +3 +4");
    // The host goes on failing: tries at the first, second, fourth and eighth decode after it.
    let answers = (std::iter::once(Err(full()))).chain((0..7).map(|_| missing()));
    let fails = (0..3).map(|_| Some(full())).collect();
    let (handed, _) = run(answers.collect(), fails, 9);
    let again = "-0 -1 -2 -3 -4 -5 -6 -7";
    assert_eq!(
        handed,
        format!("+0 -0 +1 -0 +2 +3 -0 +4 +5 +6 +7 {again} +8")
    );
    // It fails up to the next IDR picture, which needs nothing decoded again.
    let answers = (std::iter::once(Err(full()))).chain((0..8).map(|_| missing()));
    let fails = (0..4).map(|_| Some(full())).collect();
    let (handed, _) = run(answers.collect(), fails, 11);
    assert!(handed.ends_with("+7 -0 +8 +9 +10"), "{handed}");
    // A picture of the stream that does not decode is no failure of the host's.
    let (handed, _) = run(vec![ok(), missing()], vec![], 4);
    assert_eq!(handed, "+0 +1 +2 +3");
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

/// The call that makes a buffer over host memory.
const OVER_PAGES: &str = "newBufferWithBytesNoCopy:length:options:deallocator:";

/// A picture the hardware wrote into the staging buffer's pages, as NVDEC does where its writes into
/// the caches' own memory read wrong, is copied from them into its output's device caches by the
/// session, its coded rows below the crop with it, over zeros where it is short of its planes, and
/// lands as staged by the hardware. The next picture takes the same pages, and one after a write
/// past its deadline, which may still write them, takes others.
#[test]
fn a_picture_the_hardware_wrote_into_the_staging_pages_is_copied_into_its_caches() {
    let whole = Extent::of_420(96, 64, 1);
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let mut stage = Stage::new(p.device());
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let mut from = Vec::new();
    // Each picture, the rows the output holds, and what a row of the staged luma then holds.
    for (picture, output_rows) in [
        (Picture::Dma(7, 64, whole), 0),
        (Picture::Dma(8, 40, SHORT), 0),
        (Picture::StallDma, 0),
        (Picture::Dma(9, 72, whole), 72),
    ] {
        let stalls = matches!(picture, Picture::StallDma);
        let mut d = decode(&bitstream, planes(&cache, &cache, 96));
        d.output_rows = output_rows;
        let output = DecodeOutput::of(&d).unwrap();
        let mark = p.call_log().mark();
        let landed = land_in(picture, &output, &mut stage);
        let copies: Vec<Call> = (p.call_log().since(mark).into_iter())
            .filter(|c| c.sel == COPY)
            .collect();
        if stalls {
            assert!(landed.is_err() && copies.is_empty(), "nothing copied");
            assert!(stage.buffer.is_none() && stage.pages.is_none(), "let go of");
            continue;
        }
        assert_eq!(landed.unwrap(), Way::Staged);
        // One copy a row, as the rows are short of their pitch.
        let rows = output_rows.max(64);
        assert_eq!(copies.len(), usize::try_from(rows + rows / 2).unwrap());
        let staging = stage.buffer.as_ref().unwrap();
        assert!(copies.iter().all(|c| c.args[0] == Arg::obj(staging)));
        from.push((copies[0].args[0].clone(), bytes(staging)));
    }
    let row = |picture: usize, row: usize| &from[picture].1[row * 128..][..96];
    let all = |bytes: &[u8], byte: u8| bytes.iter().all(|&b| b == byte);
    assert!(all(row(0, 0), 7) && all(row(0, 63), 7));
    assert!(all(&row(1, 39)[..64], 8), "the short picture's rows");
    assert!(
        all(&row(1, 39)[64..], 0) && all(row(1, 40), 0),
        "zeros past"
    );
    assert!(all(row(2, 71), 9), "the coded rows below the crop");
    assert_eq!(from[0].0, from[1].0, "the same pages");
    assert_ne!(from[2].0, from[1].0, "others after a stalled write");
    assert_eq!(p.call_log().calls_to(OVER_PAGES).len(), 2);
}

/// Each way a picture lands is counted under a code of its own, a surface's planes in place apart
/// from those the platform copies, and a cache's buffer apart from both.
#[test]
fn each_way_a_picture_lands_has_a_code_of_its_own() {
    let codes = [
        Way::Pages.code(None),
        Way::Cache.code(Some(true)),
        Way::Cache.code(Some(false)),
        Way::Cache.code(None),
        Way::Decoded.code(Some(true)),
        Way::Staged.code(Some(true)),
        Way::StagedByCpu.code(None),
    ];
    let apart: std::collections::BTreeSet<_> = codes.iter().collect();
    assert_eq!(apart.len(), codes.len(), "{codes:?}");
    assert_eq!(Way::PagesByCpu.code(None), Way::StagedByCpu.code(None));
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
        let texture = p.device().new_texture(&desc).unwrap();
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
        signalled_within(&c.s, 2, STALL_HOLD / 2),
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
        signalled_within(&s, 2, STALL_HOLD / 2),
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

/// The guest is told of a stalled picture's failure before what the hardware is done with is let
/// go, whose memory and handles the driver may take long to free, its other calls waiting behind
/// them: the session's value is signalled by the drop of the kept work (`Lingering::put_off`).
#[test]
fn a_stalled_landing_is_signalled_before_its_kept_work_is_dropped() {
    let p = FakePlatform::new();
    let (keep, kept) = mpsc::channel();
    let answers = vec![Ok(Some(Picture::StallKeeping(kept)))];
    let s = Arc::new(session(&p, answers, &Log::default()));
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let stalled = (s.decode(&decode(&bitstream, planes(&pages, &pages, 96)))).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let (told, dropped) = mpsc::channel();
    let work = NotesTold {
        done: Arc::clone(&done),
        session: Arc::downgrade(&s),
        told,
    };
    assert!(keep.send(work).is_ok(), "the landing waits for its work");
    done.store(true, Ordering::SeqCst);
    let by_the_drop = dropped.recv_timeout(Duration::from_secs(10));
    assert_eq!(by_the_drop, Ok(stalled.value), "dropped before the signal");
    assert!(stalled.landed.as_deref().is_some_and(Landed::failed));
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

/// A stage on the stand-in device, its auto-completion `auto`, and an output of two planes in a
/// device cache, which a picture lands in staged.
fn staging_rig(auto: Option<CompleteOn>) -> (FakePlatform, Stage<P>, DecodeOutput<P>, Log) {
    let p = FakePlatform::new();
    p.world().set_auto_complete(auto);
    let stage = Stage::new(p.device());
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let output = DecodeOutput::of(&decode(&bitstream, planes(&cache, &cache, 128))).unwrap();
    (p, stage, output, Log::default())
}

const NEW_BUFFER: &str = "newBufferWithLength:options:";

/// A copy into the caches that ended in an error, which the GPU is done with, fails its picture's
/// landing, and the next picture stages in the same buffer, however many fail so in a row; the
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

/// What a lost device leaves of a session's staged pictures on the rt platform, where it ends the
/// copies into the caches in an error, which the device, never recovered, does at each later one:
/// each picture fails to land, counted ([`HANDED_FAILED_CODE`]), its failure logged once a kind
/// (the library's logger, which counts the rest), and nothing is made a picture, one staging
/// buffer for them all. A GPU copy's from a scratch (`vaapi`'s `gpu_copy`) that ends in an error
/// fails its picture's landing the same way.
#[test]
fn a_session_whose_copies_end_in_errors_logs_once_counts_each_and_keeps_nothing() {
    use crate::graphics::tests::completing;
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Warn);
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
                let decoded = (s.decode(&decode(&bitstream, planes(&cache, &cache, 128)))).unwrap();
                assert_eq!(decoded.value, value);
                assert!(event_of(&s).wait_until_signaled_value(value, 10_000));
                assert!(
                    decoded.landed.as_deref().is_some_and(Landed::failed),
                    "picture {value} did not land"
                );
            }
        },
    );
    let lines = lines.end();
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
    let logged: Vec<String> = (lines.iter())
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
/// line, and says only its first ([`Lander::not_decoded`]).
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
/// ([`Lander::not_decoded`] answers whether it said it), each session's own.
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
        [one.lander.not_decoded(&not), one.lander.not_decoded(&not)],
        [true, false]
    );
    assert!(two.lander.not_decoded(&not));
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
    let counted = || crate::platform::counted(CARRIED_CODE);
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

/// Some pictures whose copies are held, a session's answers: what hears each one's copy issued, or
/// waited for, and what lets each one's copy end.
type Held = (
    Vec<Result<Option<Picture>, BackendError>>,
    Vec<mpsc::Receiver<()>>,
    Vec<mpsc::Sender<()>>,
);

/// `n` pictures of [`Picture::DoneGated`] each: what hears each one's wait for its copy begin, its
/// decode told done, and what lets each one's copy end.
fn copies_held(n: u8, log: &Log) -> Held {
    held(n, log, Picture::DoneGated)
}

/// `n` pictures of [`Picture::ToldGated`] each: what hears each one's copy issued, its decode told
/// done before, and what lets each one's copy end.
fn told_held(n: u8, log: &Log) -> Held {
    held(n, log, Picture::ToldGated)
}

/// `n` pictures of `picture`'s each, filled with 1 on.
fn held(
    n: u8,
    log: &Log,
    picture: fn(u8, Log, mpsc::Sender<()>, mpsc::Receiver<()>) -> Picture,
) -> Held {
    let (mut pictures, mut heard, mut go) = (Vec::new(), Vec::new(), Vec::new());
    for fill in 1..=n {
        let (told, hears) = mpsc::channel();
        let (lets, gate) = mpsc::channel();
        pictures.push(Ok(Some(picture(fill, Arc::clone(log), told, gate))));
        heard.push(hears);
        go.push(lets);
    }
    (pictures, heard, go)
}

/// A decode of `bitstream` into `cache`, its memory `life`'s, on `s`, its command buffer's
/// completion armed at its decode, as its commit arms it.
fn decode_into(
    s: &HostVideoSession<P>,
    bitstream: &FakeBuffer,
    cache: &FakeBuffer,
    life: &MemoryLife,
) -> Arc<Landed> {
    decode_after(s, bitstream, cache, life, None)
}

/// [`decode_into`], of an output the guest's GPU work `uses` still.
fn decode_after(
    s: &HostVideoSession<P>,
    bitstream: &FakeBuffer,
    cache: &FakeBuffer,
    life: &MemoryLife,
    uses: Option<OutputUses<P>>,
) -> Arc<Landed> {
    let (mut luma, chroma) = planes(cache, cache, 128);
    luma.cache = Some(life.identity());
    let mut decode = decode(bitstream, (luma, chroma));
    decode.uses = uses.map(Arc::new);
    let landed = (s.decode(&decode).unwrap()).landed;
    let landed = landed.unwrap();
    landed.arm_answering();
    landed
}

/// Whether the completion armed at `landed`'s decode is posted within 10 s.
fn posted_soon(landed: &Landed) -> bool {
    (0..10_000).any(|_| {
        landed.posted() || {
            std::thread::sleep(Duration::from_millis(1));
            false
        }
    })
}

/// The mistake this pins: a picture's landing waited for the GPU's copy of it into its output's
/// caches before the next picture's began, and a decode past two pictures so held waited too. So
/// another program that kept the GPU busy held up every decode, the guest's player was told of
/// none for half a second twice over, decoded key frames alone from then on, and a live stream,
/// which sends no more of them, stood for good. The decodes go on and are told done while every
/// copy waits; the pictures are signalled in decode order, whichever copy could end first, and
/// each one's wait for its own copy, which its backend bounds, begins once those before it landed.
#[test]
fn decodes_go_on_while_the_copies_of_the_pictures_before_them_wait() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (pictures, heard, go) = copies_held(6, &log);
    let s = session(&p, pictures, &log);
    // Dropped before the session, whose end waits for its pictures, where the test fails.
    let go = go;
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs: Vec<_> = (0..6)
        .map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()))
        .collect();
    let landed: Vec<_> = (outputs.iter())
        .map(|(cache, life)| decode_into(&s, &bitstream, cache, life))
        .collect();
    for (n, landed) in landed.iter().enumerate() {
        assert!(posted_soon(landed), "decode {n} waited for an earlier copy");
    }
    // The later copies could end first: none is signalled, or waited for, before the first.
    for go in go[1..].iter().rev() {
        go.send(()).unwrap();
    }
    heard[0].recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(heard[1].recv_timeout(Duration::from_millis(50)).is_err());
    assert_eq!(event_of(&s).signaled_value(), 0, "no copy ended");
    go[0].send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(6, 10_000));
    assert!(landed.iter().all(|landed| !landed.failed()));
}

/// A backend that tells of a decode before it issues the copy, as one whose decode's surface is
/// done only once the copy that reads it is (VA-API on i915), waits for no earlier copy to issue
/// it: each copy may wait on the GPU for work of others queued before it, and copies issued one
/// after another would each wait for more of it than the last. The pictures are signalled in
/// decode order all the same.
#[test]
fn a_copy_issued_after_its_decode_is_told_waits_for_no_earlier_copy() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (pictures, issued, go) = told_held(4, &log);
    let s = session(&p, pictures, &log);
    // Dropped before the session, whose end waits for its pictures, where the test fails.
    let go = go;
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs = [0; 4].map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()));
    let landed = (outputs.each_ref()).map(|(cache, life)| decode_into(&s, &bitstream, cache, life));
    for (n, issued) in issued.iter().enumerate() {
        let issued = issued.recv_timeout(Duration::from_secs(10));
        assert!(issued.is_ok(), "copy {n} waited for an earlier one");
    }
    assert!(landed.iter().all(|landed| posted_soon(landed)));
    for go in go[1..].iter().rev() {
        go.send(()).unwrap();
    }
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(event_of(&s).signaled_value(), 0, "none before the first");
    go[0].send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(4, 10_000));
    assert!(landed.iter().all(|landed| !landed.failed()));
}

/// A picture into the output an earlier one's copy still writes lands after it: its own write
/// waits for the earlier one's landing whole. Its decode doesn't wait: it is told of first, as are
/// the pictures after it.
///
/// The mistake this pins: the landing waited for the earlier one before it told of the decode, and
/// kept the turn meanwhile, so no picture after it was told of either. A player that is late drops
/// pictures and has their outputs decoded into again at once, so beside a busy GPU every decode
/// stood behind the first output that came round, and a live stream stood for good.
#[test]
fn a_picture_into_an_output_still_written_waits_for_the_one_before_it_there() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (pictures, heard, go) = told_held(3, &log);
    let s = session(&p, pictures, &log);
    // Dropped before the session, whose end waits for its pictures, where the test fails.
    let go = go;
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let (cache, life) = (buffer(&p, 16384, PRIVATE), MemoryLife::new());
    let _first = decode_into(&s, &bitstream, &cache, &life);
    heard[0].recv_timeout(Duration::from_secs(10)).unwrap();
    let second = decode_into(&s, &bitstream, &cache, &life);
    assert!(
        posted_soon(&second),
        "its decode waited for the first's copy"
    );
    let other = (buffer(&p, 16384, PRIVATE), MemoryLife::new());
    let third = decode_into(&s, &bitstream, &other.0, &other.1);
    assert!(posted_soon(&third), "a decode behind it waited too");
    heard[2].recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(
        heard[1].recv_timeout(Duration::from_millis(100)).is_err(),
        "its landing began over the first's"
    );
    go[2].send(()).unwrap();
    assert_eq!(event_of(&s).signaled_value(), 0, "none before the first");
    go[0].send(()).unwrap();
    heard[1].recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(event_of(&s).signaled_value() >= 1, "after the first landed");
    go[1].send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(3, 10_000));
}

/// A stream over fewer outputs than the pictures a busy GPU holds: every decode is told of while
/// no copy ends, up to the pictures the decoder spares, and one past them waits for the first to
/// land. Each output then takes its pictures one after another in decode order, and no two at once.
#[test]
fn a_stream_over_few_outputs_is_told_of_while_every_copy_waits() {
    const SPARE: usize = 12;
    const OUTPUTS: usize = 3;
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (pictures, heard, go) = told_held(SPARE as u8 + 1, &log);
    let s = session_sparing(&p, pictures, &log, SPARE);
    // Dropped before the session, whose end waits for its pictures, where the test fails.
    let go = go;
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs = [0; OUTPUTS].map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()));
    let into = |n: usize| {
        let (cache, life) = &outputs[n % OUTPUTS];
        decode_into(&s, &bitstream, cache, life)
    };
    for n in 0..SPARE {
        assert!(posted_soon(&into(n)), "decode {n} waited for a copy");
    }
    std::thread::scope(|scope| {
        let past = scope.spawn(|| into(SPARE));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!past.is_finished(), "it holds more than the decoder spares");
        assert_eq!(event_of(&s).signaled_value(), 0);
        for n in 0..=SPARE {
            // The first of each output's writes; the ones behind it write nothing yet.
            heard[n].recv_timeout(Duration::from_secs(10)).unwrap();
            let next = n + OUTPUTS;
            if next <= SPARE {
                assert!(
                    heard[next].recv_timeout(Duration::from_millis(5)).is_err(),
                    "picture {next} writes over picture {n}'s copy"
                );
            }
            go[n].send(()).unwrap();
            assert!(event_of(&s).wait_until_signaled_value(n as u64 + 1, 10_000));
        }
        assert!(posted_soon(&past.join().unwrap()));
    });
    assert_eq!(s.counts.lock().failed, 0);
}

/// A picture into an output the guest's GPU work still uses holds no decode: it is told of as its
/// decode is done, and so are the pictures after it, each in its turn, while nothing is written
/// over what the work reads. Once the work ends it lands, before the next picture into the same
/// output, and all are signalled in decode order.
#[test]
fn a_picture_into_an_output_in_use_is_told_at_its_decode_and_lands_after_the_use() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (pictures, _issued, go) = told_held(3, &log);
    // No copy is held but by what it waits for.
    go.iter().for_each(|go| go.send(()).unwrap());
    let s = session(&p, pictures, &log);
    assert!(s.lands_after_uses(), "its decodes are handed their uses");
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let [busy, free] = [0; 2].map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()));
    let read = p.device().new_shared_event().unwrap();
    let (uses, _) = OutputUses::of_ends(vec![(read.clone_ref(), 3)]);
    let landings = || {
        let log = log.lock();
        log.iter()
            .filter(|s| matches!(s, Seen::Landed { .. }))
            .count()
    };

    let first = decode_after(&s, &bitstream, &busy.0, &busy.1, Some(uses));
    assert!(posted_soon(&first), "told of at its decode");
    let second = decode_into(&s, &bitstream, &free.0, &free.1);
    let again = decode_into(&s, &bitstream, &busy.0, &busy.1);
    std::thread::sleep(Duration::from_millis(50));
    assert!(posted_soon(&again), "its decode waited for the first's use");
    assert!(landings() <= 1, "one began over the use, or over the first");
    assert_eq!(event_of(&s).signaled_value(), 0, "none is signalled yet");
    read.set_signaled_value(2);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(event_of(&s).signaled_value(), 0, "the use goes on");

    read.set_signaled_value(3);
    assert!(event_of(&s).wait_until_signaled_value(3, 10_000));
    assert_eq!(landings(), 3);
    assert!([first, second, again].iter().all(|landed| !landed.failed()));
    assert_eq!(s.counts.lock().after_uses, 1);
}

/// A session's first picture that takes [`SLOW_PICTURE`] is logged with the step it stood in, the
/// hardware's here, and no later one.
#[test]
fn a_session_s_first_slow_picture_is_logged_with_its_step() {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Info);
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let [first, second] = [0; 2].map(|_| gate());
    let gated = |gate: Gate| Ok(Some(Picture::Gated(7, Arc::clone(&log), gate)));
    let s = session(&p, vec![gated(first.1), gated(second.1)], &log);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let output = (buffer(&p, 16384, PRIVATE), MemoryLife::new());
    for (value, key) in (1..).zip([first.0, second.0]) {
        decode_into(&s, &bitstream, &output.0, &output.1);
        assert!(key.reached());
        std::thread::sleep(SLOW_PICTURE);
        key.open();
        assert!(event_of(&s).wait_until_signaled_value(value, 10_000));
    }
    // Its landing threads are joined: what they log is written.
    drop(s);
    let lines = lines.end();
    let said: Vec<&String> = (lines.iter())
        .filter(|line| line.contains(": a picture took"))
        .collect();
    let hardware = (said.first())
        .and_then(|line| line.split("on its output, ").nth(1)?.split(" ms").next())
        .and_then(|ms| ms.parse::<u64>().ok());
    assert_eq!(said.len(), 1, "{lines:?}");
    assert!(hardware >= Some(250), "{said:?}");
}

/// A slow picture that did not land says what followed its landing's failure, step by step, and any
/// slow picture how the hardware's answers came where it was asked.
#[test]
fn a_slow_picture_s_line_says_its_failure_s_steps_and_its_polls() {
    let of = Duration::from_millis;
    let unlanded = Unlanded {
        held: of(200),
        steps: ClearSteps {
            made: of(200),
            recorded: of(1000),
        },
        cleared: of(1300),
    };
    assert_eq!(
        unlanded.says(of(1504)),
        ", and after its landing failed 200 ms until the hardware could no longer write its \
         output, 1300 ms to clear it (200 ms to make the clear's command buffer, 1000 ms to record \
         it, the rest on the GPU) and 4 ms to tell the guest"
    );
    let polled = Polled {
        asked: 4800,
        longest_answer: of(35),
        longest_pause: of(2),
    };
    assert_eq!(
        polls_say(polled),
        "; the hardware was asked 4800 times whether it was done, its longest answer took 35 ms \
         and the longest pause before the next question 2 ms"
    );
    assert_eq!(polls_say(Polled::default()), "");
}

/// Linux's memory pressure is said by the share in which some task waited, and nothing is said of
/// a host that tells none.
#[test]
fn a_slow_picture_s_line_says_the_host_s_memory_pressure() {
    let file = "some avg10=12.34 avg60=1.03 avg300=2.99 total=3590777048\n\
                full avg10=9.87 avg60=0.84 avg300=2.45 total=2958643209\n";
    assert_eq!(
        memory_waits_of(file),
        "; programs on this computer waited for memory in 12.34 % of the last 10 s"
    );
    assert_eq!(memory_waits_of(""), "");
}

/// A decode that answers no picture, or is refused, once its hardware is open clears a new output's
/// planes only once the guest's GPU work on the output ended: it is signalled no sooner.
#[test]
fn a_decode_without_a_picture_once_the_hardware_is_open_waits_for_its_output_s_uses() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let answers = vec![Ok(None), Err("no decoder".into())];
    let (s, hardware) = session_opening(&p, answers, &Log::default());
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let read = p.device().new_shared_event().unwrap();
    let outputs = [0; 2].map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()));
    for (value, (cache, life)) in (1..).zip(&outputs) {
        let (uses, _) = OutputUses::of_ends(vec![(read.clone_ref(), value)]);
        decode_after(&s, &bitstream, cache, life, Some(uses));
    }
    hardware.open();
    for value in 1..=2 {
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(event_of(&s).signaled_value(), value - 1, "the use goes on");
        read.set_signaled_value(value);
        assert!(event_of(&s).wait_until_signaled_value(value, 10_000));
    }
    let counts = s.counts.lock();
    assert_eq!((counts.skipped, counts.failed), (1, 1));
}

/// A session whose decoder writes its pictures straight into their outputs is handed a decode once
/// its output's uses ended: a copy in the picture's place would wait for its turn on the busy GPU,
/// and so would those of the pictures after it (the module docs).
#[test]
fn a_session_that_decodes_into_outputs_has_the_decode_wait_for_the_uses() {
    let p = FakePlatform::new();
    let decoder = Decoder {
        log: Log::default(),
        answers: VecDeque::new(),
        passes: VecDeque::new(),
        decoded: 0,
        most_unlanded: 8,
        into_outputs: true,
        hardware: None,
    };
    assert!(!session_on(&p, decoder).lands_after_uses());
}

/// The pictures that wait for their outputs' uses are no more than the decoder spares: the decode
/// past them waits for the first to land.
#[test]
fn a_session_holds_no_more_pictures_behind_uses_than_the_decoder_spares() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let s = session_sparing(&p, vec![], &Log::default(), 3);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs = [0; 4].map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()));
    let read = p.device().new_shared_event().unwrap();
    let uses = || Some(OutputUses::of_ends(vec![(read.clone_ref(), 1)]).0);
    for (cache, life) in &outputs[..3] {
        decode_after(&s, &bitstream, cache, life, uses());
    }
    let taken = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            decode_after(&s, &bitstream, &outputs[3].0, &outputs[3].1, uses());
            taken.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(100));
        let held = !taken.load(Ordering::SeqCst);
        read.set_signaled_value(1);
        assert!(held, "a fourth picture held");
    });
    assert!(event_of(&s).wait_until_signaled_value(4, 10_000));
}

/// A reset of the device ends a landing's wait for its output's uses: the picture fails to land,
/// and the session goes on.
#[test]
fn a_reset_ends_a_landing_s_wait_for_its_output() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let s = session(&p, vec![], &Log::default());
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let (cache, life) = (buffer(&p, 16384, PRIVATE), MemoryLife::new());
    let read = p.device().new_shared_event().unwrap();
    let (uses, reset) = OutputUses::of_ends(vec![(read, 1)]);
    let first = decode_after(&s, &bitstream, &cache, &life, Some(uses));
    assert!(posted_soon(&first));
    reset();
    let ended = (0..10_000).any(|_| {
        // The slice of the wait it is in goes by.
        p.world().clock.advance(Duration::from_millis(100));
        std::thread::sleep(Duration::from_millis(1));
        event_of(&s).signaled_value() == 1
    });
    assert!(ended && first.failed());
    assert_eq!(s.counts.lock().failed, 1);
}

/// A picture whose copy fails after the next picture's command buffer completed at its decode too
/// fails the first decode after them whose has not, counted once ([`CARRIED_CODE`]).
#[test]
fn a_failure_after_the_next_completion_at_its_decode_fails_the_one_after() {
    let before = counted(CARRIED_CODE);
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (told, hears) = mpsc::channel();
    let (lets_fail, gate) = mpsc::channel();
    let (held, _heard, go) = copies_held(1, &log);
    let mut pictures = vec![Ok(Some(Picture::DoneFail(told, gate)))];
    pictures.extend(held);
    let s = session(&p, pictures, &log);
    // Dropped before the session, whose end waits for its pictures, where the test fails.
    let (fails, go) = (lets_fail, go);
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs = [0; 2].map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()));
    let [first, second] =
        (outputs.each_ref()).map(|(cache, life)| decode_into(&s, &bitstream, cache, life));
    hears.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(posted_soon(&second));
    fails.send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    go[0].send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    assert!(first.failed() && first.posted() && second.posted());
    assert_eq!(counted(CARRIED_CODE), before, "no decode took it yet");
    let pages = buffer(&p, 16384, STORAGE_SHARED);
    let d = || decode(&bitstream, planes(&pages, &pages, 96));
    let (third, fourth) = (s.decode(&d()).unwrap(), s.decode(&d()).unwrap());
    assert!(event_of(&s).wait_until_signaled_value(4, 10_000));
    assert!(third.landed.is_some_and(|landed| landed.failed()));
    assert!(fourth.landed.is_some_and(|landed| !landed.failed()));
    assert_eq!(counted(CARRIED_CODE), before + 1);
    assert_eq!(s.counts.lock().failed, 1);
}

/// A session let go of while the copies of its last pictures wait ends once each has landed, in
/// order, its event at the last one's value: what a reset, a closed context and a torn down
/// decoder come to. So does one whose last pictures wait behind others in the same outputs, and
/// nothing of the session's holds an output after.
#[test]
fn a_session_s_end_waits_for_the_copies_still_held() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let (pictures, _heard, go) = told_held(4, &log);
    let s = session(&p, pictures, &log);
    // Dropped before the session, whose end waits for its pictures, where the test fails.
    let go = go;
    let event = event_of(&s).clone_ref();
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let outputs = [0; 2].map(|_| (buffer(&p, 16384, PRIVATE), MemoryLife::new()));
    for (cache, life) in outputs.iter().chain(&outputs) {
        assert!(posted_soon(&decode_into(&s, &bitstream, cache, life)));
    }
    std::thread::scope(|scope| {
        let ended = scope.spawn(move || drop(s));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!ended.is_finished(), "the end waited for no copy");
        for go in go.iter().rev() {
            go.send(()).unwrap();
        }
    });
    assert_eq!(event.signaled_value(), 4);
    let landed = |s: &&Seen| matches!(s, Seen::Landed { .. });
    assert_eq!(log.lock().iter().filter(landed).count(), 4);
    assert_eq!(
        Arc::strong_count(&log),
        1,
        "the session or a picture is kept"
    );
}

/// The pictures a session holds unlanded are the decoder's spares at the most, fewer where they
/// are large, and two at the least where the decoder spares them.
#[test]
fn the_pictures_held_unlanded_are_bounded_by_the_spares_and_their_bytes() {
    let nv12 = |width: u64, height: u64| width * height * 3 / 2;
    assert_eq!(unlanded_of(30, nv12(1920, 1088)), 30);
    assert_eq!(unlanded_of(96, nv12(3840, 2160)), 32);
    assert_eq!(unlanded_of(96, nv12(2880, 1632)), 57);
    assert_eq!(unlanded_of(30, 2 * nv12(3840, 2160)), 16);
    assert_eq!(unlanded_of(30, 2 * nv12(16384, 16384)), 2);
    assert_eq!(unlanded_of(1, nv12(1920, 1088)), 1);
    assert_eq!(unlanded_of(2, nv12(1920, 1088)), 2);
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
    let state = s.taking.state.lock();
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
    assert!(s.decode(&decode(&bitstream, (uncached, chroma))).is_err());
    assert!(log.lock().is_empty());
}

/// A plane holds the op's `output_rows` where they lie in its buffer, half as many chroma rows,
/// and its crop's rows where they do not.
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
    let mut stage = Stage::new(p.device());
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
    let mut stage = Stage::new(p.device());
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
    let mut stage = Stage::new(p.device());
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
    let made = p.device().new_exported_surface(&desc).unwrap();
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
    let mut stage = Stage::new(p.device());
    let bitstream = buffer(&p, 4096, STORAGE_SHARED);
    let cache = buffer(&p, 16384, PRIVATE);
    let (luma, chroma) = planes(&cache, &cache, 96);
    // A picture in the buffer leaves coded rows there to move, and one in the surface none.
    assert!(!luma.in_surface() && !chroma.in_surface());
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
    assert!(luma.in_surface() && chroma.in_surface());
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
/// the decode took none, its planes are left as they were. So has a decode that answers no picture
/// once its hardware is open, its command buffer committed as one a picture lands for.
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
    let made = p.device().new_exported_surface(&desc).unwrap();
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
    let (late, hardware) = session_opening(&p, vec![Ok(None)], &log);
    for (s, value, zeros) in [(&late, 1, true), (&s, 1, true), (&s, 2, false)] {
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
        let done = s.decode(&decode(&bitstream, (luma, chroma))).unwrap();
        hardware.open();
        assert!(event_of(s).wait_until_signaled_value(value, 10_000));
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
        let failed = done.landed.is_some_and(|landed| landed.failed());
        assert_eq!(failed, !std::ptr::eq(s, &raw const late));
    }
    assert_eq!(s.counts.lock().failed, 2);
    assert_eq!(late.counts.lock().skipped, 1);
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

/// Each held stall is counted ([`STALL_HELD_CODE`]), and the first of each kind of the picture's
/// error is logged at WARN, the rest at debug (docs/conventions.md): two kinds twice each make two
/// lines.
#[test]
fn each_held_stall_is_counted_and_logged_once_a_kind() {
    use crate::platform::counted;
    let runtime = StdRuntime::shared();
    // The hold's clock, its waits counted.
    let hold = Counted::new(StdRuntime);
    let holder = std::thread::current().id();
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Warn);
    let before = counted(STALL_HELD_CODE);
    let errors: [BackendError; 2] = [
        "the hardware's write ran past its deadline".into(),
        "the copies into the pages ran past their deadline".into(),
    ];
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
    let lines = lines.end();
    assert_eq!(counted(STALL_HELD_CODE) - before, 4);
    let said = |what: &str| (lines.iter()).filter(|line| line.contains(what)).count();
    let held = said("ran past its deadline: its failure");
    assert_eq!(held, 2, "{lines:?}");
}
