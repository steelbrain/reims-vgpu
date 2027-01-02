use std::collections::VecDeque;
use std::sync::mpsc;

use reims_vgpu_graphics::ops::video::{
    RGFX_VIDEO_ENCODE_HARD_LIMIT, RGFX_VIDEO_ENCODE_NON_REFERENCE, RGFX_VIDEO_PICTURE_I,
    RGFX_VIDEO_PICTURE_P,
};
use reims_vgpu_graphics::wire::RGFX_VIDEO_CODEC_H264;
use reims_vgpu_video::core::runtime::StdRuntime;
use reims_vgpu_vulkan::core::testkit::FakePlatform;
use reims_vgpu_vulkan::core::testkit::calllog::Arg;
use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
use zerocopy::FromBytes;

use super::super::super::decode::VideoPlane;
use super::*;

type P = FakePlatform;
type FakeBuffer = <P as Platform>::Buffer;

/// `MTLResourceStorageModeShared` and `MTLResourceStorageModePrivate`.
const SHARED: u64 = 0;
const PRIVATE: u64 = 2 << 4;
/// What a buffer's bytes hold before the host writes them.
const UNTOUCHED: u8 = 0xee;
const COPY: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";

fn buffer(p: &FakePlatform, len: u64, options: u64) -> FakeBuffer {
    let b = p.device().new_buffer_of_length(len, options).unwrap();
    if options == SHARED {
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

/// Settings of a 64x32 H.264 High stream at a constant QP.
fn settings() -> RgfxVideoEncodeSettings {
    RgfxVideoEncodeSettings {
        width: 64,
        height: 32,
        format: RGFX_VIDEO_FORMAT_NV12,
        profile: RGFX_VIDEO_H264_HIGH,
        rate_control: RGFX_VIDEO_RATE_CQP,
        qp_i: 26,
        qp_p: 28,
        ..RgfxVideoEncodeSettings::default()
    }
}

/// What the encoder saw, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Seen {
    /// A frame taken: its index, whether it carried settings, whether it was forced a keyframe,
    /// and whether it is coded in place of the last.
    Took(u64, bool, bool, bool),
    /// A frame encoded: its index, and its source's first luma byte and chroma byte.
    Finished(u64, u8, u8),
}

type Log = Arc<Mutex<Vec<Seen>>>;

/// How a frame of the test's comes out.
#[derive(Clone, Copy, Debug)]
enum Answer {
    /// An access unit of this many bytes, each the frame's index.
    Unit(usize),
    /// A failure.
    Fail,
}

/// An encoder that logs what it is handed and answers `answers` in turn: an access unit of 10
/// bytes once they run out.
struct Encoder {
    log: Log,
    answers: VecDeque<Answer>,
}

/// Checks that refuse a frame wider than `0`.
struct Widest(u32);

impl EncodeChecks for Widest {
    fn check(&self, settings: &RgfxVideoEncodeSettings) -> Result<(), BackendError> {
        if settings.width > self.0 {
            return Err("past the test's largest".into());
        }
        Ok(())
    }
}

impl HostEncoder<P> for Encoder {
    fn checks(&self) -> Box<dyn EncodeChecks> {
        Box::new(Widest(4096))
    }

    fn encode(
        &mut self,
        frame: &EncodeFrame,
        source: &mut FrameSource<'_, P>,
        out: &mut dyn AccessUnit,
    ) -> Result<Encoded, BackendError> {
        let index = frame.frame_index;
        self.log.lock().push(Seen::Took(
            index,
            frame.settings.is_some(),
            frame.force_keyframe,
            frame.in_place,
        ));
        let answer = self.answers.pop_front().unwrap_or(Answer::Unit(10));
        let source = source.host()?;
        // SAFETY: each plane's first row lies in the source's host bytes.
        let (luma, chroma) = unsafe { (*source.luma.at, *source.chroma.at) };
        (self.log.lock()).push(Seen::Finished(index, luma, chroma));
        let Answer::Unit(len) = answer else {
            return Err("the hardware failed".into());
        };
        let fits = out.put(&vec![index as u8; len]);
        Ok(Encoded {
            size: len as u64,
            overflow: !fits,
            keyframe: index == 0,
            parameter_sets: index == 0,
            frame_index: index,
            picture_type: if index == 0 {
                RGFX_VIDEO_PICTURE_I
            } else {
                RGFX_VIDEO_PICTURE_P
            },
        })
    }
}

fn session(p: &FakePlatform, answers: Vec<Answer>, log: &Log) -> HostEncodeSession<P> {
    let encoder = Encoder {
        log: Arc::clone(log),
        answers: answers.into(),
    };
    HostEncodeSession::new(
        &p.device(),
        StdRuntime::shared(),
        RGFX_VIDEO_CODEC_H264,
        "test",
        Box::new(encoder),
    )
    .unwrap()
}

/// A source of `width` by `height` in `source`: its luma plane at 0, its chroma plane at 8192,
/// rows 128 apart.
fn planes(source: &FakeBuffer, width: u64, height: u64) -> (VideoPlane<'_, P>, VideoPlane<'_, P>) {
    let plane = |offset, height| VideoPlane {
        buffer: source,
        offset,
        bytes_per_row: 128,
        row_bytes: width,
        width,
        height,
        cached: source.contents().is_null(),
        pages: None,
        cache: None,
        image: None,
        surface: None,
        #[cfg(windows)]
        drawn: None,
    };
    (plane(0, height), plane(8192, height / 2))
}

/// An encode of frame `index` from `source` into `out`: the access unit at 256, 512 bytes at
/// most, the result at 1024.
fn encode<'a>(source: &'a FakeBuffer, out: &'a FakeBuffer, index: u64) -> VideoEncode<'a, P> {
    let (luma, chroma) = planes(source, 64, 32);
    VideoEncode {
        luma,
        chroma,
        bitstream: out,
        bitstream_offset: 256,
        bitstream_capacity: 512,
        result: out,
        result_offset: 1024,
        frame_index: index,
        force_keyframe: false,
        in_place: false,
    }
}

/// Hands `s` an encode op that carries `settings`: the settings, then `encode`.
fn with_settings(
    s: &HostEncodeSession<P>,
    settings: RgfxVideoEncodeSettings,
    encode: &VideoEncode<'_, P>,
) -> RaiseResult<u64> {
    s.encode_settings(&settings)?;
    s.encode(encode)
}

fn event_of(s: &HostEncodeSession<P>) -> &<P as Platform>::SharedEvent {
    match s.event() {
        EventRef::Shared(event) => event,
        EventRef::Event(_) => panic!("a plain event"),
    }
}

fn result_in(b: &[u8]) -> RgfxVideoEncodeResult {
    RgfxVideoEncodeResult::read_from_bytes(&b[1024..1024 + 32]).unwrap()
}

/// A source in pages, its luma rows 0x11 and its chroma rows 0x22.
fn source(p: &FakePlatform) -> FakeBuffer {
    let b = buffer(p, 16384, SHARED);
    // SAFETY: the fake's Shared buffer holds 16384 host bytes.
    unsafe {
        std::ptr::write_bytes(b.contents().as_ptr::<u8>(), 0x11, 8192);
        std::ptr::write_bytes(b.contents().as_ptr::<u8>().add(8192), 0x22, 8192);
    }
    b
}

/// Each encode answers the next value, signalled once its access unit is in the bitstream's
/// buffer at its offset and its result after it; the frame reads its source in place, and the
/// settings reach the encoder with the frame that carries them.
/// An encode session's event is a shared event, which a failure's post can wait on for the work a
/// walk handed the session (`decode::video`'s `wait_for_hand_offs`): VA-API's and NVENC's
/// sessions, Windows' among them, are this type.
#[test]
fn an_encode_session_s_event_is_shared() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    assert!(matches!(s.event(), EventRef::Shared(_)));
}

#[test]
fn an_encode_writes_its_access_unit_then_its_result_then_signals() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![Answer::Unit(20)], &log);
    let src = source(&p);
    let (first, second) = (buffer(&p, 4096, SHARED), buffer(&p, 4096, SHARED));
    assert_eq!(
        with_settings(&s, settings(), &encode(&src, &first, 0)).unwrap(),
        1
    );
    assert_eq!(s.encode(&encode(&src, &second, 1)).unwrap(), 2);
    // Frame 1 again, in place of the last: the backend is told so.
    let again = buffer(&p, 4096, SHARED);
    let in_place = VideoEncode {
        in_place: true,
        ..encode(&src, &again, 1)
    };
    assert_eq!(s.encode(&in_place).unwrap(), 3);
    assert!(event_of(&s).wait_until_signaled_value(3, 10_000));
    let b = bytes(&first);
    assert!(b[..256].iter().all(|&x| x == UNTOUCHED));
    assert!(b[256..276].iter().all(|&x| x == 0));
    assert!(b[276..1024].iter().all(|&x| x == UNTOUCHED));
    let result = result_in(&b);
    assert_eq!(result.status, RGFX_VIDEO_ENCODE_OK);
    assert_eq!(result.bitstream_size, 20);
    assert_eq!(
        result.flags,
        RGFX_VIDEO_ENCODED_KEYFRAME | RGFX_VIDEO_ENCODED_PARAMETER_SETS
    );
    assert_eq!(
        (result.frame_index, result.picture_type),
        (0, RGFX_VIDEO_PICTURE_I)
    );
    let b = bytes(&second);
    assert!(b[256..266].iter().all(|&x| x == 1));
    let result = result_in(&b);
    assert_eq!((result.bitstream_size, result.flags), (10, 0));
    assert_eq!(
        (result.frame_index, result.picture_type),
        (1, RGFX_VIDEO_PICTURE_P)
    );
    assert_eq!(
        *log.lock(),
        [
            Seen::Took(0, true, false, false),
            Seen::Finished(0, 0x11, 0x22),
            Seen::Took(1, false, false, false),
            Seen::Finished(1, 0x11, 0x22),
            Seen::Took(1, false, false, true),
            Seen::Finished(1, 0x11, 0x22),
        ]
    );
    drop(s);
}

/// Frames that take a time each on `platform`'s clock, which each moves on by its own: an encoder
/// of them, the next first.
struct Timed {
    platform: Arc<FakePlatform>,
    /// How long each frame takes, and what it waits for first.
    frames: VecDeque<(Duration, mpsc::Receiver<()>)>,
}

impl HostEncoder<P> for Timed {
    fn checks(&self) -> Box<dyn EncodeChecks> {
        Box::new(Widest(u32::MAX))
    }

    fn encode(
        &mut self,
        _frame: &EncodeFrame,
        _source: &mut FrameSource<'_, P>,
        _out: &mut dyn AccessUnit,
    ) -> Result<Encoded, BackendError> {
        let (takes, go) = self.frames.pop_front().ok_or("a frame past the test's")?;
        go.recv().map_err(|_| "the test is gone")?;
        self.platform.virtual_clock().advance(takes);
        Ok(Encoded::default())
    }
}

/// A session's end says its frames' times: here the first frame takes 4 ms, and the second, taken
/// as the first starts, waits for it and takes 8 ms. A session of no frames says none, and one
/// whose sources were copied out of a device cache says what a copy took.
#[test]
fn an_encode_session_s_end_says_its_frames_times() {
    let p = Arc::new(FakePlatform::new());
    let ((first, first_go), (second, second_go)) = (mpsc::channel(), mpsc::channel());
    let encoder = Timed {
        platform: Arc::clone(&p),
        frames: VecDeque::from([
            (Duration::from_millis(4), first_go),
            (Duration::from_millis(8), second_go),
        ]),
    };
    let s = on_the_virtual_clock(&p, Box::new(encoder));
    assert_eq!(s.counts.lock().times(), "");
    let (src, out) = (source(&p), buffer(&p, 4096, SHARED));
    with_settings(&s, settings(), &encode(&src, &out, 0)).unwrap();
    s.encode(&encode(&src, &out, 1)).unwrap();
    first.send(()).unwrap();
    second.send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    assert_eq!(
        s.counts.lock().times(),
        "; 6.000 ms each to encode, 8.000 ms at most, after a wait of 2.000 ms each"
    );
    let copied = Counts {
        frames: [3, 0, 0],
        staged: 2,
        staging: Duration::from_millis(3),
        encoding: Duration::from_millis(12),
        encoding_most: Duration::from_millis(5),
        ..Counts::default()
    };
    assert_eq!(
        copied.times(),
        "; 4.000 ms each to encode (the copy out of the cache 1.500 ms), 5.000 ms at most, after a \
         wait of 0.000 ms each"
    );
}

/// A session on `p`'s clock.
fn on_the_virtual_clock(
    p: &Arc<FakePlatform>,
    encoder: Box<dyn HostEncoder<P>>,
) -> HostEncodeSession<P> {
    HostEncodeSession::new(
        &p.device(),
        crate::video::runtime::PlatformRuntime::of(p),
        RGFX_VIDEO_CODEC_H264,
        "test",
        encoder,
    )
    .unwrap()
}

/// Frames that each take all but the longest a frame may lose no session: the bound is each
/// frame's own.
#[test]
fn slow_frames_lose_no_session() {
    let p = Arc::new(FakePlatform::new());
    let takes = ENCODE_WAIT - Duration::from_millis(1);
    let (go, frames): (Vec<_>, VecDeque<_>) = (0..3)
        .map(|_| mpsc::channel())
        .map(|(go, goes)| (go, (takes, goes)))
        .unzip();
    let encoder = Timed {
        platform: Arc::clone(&p),
        frames,
    };
    let s = on_the_virtual_clock(&p, Box::new(encoder));
    let (src, out) = (source(&p), buffer(&p, 4096, SHARED));
    s.encode_settings(&settings()).unwrap();
    for (index, go) in go.iter().enumerate() {
        let value = s.encode(&encode(&src, &out, index as u64)).unwrap();
        go.send(()).unwrap();
        assert!(event_of(&s).wait_until_signaled_value(value, 100_000));
        assert_eq!(result_in(&bytes(&out)).status, RGFX_VIDEO_ENCODE_OK);
    }
    assert!(!s.frames.state.lock().lost);
}

/// A host that sleeps in the middle of a frame loses no session, as the frame ends once it is
/// awake: the clock counts the sleep.
#[test]
fn a_host_that_slept_in_a_frame_loses_no_session() {
    let p = Arc::new(FakePlatform::new());
    let (encoder, standing) = stands(false);
    let s = on_the_virtual_clock(&p, encoder);
    let (src, out) = (source(&p), buffer(&p, 4096, SHARED));
    with_settings(&s, settings(), &encode(&src, &out, 0)).unwrap();
    standing.began.recv_timeout(REAL).expect("the frame's call");
    p.virtual_clock().advance(Duration::from_secs(3600));
    // Room for the watch to see it late.
    std::thread::sleep(Duration::from_millis(50));
    assert!(!s.frames.state.lock().lost);
    standing.returns.send(()).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(1, 100_000));
    assert_eq!(result_in(&bytes(&out)).status, RGFX_VIDEO_ENCODE_OK);
}

/// How long, in real time, a test waits for a thread of its own.
const REAL: Duration = Duration::from_secs(10);

/// Has the time pass that a call which stands has, until its session is lost.
fn until_lost(p: &FakePlatform, frames: &Frames<P>) {
    p.virtual_clock().advance(ENCODE_WAIT);
    for _ in 0..REAL.as_millis() {
        if frames.state.lock().lost {
            return;
        }
        // Once the watch has seen it late, which it does on a thread of its own.
        p.virtual_clock().advance(AWAKE);
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("the session is not lost");
}

/// An encoder whose calls into its driver stand until the test has them return, as they do where
/// the GPU never finishes: a frame's, and, where `stands_at_its_end`, the one that ends it.
struct Stands {
    stands_at_its_end: bool,
    /// Sent as each call begins.
    began: mpsc::Sender<()>,
    /// What each call waits for.
    returns: mpsc::Receiver<()>,
    /// Whether a frame's access unit, written once its call returned, went anywhere.
    written: mpsc::Sender<bool>,
}

/// What the test has of a [`Stands`].
struct Standing {
    began: mpsc::Receiver<()>,
    returns: mpsc::Sender<()>,
    written: mpsc::Receiver<bool>,
}

fn stands(stands_at_its_end: bool) -> (Box<Stands>, Standing) {
    let ((began, begins), (returns, goes), (written, writes)) =
        (mpsc::channel(), mpsc::channel(), mpsc::channel());
    let encoder = Stands {
        stands_at_its_end,
        began,
        returns: goes,
        written,
    };
    let test = Standing {
        began: begins,
        returns,
        written: writes,
    };
    (Box::new(encoder), test)
}

impl HostEncoder<P> for Stands {
    fn checks(&self) -> Box<dyn EncodeChecks> {
        Box::new(Widest(u32::MAX))
    }

    fn encode(
        &mut self,
        _frame: &EncodeFrame,
        _source: &mut FrameSource<'_, P>,
        out: &mut dyn AccessUnit,
    ) -> Result<Encoded, BackendError> {
        let _ = self.began.send(());
        let _ = self.returns.recv();
        let _ = self.written.send(out.put(&[7; 10]));
        Ok(Encoded::default())
    }
}

impl Drop for Stands {
    fn drop(&mut self) {
        if self.stands_at_its_end {
            let _ = self.began.send(());
            let _ = self.returns.recv();
        }
    }
}

/// A frame whose call into the driver never returns loses its session, and nothing else stands
/// for good: past [`ENCODE_WAIT`] and [`AWAKE`] the frame, those queued behind it and the one whose encode waits
/// for a place are answered as failed, a later one is at once, the process's exit does not wait for
/// the call, another session's frames go on, and the session ends while the call still stands. A
/// call that returns after all writes nothing into the guest's buffers.
#[test]
fn a_frame_whose_call_never_returns_loses_its_session_alone() {
    let p = Arc::new(FakePlatform::new());
    let (encoder, standing) = stands(false);
    let s = on_the_virtual_clock(&p, encoder);
    let src = source(&p);
    let outs: Vec<_> = (0..5).map(|_| buffer(&p, 4096, SHARED)).collect();
    s.encode_settings(&settings()).unwrap();
    let held = QUEUED as u64 + 1;
    for index in 0..held {
        let out = &outs[index as usize];
        s.encode(&encode(&src, out, index)).unwrap();
    }
    standing.began.recv_timeout(REAL).expect("the frame's call");
    std::thread::scope(|scope| {
        let waits = scope.spawn(|| s.encode(&encode(&src, &outs[3], held)).unwrap());
        until_lost(&p, &s.frames);
        assert_eq!(waits.join().unwrap(), held + 1);
    });
    assert!(event_of(&s).wait_until_signaled_value(held + 1, 100_000));
    let last = s.encode(&encode(&src, &outs[4], held + 1)).unwrap();
    assert!(event_of(&s).wait_until_signaled_value(last, 0), "at once");
    for (index, out) in outs.iter().enumerate() {
        assert_eq!(result_in(&bytes(out)), failed(), "frame {index}");
    }
    assert!(reims_vgpu_vulkan::exit_gate::steps_given_up() >= 1);
    let other = session(&p, vec![], &Log::default());
    let others = buffer(&p, 4096, SHARED);
    with_settings(&other, settings(), &encode(&src, &others, 0)).unwrap();
    assert!(event_of(&other).wait_until_signaled_value(1, 100_000));
    assert_eq!(result_in(&bytes(&others)).status, RGFX_VIDEO_ENCODE_OK);
    drop((s, other));

    // The guest has its buffers back by now.
    standing.returns.send(()).unwrap();
    let written = standing.written.recv_timeout(REAL);
    assert_eq!(written, Ok(false), "a late access unit was written");
    let first = bytes(&outs[0]);
    assert!(first[..1024].iter().all(|&x| x == UNTOUCHED));
    assert_eq!(result_in(&first), failed());
}

/// A session's end waits no longer than a frame may take for its encoder's, whose call into the
/// driver may stand too, and neither does the process's exit.
#[test]
fn an_encoder_s_end_that_never_returns_does_not_hold_its_session_s() {
    let p = Arc::new(FakePlatform::new());
    let (encoder, standing) = stands(true);
    let s = on_the_virtual_clock(&p, encoder);
    let (src, out) = (source(&p), buffer(&p, 4096, SHARED));
    with_settings(&s, settings(), &encode(&src, &out, 0)).unwrap();
    standing.began.recv_timeout(REAL).expect("the frame's call");
    standing.returns.send(()).unwrap();
    assert_eq!(standing.written.recv_timeout(REAL), Ok(true));
    let frames = Arc::clone(&s.frames);
    std::thread::scope(|scope| {
        let ending = scope.spawn(|| drop(s));
        standing.began.recv_timeout(REAL).expect("the end's call");
        until_lost(&p, &frames);
        ending.join().unwrap();
    });
    assert_eq!(result_in(&bytes(&out)).status, RGFX_VIDEO_ENCODE_OK);
    assert!(reims_vgpu_vulkan::exit_gate::steps_given_up() >= 1);
}

/// An access unit past the capacity writes none of its bytes, and its result says the bytes it
/// needed; a frame the encoder fails gets a failed result. Both are signalled.
#[test]
fn an_overflow_and_a_failure_are_results_and_are_signalled() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![Answer::Unit(600), Answer::Fail], &log);
    let src = source(&p);
    let (first, second) = (buffer(&p, 4096, SHARED), buffer(&p, 4096, SHARED));
    assert_eq!(
        with_settings(&s, settings(), &encode(&src, &first, 0)).unwrap(),
        1
    );
    assert_eq!(s.encode(&encode(&src, &second, 1)).unwrap(), 2);
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    let b = bytes(&first);
    assert!(b[..1024].iter().all(|&x| x == UNTOUCHED));
    let result = result_in(&b);
    assert_eq!(
        (result.status, result.bitstream_size),
        (RGFX_VIDEO_ENCODE_OVERFLOW, 600)
    );
    let result = result_in(&bytes(&second));
    assert_eq!(
        result,
        RgfxVideoEncodeResult {
            status: RGFX_VIDEO_ENCODE_FAILED,
            ..RgfxVideoEncodeResult::default()
        }
    );
    drop(s);
}

/// What faults an encode, and spends no value: a first encode with no settings, settings the
/// session or the encoder does not take, a source smaller than the settings' size, and a result
/// inside the access unit's capacity.
#[test]
fn an_encode_the_session_cannot_take_faults_and_spends_no_value() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let src = source(&p);
    let out = buffer(&p, 4096, SHARED);
    assert!(s.encode(&encode(&src, &out, 0)).is_err());
    let odd = RgfxVideoEncodeSettings {
        width: 63,
        ..settings()
    };
    assert!(with_settings(&s, odd, &encode(&src, &out, 0)).is_err());
    let cabac_baseline = RgfxVideoEncodeSettings {
        profile: RGFX_VIDEO_H264_BASELINE,
        entropy: RGFX_VIDEO_ENTROPY_CABAC,
        ..settings()
    };
    assert!(with_settings(&s, cabac_baseline, &encode(&src, &out, 0)).is_err());
    let ten_bits = RgfxVideoEncodeSettings {
        format: RGFX_VIDEO_FORMAT_P010,
        ..settings()
    };
    assert!(with_settings(&s, ten_bits, &encode(&src, &out, 0)).is_err());
    let wide = RgfxVideoEncodeSettings {
        width: 8192,
        ..settings()
    };
    assert!(with_settings(&s, wide, &encode(&src, &out, 0)).is_err());
    let taller = RgfxVideoEncodeSettings {
        height: 40,
        ..settings()
    };
    assert!(with_settings(&s, taller, &encode(&src, &out, 0)).is_err());
    let mut inside = encode(&src, &out, 0);
    inside.result_offset = 512;
    assert!(with_settings(&s, settings(), &inside).is_err());
    assert!(log.lock().is_empty());
    assert_eq!(
        with_settings(&s, settings(), &encode(&src, &out, 0)).unwrap(),
        1
    );
    drop(s);
}

/// The settings an encode carries stay the session's where the encode is refused, as the guest
/// sends them once: the next frame, which carries none, takes them to the encoder, a session's
/// first settings and a change of them alike, and the frame after it carries none.
#[test]
fn the_settings_of_a_refused_encode_go_with_the_next_frame() {
    let p = FakePlatform::new();
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let src = source(&p);
    let out = buffer(&p, 4096, SHARED);
    let lower = RgfxVideoEncodeSettings {
        qp_p: 40,
        ..settings()
    };
    for (n, sent) in [settings(), lower].into_iter().enumerate() {
        let first = 2 * n as u64;
        // Refused for its result inside the access unit's capacity, after its settings.
        let mut refused = encode(&src, &out, first);
        refused.result_offset = 512;
        assert!(with_settings(&s, sent, &refused).is_err());
        for index in [first, first + 1] {
            let taken = s.encode(&encode(&src, &out, index));
            assert_eq!(taken.expect("the settings were sent"), index + 1);
        }
        assert!(event_of(&s).wait_until_signaled_value(first + 2, 10_000));
        let took: Vec<_> = (log.lock().iter())
            .filter(|seen| matches!(seen, Seen::Took(index, ..) if *index >= first))
            .cloned()
            .collect();
        let expected = [
            Seen::Took(first, true, false, false),
            Seen::Took(first + 1, false, false, false),
        ];
        assert_eq!(took, expected, "{sent:?}");
        assert_eq!(s.state.lock().settings, Some(sent));
    }
    drop(s);
}

/// Settings the encoder there is refused are not lost: it goes, its frame failing, and the next
/// frame, which carries none, makes an encoder of them, as it does where one is not made.
#[test]
fn settings_an_encoder_refuses_make_the_next_one() {
    let mut made = MadeEncoder::<u32>::default();
    let settings = |qp_p| RgfxVideoEncodeSettings { qp_p, ..settings() };
    // The fake encoder is the QP it codes at.
    let make = |s: &RgfxVideoEncodeSettings| -> Result<u32, BackendError> { Ok(s.qp_p) };
    let change = |encoder: &mut u32,
                  _: &RgfxVideoEncodeSettings,
                  new: &RgfxVideoEncodeSettings|
     -> Result<(), BackendError> {
        *encoder = new.qp_p;
        Ok(())
    };
    let refuse = |_: &mut u32,
                  _: &RgfxVideoEncodeSettings,
                  _: &RgfxVideoEncodeSettings|
     -> Result<(), BackendError> { Err("the driver takes no change now".into()) };
    assert_eq!(
        made.take(Some(&settings(28)), make, change).ok(),
        Some(&mut 28)
    );
    assert_eq!(
        made.take(Some(&settings(30)), make, change).ok(),
        Some(&mut 30)
    );
    assert!(made.take(Some(&settings(40)), make, refuse).is_err());
    let next = made.take(None, make, change);
    assert_eq!(next.ok(), Some(&mut 40), "the settings sent last");
    assert_eq!(made.take(None, make, change).ok(), Some(&mut 40));
}

/// An encoder that failed a frame goes, and the next frame, which carries no settings, makes one
/// of those in force; where the frame carries some, of those.
#[test]
fn an_encoder_that_failed_is_made_again_of_its_settings() {
    let mut made = MadeEncoder::<(u32, u32)>::default();
    let settings = |qp_p| RgfxVideoEncodeSettings { qp_p, ..settings() };
    // The fake encoder is its place among those made, and the QP it was made at.
    let count = std::cell::Cell::new(0);
    let make = |s: &RgfxVideoEncodeSettings| -> Result<(u32, u32), BackendError> {
        count.set(count.get() + 1);
        Ok((count.get(), s.qp_p))
    };
    let keep = |_: &mut (u32, u32),
                _: &RgfxVideoEncodeSettings,
                _: &RgfxVideoEncodeSettings|
     -> Result<(), BackendError> { Ok(()) };
    made.unmake();
    assert!(made.take(None, make, keep).is_err(), "none was made yet");
    assert_eq!(
        made.take(Some(&settings(28)), make, keep).ok(),
        Some(&mut (1, 28))
    );
    // A change the encoder takes as it runs is in force too.
    assert!(made.take(Some(&settings(31)), make, keep).is_ok());
    assert_eq!(made.settings(), Some(settings(31)));
    made.unmake();
    assert_eq!(made.settings(), None);
    assert_eq!(made.take(None, make, keep).ok(), Some(&mut (2, 31)));
    made.unmake();
    assert_eq!(
        made.take(Some(&settings(40)), make, keep).ok(),
        Some(&mut (3, 40))
    );
}

/// An encoder that missed a deadline is the session's last: no later frame makes another, whose
/// frame would be with the device beside the late one, whether it carries settings or not.
#[test]
fn an_encoder_that_missed_a_deadline_is_the_last() {
    let mut made = MadeEncoder::<u32>::default();
    let count = std::cell::Cell::new(0);
    let make = |_: &RgfxVideoEncodeSettings| -> Result<u32, BackendError> {
        count.set(count.get() + 1);
        Ok(count.get())
    };
    let keep = |_: &mut u32,
                _: &RgfxVideoEncodeSettings,
                _: &RgfxVideoEncodeSettings|
     -> Result<(), BackendError> { Ok(()) };
    assert!(made.take(Some(&settings()), make, keep).is_ok());
    made.give_up("no access unit in time".to_owned());
    let other = RgfxVideoEncodeSettings {
        height: 16,
        ..settings()
    };
    for carried in [None, Some(&settings()), Some(&other)] {
        let refused = made.take(carried, make, keep);
        assert!(refused.is_err_and(|why| why.to_string().contains("in time")));
        assert!(made.get().is_err());
    }
    made.unmake();
    assert!(made.take(Some(&other), make, keep).is_err());
    assert_eq!(count.get(), 1, "no encoder made beside the late frame");
    // A session the guest opens after it has an encoder of its own.
    let mut next = MadeEncoder::<u32>::default();
    assert!(next.take(Some(&settings()), make, keep).is_ok());
}

/// Frames that fail alike one after another are logged once, and another failure again.
#[test]
fn a_run_of_the_same_failure_is_said_once() {
    let mut counts = Counts::default();
    let said = ["late", "late", "late", "refused", "late"].map(|why| {
        let said = counts.is_new_failure(why.to_owned());
        counts.frames[2] += 1;
        said
    });
    assert_eq!(said, [true, false, false, true, true]);
}

/// The frames an encoder has at once: the one it is at, and the most there were.
#[derive(Default)]
struct Busy {
    now: std::sync::atomic::AtomicUsize,
    most: std::sync::atomic::AtomicUsize,
    order: Mutex<Vec<u64>>,
}

/// An encoder that takes a moment over each frame.
struct Slow(Arc<Busy>);

impl HostEncoder<P> for Slow {
    fn checks(&self) -> Box<dyn EncodeChecks> {
        Box::new(Widest(4096))
    }

    fn encode(
        &mut self,
        frame: &EncodeFrame,
        _source: &mut FrameSource<'_, P>,
        _out: &mut dyn AccessUnit,
    ) -> Result<Encoded, BackendError> {
        use std::sync::atomic::Ordering::SeqCst;
        let busy = &self.0;
        let now = busy.now.fetch_add(1, SeqCst) + 1;
        busy.most.fetch_max(now, SeqCst);
        busy.order.lock().push(frame.frame_index);
        std::thread::sleep(Duration::from_millis(1));
        busy.now.fetch_sub(1, SeqCst);
        Ok(Encoded {
            size: 1,
            overflow: false,
            keyframe: false,
            parameter_sets: false,
            frame_index: frame.frame_index,
            picture_type: RGFX_VIDEO_PICTURE_P,
        })
    }
}

/// Sixty frames a guest sends at once are with the encoder one at a time, in their order: the next
/// is handed over once the last one's access unit is back.
#[test]
fn frames_sent_at_once_are_encoded_one_at_a_time() {
    let p = FakePlatform::new();
    let busy = Arc::new(Busy::default());
    let s = HostEncodeSession::<P>::new(
        &p.device(),
        StdRuntime::shared(),
        RGFX_VIDEO_CODEC_H264,
        "test",
        Box::new(Slow(Arc::clone(&busy))),
    )
    .unwrap();
    let (source, out) = (source(&p), buffer(&p, 4096, SHARED));
    s.encode_settings(&settings()).unwrap();
    for index in 0..60 {
        assert_eq!(s.encode(&encode(&source, &out, index)).unwrap(), index + 1);
    }
    drop(s);
    assert_eq!(*busy.order.lock(), (0..60).collect::<Vec<u64>>());
    assert_eq!(busy.most.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// A source plane in a device cache is copied by the GPU into the staging buffer, its rows at
/// their pitch, before the frame reads it there; a plane in pages beside it is read in place.
#[test]
fn a_source_in_a_device_cache_is_copied_out_of_it_first() {
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let cache = buffer(&p, 16384, PRIVATE);
    let pages = source(&p);
    let out = buffer(&p, 4096, SHARED);
    let (luma, _) = planes(&cache, 64, 32);
    let (_, chroma) = planes(&pages, 64, 32);
    let mut e = encode(&pages, &out, 0);
    (e.luma, e.chroma) = (luma, chroma);
    assert_eq!(with_settings(&s, settings(), &e).unwrap(), 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    let copies = p.call_log().calls_to(COPY);
    // One of all its rows, 64 bytes of each 128, and the bytes between them.
    assert_eq!(copies.len(), 1);
    let from = Arg::obj(&cache);
    assert_eq!(copies[0].args[0], from);
    assert_eq!(
        (copies[0].args[1].clone(), copies[0].args[4].clone()),
        (Arg::U64(0), Arg::U64(31 * 128 + 64))
    );
    assert_eq!(result_in(&bytes(&out)).status, RGFX_VIDEO_ENCODE_OK);
    assert_eq!(s.counts.lock().staged, 1);
    let finished = log.lock().last().cloned();
    assert!(matches!(finished, Some(Seen::Finished(0, _, 0x22))));
    drop(s);
}

/// A source plane in a device cache read from its image, its cache's surface's
/// (`VideoPlane::image`), is copied by the GPU out of the image into the staging buffer, its
/// rows at the plane's pitch, the frame's texels of each, rather than out of the cache's buffer,
/// which lacks the guest's writes.
#[test]
fn a_source_read_from_its_plane_images_is_staged_out_of_the_images() {
    use reims_vgpu_vulkan::core::platform::Handle as _;
    use reims_vgpu_vulkan::core::platform::types::MtlSize;
    use reims_vgpu_vulkan::core::platform::values::TextureDesc;
    const FROM_TEXTURE: &str = "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:\
        toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:";
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let cache = buffer(&p, 16384, PRIVATE);
    let out = buffer(&p, 4096, SHARED);
    let image = |format, width, height| {
        let made = p.texture_descriptor(&TextureDesc {
            pixel_format: format,
            width,
            height,
            ..TextureDesc::default()
        });
        p.device().new_texture(&made).unwrap()
    };
    let (y, uv) = (image(10, 64, 32), image(30, 32, 16));
    let mut e = encode(&cache, &out, 0);
    (e.luma.image, e.chroma.image) = (Some(y.clone_ref()), Some(uv.clone_ref()));
    assert_eq!(with_settings(&s, settings(), &e).unwrap(), 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(
        p.call_log().calls_to(COPY).is_empty(),
        "nothing of the cache's buffer"
    );
    let from: Vec<_> = (p.call_log().calls_to(FROM_TEXTURE).iter())
        .map(|c| (c.args[0].as_obj(), c.args[4].clone(), c.args[7].clone()))
        .collect();
    let size = |w, h| Arg::val(&MtlSize::new(w, h, 1));
    assert_eq!(
        from,
        [
            (Some(y.id()), size(64, 32), Arg::U64(128)),
            (Some(uv.id()), size(32, 16), Arg::U64(128)),
        ]
    );
    assert_eq!(result_in(&bytes(&out)).status, RGFX_VIDEO_ENCODE_OK);
    assert_eq!(s.counts.lock().staged, 1);
    drop(s);
}

/// A source plane in a device cache whose copy out the platform makes no blit encoder for fails
/// its frame, signalled with a failed result, rather than handing the encoder the staging
/// buffer's earlier bytes (`Stage::copy_with_caches`); the next frame's copy runs as any.
#[test]
fn a_source_whose_copy_out_has_no_blit_encoder_fails_its_frame() {
    use reims_vgpu_vulkan::core::testkit::Step;
    let p = FakePlatform::new();
    p.world().set_auto_complete(Some(CompleteOn::Caller));
    let log = Log::default();
    let s = session(&p, vec![], &log);
    let cache = buffer(&p, 16384, PRIVATE);
    let pages = source(&p);
    let (failed, next) = (buffer(&p, 4096, SHARED), buffer(&p, 4096, SHARED));
    let (luma, _) = planes(&cache, 64, 32);
    let (_, chroma) = planes(&pages, 64, 32);
    p.script().push("blitCommandEncoder", Step::Nil);
    let mut e = encode(&pages, &failed, 0);
    (e.luma, e.chroma) = (luma, chroma);
    assert_eq!(with_settings(&s, settings(), &e).unwrap(), 1);
    assert!(event_of(&s).wait_until_signaled_value(1, 10_000));
    assert!(
        p.call_log().calls_to(COPY).is_empty(),
        "no copy out of the cache"
    );
    assert_eq!(result_in(&bytes(&failed)).status, RGFX_VIDEO_ENCODE_FAILED);
    assert!(
        !(log.lock().iter()).any(|seen| matches!(seen, Seen::Finished(..))),
        "the encoder read no source"
    );

    let (luma, _) = planes(&cache, 64, 32);
    let (_, chroma) = planes(&pages, 64, 32);
    let mut e = encode(&pages, &next, 1);
    (e.luma, e.chroma) = (luma, chroma);
    assert_eq!(s.encode(&e).unwrap(), 2);
    assert!(event_of(&s).wait_until_signaled_value(2, 10_000));
    assert_eq!(
        p.call_log().calls_to(COPY).len(),
        1,
        "the next frame's copy, one of all the plane's rows"
    );
    assert_eq!(result_in(&bytes(&next)).status, RGFX_VIDEO_ENCODE_OK);
    drop(s);
}

/// A change of the size, profile, level, keyframe interval, colour, entropy coder, or frame order
/// starts a new sequence; a change of the bitrate, QPs, quality or frame rate, or of a hint of the
/// frame's, does not.
#[test]
fn what_starts_a_new_sequence() {
    let old = settings();
    let flags = |flags| RgfxVideoEncodeSettings { flags, ..old };
    for new in [
        RgfxVideoEncodeSettings { width: 640, ..old },
        RgfxVideoEncodeSettings {
            profile: RGFX_VIDEO_H264_MAIN,
            ..old
        },
        RgfxVideoEncodeSettings { level: 40, ..old },
        RgfxVideoEncodeSettings {
            key_frame_interval: 30,
            ..old
        },
        RgfxVideoEncodeSettings { matrix: 9, ..old },
        RgfxVideoEncodeSettings {
            entropy: RGFX_VIDEO_ENTROPY_CAVLC,
            ..old
        },
        flags(RGFX_VIDEO_ENCODE_REORDERED),
        flags(RGFX_VIDEO_ENCODE_INTERACTIVE),
    ] {
        assert!(new_sequence(&old, &new), "{new:?}");
    }
    for new in [
        RgfxVideoEncodeSettings { qp_p: 30, ..old },
        RgfxVideoEncodeSettings { quality: 80, ..old },
        RgfxVideoEncodeSettings {
            frame_rate_num: 60,
            ..old
        },
        RgfxVideoEncodeSettings {
            rate_control: RGFX_VIDEO_RATE_CBR,
            average_bitrate: 1_000_000,
            ..old
        },
        flags(RGFX_VIDEO_ENCODE_HARD_LIMIT),
    ] {
        assert!(!new_sequence(&old, &new), "{new:?}");
    }
    let interactive = flags(RGFX_VIDEO_ENCODE_INTERACTIVE);
    let disposable = flags(RGFX_VIDEO_ENCODE_INTERACTIVE | RGFX_VIDEO_ENCODE_NON_REFERENCE);
    assert!(!new_sequence(&interactive, &disposable));
    assert!(!new_sequence(&disposable, &interactive));
}

/// References the guest chooses are taken of a codec whose entry lists them, in display order
/// alone; and a picture that is no reference, in such a stream alone.
#[test]
fn references_the_guest_chooses_are_the_entry_s_to_take() {
    let entry = RgfxVideoCodecCaps {
        min_size: [16; 2],
        max_size: [4096; 2],
        ..RgfxVideoCodecCaps::default()
    };
    let taken = |listed, flags| {
        let encode = RgfxVideoEncodeCaps {
            rate_controls: 1 << RGFX_VIDEO_RATE_CQP,
            flags: listed,
            ..RgfxVideoEncodeCaps::default()
        };
        let settings = RgfxVideoEncodeSettings {
            flags,
            ..settings()
        };
        (Limits::of(&entry, &encode))
            .take(&settings, "a profile", "the test")
            .is_ok()
    };
    let listed = RGFX_VIDEO_ENCODE_CAP_INTERACTIVE;
    let (chosen, dropped) = (
        RGFX_VIDEO_ENCODE_INTERACTIVE,
        RGFX_VIDEO_ENCODE_NON_REFERENCE,
    );
    assert!(taken(listed, chosen) && taken(listed, chosen | dropped));
    assert!(!taken(0, chosen) && !taken(0, chosen | dropped));
    assert!(!taken(listed, dropped) && !taken(0, dropped));
    assert!(!taken(listed, chosen | RGFX_VIDEO_ENCODE_REORDERED));
    assert!(taken(listed, 0) && taken(0, RGFX_VIDEO_ENCODE_REORDERED));
}

/// The settings every backend takes: each H.264 and HEVC profile with its format, and H.264's
/// entropy coders where the profile has them.
#[test]
fn the_settings_every_backend_takes() {
    let h264 = |profile, entropy| RgfxVideoEncodeSettings {
        profile,
        entropy,
        ..settings()
    };
    assert!(check_settings(RGFX_VIDEO_CODEC_H264, &settings()).is_ok());
    assert!(check_settings(RGFX_VIDEO_CODEC_H264, &h264(RGFX_VIDEO_H264_BASELINE, 0)).is_ok());
    let cavlc = h264(RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_ENTROPY_CAVLC);
    assert!(check_settings(RGFX_VIDEO_CODEC_H264, &cavlc).is_ok());
    let cabac = h264(RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_ENTROPY_CABAC);
    assert!(check_settings(RGFX_VIDEO_CODEC_H264, &cabac).is_ok());
    assert!(check_settings(RGFX_VIDEO_CODEC_H264, &h264(RGFX_VIDEO_H264_HIGH, 3)).is_err());
    let main10 = RgfxVideoEncodeSettings {
        profile: RGFX_VIDEO_HEVC_MAIN_10,
        format: RGFX_VIDEO_FORMAT_P010,
        ..settings()
    };
    assert!(check_settings(RGFX_VIDEO_CODEC_HEVC, &main10).is_ok());
    let main_p010 = RgfxVideoEncodeSettings {
        profile: RGFX_VIDEO_HEVC_MAIN,
        ..main10
    };
    assert!(check_settings(RGFX_VIDEO_CODEC_HEVC, &main_p010).is_err());
    let hevc_cavlc = RgfxVideoEncodeSettings {
        entropy: RGFX_VIDEO_ENTROPY_CAVLC,
        ..main10
    };
    assert!(check_settings(RGFX_VIDEO_CODEC_HEVC, &hevc_cavlc).is_err());
    assert!(check_settings(RGFX_VIDEO_CODEC_HEVC, &settings()).is_err());
    for rate in [0, 4] {
        let s = RgfxVideoEncodeSettings {
            rate_control: rate,
            ..settings()
        };
        assert!(check_settings(RGFX_VIDEO_CODEC_H264, &s).is_err());
    }
}

/// The rate controls the wire's settings ask for: CQP's QPs at most 51, CBR's rate within a u32
/// and at least one, and a VBR's peak 1.05 times its average where it names none, and never
/// below its average.
#[test]
fn the_rate_control_of_each_mode() {
    let s = RgfxVideoEncodeSettings {
        rate_control: RGFX_VIDEO_RATE_CQP,
        qp_i: 20,
        qp_p: 60,
        qp_b: 51,
        ..RgfxVideoEncodeSettings::default()
    };
    assert_eq!(
        rate_of(&s),
        RateControl::ConstantQp {
            intra: 20,
            predicted: 51,
            bidirectional: 51
        }
    );
    let cbr = |average| RgfxVideoEncodeSettings {
        rate_control: RGFX_VIDEO_RATE_CBR,
        average_bitrate: average,
        ..RgfxVideoEncodeSettings::default()
    };
    assert_eq!(
        rate_of(&cbr(1 << 40)),
        RateControl::ConstantBitRate {
            bits_per_second: u32::MAX
        }
    );
    assert_eq!(
        rate_of(&cbr(0)),
        RateControl::ConstantBitRate { bits_per_second: 1 }
    );
    let vbr = |average, max_bitrate| RgfxVideoEncodeSettings {
        rate_control: RGFX_VIDEO_RATE_VBR,
        average_bitrate: average,
        max_bitrate,
        ..RgfxVideoEncodeSettings::default()
    };
    assert_eq!(
        rate_of(&vbr(4_000_000, 0)),
        RateControl::VariableBitRate {
            average_bits_per_second: 4_000_000,
            peak_bits_per_second: 4_200_000
        }
    );
    assert_eq!(
        rate_of(&vbr(4_000_000, 6_000_000)),
        RateControl::VariableBitRate {
            average_bits_per_second: 4_000_000,
            peak_bits_per_second: 6_000_000
        }
    );
    assert_eq!(
        rate_of(&vbr(4_000_000, 1_000_000)),
        RateControl::VariableBitRate {
            average_bits_per_second: 4_000_000,
            peak_bits_per_second: 4_000_000
        }
    );
}

/// Each profile the wire names is the encode profile of its codec and bit, and HEVC Main 4:2:2 10
/// has none.
#[test]
fn the_wire_s_profiles_are_the_encoders() {
    for (profile, codec, bit) in PROFILES {
        assert_eq!(wire_profile(profile), Some((codec, bit)));
        assert_eq!(encode_profile(codec, bit), Some(profile));
    }
    assert_eq!(wire_profile(Profile::HevcMain42210), None);
    assert_eq!(
        encode_profile(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_H264_HIGH),
        None
    );
}
