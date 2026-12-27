//! The harness's leg with no card: the fake platform, its guest RAM, and a fake arm whose device
//! writes each picture into the surface the guest lent as a hardware arm's does, on the
//! platform's virtual clock. A delay of seconds is a step of the clock, not a sleep, so every
//! point's seeded test runs in the default suite on every host.
//!
//! The fake arm's device ([`FakeArm`]) waits for its decode, then its write, as the hardware arms
//! wait for theirs: [`DEVICE_WAIT`] on the runtime's clock each, the decode done once
//! [`Point::DecodeWait`]'s delay has passed and the write once [`Point::WriteWait`]'s has. Past
//! the wait the decode fails as a malfunction, as VA-API's and NVDEC's do, and the decoder fails
//! each later decode at once. A write past its wait is kept on `Lingering` until the delay has
//! passed, when it lands in the surface. A decode past its wait, into the device's own memory
//! before any write into the surface began, is kept so too, writing nothing the guest lent
//! ([`LateDecode`]). Its pictures are its own ([`picture`]), not a decode of the
//! stream's samples, and the stream's MD5s are theirs; they are smaller than the stream's
//! ([`SIZE`]), so that a run reads and writes little of the fake platform's RAM, whose every
//! read brings each of its aliases up to date (`FakeVm::sync`) byte by byte.
//!
//! On Linux the arm has a second way into the surface, its copied mode (`copied`): its device
//! writes each picture into a scratch, which the device's GPU copies into the surface, by the VA
//! arm's GPU copy.

use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::wire::{RGFX_VIDEO_CODEC_VP9, RgfxVideoCodecCaps};
use reims_vgpu_video::core::backend::BackendError as VideoError;
use reims_vgpu_video::core::device_memory::HostView;
use reims_vgpu_video::core::device_wait::{DEVICE_WAIT, Lingering, Unfinished, poll_until};
use reims_vgpu_video::core::runtime::Runtime;
use reims_vgpu_video::core::surfaces::SurfaceLayout;
use reims_vgpu_video::paravirt::{Codec, Decoded, LandedBy};
use reims_vgpu_video::video_delay::{self, Delay, Point, Schedule};
use reims_vgpu_vulkan::core::memory::descriptor::{GuestPhysicalRange, MemoryMapDescriptor};
use reims_vgpu_vulkan::core::memory::map::MemoryMap;
use reims_vgpu_vulkan::core::platform::Platform as _;
use reims_vgpu_vulkan::core::testkit::{FakePlatform, GuestRam};

use super::super::decode::{
    GraphicsDecoder, GraphicsVideo, GraphicsVideoSession, GuestDecoder, GuestOutput,
};
use super::super::vt::VtBackend;
use super::{
    GuestBytes, Picture, QuietClock, RAM_BYTES, Rig, Stream, Verdict,
    failed_decodes_said_once_a_kind, host_of, run, run_suspended, seeds,
};

#[cfg(target_os = "linux")]
mod copied;

/// The guest RAM's first byte.
const RAM: u64 = 0x10_0000;

/// The fake arm's picture `n` of a `width` by `height` stream: a gradient that moves with `n`.
pub(super) fn picture(n: u64, (width, height): (u32, u32)) -> Picture {
    let (width, height) = (width as usize, height as usize);
    let n = n as usize;
    let mut luma = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            luma.push(((x + 2 * y + 7 * n) % 220 + 16) as u8);
        }
    }
    let mut chroma = Vec::with_capacity(width * height / 2);
    for y in 0..height / 2 {
        for x in 0..width {
            chroma.push(((x / 2 + y + 3 * n) % 224 + 16) as u8);
        }
    }
    Picture {
        width,
        height,
        luma,
        chroma,
    }
}

/// The fake arm's video: one VP9 decoder whose pictures land in the surfaces the guest lends.
struct FakeVideo {
    runtime: Arc<dyn Runtime>,
    /// How many of each decoder's first decodes predict from a reference it does not hold, as a
    /// session's that starts past its stream's key frame do: each answered a missing reference.
    missing_first: u64,
    /// The device's GPU, where the arm lands its pictures in its copied mode.
    #[cfg(target_os = "linux")]
    copied: Option<Arc<copied::Gpu>>,
}

impl GraphicsVideo<FakePlatform> for FakeVideo {
    fn caps(&self) -> Vec<RgfxVideoCodecCaps> {
        Vec::new()
    }

    fn session(
        &self,
        _codec: u32,
        _direction: u32,
    ) -> Option<Arc<dyn GraphicsVideoSession<FakePlatform>>> {
        None
    }

    fn guest_decoder(&self, codec: u32) -> Option<Box<dyn GuestDecoder<FakePlatform>>> {
        (codec == RGFX_VIDEO_CODEC_VP9).then(|| {
            Box::new(FakeArm {
                runtime: Arc::clone(&self.runtime),
                decodes: 0,
                missing: self.missing_first,
                stalled: false,
                #[cfg(target_os = "linux")]
                copied: (self.copied.as_ref()).map(|gpu| copied::Arm::new(gpu, &self.runtime)),
            }) as Box<dyn GuestDecoder<FakePlatform>>
        })
    }

    fn guest_decodes(&self) -> bool {
        true
    }
}

/// A decoder of the fake arm (module doc).
struct FakeArm {
    runtime: Arc<dyn Runtime>,
    /// Its decodes so far: the next picture's number.
    decodes: u64,
    /// Its next decodes that predict from a reference it does not hold
    /// ([`FakeVideo::missing_first`]): none puts out a picture.
    missing: u64,
    /// Whether a decode or a write of its ran past its wait, after which it fails each decode at
    /// once.
    stalled: bool,
    /// Its copied mode's copies, where it lands its pictures so.
    #[cfg(target_os = "linux")]
    copied: Option<copied::Arm>,
}

/// The fake device's write of a picture into a surface the guest lent.
struct Write {
    view: HostView,
    layout: SurfaceLayout,
    picture: Picture,
}

impl Write {
    /// Lands the picture: each plane's rows at the layout's offset and pitch.
    fn land(&self) {
        let planes = [&self.picture.luma, &self.picture.chroma];
        let rows = [self.picture.height, self.picture.height / 2];
        for ((plane, bytes), rows) in self.layout.planes.iter().zip(planes).zip(rows) {
            for row in 0..rows {
                let width = self.picture.width;
                let at = self.view.offset + plane.offset + row * plane.bytes_per_row;
                assert!(at + width <= self.view.size, "a row past the view");
                // SAFETY: `width` bytes inside the view, which `view.hold` keeps mapped, from the
                // picture's own row.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes[row * width..].as_ptr(),
                        self.view.first.as_ptr().add(at),
                        width,
                    );
                }
            }
        }
    }
}

/// A write past its wait, kept on `Lingering` until its delay has passed: then it lands, and is
/// done.
struct LateWrite {
    delay: Delay,
    write: Option<Write>,
}

impl Unfinished for LateWrite {
    fn finished(&mut self) -> bool {
        if self.delay.holds() {
            return false;
        }
        if let Some(write) = self.write.take() {
            write.land();
        }
        true
    }
}

/// A decode past its wait, kept on `Lingering` until its delay has passed: the fake device's
/// decode into its own memory, before any write into the surface the guest lent began.
struct LateDecode {
    delay: Delay,
}

impl Unfinished for LateDecode {
    fn finished(&mut self) -> bool {
        !self.delay.holds()
    }

    /// `false`: the decode writes the fake device's own memory alone, as NVDEC's decode its
    /// decode surface before the frame's copies are made; the write into the surface the guest
    /// lent was not begun (`FakeArm`'s `decode`).
    fn writes_lent(&self) -> bool {
        false
    }
}

impl GuestDecoder<FakePlatform> for FakeArm {
    fn forget_pictures(&mut self) {}

    fn decode(
        &mut self,
        _parameter_sets: &[u8],
        _au: &[u8],
        output: &GuestOutput<'_, FakePlatform>,
        _region: Option<[u32; 4]>,
    ) -> Result<Decoded, VideoError> {
        if self.stalled {
            return Err(VideoError::Malfunction(
                "a decoder whose device's write ran past its wait".to_owned(),
            ));
        }
        if self.missing > 0 {
            self.missing -= 1;
            return Err(VideoError::MissingReference(
                "a fake picture that predicts from one its decoder never had".to_owned(),
            ));
        }
        let n = self.decodes;
        self.decodes += 1;
        // The device's decode into its own memory, waited for before its write begins.
        let decoding = video_delay::at(Point::DecodeWait);
        let deadline = self.runtime.deadline_in(DEVICE_WAIT);
        if poll_until(&*self.runtime, deadline, || {
            (!decoding.holds()).then_some(())
        })
        .is_none()
        {
            self.stalled = true;
            Lingering::process(&self.runtime).keep(
                "a fake device's decode into its own memory".to_owned(),
                Box::new(LateDecode { delay: decoding }),
            );
            return Err(VideoError::Malfunction(
                "a fake device's decode ran past its wait".to_owned(),
            ));
        }
        let delay = video_delay::at(Point::WriteWait);
        // In its copied mode, a picture whose copy the copier declines is written in place.
        #[cfg(target_os = "linux")]
        if let Some(copied) = &mut self.copied
            && copied.land(n, output, delay)?.is_none()
        {
            return Ok(Decoded::Landed(LandedBy::Gpu));
        }
        self.write_in_place(n, output, delay)
    }
}

impl FakeArm {
    /// Writes picture `n` into `output`'s surface by the device, done once `delay` has passed
    /// (module doc).
    fn write_in_place(
        &mut self,
        n: u64,
        output: &GuestOutput<'_, FakePlatform>,
        delay: Delay,
    ) -> Result<Decoded, VideoError> {
        let layout = output.layout.clone();
        let view = (output.memory.host_view())
            .map_err(|e| VideoError::Malfunction(format!("no view of the surface: {e}")))?;
        let picture = picture(n, (layout.width, layout.height));
        let write = Write {
            view,
            layout,
            picture,
        };
        let deadline = self.runtime.deadline_in(DEVICE_WAIT);
        if poll_until(&*self.runtime, deadline, || (!delay.holds()).then_some(())).is_some() {
            write.land();
            return Ok(Decoded::Landed(LandedBy::Hardware));
        }
        self.stalled = true;
        let late = LateWrite {
            delay,
            write: Some(write),
        };
        Lingering::process(&self.runtime).keep(
            "a fake device's write into a guest's surface".to_owned(),
            Box::new(late),
        );
        Err(VideoError::Malfunction(
            "a fake device's write into a guest's surface ran past its wait".to_owned(),
        ))
    }
}

/// The fake leg's guest RAM, its aliases (the views the device makes of it) brought up to date
/// at each read and write (`FakeVm::sync`).
struct FakeBytes(GuestRam, Arc<FakePlatform>);

impl GuestBytes for FakeBytes {
    fn read(&self, pa: u64, len: usize) -> Vec<u8> {
        self.1.fake_vm().sync();
        self.0.read_vec(pa, len as u64).expect("guest RAM")
    }

    fn fill(&self, pa: u64, len: usize, byte: u8) {
        let at = self.0.host_addr(pa).expect("guest RAM");
        assert!(self.1.fake_vm().write(at, &vec![byte; len]), "guest RAM");
    }
}

/// A rig on the fake platform and the fake arm (module doc), and what it keeps alive.
fn rig() -> (Rig, Box<dyn Any>) {
    rig_missing_first(0)
}

/// [`rig`], each of whose decoders answers its first `missing_first` decodes a missing reference
/// ([`FakeVideo::missing_first`]).
fn rig_missing_first(missing_first: u64) -> (Rig, Box<dyn Any>) {
    rig_of(|_, runtime| FakeVideo {
        runtime,
        missing_first,
        #[cfg(target_os = "linux")]
        copied: None,
    })
}

/// A rig on the fake platform and the video `make_video` makes on it, its clock the runtime it is
/// handed, and what the rig keeps alive.
fn rig_of(
    make_video: impl FnOnce(&Arc<FakePlatform>, Arc<dyn Runtime>) -> FakeVideo,
) -> (Rig, Box<dyn Any>) {
    let p = Arc::new(FakePlatform::new());
    let quiet = QuietClock::over(crate::video::runtime::PlatformRuntime::of(&p));
    let runtime: Arc<dyn Runtime> = Arc::clone(&quiet) as Arc<dyn Runtime>;
    let page = (p.vm().page_size())
        .max(reims_vgpu_vulkan::core::memory::PAGE_SIZE)
        .max(4096);
    let region = Arc::new(Region::new(0x10_0000).unwrap());
    let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
    let ram = GuestRam::with_range(RAM, RAM_BYTES).unwrap();
    p.fake_vm().adopt(&ram);
    let mut desc = MemoryMapDescriptor::new();
    for r in ram.ranges() {
        desc.add_range(GuestPhysicalRange {
            physical_address: r.physical_address,
            physical_length: r.physical().physical_length,
            host_address: r.host(),
        });
    }
    dec.set_guest_memory(MemoryMap::new(Arc::clone(&p), &desc).unwrap(), Arc::new(()));
    let video = Arc::new(make_video(&p, Arc::clone(&runtime)));
    let backend = VtBackend::new(video, dec.lent_views(), p.device(), Arc::clone(&runtime));
    let host = host_of(Codec::Vp9, Arc::new(backend), Arc::clone(&runtime));
    let clock = Arc::clone(&p);
    let seen = std::cell::Cell::new(0);
    let stepped = Arc::clone(&quiet);
    let step = move |horizon| {
        let mut moves = seen.get();
        let step = stepped.step(&mut moves, horizon);
        seen.set(moves);
        if let Some(step) = step {
            clock.virtual_clock().advance(step);
        }
    };
    let rig = Rig {
        host,
        runtime,
        idle: Box::new(step),
        quiet: Some(quiet),
        bytes: Box::new(FakeBytes(ram, Arc::clone(&p))),
        ram: RAM,
        page,
        luma_at: 0,
        leg: "no card: the fake platform and arm, on virtual time".to_owned(),
    };
    (rig, Box::new((dec, p)))
}

/// The size of the fake arm's pictures, and of the surfaces the guest lends it.
const SIZE: (u32, u32) = (128, 72);

/// The stream the fake leg plays: VP9's samples, the fake arm's [`SIZE`] pictures.
fn stream() -> Stream {
    let mut stream = Stream::vp9_profile_0();
    stream.name = "vp9p0's samples, the fake arm's 128x72 pictures";
    (stream.width, stream.height) = SIZE;
    stream.with_pictures(|n| picture(n, SIZE))
}

/// The frames a seeded run plays.
const SEEDED_FRAMES: usize = 12;

/// The seeds each point's test plays.
const SEEDS: [u64; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// Plays `stream` on a new rig under `schedule` for `frames` frames.
fn played(frames: Option<usize>, schedule: Schedule) -> super::Run {
    let (rig, _keep) = rig();
    run(&rig, &stream(), frames, schedule)
}

/// Each of `point`'s seeds' runs (`menu` its delays), on one rig, every picture the stream's and
/// every rule kept. One rig for them all: the process's list of kept work (`Lingering`) asks on
/// the clock of the runtime it was made with, the first rig's.
fn each_seed_keeps_the_rules(point: Point, menu: &[Duration]) {
    let (rig, _keep) = rig();
    let stream = stream();
    for seed in seeds(&SEEDS) {
        let schedule = Schedule::seeded(seed, point, SEEDED_FRAMES as u32, menu);
        let played = run(&rig, &stream, Some(SEEDED_FRAMES), schedule);
        played.assert_kept();
        assert_eq!(played.frames.len(), SEEDED_FRAMES, "{}", played.report());
        for frame in &played.frames {
            assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
        }
    }
}

/// A session whose VM is suspended in the middle of a frame, three times over, goes on with every
/// picture the stream's, its new decoder handed every sample since the key frame, and every rule
/// is kept.
#[test]
fn a_suspended_session_goes_on_with_every_picture_the_streams() {
    let (rig, _keep) = rig();
    run_suspended(&rig, &stream(), &[1, 9, 17]);
}

/// With no delay, each of the stream's pictures lands in the surface the guest lent as the
/// stream has it, each frame's write waited for once, and every rule is kept.
#[test]
fn every_picture_lands_as_the_stream_has_it() {
    let played = played(None, Schedule::new());
    played.assert_kept();
    let frames = played.frames.len();
    assert_eq!(frames, Stream::vp9_profile_0().samples.len());
    for frame in &played.frames {
        assert_eq!(frame.verdict, Verdict::Matches, "{}", played.report());
        assert_eq!(frame.reply, Some(0));
    }
    assert_eq!(played.reached(Point::WriteWait), frames);
    assert_eq!(played.reached(Point::Answer), frames);
    assert_eq!(played.reached(Point::Rels), frames);
}

/// The hardware's writes slowed by up to 4.5 s each, short of the device's 5 s wait: each picture
/// still lands, each surface goes back once its write is done, and nothing writes one the guest
/// has back.
#[test]
fn seeded_slow_writes_inside_the_device_wait_keep_the_rules() {
    let menu = [0, 0, 0, 1, 40, 300, 2_000, 4_500].map(Duration::from_millis);
    each_seed_keeps_the_rules(Point::WriteWait, &menu);
}

/// The hardware's decodes slowed by up to 4.5 s each, short of the device's 5 s wait: each
/// picture still lands, as the stream has it, and every rule is kept.
#[test]
fn seeded_slow_decodes_inside_the_device_wait_keep_the_rules() {
    let menu = [0, 0, 0, 1, 40, 300, 2_000, 4_500].map(Duration::from_millis);
    each_seed_keeps_the_rules(Point::DecodeWait, &menu);
}

/// Named mistake (a boot's NVDEC decode on an RTX 2080, 12-05): the hardware's decode of a
/// picture ran past the device's wait before any write of it into memory the guest reads, and
/// its landing waited for that work as for a write into the guest's memory, until the process
/// died 10 s on. Here the decode runs 60 s, past the device's 5 s wait and the 10 s hold after
/// it (`video_host::STALL_HOLD`): the decode fails once the wait is over, held for nothing and
/// counted as no held stall, its surface goes back with its answer while the decode still runs,
/// nothing writes the surface after, the later decodes are answered at once, and the process
/// lives. How soon after the wait it is answered is not asked: a loaded host that leaves the
/// session's thread no processor moves the virtual clock meanwhile, for the other threads'
/// polls.
#[test]
fn a_decode_stalled_before_its_write_fails_at_its_wait_and_the_run_lives() {
    use super::super::vt::VT_DECODE_STALL_HELD;

    let held = crate::platform::counted(VT_DECODE_STALL_HELD);
    let schedule = Schedule::new().with(Point::DecodeWait, 0, Duration::from_secs(60));
    let played = played(Some(3), schedule);
    played.assert_kept();
    assert_eq!(played.frames.len(), 3, "{}", played.report());
    for frame in &played.frames {
        assert!(
            frame.emitted.is_some_and(|status| status != 0),
            "the stalled decode's picture fails, and each after it: {}",
            played.report()
        );
    }
    let first = &played.frames[0];
    let ((_, lent), rels) = (first.lent.unwrap(), first.rels.unwrap());
    let took = rels.saturating_duration_since(lent);
    assert!(
        took >= DEVICE_WAIT,
        "answered past the device's wait: {took:?}, {}",
        played.report()
    );
    let decode = (played.hits.iter())
        .find(|hit| hit.point == Point::DecodeWait)
        .expect("the stalled decode");
    assert!(
        rels < decode.until(),
        "answered while the decode still ran: {}",
        played.report()
    );
    assert_eq!(
        crate::platform::counted(VT_DECODE_STALL_HELD),
        held,
        "no held stall"
    );
    assert_eq!(played.reached(Point::WriteWait), 0, "no write began");
}

/// A session slowed by up to 6 s before each answer it emits: every rule is kept.
#[test]
fn seeded_slow_answers_keep_the_rules() {
    let menu = [0, 0, 0, 1, 300, 2_000, 6_000].map(Duration::from_millis);
    each_seed_keeps_the_rules(Point::Answer, &menu);
}

/// A session slowed by up to 6 s before each `rels` it sends: every rule is kept.
#[test]
fn seeded_slow_releases_keep_the_rules() {
    let menu = [0, 0, 0, 1, 300, 2_000, 6_000].map(Duration::from_millis);
    each_seed_keeps_the_rules(Point::Rels, &menu);
}

/// A run that breaks a rule fails: a surface that went back before a write into it was done, a
/// surface written after it went back, and a picture that is not the stream's, each a fault, put
/// in a clean run's record by hand.
#[test]
fn a_run_that_breaks_a_rule_fails() {
    let mut played = played(Some(2), Schedule::new());
    assert!(played.faults().is_empty(), "{}", played.report());
    let first = played.frames[0].clone();
    let ((_, lent), rels) = (first.lent.unwrap(), first.rels.unwrap());
    played.hits.push(video_delay::Hit {
        point: Point::WriteWait,
        call: 99,
        at: lent,
        delay: rels.saturating_duration_since(lent) + Duration::from_secs(1),
    });
    played.frames[0].hits = played.hits.len() - 1..played.hits.len();
    played.written_after_rels.push((1, rels));
    played.frames[1].verdict = Verdict::Differs {
        got: "0".repeat(32),
        want: "1".repeat(32),
        stale: true,
    };
    let faults = played.faults();
    assert_eq!(faults.len(), 3, "{faults:?}");
    assert!(faults[0].contains("went back (rels)"), "{faults:?}");
    assert!(
        faults[1].contains("the surface as the guest left it"),
        "{faults:?}"
    );
    assert!(
        faults[2].contains("written after it went back"),
        "{faults:?}"
    );
}

/// Audit row S12: the hardware's write into the surface the guest lent runs 6 s, past the device's
/// 5 s wait (`DEVICE_WAIT`), and is done then. The decode fails as a malfunction, and its surface
/// goes back to the guest (`rels`) only once the write is done, so that the guest, which writes
/// the surface once it has it back, finds nothing of the host's written into it after. Fails in
/// a second of real time where the session answers at the wait's end.
#[test]
fn a_stalled_writes_surface_goes_back_only_once_the_write_is_done() {
    let schedule = Schedule::new().with(Point::WriteWait, 0, Duration::from_secs(6));
    let played = played(Some(3), schedule);
    let first = &played.frames[0];
    assert!(
        first.emitted.is_some_and(|status| status != 0),
        "the stalled write's picture fails: {}",
        played.report()
    );
    played.assert_kept();
}

/// Audit 3406: each decode answered only once its stalled write is done is counted
/// (`vt-decode-stall-held`), and said at WARN once for each kind of its error, the rest at debug:
/// two sessions' stalled writes, whose decodes fail alike, make one WARN line and one at debug.
#[test]
fn each_held_stall_is_counted_and_said_once_a_kind() {
    use reims_vgpu_vulkan::core::logging;
    use reims_vgpu_vulkan::core::sync::Mutex;

    use super::super::vt::VT_DECODE_STALL_HELD;

    const SAID: &str = "ran past its deadline: its answer, and the surface's return";
    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Debug,
        Box::new(move |level, _, message| {
            if message.contains(SAID) {
                seen.lock().push((level, message.to_owned()));
            }
        }),
    ));
    let before = crate::platform::counted(VT_DECODE_STALL_HELD);
    let (rig, _keep) = rig();
    let stream = stream();
    for _ in 0..2 {
        let schedule = Schedule::new().with(Point::WriteWait, 0, Duration::from_secs(6));
        let played = run(&rig, &stream, Some(2), schedule);
        played.assert_kept();
    }
    logging::clear_hook();
    let held = crate::platform::counted(VT_DECODE_STALL_HELD) - before;
    let lines = lines.lock().clone();
    let levels: Vec<log::Level> = lines.iter().map(|(level, _)| *level).collect();
    assert_eq!(held, 2, "{lines:?}");
    assert_eq!(levels, [log::Level::Warn, log::Level::Debug], "{lines:?}");
}

/// Audit 3406: each decode a stalled write fails is counted (`vt-decode-failed`), and said at
/// WARN once for each class of its reason, the rest at debug: the stalled write's own failure,
/// and the two later decodes the arm then fails at once, of another class.
#[test]
fn a_stalled_writes_failed_decodes_are_each_counted_and_said_once_a_kind() {
    let schedule = Schedule::new().with(Point::WriteWait, 0, Duration::from_secs(6));
    let (played, counted, classes) = failed_decodes_said_once_a_kind(|| played(Some(3), schedule));
    let failed = (played.frames.iter())
        .filter(|frame| frame.emitted.is_some_and(|status| status != 0))
        .count();
    assert_eq!((failed, counted), (3, 3), "{}", played.report());
    assert_eq!(classes, 2, "{}", played.report());
    played.assert_kept();
}

/// The session's end line counts each frame as the guest was told it (`paravirt::decoder`'s
/// module doc, "Its counts"): a run whose first four pictures land and whose fifth write stalls
/// past the device's wait, which fails it and the next, ends with a line whose classes are the
/// guest's own tally of its `Demt`s: the pictures landed by the hardware, which the fake arm's
/// device writes in place, and the failures with their statuses.
#[test]
fn the_session_s_end_line_counts_what_the_guest_was_told() {
    use reims_vgpu_video::paravirt::status::OsStatus;
    use reims_vgpu_vulkan::core::logging;
    use reims_vgpu_vulkan::core::sync::Mutex;

    const SAID: &str = "hardware video: a VideoToolbox decoder session of VP9 ended after ";
    let lines = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Info,
        Box::new(move |_, _, message| {
            if message.starts_with(SAID) {
                seen.lock().push(message.to_owned());
            }
        }),
    ));
    let schedule = Schedule::new().with(Point::WriteWait, 4, Duration::from_secs(6));
    let played = played(Some(6), schedule);
    played.assert_kept();
    // The guest's own tally of what each `Demt` told it.
    let landed = (played.frames.iter())
        .filter(|frame| frame.emitted == Some(0) && frame.verdict == Verdict::Matches)
        .count();
    let failed: Vec<OsStatus> = (played.frames.iter())
        .filter_map(|frame| frame.emitted.filter(|&status| status != 0))
        .collect();
    assert_eq!((landed, failed.len()), (4, 2), "{}", played.report());
    let statuses = match failed.as_slice() {
        [a, b] if a == b => format!("{a} x2"),
        _ => panic!("two failures alike: {failed:?}"),
    };
    let tallied = format!(
        "{SAID}6 frames: landed {landed} ({landed} by the hardware); 0 dropped with no picture \
         decoded; 2 failed (2 failed by the decoder ({statuses})); 0 answered with no decoder; \
         0 emits the guest did not answer; "
    );
    let real = reims_vgpu_video::core::runtime::StdRuntime;
    let began = real.now();
    while lines.lock().is_empty() && real.elapsed_since(began) < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(10));
    }
    logging::clear_hook();
    let lines = lines.lock().clone();
    assert!(
        lines.iter().any(|line| line.starts_with(&tallied)),
        "{tallied}\n{lines:#?}\n{}",
        played.report()
    );
}

/// A session that starts past its stream's key frame, as a guest's second session of a stream
/// may: each of the fake arm's decodes before the key frame answers a missing reference, which
/// the guest is told as `kVTVideoDecoderReferenceMissingErr`, flagged dropped, with no picture,
/// and which is counted (`vt-decode-reference-missing`), no decode failed; from the key frame on,
/// each picture lands as the stream has it, and every rule is kept.
#[test]
fn a_session_started_past_its_key_frame_drops_each_picture_until_it() {
    let (rig, _keep) = rig_missing_first(2);
    let stream = stream().started_past_its_key_frame(2);
    super::dropped_until_the_key_frame(|| run(&rig, &stream, None, Schedule::new()), 2);
}
